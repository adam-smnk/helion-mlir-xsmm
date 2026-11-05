"""What a partial tile's padding is, and how it's kept out of what a kernel computes.

The lanes of a tile past its loop's end are computed like the others, and hold anything.
Where they'd count, :func:`without_padding` puts the neutral element in them: for a
reduction over the tile's dim and the factors of a contraction (0). A load has 0 there
already (:func:`is_zero`). A reduction without a neutral element, as a mean, takes the
tile's real part. Helion masks tiles as well, but drops a mask if it finds the value
neutral, without looking at which dims its operands have: its masks are for ops that
don't leave the padding out (:func:`masks_itself`).

A dim of the tile's size needn't have padding (:func:`is_padded`): the tile's loop puts it
there, so what comes into the loop from outside has none. Past the end of the last tile, a
running value has elements of earlier ones, and the loop's new value of it keeps them
(:func:`keep_elements`).

The padding is the end of the tile's dim, unless a view merged or regrouped the dim
(:func:`_is_moved`). Then it's where the view takes the lanes of the tile before it. An op
that moves elements along a dim (``flip``) would need the same: none is lowered in front
of a reduction.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import operator
from typing import TYPE_CHECKING

from helion.language import _tracing_ops as tracing_ops
from helion.language import creation_ops
from helion.language import memory_ops as hl_memory
from helion.language import reduce_ops
from helion.language import view_ops as hl_views
import mlir.ir as ir
import sympy
import torch

from ..analysis.geometry import is_loop_node
from ..analysis.geometry import loop_block_ids
from ..aten_bridge import original_args
from ..support import UnsupportedOperationError
from . import emit

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator

    from ..build_context import BuildContext

aten = torch.ops.aten

_RESHAPES = (
    aten.view.default,
    aten.reshape.default,
    aten.unsqueeze.default,
    aten.squeeze.dim,
    hl_views.subscript,
)
"""Views that keep the order of the elements."""
_MOVES = (
    *_RESHAPES,
    aten.permute.default,
    aten.transpose.int,
    aten.expand.default,
    aten.clone.default,
    torch.ops.prims.convert_element_type.default,
    tracing_ops._new_var,
)
"""Ops of one input whose result has its elements, cast or not."""
PRODUCTS = (aten.mul.Tensor, aten.mul.Scalar)
_SUMS = (aten.sum.dim_IntList, aten.sum.default)


def _shape(node: object) -> tuple:
    value = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    return tuple(value.shape) if isinstance(value, torch.Tensor) else ()


def tile_dims(ctx: BuildContext, node: object, block_id: int) -> list[int]:
    """The dims of ``node`` that are tiles of ``block_id``."""
    return [
        dim
        for dim, size in enumerate(_shape(node))
        if ctx.env.resolve_block_id(size) == block_id
    ]


def may_be_partial(ctx: BuildContext, size: object) -> bool:
    """Whether ``size`` is, or is computed from, the size of a tile that is partial
    here."""
    if isinstance(size, int):
        return False
    symbols = [size, *size.node.expr.free_symbols]
    return any(
        ctx.block_id_to_valid.get(ctx.env.resolve_block_id(symbol)) is not None
        for symbol in symbols
    )


def _symbols(ctx: BuildContext, size: object) -> set[int]:
    """The block ids whose sizes ``size`` is computed from."""
    if not isinstance(size, torch.SymInt):
        return set()
    found = (ctx.env.resolve_block_id(symbol) for symbol in size.node.expr.free_symbols)
    return {block_id for block_id in found if block_id is not None}


def _padded_dims(ctx: BuildContext, node: object, block_id: int) -> list[int]:
    """The dims of ``node`` whose size is the tile's or computed from it."""
    tiles = tile_dims(ctx, node, block_id)
    return [
        dim
        for dim, size in enumerate(_shape(node))
        if dim in tiles or block_id in _symbols(ctx, size)
    ]


def _is_moved(
    ctx: BuildContext,
    node: object,
    block_id: int,
    known: dict[torch.fx.Node, bool] | None = None,
) -> bool:
    """Whether a view put the padding elsewhere than at the end of a dim of the tile's
    size, where it is else."""
    padded = _padded_dims(ctx, node, block_id)
    if not padded:
        return False
    known = {} if known is None else known
    if node not in known:
        known[node] = padded != tile_dims(ctx, node, block_id)
        # A loop's body may use what it assigns: ``known`` ends that.
        known[node] = known[node] or any(
            _is_moved(ctx, source, block_id, known) for source in _sources(ctx, node)
        )
        if not known[node] and node.target in _RESHAPES:
            known[node] = _steps(ctx, node, block_id) != _steps(
                ctx, node.args[0], block_id
            )
    return known[node]


def is_padded(
    ctx: BuildContext,
    node: torch.fx.Node,
    block_id: int,
    known: dict[torch.fx.Node, bool] | None = None,
) -> bool:
    """Whether ``node`` has padding of ``block_id``'s current tile. What comes into the
    tile's loop from outside has none: all its lanes count, in every tile. A constant
    counts as the tile's, as it does for Helion."""
    if not _padded_dims(ctx, node, block_id):
        return False
    known = {} if known is None else known
    if node not in known:
        known[node] = False  # A loop may compute it from itself.
        if node.op == "placeholder" and _binds(ctx, node, block_id):
            return False
        if node in ctx.running:
            sources = [ctx.running[node]]
        elif node.target is hl_memory.load:  # By a tile, or at positions.
            sources = [x for x in node.args[1] if isinstance(x, torch.fx.Node)]
        else:
            sources = _sources(ctx, node)
        tiled = [x for x in sources if _padded_dims(ctx, x, block_id)]
        known[node] = not tiled or any(
            is_padded(ctx, x, block_id, known) for x in tiled
        )
    return known[node]


def _binds(ctx: BuildContext, placeholder: torch.fx.Node, block_id: int) -> bool:
    """Whether ``placeholder`` is in the body of the loop over ``block_id``'s tiles."""
    within, _ = _passed(ctx, placeholder) or (None, None)
    return is_loop_node(within) and block_id in loop_block_ids(
        ctx.host_function, within
    )


def _reads_running(
    ctx: BuildContext, node: torch.fx.Node, block_id: int, seen: set[torch.fx.Node]
) -> bool:
    """Whether a running value's elements of earlier tiles are in ``node``'s padding."""
    if node in seen or not _padded_dims(ctx, node, block_id):
        return False
    seen.add(node)
    if node in ctx.running.values() and _binds(ctx, node, block_id):
        return True
    return any(_reads_running(ctx, x, block_id, seen) for x in _sources(ctx, node))


def keep_elements(
    ctx: BuildContext, node: torch.fx.Node, value: ir.Value | None
) -> ir.Value | None:
    """``value`` of ``node``. If that is what a loop makes of a running value, with the
    elements that this has past the end of a partial tile: the tile has none there."""
    old = ctx.running.get(node)
    if old is None or value is None:
        return value
    complete = [b for b in ctx.block_id_to_valid if not is_padded(ctx, old, b)]
    bounds = {
        dim: ctx.as_index(ctx.block_id_to_valid[block_id])
        for block_id in complete
        for dim in tile_dims(ctx, old, block_id)
    }
    keep = emit.keep_past_by_element if ctx.on_xpu else emit.keep_past
    return keep(value, ctx.get_value(old), bounds) if bounds else value


def _steps(ctx: BuildContext, node: object, block_id: int) -> list[sympy.Expr]:
    """How many steps of each of ``node``'s dims that is a tile are in the whole tile."""
    sizes = [ctx.sizes.expr(size) for size in _shape(node)]
    dims = tile_dims(ctx, node, block_id)
    return [sympy.simplify(sympy.prod(sizes[:dim])) for dim in dims]


def _sources(ctx: BuildContext, node: torch.fx.Node) -> list[torch.fx.Node]:
    """What ``node``'s elements come from. Of a variable that a loop or an ``if``
    assigns, first what it was before."""
    if node.op == "placeholder":
        within, before = _passed(ctx, node) or (None, None)
        if within is None or within.target is tracing_ops._if:
            return [] if within is None else [before]
        phis = [x for x in before.users if x.target is tracing_ops._phi]
        return [before, *(x.args[1] for x in phis if x.args[1].args[0] is within)]
    if (
        node.target is operator.getitem
        and (assigned := _assigned(ctx, *node.args)) is not None
    ):
        return [assigned]
    return node.all_input_nodes


def _assigned(
    ctx: BuildContext, node: torch.fx.Node, index: int
) -> torch.fx.Node | None:
    """What the body of the loop or ``if`` ``node`` assigns its result ``index``."""
    graphs = ctx.host_function.device_ir.graphs
    if is_loop_node(node):
        graph_id = node.args[0]
    elif node.target is tracing_ops._while_loop:
        graph_id = node.args[1]
    elif node.target is tracing_ops._if:
        picks = graphs[node.args[1]].branches_outputs
        side, index = divmod(index, len(picks))
        graph_id, index = node.args[1 + side], picks[index][side]
    else:
        return None
    (outputs,) = next(iter(graphs[graph_id].graph.find_nodes(op="output"))).args
    return outputs[index]


def _passed(
    ctx: BuildContext, placeholder: torch.fx.Node
) -> tuple[torch.fx.Node, object] | None:
    """The loop or ``if`` whose body ``placeholder`` is in, and what it gets there."""
    graphs = ctx.host_function.device_ir.graphs
    position = list(placeholder.graph.find_nodes(op="placeholder")).index(placeholder)
    for info in graphs.values() if isinstance(graphs, dict) else graphs:
        for node in info.graph.nodes:
            bodies = []
            if is_loop_node(node):
                bodies = [(node.args[0], node.args[3])]
            elif node.target is tracing_ops._while_loop:
                bodies = [(graph_id, node.args[2]) for graph_id in node.args[:2]]
            elif node.target is tracing_ops._if:
                bodies = [(node.args[1], node.args[3]), (node.args[2], node.args[4])]
            for graph_id, args in bodies:
                if graphs[graph_id].graph is placeholder.graph:
                    return node, args[position]
    return None


def is_zero(
    ctx: BuildContext,
    node: object,
    block_id: int,
    known: dict[torch.fx.Node, bool] | None = None,
) -> bool:
    """Whether ``node`` is 0 in the padding of ``block_id``'s tiles: a load or zeros,
    moved, cast, scaled by constants or added up."""
    if not _padded_dims(ctx, node, block_id):
        return False
    known = {} if known is None else known
    if node not in known:
        known[node] = _is_zero(ctx, node, block_id, known)
    return known[node]


def _is_zero(
    ctx: BuildContext,
    node: torch.fx.Node,
    block_id: int,
    known: dict[torch.fx.Node, bool],
) -> bool:
    if node.target is hl_memory.load:
        # An index whose tile a view merged is 0 in the padding: an element is read.
        return not _is_moved(ctx, node, block_id)
    if node.target is creation_ops.full:
        return node.args[1] == 0
    if node.op == "placeholder":
        within, before = _passed(ctx, node) or (None, None)
        assigned = within is not None and (
            within.target is tracing_ops._while_loop
            or any(
                user.target is tracing_ops._phi and user.args[0] is before
                for user in before.users
            )
        )
        return not assigned and is_zero(ctx, before, block_id, known)
    args, kwargs = original_args(node)
    if node.target is tracing_ops._mask_to:
        return args[1] == 0 and is_zero(ctx, args[0], block_id, known)
    if node.target in _SUMS and _is_moved(ctx, args[0], block_id):
        return True  # Each sum has zeros there.
    if node.target in (*_MOVES, *_SUMS, aten.neg.default):
        return is_zero(ctx, args[0], block_id, known)
    tiles = [arg for arg in args if isinstance(arg, torch.fx.Node)]
    numbers = [arg for arg in args if arg not in tiles]
    zeros = [is_zero(ctx, tile, block_id, known) for tile in tiles]
    if node.target in PRODUCTS:
        # 0 times inf or nan isn't 0. An element may be that, but the padding is 0.
        if not node.meta["val"].dtype.is_floating_point:
            return any(zeros)
        return all(zeros) and all(map(math.isfinite, numbers))
    if node.target in (aten.add.Tensor, aten.sub.Tensor):
        scaled = isinstance(kwargs.get("alpha", 1), (int, float))
        return scaled and all(zeros) and not any(numbers)
    return False


def without_padding(
    ctx: BuildContext,
    node: torch.fx.Node,
    dims: Collection[int],
    neutral: float | None,
) -> ir.Value:
    """``node``'s value, to be reduced over ``dims`` without the padding of the tiles that
    are partial here: that is ``neutral``, or cut off if there's no neutral element."""
    ends: dict[int, emit.Size] = {}
    moved = []
    for block_id in ctx.block_id_to_valid if dims else ():
        if not is_padded(ctx, node, block_id):
            continue
        if neutral == 0 and is_zero(ctx, node, block_id):
            continue
        is_moved = _is_moved(ctx, node, block_id)
        if not is_moved and not set(dims) & set(tile_dims(ctx, node, block_id)):
            continue
        if _reads_running(ctx, node, block_id, set()):
            raise UnsupportedOperationError(
                f"a reduction of '{node.name}' over a partial tile",
                reason=(
                    "it's computed from a running value, which has elements of earlier "
                    "tiles past the end of this one, but isn't the loop's new value of it"
                ),
                alternatives=["the reduction after the last assignment or the loop"],
            )
        if is_moved:
            moved.append(block_id)
        else:
            ends.update(tile_bounds(ctx, node, [block_id]))
    value = ctx.get_value(node)
    if neutral is None:
        if moved:
            raise UnsupportedOperationError(
                f"a reduction of '{node.name}' over a partial tile that a view merged",
                reason="it has no neutral element to put in the tile's padding",
                alternatives=["the reduction before the view"],
            )
        if ends and ctx.on_xpu:
            raise UnsupportedOperationError(
                f"a reduction of '{node.name}' over a partial tile on the XPU",
                reason=(
                    "it has no neutral element to put in the tile's padding, and the "
                    "XPU target takes no tile of a runtime size"
                ),
                alternatives=["a block size that divides the size it tiles"],
            )
        sizes = [
            ends.get(dim, size) if dim in dims else size
            for dim, size in enumerate(emit.sizes(value))
        ]
        starts = [ctx.index_const(0)] * len(sizes)
        return emit.extract_slice(value, starts, sizes) if ends else value
    if ends:
        value = emit.mask(value, ends, neutral)
    if moved:
        value = emit.select_nonzero(_lanes(ctx, node, moved), value, neutral)
    return value


def masks_itself(ctx: BuildContext, node: torch.fx.Node) -> bool:
    """Whether ``node`` doesn't rely on a mask of what it takes: a reduction or a
    contraction. Not a scan or any other op, whose lowering may read the padding."""
    return (
        node.target is tracing_ops._inductor_lowering_extra
        or node.target is reduce_ops._reduce
        or node in ctx.contractions.roots
        or node in ctx.contractions.absorbed
        or reduced(node) is not None
    )


def tile_bounds(
    ctx: BuildContext, node: torch.fx.Node, block_ids: Iterable[int]
) -> dict[int, ir.Value]:
    """The real sizes of ``node``'s dims that are tiles of ``block_ids`` with padding."""
    return {
        dim: ctx.as_index(ctx.block_id_to_valid[block_id])
        for block_id in block_ids
        if is_padded(ctx, node, block_id)
        for dim in tile_dims(ctx, node, block_id)
    }


def _lanes(ctx: BuildContext, node: torch.fx.Node, block_ids: list[int]) -> ir.Value:
    """A tile like ``node``, 0 in the padding of ``block_ids`` and 1 elsewhere: made
    where each tile still has its dim, and taken through the same views."""
    if not any(_is_moved(ctx, node, b) for b in block_ids):
        value = ctx.get_value(node)
        element_type = ir.RankedTensorType(value.type).element_type
        ones = emit.filled(emit.sizes(value), element_type, 1)
        bounds = tile_bounds(ctx, node, block_ids)
        return emit.mask(ones, bounds, 0) if bounds else ones
    sources = _sources(ctx, node)
    if node.target in _MOVES:
        from .registry import lower_node

        with _value(ctx, sources[0], _lanes(ctx, sources[0], block_ids)):
            return lower_node(ctx, node)
    # A variable, or an elementwise op: its lanes are those of its operands.
    tiled = _tiled(ctx, node, block_ids)
    if len({_views(ctx, source, block_ids, {}) for source in tiled}) == 1:
        for source in tiled:
            # What a body assigns isn't there outside of it.
            inside = node.target is operator.getitem and source.graph is not node.graph
            if _shape(source) == _shape(node) and not inside:
                return _lanes(ctx, source, block_ids)
    raise UnsupportedOperationError(
        f"a reduction of '{node.name}' over a partial tile",
        reason=(
            f"'{getattr(node.target, '__name__', node.target)}' is neither a view nor "
            "an elementwise op of operands with the tile's padding in the same places"
        ),
        alternatives=[
            "the reduction before it",
            "block sizes that divide the sizes they tile, with static_shapes=True",
        ],
    )


def _views(
    ctx: BuildContext, node: torch.fx.Node, block_ids: list[int], known: dict
) -> tuple[str, ...]:
    """The shapes that ``node``'s tiles went through since they had their dims, without
    unit dims, and the transposes: what has the same ones has the padding in the same
    places."""
    shape = str([x for x in _shape(node) if not (isinstance(x, int) and x == 1)])
    if not any(_is_moved(ctx, node, b) for b in block_ids):
        return (shape,)
    if node not in known:
        found = set()
        for source in _tiled(ctx, node, block_ids):
            views = _views(ctx, source, block_ids, known)
            found.add(views)
            if node.op == "placeholder":  # What its loop assigns may come from it.
                known.setdefault(node, views)
        views = found.pop() if len(found) == 1 else (node.name,)
        if node.target in (aten.permute.default, aten.transpose.int):
            views += (str((_shape(node), node.args[1:])),)
        known[node] = views if views[-1] == shape else (*views, shape)
    return known[node]


def _tiled(
    ctx: BuildContext, node: torch.fx.Node, block_ids: list[int]
) -> list[torch.fx.Node]:
    """The sources of ``node`` that may have padding other than their elements."""
    return [
        source
        for source in _sources(ctx, node)
        if node.op == "placeholder"
        or source.target is not creation_ops.full
        and any(is_padded(ctx, source, block_id) for block_id in block_ids)
    ]


@contextmanager
def _value(ctx: BuildContext, node: torch.fx.Node, value: ir.Value) -> Iterator[None]:
    """``node`` with another value."""
    saved = ctx.get_value(node)
    ctx.set_value(node, value)
    try:
        yield
    finally:
        ctx.set_value(node, saved)


def reduced(node: torch.fx.Node) -> tuple[torch.fx.Node, list[int]] | None:
    """What the ATen reduction ``node`` reduces, and over which dims, if it is one."""
    from helion._compiler.inductor_lowering import ReductionLowering

    if torch.Tag.reduction in getattr(node.target, "tags", ()) or isinstance(
        node.meta.get("lowering"), ReductionLowering
    ):
        # A counting one (``mean``) has its source only in the original args.
        args, kwargs = original_args(node)
        source = args[0] if args else None
        dims = args[1] if len(args) > 1 else kwargs.get("dim")
    else:
        return None
    if not isinstance(source, torch.fx.Node):
        return None
    rank = len(_shape(source))
    if isinstance(dims, int) and not isinstance(dims, bool):
        dims = [dims]
    if not isinstance(dims, (list, tuple)) or not dims:
        dims = range(rank)
    return source, [dim % rank for dim in dims]


def neutral_of(node: torch.fx.Node) -> float | None:
    """The neutral element of the reduction ``node``, if it's known to have one. A mean
    or a variance, which Helion computes from several reductions, has none."""
    from helion._compiler.inductor_lowering import ReductionLowering
    from torch._inductor.ir import Reduction

    lowering = node.meta.get("lowering")
    if not isinstance(lowering, ReductionLowering) or not (
        node.args and isinstance(node.args[0], torch.fx.Node)
    ):
        return None
    dtype = node.args[0].meta["val"].dtype
    return Reduction.default_accumulator(lowering.reduction_type, dtype)


@contextmanager
def real_operands(ctx: BuildContext, node: torch.fx.Node) -> Iterator[None]:
    """Lower ``node``, if it's an ATen reduction, without the padding of what it reduces."""
    found = reduced(node) if ctx.block_id_to_valid else None
    if found is None:
        yield
        return
    source, dims = found
    if (value := ctx.get_value(source)) is not None:
        value = without_padding(ctx, source, dims, neutral_of(node))
    with _value(ctx, source, value):
        yield
