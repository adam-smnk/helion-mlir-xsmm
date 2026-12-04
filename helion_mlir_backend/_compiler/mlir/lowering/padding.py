"""What the padding of a partial tile holds, and the neutral element in it where a
reduction or a contraction would count it.

The lanes of a tile past its loop's end are computed like the others. A sum over them
is right only if they hold 0, a maximum if they hold the least value, and so on. Loads
put 0 there. Helion masks what a reduction reads, but drops the mask if it finds the
value there neutral, and doesn't look at which dims the operands have: ``x[t] + c[g]``
is 0 for it, as ``c[g]`` is a load as well, though it's broadcast into the padding with
its value. So the question is decided here, per dim (:func:`zero_in_padding`), and what
isn't proven is masked where it's consumed (:func:`masked`).

A view may merge or regroup a partial dim. Its padding then is no range of one dim
(:func:`_layout`) and can only be masked before the view.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import operator
from typing import TYPE_CHECKING

from helion.language import _gelu_tanh_approx as gelu_ops
from helion.language import _tracing_ops as tracing_ops
from helion.language import creation_ops
from helion.language import matmul_ops
from helion.language import memory_ops as hl_memory
from helion.language import reduce_ops
from helion.language import scan_ops
from helion.language import view_ops as hl_views
import mlir.ir as ir
import sympy
import torch

from ..analysis.geometry import is_loop_node
from ..analysis.geometry import loop_block_ids
from ..aten_bridge import original_args
from ..support import UnsupportedOperationError
from ..trace_mode import einsum_op_target
from . import emit
from .control_flow import carried_positions
from helion_mlir_backend.language import _inline_mlir

if TYPE_CHECKING:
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
_IN_PLACE = (
    *_MOVES,
    operator.getitem,
    hl_memory.load,
    hl_views.split,
    hl_views.join,
    reduce_ops._reduce,
    scan_ops._associative_scan,
    matmul_ops.dot,
    einsum_op_target(),
    # The results of a snippet are tiles like its arguments.
    _inline_mlir,
    gelu_ops._gelu_erf,
    gelu_ops._gelu_tanh_approx,
    tracing_ops._mask_to,
    tracing_ops._phi,
    aten.alias.default,
    aten.detach.default,
    aten._to_copy.default,
    aten.where.ScalarOther,
    aten.where.ScalarSelf,
    aten.where.Scalar,
    aten.masked_fill.Tensor,
    aten.floor_divide.default,
    aten.hardswish.default,
    aten.stack.default,
    aten.cat.default,
    aten.repeat.default,
    aten.glu.default,
    tracing_ops._inductor_lowering_extra,
    aten.select.int,
    aten.slice.Tensor,
    aten.cumsum.default,
    aten.gather.default,
    aten.sum.dim_IntList,
    aten.argmax.default,
    aten.argmin.default,
    aten.mm.default,
    aten.bmm.default,
    aten.matmul.default,
    aten.addmm.default,
    aten.baddbmm.default,
)
"""Ops whose result has lane ``i`` of a tile at position ``i`` of the tile's dim, if it
still has that dim, next to the elementwise ones and the reductions."""
PRODUCTS = (aten.mul.Tensor, aten.mul.Scalar)
_SUMS = (aten.sum.dim_IntList, aten.sum.default)

CLEAN = "clean"
"""The padding is the end of each dim of the tile's size."""
MERGED = "merged"
"""The padding is inside larger dims, behind the elements."""
MIXED = "mixed"
"""The padding is between the elements: where those are depends on the tile's size."""
UNKNOWN = "unknown"
"""An op that isn't known to leave the lanes where they are (:func:`stays_in_place`)."""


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


def _reshaped(ctx: BuildContext, node: torch.fx.Node, block_id: int) -> str:
    """The layout after the reshape ``node`` of a clean value."""

    def positions(value: object, dims: list[int]) -> list[sympy.Expr]:
        sizes = [ctx.sizes.expr(size) for size in _shape(value)]
        return [sympy.simplify(sympy.prod(sizes[:dim])) for dim in dims]

    source = node.args[0]
    tiles, padded = (
        tile_dims(ctx, node, block_id),
        _padded_dims(ctx, node, block_id),
    )
    before = positions(source, tile_dims(ctx, source, block_id))
    if before != positions(node, padded):
        return MIXED
    return CLEAN if tiles == padded else MERGED


def is_partial(ctx: BuildContext, node: object, dim: int) -> bool:
    """Whether ``node``'s dim ``dim`` has padding here."""
    return any(
        dim % len(_shape(node)) in _padded_dims(ctx, node, block_id)
        for block_id in ctx.block_id_to_valid
    )


def _layout(
    ctx: BuildContext,
    node: object,
    block_id: int,
    known: dict[torch.fx.Node, str | None] | None = None,
) -> str | None:
    """Where ``node``'s padding is, or ``None`` if it has none. What's computed from a
    value whose padding isn't at the end of a dim has it where that has it."""
    if not isinstance(node, torch.fx.Node):
        return None
    if not _padded_dims(ctx, node, block_id):
        return None
    known = {} if known is None else known
    if node in known:
        return known[node]

    def layout(operand: object) -> str | None:
        return _layout(ctx, operand, block_id, known)

    tiles = tile_dims(ctx, node, block_id) == _padded_dims(ctx, node, block_id)
    known[node] = CLEAN if tiles else MIXED
    if node.op == "placeholder":
        _, value = _passed(ctx, node) or (None, None)
        known[node] = layout(value) or known[node]
        return known[node]
    if node.target in _RESHAPES and layout(node.args[0]) == CLEAN:
        known[node] = _reshaped(ctx, node, block_id)
        return known[node]
    computed = node
    inputs = _results(ctx, node)
    if inputs is None:
        # One result of an op with several. A load's inputs are its index tensors.
        if node.target is operator.getitem:
            computed = node.args[0]
        inputs = computed.all_input_nodes
        if node.target is aten.gather.default:
            # Lane i is what lane i of the index picks, wherever that is.
            inputs = [node.args[2]]
    found = [layout(operand) for operand in inputs]
    if any(found) and not stays_in_place(computed):
        found.append(UNKNOWN)
    for moved in (MERGED, MIXED, UNKNOWN):
        if moved in found:
            known[node] = moved
    return known[node]


def stays_in_place(node: torch.fx.Node) -> bool:
    """Whether the lanes of a tile are where they are in ``node``'s operands."""
    from helion._compiler.inductor_lowering import ReductionLowering

    if node.target is aten.constant_pad_nd.default:
        # A pad of the tile's dim that only grows it isn't of the tile's size any more.
        return all(isinstance(amount, int) and amount >= 0 for amount in node.args[1])
    return (
        node.target in _IN_PLACE
        or not {torch.Tag.pointwise, torch.Tag.reduction}.isdisjoint(
            getattr(node.target, "tags", ())
        )
        or isinstance(node.meta.get("lowering"), ReductionLowering)
    )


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


def _results(ctx: BuildContext, node: torch.fx.Node) -> list | None:
    """What ``node`` may be if it's a result of a loop or an ``if``: the value that a
    body assigns, or the one from before that a branch leaves alone."""
    if node.target is not operator.getitem:
        return None
    source, index = node.args
    if is_loop_node(source):
        return [_loop_outputs(ctx, source)[index]]
    if source.target is tracing_ops._while_loop:
        return [_outputs(ctx, source.args[1])[index]]
    if source.target is not tracing_ops._if:
        return None
    _, if_id, else_id, if_args, else_args = source.args
    info = ctx.host_function.device_ir.graphs[if_id]
    before = dict(zip(info.if_arg_names, if_args, strict=True))
    before.update(zip(info.else_arg_names, else_args, strict=True))
    picks = info.branches_outputs[index % len(info.branches_outputs)]
    return [
        _outputs(ctx, graph_id)[pick] if isinstance(pick, int) else before[pick]
        for graph_id, pick in zip((if_id, else_id), picks, strict=True)
    ]


def _loop_outputs(ctx: BuildContext, loop: torch.fx.Node) -> list:
    return _outputs(ctx, loop.args[0])


def _outputs(ctx: BuildContext, graph_id: int) -> list:
    inner = ctx.host_function.device_ir.graphs[graph_id].graph
    (outputs,) = next(iter(inner.find_nodes(op="output"))).args
    return list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]


def enclosing_loop(ctx: BuildContext, body: torch.fx.Graph) -> torch.fx.Node | None:
    """The loop whose body is ``body``."""
    graphs = ctx.host_function.device_ir.graphs
    for info in graphs.values() if isinstance(graphs, dict) else graphs:
        for node in info.graph.nodes:
            if is_loop_node(node) and graphs[node.args[0]].graph is body:
                return node
    return None


def zero_in_padding(
    ctx: BuildContext,
    node: object,
    block_id: int,
    carried: frozenset[torch.fx.Node] = frozenset(),
) -> bool:
    """Whether ``node`` provably is 0 in the padding of ``block_id``'s tiles. False for
    a value without such a dim: broadcast, it has its values there. ``carried``: the
    running values taken for 0 there, as their loops' bodies are being shown to keep
    them so."""
    if not isinstance(node, torch.fx.Node) or not _padded_dims(ctx, node, block_id):
        return False

    def zero(operand: object, *more: torch.fx.Node) -> bool:
        return zero_in_padding(ctx, operand, block_id, carried.union(more))

    target = node.target
    if target is hl_memory.load:
        # An index whose tile a view merged is 0 in the padding: an element is read.
        return _layout(ctx, node, block_id) == CLEAN
    if target is creation_ops.full:
        return node.args[1] == 0
    if node.op == "placeholder":
        loop = enclosing_loop(ctx, node.graph)
        if loop is None:
            return False
        position = list(node.graph.find_nodes(op="placeholder")).index(node)
        if node in carried:
            return True
        positions = carried_positions(loop, loop.args[3], node.graph)
        return zero(loop.args[3][position]) and (
            position not in positions
            or zero(_loop_outputs(ctx, loop)[positions.index(position)], node)
        )
    if target is tracing_ops._mask_to:
        source, other = node.args
        if _layout(ctx, source, block_id) == CLEAN:
            return other == 0
        return zero(source)
    if target is tracing_ops._phi:
        return zero(node.args[0]) and zero(node.args[1])
    if target is operator.getitem and is_loop_node(node.args[0]):
        return zero(_loop_outputs(ctx, node.args[0])[node.args[1]])
    args, kwargs = original_args(node)
    if target in _MOVES:
        return zero(args[0])
    if target in _SUMS:
        return zero(args[0])
    if target is aten.neg.default:
        return zero(args[0])
    if target in PRODUCTS:
        return any(zero(arg) for arg in args) and stays_zero_in_product(
            ctx, node, block_id, carried
        )
    if target in (aten.add.Tensor, aten.sub.Tensor):
        alpha = kwargs.get("alpha", 1)
        return isinstance(alpha, (int, float)) and all(
            zero(arg) or (isinstance(arg, (int, float)) and arg == 0) for arg in args
        )
    return False


def stays_zero_in_product(
    ctx: BuildContext,
    node: torch.fx.Node,
    block_id: int,
    carried: frozenset[torch.fx.Node] = frozenset(),
    zero: torch.fx.Node | None = None,
) -> bool:
    """Whether 0 times the other factors of ``node`` is 0 in the padding of
    ``block_id``. It isn't if one is inf or nan there, so each must be 0 or a finite
    constant. The elements of a load may be inf, but its padding holds 0, not elements:
    a product of two loads is 0 * 0 there. ``zero``: a factor that is known to be 0."""
    args, _ = original_args(node)
    return not node.meta["val"].dtype.is_floating_point or all(
        arg is zero
        or (isinstance(arg, (int, float)) and math.isfinite(arg))
        or zero_in_padding(ctx, arg, block_id, carried)
        for arg in args
    )


def _holds(
    ctx: BuildContext, node: torch.fx.Node, block_id: int, neutral: float
) -> bool:
    """Whether ``node`` provably is ``neutral`` in the padding of ``block_id``."""
    if node.target is tracing_ops._mask_to and node.args[1] == neutral:
        return _layout(ctx, node.args[0], block_id) == CLEAN
    return neutral == 0 and zero_in_padding(ctx, node, block_id)


def masked(
    ctx: BuildContext, node: torch.fx.Node, dims: list[int], neutral: float
) -> ir.Value | None:
    """``node``'s value, to be reduced over ``dims``, with ``neutral`` in the padding of
    the tiles that are partial here. ``None`` if it's there already."""
    missing = [
        block_id
        for block_id in ctx.block_id_to_valid
        if dims
        and not _holds(ctx, node, block_id, neutral)
        and _is_reduced(ctx, node, dims, block_id)
    ]
    for block_id in missing:
        refuse_masked_running(ctx, node, block_id)
    return _mask(ctx, node, missing, neutral) if missing else None


def refuse_masked_running(
    ctx: BuildContext, node: torch.fx.Node, block_id: int
) -> None:
    """Refuse to mask ``node`` if it's computed from a running value of the tile's
    loop: past a partial tile, that holds earlier tiles' elements, not padding."""
    seen: set[torch.fx.Node] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if current in seen or not _padded_dims(ctx, current, block_id):
            continue
        seen.add(current)
        source = current
        if current.target is operator.getitem:
            source = current.args[0]
        stack.extend(_results(ctx, current) or source.all_input_nodes)
        if current.op != "placeholder" or (passed := _passed(ctx, current)) is None:
            continue
        body, value = passed
        stack.append(value)
        if not is_loop_node(body):
            continue
        position = list(current.graph.find_nodes(op="placeholder")).index(current)
        carried = carried_positions(body, body.args[3], current.graph)
        if position in carried and block_id in loop_block_ids(ctx.host_function, body):
            raise UnsupportedOperationError(
                "a running value reduced inside a loop with a partial tile",
                reason="its elements past the partial tile are earlier tiles' values",
                alternatives=[
                    "the reduction after the loop",
                    "block sizes that divide the sizes they tile, with static_shapes=True",
                ],
            )


def _is_reduced(
    ctx: BuildContext, node: torch.fx.Node, dims: list[int], block_id: int
) -> bool:
    """Whether a reduction of ``node`` over ``dims`` counts padding of ``block_id``."""
    layout = _layout(ctx, node, block_id)
    if layout == UNKNOWN:
        if not set(dims) & set(_padded_dims(ctx, node, block_id)):
            return False
        raise UnsupportedOperationError(
            f"a reduction of '{node.name}' over a partial tile",
            reason="it's computed by an op that may move elements along the tile",
            alternatives=[
                "the reduction before that op",
                "block sizes that divide the sizes they tile, with static_shapes=True",
            ],
        )
    if layout == MIXED and len(set(dims)) < len(_shape(node)):
        raise UnsupportedOperationError(
            f"a reduction of some dims of '{node.name}' over a partial tile",
            reason=(
                f"{tuple(_shape(node))} comes from a reshape that puts elements at "
                "places that depend on the tile's size, padding included"
            ),
            alternatives=[
                "the reduction before the reshape",
                "a reshape that leaves the tile's dim alone",
                "block sizes that divide the sizes they tile, with static_shapes=True",
            ],
        )
    return layout in (MERGED, MIXED) or bool(
        set(dims) & set(tile_dims(ctx, node, block_id))
    )


def _mask(
    ctx: BuildContext, node: torch.fx.Node, block_ids: list[int], neutral: float
) -> ir.Value:
    """``node``'s value with ``neutral`` in the padding of ``block_ids``."""
    clean = [b for b in block_ids if _layout(ctx, node, b) == CLEAN]
    value = ctx.get_value(node)
    if clean:
        bounds = {
            dim: ctx.as_index(ctx.block_id_to_valid[block_id])
            for block_id in clean
            for dim in tile_dims(ctx, node, block_id)
        }
        value = emit.mask(value, bounds, neutral)
    moved = [block_id for block_id in block_ids if block_id not in clean]
    if not moved:
        return value
    return emit.select_nonzero(_lanes(ctx, node, moved), value, neutral)


def _lanes(ctx: BuildContext, node: torch.fx.Node, block_ids: list[int]) -> ir.Value:
    """A tile like ``node``, 0 in the padding of ``block_ids`` and 1 elsewhere: made
    where each tile still has its dim, and taken through the same views."""
    value_type = ir.RankedTensorType(ctx.get_value(node).type)
    if all(_layout(ctx, node, b) in (CLEAN, None) for b in block_ids):
        ones = emit.filled(emit.sizes(ctx.get_value(node)), value_type.element_type, 1)
        bounds = {
            dim: ctx.as_index(ctx.block_id_to_valid[block_id])
            for block_id in block_ids
            for dim in tile_dims(ctx, node, block_id)
        }
        return emit.mask(ones, bounds, 0) if bounds else ones
    if node.target in _MOVES:
        from .registry import lower_node

        source = node.args[0]
        with _value(ctx, source, _lanes(ctx, source, block_ids)):
            return lower_node(ctx, node)
    for operand in node.all_input_nodes:
        # An elementwise op: its lanes are those of an operand of its shape.
        if _shape(operand) == _shape(node) and all(
            _layout(ctx, operand, b) == _layout(ctx, node, b) for b in block_ids
        ):
            return _lanes(ctx, operand, block_ids)
    raise UnsupportedOperationError(
        f"a reduction of '{node.name}' over a partial tile",
        reason=(
            f"'{getattr(node.target, '__name__', node.target)}' is neither a view nor "
            "elementwise, so it isn't known where the tile's padding is after it"
        ),
        alternatives=[
            "the reduction before it",
            "block sizes that divide the sizes they tile, with static_shapes=True",
        ],
    )


@contextmanager
def _value(ctx: BuildContext, node: torch.fx.Node, value: ir.Value) -> Iterator[None]:
    """``node`` with another value."""
    saved = ctx.get_value(node)
    ctx.set_value(node, value)
    try:
        yield
    finally:
        ctx.set_value(node, saved)


@contextmanager
def neutral_padding(ctx: BuildContext, node: torch.fx.Node) -> Iterator[None]:
    """Lower ``node`` with what it reduces neutral in the padding of partial tiles."""
    from helion._compiler.inductor_lowering import ReductionLowering
    from torch._inductor.ir import Reduction

    lowering = node.meta.get("lowering")
    source = node.args[0] if node.args else None
    if (
        not ctx.block_id_to_valid
        or not isinstance(lowering, ReductionLowering)
        or not isinstance(source, torch.fx.Node)
        or ctx.get_value(source) is None
    ):
        yield
        return
    neutral = Reduction.default_accumulator(
        lowering.reduction_type, source.meta["val"].dtype
    )
    value = masked(ctx, source, reduced_dims(node, source), neutral)
    if value is None:
        yield
        return
    with _value(ctx, source, value):
        yield


def reduced_dims(node: torch.fx.Node, source: torch.fx.Node) -> list[int]:
    """The dims of ``source`` that the ATen reduction ``node`` reduces."""
    rank = len(_shape(source))
    dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if isinstance(dims, int) and not isinstance(dims, bool):
        dims = [dims]
    if not isinstance(dims, (list, tuple)) or not dims:
        return list(range(rank))
    return [dim % rank for dim in dims]
