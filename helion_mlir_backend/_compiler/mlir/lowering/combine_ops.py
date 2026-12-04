"""``hl.reduce`` and ``hl.associative_scan`` (also ``torch.cumsum``) with a
combine function, as a sequential ``scf.for`` along the dimension.

The combine graph is lowered once per step on whole slices, which is valid
because a combine function is elementwise in its two arguments. A reduction whose
combine function is one known op of its two arguments is a ``linalg.reduce``.

Sums and products of floats narrower than f32 accumulate in f32 and round each result
once, as torch's do (``aten_bridge/narrow_floats.py`` for those of ATen helpers). With
another combine function each step is in the type it was written for.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from helion.language import reduce_ops
from helion.language import scan_ops
from mlir.dialects import affine as affine_d
from mlir.dialects import arith as arith_d
from mlir.dialects import linalg as linalg_d
from mlir.dialects import scf as scf_d
import mlir.ir as ir
import torch

from ..aten_bridge.narrow_floats import is_narrow
from ..support import UnsupportedOperationError
from . import emit
from .control_flow import lower_subgraph
from .padding import without_padding
from .registry import lowers
from .view_ops import put
from .view_ops import reshape
from .view_ops import take

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..build_context import BuildContext

aten = torch.ops.aten

_ARITH: dict[object, tuple[type | None, type | None, type | None]] = {
    # target: (float op, signed integer op, bool op)
    aten.add.Tensor: (arith_d.AddFOp, arith_d.AddIOp, None),
    aten.mul.Tensor: (arith_d.MulFOp, arith_d.MulIOp, None),
    aten.maximum.default: (arith_d.MaximumFOp, arith_d.MaxSIOp, None),
    aten.minimum.default: (arith_d.MinimumFOp, arith_d.MinSIOp, None),
    aten.logical_and.default: (None, None, arith_d.AndIOp),
    aten.logical_or.default: (None, None, arith_d.OrIOp),
    aten.bitwise_or.Tensor: (None, arith_d.OrIOp, arith_d.OrIOp),
}

_ROUNDING = (arith_d.AddFOp, arith_d.MulFOp)
"""Combiners of floats that round."""


@lowers(reduce_ops._reduce)
def lower_reduce(ctx: BuildContext, node: torch.fx.Node) -> ir.Value:
    """``_reduce(combine_graph, x, dim, keep_dims, is_tuple_input)``."""
    graph_id, source, dim, keep_dims, is_tuple = _operands(node, "hl.reduce")
    if dim is None:
        raise UnsupportedOperationError("hl.reduce", reason="dim=None")
    known = _known_combiner(ctx, graph_id, source.meta["val"].dtype)
    value, dim, extent = _source(ctx, source, dim, known)
    if known is not None:
        result = _linalg_reduce(value, dim, *known)
    else:
        combine = _combine(ctx, graph_id)
        loop = scf_d.ForOp(
            ctx.index_const(1),
            ctx.as_index(extent),
            ctx.index_const(1),
            iter_args=[take(ctx, value, dim, ctx.index_const(0))],
        )
        with ir.InsertionPoint(loop.body):
            item = take(ctx, value, dim, loop.induction_variable)
            scf_d.YieldOp([combine(loop.inner_iter_args[0], item)])
        result = loop.results[0]
    if keep_dims:
        shape = list(ir.RankedTensorType(value.type).shape)
        shape[dim] = 1
        result = reshape(result, shape)
    return result


@lowers(scan_ops._associative_scan)
def lower_scan(ctx: BuildContext, node: torch.fx.Node) -> ir.Value:
    """``_associative_scan(combine_graph, x, dim, reverse, is_tuple_input)``."""
    graph_id, source, dim, reverse, _ = _operands(node, "hl.associative_scan")
    known = _known_combiner(ctx, graph_id, source.meta["val"].dtype)
    tile = ctx.get_value(source)
    value, dim, extent = _source(ctx, source, dim, known, all_lanes=not reverse)
    combine = _combine(ctx, graph_id)
    element_type = ir.RankedTensorType(value.type).element_type
    # The whole tile, not each slice: that is faster to compile and to run.
    value = emit.cast_tensor(value, _accumulation_type(element_type, known))
    value_type = ir.RankedTensorType(value.type)
    last = (
        extent - 1
        if isinstance(extent, int)
        else arith_d.SubIOp(extent, ctx.index_const(1)).result
    )
    first = ctx.as_index(last) if reverse else ctx.index_const(0)
    head = take(ctx, value, dim, first)
    out = emit.empty(emit.sizes(value), value_type.element_type)
    loop = scf_d.ForOp(
        ctx.index_const(1),
        ctx.as_index(extent),
        ctx.index_const(1),
        iter_args=[head, put(ctx, out, head, dim, first)],
    )
    with ir.InsertionPoint(loop.body):
        step = loop.induction_variable
        if reverse and isinstance(extent, int):
            d0 = ir.AffineDimExpr.get(0)
            position = affine_d.AffineApplyOp(
                ir.AffineMap.get(1, 0, [ir.AffineConstantExpr.get(extent - 1) - d0]),
                [step],
            ).result
        elif reverse:
            position = arith_d.SubIOp(last, step).result
        else:
            position = step
        acc, partial = loop.inner_iter_args
        item = take(ctx, value, dim, position)
        acc = combine(item, acc) if reverse else combine(acc, item)
        scf_d.YieldOp([acc, put(ctx, partial, acc, dim, position)])
    result = emit.cast_tensor(loop.results[1], element_type)
    shape = list(ir.RankedTensorType(tile.type).shape)
    if list(value_type.shape) == shape:
        return result
    return emit.pad_high(result, emit.sizes(result), shape)


def _accumulation_type(
    element_type: ir.Type, known: tuple[type, float] | None
) -> ir.Type:
    """The type that the combiner ``known`` accumulates elements in."""
    if is_narrow(element_type) and known is not None and known[0] in _ROUNDING:
        return ir.F32Type.get()
    return element_type


def _operands(node: torch.fx.Node, name: str) -> tuple:
    defaults = (None, None, None, False, False)
    graph_id, source, dim, flag, is_tuple = (*node.args, *defaults[len(node.args) :])
    if is_tuple:
        raise UnsupportedOperationError(name, reason="tuple inputs")
    return graph_id, source, dim, flag, is_tuple


def _source(
    ctx: BuildContext,
    source: torch.fx.Node,
    dim: int,
    known: tuple[type, float] | None,
    *,
    all_lanes: bool = False,
) -> tuple[ir.Value, int, emit.Size]:
    """``source``'s value, without the padding in ``dim`` unless ``all_lanes``, the dim
    from the front and its size. ``known``: the combiner with its neutral element."""
    value = ctx.get_value(source)
    dim %= ir.RankedTensorType(value.type).rank
    if not all_lanes:
        neutral = None if known is None else known[1]
        value = without_padding(ctx, source, [dim], neutral)
    return value, dim, emit.sizes(value)[dim]


def _combine(
    ctx: BuildContext, graph_id: int
) -> Callable[[ir.Value, ir.Value], ir.Value]:
    graph = ctx.host_function.device_ir.graphs[graph_id].graph

    def combine(lhs: ir.Value, rhs: ir.Value) -> ir.Value:
        (result,) = lower_subgraph(ctx, graph, [lhs, rhs])
        return result

    return combine


def _known_combiner(
    ctx: BuildContext, graph_id: int, dtype: torch.dtype
) -> tuple[type, float] | None:
    """The ``arith`` op and identity of a combine graph that is one known op of its
    two arguments, else ``None``."""
    nodes = list(ctx.host_function.device_ir.graphs[graph_id].graph.nodes)
    if len(nodes) != 4:
        return None
    lhs, rhs, op, output = nodes
    if (
        (lhs.op, rhs.op, op.op) != ("placeholder", "placeholder", "call_function")
        or op.target not in _ARITH
        or op.kwargs
        or len(op.args) != 2
        or set(op.args) != {lhs, rhs}
        or output.args[0] is not op
    ):
        return None
    float_op, int_op, bool_op = _ARITH[op.target]
    if dtype.is_floating_point:
        arith_op, info = float_op, None
    elif dtype == torch.bool:
        arith_op, info = bool_op, None
    elif dtype.is_signed and not dtype.is_complex:
        arith_op, info = int_op, torch.iinfo(dtype)
    else:
        return None
    if arith_op is None:
        return None
    if op.target is aten.maximum.default:
        return arith_op, -math.inf if info is None else info.min
    if op.target is aten.minimum.default:
        return arith_op, math.inf if info is None else info.max
    return arith_op, 1 if op.target in (
        aten.mul.Tensor,
        aten.logical_and.default,
    ) else 0


def _linalg_reduce(
    value: ir.Value, dim: int, arith_op: type, identity: float
) -> ir.Value:
    value_type = ir.RankedTensorType(value.type)
    element_type = value_type.element_type
    accumulate_type = _accumulation_type(element_type, (arith_op, identity))
    shape = [size for index, size in enumerate(emit.sizes(value)) if index != dim]
    init = emit.filled(shape, accumulate_type, identity)
    reduce = linalg_d.ReduceOp([init.type], [value], [init], [dim])
    body = reduce.regions[0].blocks.append(element_type, accumulate_type)
    with ir.InsertionPoint(body):
        # In the body, as nothing fuses a cast into a linalg.reduce.
        item, accumulator = body.arguments
        item = emit.cast_scalar(item, accumulate_type)
        linalg_d.YieldOp([arith_op(item, accumulator).result])
    return emit.cast_tensor(reduce.results[0], element_type)
