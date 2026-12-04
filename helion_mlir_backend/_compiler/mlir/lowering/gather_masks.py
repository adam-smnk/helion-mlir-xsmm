"""Which lanes of a gather (``hl.load(w, [idx[t]], extra_mask=m)``) access anything.

The others may hold any position, e.g. a sentinel far outside of the tensor: nothing is
read where they point to. They are those whose mask is false, for every real element if
it isn't only over the lanes, and those past a partial tile's end. The positions of the
active lanes aren't checked here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlir.dialects import arith as arith_d
from mlir.dialects import linalg as linalg_d
import mlir.ir as ir
import torch

from . import emit
from .padding import masked

if TYPE_CHECKING:
    from ..build_context import BuildContext
    from .slice_plan import SlicePlan

_PARALLEL = "#linalg.iterator_type<parallel>"
_REDUCTION = "#linalg.iterator_type<reduction>"


def safe_index(
    ctx: BuildContext,
    node: torch.fx.Node,
    plan: SlicePlan,
    dimension: int,
    extra_mask: object,
) -> ir.Value:
    """The index tile of ``plan``'s ``dimension`` in the load ``node``, with 0 in the
    lanes that access nothing: masked-off ones and the padding of partial tiles."""
    index = plan.dims[dimension].index
    index_node = [item for item in node.args[1] if item is not None][dimension]
    in_padding = masked(ctx, index_node, list(range(index_node.meta["val"].ndim)), 0)
    if in_padding is not None:
        index = in_padding
    if extra_mask is None:
        return index
    active = active_lanes(ctx, node, plan, dimension, extra_mask)
    index_type = ir.RankedTensorType(index.type)
    identity = ir.AffineMap.get_identity(index_type.rank)
    select = _generic(
        [active, index],
        emit.empty(emit.sizes(index), index_type.element_type),
        [identity] * 3,
        index_type.rank,
    )
    with ir.InsertionPoint(select.regions[0].blocks[0]):
        is_active, position, _ = select.regions[0].blocks[0].arguments
        zero = emit.constant(index_type.element_type, 0)
        linalg_d.YieldOp([arith_d.select(is_active, position, zero)])
    return select.result


def active_lanes(
    ctx: BuildContext,
    node: torch.fx.Node,
    plan: SlicePlan,
    dimension: int,
    extra_mask: object,
) -> ir.Value:
    """Where ``extra_mask``, broadcast to the loaded value, is true for some real element
    of a lane: an ``i1`` tile of the index tile's shape."""
    index = plan.dims[dimension].index
    sizes = emit.sizes(index)
    lanes, others, rank = _value_dims(node, plan, dimension)
    mask = ctx.get_value(extra_mask) if _is_node(extra_mask) else extra_mask
    i1 = ir.IntegerType.get_signless(1)
    is_tile = isinstance(mask, ir.Value) and isinstance(mask.type, ir.RankedTensorType)
    shape = list(ir.RankedTensorType(mask.type).shape) if is_tile else []

    # The mask's dims: along the lanes, reduced over, or broadcast (size 1).
    loops, reduced, exprs = len(sizes), {}, []
    for dim, size in enumerate(shape, rank - len(shape)):
        if size == 1:
            exprs.append(ir.AffineConstantExpr.get(0))
        elif dim in lanes:
            exprs.append(ir.AffineDimExpr.get(lanes.index(dim)))
        else:
            reduced[loops] = others[dim]
            exprs.append(ir.AffineDimExpr.get(loops))
            loops += 1
    maps = [ir.AffineMap.get(loops, 0, exprs)] if is_tile else []
    maps.append(
        ir.AffineMap.get(loops, 0, [ir.AffineDimExpr.get(d) for d in range(len(sizes))])
    )
    init = emit.filled(sizes, i1, 0) if reduced else emit.empty(sizes, i1)
    generic = _generic([mask] if is_tile else [], init, maps, len(sizes), len(reduced))
    body = generic.regions[0].blocks[0]
    with ir.InsertionPoint(body):
        value = body.arguments[0] if is_tile else _scalar_mask(mask)
        for loop, extent in reduced.items():
            # A computed mask may be true in the padding.
            if isinstance(extent, ir.Value):
                real = arith_d.cmpi(
                    arith_d.CmpIPredicate.ult, linalg_d.IndexOp(loop).result, extent
                )
                value = arith_d.andi(value, real)
        if reduced:
            value = arith_d.ori(value, body.arguments[-1])
        linalg_d.YieldOp([value])
    return generic.result


def _value_dims(
    node: torch.fx.Node, plan: SlicePlan, dimension: int
) -> tuple[list[int], dict[int, emit.Size], int]:
    """Of the loaded value with the index's ``None`` axes: the dims of the index tile, the
    real sizes of the other ones, and the rank."""
    items = list(node.args[1])
    items += [slice(None)] * (len(plan.dims) - sum(item is not None for item in items))
    lanes: list[int] = []
    others: dict[int, emit.Size] = {}
    rank, dims = 0, iter(enumerate(plan.dims))
    for item in items:
        if item is None:
            rank += 1
            continue
        position, dim = next(dims)
        if position == dimension:
            count = item.meta["val"].dim()
            lanes = list(range(rank, rank + count))
            rank += count
        elif not dim.reduces:
            others[rank] = dim.size
            rank += 1
    return lanes, others, rank


def _is_node(value: object) -> bool:
    return isinstance(value, torch.fx.Node)


def _scalar_mask(mask: object) -> ir.Value:
    if isinstance(mask, ir.Value):
        return mask
    return emit.constant(ir.IntegerType.get_signless(1), int(bool(mask)))


def _generic(
    inputs: list[ir.Value],
    init: ir.Value,
    maps: list[ir.AffineMap],
    parallel: int,
    reductions: int = 0,
) -> linalg_d.GenericOp:
    """A ``linalg.generic`` with an empty body block."""
    iterators = [_PARALLEL] * parallel + [_REDUCTION] * reductions
    generic = linalg_d.GenericOp(
        [init.type],
        inputs,
        [init],
        ir.ArrayAttr.get(list(map(ir.AffineMapAttr.get, maps))),
        ir.ArrayAttr.get(list(map(ir.Attribute.parse, iterators))),
    )
    generic.regions[0].blocks.append(
        *(ir.RankedTensorType(value.type).element_type for value in [*inputs, init])
    )
    return generic
