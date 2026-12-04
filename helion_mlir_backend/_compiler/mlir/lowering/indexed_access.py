"""Loads and stores by an index tensor of one dim, one lane after the other.

``x[idx[t], u]``, ``out[idx[t], u] = v``, ``out[r, idx[t]] = v``: each element of the
index tensor is a *lane* of the access, next to scalars, tiles and slices; scalars may be
read from a tensor too (``out[idx[r], t] = v``).

Among stored lanes of one position the last one's value stays. Lanes past a partial
tile's end, where the mask is false, or outside of the dim (:mod:`.tensor_positions`)
don't store. A load reads the tensor as it was before the statement's store:
``x[idx] = x[idx] + v`` adds one of the values of a repeated position.
"""

from __future__ import annotations

from dataclasses import replace
import functools
from typing import TYPE_CHECKING

from mlir.dialects import arith as arith_d
from mlir.dialects import linalg as linalg_d
from mlir.dialects import scf as scf_d
from mlir.dialects import tensor as tensor_d
import mlir.ir as ir

from ..support import UnsupportedOperationError
from . import emit
from . import tensor_positions
from .slice_plan import SlicePlan

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..build_context import BuildContext
    from .slice_plan import DimSlice


def _the_lanes(plan: SlicePlan) -> int | None:
    """The dim indexed by a tensor of one dim, if any."""
    lanes = plan.lanes()
    if len(lanes) > 1:
        raise UnsupportedOperationError(
            "an access with several index tensors",
            reason="only one index tensor of one dim is supported, next to scalars",
            alternatives=["a block size of 1 and tile.begin for the other dims"],
        )
    return lanes[0] if lanes else None


def _value_dim(plan: SlicePlan, dim: int) -> int:
    """The dim of the loaded or stored value that is the tensor's ``dim``."""
    return dim - sum(1 for reduced in plan.reduced_dims() if reduced < dim)


def _padded_dims(ctx: BuildContext, plan: SlicePlan) -> dict[int, ir.Value]:
    """The value's dims that may be partial, with their real sizes."""
    kept = [dim for dim in plan.dims if not dim.reduces]
    return {
        i: ctx.as_index(dim.size)
        for i, dim in enumerate(kept)
        if not ir.ShapedType.is_dynamic_size(dim.tile)
        and (isinstance(dim.size, ir.Value) or dim.size != dim.tile)
    }


# --- loads ------------------------------------------------------------------------


def gather_rows(
    ctx: BuildContext,
    tensor: ir.Value,
    plan: SlicePlan,
    dimension: int,
    lane_dim: int,
    lanes: ir.Value | None,
    mask: ir.Value | None,
) -> ir.Value:
    """A gather along an outer dim, one slice of the other dims per index: as one op over
    all elements, it would look up the index for each of them.

    ``lane_dim``: the loaded value's dim of the index; ``lanes``: how many of the index
    are real, if not all. 0 past the real part of every dim. ``mask``: which lanes are
    needed, if not all; the others hold anything."""
    index = plan.dims[dimension].index
    (count,) = emit.sizes(index)
    tile_sizes, extents = plan.value_tile_sizes(), plan.value_sizes()
    tile_sizes[lane_dim], extents[lane_dim] = count, 1
    partial = lanes is not None or bool(_padded_dims(ctx, plan).keys() - {lane_dim})
    element_type = ir.RankedTensorType(tensor.type).element_type
    init = (
        emit.filled(tile_sizes, element_type, 0)
        if partial
        else emit.empty(tile_sizes, element_type)
    )
    loop = scf_d.ForOp(
        ctx.index_const(0),
        ctx.as_index(count if lanes is None else lanes),
        ctx.index_const(1),
        iter_args=[init],
    )
    with ir.InsertionPoint(loop.body):
        lane = loop.induction_variable
        (tile,) = loop.inner_iter_args

        def with_row() -> ir.Value:
            raw = tensor_d.ExtractOp(index, [lane]).result
            offset = tensor_positions.nearest_inside(
                emit.cast_scalar(raw, ir.IndexType.get()),
                ctx.as_index(plan.dims[dimension].extent),
            )
            dims = list(plan.dims)
            dims[dimension] = replace(dims[dimension], offset=offset, size=1, tile=1)
            starts = [ctx.index_const(0)] * len(extents)
            starts[lane_dim] = lane
            row = _drop_reduced(tensor, SlicePlan(dims))
            return emit.insert_slice(row, tile, starts, extents)

        needed = None if mask is None else tensor_d.ExtractOp(mask, [lane]).result
        scf_d.YieldOp([_only_if(needed, with_row, tile)])
    return loop.results[0]


def _drop_reduced(tensor: ir.Value, plan: SlicePlan) -> ir.Value:
    """The slice ``plan`` selects of ``tensor``, unpadded, without its reduced dims."""
    piece = emit.extract_slice(tensor, plan.offsets(), plan.sizes())
    reduced = set(plan.reduced_dims())
    if not reduced:
        return piece
    piece_type = ir.RankedTensorType(piece.type)
    shape = [size for i, size in enumerate(piece_type.shape) if i not in reduced]
    return tensor_d.CollapseShapeOp(
        ir.RankedTensorType.get(shape, piece_type.element_type),
        piece,
        emit.reassociation(piece_type.rank, reduced),
    ).result


# --- stores -----------------------------------------------------------------------


def store(
    ctx: BuildContext,
    state: ir.Value,
    plan: SlicePlan,
    value: ir.Value,
    mask: ir.Value | None,
) -> ir.Value:
    """``state`` with ``value`` stored at ``plan``, whose shape and the dtype of
    ``state`` it has (a scalar for a single element); ``mask`` has its shape."""
    lanes = _the_lanes(plan)

    def write() -> ir.Value:
        if lanes is not None:
            return _store_lanes(ctx, state, plan, lanes, value, mask)
        return _store_slice(ctx, state, plan, value, mask)

    insides = plan.insides()
    inside = functools.reduce(arith_d.andi, insides) if insides else None
    return _only_if(inside, write, state)


def _only_if(
    condition: ir.Value | None, update: Callable[[], ir.Value], old: ir.Value
) -> ir.Value:
    """``update()`` of the tensor ``old`` where ``condition`` holds, else ``old``."""
    if condition is None:
        return update()
    if_op = scf_d.IfOp(condition, [old.type], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        scf_d.YieldOp([update()])
    with ir.InsertionPoint(if_op.else_block):
        scf_d.YieldOp([old])
    return if_op.results[0]


def _store_slice(
    ctx: BuildContext,
    state: ir.Value,
    plan: SlicePlan,
    value: ir.Value,
    mask: ir.Value | None,
) -> ir.Value:
    """The real part of ``value``, where ``mask`` holds."""
    if not plan.value_shape():
        stores = None if mask is None else tensor_positions.scalar_of(ctx, mask)
        return _insert_element(state, plan.offsets(), value, stores)
    zeros = [ctx.index_const(0)] * len(plan.value_shape())
    sizes = plan.value_sizes()
    return _insert_where(
        state,
        plan.offsets(),
        plan.sizes(),
        emit.extract_slice(value, zeros, sizes),
        None if mask is None else emit.extract_slice(mask, zeros, sizes),
    )


def _insert_element(
    state: ir.Value, offsets: list[ir.Value], value: ir.Value, stores: ir.Value | None
) -> ir.Value:
    return _only_if(
        stores, lambda: tensor_d.InsertOp(value, state, offsets).result, state
    )


def _insert_where(
    state: ir.Value,
    offsets: list[ir.Value],
    sizes: list[emit.Size],
    piece: ir.Value,
    mask: ir.Value | None,
) -> ir.Value:
    """``piece`` inserted into ``state``, where ``mask`` holds; both may lack unit dims
    of the slice."""
    if mask is None:
        return emit.insert_slice(piece, state, offsets, sizes)
    piece_type = ir.RankedTensorType(piece.type)
    current = emit.extract_slice(state, offsets, sizes, list(piece_type.shape))
    identity = ir.AffineMapAttr.get(ir.AffineMap.get_identity(piece_type.rank))
    parallel = ir.Attribute.parse("#linalg.iterator_type<parallel>")
    generic = linalg_d.GenericOp(
        [piece_type],
        [mask, piece],
        [current],
        ir.ArrayAttr.get([identity] * 3),
        ir.ArrayAttr.get([parallel] * piece_type.rank),
    )
    element_type = piece_type.element_type
    body = generic.regions[0].blocks.append(
        ir.IntegerType.get_signless(1), element_type, element_type
    )
    with ir.InsertionPoint(body):
        linalg_d.YieldOp([arith_d.select(*body.arguments)])
    return emit.insert_slice(generic.result, state, offsets, sizes)


def _store_lanes(
    ctx: BuildContext,
    state: ir.Value,
    plan: SlicePlan,
    lanes: int,
    value: ir.Value,
    mask: ir.Value | None,
) -> ir.Value:
    """One lane after the other: an element, or the slice of the other dims."""
    indexed: DimSlice = plan.dims[lanes]
    lane_dim = _value_dim(plan, lanes)
    loop = scf_d.ForOp(
        ctx.index_const(0),
        ctx.as_index(indexed.size),
        ctx.index_const(1),
        iter_args=[state],
    )
    with ir.InsertionPoint(loop.body):
        lane = loop.induction_variable
        (dest,) = loop.inner_iter_args
        raw = tensor_d.ExtractOp(indexed.index, [lane]).result
        offset = emit.cast_scalar(raw, ir.IndexType.get())
        inside = tensor_positions.is_inside(offset, ctx.as_index(indexed.extent))
        offsets, sizes = plan.offsets(), plan.sizes()
        offsets[lanes], sizes[lanes] = offset, 1
        single = len(plan.value_shape()) == 1

        def piece(tile: ir.Value | None) -> ir.Value | None:
            """This lane's part of ``tile``, without padding."""
            if tile is None:
                return None
            if single:
                return tensor_d.ExtractOp(tile, [lane]).result
            starts = [ctx.index_const(0)] * len(plan.value_shape())
            extents = plan.value_sizes()
            starts[lane_dim], extents[lane_dim] = lane, 1
            return emit.extract_slice(tile, starts, extents)

        def with_lane() -> ir.Value:
            if single:
                return _insert_element(dest, offsets, piece(value), piece(mask))
            return _insert_where(dest, offsets, sizes, piece(value), piece(mask))

        scf_d.YieldOp([_only_if(inside, with_lane, dest)])
    return loop.results[0]
