"""Tiles broadcast to the shape of a load or store."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlir.dialects import linalg as linalg_d
import mlir.ir as ir

from ..support import UnsupportedOperationError
from . import emit

if TYPE_CHECKING:
    from .slice_plan import SlicePlan


def mask_tile(mask: ir.Value, plan: SlicePlan) -> ir.Value:
    """The boolean tile ``mask`` broadcast to the value ``plan`` loads or stores, as
    torch does (its dims are the last ones); as it is for a single element."""
    shape, target = list(ir.RankedTensorType(mask.type).shape), plan.value_shape()
    if shape == target or not target:
        return mask
    first = len(target) - len(shape)
    if first < 0 or any(
        size not in (1, extent)
        for size, extent in zip(shape, target[max(first, 0) :], strict=True)
    ):
        raise UnsupportedOperationError(
            "extra_mask", reason=f"its shape {shape} doesn't broadcast to {target}"
        )
    i1 = ir.IntegerType.get_signless(1)
    return broadcast(
        mask, emit.empty(plan.value_tile_sizes(), i1), list(range(first, len(target)))
    )


def broadcast(value: ir.Value, dest: ir.Value, dest_dims: list[int]) -> ir.Value:
    """``dest`` overwritten by ``value`` broadcast along its size-1 dims and cast to
    ``dest``'s dtype; value dim ``j`` is ``dest`` dim ``dest_dims[j]``."""
    dest_type = ir.RankedTensorType(dest.type)
    rank = dest_type.rank
    value_map = ir.AffineMap.get(
        rank,
        0,
        [
            ir.AffineConstantExpr.get(0) if size == 1 else ir.AffineDimExpr.get(dim)
            for size, dim in zip(
                ir.RankedTensorType(value.type).shape, dest_dims, strict=True
            )
        ],
    )
    parallel = ir.Attribute.parse("#linalg.iterator_type<parallel>")
    generic = linalg_d.GenericOp(
        [dest_type],
        [value],
        [dest],
        ir.ArrayAttr.get(
            [
                ir.AffineMapAttr.get(value_map),
                ir.AffineMapAttr.get(ir.AffineMap.get_identity(rank)),
            ]
        ),
        ir.ArrayAttr.get([parallel] * rank),
    )
    element_type = dest_type.element_type
    body = generic.regions[0].blocks.append(
        ir.RankedTensorType(value.type).element_type, element_type
    )
    with ir.InsertionPoint(body):
        linalg_d.YieldOp([emit.cast_scalar(body.arguments[0], element_type)])
    return generic.result
