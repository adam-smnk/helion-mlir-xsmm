"""Positions read from a tensor may lie outside of the dim they index. As in Helion's
reference mode, a load then takes the nearest one inside, a load with an ``extra_mask``
gives 0, and a store is skipped. A negative position is outside: it doesn't count from
the end."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlir.dialects import arith as arith_d
from mlir.dialects import tensor as tensor_d
import mlir.ir as ir

from ..support import UnsupportedOperationError
from . import emit

if TYPE_CHECKING:
    import torch

    from ..build_context import BuildContext


def nearest_inside(position: ir.Value, extent: ir.Value) -> ir.Value:
    """Both of one integer type or ``index``."""
    one, zero = (emit.constant(position.type, value) for value in (1, 0))
    last = arith_d.subi(extent, one)
    return arith_d.maxsi(arith_d.minsi(position, last), zero)


def is_inside(position: ir.Value, extent: ir.Value) -> ir.Value:
    return arith_d.cmpi(arith_d.CmpIPredicate.ult, position, extent)


def window(
    begin: ir.Value, count: ir.Value, extent: ir.Value, tile: int
) -> tuple[ir.Value, ir.Value]:
    """Offset and size of the part inside of a tile's ``count`` elements from ``begin``;
    none if it begins before the dim."""
    zero = emit.constant(ir.IndexType.get(), 0)
    before = arith_d.cmpi(arith_d.CmpIPredicate.slt, begin, zero)
    offset = arith_d.minsi(arith_d.maxsi(begin, zero), extent)
    size = arith_d.minsi(count, arith_d.subi(extent, offset))
    # The tile's static size, evident to what vectorizes ops of this size.
    bounds = [ir.AffineConstantExpr.get(tile), ir.AffineDimExpr.get(0)]
    return offset, emit.affine_min(bounds, [arith_d.select(before, zero, size)])


def scalar_of(ctx: BuildContext, value: ir.Value) -> ir.Value:
    """The element of a tensor of one; ``value`` itself if it's a scalar."""
    if not isinstance(value.type, ir.RankedTensorType):
        return value
    zeros = [ctx.index_const(0)] * ir.RankedTensorType(value.type).rank
    return tensor_d.ExtractOp(value, zeros).result


def require_integers(index: torch.fx.Node) -> None:
    import torch

    dtype = index.meta["val"].dtype
    if dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise UnsupportedOperationError(
            "a tensor index",
            reason=f"positions must be signed integers, not {dtype}",
            alternatives=["torch.where or hl.store(..., extra_mask=...) for a mask"],
        )
