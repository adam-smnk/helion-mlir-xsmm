"""``expand_atan2``: f32 ``math.atan2`` as an ``math.atan`` of the quotient of absolute
values, before MLIR approximates both.

MLIR's approximation of ``atan2`` gives NaN at (0, 0) and for two infinities, and ignores
the sign of a zero ``y``, where the angle is -pi or pi. Here, a quotient of equal numbers
is 1, or 0 for zeros, and the signs of both operands choose the quadrant. The error is
that of the approximated ``atan``.

Not needed any more once ``Atan2Approximation`` (MLIR's ``PolynomialApproximation``) has
these angles."""

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import math
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import f32_constant
from .utils import payload_ops
from .utils import type_in_f32


def _expanded(y: ir.Value, x: ir.Value) -> ir.Value:
    def constant(value: float) -> ir.Value:
        return f32_constant(x.type, value)

    equal, less = arith.CmpFPredicate.OEQ, arith.CmpFPredicate.OLT
    zero, one = constant(0.0), constant(1.0)
    above, beside = math.absf(y), math.absf(x)
    of_equals = arith.select(arith.cmpf(equal, above, zero), zero, one)
    quotient = arith.select(
        arith.cmpf(equal, above, beside), of_equals, arith.divf(above, beside)
    )
    angle = math.atan(quotient)
    left = arith.cmpf(less, math.copysign(one, x), zero)
    angle = arith.select(left, arith.subf(constant(3.1415927410125732), angle), angle)
    return math.copysign(angle, y)


@transform_op(modifies_payload=True)
class ExpandAtan2Op(HelionTransformDialect.Operation, name="expand_atan2"):
    """Replace every ``math.atan2`` of f32, bf16 or f16 (or vectors of them) in the target
    by an f32 ``math.atan`` and selects of the quadrant."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "ExpandAtan2Op",
        rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for function in payload_ops(state, op.target, math.Atan2Op):
            y, x = function.lhs, function.rhs
            wide = type_in_f32(x.type)
            if wide is None:
                continue
            with ir.InsertionPoint(function), function.location:
                if wide == x.type:
                    result = _expanded(y, x)
                else:
                    result = _expanded(arith.extf(wide, y), arith.extf(wide, x))
                    result = arith.truncf(x.type, result)
            rewriter.replace_op(function, [result])
        return DiagnosedSilenceableFailure.Success


def expand_atan2(target: ir.Value) -> ExpandAtan2Op:
    """snake_case wrapper to create an ExpandAtan2Op."""
    return ExpandAtan2Op(target=target)
