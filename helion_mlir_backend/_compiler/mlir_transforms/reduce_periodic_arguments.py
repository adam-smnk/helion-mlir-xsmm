"""``reduce_periodic_arguments``: f32 sines and cosines of the argument less its whole
periods, before MLIR approximates them.

MLIR's approximation subtracts multiples of pi/2 itself, but with one f32 constant for it
and a rounded product: the error grows with the argument, and for large ones the result
isn't even between -1 and 1. Here, 2 pi has three f32 constants, whose products are
subtracted by fused operations: the error stays below 1e-6 up to 2**26 and below 1e-3 up
to 2**36. Beyond that, where torch still has a result, and for infinities it is NaN.

Not needed any more once ``SinAndCosApproximation`` (MLIR's ``PolynomialApproximation``)
subtracts its multiples of pi/2 in several parts itself."""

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

_PERIOD = (6.2831854820251465, -1.7484555314695172e-07, -6.860498364199633e-15)
"""2 pi as a sum of f32 numbers."""
_LARGEST = 2.0**36
"""The absolute error is below 1e-6 up to 2**26, then grows with the argument, to 1e-3
here. Beyond, the count of periods has no meaning."""


def _approximated(kind: type, x: ir.Value) -> ir.Value:
    """``kind`` of the reduced argument's absolute value: MLIR shifts a negative one by a
    quarter period, which loses all digits of the sine of a small one."""
    rest = _reduced(x)
    result = kind(math.absf(rest)).result
    if kind is math.CosOp:
        return result
    return arith.mulf(result, math.copysign(f32_constant(x.type, 1.0), rest))


def _reduced(x: ir.Value) -> ir.Value:
    per_period = f32_constant(x.type, 1.0 / sum(_PERIOD))
    half = f32_constant(x.type, 0.5)
    periods = math.floor(math.fma(x, per_period, half))
    less = arith.negf(periods)
    rest = x
    for part in _PERIOD:
        rest = math.fma(less, f32_constant(x.type, part), rest)
    counted = arith.cmpf(
        arith.CmpFPredicate.OLE, math.absf(x), f32_constant(x.type, _LARGEST)
    )
    return arith.select(counted, rest, f32_constant(x.type, float("nan")))


@transform_op(modifies_payload=True)
class ReducePeriodicArgumentsOp(
    HelionTransformDialect.Operation, name="reduce_periodic_arguments"
):
    """Give every ``math.sin`` and ``math.cos`` of f32 (or a vector of it) in the target
    its argument less whole periods, within about [-pi, pi], and NaN beyond
    +-2**36. Those of bf16 and f16 are computed so in f32."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "ReducePeriodicArgumentsOp",
        rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for kind in (math.SinOp, math.CosOp):
            for function in payload_ops(state, op.target, kind):
                x = function.operand
                wide = type_in_f32(x.type)
                if wide is None:
                    continue
                with ir.InsertionPoint(function), function.location:
                    if wide == x.type:
                        result = _approximated(kind, x)
                    else:
                        result = _approximated(kind, arith.extf(wide, x))
                        result = arith.truncf(x.type, result)
                rewriter.replace_op(function, [result])
        return DiagnosedSilenceableFailure.Success


def reduce_periodic_arguments(target: ir.Value) -> ReducePeriodicArgumentsOp:
    """snake_case wrapper to create a ReducePeriodicArgumentsOp."""
    return ReducePeriodicArgumentsOp(target=target)
