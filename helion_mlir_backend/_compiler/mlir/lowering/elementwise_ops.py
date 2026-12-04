"""Direct elementwise lowerings that torch-mlir helpers cannot express."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import helion.language._gelu_tanh_approx as gelu_ops
from mlir.dialects import arith as arith_d
from mlir.dialects import linalg as linalg_d
from mlir.dialects import math as math_d
import mlir.ir as ir
import torch

from ..aten_bridge import original_args
from ..aten_bridge.narrow_floats import NARROW_FLOATS
from ..support import UnsupportedOperationError
from ..support import torch_dtype_to_mlir
from . import emit
from .padding import PRODUCTS
from .registry import NOT_APPLICABLE
from .registry import lowers

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..build_context import BuildContext

aten = torch.ops.aten
_F = arith_d.CmpFPredicate

_BINARY_KINDS = {
    aten.add.Tensor: "add",
    aten.sub.Tensor: "sub",
    aten.mul.Tensor: "mul",
    aten.div.Tensor: "div",
}


@lowers(aten.mul.Tensor, aten.mul.Scalar, aten.div.Tensor, aten.div.Scalar)
def lower_narrow_scaling(ctx: BuildContext, node: torch.fx.Node) -> object:
    """``x * number`` and ``x / number`` with a result narrower than f32, for a number that
    its type may not hold. torch takes the number itself, unlike for sums."""
    dtype = node.meta["val"].dtype
    if dtype not in NARROW_FLOATS:
        return NOT_APPLICABLE
    product = node.target in PRODUCTS
    operands = original_args(node)[0][:2]
    if not any(_may_round(ctx, x, dtype) for x in operands[0 if product else 1 :]):
        return NOT_APPLICABLE
    op = arith_d.mulf if product else arith_d.divf
    return in_result_type(ctx, node, op, exact_numbers=True)


def _may_round(ctx: BuildContext, operand: object, dtype: torch.dtype) -> bool:
    """Whether ``operand`` is a runtime scalar, or a number that ``dtype`` doesn't hold."""
    if isinstance(operand, torch.fx.Node):
        value = ctx.get_value(operand)
        return value is not None and not _is_tensor(value)
    return torch.tensor(operand, dtype=dtype).item() != operand


@lowers(*_BINARY_KINDS)
def lower_scalar_binary(ctx: BuildContext, node: torch.fx.Node) -> object:
    """``tensor <op> scalar`` where the scalar is an MLIR scalar value.

    Covers tile positions (``tile.begin`` and friends) and ``hl.grid`` indices,
    which reach codegen as ``index`` scalars; torch-mlir cannot import an index
    scalar as the second operand of a ``.Tensor`` overload.
    """
    args = list(node.args)
    alpha = args[2] if len(args) > 2 else node.kwargs.get("alpha", 1)
    if len(args) < 2 or alpha != 1:
        return NOT_APPLICABLE
    values = [
        ctx.get_value(arg) if isinstance(arg, torch.fx.Node) else None
        for arg in args[:2]
    ]
    tensor_index = next(
        (i for i in (0, 1) if values[i] is not None and _is_tensor(values[i])), None
    )
    scalar_index = next(
        (i for i in (0, 1) if values[i] is not None and not _is_tensor(values[i])),
        None,
    )
    if tensor_index is None or scalar_index is None:
        return NOT_APPLICABLE

    tensor_value = values[tensor_index]
    tensor_type = ir.RankedTensorType(tensor_value.type)
    element_type = tensor_type.element_type
    if torch_dtype_to_mlir(node.meta["val"].dtype) != element_type:
        return NOT_APPLICABLE  # type promotion: left to the helper
    scalar = emit.cast_scalar(values[scalar_index], element_type)
    if scalar is None:
        return NOT_APPLICABLE

    shape = emit.sizes(tensor_value)
    splat = linalg_d.fill(scalar, outs=[emit.empty(shape, element_type)])
    lhs, rhs = (tensor_value, splat) if tensor_index == 0 else (splat, tensor_value)
    kind = getattr(linalg_d.ElementwiseKind, _BINARY_KINDS[node.target])
    return linalg_d.elementwise(
        lhs, rhs, outs=[emit.empty(shape, element_type)], kind=kind
    )


@lowers(
    aten.alias.default,
    aten.detach.default,
    aten.clone.default,
    aten.lift_fresh_copy.default,
)
def lower_passthrough(ctx: BuildContext, node: torch.fx.Node) -> object:
    """Value-semantics aliases: tensors are immutable SSA values."""
    source = node.args[0] if node.args else None
    value = ctx.get_value(source) if isinstance(source, torch.fx.Node) else None
    return NOT_APPLICABLE if value is None else value


def in_result_type(
    ctx: BuildContext,
    node: torch.fx.Node,
    op: Callable[..., ir.Value],
    *,
    operands: int = 2,
    exact_numbers: bool = False,
) -> object:
    """``op``, a function of scalars, over the node's first ``operands`` arguments (tiles,
    runtime scalars and numbers) as torch computes it: in the result's type, which it
    converts them to, and for one narrower than f32 in f32, rounded once. With
    ``exact_numbers``, numbers and runtime scalars aren't rounded to the narrow type
    first."""
    result_type = torch_dtype_to_mlir(node.meta["val"].dtype)
    narrow = isinstance(result_type, ir.FloatType) and result_type.width < 32
    wide = ir.F32Type.get() if narrow else result_type
    values = [
        ctx.get_value(operand) if isinstance(operand, torch.fx.Node) else operand
        for operand in original_args(node)[0][:operands]
    ]
    if any(value is None for value in values):
        raise UnsupportedOperationError(
            str(node.target), reason="an operand has no lowered value"
        )
    tiles = [v for v in values if isinstance(v, ir.Value) and _is_tensor(v)]
    if not tiles:
        return NOT_APPLICABLE

    def element(arguments: list[ir.Value]) -> ir.Value:
        remaining = iter(arguments)

        def operand(value: object) -> ir.Value:
            if not isinstance(value, ir.Value):
                number = emit.constant(wide if exact_numbers else result_type, value)
                return emit.cast_scalar(number, wide)
            if exact_numbers and not _is_tensor(value):
                return emit.cast_scalar(value, wide)
            scalar = next(remaining) if _is_tensor(value) else value
            return emit.cast_scalar(emit.cast_scalar(scalar, result_type), wide)

        return emit.cast_scalar(op(*map(operand, values)), result_type)

    return emit.elementwise(tiles, result_type, element)


@lowers(gelu_ops._gelu_erf)
def lower_gelu_erf(ctx: BuildContext, node: torch.fx.Node) -> object:
    """Helion's single-node exact GELU, as the ``aten.gelu`` helper it stands for."""
    from ..aten_bridge import call_helper

    return call_helper(
        ctx, node, aten.gelu.default, (node.args[0],), {"approximate": "none"}
    )


@lowers(gelu_ops._gelu_tanh_approx)
def lower_gelu_tanh(ctx: BuildContext, node: torch.fx.Node) -> object:
    """``x / 2 * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x**3)))``, the tanh GELU.
    torch-mlir's has 22/7 for pi."""

    def element(x: ir.Value) -> ir.Value:
        def constant(value: float) -> ir.Value:
            return emit.constant(x.type, value)

        cube = arith_d.mulf(arith_d.mulf(x, x), x)
        inner = arith_d.addf(x, arith_d.mulf(constant(0.044715), cube))
        tanh = math_d.tanh(arith_d.mulf(constant(math.sqrt(2.0 / math.pi)), inner))
        half = arith_d.mulf(constant(0.5), x)
        return arith_d.mulf(half, arith_d.addf(constant(1.0), tanh))

    return in_result_type(ctx, node, element, operands=1)


@lowers(aten.pow.Tensor_Scalar)
def lower_constant_power(ctx: BuildContext, node: torch.fx.Node) -> object:
    """``x ** -n`` of floats for an integer ``n`` as ``1 / x ** n``, and ``x ** 0.5`` and
    ``x ** -0.5`` as roots, like torch. MLIR expands the helper's integer power to a
    reciprocal that is -inf for either sign of 0, and its root takes -0.0 for 0.0 and
    -inf for inf. The first is fixed in llvm-project 41bf429c636fe: with bindings from
    there on, only the roots are needed."""
    exponent = original_args(node)[0][1]
    if not node.meta["val"].dtype.is_floating_point or not isinstance(
        exponent, (int, float)
    ):
        return NOT_APPLICABLE
    negative = -(2**31) < exponent < 0 and float(exponent).is_integer()
    root = abs(exponent) == 0.5
    if not (negative or root):
        return NOT_APPLICABLE

    def element(x: ir.Value) -> ir.Value:
        one = emit.constant(x.type, 1.0)
        if root:
            x = math_d.sqrt(x)
            return x if exponent > 0 else arith_d.divf(one, x)
        if exponent != -1:
            i64 = ir.IntegerType.get_signless(64)
            x = math_d.fpowi(x, emit.constant(i64, -int(exponent)))
        return arith_d.divf(one, x)

    return in_result_type(ctx, node, element, operands=1)


def _floor_divide(x: ir.Value, divisor: ir.Value) -> ir.Value:
    """The exact quotient rounded down, where the type holds all integers of its size
    (below 2**24 in f32), else within half a unit in the last place of it. torch's can be
    one off in both cases. Zeros, infinities and NaN as torch.

    ``x / divisor`` can round up to an integer above it, so that its floor is one too
    large: then ``x - floor * divisor``, exact in its sign from an fma, has the other sign
    than the divisor."""

    def constant(value: float) -> ir.Value:
        return emit.constant(x.type, value)

    def compare(predicate: int, lhs: ir.Value, rhs: ir.Value) -> ir.Value:
        return arith_d.cmpf(predicate, lhs, rhs)

    infinity = constant(math.inf)
    quotient = arith_d.divf(x, divisor)
    floor = math_d.floor(quotient)
    rest = math_d.fma(arith_d.negf(floor), divisor, x)
    # 0 * inf is NaN, but nothing is left of x.
    by_infinity = compare(_F.OEQ, math_d.absf(divisor), infinity)
    rest = arith_d.select(by_infinity, x, rest)
    zero = constant(0.0)
    positive = compare(_F.OGT, divisor, zero)
    above = arith_d.select(
        positive, compare(_F.OLT, rest, zero), compare(_F.OGT, rest, zero)
    )
    floor = arith_d.select(above, arith_d.subf(floor, constant(1.0)), floor)
    infinite = compare(_F.OEQ, math_d.absf(x), infinity)
    floor = arith_d.select(infinite, constant(math.nan), floor)
    return arith_d.select(compare(_F.OEQ, divisor, zero), quotient, floor)


@lowers(aten.div.Tensor_mode, aten.div.Scalar_mode)
def lower_float_floor_division(ctx: BuildContext, node: torch.fx.Node) -> object:
    """``x // y`` with a float result."""
    floor = node.kwargs.get("rounding_mode") == "floor"
    if not floor or not node.meta["val"].dtype.is_floating_point:
        return NOT_APPLICABLE
    return in_result_type(ctx, node, _floor_divide, exact_numbers=True)


@lowers(aten.fmod.Tensor, aten.fmod.Scalar)
def lower_fmod(ctx: BuildContext, node: torch.fx.Node) -> object:
    """The exact remainder: the ATen helper subtracts a rounded product of a rounded
    quotient."""
    if not node.meta["val"].dtype.is_floating_point:
        return NOT_APPLICABLE
    return in_result_type(ctx, node, arith_d.remf)


def _is_tensor(value: ir.Value) -> bool:
    return isinstance(value.type, ir.RankedTensorType)
