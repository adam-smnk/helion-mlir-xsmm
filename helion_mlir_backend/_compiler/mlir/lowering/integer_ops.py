"""Shifts of integers by a tensor or by a constant outside the type's width, negation,
divisions and their remainders, and clamps with bounds outside the type.

Arithmetic wraps. A shift by the width or more, or by a negative amount, leaves no bit
of the operand but its sign. torch calls such right shifts undefined: this is what its CPU
kernels do, and a defined result where ``arith``'s is poison, which reads whatever is in
memory. A kernel shouldn't rely on it on other devices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlir.dialects import arith as arith_d
import mlir.ir as ir
import torch

from ..aten_bridge import call_helper
from ..aten_bridge import original_args
from ..support import UnsupportedOperationError
from . import emit
from .elementwise_ops import in_result_type
from .registry import NOT_APPLICABLE
from .registry import lowers

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..build_context import BuildContext

aten = torch.ops.aten

_SIGNED = frozenset({torch.int8, torch.int16, torch.int32, torch.int64})


def _beyond(amount: ir.Value) -> ir.Value:
    """The width or more; unsigned, so also a negative amount."""
    width = emit.constant(amount.type, ir.IntegerType(amount.type).width)
    return arith_d.cmpi(arith_d.CmpIPredicate.uge, amount, width)


def _shift_left(x: ir.Value, amount: ir.Value) -> ir.Value:
    zero = emit.constant(x.type, 0)
    beyond = _beyond(amount)
    shifted = arith_d.shli(x, arith_d.select(beyond, zero, amount))
    return arith_d.select(beyond, zero, shifted)


def _shift_right(x: ir.Value, amount: ir.Value) -> ir.Value:
    last = emit.constant(x.type, ir.IntegerType(x.type).width - 1)
    return arith_d.shrsi(x, arith_d.select(_beyond(amount), last, amount))


def _safe_divisor(divisor: ir.Value) -> tuple[ir.Value, ir.Value, ir.Value]:
    """``divisor`` with 1 for 0 and for -1, and where it was 0 and -1: x86's division traps
    on 0, which a partial tile's padding holds, and on the least integer by -1."""
    zero, one = emit.constant(divisor.type, 0), emit.constant(divisor.type, 1)
    by_zero = arith_d.cmpi(arith_d.CmpIPredicate.eq, divisor, zero)
    minus_one = emit.constant(divisor.type, -1)
    negates = arith_d.cmpi(arith_d.CmpIPredicate.eq, divisor, minus_one)
    safe = arith_d.select(arith_d.ori(by_zero, negates), one, divisor)
    return safe, by_zero, negates


def _divide(x: ir.Value, divisor: ir.Value, *, floor: bool) -> ir.Value:
    """Rounded down or to zero: 0 by 0 (torch raises), and by -1 a wrapping negation."""
    safe, by_zero, negates = _safe_divisor(divisor)
    quotient = (arith_d.floordivsi if floor else arith_d.divsi)(x, safe)
    quotient = arith_d.select(negates, _negate(x), quotient)
    return arith_d.select(by_zero, emit.constant(x.type, 0), quotient)


def _floor_divide(x: ir.Value, divisor: ir.Value) -> ir.Value:
    return _divide(x, divisor, floor=True)


def _truncating_divide(x: ir.Value, divisor: ir.Value) -> ir.Value:
    return _divide(x, divisor, floor=False)


def _truncating_remainder(x: ir.Value, divisor: ir.Value) -> ir.Value:
    """``torch.fmod``: the dividend's sign, 0 by 0 and by -1."""
    return arith_d.remsi(x, _safe_divisor(divisor)[0])


def _remainder(x: ir.Value, divisor: ir.Value) -> ir.Value:
    """``x % divisor``: the divisor's sign, 0 by 0 and by -1."""
    safe, _, _ = _safe_divisor(divisor)
    rest = arith_d.remsi(x, safe)
    zero = emit.constant(x.type, 0)
    negative = arith_d.CmpIPredicate.slt
    signs_differ = arith_d.cmpi(negative, arith_d.xori(rest, safe), zero)
    nonzero = arith_d.cmpi(arith_d.CmpIPredicate.ne, rest, zero)
    moves = arith_d.andi(nonzero, signs_differ)
    return arith_d.select(moves, arith_d.addi(rest, safe), rest)


def _negate(x: ir.Value) -> ir.Value:
    return arith_d.subi(emit.constant(x.type, 0), x)


_SHIFTS: dict[object, Callable[[ir.Value, ir.Value], ir.Value]] = {
    aten.__lshift__.Scalar: _shift_left,
    aten.__lshift__.Tensor: _shift_left,
    aten.bitwise_left_shift.Tensor: _shift_left,
    aten.bitwise_left_shift.Tensor_Scalar: _shift_left,
    aten.bitwise_left_shift.Scalar_Tensor: _shift_left,
    aten.__rshift__.Scalar: _shift_right,
    aten.__rshift__.Tensor: _shift_right,
    aten.bitwise_right_shift.Tensor: _shift_right,
    aten.bitwise_right_shift.Tensor_Scalar: _shift_right,
    aten.bitwise_right_shift.Scalar_Tensor: _shift_right,
}


@lowers(*_SHIFTS)
def lower_shift(ctx: BuildContext, node: torch.fx.Node) -> object:
    """By a constant inside the width the ATen helper is right."""
    amount = node.args[1]
    dtype = node.meta["val"].dtype
    if isinstance(amount, int) and 0 <= amount < torch.iinfo(dtype).bits:
        return NOT_APPLICABLE
    return in_result_type(ctx, node, _SHIFTS[node.target])


_DIVISIONS: dict[object, Callable[[ir.Value, ir.Value], ir.Value]] = {
    "floor": _floor_divide,
    "trunc": _truncating_divide,
    aten.remainder.Tensor: _remainder,
    aten.remainder.Scalar: _remainder,
    aten.remainder.Scalar_Tensor: _remainder,
    aten.fmod.Tensor: _truncating_remainder,
    aten.fmod.Scalar: _truncating_remainder,
}


@lowers(
    aten.div.Tensor_mode,
    aten.div.Scalar_mode,
    *(target for target in _DIVISIONS if not isinstance(target, str)),
)
def lower_division(ctx: BuildContext, node: torch.fx.Node) -> object:
    """Divisions of signed integers with an integer result and their remainders. The ATen
    helpers divide by a partial tile's padding, and int64 ones in f64, which has 53 bits."""
    dtype = node.meta["val"].dtype
    op = _DIVISIONS.get(node.kwargs.get("rounding_mode", node.target))
    if op is None or dtype not in _SIGNED:
        return NOT_APPLICABLE
    if original_args(node)[0][1] == 0:
        raise UnsupportedOperationError(str(node.target), reason="a division by 0")
    return in_result_type(ctx, node, op)


@lowers(aten.neg.default)
def lower_negation(ctx: BuildContext, node: torch.fx.Node) -> object:
    """``-x`` of integers: the ATen helper negates in f32, which has 24 bits."""
    if node.meta["val"].dtype.is_floating_point or node.meta["val"].dtype.is_complex:
        return NOT_APPLICABLE
    return in_result_type(ctx, node, _negate, operands=1)


@lowers(aten.clamp.default, aten.clamp_min.default, aten.clamp_max.default)
def lower_clamp(ctx: BuildContext, node: torch.fx.Node) -> object:
    """Clamps of integers with a bound their type doesn't hold: the type's own end, as in
    torch. The ATen helper wraps it."""
    dtype = node.meta["val"].dtype
    if dtype not in _SIGNED:
        return NOT_APPLICABLE
    args, kwargs = original_args(node)
    names = [argument.name for argument in node.target._schema.arguments]
    bounds = {**dict(zip(names[1:], args[1:], strict=False)), **kwargs}
    info = torch.iinfo(dtype)
    inside = {
        name: min(max(bound, info.min), info.max) if isinstance(bound, int) else bound
        for name, bound in bounds.items()
    }
    if inside == bounds:
        return NOT_APPLICABLE
    return call_helper(ctx, node, node.target, (args[0],), inside)


@lowers(aten.clamp.Tensor, aten.clamp_min.Tensor, aten.clamp_max.Tensor)
def lower_bool_clamp(ctx: BuildContext, node: torch.fx.Node) -> object:
    """The ATen helper orders bools as signed numbers, True below False."""
    if node.meta["val"].dtype == torch.bool:
        raise UnsupportedOperationError(
            str(node.target),
            reason="a clamp of torch.bool",
            alternatives=["x & y or x | y"],
        )
    return NOT_APPLICABLE
