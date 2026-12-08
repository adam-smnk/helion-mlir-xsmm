"""Unsigned integers: conversions, arithmetic, bit operations, shifts and comparisons.

MLIR's integers have no sign; the ATen helpers take them as signed. So a node with an
unsigned operand or result never reaches one: its own lowering here takes the sign from
the node's dtypes, or it moves elements only (:data:`_ANY_SIGN`), or it is refused.
Arithmetic wraps. A shift by the type's width or more leaves no bit of the operand.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import helion.language._tracing_ops as tracing_ops
import helion.language.creation_ops as creation_ops
import helion.language.memory_ops as memory_ops
from mlir.dialects import arith as arith_d
import mlir.ir as ir
import torch

from ..aten_bridge import original_args
from ..support import UnsupportedOperationError
from ..support import torch_dtype_to_mlir
from . import emit
from .integer_ops import _beyond
from .integer_ops import _negate
from .integer_ops import _shift_left
from .integer_ops import _shift_right
from .registry import NOT_APPLICABLE

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..build_context import BuildContext

aten = torch.ops.aten
_P = arith_d.CmpIPredicate

UNSIGNED = frozenset({torch.uint8, torch.uint16, torch.uint32, torch.uint64})

_ANY_SIGN = frozenset(
    {
        memory_ops.load,
        memory_ops.store,
        operator.getitem,
        creation_ops.full,
        tracing_ops._constant_tensor,
        tracing_ops._host_tensor,
        tracing_ops._mask_to,
        tracing_ops._new_var,
        tracing_ops._phi,
        tracing_ops._if,
        tracing_ops._for_loop,
        tracing_ops._for_loop_step,
        tracing_ops._while_loop,
        aten.alias.default,
        aten.detach.default,
        aten.clone.default,
        aten.lift_fresh_copy.default,
        aten.sym_size.int,
        aten.view.default,
        aten.view.dtype,
        aten.reshape.default,
        aten._unsafe_view.default,
        aten.expand.default,
        aten.permute.default,
        aten.transpose.int,
        aten.t.default,
        aten.unsqueeze.default,
        aten.squeeze.dim,
        aten.squeeze.dims,
        aten.flatten.using_ints,
    }
)
"""Operations that move elements without computing with them."""


def _dtypes(value: object) -> list[torch.dtype]:
    if isinstance(value, (list, tuple)):
        return [dtype for item in value for dtype in _dtypes(item)]
    return [value.dtype] if isinstance(value, torch.Tensor) else []


def touches_unsigned(node: torch.fx.Node) -> bool:
    return any(
        dtype in UNSIGNED
        for value in (node, *node.all_input_nodes)
        for dtype in _dtypes(value.meta.get("val"))
    )


def lower_unsigned(ctx: BuildContext, node: torch.fx.Node) -> object:
    """``node``, which has an unsigned operand or result; ``NOT_APPLICABLE`` if its
    general lowering is right for any sign."""
    if node.target in _ANY_SIGN:
        return NOT_APPLICABLE
    if node.target in _CONVERSIONS:
        return _convert_node(ctx, node)
    if node.target is aten.where.self:
        return _where(ctx, node)
    if (op := _OPS.get(node.target)) is not None:
        return _lower(ctx, node, op)
    dtypes = sorted(
        {
            str(d)
            for v in (node, *node.all_input_nodes)
            for d in _dtypes(v.meta.get("val"))
        }
    )
    raise UnsupportedOperationError(
        str(getattr(node.target, "__name__", node.target)),
        reason=f"no lowering for unsigned integers (types here: {', '.join(dtypes)})",
        alternatives=["a signed type that holds the values, e.g. .to(torch.int64)"],
    )


# --- the scalar operations ----------------------------------------------------------

Op = "Callable[[ir.Value, ir.Value, bool], ir.Value]"
"""Of two elements of one type and whether that type is signed."""


def _shift_right_by_sign(x: ir.Value, amount: ir.Value, signed: bool) -> ir.Value:
    if signed:
        return _shift_right(x, amount)
    beyond, zero = _beyond(amount), emit.constant(x.type, 0)
    shifted = arith_d.shrui(x, arith_d.select(beyond, zero, amount))
    return arith_d.select(beyond, zero, shifted)


def _compare(signed: int, unsigned: int) -> Op:
    return lambda a, b, is_signed: arith_d.cmpi(signed if is_signed else unsigned, a, b)


_SHIFTS: dict[object, Op] = {
    aten.__lshift__.Scalar: lambda a, b, _: _shift_left(a, b),
    aten.__lshift__.Tensor: lambda a, b, _: _shift_left(a, b),
    aten.bitwise_left_shift.Tensor: lambda a, b, _: _shift_left(a, b),
    aten.bitwise_left_shift.Tensor_Scalar: lambda a, b, _: _shift_left(a, b),
    aten.bitwise_left_shift.Scalar_Tensor: lambda a, b, _: _shift_left(a, b),
    aten.__rshift__.Scalar: _shift_right_by_sign,
    aten.__rshift__.Tensor: _shift_right_by_sign,
    aten.bitwise_right_shift.Tensor: _shift_right_by_sign,
    aten.bitwise_right_shift.Tensor_Scalar: _shift_right_by_sign,
    aten.bitwise_right_shift.Scalar_Tensor: _shift_right_by_sign,
}
_BINARY: dict[object, Op] = {
    aten.add: lambda a, b, _: arith_d.addi(a, b),
    aten.sub: lambda a, b, _: arith_d.subi(a, b),
    aten.rsub: lambda a, b, _: arith_d.subi(b, a),
    aten.mul: lambda a, b, _: arith_d.muli(a, b),
    aten.bitwise_and: lambda a, b, _: arith_d.andi(a, b),
    aten.bitwise_or: lambda a, b, _: arith_d.ori(a, b),
    aten.bitwise_xor: lambda a, b, _: arith_d.xori(a, b),
    aten.maximum: lambda a, b, s: (arith_d.maxsi if s else arith_d.maxui)(a, b),
    aten.minimum: lambda a, b, s: (arith_d.minsi if s else arith_d.minui)(a, b),
    aten.eq: _compare(_P.eq, _P.eq),
    aten.ne: _compare(_P.ne, _P.ne),
    aten.lt: _compare(_P.slt, _P.ult),
    aten.le: _compare(_P.sle, _P.ule),
    aten.gt: _compare(_P.sgt, _P.ugt),
    aten.ge: _compare(_P.sge, _P.uge),
}
_UNARY: dict[object, Callable[[ir.Value], ir.Value]] = {
    aten.bitwise_not.default: lambda a: arith_d.xori(a, emit.constant(a.type, -1)),
    aten.neg.default: _negate,
}
_OPS: dict[object, object] = {
    **_SHIFTS,
    **{
        getattr(packet, overload): op
        for packet, op in _BINARY.items()
        for overload in packet.overloads()
        if overload in ("Tensor", "Scalar", "default", "Tensor_Scalar", "Scalar_Tensor")
    },
    **_UNARY,
}
_CONVERSIONS = frozenset(
    {torch.ops.prims.convert_element_type.default, aten._to_copy.default}
)


# --- elementwise --------------------------------------------------------------------


def _lower(ctx: BuildContext, node: torch.fx.Node, op: object) -> ir.Value:
    """``op`` in the type torch promotes the operands to, wrapped in the result's."""
    args, kwargs = original_args(node)
    operands = args[:1] if node.target in _UNARY else args[:2]
    if len(args) > 2 or kwargs.get("alpha", 1) != 1:
        raise UnsupportedOperationError(
            str(node.target), reason="alpha other than 1 for unsigned integers"
        )
    examples = list(map(_example, operands))
    dtype = torch.result_type(*examples) if len(examples) > 1 else examples[0].dtype
    if dtype.is_floating_point or dtype.is_complex or dtype == torch.bool:
        raise UnsupportedOperationError(
            str(node.target),
            reason=f"integers and a {dtype} operand: an implicit conversion",
            alternatives=["an explicit one: x.to(torch.float32)"],
        )
    signed = dtype not in UNSIGNED
    element_type = torch_dtype_to_mlir(dtype)
    result_type = torch_dtype_to_mlir(node.meta["val"].dtype)
    values = [_operand(ctx, operand) for operand in operands]
    tensors = [
        value for value in values if isinstance(value, ir.Value) and _is_tensor(value)
    ]

    def element(arguments: list[ir.Value]) -> ir.Value:
        remaining = iter(arguments)
        elements = []
        for operand, value in zip(operands, values, strict=True):
            if isinstance(value, int):
                elements.append(emit.constant(element_type, value))
                continue
            source = next(remaining) if _is_tensor(value) else value
            elements.append(_cast(source, _sign_dtype(operand), dtype))
        if node.target in _UNARY:
            return op(elements[0])
        return op(*elements, signed)

    return emit.elementwise(tensors, result_type, element)


def _where(ctx: BuildContext, node: torch.fx.Node) -> object:
    """The two sides may differ in type: each is extended by its own sign."""
    sources = [side.meta["val"].dtype for side in node.args[1:]]
    if len(set(sources)) == 1:
        return NOT_APPLICABLE
    dtype = node.meta["val"].dtype

    def element(arguments: list[ir.Value]) -> ir.Value:
        condition, *sides = arguments
        converted = [_cast(v, s, dtype) for v, s in zip(sides, sources, strict=True)]
        return arith_d.select(condition, *converted)

    values = list(map(ctx.get_value, node.args))
    return emit.elementwise(values, torch_dtype_to_mlir(dtype), element)


def _example(operand: object) -> object:
    value = operand.meta["val"] if isinstance(operand, torch.fx.Node) else operand
    if isinstance(value, torch.Tensor):
        return torch.empty([1] * value.dim(), dtype=value.dtype, device="meta")
    if isinstance(value, (torch.SymInt, int)) and not isinstance(value, bool):
        return 1
    if isinstance(value, (torch.SymFloat, float)):
        return 1.0
    raise UnsupportedOperationError(
        "unsigned integer operand", reason=f"{type(value).__name__} {value!r}"
    )


def _sign_dtype(operand: torch.fx.Node) -> torch.dtype:
    value = operand.meta["val"]
    return value.dtype if isinstance(value, torch.Tensor) else torch.int64


def _operand(ctx: BuildContext, operand: object) -> ir.Value | int:
    if isinstance(operand, int):
        return operand
    value = ctx.get_value(operand)
    if value is None:
        raise UnsupportedOperationError(
            "unsigned integer operand", reason=f"{operand!r} has no lowered value"
        )
    if isinstance(value.type, ir.IndexType):
        return emit.cast_scalar(value, ir.IntegerType.get_signless(64))
    return value


def _is_tensor(value: ir.Value) -> bool:
    return isinstance(value.type, ir.RankedTensorType)


# --- conversions --------------------------------------------------------------------


def _convert_node(ctx: BuildContext, node: torch.fx.Node) -> ir.Value:
    source = node.args[0]
    value = _operand(ctx, source)
    from_dtype, to_dtype = _sign_dtype(source), node.meta["val"].dtype
    if not _is_tensor(value):
        raise UnsupportedOperationError(
            str(node.target), reason=f"a scalar {from_dtype} to {to_dtype}"
        )
    return emit.elementwise(
        [value],
        torch_dtype_to_mlir(to_dtype),
        lambda arguments: _cast(arguments[0], from_dtype, to_dtype),
    )


def _cast(value: ir.Value, source: torch.dtype, target: torch.dtype) -> ir.Value:
    """The element ``value`` converted as torch does: an integer wraps, also one
    from a float that the 64-bit integer holds."""
    to_type = torch_dtype_to_mlir(target)
    if source not in UNSIGNED and target not in UNSIGNED:
        return emit.cast_scalar(value, to_type)
    if target == torch.bool:
        return arith_d.cmpi(_P.ne, value, emit.constant(value.type, 0))
    if target.is_floating_point:
        # Narrow floats through f32, as torch; x86 has no conversion to them.
        if to_type.width < 32:
            wide = arith_d.uitofp(ir.F32Type.get(), value)
            return arith_d.truncf(to_type, wide)
        return arith_d.uitofp(to_type, value)
    if source.is_floating_point:
        if target == torch.uint64:
            return arith_d.fptoui(to_type, value)
        value = arith_d.fptosi(ir.IntegerType.get_signless(64), value)
        return arith_d.trunci(to_type, value)
    width = ir.IntegerType(value.type).width
    if width == to_type.width:
        return value
    if width > to_type.width:
        return arith_d.trunci(to_type, value)
    zero_extends = source in UNSIGNED or source == torch.bool
    return (arith_d.extui if zero_extends else arith_d.extsi)(to_type, value)
