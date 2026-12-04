"""ATen helpers of several steps on floats narrower than f32, rounded once.

torch computes an op (``sigmoid``, the GELU, ``addcmul``, a sum, a mean) in f32 and
rounds its result. torch-mlir rounds each step of the helper to the tile's type: for
``sigmoid`` an exponential, a sum and a quotient, and for a sum of 1000 elements each
partial sum, which then stops growing. The helper is lowered for f32 tiles instead and
gets the narrow type at its ends (:func:`with_narrow_ends`).

Which helpers these are follows from their bodies (:func:`rounds_steps`), not from a list
of ops. One with a single rounded step stays narrow: for tiles the result would be the
same, and targets have instructions for narrow products and sums. A number in it is
rounded to the tile's type first, as torch does for sums and remainders. Products and
quotients with a number the type doesn't hold never get here: see
``elementwise_ops.lower_narrow_scaling``.

A kernel that accumulates in a narrow tile itself (``acc = acc + x[t, u].sum(1)``) rounds
``acc`` at each step, as it does in eager torch.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import mlir.ir as ir
import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily

from ..support import torch_dtype_to_mlir

if TYPE_CHECKING:
    from .helper_cache import HelperRequest

NARROW_FLOATS = (torch.bfloat16, torch.float16)

_EXACT = frozenset(
    {
        "arith.constant",
        "arith.maximumf",
        "arith.maxnumf",
        "arith.minimumf",
        "arith.minnumf",
        "arith.negf",
        "arith.remf",
        "arith.select",
        "math.absf",
        "math.ceil",
        "math.copysign",
        "math.floor",
        "math.round",
        "math.roundeven",
        "math.trunc",
        # Operands in the type torch promotes them to.
        "arith.extf",
        "arith.sitofp",
        "arith.truncf",
        "arith.uitofp",
    }
)
"""Ops whose results in a narrow float type have no rounding error of their own."""


def is_narrow(element_type: ir.Type) -> bool:
    return isinstance(element_type, ir.FloatType) and element_type.width < 32


def rounds_steps(function: ir.Operation) -> bool:
    """Whether the helper ``function`` rounds more than one step of a result to a narrow
    float type: it has two ops that round, or one in a reduction, which does it for each
    element. An op not known to be exact counts."""
    rounding = 0

    def visit(op: ir.Operation) -> ir.WalkResult:
        nonlocal rounding
        if (
            op.name.startswith(("arith.", "math."))
            and op.name not in _EXACT
            and is_narrow(op.results[0].type)
        ):
            rounding += 2 if _in_reduction(op) else 1
        return ir.WalkResult.ADVANCE

    function.walk(visit)
    return rounding > 1


def _in_reduction(op: ir.Operation) -> bool:
    parent = op.parent
    return parent.name == "linalg.generic" and any(
        "reduction" in str(kind) for kind in parent.attributes["iterator_types"]
    )


def in_f32(request: HelperRequest) -> HelperRequest | None:
    """``request`` with f32 for narrow types; ``None`` if no result is a tile of one."""
    narrow = _narrow_result(request)
    if narrow is None:
        return None
    rounded = _rounds_numbers(request)

    def literal(value: object) -> object:
        if isinstance(value, torch.dtype) and value in NARROW_FLOATS:
            return torch.float32
        if rounded and type(value) in (int, float):
            return torch.tensor(value, dtype=narrow).item()
        return value

    results = map(_sample_in_f32, _results(request))
    return replace(
        request,
        args=tuple(map(literal, request.args)),
        kwargs=tuple((name, literal(value)) for name, value in request.kwargs),
        operand_types=tuple(map(_type_in_f32, request.operand_types)),
        result_types=tuple(map(_type_in_f32, request.result_types)),
        samples=tuple(map(_sample_in_f32, request.samples)),
        result=tuple(results) if len(_results(request)) > 1 else next(results),
    )


def _results(request: HelperRequest) -> tuple:
    result = request.result
    return tuple(result) if isinstance(result, (tuple, list)) else (result,)


def _narrow_result(request: HelperRequest) -> torch.dtype | None:
    dtypes = [result.dtype for result in _results(request)]
    return next((dtype for dtype in dtypes if dtype in NARROW_FLOATS), None)


def _rounds_numbers(request: HelperRequest) -> bool:
    """Whether torch rounds the op's numbers to the tile's type before it computes: those
    of ``x + alpha * y`` and the like, but not of ``addcmul`` or ``addcdiv``."""
    schema = request.target._schema
    return any(argument.name == "alpha" for argument in schema.arguments)


def _type_in_f32(text: str) -> str:
    parsed = ir.Type.parse(text)
    if isinstance(parsed, ir.RankedTensorType) and is_narrow(parsed.element_type):
        return str(ir.RankedTensorType.get(parsed.shape, ir.F32Type.get()))
    return text


def _sample_in_f32(sample: object) -> object:
    if isinstance(sample, torch.Tensor) and sample.dtype in NARROW_FLOATS:
        # In the sample's own fake mode, not in the one around the compile.
        with unset_fake_temporarily():
            return sample.to(torch.float32)
    return sample


def with_narrow_ends(function: ir.Operation, request: HelperRequest) -> ir.Operation:
    """A copy of ``function``, the helper of :func:`in_f32`'s request, that takes and
    returns what ``request`` does."""
    from ..lowering import emit

    with ir.InsertionPoint.after(function), function.location:
        narrow = function.clone()
    narrow.attributes["sym_name"] = ir.StringAttr.get(request.name)
    signature = request.function_type
    narrow.attributes["function_type"] = ir.TypeAttr.get(signature)
    body = narrow.regions[0].blocks[0]
    for argument, argument_type in zip(body.arguments, signature.inputs, strict=True):
        if argument.type != argument_type:
            _narrow_argument(argument, argument_type)
        elif _rounds_numbers(request):
            _round_number(argument, torch_dtype_to_mlir(_narrow_result(request)))
    results = body.operations[len(body.operations) - 1]
    with ir.InsertionPoint(results), narrow.location:
        for number, result_type in enumerate(signature.results):
            results.operands[number] = emit.cast_tensor(
                results.operands[number], result_type.element_type
            )
    return narrow


def _narrow_argument(argument: ir.BlockArgument, narrow: ir.Type) -> None:
    """Give ``argument`` the type ``narrow`` and extend its elements where they are used:
    in the bodies of ``linalg.generic`` ops, so that no tile of them in f32 is left."""
    from ..lowering import emit

    f32 = ir.F32Type.get()
    uses = _uses(argument)
    argument.set_type(narrow)
    for op, number in uses:
        inputs = len(op.operands) - len(op.results)
        if op.name != "linalg.generic" or number >= inputs:
            with ir.InsertionPoint(op), op.location:
                op.operands[number] = emit.cast_tensor(argument, f32)
            continue
        item = op.regions[0].blocks[0].arguments[number]
        item_uses = _uses(item)
        item.set_type(narrow.element_type)
        with ir.InsertionPoint.at_block_begin(item.owner), op.location:
            extended = emit.cast_scalar(item, f32)
        for user, position in item_uses:
            user.operands[position] = extended


def _round_number(argument: ir.BlockArgument, narrow: ir.Type) -> None:
    """Round ``argument`` to ``narrow`` first where it is a number, or a tensor of one, that
    the helper converts to f32."""
    from ..lowering import emit

    items = [argument]
    for op, number in _uses(argument):
        if op.name == "linalg.generic" and number < len(op.operands) - len(op.results):
            items.append(op.regions[0].blocks[0].arguments[number])
    conversions = [op for item in items for op, _ in _uses(item)]
    for op in conversions:
        if op.name != "arith.truncf":
            continue
        with ir.InsertionPoint(op), op.location:
            rounded = emit.cast_scalar(op.operands[0], narrow)
            extended = emit.cast_scalar(rounded, op.results[0].type)
        op.results[0].replace_all_uses_with(extended)
        op.erase()


def _uses(value: ir.Value) -> list[tuple[ir.Operation, int]]:
    return [(use.owner, use.operand_number) for use in value.uses]
