"""``contract_mul_add``: a product only added to something is allowed to fuse with that
addition (``fastmath<contract>`` on both ops). Upstream's ``math-uplift-to-fma`` then turns
an ``arith.addf`` pair into one ``math.fma`` (it also folds and removes dead ops in the
function); a pair with ``arith.subf`` keeps its flags and LLVM fuses it.

Without the flag LLVM keeps ``a * b + c`` as a multiply and an add: a polynomial in
Horner form (an ``exp`` written in the kernel, ``y * (c1 + y * (c2 + ...))``) rounds every
product, and takes two ops per step instead of one.

The flag allows one rounding where there were two, so results can differ in the last bit,
and more where that rounding mattered: ``a * b - c * d`` with equal products need not be
zero, a product above the f32 range can give a finite sum, and the sign of a zero sum can
change. This is the contraction Triton applies by default.

Matched exactly: an ``arith.addf`` or ``arith.subf`` of f32 or f64 (scalar or vector) an
operand of which is an ``arith.mulf`` in the same block whose only use is that addition
or subtraction. Both get the ``contract`` flag added to the flags they have (an op with
``fast`` or ``contract`` already keeps its flags). Others are unchanged: a product used
elsewhere too (fusing would compute it twice), other element types (bf16 and f16 values
are computed with as f32 later), other ops."""

import re

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops


def _float_type(value: ir.Value) -> bool:
    element = value.type
    if isinstance(element, ir.VectorType):
        element = ir.VectorType(element).element_type
    return isinstance(element, (ir.F32Type, ir.F64Type))


def _add_contract(op: ir.Operation) -> None:
    flags: list[str] = []
    if "fastmath" in op.attributes:
        text = str(op.attributes["fastmath"])
        match = re.search(r"<(.*)>", text)
        if match:
            flags = [f.strip() for f in match.group(1).split(",") if f.strip()]
    if "fast" in flags or "contract" in flags:
        return
    flags = [f for f in flags if f != "none"] + ["contract"]
    op.attributes["fastmath"] = ir.Attribute.parse(
        "#arith.fastmath<" + ",".join(flags) + ">"
    )


def _single_use(value: ir.Value) -> bool:
    uses = list(value.uses)
    return len(uses) == 1


def _contract(add: ir.OpView) -> bool:
    op = add.operation
    if not _float_type(op.results[0]):
        return False
    for operand in op.operands:
        if not isinstance(operand, ir.OpResult):
            continue
        mul = operand.owner.operation
        if mul.name == "arith.mulf" and mul.block == op.block and _single_use(operand):
            _add_contract(mul)
            _add_contract(op)
            return True
    return False


@transform_op(modifies_payload=True)
class ContractMulAddOp(HelionTransformDialect.Operation, name="contract_mul_add"):
    """Allow products only added to something to fuse with the addition (see the module
    docstring); return the additions it marked."""

    target: ext.Operand[transform.AnyOpType]
    updated: ext.Result[transform.AnyOpType]

    @staticmethod
    def run(
        op: "ContractMulAddOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        adds = payload_ops(state, op.target, (arith.AddFOp, arith.SubFOp))
        results.set_ops(op.updated, [add for add in adds if _contract(add)])
        return DiagnosedSilenceableFailure.Success


def contract_mul_add(target: ir.Value) -> ir.Value:
    """snake_case wrapper to create a ContractMulAddOp; the additions it marked."""
    return ContractMulAddOp(target=target, updated=transform.AnyOpType.get()).updated
