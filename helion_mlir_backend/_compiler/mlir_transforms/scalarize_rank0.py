"""``scalarize_rank0``: rank-0 tensors in ``linalg.generic`` ops as scalars.

A value read from a tensor at one position (``lens[b]`` of a paged-attention
kernel) is a rank-0 tensor in Helion's IR. As an input of a generic (a mask
``kpos < L`` broadcasts it over a tile) it is vectorized as a 0-d vector, and
arithmetic on it (``(L + 63) // 64``) as a generic of no loops whose 0-d result
is stored to a buffer of its own and loaded back. XeGPU's layout propagation
takes neither (a 0-d vector has no layout). As scalars both are what a value
from outside a generic's body is: one ``tensor.extract`` (a ``memref.load``
once bufferized) and a broadcast of the scalar.

Rewritten, in each target op:

1. an input of a ``linalg.generic`` that is a rank-0 tensor: its block
   argument's uses take ``tensor.extract`` of it, made before the generic (the
   then unused input is canonicalization's to drop);
2. a ``linalg.generic`` without loops whose operands are all rank-0 tensors:
   its body, on the extracted scalars, before it, and its results as
   ``tensor.from_elements`` of the yielded values.

Generics on buffers, with a region op in the body, or with rank-0 inits that a
body of loops reads are left alone.
"""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op


def _rank0_tensor(value: ir.Value) -> bool:
    return isinstance(value.type, ir.RankedTensorType) and (
        ir.RankedTensorType(value.type).rank == 0
    )


def _extract(value: ir.Value) -> ir.Value:
    return tensor.extract(value, [])


def scalarize_inputs(generic: ir.Operation) -> bool:
    """Rule 1 on ``generic``; whether it changed."""
    view = generic.opview
    inputs = list(view.inputs)
    body = generic.regions[0].blocks[0]
    changed = False
    for number, value in enumerate(inputs):
        argument = body.arguments[number]
        if not _rank0_tensor(value) or not list(argument.uses):
            continue
        with ir.InsertionPoint(generic), generic.location:
            scalar = _extract(value)
        argument.replace_all_uses_with(scalar)
        changed = True
    return changed


def scalarize_generic(generic: ir.Operation) -> bool:
    """Rule 2 on ``generic``; whether it changed."""
    view = generic.opview
    if len(list(view.iterator_types)) != 0 or not all(
        _rank0_tensor(value) for value in generic.operands
    ):
        return False
    body = generic.regions[0].blocks[0]
    ops = list(body.operations)
    if any(len(op.regions) != 0 for op in ops[:-1]):
        return False
    with ir.InsertionPoint(generic), generic.location:
        mapping: dict[ir.Value, ir.Value] = {}
        for argument, value in zip(body.arguments, generic.operands, strict=True):
            if list(argument.uses):
                mapping[argument] = _extract(value)
        for op in ops[:-1]:
            clone = op.clone()
            for position, operand in enumerate(op.operands):
                clone.operands[position] = mapping.get(operand, operand)
            mapping.update(zip(op.results, clone.results, strict=True))
        results = [
            tensor.from_elements(result.type, [mapping.get(value, value)])
            for result, value in zip(generic.results, ops[-1].operands, strict=True)
        ]
    for old, new in zip(generic.results, results, strict=True):
        old.replace_all_uses_with(new)
    generic.erase()
    return True


def _generics(target: ir.Operation) -> list[ir.Operation]:
    found: list[ir.Operation] = []

    def visit(nested: ir.Operation) -> ir.WalkResult:
        if nested.name == "linalg.generic" and all(
            not isinstance(value.type, ir.MemRefType) for value in nested.operands
        ):
            found.append(nested)
        return ir.WalkResult.ADVANCE

    target.walk(visit)
    return found


@transform_op(modifies_payload=True)
class ScalarizeRank0Op(HelionTransformDialect.Operation, name="scalarize_rank0"):
    """Rules 1 and 2 (module docstring) on the generics nested in each target op."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "ScalarizeRank0Op",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for target in state.get_payload_ops(op.target):
            for generic in _generics(target.operation):
                if not scalarize_generic(generic):
                    scalarize_inputs(generic)
        return DiagnosedSilenceableFailure.Success


def scalarize_rank0(target: ir.Value) -> ScalarizeRank0Op:
    """snake_case wrapper to create a ScalarizeRank0Op."""
    return ScalarizeRank0Op(target=target)
