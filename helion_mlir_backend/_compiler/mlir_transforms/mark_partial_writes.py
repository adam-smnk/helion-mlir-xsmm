"""``mark_partial_writes``: writes of a part of a tensor that one-shot bufferization
takes for writes of all of it, made recognizable.

Remove the part about ``vector.transfer_write`` when the MLIR used here has upstream's
58dcc7285a1ae (llvm/llvm-project#234906), which fixes all the forms matched, mask
operands too. The part about ``linalg.generic`` isn't fixed upstream.

A ``vector.transfer_write`` whose destination is computed out of place needs a copy
of it, unless it overwrites every element. Upstream's ``bufferizesToMemoryRead``
compares the sizes of the tensor with those of the vector one by one, for as many as
the vector has, and knows no mask operand: a row written to ``tensor<2x2>`` as
``vector<2>`` counts as all of it. The rows not written were then copied back from
memory nothing was written to.

Matched: a write to a tensor at constant zero indices that leaves elements of it, by
its permutation map, sizes or mask operand. One of its zeros becomes an
``arith.addi`` of two: upstream takes a write at an index that's no constant for a
partial one. The next canonicalization folds it. Other writes are left alone,
also those in a ``vector.mask``: upstream is right about them.

Also matched: a ``linalg.generic`` that doesn't use the old value of a result whose
indexing map leaves elements of it, such as ``(i) -> (i, 0)`` or ``(i) -> (i, i)``:
upstream only asks whether the value is used. The body then yields an
``arith.select`` of its value and the old one, which folds too."""

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import transform
from mlir.dialects import vector
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import int_constant
from .utils import payload_ops


def _is_partial(write: vector.TransferWriteOp) -> bool:
    """Whether ``write``, at zero indices, may leave elements of its tensor."""
    if write.mask is not None:
        return True
    shape = ir.ShapedType(write.base.type).shape
    written = [1] * len(shape)
    sizes = ir.VectorType(write.valueToStore.type).shape
    for dim, size in zip(write.permutation_map.value.results, sizes, strict=True):
        if isinstance(dim, ir.AffineDimExpr):
            written[dim.position] = size
    return any(size > part for size, part in zip(shape, written, strict=True))


def _covers(indexing_map: ir.AffineMap, shape: list[int]) -> bool:
    """Whether a result of ``shape`` is written whole: each dim has a loop of its own."""
    loops = [
        dim.position if isinstance(dim, ir.AffineDimExpr) else None
        for dim, size in zip(indexing_map.results, shape, strict=True)
        if size != 1
    ]
    return None not in loops and len(set(loops)) == len(loops)


def _use_old_values(generic: linalg.GenericOp) -> None:
    """Let ``generic`` read the results it neither uses nor writes whole."""
    op = generic.operation
    body = op.regions[0].blocks[0]
    terminator = list(body.operations)[-1]
    first = len(op.operands) - len(op.results)
    maps = linalg.get_indexing_maps(op)
    for index, result in enumerate(op.results):
        old = body.arguments[first + index]
        shape = ir.ShapedType(result.type).shape
        if list(old.uses) or _covers(
            ir.AffineMapAttr(maps[first + index]).value, shape
        ):
            continue
        with ir.InsertionPoint(terminator), op.location:
            true = arith.constant(ir.IntegerType.get_signless(1), 1)
            terminator.operands[index] = arith.select(
                true, terminator.operands[index], old
            )


@transform_op(modifies_payload=True)
class MarkPartialWritesOp(HelionTransformDialect.Operation, name="mark_partial_writes"):
    """Make the partial writes in the target recognizable to bufferization (see the
    module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "MarkPartialWritesOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for write in payload_ops(state, op.target, vector.TransferWriteOp):
            indices = list(write.indices)
            if (
                indices
                and write.operation.parent.name != "vector.mask"
                and isinstance(write.base.type, ir.RankedTensorType)
                and ir.ShapedType(write.base.type).has_static_shape
                and all(int_constant(index) == 0 for index in indices)
                and _is_partial(write)
            ):
                with ir.InsertionPoint(write), write.location:
                    zero = arith.addi(indices[0], indices[0])
                # The operands are the vector, the tensor and the indices.
                write.operation.operands[2] = zero
        for generic in payload_ops(state, op.target, linalg.GenericOp):
            _use_old_values(generic)
        return DiagnosedSilenceableFailure.Success


def mark_partial_writes(target: ir.Value) -> MarkPartialWritesOp:
    """snake_case wrapper to create a MarkPartialWritesOp."""
    return MarkPartialWritesOp(target=target)
