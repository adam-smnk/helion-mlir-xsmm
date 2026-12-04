"""``update_in_place``: elementwise ops that overwrite what they read, in place.

A kernel of one tile commits its result to a memref (``x[i, j] = x[i, j] * 2``). The op
reads the old value as an input and writes a ``tensor.empty``. Register-tiled, one
tile's write comes before the next one's read of the whole old value: one-shot
bufferization can't tell that they're apart, and computes the result in a buffer of its
own. With the old value as the op's init too, and upstream's
``erase_unnecessary_inputs`` folding the equal input into it, each register tile reads
what it overwrites, and the analysis finds it safe in place.

Matched exactly: a linalg op of parallel loops (they all index the result), a result of
which is used only by the ``bufferization.materialize_in_destination`` that commits it to
a memref read by one ``bufferization.to_tensor``, the result written to a
``tensor.empty``, and an input that is that tensor, with the result's indexing map. No
later op may use the tensor. The init becomes the tensor: what a result is written to has
no influence on its value. Others are unchanged: a transposed or shifted read, and a
result another op uses too, which is fused into that op's tiles and computed there again,
from the old value."""

from mlir import ir
from mlir.dialects import bufferization
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import is_linalg
from .utils import opview
from .utils import payload_ops


def _old_value(commit: bufferization.MaterializeInDestinationOp) -> ir.Value | None:
    """The tensor the memref of ``commit`` is read as, if there is exactly one."""
    tensors = [
        use.owner.operation
        for use in commit.dest.uses
        if use.owner.name == "bufferization.to_tensor"
    ]
    return tensors[0].results[0] if len(tensors) == 1 else None


def _is_read_later(value: ir.Value, op: ir.OpView) -> bool:
    users = [use.owner.operation for use in value.uses]
    return any(
        user.block != op.operation.block or op.operation.is_before_in_block(user)
        for user in users
    )


def _update(
    commit: bufferization.MaterializeInDestinationOp,
) -> ir.Operation | None:
    """The op computing ``commit``'s source, if it matches, with the new init."""
    source, old = commit.source, _old_value(commit)
    if old is None or not isinstance(source, ir.OpResult) or source.type != old.type:
        return None
    op = opview(source.owner)
    if not is_linalg(op) or len(list(source.uses)) != 1 or _is_read_later(old, op):
        return None
    maps = [ir.AffineMapAttr(attr).value for attr in linalg.get_indexing_maps(op)]
    init = len(op.operands) - len(op.results) + source.result_number
    written = op.operands[init]
    if (
        maps[init].is_permutation
        and isinstance(written, ir.OpResult)
        and written.owner.name == "tensor.empty"
        and any(op.operands[i] == old and maps[i] == maps[init] for i in range(init))
    ):
        op.operation.operands[init] = old
        return op.operation
    return None


@transform_op(modifies_payload=True)
class UpdateInPlaceOp(HelionTransformDialect.Operation, name="update_in_place"):
    """Make the old value the init of the target's elementwise ops that overwrite it
    (see the module docstring), and return these ops."""

    target: ext.Operand[transform.AnyOpType]
    updated: ext.Result[transform.AnyOpType]

    @staticmethod
    def run(
        op: "UpdateInPlaceOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        updated = [
            _update(commit)
            for commit in payload_ops(
                state, op.target, bufferization.MaterializeInDestinationOp
            )
            if isinstance(commit.dest.type, ir.MemRefType)
        ]
        results.set_ops(op.updated, [op for op in updated if op is not None])
        return DiagnosedSilenceableFailure.Success


def update_in_place(target: ir.Value) -> ir.Value:
    """snake_case wrapper to create an UpdateInPlaceOp; the ops it matched."""
    return UpdateInPlaceOp(target=target, updated=transform.AnyOpType.get()).updated
