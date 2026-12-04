"""``keep_partial_copies``: copies into or out of a part of a buffer, kept in
``vectorize_all``.

Two upstream patterns forward such a ``memref.copy`` to a vector transfer of the buffer, and
then delete it (or the transfer):

- ``LinalgCopyVTRForwardingPattern``: a read of the buffer behind a copy into a subview of it
  becomes a read of what was copied, with padding past its end. It doesn't look for other
  writes of the buffer, other reads, the subview's offsets, or writes of the copy's source in
  between. A fill of the buffer is only found if the subview is in front of it.
- ``LinalgCopyVTWForwardingPattern``: a write of the buffer in front of a copy out of a
  subview of it goes to the copy's target. It doesn't look for other reads of the buffer.

They match no ``linalg.copy``, which is vectorized in the same step, or becomes loops in the
next one if its size is only known at runtime. Remove this when both patterns check the above.

Matched: a ``memref.copy`` whose source or target is a ``memref.subview`` of a
``memref.alloc`` or a ``memref.view``, the buffers that the patterns take."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import memref
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops


def _is_part_of_buffer(side: ir.Value) -> bool:
    if not isinstance(side, ir.OpResult):
        return False
    view = side.owner.opview
    if not isinstance(view, memref.SubViewOp) or not isinstance(
        view.source, ir.OpResult
    ):
        return False
    return view.source.owner.name in ("memref.alloc", "memref.view")


@transform_op(modifies_payload=True)
class KeepPartialCopiesOp(HelionTransformDialect.Operation, name="keep_partial_copies"):
    """Make every ``memref.copy`` in the target into or out of a part of a buffer a
    ``linalg.copy`` (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "KeepPartialCopiesOp",
        rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for copy in payload_ops(state, op.target, memref.CopyOp):
            if _is_part_of_buffer(copy.source) or _is_part_of_buffer(copy.target):
                with ir.InsertionPoint(copy), copy.location:
                    linalg.copy(copy.source, outs=[copy.target])
                rewriter.erase_op(copy)
        return DiagnosedSilenceableFailure.Success


def keep_partial_copies(target: ir.Value) -> KeepPartialCopiesOp:
    """snake_case wrapper to create a KeepPartialCopiesOp."""
    return KeepPartialCopiesOp(target=target)
