"""``write_chained_accumulators``: the accumulator of an AMX contraction through memory,
if it isn't read from a tile in memory.

Upstream's AMX rewrite (``x86.vector_contract_to_amx_dot_product``) loads the accumulator
of a contraction without a K loop from the memory it's read from, and takes a contraction
only if its result has one use. Two contractions into one tile, e.g. the whole steps of K
and their rest (``match_partial_amx_tiles``), have neither: the second one goes on from the
vector of the first one. The accumulator of a padded tile is read out of bounds.

Matched: an AMX register contraction (``utils.is_amx_contraction``) whose accumulator is
the result of a ``vector.contract`` or an ``scf.for`` in the same block, or an out-of-bounds
``vector.transfer_read``, on a target with AMX. The accumulator is written to a new stack
buffer where it's computed, and read back for each of its uses. Left alone: accumulators
read in bounds, constant or carried by a loop."""

from lighthouse.execution.target import TargetInfo
from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import memref
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects import vector
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import is_amx_contraction
from .utils import payload_ops


def _is_chained(op: vector.ContractionOp) -> bool:
    acc = op.acc
    if (
        not isinstance(acc, ir.OpResult)
        or acc.owner.operation.block != op.operation.block
    ):
        return False
    owner = acc.owner.opview
    if isinstance(owner, vector.TransferReadOp):
        return isinstance(owner.base.type, ir.MemRefType) and not all(
            ir.BoolAttr(flag).value for flag in owner.in_bounds
        )
    return isinstance(owner, (vector.ContractionOp, scf.ForOp))


def _write(acc: ir.OpResult) -> None:
    vector_type = ir.VectorType(acc.type)
    rank, element_type = vector_type.rank, vector_type.element_type
    identity = ir.AffineMapAttr.get(ir.AffineMap.get_minor_identity(rank, rank))
    in_bounds = [True] * rank
    uses = list(acc.uses)
    with ir.InsertionPoint.after(acc.owner), acc.owner.location:
        buffer_type = ir.MemRefType.get(vector_type.shape, element_type)
        buffer = memref.alloca(buffer_type, [], [], alignment=64)
        zeros = [arith.constant(ir.IndexType.get(), 0)] * rank
        pad = arith.constant(
            element_type, 0.0 if isinstance(element_type, ir.FloatType) else 0
        )
        vector.TransferWriteOp(None, acc, buffer, zeros, identity, in_bounds)
        for use in uses:
            use.owner.operands[use.operand_number] = vector.transfer_read(
                vector_type, buffer, zeros, identity, pad, in_bounds
            )


@transform_op(modifies_payload=True)
class WriteChainedAccumulatorsOp(
    HelionTransformDialect.Operation, name="write_chained_accumulators"
):
    """Pass the accumulators of the target's chained AMX contractions through memory
    (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "WriteChainedAccumulatorsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        if TargetInfo.host().is_supported("amx"):
            for contract in payload_ops(state, op.target, vector.ContractionOp):
                if is_amx_contraction(contract.operation) and _is_chained(contract):
                    _write(contract.acc)
        return DiagnosedSilenceableFailure.Success


def write_chained_accumulators(target: ir.Value) -> WriteChainedAccumulatorsOp:
    """snake_case wrapper to create a WriteChainedAccumulatorsOp."""
    return WriteChainedAccumulatorsOp(target=target)
