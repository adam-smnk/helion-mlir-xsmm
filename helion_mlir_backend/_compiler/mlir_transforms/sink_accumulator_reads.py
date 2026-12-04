"""``sink_accumulator_reads``: the accumulator read of an AMX contraction without
a K loop, next to the contraction.

With K one AMX step (32 bf16 elements), a register tile has no K loop: upstream's
AMX rewrite (``x86.vector_contract_to_amx_dot_product``) then takes only a
contraction whose accumulator is read in its block. A fresh accumulator (zeros)
is the same for every register tile, so loop-invariant code motion moves its
first read out of the register loops, and that contraction of the tile is
lowered element by element.

Matched: an AMX register contraction (``utils.is_amx_contraction``) whose
accumulator is a ``vector.transfer_read`` of a tensor in another block: the
contraction gets a copy of the read (a tensor is a value: it reads the same
anywhere), and a read without other uses is erased. Left alone: accumulators
carried by a loop, constants, reads of memrefs, and other contractions."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import transform
from mlir.dialects import vector
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import is_amx_contraction
from .utils import payload_ops


def _distant_read(op: vector.ContractionOp) -> ir.Operation | None:
    if not isinstance(op.acc, ir.OpResult):
        return None
    read = op.acc.owner.operation
    if (
        read.name != "vector.transfer_read"
        or not isinstance(read.operands[0].type, ir.RankedTensorType)
        or read.block == op.operation.block
    ):
        return None
    return read


@transform_op(modifies_payload=True)
class SinkAccumulatorReadsOp(
    HelionTransformDialect.Operation, name="sink_accumulator_reads"
):
    """Copy accumulator reads next to the target's AMX contractions (see the
    module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SinkAccumulatorReadsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for contract in payload_ops(state, op.target, vector.ContractionOp):
            if not is_amx_contraction(contract.operation):
                continue
            if (read := _distant_read(contract)) is None:
                continue
            sunk = read.clone(ir.InsertionPoint(contract))
            contract.operation.operands[2] = sunk.results[0]
            if not list(read.results[0].uses):
                read.erase()
        return DiagnosedSilenceableFailure.Success


def sink_accumulator_reads(target: ir.Value) -> SinkAccumulatorReadsOp:
    """snake_case wrapper to create a SinkAccumulatorReadsOp."""
    return SinkAccumulatorReadsOp(target=target)
