"""``write_accumulator_results``: the results of an AMX K loop written to memory
right after it, if they go elsewhere first.

Upstream's AMX rewrite (``x86.vector_contract_to_amx_dot_product``) updates a VNNI
contraction's accumulator in place if its K loop's result is only written to
memory. Otherwise (a chain: the next GEMM goes on from the result) it starts from
zero tiles and adds the accumulator afterwards, in a loop over rows bounded by the
columns of the tile that always touches columns 0 to 31. Only a 32x32 tile is right:
others read and write past the stack buffers, silently wrong or a crash.

Matched: a K loop (and the loops carrying its accumulators on) of bf16 x bf16 ->
f32 ``vector.contract`` ops of 16x16 blocks in the VNNI layout, on a target with
AMX, making up a tile of other than 2x2 blocks, where some result isn't used by one
unmasked, in-bounds, minor-identity ``vector.transfer_write`` alone. All its results
are written to one new buffer of the tile's shape and read back for their uses. Left
alone: other loops; ``widen_misread_amx_operands`` keeps off AMX what would still
take the faulty path."""

from lighthouse.execution.target import TargetInfo
from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import memref
from mlir.dialects import transform
from mlir.dialects import vector
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .amx_k_loops import AmxTile
from .amx_k_loops import amx_tile
from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops


def _write(tile: AmxTile) -> None:
    f32, index = ir.F32Type.get(), ir.IndexType.get()
    results = tile.results
    vector_type = ir.VectorType(results[0].type)
    rank = vector_type.rank
    identity = ir.AffineMapAttr.get(ir.AffineMap.get_minor_identity(rank, rank))
    in_bounds = [True] * rank
    owner = tile.owner
    with ir.InsertionPoint.at_block_begin(owner.block), owner.location:
        shape = [1] * (rank - 2) + [16 * tile.rows, 16 * tile.columns]
        buffer = memref.alloca(ir.MemRefType.get(shape, f32), [], [], alignment=64)
    uses = [list(result.uses) for result in results]
    with ir.InsertionPoint.after(owner), owner.location:
        zero, pad = arith.constant(index, 0), arith.constant(f32, 0.0)
        places = [
            [zero] * (rank - 2)
            + [
                arith.constant(index, 16 * (i // tile.columns)),
                arith.constant(index, 16 * (i % tile.columns)),
            ]
            for i in range(len(results))
        ]
        for result, place in zip(results, places, strict=True):
            vector.TransferWriteOp(None, result, buffer, place, identity, in_bounds)
        reads = [
            vector.transfer_read(result.type, buffer, place, identity, pad, in_bounds)
            for result, place in zip(results, places, strict=True)
        ]
    for result_uses, read in zip(uses, reads, strict=True):
        for use in result_uses:
            use.owner.operands[use.operand_number] = read


@transform_op(modifies_payload=True)
class WriteAccumulatorResultsOp(
    HelionTransformDialect.Operation, name="write_accumulator_results"
):
    """Write the results of the target's AMX K loops to memory right after them
    where the rewrite needs it (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "WriteAccumulatorResultsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        if not TargetInfo.host().is_supported("amx"):
            return DiagnosedSilenceableFailure.Success
        for contract in payload_ops(state, op.target, vector.ContractionOp):
            tile = amx_tile(contract)
            if (
                tile is not None
                and tile.vnni
                and (tile.rows, tile.columns) != (2, 2)
                and not tile.written_directly
            ):
                _write(tile)
        return DiagnosedSilenceableFailure.Success


def write_accumulator_results(target: ir.Value) -> WriteAccumulatorResultsOp:
    """snake_case wrapper to create a WriteAccumulatorResultsOp."""
    return WriteAccumulatorResultsOp(target=target)
