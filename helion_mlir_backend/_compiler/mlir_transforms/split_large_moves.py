"""``split_large_moves``: static fills and copies of buffers too large for one vector,
in chunks of their rows.

``vectorize_linalg`` tiles large ops, but bufferization makes new ones after it: the
fill of a padded tile (a ``linalg.map``, from ``tensor.pad``) and ``memref.copy`` ops.
``vectorize_all`` makes each a single vector of the whole buffer, or row. LLVM takes
minutes on many wide rows and aborts above 32768 elements ("too many operands to fit into
SDNode").

Matched exactly: ``memref.copy``, ``linalg.fill`` and ``linalg.map`` without inputs that
yields a value defined outside, of static shape, of more than
``MAX_VECTOR_ELEMENTS`` elements or ``MAX_ROW_ELEMENTS`` per row, of memrefs of identity
or strided layout. Each becomes loops over the outer dims and the chunks of the inner one
around the same op on a chunk, and the rest of a row. Others are unchanged."""

import math

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import memref
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import MAX_ROW_ELEMENTS
from .utils import MAX_VECTOR_ELEMENTS
from .utils import is_strided
from .utils import payload_ops

# Elements of a chunk: a few registers of any type, so that LLVM sees what a loop over
# them costs.
_CHUNK = 128


def _filled_with(op: ir.OpView) -> ir.Value | None:
    """The value a fill writes, ``None`` for other ops."""
    if isinstance(op, linalg.FillOp):
        value = op.operands[0]
    elif isinstance(op, linalg.MapOp) and len(op.operands) == 1:
        block = op.regions[0].blocks[0]
        ops = list(block.operations)
        if len(ops) != 1:
            return None
        value = ops[0].operands[0]
        if isinstance(value, ir.BlockArgument) and value.owner == block:
            return None
    else:
        return None
    return None if isinstance(value.type, ir.ShapedType) else value


def _buffers(op: ir.OpView) -> list[ir.Value] | None:
    """The buffers a matching op moves elements of: the target last."""
    if isinstance(op, memref.CopyOp):
        buffers = [op.source, op.target]
    elif _filled_with(op) is not None:
        buffers = [op.operands[len(op.operands) - 1]]
    else:
        return None
    if not all(is_strided(buffer.type) for buffer in buffers):
        return None
    types = [ir.MemRefType(buffer.type) for buffer in buffers]
    if types[0].rank < 1 or not all(side.has_static_shape for side in types):
        return None
    shape = types[0].shape
    large = math.prod(shape) > MAX_VECTOR_ELEMENTS or shape[-1] > MAX_ROW_ELEMENTS
    return buffers if large else None


def _chunk(buffer: ir.Value, position: list[ir.Value], count: int) -> ir.Value:
    """``count`` elements of a row of ``buffer``, with the outer dims as unit ones."""
    side = ir.MemRefType(buffer.type)
    dynamic = ir.ShapedType.get_dynamic_size()
    strides, _ = side.get_strides_and_offset()
    sizes = [1] * (side.rank - 1) + [count]
    chunk_type = ir.MemRefType.get(
        sizes,
        side.element_type,
        ir.StridedLayoutAttr.get(
            ir.ShapedType.get_dynamic_stride_or_offset(), list(strides)
        ),
        side.memory_space,
    )
    return memref.SubViewOp(
        chunk_type,
        buffer,
        position,
        [],
        [],
        [dynamic] * side.rank,
        sizes,
        [1] * side.rank,
    ).result


def _split(
    op: ir.OpView, buffers: list[ir.Value], rewriter: transform.TransformRewriter
) -> None:
    value = None if isinstance(op, memref.CopyOp) else _filled_with(op)
    *outer, row = ir.MemRefType(buffers[0].type).shape
    index = ir.IndexType.get()

    def move(position: list[ir.Value], count: int) -> None:
        chunks = [_chunk(buffer, position, count) for buffer in buffers]
        if value is None:
            memref.CopyOp(*chunks)
        else:
            linalg.fill(value, outs=chunks)

    with ir.InsertionPoint(op), op.location:
        zero = arith.ConstantOp(index, 0).result

        def move_rows(position: list[ir.Value]) -> None:
            if len(position) < len(outer):
                size = outer[len(position)]
                if size == 1:
                    move_rows([*position, zero])
                    return
                one = arith.ConstantOp(index, 1).result
                loop = scf.ForOp(zero, arith.ConstantOp(index, size).result, one, [])
                with ir.InsertionPoint(loop.body):
                    move_rows([*position, loop.induction_variable])
                    scf.YieldOp([])
                return
            whole = row // _CHUNK * _CHUNK
            if whole:
                end = arith.ConstantOp(index, whole).result
                step = arith.ConstantOp(index, _CHUNK).result
                loop = scf.ForOp(zero, end, step, [])
                with ir.InsertionPoint(loop.body):
                    move([*position, loop.induction_variable], _CHUNK)
                    scf.YieldOp([])
            if row > whole:
                start = arith.ConstantOp(index, whole).result
                move([*position, start], row - whole)

        move_rows([])
    rewriter.erase_op(op)


@transform_op(modifies_payload=True)
class SplitLargeMovesOp(HelionTransformDialect.Operation, name="split_large_moves"):
    """Make every static fill and copy of buffers in the target of more than
    ``MAX_VECTOR_ELEMENTS`` elements loops over chunks of its rows."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SplitLargeMovesOp",
        rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for op_type in (memref.CopyOp, linalg.FillOp, linalg.MapOp):
            for move in payload_ops(state, op.target, op_type):
                buffers = _buffers(move)
                if buffers is not None:
                    _split(move, buffers, rewriter)
        return DiagnosedSilenceableFailure.Success


def split_large_moves(target: ir.Value) -> SplitLargeMovesOp:
    """snake_case wrapper to create a SplitLargeMovesOp."""
    return SplitLargeMovesOp(target=target)
