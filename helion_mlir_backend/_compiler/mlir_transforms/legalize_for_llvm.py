"""``legalize_for_llvm``: the vector ops upstream's LLVM lowering rejects or gets
wrong become per-element scalar loads and stores: 0-d transfers (lowered only on
memrefs of unit inner stride) and i1 transfers (LLVM packs i1 vectors into bits,
while a memref holds one byte per i1). A local i1 buffer that only transfers, loads
and stores access becomes a buffer of i8 first, so its transfers stay vectors: they
extend on writes and truncate on reads. Contractions with operands narrower than
the accumulator (folded extensions, for x86 dot-product and AMX patterns) that
no x86 pattern took get their operands extended again. One that adds up the rows of a
product (``(x * y).sum(0)``) does it row by row: the lowering would go through the
columns, element by element. Gathers along a dim with a stride other than 1 (a column,
``w[idx[t], 1]``), which aren't lowered, become gathers of the contiguous memory with
the stride in their positions."""

import itertools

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
from .utils import opview
from .utils import payload_ops


def _scalarize(
    transfer: vector.TransferReadOp | vector.TransferWriteOp,
    rewriter: transform.TransformRewriter,
) -> None:
    base_type = transfer.base.type
    if not isinstance(base_type, ir.MemRefType):
        return
    is_read = isinstance(transfer, vector.TransferReadOp)
    vector_type = ir.VectorType(
        transfer.result.type if is_read else transfer.valueToStore.type
    )
    is_bool = vector_type.element_type == ir.IntegerType.get_signless(1)
    minor_identity = ir.AffineMap.get_minor_identity(base_type.rank, vector_type.rank)
    if (vector_type.rank != 0 and not is_bool) or (
        transfer.permutation_map.value != minor_identity
    ):
        return
    in_bounds = [ir.BoolAttr(flag).value for flag in transfer.in_bounds]
    index = ir.IndexType.get()
    leading = base_type.rank - vector_type.rank
    with ir.InsertionPoint(transfer), transfer.location:
        extents = {
            dim: memref.DimOp(
                transfer.base, arith.ConstantOp(index, leading + dim)
            ).result
            for dim, flag in enumerate(in_bounds)
            if not flag
        }
        result = (
            vector.BroadcastOp(vector_type, transfer.padding).result
            if is_read
            else None
        )
        for position in itertools.product(*map(range, vector_type.shape)):
            indices = list(transfer.indices)
            checks = []
            for dim, offset in enumerate(position):
                if offset:
                    step = arith.ConstantOp(index, offset).result
                    indices[leading + dim] = arith.AddIOp(
                        indices[leading + dim], step
                    ).result
                if dim in extents:
                    checks.append(
                        arith.CmpIOp(
                            arith.CmpIPredicate.slt,
                            indices[leading + dim],
                            extents[dim],
                        ).result
                    )
            if transfer.mask is not None:
                checks.append(vector.extract(transfer.mask, [], list(position)))
            guard = None
            for check in checks:
                guard = check if guard is None else arith.AndIOp(guard, check).result
            if is_read:
                element = vector_type.element_type
                if guard is None:
                    scalar = memref.LoadOp(transfer.base, indices).result
                else:
                    branch = scf.IfOp(guard, [element], has_else=True)
                    with ir.InsertionPoint(branch.then_block):
                        scf.YieldOp([memref.LoadOp(transfer.base, indices).result])
                    with ir.InsertionPoint(branch.else_block):
                        scf.YieldOp([transfer.padding])
                    scalar = branch.results[0]
                result = vector.insert(scalar, result, [], list(position))
            else:
                scalar = vector.extract(transfer.valueToStore, [], list(position))
                if guard is None:
                    memref.StoreOp(scalar, transfer.base, indices)
                else:
                    branch = scf.IfOp(guard, [], has_else=False)
                    with ir.InsertionPoint(branch.then_block):
                        memref.StoreOp(scalar, transfer.base, indices)
                        scf.YieldOp([])
    if is_read:
        rewriter.replace_op(transfer, [result])
    else:
        rewriter.erase_op(transfer)


_BUFFER_ACCESSES = (
    vector.TransferReadOp,
    vector.TransferWriteOp,
    memref.LoadOp,
    memref.StoreOp,
    memref.DeallocOp,
)


def _vector_rank(op: ir.OpView) -> int:
    if isinstance(op, vector.TransferReadOp):
        return ir.VectorType(op.result.type).rank
    if isinstance(op, vector.TransferWriteOp):
        return ir.VectorType(op.valueToStore.type).rank
    return 0


def _widen_bool_buffer(
    alloc: memref.AllocaOp | memref.AllocOp, rewriter: transform.TransformRewriter
) -> None:
    """Store a local i1 buffer as i8 when only transfers, loads and stores (and its
    dealloc) use it, one of them a transfer of a vector: an i8 memref holds the
    same one byte per element, and vector transfers of i8 lower correctly."""
    bool_type = ir.IntegerType.get_signless(1)
    old_type = ir.MemRefType(alloc.memref.type)
    if old_type.element_type != bool_type:
        return
    users = [opview(use.owner) for use in alloc.memref.uses]
    if not all(isinstance(user, _BUFFER_ACCESSES) for user in users):
        return
    # Without a vector transfer every access is scalar either way.
    if not any(_vector_rank(user) for user in users):
        return
    byte = ir.IntegerType.get_signless(8)
    with ir.InsertionPoint(alloc), alloc.location:
        new_type = ir.MemRefType.get(
            old_type.shape, byte, old_type.layout, old_type.memory_space
        )
        buffer = type(alloc)(
            new_type,
            alloc.dynamicSizes,
            alloc.symbolOperands,
            alignment=alloc.alignment,
        ).memref
    for user in users:
        with ir.InsertionPoint(user), user.location:
            if isinstance(user, vector.TransferReadOp):
                old_vector = ir.VectorType(user.result.type)
                read = vector.TransferReadOp(
                    ir.VectorType.get(old_vector.shape, byte),
                    buffer,
                    user.indices,
                    user.permutation_map,
                    arith.ExtUIOp(byte, user.padding).result,
                    user.in_bounds,
                    mask=user.mask,
                ).result
                rewriter.replace_op(user, [arith.TruncIOp(old_vector, read).result])
            elif isinstance(user, vector.TransferWriteOp):
                old_vector = ir.VectorType(user.valueToStore.type)
                wide = arith.ExtUIOp(
                    ir.VectorType.get(old_vector.shape, byte), user.valueToStore
                ).result
                vector.TransferWriteOp(
                    None,
                    wide,
                    buffer,
                    user.indices,
                    user.permutation_map,
                    user.in_bounds,
                    mask=user.mask,
                )
                rewriter.erase_op(user)
            elif isinstance(user, memref.LoadOp):
                load = memref.LoadOp(buffer, user.indices).result
                rewriter.replace_op(user, [arith.TruncIOp(bool_type, load).result])
            elif isinstance(user, memref.StoreOp):
                wide = arith.ExtUIOp(byte, user.value).result
                memref.StoreOp(wide, buffer, user.indices)
                rewriter.erase_op(user)
            else:
                memref.DeallocOp(buffer)
                rewriter.erase_op(user)
    rewriter.erase_op(alloc)


def _extend_contraction(
    contract: vector.ContractionOp, rewriter: transform.TransformRewriter
) -> None:
    acc_type = contract.acc.type
    element = (
        ir.VectorType(acc_type).element_type
        if isinstance(acc_type, ir.VectorType)
        else acc_type
    )
    operand_types = [
        ir.VectorType(value.type) for value in (contract.lhs, contract.rhs)
    ]
    if not isinstance(element, ir.FloatType) or all(
        operand.element_type == element for operand in operand_types
    ):
        return
    if not all(
        isinstance(operand.element_type, ir.FloatType) for operand in operand_types
    ):
        return
    with ir.InsertionPoint(contract), contract.location:
        operands = [
            value
            if operand.element_type == element
            else arith.ExtFOp(ir.VectorType.get(operand.shape, element), value).result
            for value, operand in zip(
                (contract.lhs, contract.rhs), operand_types, strict=True
            )
        ]
        result = vector.ContractionOp(
            contract.result.type,
            *operands,
            contract.acc,
            contract.indexing_maps,
            contract.iterator_types,
            kind=contract.kind,
            fastmath=contract.fastmath,
        ).result
    rewriter.replace_op(contract, [result])


def _add_rows(
    contract: vector.ContractionOp, rewriter: transform.TransformRewriter
) -> None:
    lhs, rhs, acc = (
        [
            ir.AffineDimExpr(expr).position
            for expr in ir.AffineMapAttr(map_).value.results
        ]
        for map_ in contract.indexing_maps
    )
    if (
        not acc
        or lhs != rhs
        or lhs[1:] != acc
        or contract.operation.parent.name == "vector.mask"
        or str(contract.kind) != "#vector.kind<add>"
    ):
        return
    rows = ir.VectorType(contract.lhs.type)
    element = ir.VectorType(contract.acc.type).element_type
    if any(
        ir.VectorType(x.type).element_type != element for x in contract.operands[:2]
    ):
        return
    total = contract.acc
    with ir.InsertionPoint(contract), contract.location:
        for i in range(rows.shape[0]):
            row = [vector.extract(x, [], [i]) for x in (contract.lhs, contract.rhs)]
            if isinstance(element, ir.FloatType):
                total = vector.FMAOp(*row, total).result
            else:
                total = arith.AddIOp(total, arith.MulIOp(*row).result).result
    rewriter.replace_op(contract, [total])


def _gather_contiguous(
    gather: vector.GatherOp, rewriter: transform.TransformRewriter
) -> None:
    base_type = gather.base.type
    if not isinstance(base_type, ir.MemRefType) or base_type.rank == 0:
        return
    strides, _ = base_type.get_strides_and_offset()
    if strides[-1] == 1:
        return
    index, dynamic = ir.IndexType.get(), ir.ShapedType.get_dynamic_size()
    rank = base_type.rank
    with ir.InsertionPoint(gather), gather.location:
        metadata = memref.ExtractStridedMetadataOp(gather.base).results
        buffer, origin = metadata[0], metadata[1]
        sizes, steps = metadata[2 : 2 + rank], metadata[2 + rank :]
        for position, step in zip(gather.offsets, steps, strict=True):
            origin = arith.AddIOp(origin, arith.MulIOp(position, step)).result
        view = memref.ReinterpretCastOp(
            ir.MemRefType.get(
                [dynamic],
                base_type.element_type,
                ir.StridedLayoutAttr.get(
                    ir.ShapedType.get_dynamic_stride_or_offset(), [1]
                ),
                base_type.memory_space,
            ),
            buffer,
            [origin],
            [arith.MulIOp(sizes[-1], steps[-1]).result],
            [],
            [dynamic],
            [dynamic],
            [1],
        ).result
        # The products may not fit the type of the positions.
        positions = gather.indices
        wide = ir.VectorType.get(ir.VectorType(positions.type).shape, index)
        if positions.type != wide:
            positions = arith.IndexCastOp(wide, positions).result
        step = vector.BroadcastOp(wide, steps[-1]).result
        result = vector.GatherOp(
            gather.result.type,
            view,
            [arith.ConstantOp(index, 0).result],
            arith.MulIOp(positions, step).result,
            gather.mask,
            gather.pass_thru,
        ).result
    rewriter.replace_op(gather, [result])


@transform_op(modifies_payload=True)
class LegalizeForLLVMOp(HelionTransformDialect.Operation, name="legalize_for_llvm"):
    """Store every local i1 buffer of the target that only transfers, loads and
    stores use as i8, then rewrite every 0-d or i1 minor-identity memref transfer as
    per-element scalar loads or stores, every floating-point contraction with
    operands narrower than its accumulator as one of extended operands, every one that
    adds up rows of a product as one addition per row, and every gather along a strided
    dim as one of contiguous memory."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "LegalizeForLLVMOp",
        rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for alloc in payload_ops(state, op.target, (memref.AllocaOp, memref.AllocOp)):
            _widen_bool_buffer(alloc, rewriter)
        transfer_types = (vector.TransferReadOp, vector.TransferWriteOp)
        for transfer in payload_ops(state, op.target, transfer_types):
            _scalarize(transfer, rewriter)
        for contract in payload_ops(state, op.target, vector.ContractionOp):
            _extend_contraction(contract, rewriter)
        for contract in payload_ops(state, op.target, vector.ContractionOp):
            _add_rows(contract, rewriter)
        for gather in payload_ops(state, op.target, vector.GatherOp):
            _gather_contiguous(gather, rewriter)
        return DiagnosedSilenceableFailure.Success


def legalize_for_llvm(target: ir.Value) -> LegalizeForLLVMOp:
    """snake_case wrapper to create a LegalizeForLLVMOp."""
    return LegalizeForLLVMOp(target=target)
