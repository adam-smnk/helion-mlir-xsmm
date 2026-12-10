"""``read_before_write``: vector reads of a tensor moved in front of the first write into
its buffer, when they come after it.

A value updated in place chunk by chunk and read again afterwards for its old values (an
attention loop's running maximum: the new maximum written into the carried tensor 16
lanes at a time, then ``exp(old - new)`` reading the old chunks from the carried tensor)
reads a tensor whose buffer the chain has already written. One-shot bufferization then
writes the chain out of place: a new buffer per iteration, which the loop yields
(``malloc`` and ``free`` in the loop, after which LLVM reloads the AMX tile
configuration). The tensor's values don't change (SSA), so its reads give the same
vectors in front of the first write, and the chain then writes in place.

Matched exactly, in one block: a ``vector.transfer_read`` of a tensor ``T`` (or of a
``tensor.extract_slice`` of ``T`` whose only uses are such reads) after the first op of
the block whose destination may be ``T``'s buffer (``T``, a view of it, a value written
into it, an ``scf.if`` result one of whose branches yields such a value). The read (with
its slice) moves right in front of that op if all its other operands are defined before
it. Others are unchanged: reads whose indices are computed after the write, reads in
nested regions, slices with users other than reads, tensors not written in the block."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import destination_operand


def _position(value: ir.Value, block: ir.Block, index: dict) -> int:
    """Position in ``block`` of ``value``'s defining op (-1: defined outside it)."""
    if isinstance(value, ir.BlockArgument):
        return -1
    op = value.owner.operation
    return index[op] if op.block == block else -1


def _read_group(op: ir.Operation, block: ir.Block) -> list[ir.Operation] | None:
    """``op`` and the reads it feeds, if it is a vector read of a tensor or a slice of a
    tensor read only by vector reads in ``block``."""
    if op.name == "vector.transfer_read":
        return [op] if isinstance(op.operands[0].type, ir.RankedTensorType) else None
    if op.name != "tensor.extract_slice":
        return None
    users = [use.owner.operation for use in op.results[0].uses]
    if not users or any(
        u.name != "vector.transfer_read" or u.block != block for u in users
    ):
        return None
    return [op, *users]


_VIEWS = (
    "tensor.extract_slice",
    "tensor.expand_shape",
    "tensor.collapse_shape",
    "tensor.cast",
)


def _roots(value: ir.Value, memo: dict) -> frozenset:
    """The tensors whose buffer ``value`` may be: through views, writes into a
    destination and the results of ``scf.if`` (any branch's yield). A block argument
    or another op's result is a root of its own."""
    if value in memo:
        return memo[value]
    memo[value] = frozenset([value])  # cycles (loop-carried values) end here
    result = frozenset([value])
    if isinstance(value, ir.OpResult):
        op = value.owner.operation
        if op.name in _VIEWS:
            result = _roots(op.operands[0], memo)
        elif (dest := destination_operand(op)) is not None:
            result = _roots(op.operands[dest], memo)
        elif op.name == "scf.if":
            parts = []
            for region in op.regions:
                for block in region.blocks:
                    terminator = block.operations[len(block.operations) - 1]
                    parts.append(
                        _roots(terminator.operation.operands[value.result_number], memo)
                    )
            result = frozenset().union(*parts) if parts else result
    memo[value] = result
    return result


def _rewrite_block(block: ir.Block) -> bool:
    ops = [op.operation for op in block.operations]
    index = {op: i for i, op in enumerate(ops)}
    memo: dict = {}
    # The first op of the block writing into each root's buffer.
    first: dict = {}
    for op in ops:
        dest = destination_operand(op)
        if dest is not None and isinstance(op.operands[dest].type, ir.RankedTensorType):
            for r in _roots(op.operands[dest], memo):
                first.setdefault(r, op)
    moves: list[tuple[ir.Operation, list[ir.Operation]]] = []
    for op in ops:
        group = _read_group(op, block)
        if group is None:
            continue
        writes = [first[r] for r in _roots(op.operands[0], memo) if r in first]
        writes = [w for w in writes if index[w] < index[op]]
        if not writes:
            continue
        write = min(writes, key=lambda w: index[w])
        limit = index[write]
        members = set(group)
        if all(
            _position(operand, block, index) < limit
            or (
                not isinstance(operand, ir.BlockArgument)
                and operand.owner.operation in members
            )
            for member in group
            for operand in member.operands
        ):
            moves.append((write, group))
    for write, group in moves:
        for member in group:
            member.move_before(write)
    return bool(moves)


def _walk_blocks(op: ir.Operation, out: list) -> None:
    for region in op.regions:
        for block in region.blocks:
            out.append(block)
            for nested in block.operations:
                _walk_blocks(nested.operation, out)


@transform_op(modifies_payload=True)
class ReadBeforeWriteOp(HelionTransformDialect.Operation, name="read_before_write"):
    """Move vector reads of a tensor in front of the first write into its buffer (see
    the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "ReadBeforeWriteOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for target in state.get_payload_ops(op.target):
            blocks: list = []
            _walk_blocks(target.operation, blocks)
            for block in blocks:
                _rewrite_block(block)
        return DiagnosedSilenceableFailure.Success


def read_before_write(target: ir.Value) -> None:
    """snake_case wrapper to create a ReadBeforeWriteOp."""
    ReadBeforeWriteOp(target=target)
