"""``carried_in_place``: a value a loop carries is written where the loop carries it.

A loop that carries a tile (a scan's running state, ``s = s * d[t] + x[t]``) builds each
iteration's new value in a ``tensor.empty``, and loop-invariant code motion hoists that
empty out of the loop. Every iteration then writes the buffer that holds the previous
iteration's value, which the iteration reads: one-shot bufferization allocates a buffer
per iteration and copies, and the iter_arg's type joins the initial value's strided
layout and the allocation's into a fully dynamic one (element-wise loads).

Matched exactly: an ``scf.for`` operand of whose ``scf.yield`` is the end of a chain of
destination writes in the loop's body (``tensor.insert_slice`` into its dest,
``vector.transfer_write`` into its tensor, a linalg op into its init; each the next
one's destination, with reshapes and whole inserts into an empty in between), which
starts at a ``tensor.empty`` of the iter_arg's type, defined in the loop or hoisted out
of it. The chain's first write gets the iter_arg as its destination instead: an empty's
contents are undefined, so the values only become defined where they weren't. Others
are unchanged: another type, a chain through other ops or nested regions.

The same holds for an ``scf.if`` in the loop's body that yields, at one of its result
positions, an iter_arg itself in one branch and such a chain in the other (a running sum
rescaled in a branch, ``total = total * alpha``, else kept): the chain then writes into
that iter_arg. Not when the loop also yields that iter_arg unchanged (at any position):
its buffer then holds the yielded value.
Else the branch writes into the hoisted empty, which is defined outside the loop, and the
``scf.if``'s result may be either buffer: one-shot bufferization then counts the
iter_arg's value as aliasing a buffer outside the loop and copies what the loop yields
into a new buffer every iteration (``malloc`` and ``free`` in the loop, after which LLVM
reloads the AMX tile configuration)."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import destination_operand
from .utils import payload_ops


def _is_empty(value: ir.Value) -> bool:
    return (
        isinstance(value, ir.OpResult) and value.owner.operation.name == "tensor.empty"
    )


def _whole_overwrite(op: ir.Operation) -> bool:
    """``op`` is a ``tensor.insert_slice`` of the whole of an empty: its value is its
    source's (reshaped)."""
    if op.name != "tensor.insert_slice" or not _is_empty(op.operands[1]):
        return False
    slice_op = op.opview
    dest = ir.RankedTensorType(op.operands[1].type)
    return (
        len(op.operands) == 2  # all offsets, sizes and strides static
        and all(o == 0 for o in slice_op.static_offsets)
        and list(slice_op.static_sizes) == list(dest.shape)
        and all(st == 1 for st in slice_op.static_strides)
    )


def _terminator(block: ir.Block) -> ir.Operation:
    return block.operations[len(block.operations) - 1].operation


def _rewire(loop: scf.ForOp) -> bool:
    body = loop.body
    terminator = _terminator(body)
    changed = False
    for position, (value, carried) in enumerate(
        zip(terminator.operands, loop.inner_iter_args, strict=True)
    ):
        changed |= _rewire_chain(body, terminator, position, value, carried)
    return _rewire_branches(loop) or changed


def _rewire_branches(loop: scf.ForOp) -> bool:
    """Chains in a branch of an ``scf.if`` of the loop's body whose other branch yields
    an iter_arg at the same position (see the module docstring)."""
    carried = list(loop.inner_iter_args)
    # An iter_arg the loop yields unchanged keeps its buffer for that: a branch writing
    # into it would clobber the yielded value (bufferization then copies).
    yielded = list(_terminator(loop.body).operands)
    carried = [c for c in carried if not any(v == c for v in yielded)]
    changed = False
    for op in loop.body.operations:
        op = op.operation
        if op.name != "scf.if" or len(op.results) == 0:
            continue
        if any(len(region.blocks) != 1 for region in op.regions):
            continue
        blocks = [region.blocks[0] for region in op.regions]
        terminators = [_terminator(block) for block in blocks]
        for position in range(len(op.results)):
            values = [t.operands[position] for t in terminators]
            kept = [v for v in values if any(v == c for c in carried)]
            if not kept or any(v != kept[0] for v in kept):
                continue
            for block, t, value in zip(blocks, terminators, values, strict=True):
                if value != kept[0]:
                    changed |= _rewire_chain(block, t, position, value, kept[0])
    return changed


def _rewire_chain(
    body: ir.Block,
    terminator: ir.Operation,
    position: int,
    value: ir.Value,
    carried: ir.Value,
) -> bool:
    """Rewire the chain of destination writes in ``body`` ending at ``value`` (operand
    ``position`` of ``terminator``) to start at ``carried`` instead of an empty."""
    if value.type != carried.type:
        return False
    first: tuple[ir.Operation, int] | None = None
    # The same values without the reshapes between the yield and the last write:
    # past a write, an earlier value no longer holds what is yielded.
    yielded = value
    current = value
    written = False
    while isinstance(current, ir.OpResult):
        op = current.owner.operation
        if op.name == "tensor.empty" or op.block != body:
            break
        if op.name in (
            "tensor.collapse_shape",
            "tensor.expand_shape",
        ) or _whole_overwrite(op):
            if not written and op.operands[0].type == carried.type:
                yielded = op.operands[0]
            first = None
            current = op.operands[0]
            continue
        index = destination_operand(op)
        if index is None:
            first = None
            break
        first = (op, index)
        written = True
        current = op.operands[index]
    if first is not None and _is_empty(current) and current.type == carried.type:
        op, index = first
        op.operands[index] = carried
        terminator.operands[position] = yielded
        return True
    return False


@transform_op(modifies_payload=True)
class CarriedInPlaceOp(HelionTransformDialect.Operation, name="carried_in_place"):
    """Write a loop's carried values into its iter_args, not into empties (see
    the module docstring); return the loops it changed."""

    target: ext.Operand[transform.AnyOpType]
    updated: ext.Result[transform.AnyOpType]

    @staticmethod
    def run(
        op: "CarriedInPlaceOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        loops = payload_ops(state, op.target, scf.ForOp)
        results.set_ops(op.updated, [loop for loop in loops if _rewire(loop)])
        return DiagnosedSilenceableFailure.Success


def carried_in_place(target: ir.Value) -> ir.Value:
    """snake_case wrapper to create a CarriedInPlaceOp; the loops it changed."""
    return CarriedInPlaceOp(target=target, updated=transform.AnyOpType.get()).updated
