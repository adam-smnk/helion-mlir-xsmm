"""``yield_slices_in_place``: a loop-carried value that is the leading slice of a larger
tile (an accumulator padded to an AMX tile's 16 rows, ``acc + p @ v`` with 4 real rows)
is written into the buffer the loop carries.

The padded tile lives in a buffer of its own (an empty hoisted out of the loop), and its
leading rows are yielded: that slice never is the iter_arg's buffer, so one-shot
bufferization allocates a buffer per iteration, copies the slice in, and frees the
previous iteration's (ownership-based deallocation). The calls to ``malloc`` and ``free``
in the loop also make LLVM reload the AMX tile configuration after them, every iteration.
With ``bufferization.materialize_in_destination`` into the iter_arg the slice is copied
into the carried buffer: no allocation, no call.

Matched exactly: an ``scf.for`` whose ``scf.yield`` operand is a ``tensor.extract_slice``
with static zero offsets and unit strides of a statically shaped tensor larger than the
slice, of the iter_arg's type, defined in the loop's body. Others are unchanged: a slice at
an offset, of a tensor of the same size, of runtime shape, or a position whose iter_arg
another yielded tensor is computed from (a rotation ``scf.yield %slice, %s``): writing the
slice into that buffer would clobber the other value."""

from mlir import ir
from mlir.dialects import bufferization
from mlir.dialects import ext
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops


def _leading_slice_of_larger(value: ir.Value, body: ir.Block) -> bool:
    if not isinstance(value, ir.OpResult):
        return False
    op = value.owner.operation
    if op.name != "tensor.extract_slice" or op.block != body:
        return False
    if len(op.operands) != 1:  # dynamic offsets, sizes or strides
        return False
    slice_op = op.opview
    source = ir.RankedTensorType(op.operands[0].type)
    result = ir.RankedTensorType(value.type)
    if not source.has_static_shape or not result.has_static_shape:
        return False
    if source.rank != result.rank:
        return False
    return (
        all(o == 0 for o in slice_op.static_offsets)
        and all(s == 1 for s in slice_op.static_strides)
        and list(slice_op.static_sizes) == list(result.shape)
        and list(source.shape) != list(result.shape)
        and all(r <= s for r, s in zip(result.shape, source.shape, strict=True))
    )


def _used_inside(value: ir.Value, op: ir.Operation) -> bool:
    for use in value.uses:
        parent = use.owner.operation
        while parent is not None and parent != op:
            parent = parent.parent and parent.parent.operation
        if parent is not None:
            return True
    return False


def _reads_tensor(value: ir.Value, carried: ir.Value, body: ir.Block) -> bool:
    """Whether ``value`` is ``carried`` or computed in ``body`` from it through tensors
    (a view of it, a tensor written into it, or a region that uses it)."""
    seen = set()
    work = [value]
    while work:
        v = work.pop()
        if v == carried:
            return True
        if not isinstance(v, ir.OpResult) or v.owner.operation.block != body:
            continue
        op = v.owner.operation
        if op in seen:
            continue
        seen.add(op)
        if len(op.regions) and _used_inside(carried, op):
            return True
        work.extend(o for o in op.operands if isinstance(o.type, ir.RankedTensorType))
    return False


def _rewrite(loop: scf.ForOp) -> bool:
    body = loop.body
    terminator = body.operations[len(body.operations) - 1].operation
    changed = False
    for position, (value, carried) in enumerate(
        zip(terminator.operands, loop.inner_iter_args, strict=True)
    ):
        if value.type != carried.type or not _leading_slice_of_larger(value, body):
            continue
        others = (v for i, v in enumerate(terminator.operands) if i != position)
        if any(_reads_tensor(v, carried, body) for v in others):
            continue
        with ir.InsertionPoint(terminator), value.owner.location:
            written = bufferization.MaterializeInDestinationOp(
                value.type, value, carried
            ).result
        terminator.operands[position] = written
        changed = True
    return changed


@transform_op(modifies_payload=True)
class YieldSlicesInPlaceOp(
    HelionTransformDialect.Operation, name="yield_slices_in_place"
):
    """Write loop-carried leading slices of larger tiles into the carried buffer (see
    the module docstring); return the loops it changed."""

    target: ext.Operand[transform.AnyOpType]
    updated: ext.Result[transform.AnyOpType]

    @staticmethod
    def run(
        op: "YieldSlicesInPlaceOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        loops = payload_ops(state, op.target, scf.ForOp)
        results.set_ops(op.updated, [loop for loop in loops if _rewrite(loop)])
        return DiagnosedSilenceableFailure.Success


def yield_slices_in_place(target: ir.Value) -> ir.Value:
    """snake_case wrapper to create a YieldSlicesInPlaceOp; the loops it changed."""
    return YieldSlicesInPlaceOp(
        target=target, updated=transform.AnyOpType.get()
    ).updated
