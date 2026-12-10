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
an offset, of a tensor of the same size, of runtime shape, or a position whose iter_arg's
buffer another yielded tensor may be (a rotation ``scf.yield %slice, %s``, or a value
written into the iter_arg): writing the slice into that buffer would clobber the other
value, and bufferization would fail. A yielded tensor only computed from the iter_arg's
values (read from it, as a branch rescaling an accumulator and yielding a maximum) is
another buffer."""

from mlir import ir
from mlir.dialects import bufferization
from mlir.dialects import ext
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import destination_operand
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


# Ops whose tensor result is (a view of) their first operand's buffer.
_VIEWS = (
    "tensor.collapse_shape",
    "tensor.expand_shape",
    "tensor.extract_slice",
    "tensor.cast",
)


def _may_be_buffer(value: ir.Value, carried: ir.Value, loop: scf.ForOp) -> bool:
    """Whether ``value`` may bufferize into ``carried``'s buffer: it is ``carried`` or
    the loop's matching init, or a write into, a view of, an insert of (which may fold
    to it), or an ``scf.if``/``scf.for`` result that may be such a value. Values only
    read from ``carried`` (vectors, other destinations) are not. Any other op with
    regions (``scf.index_switch``, ``scf.execute_region``, ``scf.while``) may yield a
    captured tensor and counts as one, as does an op not known here that takes such a
    tensor."""
    index = list(loop.inner_iter_args).index(carried)
    init = loop.initArgs[index]
    seen: set = set()
    work = [value]
    while work:
        v = work.pop()
        if v in (carried, init):
            return True
        if not isinstance(v, ir.OpResult) or not isinstance(
            v.type, ir.RankedTensorType
        ):
            continue
        op = v.owner.operation
        if op in seen:
            continue
        seen.add(op)
        if op.name == "tensor.empty":
            continue
        if op.name == "tensor.insert_slice":
            # The destination, and the source: a whole insert folds to it.
            work.extend(op.operands[:2])
        elif (dest := destination_operand(op)) is not None:
            work.append(op.operands[dest])
        elif op.name in _VIEWS:
            work.append(op.operands[0])
        elif op.name == "scf.if":
            for region in op.regions:
                for block in region.blocks:
                    terminator = block.operations[len(block.operations) - 1]
                    work.append(terminator.operation.operands[v.result_number])
        elif op.name == "scf.for":
            # Any init or yielded value: the loop may rotate its iter_args.
            loop_op = op.opview
            work.extend(loop_op.initArgs)
            terminator = loop_op.body.operations[len(loop_op.body.operations) - 1]
            work.extend(terminator.operation.operands)
        elif len(op.regions):
            return True
        else:
            work.extend(
                o for o in op.operands if isinstance(o.type, ir.RankedTensorType)
            )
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
        if any(_may_be_buffer(v, carried, loop) for v in others):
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
