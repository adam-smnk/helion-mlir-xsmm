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
are unchanged: another type, a chain through other ops or nested regions."""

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


def _rewire(loop: scf.ForOp) -> bool:
    body = loop.body
    terminator = body.operations[len(body.operations) - 1].operation
    changed = False
    for position, (value, carried) in enumerate(
        zip(terminator.operands, loop.inner_iter_args, strict=True)
    ):
        if value.type != carried.type:
            continue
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
            changed = True
    return changed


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
