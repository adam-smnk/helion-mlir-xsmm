"""``clamp_loops_to_buffers``: loops over more rows than a buffer they go over has,
stopped at its last row.

Upstream's AMX rewrite (``x86.vector_contract_to_amx_dot_product``) ends the K loop
of a flat (not VNNI) RHS with a loop over the rows of the tile that unshuffles them,
bounded by the tile's columns: 32, also for the 16 rows of a GEMM with M = 16. The
other iterations read and write past two stack buffers.

Matched: an ``scf.for`` from 0 by 1 to a constant, whose body (not a nested op) has a
``vector.load`` or ``vector.store`` of a memref with the induction variable itself
as the index of a static dim smaller than the bound. The bound becomes the smallest
such dim. That's right whatever the loop is for: an iteration past it accesses
memory out of bounds, which has no defined meaning. Left alone: other loops,
accesses (masked or with ``in_bounds`` semantics, as transfers have) and indices."""

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects import vector
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import int_constant
from .utils import opview
from .utils import payload_ops


def _rows(loop: scf.ForOp) -> list[int]:
    """The static sizes of the dims the loop's accesses index with its variable."""
    sizes = []
    for op in loop.body.operations:
        access = opview(op)
        if not isinstance(access, (vector.LoadOp, vector.StoreOp)):
            continue
        shape = ir.MemRefType(access.base.type).shape
        sizes += [
            size
            for size, index in zip(shape, access.indices, strict=True)
            if index == loop.induction_variable
            and size != ir.ShapedType.get_dynamic_size()
        ]
    return sizes


@transform_op(modifies_payload=True)
class ClampLoopsToBuffersOp(
    HelionTransformDialect.Operation, name="clamp_loops_to_buffers"
):
    """Stop the target's loops at the last row of the buffers they go over (see the
    module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "ClampLoopsToBuffersOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for loop in payload_ops(state, op.target, scf.ForOp):
            lower, upper, step = list(loop.operation.operands)[:3]
            bound = int_constant(upper)
            if int_constant(lower) != 0 or int_constant(step) != 1 or bound is None:
                continue
            rows = min(_rows(loop), default=bound)
            if rows < bound:
                with ir.InsertionPoint(loop), loop.location:
                    loop.operation.operands[1] = arith.constant(upper.type, rows)
        return DiagnosedSilenceableFailure.Success


def clamp_loops_to_buffers(target: ir.Value) -> ClampLoopsToBuffersOp:
    """snake_case wrapper to create a ClampLoopsToBuffersOp."""
    return ClampLoopsToBuffersOp(target=target)
