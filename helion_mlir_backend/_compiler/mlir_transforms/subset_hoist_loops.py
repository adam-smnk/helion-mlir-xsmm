"""``subset_hoist_loops``: the ``scf.for`` loops to hoist accumulator reads and
writes out of (``loop.hoist_loop_invariant_subsets``), in two groups whose order
keeps contractions on AMX.

Hoisting makes the accumulator of a contraction an iter arg of every loop it
does not depend on. Upstream's AMX rewrite
(``x86.vector_contract_to_amx_dot_product``) follows it through at most two:
the K loop and, around it, a batch-reduce loop of step 1. A grid tile of one
register block (e.g. 32x32) has no register loops between its K chunk loop and
the K loop, so the accumulator would leave the chunk loop too. The rewrite
then rejects the loop nest, and the contraction is lowered element by element.

``outer``: the loops around an AMX register contraction
(``utils.is_amx_contraction``) that the rewrite can't follow its accumulator
through: those with two or more loops between them and the contraction, or with
one if their own step isn't 1. Hoisted first, they lose the tensor slices they
take of their own iter args, but not the register accumulator, which is still in
the K loop. Not hoisted at all, they'd copy the whole tile per chunk (a slice
dropping a unit dim, e.g. of a batch). ``inner``: every other loop, hoisted after
that: the accumulator leaves the K loop, up to the chunk loop's body, and is
loaded and stored once per chunk, as on larger tiles. In both groups inner loops
come first: an accumulator leaves a loop nest one loop at a time."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import int_constant
from .utils import is_amx_contraction


def _loops_around(op: ir.Operation) -> list[scf.ForOp]:
    """The ``scf.for`` loops around ``op`` up to its function, innermost first."""
    loops: list[scf.ForOp] = []
    parent = op.parent
    while parent is not None and parent.name != "func.func":
        if isinstance(parent.opview, scf.ForOp):
            loops.append(parent.opview)
        parent = parent.parent
    return loops


@transform_op(modifies_payload=False)
class SubsetHoistLoopsOp(HelionTransformDialect.Operation, name="subset_hoist_loops"):
    """The loops nested in the target to hoist accumulators out of: first
    ``outer``, then ``inner`` (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]
    outer: ext.Result[transform.AnyOpType]
    inner: ext.Result[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SubsetHoistLoopsOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        loops: list[ir.Operation] = []
        outer: set[ir.Operation] = set()

        def collect(visited: ir.Operation) -> ir.WalkResult:
            if visited.name == "scf.for":
                loops.append(visited)
            elif is_amx_contraction(visited):
                for depth, loop in enumerate(_loops_around(visited)):
                    if depth > 1 or (depth == 1 and int_constant(loop.step) != 1):
                        outer.add(loop.operation)
            return ir.WalkResult.ADVANCE

        for target in state.get_payload_ops(op.target):
            target.operation.walk(collect, ir.WalkOrder.POST_ORDER)
        results.set_ops(op.outer, [loop for loop in loops if loop in outer])
        results.set_ops(op.inner, [loop for loop in loops if loop not in outer])
        return DiagnosedSilenceableFailure.Success


def subset_hoist_loops(target: ir.Value) -> tuple[ir.Value, ir.Value]:
    """snake_case wrapper to create a SubsetHoistLoopsOp; its ``outer`` and
    ``inner`` loops, to hoist in this order."""
    any_op = transform.AnyOpType.get()
    op = SubsetHoistLoopsOp(target=target, outer=any_op, inner=any_op)
    return op.outer, op.inner
