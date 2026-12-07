"""``serial_single_iterations``: a parallel loop of runtime extent runs serially when
it has a single iteration.

A grid of static extent with one tile is folded away before OpenMP; one of runtime
extent (a token count) always starts its parallel region, which costs microseconds
of thread wake-up and join for a tile of work. OpenMP's ``if`` clause runs the region
on the calling thread when its condition is false.
"""

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import openmp as omp
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops


def _defined_outside(value: ir.Value, op: ir.Operation) -> bool:
    """Whether ``value`` is defined outside ``op`` (not in any of its regions)."""
    owner = value.owner
    parent = owner.owner if isinstance(owner, ir.Block) else owner.parent
    while parent is not None:
        if parent == op:
            return False
        parent = parent.parent if parent.name != "builtin.module" else None
    return True


def _constant(value: ir.Value) -> bool:
    owner = value.owner
    return not isinstance(owner, ir.Block) and owner.name in (
        "arith.constant",
        "llvm.mlir.constant",
    )


def _loop_nest(parallel: ir.Operation) -> ir.Operation | None:
    """The ``omp.loop_nest`` of the region's one ``omp.wsloop``, if the region is
    that loop and its terminator and the loop has no other clause."""
    blocks = list(parallel.regions[0].blocks)
    if len(blocks) != 1 or len(blocks[0].arguments):
        return None
    ops = [op.operation for op in blocks[0].operations]
    loops = [op for op in ops if op.name == "omp.wsloop"]
    if len(loops) != 1 or [op.name for op in ops] != ["omp.wsloop", "omp.terminator"]:
        return None
    wsloop = loops[0]
    if len(list(wsloop.operands)):
        return None
    inner = [op.operation for op in wsloop.regions[0].blocks[0].operations]
    if len(inner) != 1 or inner[0].name != "omp.loop_nest":
        return None
    nest = inner[0]
    if "loop_inclusive" in nest.attributes:
        return None
    return nest


@transform_op(modifies_payload=True)
class SerialSingleIterationsOp(
    HelionTransformDialect.Operation, name="serial_single_iterations"
):
    """Give each clause-free ``omp.parallel`` whose region is one ``omp.wsloop``
    over runtime bounds (defined outside the region, not all constants) the
    clause ``if(some dim has more than one iteration)``. Other parallel ops,
    loops with clauses, and inclusive bounds are left as they are."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SerialSingleIterationsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for parallel in payload_ops(state, op.target, omp.ParallelOp):
            _serialize_single_iteration(parallel.operation)
        return DiagnosedSilenceableFailure.Success


def _serialize_single_iteration(parallel: ir.Operation) -> None:
    # Clauses (operands, or attributes past operandSegmentSizes) are left.
    names = [getattr(attr, "name", attr) for attr in parallel.attributes]
    if len(list(parallel.operands)) or set(names) - {"operandSegmentSizes"}:
        return
    nest = _loop_nest(parallel)
    if nest is None:
        return
    operands = list(nest.operands)
    rank = len(operands) // 3
    if rank == 0 or len(operands) != 3 * rank:
        return
    lower, upper, step = operands[:rank], operands[rank : 2 * rank], operands[2 * rank :]
    if not all(_defined_outside(value, parallel) for value in operands):
        return
    if all(_constant(value) for value in operands):
        return
    with ir.InsertionPoint(parallel), parallel.location:
        condition = None
        for lo, hi, st in zip(lower, upper, step, strict=True):
            # More than one iteration: hi - lo > st (steps are positive).
            span = arith.subi(hi, lo)
            many = arith.cmpi(arith.CmpIPredicate.sgt, span, st)
            condition = many if condition is None else arith.ori(condition, many)
        serial = omp.ParallelOp([], [], [], [], [], if_expr=condition)
    block = serial.regions[0].blocks.append()
    for inner in list(parallel.regions[0].blocks[0].operations):
        inner.operation.detach_from_parent()
        block.append(inner.operation)
    parallel.erase()


def serial_single_iterations(target: ir.Value) -> SerialSingleIterationsOp:
    """snake_case wrapper to create a SerialSingleIterationsOp."""
    return SerialSingleIterationsOp(target=target)
