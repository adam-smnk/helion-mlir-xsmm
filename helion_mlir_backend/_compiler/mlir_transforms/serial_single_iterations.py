"""``serial_single_iterations``: a parallel loop of runtime extent runs serially when
it has a single iteration.

A grid of static extent with one tile is folded away before OpenMP; one of runtime
extent (a token count) always starts its parallel region: thread wake-up and join
for a tile of work. The loop is versioned: when it has more than one iteration, the
parallel region as it was; else the same body in a serial ``scf.for`` nest on the
calling thread, with no call into the OpenMP runtime (its ``if`` clause would still
enter a serialized region). The versioning ``scf.if`` is marked (SERIAL_VERSION):
hoist_allocas takes the serial copy's small buffers to the function entry.
"""

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import openmp as omp
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import is_within
from .utils import payload_ops

# Marks the scf.if of a versioned loop: its else branch is the serial copy.
SERIAL_VERSION = "helion.serial_version"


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
    if "loop_inclusive" in nest.attributes or len(list(nest.regions[0].blocks)) != 1:
        return None
    return nest


@transform_op(modifies_payload=True)
class SerialSingleIterationsOp(
    HelionTransformDialect.Operation, name="serial_single_iterations"
):
    """Version each clause-free ``omp.parallel`` whose region is one
    ``omp.wsloop`` over runtime bounds (defined outside the region, not all
    constants) and whose loop body is one block: ``scf.if (some dim has more
    than one iteration)`` the parallel region, else its body in a serial
    ``scf.for`` nest. Other parallel ops, loops with clauses, and inclusive
    bounds are left as they are."""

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
    lower, upper, step = (
        operands[:rank],
        operands[rank : 2 * rank],
        operands[2 * rank :],
    )
    if any(is_within(value, parallel) for value in operands):
        return
    if all(_constant(value) for value in operands):
        return
    location = parallel.location
    with ir.InsertionPoint(parallel), location:
        condition = None
        for lo, hi, st in zip(lower, upper, step, strict=True):
            # More than one iteration: hi - lo > st (steps are positive).
            span = arith.subi(hi, lo)
            many = arith.cmpi(arith.CmpIPredicate.sgt, span, st)
            condition = many if condition is None else arith.ori(condition, many)
        branch = scf.IfOp(condition, [], has_else=True)
        # hoist_allocas takes the serial branch's static buffers to the
        # function entry, where LLVM promotes them to registers.
        branch.operation.attributes[SERIAL_VERSION] = ir.UnitAttr.get()
    with ir.InsertionPoint(branch.then_block), location:
        parallel.clone()
        scf.YieldOp([])
    # The serial version: the loop's own body, moved into a scf.for nest.
    body = nest.regions[0].blocks[0]
    with ir.InsertionPoint(branch.else_block), location:
        end = scf.YieldOp([])
    ivs = []
    for lo, hi, st in zip(lower, upper, step, strict=True):
        with ir.InsertionPoint(end), location:
            loop = scf.ForOp(lo, hi, st)
        with ir.InsertionPoint(loop.body), location:
            end = scf.YieldOp([])
        ivs.append(loop.induction_variable)
    for arg, iv in zip(body.arguments, ivs, strict=True):
        arg.replace_all_uses_with(iv)
    for op in list(body.operations):
        if op.operation.name == "omp.yield":
            continue
        op.operation.move_before(end.operation)
    parallel.erase()


def serial_single_iterations(target: ir.Value) -> SerialSingleIterationsOp:
    """snake_case wrapper to create a SerialSingleIterationsOp."""
    return SerialSingleIterationsOp(target=target)
