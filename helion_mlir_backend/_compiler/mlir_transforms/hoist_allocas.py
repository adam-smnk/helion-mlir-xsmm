"""``hoist_allocas``: static stack buffers hoisted out of loops, whose lowering
would grow the stack every iteration."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import memref
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .serial_single_iterations import SERIAL_VERSION
from .utils import payload_ops
from .utils import static_bytes


@transform_op(modifies_payload=True)
class HoistAllocasOp(HelionTransformDialect.Operation, name="hoist_allocas"):
    """Move every static ``memref.alloca`` in the target out of the loops of its
    ``alloca_scope``, ``omp.parallel`` region or function: in a loop, its
    lowering grows the stack every iteration until the scope ends. It goes to
    the entry of the block holding the outermost such loop, so buffers of
    exclusive ``scf.if`` branches above the loops do not add up. Except in
    the serial copy of a loop serial_single_iterations versioned: its small
    buffers (at most SERIAL_HOIST_MAX_BYTES, a provisional limit) go on out
    of that branch, as LLVM promotes only entry-block allocas to registers."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "HoistAllocasOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        scopes = ("memref.alloca_scope", "omp.parallel", "func.func")
        loops = ("scf.for", "scf.while", "scf.parallel", "scf.forall")
        for alloca in payload_ops(state, op.target, memref.AllocaOp):
            if list(alloca.operands):
                continue
            entry = _destination(alloca.operation.parent, scopes, loops)
            # The serial copy of a versioned parallel loop (an else branch
            # that serial_single_iterations marked): its small buffers (a
            # loop's scalar state) go further out, to the function entry or
            # the loops around the branch, so that LLVM promotes them to
            # registers; larger ones (tiles) stay, as do the parallel copy's.
            while (
                static_bytes(ir.MemRefType(alloca.result.type))
                <= SERIAL_HOIST_MAX_BYTES
                and entry.owner.name == "scf.if"
                and SERIAL_VERSION in entry.owner.attributes
                and entry.owner.regions[1].blocks[0] == entry
            ):
                entry = _destination(entry.owner.parent, scopes, loops)
            alloca.operation.move_before(entry.operations[0])
        return DiagnosedSilenceableFailure.Success


# The largest buffer of a versioned loop's serial copy that hoist_allocas
# takes out of its branch: scalars and a few vector registers. Tiles stay
# where the branch's own code allocates them. Provisional: it has no measured
# effect on its own, and outlining the versioned body into one function both
# copies call (as OpenMP's lowering does for the region) would make it and
# SERIAL_VERSION unneeded.
SERIAL_HOIST_MAX_BYTES = 128


def _destination(parent: ir.Operation, scopes: tuple, loops: tuple) -> ir.Block:
    """The block a static alloca under ``parent`` goes to: the entry of the
    block holding the outermost loop below the nearest scope, or the scope's
    entry block."""
    outermost = None
    while parent.name not in scopes:
        if parent.name in loops:
            outermost = parent
        parent = parent.parent
    return parent.regions[0].blocks[0] if outermost is None else outermost.block


def hoist_allocas(target: ir.Value) -> HoistAllocasOp:
    """snake_case wrapper to create a HoistAllocasOp."""
    return HoistAllocasOp(target=target)
