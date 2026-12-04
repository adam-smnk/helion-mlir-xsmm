"""``shield_effects``: loops with side effects kept out of reach of tile-and-fuse.

Remove when upstream's ``transform.structured.fuse`` leaves a producer it can't tile
alone. It copies the producer of what it tiled into the tile loop, whatever the op is,
then finds that it can't tile it and leaves the copy there
(``tileAndFuseProducerOfSlice``). An unused copy without side effects disappears. One
with a print or a write to a buffer stays: the loop runs again for every tile, so what
it does is repeated, and its time is lost.

Matched: each used tensor result of an op that isn't a Linalg op and has side effects,
such as an ``scf.for`` with a print in it. Its users then read it through an
``scf.execute_region`` that only yields it: the copy made is of this region, without
side effects. The next canonicalization folds it."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import is_linalg
from .utils import payload_ops

# An op with only these is removed if its results are unused.
_REMOVABLE = (ir.MemoryEffect.Read, ir.MemoryEffect.Allocate)


def _has_own_effects(op: ir.Operation) -> bool:
    """Whether ``op`` itself, not what is nested in it, has side effects."""
    try:
        effects = ir.MemoryEffectsOpInterface(op).get_effects()
    except ValueError:
        # An op with regions has the effects of the ops in them. Others are unknown.
        return not op.regions
    return any(effect.effect not in _REMOVABLE for effect in effects)


def _has_side_effects(op: ir.Operation) -> bool:
    found = False

    def visit(nested: ir.Operation) -> ir.WalkResult:
        nonlocal found
        found = _has_own_effects(nested)
        return ir.WalkResult.INTERRUPT if found else ir.WalkResult.ADVANCE

    op.walk(visit)
    return found


@transform_op(modifies_payload=True)
class ShieldEffectsOp(HelionTransformDialect.Operation, name="shield_effects"):
    """Put a region between the tensors made with side effects in the target and their
    users (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "ShieldEffectsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for producer in payload_ops(state, op.target, ir.OpView):
            values = [
                value
                for value in producer.operation.results
                if isinstance(value.type, ir.RankedTensorType) and list(value.uses)
            ]
            if (
                not values
                or is_linalg(producer)
                or not _has_side_effects(producer.operation)
            ):
                continue
            for value in values:
                users = [(use.owner, use.operand_number) for use in value.uses]
                with ir.InsertionPoint.after(producer), producer.location:
                    region = scf.ExecuteRegionOp([value.type], no_inline=True)
                    with ir.InsertionPoint(region.region.blocks.append()):
                        scf.yield_([value])
                for user, index in users:
                    user.operation.operands[index] = region.results[0]
        return DiagnosedSilenceableFailure.Success


def shield_effects(target: ir.Value) -> ShieldEffectsOp:
    """snake_case wrapper to create a ShieldEffectsOp."""
    return ShieldEffectsOp(target=target)
