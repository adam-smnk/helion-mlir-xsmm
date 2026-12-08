"""``match_partial_amx_tiles`` and ``match_amx_rests``: bf16 contractions that aren't
made of whole AMX blocks, to be split (``transform.structured.split``) and padded
(``transform.structured.pad``) before the register tiling.

Upstream's AMX rewrite takes contractions of one block only: 16 rows, 16 columns and 16
VNNI pairs of K, or 32 elements of it if the operands aren't packed. Lighthouse's
register tiles, 32x32 and one block of K, don't divide other sizes, e.g. the 20 pairs and
40 columns of an attention with a head dim of 40. The tiles then get a runtime size and
are masked, the whole ones too, and none goes to AMX. So the whole blocks are split off:

- whole register tiles of rows and of columns, then a whole block of the rest;
- whole blocks of K, as a contraction of its own: the rest of K continues from an
  accumulator in memory, where the rewrite needs it.

A rest is padded with zeros to a whole block, as the rewrite takes no smaller one: the
zeros of K add nothing, and the padded rows and columns of the result are dropped. Rests
that would be mostly zeros are left as they are, except rests of rows alone (whole
columns and K): there only the few rows of the left operand are padded, and the right
operand's block is used as it is, while left alone each row would multiply the whole
block element by element (as a GEMM of one row, or of 17).

Matched: ``linalg.contract`` ops on tensors of static sizes that multiply bf16 operands
into an f32 accumulator on an AMX target, with the loops and maps ``(m, k, p)``,
``(k, n, p)``, ``(m, n)`` (pairs ``p`` of two) or ``(m, k)``, ``(k, n)``, ``(m, n)``.
Contractions kept off AMX (``AMX_OFF_ATTR_NAME``), of other layouts or with more dims are
left alone.

The step can go once upstream's rewrite takes blocks of fewer rows, columns and pairs (an
AMX tile can be configured to them) and lighthouse's register tiling splits a partial last
tile off."""

from math import prod

from lighthouse.dialects.transform.transform_ext.utils.tiling.target_caps import (
    is_amx_bf16_contraction,
)
from lighthouse.execution.target import TargetInfo
from mlir import ir
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .pin_amx_off_tile_sizes import AMX_OFF_ATTR_NAME
from .utils import has_static_shape
from .utils import payload_ops

# The loops of the operands' dims, by the elements of K in one step of its loop.
_DIMS = {1: [[0, 2], [2, 1], [0, 1]], 2: [[0, 2, 3], [2, 1, 3], [0, 1]]}

# A rest of columns or K (alone or with rows) is padded if more than 1/4 (1/16 with pairs)
# of the padded products are its own: below, AMX wasn't faster (measured on EMR). Without
# it, pairs are added one by one. Rests of rows alone are padded whatever their fill
# (``MatchAmxRestsOp``).
_MIN_FILL = {1: 4, 2: 16}


def _sizes(op: ir.OpView, pairs: int) -> list[int] | None:
    """The sizes of the loops m, n and k of a matched contraction, else ``None``."""
    if AMX_OFF_ATTR_NAME in op.operation.attributes or not has_static_shape(op):
        return None
    if not op.results or not is_amx_bf16_contraction(op, TargetInfo.host()):
        return None
    maps = [ir.AffineMapAttr(m).value for m in linalg.get_indexing_maps(op)]
    if not all(m.is_projected_permutation for m in maps):
        return None
    dims = [[ir.AffineDimExpr(e).position for e in m.results] for m in maps]
    lhs, rhs, _ = (ir.ShapedType(v.type).shape for v in op.operands)
    if dims != _DIMS[pairs] or (pairs > 1 and lhs[2] != pairs):
        return None
    return [lhs[0], rhs[1], lhs[1]]


@transform_op(modifies_payload=False)
class MatchPartialAmxTilesOp(
    HelionTransformDialect.Operation, name="match_partial_amx_tiles"
):
    """The contractions whose loop ``loop`` is longer than ``tile`` and no multiple of
    it, and how much of the loop is whole tiles (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]
    matched: ext.Result[transform.AnyOpType]
    whole: ext.Result[transform.AnyParamType]
    pairs: ir.IntegerAttr = ext.attribute(default_factory=lambda: None)
    loop: ir.IntegerAttr = ext.attribute(default_factory=lambda: None)
    tile: ir.IntegerAttr = ext.attribute(default_factory=lambda: None)

    @staticmethod
    def run(
        op: "MatchPartialAmxTilesOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        matched, whole = [], []
        tile = op.tile.value
        for contraction in payload_ops(state, op.target, linalg.ContractOp):
            sizes = _sizes(contraction, op.pairs.value)
            if sizes is None:
                continue
            size = sizes[op.loop.value]
            if size > tile and size % tile:
                matched.append(contraction.operation)
                whole.append(ir.IntegerAttr.get(op.tile.type, size - size % tile))
        results.set_ops(op.matched, matched)
        results.set_params(op.whole, whole)
        return DiagnosedSilenceableFailure.Success


@transform_op(modifies_payload=False)
class MatchAmxRestsOp(HelionTransformDialect.Operation, name="match_amx_rests"):
    """The contractions to be padded to whole AMX blocks (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]
    matched: ext.Result[transform.AnyOpType]
    pairs: ir.IntegerAttr = ext.attribute(default_factory=lambda: None)

    @staticmethod
    def run(
        op: "MatchAmxRestsOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        matched = []
        pairs = op.pairs.value
        block = (16, 16, 32 // pairs)
        for contraction in payload_ops(state, op.target, linalg.ContractOp):
            sizes = _sizes(contraction, pairs)
            if sizes is None:
                continue
            padded = [-(-s // b) * b for s, b in zip(sizes, block, strict=True)]
            rows_only = padded[1:] == sizes[1:]
            if padded != sizes and (
                rows_only or prod(sizes) * _MIN_FILL[pairs] > prod(padded)
            ):
                matched.append(contraction.operation)
        results.set_ops(op.matched, matched)
        return DiagnosedSilenceableFailure.Success


def match_partial_amx_tiles(
    target: ir.Value, *, pairs: int, loop: int, tile: int
) -> tuple[ir.Value, ir.Value]:
    """snake_case wrapper to create a MatchPartialAmxTilesOp; its results."""
    i64 = ir.IntegerType.get_signless(64)
    op = MatchPartialAmxTilesOp(
        target=target,
        pairs=ir.IntegerAttr.get(i64, pairs),
        loop=ir.IntegerAttr.get(i64, loop),
        tile=ir.IntegerAttr.get(i64, tile),
        matched=transform.AnyOpType.get(),
        whole=transform.AnyParamType.get(),
    )
    return op.matched, op.whole


def match_amx_rests(target: ir.Value, *, pairs: int) -> ir.Value:
    """snake_case wrapper to create a MatchAmxRestsOp; its result."""
    i64 = ir.IntegerType.get_signless(64)
    return MatchAmxRestsOp(
        target=target,
        pairs=ir.IntegerAttr.get(i64, pairs),
        matched=transform.AnyOpType.get(),
    ).matched
