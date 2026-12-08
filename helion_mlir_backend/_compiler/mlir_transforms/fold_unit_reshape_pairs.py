"""``fold_unit_reshape_pairs``: a ``tensor.collapse_shape`` of a
``tensor.expand_shape`` that together only add or drop static unit dims, as one
reshape.

A 2D tile of a 3D slice with a unit leading dim (``q[tr, tg, :]`` with a block
size of 1 for ``tr``) reaches a contraction as ``1x4x64 -> expand 1x4x1x64 ->
collapse 4x64``, and its result goes back the other way. Upstream's reshape
composition does not fold such a pair (its groups do not nest), so the slice
keeps its unit dim and the XPU kernel classes reject the 3D tile. The pair is
replaced by one ``collapse_shape`` (or ``expand_shape``) of the expand's source,
which ``fold_slice_unit_dims`` and ``fold_loop_unit_dims`` then fold. Pairs that
merge or split a dim that is not 1, or with a dynamic shape, are left alone.
"""

from __future__ import annotations

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op


def unit_groups(high: list[int], low: list[int]) -> list[list[int]] | None:
    """The reassociation that collapses static shape ``high`` into ``low`` by
    dropping unit dims only: a dim of ``low`` that is not 1 takes its dim of
    ``high`` and the unit dims before it, a unit dim takes one unit dim, the last
    group also the trailing unit dims. ``None`` if the shapes differ in more than
    unit dims, or a unit dim of ``low`` would take a dim that is not 1."""
    if not low or [d for d in high if d != 1] != [d for d in low if d != 1]:
        return None
    groups: list[list[int]] = []
    j = 0
    for size in low:
        group: list[int] = []
        while size != 1 and j < len(high) and high[j] == 1:
            group.append(j)
            j += 1
        if j == len(high) or high[j] != size:
            return None
        groups.append([*group, j])
        j += 1
    groups[-1].extend(range(j, len(high)))
    return groups


def fold_pair(collapse: ir.Operation) -> bool:
    """Replace ``collapse`` (a ``tensor.collapse_shape`` of a
    ``tensor.expand_shape``) by one reshape of the expand's source if the two only
    add or drop static unit dims; whether it did."""
    if collapse.name != "tensor.collapse_shape":
        return False
    expanded = collapse.operands[0]
    if not isinstance(expanded, ir.OpResult) or expanded.owner.name != (
        "tensor.expand_shape"
    ):
        return False
    source = expanded.owner.operands[0]
    source_type = ir.RankedTensorType(source.type)
    result_type = ir.RankedTensorType(collapse.results[0].type)
    if not source_type.has_static_shape or not result_type.has_static_shape:
        return False
    src, res = list(source_type.shape), list(result_type.shape)
    with ir.InsertionPoint(collapse), collapse.location:
        if src == res:
            replacement = source
        elif len(src) > len(res):
            groups = unit_groups(src, res)
            if groups is None:
                return False
            replacement = tensor.collapse_shape(result_type, source, groups)
        elif len(src) < len(res):
            groups = unit_groups(res, src)
            if groups is None:
                return False
            replacement = tensor.expand_shape(
                result_type, source, groups, output_shape=[], static_output_shape=res
            )
        else:
            return False
    collapse.results[0].replace_all_uses_with(replacement)
    collapse.erase()
    return True


def _collapses(target: ir.Operation) -> list[ir.Operation]:
    found: list[ir.Operation] = []

    def visit(nested: ir.Operation) -> ir.WalkResult:
        if nested.name == "tensor.collapse_shape":
            found.append(nested)
        return ir.WalkResult.ADVANCE

    target.walk(visit)
    return found


@transform_op(modifies_payload=True)
class FoldUnitReshapePairsOp(
    HelionTransformDialect.Operation, name="fold_unit_reshape_pairs"
):
    """:func:`fold_pair` on every ``tensor.collapse_shape`` nested in each target
    op."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: FoldUnitReshapePairsOp,
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for target in state.get_payload_ops(op.target):
            for collapse in _collapses(target.operation):
                fold_pair(collapse)
        return DiagnosedSilenceableFailure.Success


def fold_unit_reshape_pairs(target: ir.Value) -> FoldUnitReshapePairsOp:
    """snake_case wrapper to create a FoldUnitReshapePairsOp."""
    return FoldUnitReshapePairsOp(target=target)
