"""``fold_unit_dim_collapses``: rows read at positions (``x[t, i, c]`` with ``t`` and
``i`` from grids) keep their stride in memory.

Such a load is a slice of size ``1x1xN`` and a ``tensor.collapse_shape`` to ``N``. The
register tile of a row that isn't a whole number of them has a runtime size. One-shot
bufferization gives the collapsed buffer an unknown stride then: if the row had one
element, the stride of a dim before it could count (``computeCollapsedLayoutMap``). It
doesn't if these have one element too, but that isn't looked at. Reads with an unknown
stride are made element by element.

Matched exactly: a ``tensor.collapse_shape`` of a ``tensor.extract_slice`` with a group of
a dim of runtime size and others, whose groups all have at most one dim that isn't of
static size 1. It becomes a slice that drops the dims itself, of the same elements. All
others are unchanged.

Upstream's ``reassociative_reshape_folding`` patterns do this too, but they also fold one
half of the pairs of slices and reshapes around a tile updated in place, which then gets
a buffer of its own."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import opview
from .utils import payload_ops


def _loses_stride(collapse: tensor.CollapseShapeOp) -> bool:
    """Whether ``collapse`` only drops unit dims, one next to a dim of runtime size."""
    shape = ir.RankedTensorType(collapse.src.type).shape
    dynamic = ir.ShapedType.get_dynamic_size()
    groups = [[shape[int(dim)] for dim in group] for group in collapse.reassociation]
    return all(sum(size != 1 for size in group) <= 1 for group in groups) and any(
        len(group) > 1 and dynamic in group for group in groups
    )


def _fold(
    collapse: tensor.CollapseShapeOp, rewriter: transform.TransformRewriter
) -> None:
    source = collapse.src
    if not isinstance(source, ir.OpResult) or not _loses_stride(collapse):
        return
    read = opview(source.owner)
    if not isinstance(read, tensor.ExtractSliceOp):
        return
    with ir.InsertionPoint(collapse), collapse.location:
        dropped = tensor.ExtractSliceOp(
            collapse.result.type,
            read.source,
            read.offsets,
            read.sizes,
            read.strides,
            read.static_offsets,
            read.static_sizes,
            read.static_strides,
        )
    rewriter.replace_op(collapse, dropped)


@transform_op(modifies_payload=True)
class FoldUnitDimCollapsesOp(
    HelionTransformDialect.Operation, name="fold_unit_dim_collapses"
):
    """Fold collapses that drop unit dims next to one of runtime size into the slices
    they're of (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "FoldUnitDimCollapsesOp",
        rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for collapse in payload_ops(state, op.target, tensor.CollapseShapeOp):
            _fold(collapse, rewriter)
        return DiagnosedSilenceableFailure.Success


def fold_unit_dim_collapses(target: ir.Value) -> FoldUnitDimCollapsesOp:
    """snake_case wrapper to create a FoldUnitDimCollapsesOp."""
    return FoldUnitDimCollapsesOp(target=target)
