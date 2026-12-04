"""``insert_uncollapsed_tiles``: a tile stored at a position (``out[r, t] = ...`` with ``r``
from a grid) is written to the output, not to a buffer of its own.

Such a tile is loaded without its unit dims, by a ``tensor.collapse_shape``. Elementwise
fusion moves that behind the ops on the tile, so that the stored value is the collapsed
tile of the last one. Bufferization then computes this tile in a buffer, and copies it.

Matched exactly: a ``tensor.insert_slice`` of a ``tensor.collapse_shape`` that only drops
unit dims, which are unit dims of the slice too, of a ``linalg.generic``. It inserts the
tile as it was before the collapse: the same elements at the same place. The collapse stays
for its other uses. All other inserts are unchanged:

- Of a tile that isn't computed, as a slice of an input: it has no buffer to save.
- Of a tile that is as large as the destination, if a loop or a branch yields the result.
  Such an insert folds into the tile, and bufferization doesn't see through the yield
  that it belongs to the output: the tile would get the buffer that this step saves, or
  one more."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import opview
from .utils import payload_ops


def _drops_unit_dims(sizes: list[int], shape: list[int]) -> bool:
    """Whether ``shape`` is ``sizes``, or that without some of its unit dims."""
    left = list(shape)
    for size in sizes:
        if left and left[0] == size:
            left.pop(0)
        elif size != 1:
            return False
    return not left


def _is_computed(tile: ir.Value) -> bool:
    """Whether ``tile`` is the result of an elementwise op, as fusion leaves it."""
    return isinstance(tile, ir.OpResult) and isinstance(
        opview(tile.owner), linalg.GenericOp
    )


def _is_yielded_whole(insert: tensor.InsertSliceOp, tile: ir.Value) -> bool:
    """Whether ``insert`` of ``tile`` would be ``tile``, and more than the end of a
    ``scf.forall`` uses it."""
    return tile.type == insert.dest.type and any(
        use.owner.name != "tensor.parallel_insert_slice" for use in insert.result.uses
    )


def _insert_uncollapsed(
    insert: tensor.InsertSliceOp, rewriter: transform.TransformRewriter
) -> None:
    if not isinstance(insert.source, ir.OpResult):
        return
    collapse = opview(insert.source.owner)
    if (
        not isinstance(collapse, tensor.CollapseShapeOp)
        or not _is_computed(collapse.src)
        or _is_yielded_whole(insert, collapse.src)
    ):
        return
    tile = list(ir.RankedTensorType(collapse.src.type).shape)
    collapsed = list(ir.RankedTensorType(collapse.result.type).shape)
    if not (
        _drops_unit_dims(tile, collapsed)
        and _drops_unit_dims(list(insert.static_sizes), tile)
    ):
        return
    with ir.InsertionPoint(insert), insert.location:
        whole = tensor.InsertSliceOp(
            collapse.src,
            insert.dest,
            insert.offsets,
            insert.sizes,
            insert.strides,
            insert.static_offsets,
            insert.static_sizes,
            insert.static_strides,
        )
    rewriter.replace_op(insert, whole)


@transform_op(modifies_payload=True)
class InsertUncollapsedTilesOp(
    HelionTransformDialect.Operation, name="insert_uncollapsed_tiles"
):
    """Insert tiles with the unit dims that a collapse dropped just before (see the module
    docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "InsertUncollapsedTilesOp",
        rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for insert in payload_ops(state, op.target, tensor.InsertSliceOp):
            _insert_uncollapsed(insert, rewriter)
        return DiagnosedSilenceableFailure.Success


def insert_uncollapsed_tiles(target: ir.Value) -> InsertUncollapsedTilesOp:
    """snake_case wrapper to create an InsertUncollapsedTilesOp."""
    return InsertUncollapsedTilesOp(target=target)
