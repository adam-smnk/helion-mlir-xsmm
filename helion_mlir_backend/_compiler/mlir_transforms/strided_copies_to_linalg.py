"""``strided_copies_to_linalg``: a ``memref.copy`` between buffers that aren't both
contiguous, e.g. a partial tile's columns into its region of the output, as a
``linalg.copy``, which is vectorized as other ops are.

Upstream lowers a ``memref.copy`` of statically contiguous buffers to ``llvm.memcpy``,
and any other to the runner library's ``memrefCopy``, which moves one element at a time.

Matched exactly: a ranked ``memref.copy`` of elements of 8 to 64 bits whose two
sides have an innermost stride of 1, unless both are statically contiguous. Others
(innermost gaps, runtime innermost strides) are unchanged."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import memref
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import is_strided
from .utils import payload_ops


def _is_contiguous(memref_type: ir.MemRefType) -> bool:
    """Whether the layout is row-major without gaps, as upstream's lowering of
    ``memref.copy`` sees it."""
    if not isinstance(memref_type.layout, ir.StridedLayoutAttr):
        return True  # the identity, see is_strided
    if not memref_type.has_static_shape:
        return False
    strides, _ = memref_type.get_strides_and_offset()
    shape = list(memref_type.shape)
    dim, expected = memref_type.rank - 1, 1
    while dim >= 0 and strides[dim] == expected:
        expected *= shape[dim]
        dim -= 1
    return all(size == 1 for size in shape[: dim + 1])


def _matches(copy: memref.CopyOp) -> bool:
    types = [copy.source.type, copy.target.type]
    if not all(map(is_strided, types)):
        return False
    types = [ir.MemRefType(side) for side in types]
    element_type = types[0].element_type
    if (
        types[0].rank < 1
        or not isinstance(element_type, ir.FloatType | ir.IntegerType)
        or element_type.width not in (8, 16, 32, 64)
    ):
        return False
    if any(side.get_strides_and_offset()[0][-1] != 1 for side in types):
        return False
    return not all(map(_is_contiguous, types))


def _to_linalg(copy: memref.CopyOp) -> None:
    """``copy`` as a ``linalg.copy``; a size that one side's type has is in both, as the
    vectorizer takes a size from one of them."""
    sides = [copy.source, copy.target]
    types = [ir.MemRefType(side.type) for side in sides]
    dynamic = ir.ShapedType.get_dynamic_size()
    shape = [
        sizes[1] if sizes[0] == dynamic else sizes[0]
        for sizes in zip(*(side.shape for side in types), strict=True)
    ]
    for i, side in enumerate(types):
        if list(side.shape) != shape:
            refined = ir.MemRefType.get(
                shape, side.element_type, side.layout, side.memory_space
            )
            sides[i] = memref.CastOp(refined, sides[i]).result
    linalg.copy(sides[0], outs=[sides[1]])


@transform_op(modifies_payload=True)
class StridedCopiesToLinalgOp(
    HelionTransformDialect.Operation, name="strided_copies_to_linalg"
):
    """Make every ``memref.copy`` in the target with rows of stride 1, not statically
    contiguous on both sides, a ``linalg.copy``."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "StridedCopiesToLinalgOp",
        rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for copy in payload_ops(state, op.target, memref.CopyOp):
            if _matches(copy):
                with ir.InsertionPoint(copy), copy.location:
                    _to_linalg(copy)
                rewriter.erase_op(copy)
        return DiagnosedSilenceableFailure.Success


def strided_copies_to_linalg(target: ir.Value) -> StridedCopiesToLinalgOp:
    """snake_case wrapper to create a StridedCopiesToLinalgOp."""
    return StridedCopiesToLinalgOp(target=target)
