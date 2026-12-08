"""``fold_region_inserts``: a grid loop's store of one slice of a region it owns as
a store of that slice alone.

A Helion store at a fixed index (``cache[tb, th, pos, td] = x[tb, th, td]``) lowers
to the whole region the iteration owns (``[1, 1, S, 64]``: tiled dims, the others
whole) loaded, the slice inserted and the region stored back. Lowered as it is, that
reads and writes all of ``S`` rows per workgroup, where other workgroups' regions do
not overlap, and the tile has more dims than a kernel class takes. The iteration
changes only the slice, so storing the slice is the same.

Exact pattern: a ``tensor.parallel_insert_slice`` of a value ``tensor.insert_slice``
makes into a ``tensor.extract_slice`` of the same destination with the same static
sizes and the same offsets and strides, all strides 1, that insert having no other
use; or a chain of such inserts, each inserting into the one before (two stores at
fixed indices, e.g. both halves of a RoPE head), each with one use, whose slices are
disjoint by their static offsets and sizes: each slice is stored on its own. Anything
else (other users, other offsets, inserts that may overlap or whose offsets aren't
static in a chain) is left alone.
"""

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import scf
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops

_DYNAMIC = ir.ShapedType.get_dynamic_size()


def _offsets(op: object) -> list[object]:
    """``op``'s offsets, each an int or a value."""
    dynamic = iter(op.offsets)
    return [next(dynamic) if o == _DYNAMIC else o for o in op.static_offsets]


def _sum(a: object, b: object, index_type: ir.Type) -> object:
    """``a + b`` of ints and values; a value is built at the insertion point."""
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    if isinstance(a, int) and a == 0:
        return b
    if isinstance(b, int) and b == 0:
        return a
    values = [
        arith.constant(index_type, v).result if isinstance(v, int) else v
        for v in (a, b)
    ]
    return arith.addi(*values).result


def _static_disjoint(inserts: list[tensor.InsertSliceOp]) -> bool:
    """Whether the slices ``inserts`` write are pairwise disjoint, by their static
    offsets and sizes (a dynamic offset: not known, so no)."""
    boxes = []
    for inner in inserts:
        if _DYNAMIC in inner.static_offsets:
            return False
        boxes.append(list(zip(inner.static_offsets, inner.static_sizes, strict=True)))
    for i, first in enumerate(boxes):
        for second in boxes[i + 1 :]:
            if all(
                a < b + m and b < a + n
                for (a, n), (b, m) in zip(first, second, strict=True)
            ):
                return False
    return True


def _chain(insert: tensor.ParallelInsertSliceOp) -> list[tensor.InsertSliceOp] | None:
    """The ``tensor.insert_slice`` ops ``insert`` stores, outermost first, each
    with one use, down to the region load (see the module); ``None`` if not."""
    chain: list[tensor.InsertSliceOp] = []
    value = insert.source
    while True:
        if not isinstance(value, ir.OpResult):
            return None
        op = value.owner.opview
        if not isinstance(op, tensor.InsertSliceOp):
            break
        if len(list(value.uses)) != 1:
            return None
        chain.append(op)
        value = op.dest
    if not chain:
        return None
    load = value.owner.opview
    if not isinstance(load, tensor.ExtractSliceOp) or load.source != insert.dest:
        return None
    if len(chain) > 1 and not _static_disjoint(chain):
        return None
    return chain


def fold_region_insert(insert: tensor.ParallelInsertSliceOp) -> bool:
    """Store only the slices ``insert`` stores if it matches (see the module);
    whether it did."""
    chain = _chain(insert)
    if chain is None:
        return False
    load = chain[-1].dest.owner.opview
    region = chain[-1].dest
    outer_offsets = _offsets(insert)
    if (
        _offsets(load) != outer_offsets
        or list(load.static_sizes) != list(insert.static_sizes)
        or _DYNAMIC in insert.static_sizes
        or any(_DYNAMIC in inner.static_sizes for inner in chain)
        or any(s != 1 for s in insert.static_strides)
        or any(s != 1 for inner in chain for s in inner.static_strides)
        or any(s != 1 for s in load.static_strides)
        or ir.RankedTensorType(region.type).rank != len(outer_offsets)
    ):
        return False
    in_parallel = insert.operation.parent
    if not isinstance(in_parallel.parent.opview, scf.ForallOp):
        return False
    index_type = ir.IndexType.get()
    for inner in reversed(chain):
        with ir.InsertionPoint(in_parallel), insert.location:
            offsets = [
                _sum(a, b, index_type)
                for a, b in zip(outer_offsets, _offsets(inner), strict=True)
            ]
        dynamic = [o for o in offsets if not isinstance(o, int)]
        static = [_DYNAMIC if not isinstance(o, int) else o for o in offsets]
        with ir.InsertionPoint(insert), insert.location:
            tensor.ParallelInsertSliceOp(
                inner.source,
                insert.dest,
                dynamic,
                [],
                [],
                static_offsets=static,
                static_sizes=list(inner.static_sizes),
                static_strides=[1] * len(offsets),
            )
    insert.operation.erase()
    for inner in chain:
        if not list(inner.result.uses):
            inner.operation.erase()
    _read_slices_directly(load)
    return True


def _read_slices_directly(load: tensor.ExtractSliceOp) -> None:
    """Each static-size, unit-stride ``tensor.extract_slice`` of the region
    ``load`` reads its slice from the destination itself; ``load`` goes if
    nothing else reads it. The region no longer stored, a read of a part of it
    is a tile of its own (a 4D region of two RoPE halves would otherwise remain
    as a 4D tile)."""
    outer = _offsets(load)
    index_type = ir.IndexType.get()
    for use in list(load.result.uses):
        read = use.owner.opview if isinstance(use.owner, ir.Operation) else use.owner
        if (
            not isinstance(read, tensor.ExtractSliceOp)
            or _DYNAMIC in read.static_sizes
            or any(s != 1 for s in read.static_strides)
        ):
            continue
        with ir.InsertionPoint(read), read.location:
            offsets = [
                _sum(a, b, index_type)
                for a, b in zip(outer, _offsets(read), strict=True)
            ]
            direct = tensor.ExtractSliceOp(
                read.result.type,
                load.source,
                [o for o in offsets if not isinstance(o, int)],
                [],
                [],
                static_offsets=[_DYNAMIC if not isinstance(o, int) else o for o in offsets],
                static_sizes=list(read.static_sizes),
                static_strides=[1] * len(offsets),
            )
        read.result.replace_all_uses_with(direct.result)
        read.operation.erase()
    if not list(load.result.uses):
        load.operation.erase()


@transform_op(modifies_payload=True)
class FoldRegionInsertsOp(HelionTransformDialect.Operation, name="fold_region_inserts"):
    """:func:`fold_region_insert` on every ``tensor.parallel_insert_slice`` nested in
    each target op."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "FoldRegionInsertsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for insert in payload_ops(state, op.target, tensor.ParallelInsertSliceOp):
            fold_region_insert(insert)
        return DiagnosedSilenceableFailure.Success


def fold_region_inserts(target: ir.Value) -> FoldRegionInsertsOp:
    return FoldRegionInsertsOp(target=target)
