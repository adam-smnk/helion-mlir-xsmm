"""``forward_tile_copies``: a tile written to a scratch buffer only to be copied
into a view of an output, written into the view instead; a copy of a view onto
the same view, dropped.

One-shot bufferization keeps one ``tensor.parallel_insert_slice`` per grid-loop
output in place: when an iteration stores two disjoint slices of one output
(e.g. the two halves of a RoPE head, ``x[t, h, 0, :]`` and ``x[t, h, 1, :]``),
the first slice's tile is written to a fresh buffer and copied into its view,
and the second slice is copied onto itself::

    %a = memref.alloc() : memref<8x32xbf16>
    vector.transfer_write %v, %a[%c0, %c0] {in_bounds = [true, true]} : ...
    vector.transfer_write %w, %s1[%c0, %c0] {in_bounds = [true, true]} : ...
    memref.copy %a, %s0 : memref<8x32xbf16> to memref<8x32xbf16, strided<...>>
    memref.copy %s1, %s1b : ...   (%s1b the same view as %s1)

(upstream MLIR, reproducer in the wiki). The scratch buffer would be a device
allocation inside a kernel, which the XPU lowering can't take. Written straight
into ``%s0`` at the copy, the tile reaches the same memory with the same values:
nothing else reads the scratch buffer. A copy between two subviews of one buffer
with the same offsets, sizes and strides changes nothing.

Exact patterns:

- a ``memref.copy`` from a ``memref.alloc`` or ``gpu.alloc`` (static shape,
  identity layout) whose other uses are one ``vector.transfer_write`` before the
  copy in the same block, writing all of it (zero indices, all in bounds, no mask,
  minor identity map, the vector's shape the buffer's), and deallocations: the
  write moves to the copy, onto its target; the copy, the allocation and its
  deallocations go;
- a ``memref.copy`` between two ``memref.subview`` ops of one buffer with the same
  offsets, sizes and strides (operands and static values): it goes.

- a ``vector.transfer_write`` into a ``memref`` with static strides in the dims it
  keeps, no mask, all
  in bounds, whose permutation map keeps the vector's dims in order but drops a
  memref dim between two it keeps (the in-place store of a slice at a fixed
  middle index, e.g. ``x[t, h, 1, :]`` of heads ``h``): written onto the
  rank-reduced ``memref.subview`` of that slice at zero indices. Lowered as it is,
  the unit dim stays inside the tile (a 3D store), which the XeGPU kernel
  classes don't take.

Anything else is left alone.
"""

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import memref
from mlir.dialects import vector

_ALLOCS = ("memref.alloc", "gpu.alloc")
_DEALLOCS = ("memref.dealloc", "gpu.dealloc")


def _owner(value: ir.Value) -> ir.Operation | None:
    owner = value.owner
    if isinstance(owner, ir.OpView):
        return owner.operation
    return owner if isinstance(owner, ir.Operation) else None


def _users(value: ir.Value) -> list[ir.Operation]:
    users = []
    for use in value.uses:
        owner = use.owner
        users.append(owner.operation if isinstance(owner, ir.OpView) else owner)
    return users


def _before(first: ir.Operation, second: ir.Operation) -> bool:
    """Whether ``first`` comes before ``second`` in their (common) block."""
    if first.block != second.block:
        return False
    for op in first.block.operations:
        op = op.operation if isinstance(op, ir.OpView) else op
        if op == first:
            return True
        if op == second:
            return False
    return False


def _identity_layout(memref_type: ir.MemRefType) -> bool:
    layout = ir.AffineMapAttr(memref_type.layout).value
    return layout == ir.AffineMap.get_identity(memref_type.rank)


def _full_write(write: ir.Operation, buffer: ir.Value) -> bool:
    """Whether ``write`` is a ``vector.transfer_write`` of all of ``buffer``."""
    if write.name != "vector.transfer_write" or write.operands[1] != buffer:
        return False
    if write.parent is not None and write.parent.name == "vector.mask":
        return False
    view = write.opview
    if view.mask is not None:
        return False
    buffer_type = ir.MemRefType(buffer.type)
    vector_type = ir.VectorType(view.valueToStore.type)
    if list(vector_type.shape) != list(buffer_type.shape):
        return False
    if not all(ir.BoolAttr(flag).value for flag in view.in_bounds):
        return False
    affine_map = ir.AffineMapAttr(view.permutation_map).value
    if affine_map != ir.AffineMap.get_minor_identity(
        affine_map.n_dims, vector_type.rank
    ):
        return False
    for index in view.indices:
        owner = _owner(index)
        if owner is None or owner.name != "arith.constant":
            return False
        if ir.IntegerAttr(owner.attributes["value"]).value != 0:
            return False
    return True


def _forward(copy: ir.Operation) -> bool:
    source, target = copy.operands[0], copy.operands[1]
    alloc = _owner(source)
    if alloc is None or alloc.name not in _ALLOCS or alloc.name == "gpu.alloc" and (
        len(alloc.operands) != 0
    ):
        return False
    source_type = ir.MemRefType(source.type)
    if not source_type.has_static_shape or not _identity_layout(source_type):
        return False
    users = _users(source)
    writes = [u for u in users if u != copy and u.name not in _DEALLOCS]
    if users.count(copy) != 1 or len(writes) != 1:
        return False
    write = writes[0]
    if not _full_write(write, source) or not _before(write, copy):
        return False
    view = write.opview
    with ir.InsertionPoint(copy), copy.location:
        vector.TransferWriteOp(
            None,
            view.valueToStore,
            target,
            list(view.indices),
            view.permutation_map,
            view.in_bounds,
        )
    copy.erase()
    write.erase()
    for user in _users(source):
        user.erase()
    alloc.erase()
    return True


def _same_view(a: ir.Value, b: ir.Value) -> bool:
    first, second = _owner(a), _owner(b)
    if first is None or second is None:
        return False
    if first.name != "memref.subview" or second.name != "memref.subview":
        return False
    if a.type != b.type or list(first.operands) != list(second.operands):
        return False
    return all(
        str(first.attributes[name]) == str(second.attributes[name])
        for name in ("static_offsets", "static_sizes", "static_strides")
    )


def _inner_dropped(affine_map: ir.AffineMap) -> list[int] | None:
    """The kept memref dims of a write map that keeps dims in increasing order and
    drops one between two kept ones; ``None`` otherwise."""
    kept = []
    for expr in affine_map.results:
        if not isinstance(expr, ir.AffineDimExpr):
            return None
        kept.append(expr.position)
    if kept != sorted(set(kept)) or not kept:
        return None
    if all(b == a + 1 for a, b in zip(kept, kept[1:])):
        return None  # only leading or trailing dims dropped
    return kept


def _rank_reduce_write(write: ir.Operation) -> bool:
    view = write.opview
    if view.mask is not None or write.results:
        return False
    if write.parent is not None and write.parent.name == "vector.mask":
        return False
    base = view.base
    if not isinstance(base.type, ir.MemRefType):
        return False
    base_type = ir.MemRefType(base.type)
    if not all(ir.BoolAttr(flag).value for flag in view.in_bounds):
        return False
    kept = _inner_dropped(ir.AffineMapAttr(view.permutation_map).value)
    if kept is None:
        return False
    vector_type = ir.VectorType(view.valueToStore.type)
    sizes = [1] * base_type.rank
    for dim, extent in zip(kept, vector_type.shape, strict=True):
        sizes[dim] = extent
    try:
        strides, _ = base_type.get_strides_and_offset()
    except (RuntimeError, ValueError):
        return False
    dynamic = ir.ShapedType.get_dynamic_size()
    if not base_type.has_static_shape and (
        ir.ShapedType.get_dynamic_stride_or_offset() in [strides[d] for d in kept]
    ):
        # A runtime size outside the kept dims (e.g. a token count) is taken.
        return False
    with ir.InsertionPoint(write), write.location:
        view_type = ir.MemRefType.get(
            list(vector_type.shape),
            base_type.element_type,
            ir.StridedLayoutAttr.get(dynamic, [strides[d] for d in kept]),
            base_type.memory_space,
        )
        sub = memref.SubViewOp(
            view_type,
            base,
            list(view.indices),
            [],
            [],
            [dynamic] * base_type.rank,
            sizes,
            [1] * base_type.rank,
        )
        zero = arith.constant(ir.IndexType.get(), 0)
        vector.TransferWriteOp(
            None,
            view.valueToStore,
            sub.result,
            [zero] * vector_type.rank,
            ir.AffineMap.get_minor_identity(vector_type.rank, vector_type.rank),
            [True] * vector_type.rank,
        )
    write.erase()
    return True


def forward_tile_copies(module: ir.Module) -> int:
    """The rewrites of the module docstring wherever they match; how many."""
    copies: list[ir.Operation] = []

    def visit(op: ir.Operation) -> ir.WalkResult:
        if op.name == "memref.copy":
            copies.append(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    writes: list[ir.Operation] = []

    def visit_writes(op: ir.Operation) -> ir.WalkResult:
        if op.name == "vector.transfer_write":
            writes.append(op)
        return ir.WalkResult.ADVANCE

    done = 0
    for copy in copies:
        if _same_view(copy.operands[0], copy.operands[1]):
            copy.erase()
            done += 1
        elif _forward(copy):
            done += 1
    module.operation.walk(visit_writes)
    for write in writes:
        done += _rank_reduce_write(write)
    return done
