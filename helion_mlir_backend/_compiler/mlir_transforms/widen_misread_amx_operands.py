"""``widen_misread_amx_operands``: bf16 x bf16 -> f32 ``vector.contract`` ops that
upstream's AMX rewrite isn't known to compute right are moved off AMX: both
operands are widened to f32 (``arith.extf``), which the rewrite doesn't take. The
contraction lowers on the f32 path, as on a host without AMX.

The rewrite (``x86.vector_contract_to_amx_dot_product``) matches sizes and element
types. It replaces the reads of the operands and of the accumulator by tile loads at
the contraction, or rebuilds the K loop around it (and the loop around that one),
without checking what it assumes. This is the list of what is known to be computed
right; every other contraction is matched:

- **Reads:** the operands and the accumulator (what its loops start it from) are
  plain reads of a memref: no mask, in bounds, the memref's inner dims in order,
  innermost stride 1. The rewrite ignores all of these.
- **Memory:** nothing writes what is read between the read and the contraction, in a
  loop around it too. The memory can be told apart from other memory: an allocation
  or a function argument. Or it's a constant (e.g. zeros that several accumulators
  start from). One-shot bufferization may give two pads of one shape one
  buffer, as a read vector needs no memory once it's read, and two GEMMs starting
  from equal accumulators share one read after CSE.
- **Product:** a 16x16 block with the maps ``(m, k)``, ``(k, n)`` and ``(m, n)``, or
  ``(m, k, v)``, ``(k, n, v)`` and ``(m, n)`` with pairs ``v``, unit dims aside. The
  rewrite tells the dims by their sizes: it takes a right operand ``[n, k]`` of
  ``16x32`` for ``32 x 16`` rows of K. Unit dims between the others are of memref dims
  with the same stride: a tile of ``[m, t, k, v]`` at one ``t`` is loaded with the
  stride of ``t`` from row to row.
- **Tile of a K loop:** 2x2 blocks, unless the rewrite needs no loop over the tile's
  rows after the K loop, which it bounds by the columns (for a flat right operand of
  1x2 blocks ``clamp_loops_to_buffers`` stops that loop at the last row). If the
  accumulators aren't updated in place, they're read from a memref of the tile's
  size, and the products are in the order of their blocks: the rewrite goes by the
  number of a result.
- **Nest of a K loop** (the accumulator is an iter arg of the ``scf.for`` around the
  contraction, and maybe of one more loop): see ``_is_known_nest``.

Other element types are left alone, and so is every contraction on a target without
AMX (the rewrite matches no register tile there).
"""

from lighthouse.execution.target import TargetInfo
from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import memref
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects import vector
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .amx_k_loops import AmxTile
from .amx_k_loops import amx_tile
from .amx_k_loops import loop_init
from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import int_constant
from .utils import is_within
from .utils import opview
from .utils import payload_ops

# The column of the second RHS read of a pair the rewrite packs together.
_PAIR_COLUMN = 16
# K of a product with a flat RHS.
_FLAT_K = 32


# Views of memory, and ops that only read it.
_VIEWS = (
    "memref.subview",
    "memref.expand_shape",
    "memref.collapse_shape",
    "memref.cast",
    "memref.reinterpret_cast",
)
_NOT_WRITING = (
    *_VIEWS,
    "vector.transfer_read",
    "vector.load",
    "vector.maskedload",
    "memref.dim",
    "memref.load",
    "memref.extract_aligned_pointer_as_index",
)


def _element_type(value: ir.Value) -> ir.Type | None:
    if not isinstance(value.type, ir.VectorType):
        return None
    return ir.VectorType(value.type).element_type


def is_plain_read(value: ir.Value) -> bool:
    """Whether ``value`` is a read the AMX rewrite loads right (see the module
    docstring)."""
    if not isinstance(value, ir.OpResult):
        return False
    read = opview(value.owner)
    if not isinstance(read, vector.TransferReadOp):
        return False
    if read.mask is not None or read.operation.parent.name == "vector.mask":
        return False
    if not isinstance(read.base.type, ir.MemRefType):
        return False
    if not all(ir.BoolAttr(flag).value for flag in read.in_bounds):
        return False
    base_type = ir.MemRefType(read.base.type)
    try:
        strides, _ = base_type.get_strides_and_offset()
    except (RuntimeError, ValueError):
        return False
    if not strides or strides[-1] != 1:
        return False
    permutation = read.permutation_map.value
    return permutation == ir.AffineMap.get_minor_identity(
        base_type.rank, len(permutation.results)
    )


def _k_loop(op: vector.ContractionOp) -> scf.ForOp | None:
    """The ``scf.for`` whose body holds ``op`` and whose iter arg is its
    accumulator: the K loop the AMX rewrite rebuilds."""
    acc = op.acc
    if not isinstance(acc, ir.BlockArgument) or acc.owner != op.operation.block:
        return None
    loop = acc.owner.owner
    if loop is None or loop.name != "scf.for" or acc.arg_number == 0:
        return None
    return opview(loop)


def _is_loop_view(read: vector.TransferReadOp, loops: list[scf.ForOp]) -> bool:
    """Whether the rewrite finds the place of ``read`` in each iteration of ``loops``,
    the K loop first: its memref is a subview at the loops' induction variables. It
    takes the first dynamic offset for a variable that isn't there, which is harmless
    for a loop around K if that one is K, set last. What else the subview is made from
    stays where it is, so it must be defined outside the loops."""
    base = read.base
    if not isinstance(base, ir.OpResult):
        return False
    view = opview(base.owner)
    if not isinstance(view, memref.SubViewOp):
        return False
    offsets = list(view.offsets)
    variables = [loop.induction_variable for loop in loops]
    k, *outer = variables
    return (
        k in offsets
        and all(iv in offsets or offsets[0] == k for iv in outer)
        and not any(
            is_within(value, loops[-1].operation)
            for value in view.operands
            if value not in variables
        )
    )


def _is_packed_from_origin(read: vector.TransferReadOp) -> bool:
    """Whether the rewrite's VNNI packing of the flat RHS ``read`` (32 x 32
    from its view's origin, paired along N) gets its elements: indices all
    0 but the last, 0 or 16."""
    indices = [int_constant(index) for index in read.indices]
    return all(index == 0 for index in indices[:-1]) and indices[-1:] in (
        [0],
        [_PAIR_COLUMN],
    )


def _is_vnni(value: ir.Value) -> bool:
    shape = ir.VectorType(value.type).shape
    return len(shape) > 2 and shape[-1] == 2


def _runs_whole_steps(loop: scf.ForOp) -> bool:
    """Whether ``loop`` runs at least once, by constant bounds, and its last iteration
    is one step below the upper bound."""
    lower, upper, step = (int_constant(v) for v in list(loop.operation.operands)[:3])
    if lower is None or upper is None or step is None:
        return False
    return lower < upper and (upper - lower) % step == 0


def _carrying_loops(op: vector.ContractionOp, loop: scf.ForOp) -> list[scf.ForOp]:
    """The loops that carry the accumulator of ``op``, from its K loop ``loop`` up."""
    loops = [loop]
    tile = amx_tile(op)
    while tile is not None and loops[-1].operation != tile.owner:
        loops.append(opview(loops[-1].operation.parent))
    return loops


def _is_known_nest(op: vector.ContractionOp) -> bool:
    """Whether the rewrite rebuilds the loops around ``op`` that carry its accumulator
    right, or leaves them. It makes new ones with the products alone, above the old
    ones:

    - nothing in the loops writes an operand: the products read it as it is before;
    - the operands' memrefs are subviews at the loops' induction variables, which the
      rewrite re-creates in the new loops.

    A flat right operand (``K x N``) is packed to VNNI a block ahead, into two buffers
    in turn, and the last block of a loop is a loop of its own:

    - it's read from its view's origin, or column 16 of it: the pair packed together;
    - the loops run at least once, in whole steps, by constant bounds;
    - of two loops both start at 0, the inner one in steps of 32: the block after the
      last one of K is that at 0, and the buffers' turns count from 0.
    """
    loop = _k_loop(op)
    if loop is None:
        return True
    loops = _carrying_loops(op, loop)
    lhs, rhs = (opview(value.owner) for value in (op.lhs, op.rhs))
    if not (_is_loop_view(lhs, loops[:1]) and _is_loop_view(rhs, loops[:1])):
        return False
    if len(loops) > 2 or any(int_constant(outer.step) != 1 for outer in loops[1:]):
        return True  # not taken, e.g. chunks of K with a loop in each
    if not (_is_loop_view(lhs, loops) and _is_loop_view(rhs, loops)):
        return False
    if any(_may_write(loops[-1].operation, _root(read.base)) for read in (lhs, rhs)):
        return False
    if _is_vnni(op.rhs):
        return True
    if not _is_packed_from_origin(rhs) or not all(map(_runs_whole_steps, loops)):
        return False
    return len(loops) == 1 or (
        all(int_constant(nested.lowerBound) == 0 for nested in loops)
        and int_constant(loop.step) == _FLAT_K
    )


def _root(value: ir.Value) -> ir.Value:
    """The memref ``value`` is a view of."""
    while isinstance(value, ir.OpResult) and value.owner.name in _VIEWS:
        value = value.owner.operands[0]
    return value


def _is_distinct_root(root: ir.Value) -> bool:
    """Whether memory of ``root`` can be told apart from that of other roots: an
    allocation or a function argument."""
    if isinstance(root, ir.OpResult):
        return root.owner.name in ("memref.alloca", "memref.alloc")
    return root.owner.owner.operation.name == "func.func"


def _is_constant(root: ir.Value) -> bool:
    """Whether ``root`` is a constant global, which nothing writes."""
    if not isinstance(root, ir.OpResult):
        return False
    get_global = opview(root.owner)
    if not isinstance(get_global, memref.GetGlobalOp):
        return False
    module = get_global.operation.parent
    while module.name != "builtin.module":
        module = module.parent
    symbol = ir.FlatSymbolRefAttr(get_global.operation.attributes["name"]).value
    return "constant" in ir.SymbolTable(module)[symbol].attributes


def _may_write(op: ir.Operation, root: ir.Value) -> bool:
    """Whether ``op`` or an op nested in it may write ``root`` or a view of it."""
    found = False

    def visit(nested: ir.Operation) -> ir.WalkResult:
        nonlocal found
        if nested.name in _NOT_WRITING:
            return ir.WalkResult.ADVANCE
        operands = list(nested.operands)
        if nested.name == "memref.copy":
            operands = operands[1:]
        for operand in operands:
            if not isinstance(operand.type, ir.MemRefType):
                continue
            written = _root(operand)
            if written == root or not _is_distinct_root(written):
                found = True
                return ir.WalkResult.INTERRUPT
        return ir.WalkResult.ADVANCE

    op.walk(visit)
    return found


def is_stale_read(value: ir.Value, op: vector.ContractionOp) -> bool:
    """Whether the read ``value`` of ``op`` is of memory written after it, before
    ``op`` or in a loop around it, or of memory that can't be told apart."""
    if not isinstance(value, ir.OpResult):
        return False
    read = opview(value.owner)
    if isinstance(read, vector.LoadOp):
        return True  # loaded by the rewrite, but not analysed here
    if not isinstance(read, vector.TransferReadOp):
        return False
    root = _root(read.base)
    if _is_constant(root):
        return False
    if not _is_distinct_root(root):
        return True
    block = read.operation.block
    ancestor = op.operation
    while ancestor.block != block:
        ancestor = ancestor.parent
        if ancestor is None or not isinstance(ancestor, ir.Operation):
            return False
    after = False
    for between in block.operations:
        if between == read.operation:
            after = True
        elif after and _may_write(between, root):
            return True
        if between == ancestor:
            return False
    return False


def is_amx_candidate(op: vector.ContractionOp) -> bool:
    """Whether ``op`` has the element types the AMX rewrite takes for bf16."""
    return (
        isinstance(_element_type(op.lhs), ir.BF16Type)
        and isinstance(_element_type(op.rhs), ir.BF16Type)
        and isinstance(_element_type(op.acc), ir.F32Type)
    )


def _is_taken(op: vector.ContractionOp) -> bool:
    """Whether the rewrite takes ``op`` for a product of tiles by the sizes of its
    operands: it accepts any of 1 and 16, and one other, the pairs or 32 of K."""
    lhs, rhs, acc = (
        [size for size in ir.VectorType(operand.type).shape if size not in (1, 16)]
        for operand in (op.lhs, op.rhs, op.acc)
    )
    return not acc and lhs == rhs and lhs in ([2], [32])


def _is_tile_product(op: vector.ContractionOp) -> bool:
    """Whether ``op`` is a product of tiles into a 16x16 block, its dims in the order
    the rewrite takes them for."""

    def dims(operand: ir.Value, index: int) -> list[int]:
        """The loops over the dims of ``operand``, without those of size 1."""
        results = ir.AffineMapAttr(op.indexing_maps[index]).value.results
        sizes = ir.VectorType(operand.type).shape
        return [
            ir.AffineDimExpr(dim).position
            for dim, size in zip(results, sizes, strict=True)
            if size != 1
        ]

    lhs, rhs, acc = (
        dims(operand, index) for index, operand in enumerate((op.lhs, op.rhs, op.acc))
    )
    if len(acc) != 2 or not lhs or not rhs:
        return False
    m, n = acc
    k = lhs[1:]
    pairs = k[1:]
    return (
        len(k) in (1, 2)
        and lhs[0] == m
        and m not in k
        and n not in k
        and rhs == [k[0], n, *pairs]
        and (not pairs or ir.VectorType(op.lhs.type).shape[-1] == 2)
    )


def _has_inner_strides(value: ir.Value) -> bool:
    """Whether the dims longer than 1 of the plain read ``value`` have the strides of as
    many innermost dims, which the rewrite loads a tile with."""
    read = opview(value.owner)
    shape = ir.VectorType(value.type).shape
    strides, _ = ir.MemRefType(read.base.type).get_strides_and_offset()
    strides = strides[-len(shape) :]
    longer = [dim for dim, size in enumerate(shape) if size != 1]
    inner = range(len(shape) - len(longer), len(shape))
    unknown = ir.ShapedType.get_dynamic_stride_or_offset()
    return all(
        dim == taken or strides[dim] == strides[taken] != unknown
        for dim, taken in zip(longer, inner, strict=True)
    )


def _reads_tile(start: ir.Value, tile: AmxTile) -> bool:
    """Whether the memref of the accumulator read ``start`` is the tile, which the
    rewrite takes it for. True for an accumulator that isn't read."""
    if not isinstance(start, ir.OpResult):
        return True
    read = opview(start.owner)
    if not isinstance(read, vector.TransferReadOp):
        return True
    shape = ir.ShapedType(read.base.type).shape
    return shape[-2:] == [16 * tile.rows, 16 * tile.columns]


def _leaves_tile(op: vector.ContractionOp) -> bool:
    """Whether the rewrite of the K loop of ``op`` would run its loop over the tile
    after it, on a tile it doesn't fit (see the module docstring)."""
    if _k_loop(op) is None:
        return False
    tile = amx_tile(op)
    if tile is None:
        # Not a tile's products, so which path the rewrite takes isn't known.
        shape = [size for size in ir.VectorType(op.acc.type).shape if size != 1]
        return shape == [16, 16]
    start = loop_init(op.acc)
    read = isinstance(start, ir.OpResult) and start.owner.name == "vector.transfer_read"
    if not (tile.vnni and tile.written_directly):
        if not _reads_tile(start, tile):
            return True
        # Which blocks are neighbours, and which accumulator is whose, goes by number.
        if (read or not tile.vnni) and not tile.row_major:
            return True
    if (tile.rows, tile.columns) == (2, 2):
        return False
    if not tile.vnni:
        # Two columns and fewer rows than columns: clamp_loops_to_buffers.
        return (tile.rows, tile.columns) != (1, 2)
    if isinstance(start, ir.OpResult) and start.owner.name == "arith.constant":
        return False  # no accumulator to add
    return not tile.written_directly


def _is_known(op: vector.ContractionOp) -> bool:
    """Whether the rewrite computes ``op`` right (see the module docstring)."""
    start = loop_init(op.acc)
    reads = [op.lhs, op.rhs]
    if isinstance(start, ir.OpResult) and start.owner.name == "vector.transfer_read":
        reads.append(start)
    return (
        all(map(is_plain_read, reads))
        and not any(is_stale_read(value, op) for value in (op.lhs, op.rhs, start))
        and (
            not _is_taken(op)
            or (_is_tile_product(op) and all(map(_has_inner_strides, reads)))
        )
        and not _leaves_tile(op)
        and _is_known_nest(op)
    )


def _widen(op: vector.ContractionOp) -> None:
    f32 = ir.F32Type.get()
    with ir.InsertionPoint(op), op.location:
        for index in (0, 1):
            value = op.operation.operands[index]
            shape = ir.VectorType(value.type).shape
            op.operation.operands[index] = arith.extf(
                ir.VectorType.get(shape, f32), value
            )


@transform_op(modifies_payload=True)
class WidenMisreadAmxOperandsOp(
    HelionTransformDialect.Operation, name="widen_misread_amx_operands"
):
    """Widen to f32 the operands of every bf16 contraction in the target that
    upstream's AMX rewrite isn't known to compute right (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "WidenMisreadAmxOperandsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        if not TargetInfo.host().is_supported("amx"):
            return DiagnosedSilenceableFailure.Success
        for contract in payload_ops(state, op.target, vector.ContractionOp):
            if is_amx_candidate(contract) and not _is_known(contract):
                _widen(contract)
        return DiagnosedSilenceableFailure.Success


def widen_misread_amx_operands(target: ir.Value) -> WidenMisreadAmxOperandsOp:
    """snake_case wrapper to create a WidenMisreadAmxOperandsOp."""
    return WidenMisreadAmxOperandsOp(target=target)
