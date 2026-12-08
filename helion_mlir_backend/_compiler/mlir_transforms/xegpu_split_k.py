"""A GEMM's K steps split across groups of subgroups of one workgroup: the third entry,
``sg_k``, of a GEMM kernel's ``xegpu_sg_tiles`` (``[sg_m, sg_n, sg_k]``), on the layouts
:mod:`.xegpu_layouts` derives.

``S = k_tile / sg_k`` groups of ``G`` subgroups, ``G`` the ``[sg_m, sg_n]`` grid of the
workgroup tile, ``S * G`` subgroups in all. Group ``s`` runs the K loop on chunk ``s`` of
each K step (``sg_k`` elements from ``k + s * sg_k``) into an accumulator of its own and
writes it to shared local memory (SLM). After a ``gpu.barrier``, group 0 reads the ``S``
partial tiles, adds them in group order and runs the epilogue: the ops after the loop.
The sums differ from the unsplit kernel's in rounding only (the order of the K terms).

Why: a GEMM of a few rows reads its weight once whatever the tile, so its workgroups are
few and their subgroups few; splitting K multiplies the subgroups reading the weight per
workgroup, as oneDNN's skinny GEMM does (its K split over 8 threads with an SLM
reduction). Triton's ``num_warps`` splits a program over M and N only.

Each group's code is an ``scf.if`` on the subgroup id carrying upstream's
``sg_id_range`` (``#xegpu.range<[s * G, (s + 1) * G]>``): upstream distributes the
workgroup-level ops inside over those ``G`` subgroups only, so every group has the
layout of the unsplit kernel's ``[sg_m, sg_n]`` grid, with its transposed reads and
prefetches. Upstream has no form with one loop: a batched DPAS would need the K chunks of
a row-major tile as its leading dim, which no 3D descriptor holds (the XeVM lowering
takes leading strides of whole rows), and the ``vector.shape_cast`` and transpose that
would make them abort upstream's layout propagation ("dimensions being collapsed must be
adjacent in order").

:func:`split_k` rewrites exactly this form of a ``gpu.func`` and refuses anything else
(:class:`SplitKError`, the IR left as it was), as the config asked for the split:

- one ``xegpu.dpas``, in an ``scf.for`` at the top level of the function with a constant
  step, carrying one 2D f32 vector: the DPAS's accumulator, its result yielded;
- in that loop nothing but ``xegpu.load_nd`` of descriptors made before it, whose offset
  in the K dim is the loop's induction variable and whose other offsets are defined
  outside the loop, ``vector.transpose`` and ``arith.truncf`` from those reads to the
  DPAS's operands, the DPAS and the yield; the tiles are one K step long;
- before the loop, no stores (all ``S * G`` subgroups run it);
- after the loop, only elementwise math, constants, ``vector.broadcast``, views of
  buffers, descriptors, ``load_nd`` and ``store_nd``: group 0 runs it alone, so nothing in
  it may wait for the other subgroups (a reduction across subgroups waits at a barrier).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

from mlir import ir
from mlir.dialects import memref
from mlir.dialects import scf
from mlir.dialects import xegpu

from .xegpu_elementwise import MAX_SUBGROUPS

if TYPE_CHECKING:
    from collections.abc import Sequence

SG_K_MULTIPLE = 16
"""``sg_k`` is a multiple of the K of a DPAS of 16-bit operands."""
SLM_BYTES = 128 * 1024
"""Shared local memory of one workgroup, at most (Xe2: 128 KiB per Xe-core, all of it for
one workgroup). The partial tiles take ``S * wg_m * wg_n`` f32 values."""
RANGE_ATTR = "sg_id_range"
"""Upstream's discardable attribute on ``scf.if``: the subgroups that run its region."""
_OPERAND_CHAIN = frozenset({"vector.transpose", "arith.truncf"})
_LOOP_BODY = frozenset({"xegpu.load_nd", "xegpu.dpas", "scf.yield", *_OPERAND_CHAIN})
_EPILOGUE = frozenset(
    {
        "arith.constant",
        "vector.broadcast",
        "xegpu.create_nd_tdesc",
        "xegpu.load_nd",
        "xegpu.store_nd",
        # Views of a buffer, no access: a tile's surface.
        "memref.subview",
        "memref.cast",
        "memref.collapse_shape",
        "memref.expand_shape",
        "memref.reinterpret_cast",
    }
)
_ELEMENTWISE_PREFIXES = ("arith.", "math.")
_STORES = frozenset({"xegpu.store_nd", "xegpu.store", "xegpu.store_matrix"})


class SplitKError(ValueError):
    """The kernel is not of the form :func:`split_k` rewrites."""


@dataclass(frozen=True)
class Split:
    """How a split lays out a workgroup: ``groups`` (``S``) of ``subgroups`` (``G``)."""

    groups: int
    subgroups: int


def split_counts(
    wg_tile: Sequence[int], k_tile: int, sg_tile: Sequence[int]
) -> Split:
    """The groups and subgroups of ``sg_tile = [sg_m, sg_n, sg_k]`` on a GEMM's
    ``wg_tile`` and K tile; ``ValueError`` naming the limit it misses."""
    sg_m, sg_n, sg_k = sg_tile
    wg_m, wg_n = wg_tile
    if min(sg_m, sg_n, sg_k) <= 0:
        raise ValueError("the entries of a split subgroup tile are positive")
    if wg_m % sg_m or wg_n % sg_n:
        raise ValueError(
            f"[{sg_m}, {sg_n}] does not divide the {wg_m}x{wg_n} workgroup tile"
        )
    if sg_k % SG_K_MULTIPLE:
        raise ValueError(
            f"sg_k = {sg_k} is no multiple of {SG_K_MULTIPLE} (the K of a DPAS)"
        )
    if k_tile % sg_k:
        raise ValueError(f"sg_k = {sg_k} does not divide the K tile of {k_tile}")
    split = Split(k_tile // sg_k, (wg_m // sg_m) * (wg_n // sg_n))
    if split.groups * split.subgroups > MAX_SUBGROUPS:
        raise ValueError(
            f"{split.groups} groups of {split.subgroups} subgroups exceed the maximum "
            f"of {MAX_SUBGROUPS} per workgroup"
        )
    slm = split.groups * wg_m * wg_n * 4
    if split.groups > 1 and slm > SLM_BYTES:
        raise ValueError(
            f"the {split.groups} partial {wg_m}x{wg_n} f32 tiles take {slm} bytes of "
            f"shared local memory, more than the {SLM_BYTES} of a workgroup"
        )
    return split


def _defining(value: ir.Value) -> ir.Operation | None:
    owner = value.owner
    return owner.operation if isinstance(owner, ir.OpView) else None


def _walk(root: ir.Operation) -> list[ir.Operation]:
    ops: list[ir.Operation] = []

    def visit(op: ir.Operation) -> ir.WalkResult:
        if op != root:
            ops.append(op)
        return ir.WalkResult.ADVANCE

    root.walk(visit, ir.WalkOrder.PRE_ORDER)
    return ops


def _inside(value: ir.Value, loop: ir.Operation) -> bool:
    """Whether ``value`` is defined in ``loop``'s body."""
    op = value.owner.owner if isinstance(value, ir.BlockArgument) else value.owner
    while op is not None:
        op = op.operation
        if op == loop:
            return True
        op = op.parent
    return False


def _constant_int(value: ir.Value) -> int | None:
    op = _defining(value)
    if op is None or op.name != "arith.constant":
        return None
    attr = op.attributes["value"]
    return ir.IntegerAttr(attr).value if isinstance(attr, ir.IntegerAttr) else None


@dataclass
class _Read:
    load: ir.Operation
    k_dim: int
    """The dim of the loaded tile that is the DPAS's K."""
    k_operand: int
    """The operand of ``load`` holding the K offset (the induction variable)."""


@dataclass
class _Form:
    loop: ir.Operation
    reads: list[_Read]
    epilogue: list[ir.Operation]
    step: int


def _read_of(
    operand: ir.Value, k_dim: int, loop: ir.Operation
) -> tuple[ir.Operation, int]:
    """The ``load_nd`` a DPAS operand is read by (through transposes and truncations)
    and the K dim of its tile, from ``k_dim`` of the operand."""
    value = operand
    while True:
        op = _defining(value)
        if op is None or not _inside(value, loop):
            raise SplitKError("a DPAS operand that is not read in the K loop")
        if op.name == "xegpu.load_nd":
            return op, k_dim
        if op.name not in _OPERAND_CHAIN:
            raise SplitKError(f"a DPAS operand computed by '{op.name}' in the K loop")
        if op.name == "vector.transpose":
            k_dim = list(ir.DenseI64ArrayAttr(op.attributes["permutation"]))[k_dim]
        value = op.operands[0]


def _match(func: ir.Operation) -> _Form:
    dpas_ops = [op for op in _walk(func) if op.name == "xegpu.dpas"]
    if len(dpas_ops) != 1:
        raise SplitKError(f"{len(dpas_ops)} DPAS ops (one GEMM expected)")
    (dpas,) = dpas_ops
    loop = dpas.parent.operation if dpas.parent is not None else None
    if loop is None or loop.name != "scf.for" or loop.parent.operation != func:
        raise SplitKError("the DPAS is not in a K loop at the kernel's top level")
    body = loop.regions[0].blocks[0]
    if len(loop.results) != 1 or len(body.arguments) != 2:
        raise SplitKError("the K loop carries more than the accumulator")
    acc_type = loop.results[0].type
    if not (
        isinstance(acc_type, ir.VectorType)
        and ir.VectorType(acc_type).rank == 2
        and isinstance(ir.VectorType(acc_type).element_type, ir.F32Type)
    ):
        raise SplitKError(f"the K loop carries {acc_type}, not a 2D f32 accumulator")
    step = _constant_int(loop.operands[2])
    if step is None:
        raise SplitKError("the K loop's step is not a constant")
    ops = [op.operation for op in body.operations]
    other = [op.name for op in ops if op.name not in _LOOP_BODY]
    if other:
        raise SplitKError(f"'{other[0]}' in the K loop (only reads and the DPAS)")
    yielded = ops[-1].operands
    if (
        len(dpas.operands) != 3
        or dpas.operands[2] != body.arguments[1]
        or len(yielded) != 1
        or yielded[0] != dpas.results[0]
    ):
        raise SplitKError("the DPAS does not accumulate into the carried vector")
    reads: list[_Read] = []
    for index, k_dim in ((0, 1), (1, 0)):
        load, load_k_dim = _read_of(dpas.operands[index], k_dim, loop)
        reads.append(_check_read(load, load_k_dim, loop, step, body))
    loads = [op for op in ops if op.name == "xegpu.load_nd"]
    if len(loads) != 2 or reads[0].load == reads[1].load:
        raise SplitKError("reads in the K loop other than one for each DPAS operand")
    for op in ops:
        if op.name in _OPERAND_CHAIN or op.name == "xegpu.load_nd":
            if len(list(op.results[0].uses)) != 1:
                raise SplitKError(f"a '{op.name}' in the K loop with several users")
    top = [op.operation for op in func.regions[0].blocks[0].operations]
    position = top.index(loop)
    stores = [op.name for op in top[:position] if _writes(op)]
    if stores:
        raise SplitKError(f"'{stores[0]}' before the K loop")
    epilogue = top[position + 1 : -1]
    for op in epilogue:
        if op.regions or not (
            op.name in _EPILOGUE or op.name.startswith(_ELEMENTWISE_PREFIXES)
        ):
            raise SplitKError(
                f"'{op.name}' after the K loop: one group runs the epilogue alone, so "
                "it takes elementwise math, broadcasts, tile reads and stores only"
            )
    return _Form(loop, reads, epilogue, step)


def _writes(op: ir.Operation) -> bool:
    return any(nested.name in _STORES for nested in [op, *_walk(op)])


def _check_read(
    load: ir.Operation, k_dim: int, loop: ir.Operation, step: int, body: ir.Block
) -> _Read:
    desc = _defining(load.operands[0])
    if desc is None or desc.name != "xegpu.create_nd_tdesc" or _inside(
        load.operands[0], loop
    ):
        raise SplitKError("a read of a descriptor not made before the K loop")
    shape = ir.VectorType(load.results[0].type).shape
    if shape[k_dim] != step:
        raise SplitKError(
            f"a tile of {shape[k_dim]} K elements in K steps of {step}"
        )
    dynamic = ir.ShapedType.get_dynamic_size()
    operands = list(load.operands)[1:]
    position = 0
    k_operand = None
    for dim, offset in enumerate(ir.DenseI64ArrayAttr(load.attributes["const_offsets"])):
        if offset != dynamic:
            if dim == k_dim:
                raise SplitKError("a read at a constant K offset in the K loop")
            continue
        value = operands[position]
        if dim == k_dim:
            if value != body.arguments[0]:
                raise SplitKError("a read whose K offset is not the induction variable")
            k_operand = 1 + position
        elif _inside(value, loop):
            raise SplitKError("a read whose offset is computed in the K loop")
        position += 1
    assert k_operand is not None
    return _Read(load, k_dim, k_operand)


def _with_shape(type_: ir.Type, dim: int, size: int) -> ir.Type:
    """``type_`` (a vector or ``tensor_desc``) with ``size`` elements in ``dim``."""
    if isinstance(type_, ir.VectorType):
        vector = ir.VectorType(type_)
        shape = list(vector.shape)
        shape[dim] = size
        return ir.VectorType.get(shape, vector.element_type)
    text = str(type_)
    match = re.fullmatch(r"!xegpu\.tensor_desc<((?:\d+x)+)(.*)", text)
    if match is None:
        raise SplitKError(f"a descriptor of type {text}")
    shape = [int(part) for part in match.group(1).split("x")[:-1]]
    shape[dim] = size
    return ir.Type.parse(
        "!xegpu.tensor_desc<" + "".join(f"{n}x" for n in shape) + match.group(2)
    )


def _index(value: int) -> ir.Value:
    index = ir.IndexType.get()
    return ir.Operation.create(
        "arith.constant",
        results=[index],
        attributes={"value": ir.IntegerAttr.get(index, value)},
    ).results[0]


def _binary(name: str, lhs: ir.Value, rhs: ir.Value, **attributes: ir.Attribute) -> ir.Value:
    return ir.Operation.create(
        name, results=[lhs.type], operands=[lhs, rhs], attributes=attributes
    ).results[0]


def _in_group(sgid: ir.Value, start: int, size: int) -> ir.Value:
    """``start <= sgid < start + size``, as one unsigned compare."""
    relative = sgid if start == 0 else _binary("arith.subi", sgid, _index(start))
    ult = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 6)
    return ir.Operation.create(
        "arith.cmpi",
        results=[ir.IntegerType.get_signless(1)],
        operands=[relative, _index(size)],
        attributes={"predicate": ult},
    ).results[0]


def _group(sgid: ir.Value, start: int, size: int) -> tuple[scf.IfOp, ir.Operation]:
    """An ``scf.if`` run by subgroups ``[start, start + size)`` (``sg_id_range``), and its
    region's terminator."""
    branch = scf.IfOp(_in_group(sgid, start, size))
    branch.operation.attributes[RANGE_ATTR] = ir.Attribute.parse(
        f"#xegpu.range<[{start}, {start + size}]>"
    )
    with ir.InsertionPoint(branch.then_block):
        terminator = scf.YieldOp([])
    return branch, terminator.operation


def _chunk_loop(
    form: _Form, clone: ir.Operation, descs: dict[ir.Operation, ir.Value], start: int, size: int
) -> None:
    """Point ``clone`` (of the K loop) at chunk ``[k + start, k + start + size)`` of
    each K step: reads through ``descs`` (the descriptors of ``size`` K elements), at
    the shifted offset, and the tiles from them shrunk to it."""
    body = clone.regions[0].blocks[0]
    original = [op.operation for op in form.loop.regions[0].blocks[0].operations]
    cloned = [op.operation for op in body.operations]
    shifted = body.arguments[0]
    if start:
        with ir.InsertionPoint.at_block_begin(body):
            shifted = _binary("arith.addi", body.arguments[0], _index(start))
    k_dims: dict[ir.Value, int] = {}
    for old, new in zip(original, cloned, strict=True):
        read = next((r for r in form.reads if r.load == old), None)
        if read is not None:
            new.operands[0] = descs[_defining(old.operands[0])]
            new.operands[read.k_operand] = shifted
            new.results[0].set_type(
                _with_shape(new.results[0].type, read.k_dim, size)
            )
            k_dims[new.results[0]] = read.k_dim
        elif new.name in _OPERAND_CHAIN:
            source = new.operands[0]
            k_dim = k_dims[source]
            if new.name == "vector.transpose":
                permutation = list(ir.DenseI64ArrayAttr(new.attributes["permutation"]))
                k_dim = permutation.index(k_dim)
            new.results[0].set_type(_with_shape(new.results[0].type, k_dim, size))
            k_dims[new.results[0]] = k_dim


def split_k(func: ir.Operation, sg_tile: Sequence[int]) -> Split:
    """Split the K steps of the GEMM ``func`` (a ``gpu.func`` before layouts) across
    ``S`` groups of subgroups, ``sg_tile = [sg_m, sg_n, sg_k]``: see the module
    docstring. :class:`SplitKError` (IR untouched) for another form or a tile that does
    not fit; a split into one group leaves the IR as it is."""
    form = _match(func)
    acc = form.loop.results[0]
    acc_type = ir.VectorType(acc.type)
    wg_m, wg_n = acc_type.shape
    try:
        split = split_counts((wg_m, wg_n), form.step, sg_tile)
    except ValueError as exc:
        raise SplitKError(str(exc)) from None
    if split.groups == 1:
        return split
    sg_k = sg_tile[2]
    groups, size = split.groups, split.subgroups
    with form.loop.location, ir.InsertionPoint(form.loop):
        descs: dict[ir.Operation, ir.Value] = {}
        for read in form.reads:
            old = _defining(read.load.operands[0])
            if old not in descs:
                new = old.clone(ip=ir.InsertionPoint(form.loop))
                new.results[0].set_type(
                    _with_shape(old.results[0].type, read.k_dim, sg_k)
                )
                descs[old] = new.results[0]
        i8 = ir.IntegerType.get_signless(8)
        slm_space = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 3)
        slm_type = ir.MemRefType.get(
            [groups * wg_m * wg_n * 4], i8, memory_space=slm_space
        )
        slm = memref.AllocaOp(slm_type, [], []).result
        partials = xegpu.create_mem_desc(
            ir.Type.parse(f"!xegpu.mem_desc<{groups * wg_m}x{wg_n}xf32>"), slm
        )
        sgid = ir.Operation.create(
            "gpu.subgroup_id", results=[ir.IndexType.get()]
        ).results[0]
        zero = ir.Operation.create(
            "arith.constant",
            results=[acc_type],
            attributes={
                "value": ir.DenseElementsAttr.get_splat(
                    acc_type, ir.FloatAttr.get(acc_type.element_type, 0.0)
                )
            },
        ).results[0]
        for group in range(groups):
            branch, terminator = _group(sgid, group * size, size)
            with ir.InsertionPoint(terminator):
                clone = form.loop.clone(ip=ir.InsertionPoint(terminator))
                if group:
                    clone.operands[3] = zero
                _chunk_loop(form, clone, descs, group * sg_k, sg_k)
                xegpu.store_matrix(clone.results[0], partials, [], [group * wg_m, 0])
        ir.Operation.create("gpu.barrier")
        branch, terminator = _group(sgid, 0, size)
        with ir.InsertionPoint(terminator):
            total = None
            for group in range(groups):
                part = xegpu.load_matrix(acc_type, partials, [], [group * wg_m, 0])
                total = part if total is None else _binary("arith.addf", total, part)
    acc.replace_all_uses_with(total)
    for op in form.epilogue:
        op.move_before(terminator)
    form.loop.erase()
    for old in descs:
        if not any(True for _ in old.results[0].uses):
            old.erase()
    return split
