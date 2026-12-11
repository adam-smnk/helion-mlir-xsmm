"""``prefetch_paged_loads``: a one-step-ahead ``xegpu.prefetch_nd`` for loads whose
descriptor a loop rebuilds every step from an id it reads (paged K/V).

Upstream's ``insert_prefetch`` (lighthouse's attention and GEMM prefetches) needs a
descriptor defined before the loop and an offset computation of pure ops, so a K/V
block picked per step by ``memref.load %block_table[...]`` gets no prefetch, and the
loop waits for each block (the D 64 prefill kernel spends about 20 % of its time
there). Here the step's own address computation is cloned with the induction variable
advanced one step, at the top of the body, and the block is prefetched; the first
step's block is prefetched before the loop.

Matched exactly: an ``xegpu.load_nd`` directly in an ``scf.for`` of a ``gpu.func``,
whose ``xegpu.create_nd_tdesc`` is in the same body and whose backward slice in that
body holds only ``arith`` ops, ``memref.subview`` / ``collapse_shape`` /
``expand_shape`` and at least one ``memref.load``, of a function argument used by
loads only, at indices defined before the loop or clamped in the body by
``arith.maxsi(arith.minsi(x, c), 0)`` with ``c`` a constant below the static size of
that dimension (so a step past the end reads in bounds). The load's tile is split among
the kernel's subgroups in 2D block prefetches. Any other load is left alone. A deeper
prefetch (two steps ahead) was 1-4 % slower on the prefill kernel.

Kernels of one subgroup per workgroup are left alone too: on vLLM's decode kernel the
prefetch gains 1.6-2.4x at batch 1 but loses up to 1.9x at batch 64 on a B50, where the
loop is bound by DRAM bandwidth; that trade needs a per-kernel choice.
"""

from __future__ import annotations

from mlir import ir

_SHAPE_OPS = frozenset(
    {"memref.subview", "memref.collapse_shape", "memref.expand_shape"}
)
_PREFETCH_ROWS = (32, 16, 8)
_PREFETCH_COLS = (32, 16)


def _op(op: object) -> object:
    """An ``ir.Operation`` for an op view; blocks and ``None`` as they are."""
    return op.operation if isinstance(op, ir.OpView) else op


def _owner(value: ir.Value) -> ir.Operation | ir.Block:
    return _op(value.owner)


def _read_only(value: ir.Value) -> bool:
    return all(_op(use.owner).name == "memref.load" for use in value.uses)


def _constant_int(value: ir.Value) -> int | None:
    owner = _owner(value)
    if isinstance(owner, ir.Block) or owner.name != "arith.constant":
        return None
    attr = owner.attributes["value"]
    return ir.IntegerAttr(attr).value if isinstance(attr, ir.IntegerAttr) else None


def _in_bounds(value: ir.Value, body: ir.Block, size: int | None) -> bool:
    """Whether index ``value`` into a dimension of ``size`` (``None``: dynamic) stays
    in bounds with the induction variable a step further."""
    owner = _owner(value)
    if isinstance(owner, ir.Block):
        return owner != body
    if owner.block != body:
        return True
    if owner.name != "arith.maxsi" or _constant_int(owner.operands[1]) != 0:
        return False
    inner = _owner(owner.operands[0])
    if isinstance(inner, ir.Block) or inner.name != "arith.minsi":
        return False
    upper = _constant_int(inner.operands[1])
    return size is not None and upper is not None and 0 <= upper < size


def _slice(desc: ir.Operation, loop: ir.Operation) -> list[ir.Operation] | None:
    """The ops of ``loop``'s body computing ``desc``, in body order, or ``None``."""
    body = loop.regions[0].blocks[0]
    iv = body.arguments[0]
    found: dict[ir.Operation, None] = {}
    work = [desc]
    loads = 0
    while work:
        op = work.pop()
        if op in found:
            continue
        found[op] = None
        if op.name == "memref.load":
            source = op.operands[0]
            if not isinstance(_owner(source), ir.Block) or not _read_only(source):
                return None
            memref = ir.MemRefType(source.type)
            sizes = [
                None if memref.is_dynamic_dim(dim) else memref.shape[dim]
                for dim in range(memref.rank)
            ]
            indices = list(op.operands)[1:]
            if not all(
                _in_bounds(i, body, size)
                for i, size in zip(indices, sizes, strict=True)
            ):
                return None
            loads += 1
        elif op != desc and not (op.name.startswith("arith.") or op.name in _SHAPE_OPS):
            return None
        for operand in op.operands:
            owner = _owner(operand)
            if isinstance(owner, ir.Block):
                if owner == body and operand != iv:
                    return None
                continue
            if owner.block == body:
                work.append(owner)
            elif owner.parent is not None and _inside(owner, loop):
                return None
    if not loads:
        return None
    order = {_op(op): index for index, op in enumerate(body.operations)}
    return sorted(found, key=lambda op: order[op])


def _inside(op: ir.Operation, loop: ir.Operation) -> bool:
    parent = _op(op.parent)
    while parent is not None:
        if parent == loop:
            return True
        parent = _op(parent.parent)
    return False


def _subgroups(func: ir.Operation) -> int | None:
    if "known_block_size" not in func.attributes:
        return None
    sizes = [int(s) for s in ir.DenseI32ArrayAttr(func.attributes["known_block_size"])]
    threads = sizes[0] * sizes[1] * sizes[2]
    return threads // 16 if threads % 16 == 0 else None


def _layout_attr(
    layout: tuple[int, int], data: tuple[int, int], inst: tuple[int, int]
) -> ir.Attribute:
    return ir.Attribute.parse(
        f"#xegpu.layout<sg_layout = [{layout[0]}, {layout[1]}], "
        f"sg_data = [{data[0]}, {data[1]}], inst_data = [{inst[0]}, {inst[1]}]>"
    )


def _layout(shape: list[int], subgroups: int) -> ir.Attribute | None:
    """One 2D block prefetch per subgroup if the tile splits so, else each
    subgroup's part in several (e.g. a D 128 K/V tile over 4 subgroups)."""
    if len(shape) != 2:
        return None
    for rows in _PREFETCH_ROWS:
        for cols in _PREFETCH_COLS:
            if shape[0] % rows or shape[1] % cols:
                continue
            if (shape[0] // rows) * (shape[1] // cols) != subgroups:
                continue
            return _layout_attr(
                (shape[0] // rows, shape[1] // cols), (rows, cols), (rows, cols)
            )
    for split in range(subgroups, 0, -1):
        across = subgroups // split
        if subgroups % split or shape[0] % split or shape[1] % across:
            continue
        data = (shape[0] // split, shape[1] // across)
        for rows in _PREFETCH_ROWS:
            for cols in _PREFETCH_COLS:
                if data[0] % rows == 0 and data[1] % cols == 0:
                    return _layout_attr((split, across), data, (rows, cols))
    return None


def _emit(
    ops: list[ir.Operation],
    iv: ir.Value,
    step_value: ir.Value,
    load: ir.Operation,
    layout: ir.Attribute,
) -> None:
    """Clone ``ops`` (the last one the descriptor) with ``iv`` read as
    ``step_value`` at the current insertion point, and prefetch the descriptor."""
    mapping: dict[ir.Value, ir.Value] = {iv: step_value}
    clone = None
    for op in ops:
        clone = _op(op.clone())
        for index, operand in enumerate(op.operands):
            if operand in mapping:
                clone.operands[index] = mapping[operand]
        mapping.update(zip(op.results, clone.results, strict=True))
    assert clone is not None
    cached = ir.Attribute.parse("#xegpu.cache_hint<cached>")
    attributes = {"l1_hint": cached, "l2_hint": cached, "l3_hint": cached}
    attributes["layout"] = layout
    if "const_offsets" in load.attributes:
        attributes["const_offsets"] = load.attributes["const_offsets"]
    offsets = [mapping.get(v, v) for v in list(load.operands)[1:]]
    ir.Operation.create(
        "xegpu.prefetch_nd",
        operands=[clone.results[0], *offsets],
        attributes=attributes,
    )


def prefetch_paged_loads(module: ir.Module) -> int:
    """Rewrites ``module`` in place; returns how many loads got a prefetch."""
    found: list[
        tuple[ir.Operation, ir.Operation, list[ir.Operation], ir.Attribute]
    ] = []

    def visit_func(func: ir.Operation) -> None:
        subgroups = _subgroups(func)
        if subgroups is None or subgroups < 2:
            return

        def visit(op: ir.Operation) -> ir.WalkResult:
            op = _op(op)
            if op.name != "xegpu.load_nd":
                return ir.WalkResult.ADVANCE
            loop = _op(op.parent)
            if loop is None or loop.name != "scf.for":
                return ir.WalkResult.ADVANCE
            desc = _owner(op.operands[0])
            if isinstance(desc, ir.Block) or desc.name != "xegpu.create_nd_tdesc":
                return ir.WalkResult.ADVANCE
            if desc.block != op.block:
                return ir.WalkResult.ADVANCE
            ops = _slice(desc, loop)
            if ops is None:
                return ir.WalkResult.ADVANCE
            layout = _layout(list(ir.VectorType(op.results[0].type).shape), subgroups)
            if layout is None:
                return ir.WalkResult.ADVANCE
            found.append((op, loop, ops, layout))
            return ir.WalkResult.ADVANCE

        func.walk(visit)

    def visit_funcs(op: ir.Operation) -> ir.WalkResult:
        op = _op(op)
        if op.name == "gpu.func":
            visit_func(op)
            return ir.WalkResult.SKIP
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit_funcs)
    for load, loop, ops, layout in found:
        body = loop.regions[0].blocks[0]
        iv = body.arguments[0]
        lower, _, step = list(loop.operands)[:3]
        with ir.InsertionPoint(loop), loop.location:
            _emit(ops, iv, lower, load, layout)
        with ir.InsertionPoint.at_block_begin(body), loop.location:
            ahead = ir.Operation.create(
                "arith.addi", results=[iv.type], operands=[iv, step]
            ).results[0]
            _emit(ops, iv, ahead, load, layout)
    return len(found)
