"""``sfc_remap_runtime_forall``: lighthouse's space-filling-curve tile order
for grids of runtime extent.

lighthouse's ``sfc_remap_forall`` turns a contraction's two-dimensional
``scf.forall`` into a one-dimensional one that visits the tiles along a
generalized Hilbert curve (gilbert2d): neighbouring iterations share operand
tiles in cache. It reads the curve from constant tables, so it only takes
loops of static extent; a grid of runtime extent (a token count) keeps the
row-major order.

This op takes the loops it leaves: the same match (a contraction whose
operand slices use both induction variables of an enclosing 2-D forall from
0 with step 1), at least one runtime upper bound. The loop becomes a 1-D
forall over ``rows * cols`` iterations whose body computes its tile's
coordinates with gilbert2d's index-to-point descent (one level per step,
selects only): the same order as the static table for the same extents.

The descent costs a few hundred index ops per tile, which a table lookup
doesn't: only grids whose tiles do enough work are remapped
(``MIN_TILE_WORK``), so that it stays a small share of a tile's time.
"""

import math

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import func
from mlir.dialects import linalg
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops

# Multiply-adds per tile (``_tile_work``) from which a grid is remapped: the
# descent's index ops kept to a small share of the time of a tile's
# contraction on an AMX core (the cost model and its measurement are in the
# wiki's CPU perf-gaps page). Grids of many small tiles ran slower with the
# descent than in row-major order.
MIN_TILE_WORK = 1 << 22

# Tiles per OpenMP thread from which a remapped grid takes the curve: a
# thread's static share of fewer tiles has no run along the curve to reuse
# operands in, and the order then only changes which tiles run together.
MIN_TILES_PER_THREAD = 4

# gilbert2d's descent from an index to its point (x, y) on a w x h rectangle
# (x along w, the columns): the generator's recursion, of which an index
# visits one branch per level. Validated against lighthouse's gilbert2d for
# every rectangle up to 24 x 24 and a few long ones
# (tests/test_sfc_remap_runtime.py).
_D2XY = """
func.func @d2xy(%idx: index, %w: index, %h: index) -> (index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %wide = arith.cmpi sge, %w, %h : index
  %ax0 = arith.select %wide, %w, %c0 : index
  %ay0 = arith.select %wide, %c0, %h : index
  %bx0 = arith.select %wide, %c0, %w : index
  %by0 = arith.select %wide, %h, %c0 : index
  %r:7 = scf.while (%cur = %c0, %x = %c0, %y = %c0, %ax = %ax0, %ay = %ay0,
                    %bx = %bx0, %by = %by0)
      : (index, index, index, index, index, index, index)
      -> (index, index, index, index, index, index, index) {
    %sa = arith.addi %ax, %ay : index
    %sb = arith.addi %bx, %by : index
    %wa = func.call @abs(%sa) : (index) -> index
    %hb = func.call @abs(%sb) : (index) -> index
    %w1 = arith.cmpi ne, %wa, %c1 : index
    %h1 = arith.cmpi ne, %hb, %c1 : index
    %go = arith.andi %w1, %h1 : i1
    scf.condition(%go) %cur, %x, %y, %ax, %ay, %bx, %by
        : index, index, index, index, index, index, index
  } do {
  ^bb0(%cur: index, %x: index, %y: index, %ax: index, %ay: index,
       %bx: index, %by: index):
    %sa = arith.addi %ax, %ay : index
    %sb = arith.addi %bx, %by : index
    %wa = func.call @abs(%sa) : (index) -> index
    %hb = func.call @abs(%sb) : (index) -> index
    %dax = func.call @sgn(%ax) : (index) -> index
    %day = func.call @sgn(%ay) : (index) -> index
    %dbx = func.call @sgn(%bx) : (index) -> index
    %dby = func.call @sgn(%by) : (index) -> index
    %ax2 = arith.floordivsi %ax, %c2 : index
    %ay2 = arith.floordivsi %ay, %c2 : index
    %bx2 = arith.floordivsi %bx, %c2 : index
    %by2 = arith.floordivsi %by, %c2 : index
    %sa2 = arith.addi %ax2, %ay2 : index
    %sb2 = arith.addi %bx2, %by2 : index
    %wa2 = func.call @abs(%sa2) : (index) -> index
    %hb2 = func.call @abs(%sb2) : (index) -> index
    %w2x = arith.muli %wa, %c2 : index
    %h3x = arith.muli %hb, %c3 : index
    %split_a = arith.cmpi sgt, %w2x, %h3x : index
    // Split along a: halves a, odd halves (of more than 2) grown by one.
    %wodd = arith.remsi %wa2, %c2 : index
    %wodd1 = arith.cmpi ne, %wodd, %c0 : index
    %wgt2 = arith.cmpi sgt, %wa, %c2 : index
    %wfix = arith.andi %wodd1, %wgt2 : i1
    %ax2g = arith.addi %ax2, %dax : index
    %ay2g = arith.addi %ay2, %day : index
    %pax = arith.select %wfix, %ax2g, %ax2 : index
    %pay = arith.select %wfix, %ay2g, %ay2 : index
    %psa = arith.addi %pax, %pay : index
    %pprod = arith.muli %psa, %sb : index
    %pabs = func.call @abs(%pprod) : (index) -> index
    %pnxt = arith.addi %cur, %pabs : index
    %pfirst = arith.cmpi slt, %idx, %pnxt : index
    %pxs = arith.addi %x, %pax : index
    %pys = arith.addi %y, %pay : index
    %paxs = arith.subi %ax, %pax : index
    %pays = arith.subi %ay, %pay : index
    %acur = arith.select %pfirst, %cur, %pnxt : index
    %ax_ = arith.select %pfirst, %x, %pxs : index
    %ay_ = arith.select %pfirst, %y, %pys : index
    %aax = arith.select %pfirst, %pax, %paxs : index
    %aay = arith.select %pfirst, %pay, %pays : index
    // Split along b: three parts.
    %hodd = arith.remsi %hb2, %c2 : index
    %hodd1 = arith.cmpi ne, %hodd, %c0 : index
    %hgt2 = arith.cmpi sgt, %hb, %c2 : index
    %hfix = arith.andi %hodd1, %hgt2 : i1
    %bx2g = arith.addi %bx2, %dbx : index
    %by2g = arith.addi %by2, %dby : index
    %qbx = arith.select %hfix, %bx2g, %bx2 : index
    %qby = arith.select %hfix, %by2g, %by2 : index
    %qsb = arith.addi %qbx, %qby : index
    %q1p = arith.muli %qsb, %sa2 : index
    %q1a = func.call @abs(%q1p) : (index) -> index
    %n1 = arith.addi %cur, %q1a : index
    %rest = arith.subi %sb, %qsb : index
    %q2p = arith.muli %sa, %rest : index
    %q2a = func.call @abs(%q2p) : (index) -> index
    %n2 = arith.addi %n1, %q2a : index
    %in1 = arith.cmpi slt, %idx, %n1 : index
    %in2 = arith.cmpi slt, %idx, %n2 : index
    // Second part.
    %sx = arith.addi %x, %qbx : index
    %sy = arith.addi %y, %qby : index
    %sbx = arith.subi %bx, %qbx : index
    %sby = arith.subi %by, %qby : index
    // Third part.
    %t0 = arith.subi %ax, %dax : index
    %t1 = arith.subi %qbx, %dbx : index
    %t2 = arith.addi %t0, %t1 : index
    %tx = arith.addi %x, %t2 : index
    %t3 = arith.subi %ay, %day : index
    %t4 = arith.subi %qby, %dby : index
    %t5 = arith.addi %t3, %t4 : index
    %ty = arith.addi %y, %t5 : index
    %tax = arith.subi %c0, %qbx : index
    %tay = arith.subi %c0, %qby : index
    %t6 = arith.subi %ax, %ax2 : index
    %tbx = arith.subi %c0, %t6 : index
    %t7 = arith.subi %ay, %ay2 : index
    %tby = arith.subi %c0, %t7 : index
    // Pick the part: first, else second, else third.
    %bcur23 = arith.select %in2, %n1, %n2 : index
    %bx23 = arith.select %in2, %sx, %tx : index
    %by23 = arith.select %in2, %sy, %ty : index
    %bax23 = arith.select %in2, %ax, %tax : index
    %bay23 = arith.select %in2, %ay, %tay : index
    %bbx23 = arith.select %in2, %sbx, %tbx : index
    %bby23 = arith.select %in2, %sby, %tby : index
    %bcur = arith.select %in1, %cur, %bcur23 : index
    %bx_ = arith.select %in1, %x, %bx23 : index
    %by_ = arith.select %in1, %y, %by23 : index
    %bax = arith.select %in1, %qbx, %bax23 : index
    %bay = arith.select %in1, %qby, %bay23 : index
    %bbx = arith.select %in1, %ax2, %bbx23 : index
    %bby = arith.select %in1, %ay2, %bby23 : index
    %ncur = arith.select %split_a, %acur, %bcur : index
    %nx = arith.select %split_a, %ax_, %bx_ : index
    %ny = arith.select %split_a, %ay_, %by_ : index
    %nax = arith.select %split_a, %aax, %bax : index
    %nay = arith.select %split_a, %aay, %bay : index
    %nbx = arith.select %split_a, %bx, %bbx : index
    %nby = arith.select %split_a, %by, %bby : index
    scf.yield %ncur, %nx, %ny, %nax, %nay, %nbx, %nby
        : index, index, index, index, index, index, index
  }
  // One row or one column left: step along it.
  %fsb = arith.addi %r#5, %r#6 : index
  %fhb = func.call @abs(%fsb) : (index) -> index
  %row = arith.cmpi eq, %fhb, %c1 : index
  %dx = arith.select %row, %r#3, %r#5 : index
  %dy = arith.select %row, %r#4, %r#6 : index
  %sdx = func.call @sgn(%dx) : (index) -> index
  %sdy = func.call @sgn(%dy) : (index) -> index
  %di = arith.subi %idx, %r#0 : index
  %ox = arith.muli %sdx, %di : index
  %oy = arith.muli %sdy, %di : index
  %px = arith.addi %r#1, %ox : index
  %py = arith.addi %r#2, %oy : index
  return %px, %py : index, index
}
func.func @abs(%v: index) -> index {
  %c0 = arith.constant 0 : index
  %neg = arith.cmpi slt, %v, %c0 : index
  %m = arith.subi %c0, %v : index
  %r = arith.select %neg, %m, %v : index
  return %r : index
}
func.func @sgn(%v: index) -> index {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cm1 = arith.constant -1 : index
  %pos = arith.cmpi sgt, %v, %c0 : index
  %neg = arith.cmpi slt, %v, %c0 : index
  %n = arith.select %neg, %cm1, %c0 : index
  %r = arith.select %pos, %c1, %n : index
  return %r : index
}
"""



# The loop a contraction's tiles come from: as lighthouse's
# ``transform_ext/ops/sfc_remap_forall.py`` (``_relevant_forall`` and its
# helpers), which this op mirrors for runtime bounds; kept here as lighthouse
# does not export them.
def _uses_value(value: ir.Value, target: ir.BlockArgument, visited: set[int]) -> bool:
    """Whether ``value`` depends on ``target``."""
    if value == target:
        return True
    if isinstance(value, ir.BlockArgument):
        return False
    owner = value.owner
    if id(owner) in visited:
        return False
    visited.add(id(owner))
    return any(_uses_value(operand, target, visited) for operand in owner.operands)


def _find_slices(value: ir.Value, visited: set[int]) -> list[ir.OpView]:
    """The ``tensor.extract_slice`` ops ``value`` is computed from."""
    if isinstance(value, ir.BlockArgument):
        return []
    owner = value.owner
    if id(owner) in visited:
        return []
    visited.add(id(owner))
    slices = []
    if owner.name == "tensor.extract_slice":
        slices.append(owner.opview)
    for operand in owner.operands:
        slices.extend(_find_slices(operand, visited))
    return slices


def _relevant_forall(
    target: ir.Operation,
) -> tuple[scf.ForallOp, list[ir.BlockArgument]] | None:
    """The enclosing 2-D forall both of whose induction variables the
    contraction's operand slices use."""
    offsets = []
    for operand in target.operands:
        for extract in _find_slices(operand, set()):
            offsets.extend(extract.offsets)
    owner = target.parent
    while owner is not None:
        if isinstance(owner.opview, scf.ForallOp):
            loop = owner.opview
            ivs = list(loop.induction_variables)
            if len(ivs) == 2:
                used = [
                    iv
                    for iv in ivs
                    if any(_uses_value(offset, iv, set()) for offset in offsets)
                ]
                if len(used) == 2:
                    return loop, used
        owner = owner.parent
    return None


def _trip_count(loop: ir.Operation) -> int | None:
    """A ``scf.for``'s static trip count."""
    values = []
    for operand in list(loop.operands)[:3]:
        owner = None if isinstance(operand, ir.BlockArgument) else operand.owner
        if owner is None or owner.name != "arith.constant":
            return None
        values.append(ir.IntegerAttr(owner.attributes["value"]).value)
    lower, upper, step = values
    return max(0, -(-(upper - lower) // step)) if step > 0 else None


def _tile_work(contraction: ir.Operation, loop: ir.Operation) -> int:
    """Multiply-adds of one iteration of ``loop`` in ``contraction``: its
    iteration domain (from static operand shapes) times the static trip
    counts of the ``scf.for`` loops between them. Unknown sizes count 1, so
    the estimate is never above the work."""
    if "indexing_maps" not in contraction.attributes:
        return 0
    sizes: dict[int, int] = {}
    maps = ir.ArrayAttr(contraction.attributes["indexing_maps"])
    for attr, operand in zip(maps, contraction.operands, strict=False):
        shaped = operand.type
        if not isinstance(shaped, ir.ShapedType) or not shaped.has_rank:
            continue
        for expr, size in zip(ir.AffineMapAttr(attr).value.results, shaped.shape):
            if isinstance(expr, ir.AffineDimExpr) and size != ir.ShapedType.get_dynamic_size():
                sizes[expr.position] = size
    work = math.prod(sizes.values())
    parent = contraction.parent
    while parent is not None and parent.operation != loop:
        if parent.name == "scf.for":
            work *= _trip_count(parent.operation) or 1
        parent = parent.parent
    return work

def _inline(
    func: ir.Operation,
    funcs: dict[str, ir.Operation],
    args: list[ir.Value],
    before: ir.Operation,
) -> list[ir.Value]:
    """Clone ``func``'s body before ``before`` with ``args`` for its arguments,
    its calls (of ``funcs``, one block each) inlined; the returned values."""
    values: dict[ir.Value, ir.Value] = dict(
        zip(func.regions[0].blocks[0].arguments, args, strict=True)
    )
    return _clone_block(func.regions[0].blocks[0], values, funcs, before)


def _clone_block(
    block: ir.Block,
    values: dict[ir.Value, ir.Value],
    funcs: dict[str, ir.Operation],
    before: ir.Operation,
) -> list[ir.Value]:
    for op in block.operations:
        op = op.operation
        if op.name == "func.return":
            return [values[v] for v in op.operands]
        if op.name == "func.call":
            callee = funcs[ir.FlatSymbolRefAttr(op.attributes["callee"]).value]
            results = _inline(callee, funcs, [values[v] for v in op.operands], before)
        else:
            clone = op.clone(ir.InsertionPoint(before))
            _remap(clone, values, funcs)
            results = list(clone.results)
        values.update(zip(op.results, results, strict=True))
    raise ValueError("function without a return")


def _remap(
    op: ir.Operation, values: dict[ir.Value, ir.Value], funcs: dict[str, ir.Operation]
) -> None:
    """Operands of a clone (and of its nested ops) to the cloned values; calls
    in its regions inlined."""
    for index, operand in enumerate(op.operands):
        if operand in values:
            op.operands[index] = values[operand]
    for region in op.regions:
        for block in region.blocks:
            for nested in list(block.operations):
                nested = nested.operation
                if nested.name == "func.call":
                    callee = funcs[
                        ir.FlatSymbolRefAttr(nested.attributes["callee"]).value
                    ]
                    args = [values.get(v, v) for v in nested.operands]
                    results = _inline(callee, funcs, args, nested)
                    for old, new in zip(nested.results, results, strict=True):
                        old.replace_all_uses_with(new)
                    nested.erase()
                else:
                    _remap(nested, values, funcs)


def _upper_bounds(loop: scf.ForallOp) -> list[ir.Value] | None:
    """The loop's upper bounds as values (constants built before it), if it
    runs from 0 in steps of 1 and some upper bound is a runtime value."""
    dynamic = ir.ShapedType.get_dynamic_size()
    lower = list(loop.staticLowerBound)
    steps = list(loop.staticStep)
    upper = list(loop.staticUpperBound)
    if lower != [0, 0] or steps != [1, 1] or dynamic not in upper:
        return None
    runtime = iter(loop.dynamicUpperBound)
    bounds = []
    with ir.InsertionPoint(loop.operation), loop.location:
        for value in upper:
            if value == dynamic:
                bounds.append(next(runtime))
            else:
                bounds.append(arith.constant(ir.IndexType.get(), value))
    return bounds



def _declare_max_threads(loop: scf.ForallOp) -> str:
    """``omp_get_max_threads`` declared in the module of ``loop``."""
    name = "omp_get_max_threads"
    module = loop.operation
    while module.parent is not None:
        module = module.parent
    body = module.regions[0].blocks[0]
    for op in body.operations:
        if op.operation.name == "func.func" and ir.StringAttr(
            op.operation.attributes["sym_name"]
        ).value == name:
            return name
    with ir.InsertionPoint.at_block_begin(body), ir.Location.unknown():
        func.FuncOp(
            name, ([], [ir.IntegerType.get_signless(32)]), visibility="private"
        )
    return name

def _rewrite(loop: scf.ForallOp, used_ivs: list[ir.BlockArgument]) -> None:
    ivs = list(loop.induction_variables)
    if used_ivs != ivs or len(ivs) != 2:
        return
    bounds = _upper_bounds(loop)
    if bounds is None:
        return
    rows, cols = bounds
    location = loop.location
    index = ir.IndexType.get()
    with ir.InsertionPoint(loop.operation), location:
        count = arith.muli(rows, cols)
        # The curve's locality is within a thread's run of consecutive
        # tiles: with fewer than MIN_TILES_PER_THREAD tiles per thread the
        # grid keeps the row-major order (decided per call).
        threads = func.CallOp(
            [ir.IntegerType.get_signless(32)], _declare_max_threads(loop), []
        ).result
        enough = arith.cmpi(
            arith.CmpIPredicate.uge,
            count,
            arith.muli(
                arith.index_cast(index, threads),
                arith.constant(index, MIN_TILES_PER_THREAD),
            ),
        )
        new_loop = scf.ForallOp(
            [0], [count], [1], shared_outs=list(loop.outputs), loc=location
        )
    old_block = loop.region.blocks[0]
    new_block = new_loop.region.blocks[0]
    # The body moves; the tile's coordinates are computed at its start.
    ops = [op.operation for op in old_block.operations]
    for op in ops:
        new_block.append(op)
    first = ops[0]
    tile = new_loop.induction_variables[0]
    with ir.InsertionPoint(first), location:
        branch = scf.IfOp(enough, [index, index], has_else=True)
    with ir.InsertionPoint(branch.then_block), location:
        curve_end = scf.YieldOp([])
    module = ir.Module.parse(_D2XY, context=loop.context)
    funcs = {
        ir.StringAttr(f.attributes["sym_name"]).value: f.operation
        for f in module.body.operations
    }
    curve_x, curve_y = _inline(funcs["d2xy"], funcs, [tile, cols, rows], curve_end)
    with ir.InsertionPoint(curve_end), location:
        scf.YieldOp([curve_x, curve_y])
    curve_end.erase()
    with ir.InsertionPoint(branch.else_block), location:
        scf.YieldOp([arith.remui(tile, cols), arith.divui(tile, cols)])
    point_x, point_y = branch.results
    ivs[0].replace_all_uses_with(point_y)
    ivs[1].replace_all_uses_with(point_x)
    for old, new in zip(
        old_block.arguments[2:], new_block.arguments[1:], strict=True
    ):
        old.replace_all_uses_with(new)
    for result_old, result_new in zip(loop.results, new_loop.results, strict=True):
        result_old.replace_all_uses_with(result_new)
    loop.operation.erase()


@transform_op(modifies_payload=True)
class SfcRemapRuntimeForallOp(
    HelionTransformDialect.Operation, name="sfc_remap_runtime_forall"
):
    """Remap the 2-D foralls of runtime extent that lighthouse's
    ``sfc_remap_forall`` matches but leaves (it takes static extents only) to
    a 1-D forall in the same gilbert2d order, computed per iteration. Loops
    of static extent, other lower bounds or steps, and loops whose contraction
    slices use only one of the induction variables are left as they are."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SfcRemapRuntimeForallOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        loops: dict[ir.Operation, tuple[scf.ForallOp, list, int]] = {}
        for target in payload_ops(state, op.target, ir.OpView):
            if not target.operation.name.startswith(
                "linalg."
            ) or not linalg.isa_contraction_op(target):
                continue
            relevant = _relevant_forall(target.operation)
            if relevant is None:
                continue
            loop, used_ivs = relevant
            work = _tile_work(target.operation, loop.operation)
            if loop.operation in loops:
                work = max(work, loops[loop.operation][2])
            loops[loop.operation] = (loop, used_ivs, work)
        for loop, used_ivs, work in loops.values():
            if work >= MIN_TILE_WORK:
                _rewrite(loop, used_ivs)
        return DiagnosedSilenceableFailure.Success


def sfc_remap_runtime_forall(target: ir.Value) -> SfcRemapRuntimeForallOp:
    """snake_case wrapper to create a SfcRemapRuntimeForallOp."""
    return SfcRemapRuntimeForallOp(target=target)
