"""``lower_bf16``: LLVM gets no bf16 arithmetic and no moves of bf16 values: they are
moved as i16 and computed with as f32.

x86 has vectors of bf16, but a lone bf16 has no legal type. LLVM can't select, and aborts:

- any bf16 vector of 8k+1 lanes (k > 0): it is widened, and the last lane becomes a
  ``SCALAR_TO_VECTOR``, which ``SoftPromoteHalfOperand`` (``LegalizeFloatTypes.cpp``) has
  no case for: "Do not know how to soft promote this operator's operand!";
- a bf16 vector that becomes constant once types are legal, e.g. in
  ``DAGCombiner::visitFP_ROUND``: "Unexpected illegal type!" (``LegalizeDAG.cpp``).

Avoiding such vectors one op at a time isn't enough: LLVM makes them itself, of scalars
(SLP), of the lanes a shuffle uses (``VectorCombine``) and of compares of widened values.
**This step can go** when ``llc -O3`` compiles the reproducers in
``agent-wiki/upstream-repro``, as they are and after ``opt -O3``: ``x86-bf16-moves``,
``-masked-load``, ``-masked-tail`` and ``-rounded-constant``. LLVM 24.0.0git aborts on
files of each.

Last step, in the LLVM dialect, on every op on its own, scalars too:

- what only moves values (loads, stores, shuffles, selects, ...), as i16;
- a negation and an absolute value on the sign bit, without rounding;
- a widening to f32 as a shift, so that LLVM doesn't see where the value came from. One
  of a single lane has a fence on its result: LLVM makes ``bitcast i32 to <1 x float>``
  of it, and where a shuffle joins it with the lanes of a wider vector,
  ``VectorCombine::foldShuffleToIdentity`` takes the i32 for a vector and asserts: "Only
  valid for vectors!". This fence can go when ``opt -passes=vector-combine`` takes
  ``vector-combine-one-lane`` in ``agent-wiki/upstream-repro``;
- arithmetic in f32, each op rounded to bf16 as before. Rounding the f32 result is
  rounding the exact one for ``+``, ``-``, ``*``, ``/`` and the square root (24 >= 2 * 8
  + 2 bits of precision). A reduction of a vector is one op, so it rounds once, at its
  end: rounded at every lane, a long sum stops growing;
- a rounding of a vector with a fence on its operand (``llvm.arithmetic.fence``, no
  instruction), behind which LLVM finds no constant.

Left alone: scalable vectors, volatile and atomic accesses, calls, arguments and results
of functions, and x86's own ops."""

from itertools import starmap

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import llvm
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op

# Ops that only move values: the same in i16.
_MOVES = frozenset(
    "llvm." + name
    for name in (
        "load",
        "store",
        "select",
        "freeze",
        "shufflevector",
        "extractelement",
        "insertelement",
        "intr.masked.load",
        "intr.masked.store",
        "intr.masked.gather",
        "intr.masked.scatter",
        "intr.masked.expandload",
        "intr.masked.compressstore",
        "intr.vector.insert",
        "intr.vector.extract",
        "intr.vector.interleave2",
        "intr.vector.deinterleave2",
        "intr.vector.splice",
        "intr.vector.reverse",
        "intr.experimental.vp.strided.load",
        "intr.experimental.vp.strided.store",
        "intr.vp.load",
        "intr.vp.store",
        "intr.vp.select",
        "intr.vp.merge",
    )
)
_ARITHMETIC = frozenset(
    ("llvm.fadd", "llvm.fsub", "llvm.fmul", "llvm.fdiv", "llvm.frem", "llvm.fcmp")
)
_CONVERSIONS = frozenset(
    ("llvm.sitofp", "llvm.uitofp", "llvm.fptosi", "llvm.fptoui", "llvm.fpext")
)
_BRANCHES = frozenset(("llvm.br", "llvm.cond_br", "llvm.switch"))


def _retyped(type_: ir.Type, element: ir.Type) -> ir.Type | None:
    """``type_``, a bf16 scalar or fixed vector, with another element type."""
    if isinstance(type_, ir.BF16Type):
        return element
    if not isinstance(type_, ir.VectorType):
        return None
    vector_type = ir.VectorType(type_)
    if vector_type.scalable or not isinstance(vector_type.element_type, ir.BF16Type):
        return None
    return ir.VectorType.get(vector_type.shape, element)


def _i16(type_: ir.Type) -> ir.Type | None:
    return _retyped(type_, ir.IntegerType.get_signless(16))


def _cast(value: ir.Value, to: ir.Type) -> ir.Value:
    return value if value.type == to else llvm.BitcastOp(to, value).result


def _constant(type_: ir.Type, value: int) -> ir.Value:
    attribute = ir.IntegerAttr.get(
        type_.element_type if isinstance(type_, ir.VectorType) else type_, value
    )
    if isinstance(type_, ir.VectorType):
        attribute = ir.DenseElementsAttr.get_splat(type_, attribute)
    return llvm.ConstantOp(type_, attribute).result


def _widened(value: ir.Value) -> ir.Value:
    """The f32 value of a bf16 one: its bits are the upper half. Behind a fence if it is
    a vector of one lane (see the module docstring)."""
    i32 = _retyped(value.type, ir.IntegerType.get_signless(32))
    bits = llvm.ZExtOp(i32, _cast(value, _i16(value.type))).result
    flags = ir.Attribute.parse("#llvm.overflow<none>")
    bits = llvm.ShlOp(bits, _constant(i32, 16), flags).result
    wide = llvm.BitcastOp(_retyped(value.type, ir.F32Type.get()), bits).result
    if isinstance(wide.type, ir.VectorType) and wide.type.shape == [1]:
        wide = llvm.intr_arithmetic_fence(wide)
    return wide


def _rounded(value: ir.Value, to: ir.Type) -> ir.Value:
    if isinstance(to, ir.VectorType):
        value = llvm.intr_arithmetic_fence(value)
    return llvm.FPTruncOp(to, value).result


def _created(
    op: ir.Operation, operands: list[ir.Value], results: list[ir.Type]
) -> ir.Operation:
    """``op`` with other operands and result types."""
    names = [name if isinstance(name, str) else name.name for name in op.attributes]
    attributes = {name: op.attributes[name] for name in names}
    if op.name == "llvm.select":
        attributes.pop("fastmathFlags", None)
    return ir.Operation.create(
        op.name, results=results, operands=operands, attributes=attributes
    )


def _is_plain(op: ir.Operation) -> bool:
    if op.name not in ("llvm.load", "llvm.store"):
        return True
    ordering = op.opview.ordering
    return not op.opview.volatile_ and not (
        ordering is not None and ir.IntegerAttr(ordering).value
    )


def _move(op: ir.Operation) -> list[ir.Value]:
    operands = [_cast(v, _i16(v.type) or v.type) for v in op.operands]
    types = [result.type for result in op.results]
    moved = _created(op, operands, [_i16(type_) or type_ for type_ in types])
    return list(starmap(_cast, zip(moved.results, types, strict=True)))


def _sign(op: ir.Operation) -> list[ir.Value]:
    value = op.operands[0]
    i16 = _i16(value.type)
    bits = _cast(value, i16)
    if op.name == "llvm.fneg":
        bits = llvm.XOrOp(bits, _constant(i16, -(1 << 15))).result
    else:
        bits = llvm.AndOp(bits, _constant(i16, (1 << 15) - 1)).result
    return [_cast(bits, value.type)]


def _compute(op: ir.Operation) -> list[ir.Value]:
    f32 = ir.F32Type.get()
    operands = [v if _i16(v.type) is None else _widened(v) for v in op.operands]
    types = [result.type for result in op.results]
    wide = [_retyped(type_, f32) or type_ for type_ in types]
    computed = _created(op, operands, wide)
    return [
        v if v.type == t else _rounded(v, t)
        for v, t in zip(computed.results, types, strict=True)
    ]


def _rewritten(op: ir.Operation) -> list[ir.Value] | None:
    """The results of ``op`` without bf16, None if it stays."""
    name = op.name
    types = [value.type for value in (*op.operands, *op.results)]
    if all(_i16(type_) is None for type_ in types) or not _is_plain(op):
        return None
    if name in _MOVES:
        return _move(op)
    if name in ("llvm.fneg", "llvm.intr.fabs"):
        return _sign(op)
    if name == "llvm.fpext":
        wide = _widened(op.operands[0])
        if wide.type != op.results[0].type:
            wide = llvm.FPExtOp(op.results[0].type, wide).result
        return [wide]
    if name == "llvm.fptrunc":
        return [_rounded(op.operands[0], op.results[0].type)]
    if name in _ARITHMETIC | _CONVERSIONS or name.startswith("llvm.intr."):
        return _compute(op)
    return None


def _retype_blocks(region: ir.Region) -> None:
    """The bf16 arguments of ``region``'s blocks, but its entry's, as i16."""
    blocks = list(region)
    for block in blocks:
        branch = block.operations[len(block.operations) - 1].operation
        if branch.name not in _BRANCHES:
            continue
        with ir.InsertionPoint(branch), branch.location:
            for index, operand in enumerate(branch.operands):
                if _i16(operand.type) is not None:
                    branch.operands[index] = _cast(operand, _i16(operand.type))
    for block in blocks[1:]:
        for argument in block.arguments:
            if (i16 := _i16(argument.type)) is None:
                continue
            type_ = argument.type
            argument.set_type(i16)
            with ir.InsertionPoint.at_block_begin(block), region.owner.location:
                value = llvm.BitcastOp(type_, argument)
            argument.replace_all_uses_except(value.result, value.operation)


def _collect(payload: ir.Operation, found: list[ir.Operation]) -> None:
    def visit(op: ir.Operation) -> ir.WalkResult:
        found.append(op.operation)
        return ir.WalkResult.ADVANCE

    payload.walk(visit)


@transform_op(modifies_payload=True)
class LowerBF16Op(HelionTransformDialect.Operation, name="lower_bf16"):
    """Move every bf16 value in the target as i16 and compute with it as f32 (see the
    module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "LowerBF16Op",
        rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        ops: list[ir.Operation] = []
        for payload in state.get_payload_ops(op.target):
            _collect(payload.operation, ops)
        for inner in ops:
            if not inner.name.startswith("llvm."):
                continue
            with ir.InsertionPoint(inner), inner.location:
                results = _rewritten(inner)
            if results:
                rewriter.replace_op(inner, results)
            elif results is not None:
                rewriter.erase_op(inner)
        for payload in state.get_payload_ops(op.target):
            holders: list[ir.Operation] = []
            _collect(payload.operation, holders)
            for holder in holders:
                for region in holder.regions:
                    if len(list(region)):
                        _retype_blocks(region)
        return DiagnosedSilenceableFailure.Success


def lower_bf16(target: ir.Value) -> LowerBF16Op:
    """snake_case wrapper to create a LowerBF16Op."""
    return LowerBF16Op(target=target)
