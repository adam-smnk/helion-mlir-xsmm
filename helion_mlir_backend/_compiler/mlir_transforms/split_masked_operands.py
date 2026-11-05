"""``split_masked_operands``: a contraction operand masked in the body of the
contraction, computed by an elementwise generic of its own, which the contraction
reads.

A contraction leaves out the padding of a partial tile by masking an operand that
isn't 0 there: ``select(index(d) < bound, x, 0)``. Elementwise fusion moves that
mask into the body of the ``linalg.generic`` contraction that reads it, and the body
is then no contraction (``linalg.isa_contraction_op``): it is not raised or
vectorized as one. Split out, the mask is an elementwise op on the operand's tile,
and the contraction multiplies what it computes, as before the fusion.

Matched: a ``linalg.generic`` on ranked tensors with two inputs, one init and a
reduction loop, whose body has an ``arith.select`` with one use that

- selects, where its condition holds, a value computed from input ``i``'s argument
  (which has one use) by a run of single-use, single-operand, region-free ``arith``
  and ``math`` ops, possibly none;
- selects, elsewhere, a value defined above the generic or an ``arith.constant``;
- has a condition computed only by region-free ``arith`` ops from ``linalg.index``
  ops and values defined above the generic, each ``linalg.index`` of a loop that
  input ``i``'s map reads as one of its dims.

Input ``i``'s map is a projected permutation. The select and the ops before it move
to an elementwise generic over input ``i``'s shape, and so does a copy of its
condition, whose ``linalg.index`` ops are of the operand's dims that read those
loops; the condition stays where something else uses it (the other operand's mask
of the same loop, after CSE).

Left alone: other uses, a condition on another loop or on a value the body computes,
the operand selected where the condition fails, memref operands, generics without a
reduction loop or with other operand counts."""

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops

_UNARY_DIALECTS = ("arith.", "math.")
_REDUCTION = "#linalg.iterator_type<reduction>"


def _defining_op(value: ir.Value) -> ir.Operation | None:
    owner = value.owner
    if isinstance(owner, ir.OpView):
        return owner.operation
    return owner if isinstance(owner, ir.Operation) else None


def _operation(op: ir.Operation | ir.OpView) -> ir.Operation:
    return op.operation if isinstance(op, ir.OpView) else op


def _uses(value: ir.Value) -> list[ir.Operation]:
    return [_operation(use.owner) for use in value.uses]


def _single_use(value: ir.Value) -> bool:
    return len(list(value.uses)) == 1


def _in(op: ir.Operation, ops: list[ir.Operation]) -> bool:
    return any(_operation(op) == _operation(other) for other in ops)


class _Mask:
    """A select of input ``number`` in a contraction's body, matched (see the
    module)."""

    def __init__(
        self,
        select: ir.Operation,
        number: int,
        chain: list[ir.Operation],
        condition: list[ir.Operation],
        dims: dict[int, int],
    ) -> None:
        self.select = select
        self.number = number
        self.chain = chain
        """From the argument to the selected value, in body order."""
        self.condition = condition
        """In body order."""
        self.dims = dims
        """The operand's dim that reads each loop of a ``linalg.index``."""


def _chain(value: ir.Value, block: ir.Block) -> tuple[list[ir.Operation], int] | None:
    """The unary ops computing ``value`` from an input argument of ``block``, in
    body order, and that input's number."""
    chain: list[ir.Operation] = []
    while (op := _defining_op(value)) is not None:
        if not (
            op.name.startswith(_UNARY_DIALECTS)
            and len(op.operands) == len(op.results) == 1
            and len(op.regions) == 0
            and _single_use(value)
        ):
            return None
        chain.append(op)
        value = op.operands[0]
    if (
        not isinstance(value, ir.BlockArgument)
        or value.owner != block
        or value.arg_number > 1
        or not _single_use(value)
    ):
        return None
    return chain[::-1], value.arg_number


def _defined_above(value: ir.Value, body: list[ir.Operation], block: ir.Block) -> bool:
    if isinstance(value, ir.BlockArgument):
        return value.owner != block
    op = _defining_op(value)
    return op is not None and not _in(op, body)


def _condition(
    value: ir.Value, body: list[ir.Operation], block: ir.Block, select: ir.Operation
) -> list[ir.Operation] | None:
    """The ops computing ``value``, the condition of ``select``, in body order, if
    they are ``arith`` ops of ``linalg.index`` ops and of values defined above."""
    found: list[ir.Operation] = []
    pending = [value]
    while pending:
        current = pending.pop()
        if _defined_above(current, body, block):
            continue
        op = _defining_op(current)
        if op is None:
            return None
        if _in(op, found):
            continue
        if op.name == "linalg.index":
            pass
        elif op.name.startswith("arith.") and len(op.regions) == 0:
            pending.extend(op.operands)
        else:
            return None
        found.append(op)
    return [op for op in body if _in(op, found)]


def _operand_dims(affine_map: ir.AffineMap) -> dict[int, int] | None:
    """The operand's dim of each loop its map reads, if it is a projected
    permutation."""
    dims: dict[int, int] = {}
    for position, expr in enumerate(affine_map.results):
        if not isinstance(expr, ir.AffineDimExpr) or expr.position in dims:
            return None
        dims[expr.position] = position
    return dims


def _match(generic: linalg.GenericOp) -> _Mask | None:
    if len(generic.inputs) != 2 or len(generic.outputs) != 1:
        return None
    if not all(
        isinstance(value.type, ir.RankedTensorType)
        for value in [*generic.inputs, *generic.outputs]
    ):
        return None
    if not any(str(kind) == _REDUCTION for kind in generic.iterator_types):
        return None
    maps = [ir.AffineMapAttr(attr).value for attr in generic.indexing_maps]
    block = generic.regions[0].blocks[0]
    body = [_operation(op) for op in block.operations]
    for select in body:
        if select.name != "arith.select" or not _single_use(select.results[0]):
            continue
        condition, chosen, other = select.operands
        found = _chain(chosen, block)
        if found is None:
            continue
        chain, number = found
        other_op = _defining_op(other)
        if not _defined_above(other, body, block) and not (
            other_op is not None and other_op.name == "arith.constant"
        ):
            continue
        ops = _condition(condition, body, block, select)
        operand_dims = _operand_dims(maps[number])
        if ops is None or operand_dims is None:
            continue
        loops = [
            ir.IntegerAttr(op.attributes["dim"]).value
            for op in ops
            if op.name == "linalg.index"
        ]
        if all(loop in operand_dims for loop in loops):
            return _Mask(select, number, chain, ops, operand_dims)
    return None


def _split(generic: linalg.GenericOp, mask: _Mask) -> None:
    source = generic.inputs[mask.number]
    source_type = ir.RankedTensorType(source.type)
    element_type = mask.select.results[0].type
    rank = source_type.rank
    with ir.InsertionPoint(generic), generic.location:
        index = ir.IndexType.get()
        sizes = [
            tensor.dim(source, arith.constant(index, dim))
            if source_type.is_dynamic_dim(dim)
            else source_type.shape[dim]
            for dim in range(rank)
        ]
        init = tensor.EmptyOp(sizes, element_type)
        identity = ir.AffineMapAttr.get(ir.AffineMap.get_identity(rank))
        parallel = ir.Attribute.parse("#linalg.iterator_type<parallel>")
        computed = linalg.GenericOp(
            [init.result.type],
            [source],
            [init.result],
            ir.ArrayAttr.get([identity, identity]),
            ir.ArrayAttr.get([parallel] * rank),
        )
    block = generic.regions[0].blocks[0]
    argument = block.arguments[mask.number]
    new_block = computed.regions[0].blocks.append(argument.type, element_type)
    mapped: dict[ir.Value, ir.Value] = {argument: new_block.arguments[0]}
    i64 = ir.IntegerType.get_signless(64)

    def clone(op: ir.Operation) -> None:
        copy = op.clone()
        for position, operand in enumerate(op.operands):
            copy.operands[position] = mapped.get(operand, operand)
        if op.name == "linalg.index":
            loop = ir.IntegerAttr(op.attributes["dim"]).value
            copy.attributes["dim"] = ir.IntegerAttr.get(i64, mask.dims[loop])
        mapped.update(zip(op.results, copy.results, strict=True))

    other = mask.select.operands[2]
    other_op = _defining_op(other)
    with ir.InsertionPoint(new_block), generic.location:
        if other_op is not None and other_op.name == "arith.constant":
            if not _defined_above(other, list(block.operations), block):
                clone(other_op)
        for op in [*mask.chain, *mask.condition, mask.select]:
            clone(op)
        linalg.YieldOp([mapped[mask.select.results[0]]])
    generic.operation.operands[mask.number] = computed.result
    argument.set_type(element_type)
    mask.select.results[0].replace_all_uses_with(argument)
    for op in reversed([*mask.chain, mask.select]):
        op.erase()
    for op in reversed(mask.condition):
        if not any(list(result.uses) for result in op.results):
            op.erase()
    if (
        other_op is not None
        and not list(other.uses)
        and _in(other_op, list(block.operations))
    ):
        other_op.erase()


def split_masked_operand(generic: linalg.GenericOp) -> bool:
    """Split out a masked operand of ``generic`` if it matches (see the module);
    whether it did."""
    mask = _match(generic)
    if mask is None:
        return False
    _split(generic, mask)
    return True


@transform_op(modifies_payload=True)
class SplitMaskedOperandsOp(
    HelionTransformDialect.Operation, name="split_masked_operands"
):
    """:func:`split_masked_operand` on every ``linalg.generic`` nested in each
    target op, until none matches (each operand at most once)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SplitMaskedOperandsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for generic in payload_ops(state, op.target, linalg.GenericOp):
            # The other operand may be masked too.
            while split_masked_operand(generic):
                pass
        return DiagnosedSilenceableFailure.Success


def split_masked_operands(target: ir.Value) -> SplitMaskedOperandsOp:
    return SplitMaskedOperandsOp(target=target)
