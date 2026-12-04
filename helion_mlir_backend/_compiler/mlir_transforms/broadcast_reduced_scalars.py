"""``broadcast_reduced_scalars``: upstream's vectorizer gives a reduction of a value
that isn't read from a tensor one step instead of one per iteration. It vectorizes such
a value (a constant, a scalar input, a value from outside the body) as a scalar, finds
nothing to reduce in it, and combines it with the accumulator once. Elementwise fusion
makes these bodies: it folds the constant of a filled tile into the reduction of the
tile, as in the sum of ``hl.full([t, n], 3.0)`` or of a product of two constants. Here
the value is filled into a tensor over the reduced loops, which the reduction reads.

Matched: a ``linalg.generic`` on tensors with reduction loops, and an init that its
body combines by one op, ``yield(op(acc, value))`` in either order, with a ``value``
that no tensor input and no ``linalg.index`` goes into. What computes ``value`` in the
body is cloned before the generic.

Left alone: generics without reduction loops, on buffers or of runtime sizes nothing but
an init has, inits combined by other bodies (the vectorizer rejects those), and values
that depend on a tensor input, whatever its map (the vectorizer reads each input over
all loops)."""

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


def _scalar_ops(
    value: ir.Value, generic: linalg.GenericOp
) -> list[ir.Operation] | None:
    """The ops of the body that make ``value``, in order, if it is a scalar for the
    vectorizer; ``None`` if it depends on the iteration."""
    body = generic.regions[0].blocks[0]
    ops: list[ir.Operation] = []
    pending = [value]
    while pending:
        read = pending.pop()
        if isinstance(read, ir.BlockArgument):
            if read.owner != body:
                continue
            if read.arg_number >= len(generic.inputs) or isinstance(
                generic.inputs[read.arg_number].type, ir.ShapedType
            ):
                return None
            continue
        op = read.owner.operation if isinstance(read.owner, ir.OpView) else read.owner
        if op.block != body:
            continue
        if op.name == "linalg.index" or len(op.regions) != 0:
            return None
        if op not in ops:
            ops.append(op)
            pending.extend(op.operands)
    return [op for op in body.operations if op in ops]


def _combined(
    generic: linalg.GenericOp, number: int
) -> tuple[ir.Operation, int] | None:
    """The op that combines init ``number`` with a value, and the value's position."""
    body = generic.regions[0].blocks[0]
    accumulator = body.arguments[len(generic.inputs) + number]
    uses = list(accumulator.uses)
    if len(uses) != 1:
        return None
    op = uses[0].owner.operation
    yielded = list(body.operations)[-1].operands[number]
    if len(op.operands) != 2 or len(op.results) != 1 or op.results[0] != yielded:
        return None
    position = 1 - uses[0].operand_number
    return (op, position) if op.operands[position] != accumulator else None


def _reduced_loops(
    generic: linalg.GenericOp,
) -> list[tuple[int, int | tuple[ir.Value, int]]] | None:
    """The reduction loops with their sizes, numbers or dims of an input."""
    reduction = ir.Attribute.parse("#linalg.iterator_type<reduction>")
    sizes: dict[int, int | tuple[ir.Value, int]] = {}
    for value, attr in zip(generic.operands, generic.indexing_maps, strict=True):
        if not isinstance(value.type, ir.RankedTensorType):
            continue
        shape = ir.RankedTensorType(value.type)
        for position, expr in enumerate(ir.AffineMapAttr(attr).value.results):
            if isinstance(expr, ir.AffineDimExpr):
                size = (
                    (value, position)
                    if shape.is_dynamic_dim(position)
                    else shape.shape[position]
                )
                if isinstance(size, int) or expr.position not in sizes:
                    sizes[expr.position] = size
    loops = [i for i, kind in enumerate(generic.iterator_types) if kind == reduction]
    if not all(loop in sizes for loop in loops):
        return None
    return [(loop, sizes[loop]) for loop in loops]


def _filled(
    generic: linalg.GenericOp,
    value: ir.Value,
    ops: list[ir.Operation],
    sizes: list[int | tuple[ir.Value, int]],
) -> ir.Value:
    """``value``, which ``ops`` of the body make, in a tensor of ``sizes``."""
    body = generic.regions[0].blocks[0]
    with ir.InsertionPoint(generic), generic.location:
        outside = dict(zip(body.arguments, generic.inputs, strict=False))
        for op in ops:
            clone = op.clone()
            for position, operand in enumerate(op.operands):
                clone.operands[position] = outside.get(operand, operand)
            outside.update(zip(op.results, clone.results, strict=True))
        index = ir.IndexType.get()
        init = tensor.EmptyOp(
            [
                size
                if isinstance(size, int)
                else tensor.dim(size[0], arith.constant(index, size[1]))
                for size in sizes
            ],
            value.type,
        )
        return linalg.fill(outside.get(value, value), outs=[init.result])


def _with_input(
    generic: linalg.GenericOp, source: ir.Value, loops: list[int]
) -> tuple[linalg.GenericOp, ir.Value]:
    """``generic`` with one more input, read by ``loops``, and its body argument."""
    count = len(generic.inputs)
    maps = list(generic.indexing_maps)
    dims = ir.AffineMapAttr(maps[0]).value.n_dims
    with ir.InsertionPoint(generic), generic.location:
        read = ir.AffineMap.get(dims, 0, [ir.AffineExpr.get_dim(i) for i in loops])
        new = linalg.GenericOp(
            [result.type for result in generic.results],
            [*generic.inputs, source],
            list(generic.outputs),
            ir.ArrayAttr.get(
                [*maps[:count], ir.AffineMapAttr.get(read), *maps[count:]]
            ),
            generic.iterator_types,
        )
    old = generic.regions[0].blocks[0]
    types = [argument.type for argument in old.arguments]
    element_type = ir.RankedTensorType(source.type).element_type
    body = new.regions[0].blocks.append(*types[:count], element_type, *types[count:])
    arguments = list(body.arguments)
    added = arguments.pop(count)
    for before, after in zip(old.arguments, arguments, strict=True):
        before.replace_all_uses_with(after)
    for op in list(old.operations):
        op.detach_from_parent()
        body.append(op)
    for before, after in zip(generic.results, new.results, strict=True):
        before.replace_all_uses_with(after)
    generic.operation.erase()
    return new, added


def _broadcast(generic: linalg.GenericOp) -> None:
    if not all(isinstance(v.type, ir.RankedTensorType) for v in generic.outputs):
        return
    loops = _reduced_loops(generic)
    if not loops:
        return
    for number in range(len(generic.outputs)):
        found = _combined(generic, number)
        if found is None:
            continue
        combiner, position = found
        value = combiner.operands[position]
        ops = _scalar_ops(value, generic)
        if ops is None:
            continue
        source = _filled(generic, value, ops, [size for _, size in loops])
        generic, argument = _with_input(generic, source, [loop for loop, _ in loops])
        combiner.operands[position] = argument


@transform_op(modifies_payload=True)
class BroadcastReducedScalarsOp(
    HelionTransformDialect.Operation, name="broadcast_reduced_scalars"
):
    """Read every scalar that a ``linalg.generic`` of the target reduces from a tensor
    over the reduced loops (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "BroadcastReducedScalarsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for generic in payload_ops(state, op.target, linalg.GenericOp):
            _broadcast(generic)
        return DiagnosedSilenceableFailure.Success


def broadcast_reduced_scalars(target: ir.Value) -> BroadcastReducedScalarsOp:
    """snake_case wrapper to create a BroadcastReducedScalarsOp."""
    return BroadcastReducedScalarsOp(target=target)
