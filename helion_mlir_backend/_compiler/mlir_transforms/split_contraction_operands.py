"""``split_contraction_operands``: elementwise fusion can move an operand's
producer (an ``exp``, the ``truncf`` of a ``.to(bf16)``, ...) into the body of a
``linalg.generic`` contraction, and the body of an elementwise op of the product
(``-(a * b)``, ``(a * b).exp()``) into the reduction of it. Upstream's raising of
generics to ``linalg.contract`` (``linalg-morph-ops{generic-to-category}``, also
``linalg-categorize-ops``) matches the body modulo any side-effect-free unary op, on
the operands, the product, the accumulator and the result, and the
``linalg.contract`` it builds only casts its operands: the ``exp`` or the negation is
dropped, and so is a ``truncf``+``extf`` rounding of an operand, which leaves a
contraction of mixed operand types. Split out first, each such computation is an
elementwise ``linalg.generic`` of its own, which the contraction reads.

Matched: a ``linalg.generic`` on tensors with two inputs and one init, all maps
projected permutations once the unit dims are folded (as they are right before the
raising: a ``x[:, None, :]`` is read at a constant 0), whose body is exactly

    yield(chain_r(add(chain_c(acc), chain_p(mul(chain_a(a), chain_b(b))))))

(``arith.mulf``+``arith.addf`` or ``arith.muli``+``arith.addi``, either operand
order), each chain a run of single-use, single-operand, region-free ``arith``
and ``math`` ops (possibly none). An operand's chain may also be a graph of such ops
(of any number of operands, e.g. the bit operations of an fp8 decode, or a scale by a
constant): region-free ``arith``/``math`` ops of one result that read the operand's
block argument, each other, values from outside the body or ``arith.constant``s of
the body, and whose results are read only by each other and, for the last one, the
multiply.

Product, accumulator and result: a ``negf`` or ``absf`` next to a float product
moves to its operands, exactly: ``-(a * b) = (-a) * b`` and ``|a * b| = |a| * |b|``,
with the same rounding, zeros and infinities. (An integer ``absi`` doesn't: a
product can wrap.) With any other op left in these chains, the product gets a
generic of its own, with the ops on it and on its operands; the reduction of its
result has one input, which isn't a contraction. The raising
leaves a generic with a cast in them alone (it finds no multiply after the cast), and
one without a reduction loop; so does this.

The product is also split off where a reduction loop reads one input only, as in
``(x * c[None, :]).sum(0)``: the raising makes a ``linalg.contract`` of these too, which
doesn't verify.

Operands: a chain the raised ``linalg.contract`` reproduces exactly is no op, or one
cast it applies itself (``arith.extf``, ``extsi``, ``extui``; of two kept casts of
different signedness, upstream raises nothing). Any other chain moves to an elementwise
generic over the operand's shape, of the type it computes: also the cast of an integer
to the float that is multiplied. A trailing exact cast stays in the contraction (so a
``.to(bf16)`` leaves a bf16 tensor, and a bf16 x bf16 contraction). Unless the two inputs
would then differ in element type (e.g. a widened bf16 times an f32): the
vectorizer casts no float inputs of a ``linalg.contract`` and builds an invalid
``vector.contract``, so all casts move too and both inputs are of the
multiply's type.

Left alone: generics whose chains are all exact (and inputs of one type), more or fewer
operands, memref operands, other maps, other combiner pairs (``complex``, and
``andi``/``ori`` of ``i1``, whose casts the raising doesn't take), and bodies with
anything else (chain ops of other dialects or with other uses, extra ops)."""

from typing import NamedTuple

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import math
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops

_PAIRS = {"arith.mulf": "arith.addf", "arith.muli": "arith.addi"}
# Operand casts a contraction applies itself. Not ``sitofp`` and ``uitofp``: upstream
# builds a vector.contract of integers into floats, and lowers few of them.
_EXACT_CASTS = frozenset(("arith.extf", "arith.extsi", "arith.extui"))
_CHAIN_DIALECTS = ("arith.", "math.")
# Casts: no generic with one on its product, accumulator or result is raised.
_CASTS = _EXACT_CASTS | {
    "arith.bitcast",
    "arith.convertf",
    "arith.fptosi",
    "arith.fptoui",
    "arith.index_cast",
    "arith.index_castui",
    "arith.sitofp",
    "arith.truncf",
    "arith.trunci",
    "arith.uitofp",
}


class _Body(NamedTuple):
    """A contraction's body, its chains of unary ops the last one first."""

    chains: dict[int, list[ir.Operation]]
    """Of each input, up to the multiply."""
    mul: ir.Operation
    product: list[ir.Operation]
    accumulator: list[ir.Operation]
    result: list[ir.Operation]


def _defining_op(value: ir.Value) -> ir.Operation | None:
    owner = value.owner
    if isinstance(owner, ir.OpView):
        return owner.operation
    return owner if isinstance(owner, ir.Operation) else None


def _single_use(value: ir.Value) -> bool:
    return len(list(value.uses)) == 1


def _chain(value: ir.Value) -> tuple[list[ir.Operation], ir.Value]:
    """The unary ops that make ``value``, the last one first, and what they read."""
    chain: list[ir.Operation] = []
    while (
        (op := _defining_op(value)) is not None
        and op.name.startswith(_CHAIN_DIALECTS)
        and len(op.operands) == len(op.results) == 1
        and len(op.regions) == 0
        and _single_use(value)
    ):
        chain.append(op)
        value = op.operands[0]
    return chain, value


def _operand_ops(value: ir.Value) -> tuple[list[ir.Operation], ir.Value] | None:
    """The ops that compute ``value`` from one block argument (a chain, or a graph as
    the module docstring says), the last one first and every op after its users, and
    that argument; ``None`` if they read another block argument or are read
    elsewhere."""
    chain, read = _chain(value)
    root = _defining_op(value)
    if isinstance(read, ir.BlockArgument) or root is None:
        # A chain (or none): the argument it reads is read once.
        return (chain, read) if _single_use(read) else None
    order: list[ir.Operation] = []
    seen: set[ir.Operation] = set()
    arguments: set = set()

    def visit(op: ir.Operation) -> bool:
        if op in seen:
            return True
        seen.add(op)
        if not (
            op.name.startswith(_CHAIN_DIALECTS)
            and len(op.results) == 1
            and len(op.regions) == 0
        ):
            return False
        if op.name != "arith.constant":
            for operand in op.operands:
                if isinstance(operand, ir.BlockArgument):
                    if operand.owner != root.block:
                        continue  # from outside the body
                    arguments.add(operand.arg_number)
                    continue
                producer = _defining_op(operand)
                if producer is None or producer.block != root.block:
                    continue  # from outside the body
                if not visit(producer):
                    return False
        order.append(op)
        return True

    if not visit(root) or len(arguments) != 1:
        return None
    (number,) = arguments
    argument = root.block.arguments[number]
    inside = set(order)
    # Read only by each other (and the root by the multiply). A body constant may
    # be read elsewhere too (one CSE'd scale of both operands): it is cloned
    # wherever the graph goes.
    for op in order:
        users = [use.owner for use in op.results[0].uses]
        if op == root:
            if len(users) != 1:
                return None
        elif op.name != "arith.constant" and not all(
            _as_operation(user) in inside for user in users
        ):
            return None
    if not all(_as_operation(use.owner) in inside for use in argument.uses):
        return None
    return list(reversed(order)), argument


def _as_operation(owner: object) -> ir.Operation | None:
    if isinstance(owner, ir.OpView):
        return owner.operation
    return owner if isinstance(owner, ir.Operation) else None


class _Loops(NamedTuple):
    """The loops of a generic as folding its unit dims leaves them."""

    maps: list[ir.AffineMap]
    """Of the operands, 0 for the unit loops."""
    units: set[int]
    """Loops of one iteration."""


def _loops(generic: linalg.GenericOp) -> _Loops:
    maps = [ir.AffineMapAttr(attr).value for attr in generic.indexing_maps]
    dims = {ir.AffineExpr.get_dim(d): d for d in range(maps[0].n_dims)}
    units = {
        dims[expr]
        for value, map_ in zip(generic.operands, maps, strict=True)
        for size, expr in zip(
            ir.RankedTensorType(value.type).shape, map_.results, strict=True
        )
        if size == 1 and expr in dims
    }
    zero = ir.AffineExpr.get_constant(0)
    for dim in units:
        expr = ir.AffineExpr.get_dim(dim)
        maps = [map_.replace(expr, zero, map_.n_dims, 0) for map_ in maps]
    return _Loops(maps, units)


def _is_projected_permutation(map_: ir.AffineMap) -> bool:
    """With constants for the unit dims."""
    dims = [e for e in map_.results if not isinstance(e, ir.AffineConstantExpr)]
    return len(set(dims)) == len(dims) and all(
        isinstance(expr, ir.AffineDimExpr) for expr in dims
    )


def _matches(generic: linalg.GenericOp) -> _Body | None:
    """The body of a contraction the raising would match."""
    if len(generic.inputs) != 2 or len(generic.outputs) != 1:
        return None
    if len(generic.results) != 1 or not all(
        isinstance(value.type, ir.RankedTensorType)
        for value in [*generic.inputs, *generic.outputs]
    ):
        return None
    with generic.location:
        if not all(map(_is_projected_permutation, _loops(generic).maps)):
            return None
    block = generic.regions[0].blocks[0]
    ops = list(block.operations)
    if len(ops[-1].operands) != 1:
        return None
    result, total = _chain(ops[-1].operands[0])
    add = _defining_op(total)
    if add is None or add.name not in _PAIRS.values() or not _single_use(total):
        return None
    sides = [_chain(operand) for operand in add.operands]
    if sides[0][1] != block.arguments[2]:
        sides.reverse()
    (accumulator, read), (product, multiplied) = sides
    if read != block.arguments[2] or not _single_use(read):
        return None
    mul = _defining_op(multiplied)
    if mul is None or _PAIRS.get(mul.name) != add.name or not _single_use(multiplied):
        return None
    chains = {}
    for operand in mul.operands:
        found = _operand_ops(operand)
        if found is None:
            return None
        chain, read = found
        if (
            not isinstance(read, ir.BlockArgument)
            or read.owner != block
            or read.arg_number > 1
        ):
            return None
        chains[read.arg_number] = chain
    unary = [*chains.values(), product, accumulator, result]
    # A constant both operand graphs read counts once.
    if len(chains) != 2 or len(ops) != len({op for c in unary for op in c}) + 3:
        return None
    return _Body(chains, mul, product, accumulator, result)


def _kept(chain: list[ir.Operation]) -> list[ir.Operation]:
    """The trailing exact cast of ``chain``, if any."""
    return chain[:1] if chain and chain[0].name in _EXACT_CASTS else []


def _read_type(
    generic: linalg.GenericOp, number: int, chain: list[ir.Operation]
) -> ir.Type:
    """The element type input ``number`` has once its chain is split."""
    kept = _kept(chain)
    if kept:
        return kept[0].operands[0].type
    if chain:
        return chain[0].results[0].type
    return generic.regions[0].blocks[0].arguments[number].type


def _elementwise(
    generic: linalg.GenericOp,
    inputs: list[ir.Value],
    maps: list[ir.AffineMap],
    sizes: list[int | tuple[ir.Value, int]],
    element_type: ir.Type,
) -> linalg.GenericOp:
    """An elementwise generic before ``generic`` with an empty body, over loops of
    ``sizes``, each a number or a dim of a tensor."""
    with ir.InsertionPoint(generic), generic.location:
        index = ir.IndexType.get()
        init = tensor.EmptyOp(
            [
                size
                if isinstance(size, int)
                else tensor.dim(size[0], arith.constant(index, size[1]))
                for size in sizes
            ],
            element_type,
        )
        identity = ir.AffineMap.get_identity(len(sizes))
        computed = linalg.GenericOp(
            [init.result.type],
            inputs,
            [init.result],
            ir.ArrayAttr.get([ir.AffineMapAttr.get(m) for m in [*maps, identity]]),
            ir.ArrayAttr.get(
                [ir.Attribute.parse("#linalg.iterator_type<parallel>")] * len(sizes)
            ),
        )
        types = [ir.RankedTensorType(value.type).element_type for value in inputs]
        computed.regions[0].blocks.append(*types, element_type)
        return computed


def _size(value: ir.Value, dim: int) -> int | tuple[ir.Value, int]:
    shape = ir.RankedTensorType(value.type)
    return (value, dim) if shape.is_dynamic_dim(dim) else shape.shape[dim]


def _cloned(
    chain: list[ir.Operation], value: ir.Value, source: ir.Value | None = None
) -> ir.Value:
    """The result of ``chain`` (ops the last one first) on ``value`` in place of
    ``source`` (by default what the first op reads), at the insertion point; a
    chain that is a graph reads ``source`` and values from outside the body."""
    if not chain:
        return value
    if source is None:
        source = chain[-1].operands[0]
    values = {source: value}
    for op in reversed(chain):
        clone = op.clone()
        for position, operand in enumerate(op.operands):
            if operand in values:
                clone.operands[position] = values[operand]
        values[op.results[0]] = clone.results[0]
    return values[chain[0].results[0]]


def _split(
    generic: linalg.GenericOp, number: int, chain: list[ir.Operation], keep: bool
) -> None:
    """Computes input ``number``'s ``chain`` (but, with ``keep``, a trailing
    exact cast) in an elementwise generic before ``generic``, which reads its
    result."""
    moved = chain[len(_kept(chain)) :] if keep else chain
    if not moved:
        return
    argument = generic.regions[0].blocks[0].arguments[number]
    # What the contraction reads once ``moved`` is split: the kept cast's operand.
    last = chain[0].operands[0] if keep and _kept(chain) else chain[0].results[0]
    source = generic.inputs[number]
    element_type = last.type
    rank = ir.RankedTensorType(source.type).rank
    with generic.location:
        identity = ir.AffineMap.get_identity(rank)
    sizes = [_size(source, dim) for dim in range(rank)]
    computed = _elementwise(generic, [source], [identity], sizes, element_type)
    body = computed.regions[0].blocks[0]
    with ir.InsertionPoint(body), generic.location:
        linalg.YieldOp([_cloned(moved, body.arguments[0], argument)])
    generic.operation.operands[number] = computed.result
    argument.set_type(element_type)
    # The kept cast (or the multiply) reads the argument; the rest is dead, but
    # for a constant the other operand's graph still reads.
    last.replace_all_uses_with(argument)
    for op in moved:
        if not list(op.results[0].uses):
            op.erase()


def _move_to_operand(op: ir.Operation, mul: ir.Operation, number: int) -> None:
    """``op``, a negation or an absolute value of the product, on operand ``number``
    of ``mul``, below the casts that widen it."""
    user, position = mul, number
    while (widened := _defining_op(user.operands[position])) is not None and (
        widened.name == "arith.extf" and _single_use(user.operands[position])
    ):
        user, position = widened, 0
    value = user.operands[position]
    with ir.InsertionPoint(user), op.location:
        build = arith.negf if op.name == "arith.negf" else math.absf
        user.operands[position] = build(value, fastmath=op.attributes["fastmath"])


def _move_signs(generic: linalg.GenericOp, body: _Body) -> None:
    """Moves the negations and absolute values next to a float product to its
    operands."""
    with generic.location:
        maps = _loops(generic).maps
    for op in reversed(body.product):
        if op.name == "math.absf":
            numbers = [0, 1]
        elif op.name == "arith.negf":
            # The operand that fewer loops read: it has fewer elements.
            reads = [
                sum(isinstance(expr, ir.AffineDimExpr) for expr in map_.results)
                for map_ in maps
            ]
            first, second = (
                reads[_operand_ops(v)[1].arg_number] for v in body.mul.operands
            )
            numbers = [int(second < first)]
        else:
            return
        for number in numbers:
            _move_to_operand(op, body.mul, number)
        op.results[0].replace_all_uses_with(op.operands[0])
        op.erase()


def _split_product(generic: linalg.GenericOp, body: _Body) -> None:
    """Computes the product, with the ops on it and on its operands, in an
    elementwise generic, and reduces its result."""
    with generic.location:
        maps, units = _loops(generic)
        inputs = list(generic.inputs)
        # The size of every loop of the product, and the product's loops for it.
        sizes: dict[int, int | tuple[ir.Value, int]] = dict.fromkeys(units, 1)
        for value, map_ in zip(inputs, maps, strict=False):
            for position, expr in enumerate(map_.results):
                if isinstance(expr, ir.AffineDimExpr):
                    sizes.setdefault(expr.position, _size(value, position))
        dims = sorted(sizes)
        zero = ir.AffineExpr.get_constant(0)
        loops = [
            ir.AffineExpr.get_dim(dims.index(dim)) if dim in sizes else zero
            for dim in range(maps[0].n_dims)
        ]
        reads = [
            ir.AffineMap.get(
                len(dims),
                0,
                [
                    loops[expr.position] if isinstance(expr, ir.AffineDimExpr) else zero
                    for expr in map_.results
                ],
            )
            for map_ in maps[:2]
        ]
        read = ir.AffineMap.get(
            len(loops), 0, [ir.AffineExpr.get_dim(dim) for dim in dims]
        )
    product = (body.product or [body.mul])[0].results[0]
    computed = _elementwise(
        generic, inputs, reads, [sizes[dim] for dim in dims], product.type
    )
    block = computed.regions[0].blocks[0]
    with ir.InsertionPoint(block), generic.location:
        operands = []
        for operand in body.mul.operands:
            chain, argument = _operand_ops(operand)
            operands.append(
                _cloned(chain, block.arguments[argument.arg_number], argument)
            )
        mul = body.mul.clone()
        for position, operand in enumerate(operands):
            mul.operands[position] = operand
        linalg.YieldOp([_cloned(body.product, mul.results[0])])

    written = ir.AffineMapAttr(generic.indexing_maps[2]).value
    with ir.InsertionPoint(generic), generic.location:
        reduction = linalg.GenericOp(
            [generic.results[0].type],
            [computed.result],
            list(generic.outputs),
            ir.ArrayAttr.get([ir.AffineMapAttr.get(m) for m in (read, written)]),
            generic.iterator_types,
        )
    before = generic.regions[0].blocks[0]
    block = reduction.regions[0].blocks.append(product.type, before.arguments[2].type)
    with ir.InsertionPoint(block), generic.location:
        # What reads the product and the accumulator, in the order of the body.
        values = {product: block.arguments[0], before.arguments[2]: block.arguments[1]}
        ops = list(before.operations)
        split = [*body.chains[0], *body.chains[1], body.mul, *body.product]
        for op in ops:
            if op in split:
                continue
            clone = op.clone()
            for position, operand in enumerate(op.operands):
                clone.operands[position] = values[operand]
            values.update(zip(op.results, clone.results, strict=True))
    generic.results[0].replace_all_uses_with(reduction.results[0])
    generic.operation.erase()


def _reduction_loops(generic: linalg.GenericOp) -> set[int]:
    reduction = ir.Attribute.parse("#linalg.iterator_type<reduction>")
    return {i for i, kind in enumerate(generic.iterator_types) if kind == reduction}


def _reduces_one_input(generic: linalg.GenericOp) -> bool:
    """Whether a loop that isn't a unit one reduces one input and not the other."""
    with generic.location:
        maps, units = _loops(generic)
        first, second = (
            {e.position for e in map_.results if isinstance(e, ir.AffineDimExpr)}
            for map_ in maps[:2]
        )
        return bool((first ^ second) & _reduction_loops(generic) - units)


def _split_operands(generic: linalg.GenericOp) -> None:
    body = _matches(generic)
    if body is None:
        return
    others = [*body.product, *body.accumulator, *body.result]
    with generic.location:
        reduces = bool(_reduction_loops(generic))
    if any(op.name in _CASTS for op in others) or (others and not reduces):
        return  # never raised
    if _reduces_one_input(generic):
        _split_product(generic, body)
        return
    if others and body.mul.name == "arith.mulf":
        _move_signs(generic, body)
        body = _matches(generic)
    if body.product or body.accumulator or body.result:
        _split_product(generic, body)
        return
    chains = body.chains
    exact = all(len(chain) == len(_kept(chain)) for chain in chains.values())
    # The raised contraction casts each input to the result type, but the
    # vectorizer does not cast float inputs: of two types, the casts go too.
    keep = len({_read_type(generic, n, chain) for n, chain in chains.items()}) == 1
    if exact and keep:
        return
    for number, chain in sorted(chains.items()):
        _split(generic, number, chain, keep)


@transform_op(modifies_payload=True)
class SplitContractionOperandsOp(
    HelionTransformDialect.Operation, name="split_contraction_operands"
):
    """Split the computations out of every ``linalg.generic`` contraction in the
    target that the raising to ``linalg.contract`` would drop (see the module
    docstring): each into an elementwise generic."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SplitContractionOperandsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for generic in payload_ops(state, op.target, linalg.GenericOp):
            _split_operands(generic)
        return DiagnosedSilenceableFailure.Success


def split_contraction_operands(target: ir.Value) -> SplitContractionOperandsOp:
    """snake_case wrapper to create a SplitContractionOperandsOp."""
    return SplitContractionOperandsOp(target=target)
