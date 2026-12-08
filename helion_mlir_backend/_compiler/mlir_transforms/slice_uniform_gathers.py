"""``slice_uniform_gathers``: a gather at an index that is the same in every
iteration of a ``linalg.generic`` as a slice of the gathered tensor, which the
generic reads as an input.

Helion lowers ``table[idx[t], cols]`` (a row of a table at a position loaded from
another tensor, e.g. a RoPE cos/sin row at a token's position) to a generic over
the tile whose body computes the row from the loaded index and reads one element
with ``tensor.extract``. Vectorization doesn't take such a body (it runs on the
bufferized IR, where the read is a ``memref.load``), so it stays a scalar loop
whose result buffer becomes a device allocation, which the XPU lowering can't
take. When the row is the same for the whole tile, the read is a slice at that
row: the index is loaded once, as a scalar, and the slice is an input like any
other tile, read contiguously.

Exact pattern: a ``linalg.generic`` on ranked tensors whose body holds a
``tensor.extract`` of a tensor defined above the generic, with static shape, at
indices that are each

- *uniform*: computed by region-free ``arith`` ops only from constants, values
  defined above and the arguments of inputs whose indexing map has no loop dim
  (a scalar the generic broadcasts; an ``index`` value), at least one; or
- the ``linalg.index`` of a loop with a static bound, each loop at most once.

The uniform indices are computed before the generic (the broadcast inputs read
once with ``tensor.extract``), the extract becomes an input: the slice of the
tensor at the uniform indices (size 1, dropped) and 0 on the others (the loop's
bound), read by the map of those loops. The ops left without uses in the body
go. Left alone: anything else (an index that varies otherwise, e.g. a gathered
column per element, a loop read twice, a body with regions, memref operands).
"""

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import linalg_loop_bounds
from .utils import payload_ops

_DYNAMIC = ir.ShapedType.get_dynamic_size()
_INHERENT = ("indexing_maps", "iterator_types", "operandSegmentSizes")


def _operation(op: object) -> ir.Operation:
    return op.operation if isinstance(op, ir.OpView) else op


def _defining_op(value: ir.Value) -> ir.Operation | None:
    owner = value.owner
    if isinstance(owner, ir.OpView):
        return owner.operation
    return owner if isinstance(owner, ir.Operation) else None


def _in_block(value: ir.Value, block: ir.Block) -> bool:
    """Whether ``value`` is an argument or a result of an op of ``block``."""
    if isinstance(value, ir.BlockArgument):
        return value.owner == block
    op = _defining_op(value)
    return op is not None and op.block == block


def _among(op: object, ops: list[ir.Operation]) -> bool:
    op = _operation(op)
    return any(op == other for other in ops)


def _dead_ops(block: ir.Block, extract: ir.Operation) -> list[ir.Operation]:
    """``extract`` and the body ops only it uses, directly or not."""
    dead = [extract]
    for op in reversed([_operation(op) for op in block.operations]):
        if op.name == "linalg.yield" or _among(op, dead):
            continue
        uses = [use.owner for result in op.results for use in result.uses]
        if uses and all(_among(user, dead) for user in uses):
            dead.append(op)
    return dead


class _Gather:
    def __init__(
        self,
        extract: ir.Operation,
        uniform: list[ir.Operation],
        scalars: list[int],
        loops: dict[int, int],
    ) -> None:
        self.extract = extract
        self.uniform = uniform
        """Body ops computing the uniform indices, in body order."""
        self.scalars = scalars
        """Input numbers whose arguments the uniform indices read."""
        self.loops = loops
        """The loop of each index that is a ``linalg.index``, by index position."""


def _uniform(
    value: ir.Value, block: ir.Block, scalar_inputs: set[int], found: list[ir.Operation]
) -> set[int] | None:
    """The scalar inputs ``value`` reads if it is uniform (see the module), its
    body ops added to ``found``; ``None`` otherwise."""
    reads: set[int] = set()
    pending = [value]
    while pending:
        current = pending.pop()
        if not _in_block(current, block):
            continue
        if isinstance(current, ir.BlockArgument):
            if current.arg_number not in scalar_inputs:
                return None
            reads.add(current.arg_number)
            continue
        op = _defining_op(current)
        if any(op == other for other in found):
            continue
        if not op.name.startswith("arith.") or len(op.regions) != 0:
            return None
        found.append(op)
        pending.extend(op.operands)
    return reads


def _match(generic: linalg.GenericOp, extract: ir.Operation) -> _Gather | None:
    block = generic.regions[0].blocks[0]
    source = extract.operands[0]
    if _in_block(source, block) or not isinstance(source.type, ir.RankedTensorType):
        return None
    if not ir.RankedTensorType(source.type).has_static_shape:
        return None
    maps = [ir.AffineMapAttr(attr).value for attr in generic.indexing_maps]
    n_inputs = len(generic.inputs)
    scalar_inputs = {
        i
        for i in range(n_inputs)
        if all(not isinstance(e, ir.AffineDimExpr) for e in maps[i].results)
        and all(isinstance(e, ir.AffineConstantExpr) for e in maps[i].results)
    }
    found: list[ir.Operation] = []
    scalars: set[int] = set()
    loops: dict[int, int] = {}
    for position, index in enumerate(list(extract.operands)[1:]):
        op = _defining_op(index)
        if op is not None and op.block == block and op.name == "linalg.index":
            loop = ir.IntegerAttr(op.attributes["dim"]).value
            if loop in loops.values():
                return None
            loops[position] = loop
            continue
        reads = _uniform(index, block, scalar_inputs, found)
        if reads is None:
            return None
        scalars |= reads
    if len(loops) == ir.RankedTensorType(source.type).rank:
        return None  # no uniform index: not a gather at a uniform row
    body = [_operation(op) for op in block.operations]
    uniform = [op for op in body if any(op == other for other in found)]
    return _Gather(extract, uniform, sorted(scalars), loops)


def _rewrite(generic: linalg.GenericOp, gather: _Gather) -> linalg.GenericOp | None:
    bounds = linalg_loop_bounds(generic)
    if bounds is None or any(bounds[loop] is None for loop in gather.loops.values()):
        return None
    block = generic.regions[0].blocks[0]
    maps = [ir.AffineMapAttr(attr).value for attr in generic.indexing_maps]
    extract = gather.extract
    source = extract.operands[0]
    source_type = ir.RankedTensorType(source.type)
    indices = list(extract.operands)[1:]
    n_inputs = len(generic.inputs)
    n_loops = maps[0].n_dims
    with ir.InsertionPoint(generic), generic.location:
        mapped: dict[ir.Value, ir.Value] = {}
        for number in gather.scalars:
            constants = [
                ir.AffineConstantExpr(e).value for e in maps[number].results
            ]
            at = [arith.constant(ir.IndexType.get(), c) for c in constants]
            mapped[block.arguments[number]] = tensor.ExtractOp(
                generic.inputs[number], at
            ).result
        for op in gather.uniform:
            copy = op.clone()
            for position, operand in enumerate(op.operands):
                copy.operands[position] = mapped.get(operand, operand)
            mapped.update(zip(op.results, copy.results, strict=True))
        offsets: list[ir.Value] = []
        static_offsets: list[int] = []
        static_sizes: list[int] = []
        shape: list[int] = []
        loop_results: list[ir.AffineExpr] = []
        for position, index in enumerate(indices):
            if position in gather.loops:
                loop = gather.loops[position]
                static_offsets.append(0)
                static_sizes.append(bounds[loop])
                shape.append(bounds[loop])
                loop_results.append(ir.AffineDimExpr.get(loop))
            else:
                offsets.append(mapped.get(index, index))
                static_offsets.append(_DYNAMIC)
                static_sizes.append(1)
        if any(
            size > extent
            for size, extent in zip(static_sizes, source_type.shape, strict=True)
        ):
            return None
        slice_type = ir.RankedTensorType.get(shape, source_type.element_type)
        sliced = tensor.ExtractSliceOp(
            slice_type,
            source,
            offsets,
            [],
            [],
            static_offsets=static_offsets,
            static_sizes=static_sizes,
            static_strides=[1] * source_type.rank,
        ).result
        new_map = ir.AffineMap.get(n_loops, 0, loop_results)
        dead = _dead_ops(block, extract)
        kept = [
            i
            for i in range(n_inputs)
            if any(not _among(use.owner, dead) for use in block.arguments[i].uses)
        ]
        new_maps = [*(maps[i] for i in kept), new_map, *maps[n_inputs:]]
        rebuilt = linalg.GenericOp(
            [r.type for r in generic.results],
            [*(generic.inputs[i] for i in kept), sliced],
            list(generic.outputs),
            ir.ArrayAttr.get([ir.AffineMapAttr.get(m) for m in new_maps]),
            generic.iterator_types,
        )
        for name in [str(n) for n in generic.attributes]:
            if name not in _INHERENT:
                rebuilt.attributes[name] = generic.attributes[name]
    types = [a.type for a in block.arguments]
    with generic.location:
        new_block = rebuilt.regions[0].blocks.append(
            *(types[i] for i in kept), source_type.element_type, *types[n_inputs:]
        )
    args = list(new_block.arguments)
    values: dict[ir.Value, ir.Value] = {}
    for position, i in enumerate(kept):
        values[block.arguments[i]] = args[position]
    for i, arg in enumerate(block.arguments[n_inputs:]):
        values[arg] = args[len(kept) + 1 + i]
    values[extract.results[0]] = args[len(kept)]
    with ir.InsertionPoint(new_block):
        for op in block.operations:
            op = _operation(op)
            if _among(op, dead):
                continue
            copy = op.clone()
            for position, operand in enumerate(op.operands):
                copy.operands[position] = values.get(operand, operand)
            values.update(zip(op.results, copy.results, strict=True))
    for old, new in zip(generic.results, rebuilt.results, strict=True):
        old.replace_all_uses_with(new)
    generic.operation.erase()
    return rebuilt


def slice_uniform_gather(generic: linalg.GenericOp) -> linalg.GenericOp | None:
    """``generic`` rebuilt with its first matching gather as a slice input (see
    the module), or ``None`` if none matches."""
    values = [*generic.inputs, *generic.outputs]
    if not all(isinstance(v.type, ir.RankedTensorType) for v in values):
        return None
    block = generic.regions[0].blocks[0]
    body = [_operation(op) for op in block.operations]
    if any(len(op.regions) != 0 for op in body):
        return None
    for op in body:
        if op.name != "tensor.extract":
            continue
        gather = _match(generic, op)
        if gather is not None:
            return _rewrite(generic, gather)
    return None


@transform_op(modifies_payload=True)
class SliceUniformGathersOp(
    HelionTransformDialect.Operation, name="slice_uniform_gathers"
):
    """:func:`slice_uniform_gather` on every ``linalg.generic`` nested in each
    target op, until none matches."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SliceUniformGathersOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for generic in payload_ops(state, op.target, linalg.GenericOp):
            while generic is not None:
                generic = slice_uniform_gather(generic)
        return DiagnosedSilenceableFailure.Success


def slice_uniform_gathers(target: ir.Value) -> SliceUniformGathersOp:
    return SliceUniformGathersOp(target=target)
