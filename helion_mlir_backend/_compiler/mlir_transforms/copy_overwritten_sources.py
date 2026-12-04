"""``copy_overwritten_sources``: values committed to several tensors, made safe
for one-shot bufferization, which does the commits one after another.

The commits are the ``tensor.parallel_insert_slice`` ops of an ``scf.forall``
and the ``bufferization.materialize_in_destination`` ops into memrefs. On
tensors they all take values of before the first one. Bufferized they are
copies in a row, and one-shot bufferization never copies their sources
(``resolveConflicts`` of ``parallel_insert_slice`` does nothing, and a write to
a memref is no conflict of the tensors read from it). So ``x[t], y[t] = y[t],
x[t]`` became a copy of y to x and then of x, by then y's values, to y.

Matched: a commit whose source may share the memory an earlier commit of the
group writes, followed through views, the destinations of ops and the results
of loops and branches. The value the earlier commit itself stores is no match
if it's in that memory at the place it's stored to: the commit leaves it as it
was. A commit of a value from another place of the memory it writes (``x[:31] =
x[1:]``) is a match by itself: its copy would overlap. A match's source becomes
a ``bufferization.alloc_tensor`` copy of it, made before the first commit.

Also matched: a commit whose source may share memory with an earlier one's, if
that memory is a ``tensor.empty`` written on the way to both, e.g. two products
starting from one fill of zeros. Empty tensor elimination computes the earlier
source right where it's committed, so the later one, which the analysis may
compute in the same memory, would be overwritten by the earlier commit. If the two
share only the value they start from, made of constants (a fill), the later source
gets one of its own, and needs no copy.

Last, commits into memrefs are told to be in place, which copies nothing: one is
``restrict`` if its memref is an argument that nothing else uses (empty tensor
elimination then computes the source there). One that is read as a tensor too (an
inout argument; with a single tile its whole value is computed at the top level)
must not be: the source is committed to that tensor first, where the analysis sees
both. Not so if the loop that computes the source reads the old value: the analysis
would keep the old one in a buffer, and with the new one there it's one copy less.

Run right before bufferization: nothing must fold the copy or form a new match.
"""

from mlir import ir
from mlir.dialects import bufferization
from mlir.dialects import ext
from mlir.dialects import func
from mlir.dialects import scf
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import is_linalg
from .utils import is_within
from .utils import opview
from .utils import payload_ops

_RESHAPES = ("tensor.expand_shape", "tensor.collapse_shape", "tensor.reshape")
# Ops whose result is a view of their first operand.
_VIEWS = ("tensor.extract_slice", "tensor.cast", *_RESHAPES)
# Ops that write their second operand and return it.
_WRITES = ("tensor.insert_slice", "tensor.insert", "vector.transfer_write")
# Ops whose result is new memory.
_NEW = (
    "tensor.empty",
    "tensor.pad",
    "tensor.generate",
    "tensor.from_elements",
    "tensor.splat",
    "tensor.concat",
    "arith.constant",
    "bufferization.alloc_tensor",
)


def _terminator_operand(block: ir.Block, index: int) -> ir.Value:
    return list(block.operations)[-1].operands[index]


def _used(op: ir.Operation) -> list[ir.Value]:
    """The tensors and memrefs ``op`` and the terminators of its regions use."""
    terminators = [
        list(block.operations)[-1]
        for region in op.regions
        for block in region.blocks
        if len(list(block.operations))
    ]
    operands = [value for used in (op, *terminators) for value in used.operands]
    return [value for value in operands if isinstance(value.type, ir.ShapedType)]


def _while_argument(loop: scf.WhileOp, argument: ir.BlockArgument) -> list[ir.Value]:
    before, after = loop.before.blocks[0], loop.after.blocks[0]
    index = argument.arg_number
    if argument.owner == after:
        # Past the condition itself.
        return [_terminator_operand(before, index + 1)]
    return [loop.inits[index], _terminator_operand(after, index)]


def _sharing(value: ir.Value) -> list[ir.Value]:
    """The values whose memory ``value`` may share once bufferized, one step up.
    Of an op not known here, all it uses."""
    if isinstance(value, ir.BlockArgument):
        parent = value.owner.owner
        if isinstance(parent, scf.ForOp):
            index = value.arg_number - 1
            return [parent.initArgs[index], _terminator_operand(value.owner, index)]
        if isinstance(parent, scf.ForallOp):
            outs = list(parent.outputs)
            first = len(value.owner.arguments) - len(outs)
            return [outs[value.arg_number - first]]
        if isinstance(parent, scf.WhileOp):
            return _while_argument(parent, value)
        return [] if parent.operation.name == "func.func" else _used(parent.operation)
    op, index = value.owner, value.result_number
    view = opview(op)
    if op.name in _NEW:
        return []
    if op.name in _VIEWS:
        return [op.operands[0]]
    if op.name in _WRITES:
        return [op.operands[1]]
    if isinstance(view, scf.ForOp):
        return [view.initArgs[index], _terminator_operand(view.body, index)]
    if isinstance(view, scf.ForallOp):
        return [list(view.outputs)[index]]
    if isinstance(view, scf.WhileOp):
        return [_terminator_operand(view.before.blocks[0], index + 1)]
    if isinstance(view, scf.IfOp):
        blocks = [region.blocks[0] for region in op.regions if len(region.blocks)]
        return [_terminator_operand(block, index) for block in blocks]
    if is_linalg(view):
        # The destinations are the last operands, one per result.
        return [op.operands[len(op.operands) - len(op.results) + index]]
    return _used(op)


def _memory(value: ir.Value, *stops: ir.Value) -> set[ir.Value]:
    """The values whose memory ``value`` may share, itself included, not
    looking past ``stops``. Not the ``tensor.empty`` ones: each use gets its own."""
    found: set[ir.Value] = set()
    todo = [value]
    while todo:
        current = todo.pop()
        if current in found or current in stops:
            continue
        if isinstance(current, ir.OpResult) and current.owner.name == "tensor.empty":
            continue
        found.add(current)
        todo.extend(_sharing(current))
    return found


def _sizes(op: ir.OpView) -> list[int | ir.Value]:
    """The sizes of a slice op."""
    dynamic = iter(op.sizes)
    return [
        next(dynamic) if ir.ShapedType.is_dynamic_size(size) else size
        for size in op.static_sizes
    ]


def _is_same_slice(
    read: tensor.ExtractSliceOp, commit: tensor.ParallelInsertSliceOp, reshaped: bool
) -> bool:
    """Whether ``read`` is the slice ``commit`` writes, given that it has as many
    elements. Sizes may be spelled differently (a full tile's is a constant in its
    branch): a single one that does follows from the others. Several do if the dims
    of the value are those of both slices, not ``reshaped``."""
    names = ("offsets", "strides", "static_offsets", "static_strides")
    if read.source != commit.dest or any(
        list(getattr(read, name)) != list(getattr(commit, name)) for name in names
    ):
        return False
    other = [
        (size, written)
        for size, written in zip(_sizes(read), _sizes(commit), strict=True)
        if size != written
    ]
    if any(isinstance(a, int) and isinstance(b, int) for a, b in other):
        return False
    rank = len(read.static_sizes)
    kept = all(
        ir.RankedTensorType(value.type).rank == rank
        for value in (read.result, commit.source)
    )
    return len(other) <= 1 or (kept and not reshaped)


def _is_moved(commit: ir.OpView, written: set[ir.Value]) -> bool:
    """Whether the source of ``commit`` may be in the memory it writes
    (``written``), but at another place."""
    seen: set[tuple[ir.Value, bool]] = set()
    todo = [(commit.source, False)]
    while todo:
        value, reshaped = todo.pop()
        if (value, reshaped) in seen or value == commit.dest:
            continue
        seen.add((value, reshaped))
        if value in written:
            # All of the memref it's read from, or another view of the memory.
            if not (
                isinstance(value, ir.OpResult)
                and value.owner.name == "bufferization.to_tensor"
                and value.owner.operands[0] == commit.dest
            ):
                return True
            continue
        view = opview(value.owner) if isinstance(value, ir.OpResult) else None
        if isinstance(view, tensor.ExtractSliceOp):
            same = isinstance(commit, tensor.ParallelInsertSliceOp) and _is_same_slice(
                view, commit, reshaped
            )
            if not same and _memory(value) & written:
                return True
            continue
        reshaped = reshaped or (view is not None and view.operation.name in _RESHAPES)
        todo.extend((shared, reshaped) for shared in _sharing(value))
    return False


def _fresh(memory: set[ir.Value]) -> set[ir.Value]:
    """Those of the values in ``memory`` written into a ``tensor.empty``."""
    return {
        value
        for value in memory
        if any(
            isinstance(shared, ir.OpResult) and shared.owner.name == "tensor.empty"
            for shared in _sharing(value)
        )
    }


def _tied_operand(op: ir.Operation) -> int | None:
    """The operand whose memory the only result of ``op`` shares, if ``op`` is known
    to write it."""
    if len(op.results) != 1:
        return None
    if op.name in _WRITES:
        return 1
    if op.name == "scf.for":
        return 3  # after the bounds and the step
    return len(op.operands) - 1 if is_linalg(opview(op)) else None


def _start_value(value: ir.Value) -> list[ir.Operation] | None:
    """The ops that write ``value`` into a ``tensor.empty``, the last one first, if
    they read no other tensor, so a second one is as cheap as a copy."""
    ops: list[ir.Operation] = []
    while isinstance(value, ir.OpResult) and value.owner.name != "tensor.empty":
        op = value.owner
        tied = _tied_operand(op)
        if tied is None:
            return None
        read = [operand for i, operand in enumerate(op.operands) if i != tied]
        op.walk(
            lambda nested, op=op, read=read: (
                read.extend(v for v in nested.operands if nested != op)
                or ir.WalkResult.ADVANCE
            )
        )
        if any(
            isinstance(operand.type, ir.ShapedType)
            and not isinstance(operand.type, ir.VectorType)
            and not is_within(operand, op)
            for operand in read
        ):
            return None
        ops.append(op)
        value = op.operands[tied]
    return ops if isinstance(value, ir.OpResult) else None


def _start_apart(commit: ir.OpView, shared: set[ir.Value]) -> None:
    """Give the source of ``commit`` a start value of its own, if the first of the
    ``shared`` values that it's computed from is one."""
    value = commit.source
    while isinstance(value, ir.OpResult):
        op = value.owner
        tied = _tied_operand(op)
        if tied is None:
            return
        value = op.operands[tied]
        if value not in shared:
            continue
        if ops := _start_value(value):
            with ir.InsertionPoint.after(value.owner), commit.location:
                clone = ops[-1].operands[_tied_operand(ops[-1])]
                for start in reversed(ops):
                    copied = start.clone()
                    copied.operands[_tied_operand(start)] = clone
                    clone = copied.results[0]
            op.operands[tied] = clone
        return


def _computed_together(commits: list[ir.OpView]) -> list[ir.OpView]:
    """Those of ``commits`` whose source may be in the memory that an earlier one's
    is computed in, unless that's only a start value: it's made twice."""

    def shared(i: int, j: int) -> set[ir.Value]:
        first, second = commits[i].source, commits[j].source
        return _fresh(_memory(first)) & _memory(second, first)

    found = []
    for j, commit in enumerate(commits):
        for i in range(j):
            if values := shared(i, j):
                _start_apart(
                    commit, _memory(commits[i].source) & _memory(commit.source)
                )
                values = shared(i, j)
            if values:
                found.append(commit)
                break
    return found


def _overwritten(commits: list[ir.OpView]) -> list[ir.OpView]:
    """Those of ``commits``, in the order they're done, whose source an earlier
    one, or the commit itself, may overwrite."""
    together = _computed_together(commits)
    written = [_memory(commit.dest) for commit in commits]
    moved = list(map(_is_moved, commits, written))
    return [
        commit
        for index, commit in enumerate(commits)
        if moved[index]
        or commit in together
        or any(
            _memory(commit.source, *([] if moved[i] else [commits[i].source]))
            & written[i]
            for i in range(index)
        )
    ]


def _copy_sources(commits: list[ir.OpView], before: ir.OpView) -> None:
    """Make the sources of ``commits`` copies, made in front of ``before``, one
    per source."""
    copies: dict[ir.Value, ir.Value] = {}
    for commit in commits:
        source = commit.source
        if source not in copies:
            with ir.InsertionPoint(before.operation), commit.location:
                copies[source] = bufferization.alloc_tensor(
                    source.type, [], copy=source
                )
        commit.operation.operands[0] = copies[source]


def _reads(op: ir.Operation, value: ir.Value) -> bool:
    """Whether ``op`` is a loop that uses ``value`` in its body."""
    users = [use.owner.operation for use in value.uses]
    return any(is_within(user.results[0], op) for user in users if user.results)


def _commit_in_place(commit: bufferization.MaterializeInDestinationOp) -> None:
    """Let ``commit``'s source be computed in the memref it's committed to."""
    users = [
        use.owner
        for use in commit.dest.uses
        if use.owner != commit.operation and use.owner.name != "memref.dim"
    ]
    if not users:
        if isinstance(commit.dest, ir.BlockArgument) and isinstance(
            commit.dest.owner.owner, func.FuncOp
        ):
            commit.restrict = True
        return
    tensors = [user for user in users if user.name == "bufferization.to_tensor"]
    if len(tensors) != 1:
        return
    read, source = tensors[0].operation, commit.source
    if (
        read.block != commit.operation.block
        or not read.is_before_in_block(commit.operation)
        or not isinstance(source, ir.OpResult)
        or source == read.results[0]  # stored back as it was
        or _reads(source.owner, read.results[0])
    ):
        return
    with ir.InsertionPoint(commit.operation), commit.location:
        commit.operation.operands[0] = bufferization.materialize_in_destination(
            read.results[0].type, commit.source, read.results[0]
        )


def _is_pure(op: ir.Operation) -> bool:
    """Whether ``op`` only computes tensors, vectors and scalars."""
    return op.name.split(".")[0] in ("affine", "arith", "tensor", "vector") and not any(
        isinstance(value.type, ir.MemRefType) for value in [*op.operands, *op.results]
    )


def _memref_commits(block: ir.Block) -> list[list[ir.OpView]]:
    """The commits into memrefs in ``block``, grouped: none of the ops between
    those of a group reads or writes memory."""
    groups: list[list[ir.OpView]] = [[]]
    for op in block.operations:
        view = opview(op)
        if isinstance(view, bufferization.MaterializeInDestinationOp) and isinstance(
            view.dest.type, ir.MemRefType
        ):
            groups[-1].append(view)
        elif groups[-1] and not _is_pure(view.operation):
            groups.append([])
    return [group for group in groups if group]


@transform_op(modifies_payload=True)
class CopyOverwrittenSourcesOp(
    HelionTransformDialect.Operation, name="copy_overwritten_sources"
):
    """In the target ops, copy each value whose memory a commit overwrites
    before it's committed itself, and commit arguments in place (see the module
    docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "CopyOverwrittenSourcesOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for terminator in payload_ops(state, op.target, scf.InParallelOp):
            commits = [opview(commit) for commit in terminator.block.operations]
            _copy_sources(_overwritten(commits), terminator)
        commits = payload_ops(
            state, op.target, bufferization.MaterializeInDestinationOp
        )
        blocks = dict.fromkeys(commit.operation.block for commit in commits)
        for group in [group for block in blocks for group in _memref_commits(block)]:
            if overwritten := _overwritten(group):
                # Together, so that the first one comes after every source.
                for commit in group[:-1]:
                    commit.operation.move_before(group[-1].operation)
                _copy_sources(overwritten, group[0])
            for commit in group:
                _commit_in_place(commit)
        return DiagnosedSilenceableFailure.Success


def copy_overwritten_sources(target: ir.Value) -> CopyOverwrittenSourcesOp:
    """snake_case wrapper to create a CopyOverwrittenSourcesOp."""
    return CopyOverwrittenSourcesOp(target=target)
