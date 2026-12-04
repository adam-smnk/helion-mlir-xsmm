"""The AMX register tiles that K loops accumulate, as upstream's AMX rewrite
(``x86.vector_contract_to_amx_dot_product``) sees them (read-only analysis)."""

from dataclasses import dataclass

from mlir import ir
from mlir.dialects import vector

from .utils import int_constant
from .utils import opview

# Rows and columns of the block one AMX product accumulates.
_BLOCK = [16, 16]


@dataclass(frozen=True)
class AmxTile:
    """The contractions of one K loop, a tile of ``rows`` x ``columns`` blocks."""

    owner: ir.Operation
    """The outermost loop carrying the accumulators: the K loop or one around it."""
    results: list[ir.Value]
    """The owner's results, one per contraction, in their order."""
    rows: int
    columns: int
    vnni: bool
    written_directly: bool
    """Whether each result has one use, a plain ``vector.transfer_write``."""
    row_major: bool
    """Whether the products are in the order of their blocks in the tile, row by row,
    by the places their operands, and accumulators if read, are read from."""


def loop_init(value: ir.Value) -> ir.Value:
    """What ``value``, if an ``scf.for`` iter arg, starts from: the init of the
    outermost loop carrying it. Other values are returned."""
    while isinstance(value, ir.BlockArgument) and value.arg_number > 0:
        loop = value.owner.owner
        if loop is None or loop.name != "scf.for":
            break
        # An scf.for's operands: bounds and step, then inits.
        value = loop.operation.operands[value.arg_number + 2]
    return value


def _is_block(op: ir.Operation) -> bool:
    if op.name != "vector.contract":
        return False
    lhs, rhs, acc = (operand.type for operand in list(op.operands)[:3])
    return (
        isinstance(acc, ir.VectorType)
        and [size for size in ir.VectorType(acc).shape if size != 1] == _BLOCK
        and isinstance(ir.VectorType(acc).element_type, ir.F32Type)
        and all(
            isinstance(ir.VectorType(operand).element_type, ir.BF16Type)
            for operand in (lhs, rhs)
        )
    )


def _is_direct_write(use: ir.OpOperand) -> bool:
    """Whether ``use`` is the value of a ``vector.transfer_write`` the rewrite can
    turn into a tile store."""
    write = opview(use.owner)
    if not isinstance(write, vector.TransferWriteOp) or use.operand_number != 0:
        return False
    base_type = write.base.type
    if write.mask is not None or not isinstance(base_type, ir.MemRefType):
        return False
    if not all(ir.BoolAttr(flag).value for flag in write.in_bounds):
        return False
    try:
        strides, _ = ir.MemRefType(base_type).get_strides_and_offset()
    except (RuntimeError, ValueError):
        return False
    permutation = write.permutation_map.value
    return (
        len(strides) > 1
        and strides[-1] == 1
        and permutation
        == ir.AffineMap.get_minor_identity(len(strides), len(permutation.results))
    )


def _carried_on(value: ir.Value) -> ir.Value | None:
    """The result ``value`` leaves its loops as: through every ``scf.yield`` that is
    its only use. ``None`` if it isn't yielded at all."""
    left = None
    while len(uses := list(value.uses)) == 1:
        user = uses[0].owner.operation
        loop = user.parent
        if user.name != "scf.yield" or loop is None or loop.name != "scf.for":
            break
        value = left = loop.results[uses[0].operand_number]
    return left


def _constant_indices(value: ir.Value) -> list[int | None] | None:
    """The constant indices a ``vector.transfer_read`` reads ``value`` at."""
    if not isinstance(value, ir.OpResult):
        return None
    read = opview(value.owner)
    if not isinstance(read, vector.TransferReadOp):
        return None
    return [int_constant(index) for index in read.indices]


def _are_steps(values: list[ir.Value], steps: list[tuple[int, ...]]) -> bool:
    """Whether the ``values`` are reads of one memref, each ``steps`` blocks of 16
    from the first one along some dims, in their order, and at its place along the
    others."""
    places = [_constant_indices(value) for value in values]
    if None in places or any(None in place for place in places):
        return False
    if any(value.owner.operands[0] != values[0].owner.operands[0] for value in values):
        return False
    offsets = [
        [index - start for index, start in zip(place, places[0], strict=True)]
        for place in places
    ]
    moving = [d for d in range(len(places[0])) if any(o[d] for o in offsets)]
    expected = [tuple(_BLOCK[0] * step for step in block) for block in steps]
    moved = [d for d in range(len(steps[0])) if any(block[d] for block in steps)]
    return [tuple(o[d] for d in moving) for o in offsets] == [
        tuple(block[d] for d in moved) for block in expected
    ]


def _is_row_major(contracts: list[ir.OpView], rows: int, columns: int) -> bool:
    blocks = [(row, column) for row in range(rows) for column in range(columns)]
    lhs, rhs, starts = (
        [contract.operation.operands[operand] for contract in contracts]
        for operand in range(3)
    )
    if not _are_steps(lhs, [(row,) for row, _ in blocks]):
        return False
    if not _are_steps(rhs, [(column,) for _, column in blocks]):
        return False
    starts = [loop_init(start) for start in starts]
    read = [_constant_indices(start) is not None for start in starts]
    return not any(read) or (all(read) and _are_steps(starts, blocks))


def _distinct(values: list[ir.Value]) -> int:
    found: list[ir.Value] = []
    for value in values:
        if value not in found:
            found.append(value)
    return len(found)


def amx_tile(op: vector.ContractionOp) -> AmxTile | None:
    """The tile of the K loop that carries the accumulator of ``op``, if ``op`` is an
    AMX block product and the loop's products make up a whole tile."""
    acc = op.acc
    if not _is_block(op.operation) or not isinstance(acc, ir.BlockArgument):
        return None
    block = op.operation.block
    loop = acc.owner.owner
    if acc.owner != block or loop is None or loop.name != "scf.for":
        return None
    contracts = [nested for nested in block.operations if _is_block(nested.operation)]
    results = [_carried_on(nested.operation.results[0]) for nested in contracts]
    left = [result for result in results if result is not None]
    if len(left) != len(contracts):
        return None
    owner = left[0].owner.operation
    if any(result.owner.operation != owner for result in left):
        return None
    rows, columns = (
        _distinct([contract.operation.operands[operand] for contract in contracts])
        for operand in (0, 1)
    )
    if rows * columns != len(contracts):
        return None
    shape = ir.VectorType(op.rhs.type).shape
    return AmxTile(
        owner=owner,
        results=left,
        rows=rows,
        columns=columns,
        vnni=len(shape) > 2 and shape[-1] == 2,
        written_directly=all(
            len(uses := list(result.uses)) == 1 and _is_direct_write(uses[0])
            for result in left
        ),
        row_major=_is_row_major(contracts, rows, columns),
    )
