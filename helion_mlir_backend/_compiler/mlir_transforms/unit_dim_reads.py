"""``drop_unit_dim_reads``: a whole read of a tile's leading unit dims that is
only reshaped away, read without them.

Lighthouse's ``vectorize`` drops leading unit dims of vectors (upstream's
leading-one-dim patterns), then forwards reads of reshaped tensors
(``fold_tensor_vector_transfers``, since lighthouse ``d753671``). A tile whose
unit dims the backend folded with a ``tensor.collapse_shape`` (e.g. the
``[1, 1, 128, 64]`` query tile of an attention kernel without a grid loop) is
then read through the uncollapsed tensor, unit dims and all, and reshaped::

    %v = vector.transfer_read %t[%c0, %c0, %c0, %c0], %pad
        {in_bounds = [true, true, true, true]}
        : tensor<1x1x128x64xbf16>, vector<1x1x128x64xbf16>
    %r = vector.shape_cast %v : vector<1x1x128x64xbf16> to vector<128x64xbf16>

XeGPU then gets a rank-4 block descriptor, which neither layout path lays out.
This reads ``vector<128x64xbf16>`` with a map that skips the unit dims (the form
of the kernel's other reads of such tensors, which the outlining stage puts on
rank-reduced views)::

    %r = vector.transfer_read %t[%c0, %c0, %c0, %c0], %pad
        {in_bounds = [true, true], permutation_map = (d0, d1, d2, d3) -> (d2, d3)}
        : tensor<1x1x128x64xbf16>, vector<128x64xbf16>

Matched exactly: a ``vector.transfer_read`` without mask (no operand, not in a
``vector.mask``), with a minor-identity map of all source dims, whose vector's
leading dims are 1, as many as its rank minus that of its only user, a
``vector.shape_cast`` to the vector without them. Other reads, other users and
shape casts that also drop or merge inner dims are left alone.
"""

from __future__ import annotations

from mlir import ir

_READ = "vector.transfer_read"
_CAST = "vector.shape_cast"


def _dropped(read: ir.Operation) -> int:
    """How many leading unit dims of ``read``'s vector to drop; 0 if not matched."""
    if read.name != _READ or (
        read.parent is not None and read.parent.name == "vector.mask"
    ):
        return 0
    source = ir.ShapedType(read.operands[0].type)
    # Source, an index per source dim, padding: no mask operand.
    if len(read.operands) != source.rank + 2:
        return 0
    vector_type = ir.VectorType(read.results[0].type)
    if vector_type.rank != source.rank or vector_type.scalable:
        return 0
    permutation = ir.AffineMapAttr(read.attributes["permutation_map"]).value
    if permutation != ir.AffineMap.get_minor_identity(source.rank, source.rank):
        return 0
    uses = list(read.results[0].uses)
    if len(uses) != 1 or uses[0].owner.name != _CAST:
        return 0
    cast = ir.VectorType(uses[0].owner.results[0].type)
    dropped = vector_type.rank - cast.rank
    shape = list(vector_type.shape)
    if (
        dropped <= 0
        or shape[:dropped] != [1] * dropped
        or shape[dropped:] != list(cast.shape)
    ):
        return 0
    return dropped


def drop_unit_dim_reads(module: ir.Module) -> int:
    """Rewrites the matched reads in ``module``; returns how many."""
    found: list[tuple[ir.Operation, int]] = []

    def visit(op: ir.Operation) -> ir.WalkResult:
        if op.name == _READ and (dropped := _dropped(op)):
            found.append((op, dropped))
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    for read, dropped in found:
        cast = next(iter(read.results[0].uses)).owner
        rank = ir.ShapedType(read.operands[0].type).rank
        attributes = {}
        for item in read.attributes:
            name = item if isinstance(item, str) else item.name
            attributes[name] = read.attributes[name]
        attributes["operandSegmentSizes"] = ir.DenseI32ArrayAttr.get([1, rank, 1, 0])
        attributes["permutation_map"] = ir.AffineMapAttr.get(
            ir.AffineMap.get_minor_identity(rank, rank - dropped)
        )
        in_bounds = ir.ArrayAttr(read.attributes["in_bounds"])
        attributes["in_bounds"] = ir.ArrayAttr.get(list(in_bounds)[dropped:])
        with ir.InsertionPoint(read), read.location:
            new = ir.Operation.create(
                _READ,
                results=[cast.results[0].type],
                operands=list(read.operands),
                attributes=attributes,
            )
        cast.results[0].replace_all_uses_with(new.results[0])
        cast.erase()
        read.erase()
    return len(found)
