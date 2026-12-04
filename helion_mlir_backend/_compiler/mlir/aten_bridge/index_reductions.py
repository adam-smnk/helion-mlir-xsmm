"""Argmax and argmin in torch-mlir's ATen helpers, as two reductions.

torch-mlir (wheel 20261001) lowers them, and ``max`` and ``min`` with a dim, to one
``linalg.generic`` that carries the best value and its index. Upstream doesn't vectorize
that, and its ``cmpf ogt x, best`` is false for a NaN, so the index is that of the largest
element before it, where torch returns the first NaN's.

:func:`split_index_reductions` makes it

    best = reduce max(x);  index = reduce min(x == best or x is NaN ? i : last)

so the first of equal elements is found, and the first NaN if there is one: ``best`` is
then NaN, which nothing equals. bf16 and f16 compare as f32, as in ``scalar_compares``. The
index is an i32 where the extent allows it, as many lanes as an f32's.
"""

from __future__ import annotations

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import linalg
import torch

_aten = torch.ops.aten
INDEX_OPS = frozenset({_aten.argmax, _aten.argmin, _aten.max, _aten.min})
"""ATen ops that return the position of an extremum (``max`` and ``min`` with a dim)."""


def split_index_reductions(function: ir.Operation) -> None:
    """Split the reductions with an index in ``function``, a helper of one of
    :data:`INDEX_OPS` (none in one of a ``max`` or ``min`` without a dim)."""
    generics: list[ir.Operation] = []

    def visit(op: ir.Operation) -> ir.WalkResult:
        if op.name == "linalg.generic" and len(op.results) == 2:
            generics.append(op)
        return ir.WalkResult.ADVANCE

    function.walk(visit)
    for generic in generics:
        with ir.InsertionPoint(generic), generic.location:
            _split(generic.opview)


def _reduction(
    like: linalg.GenericOp, inputs: list[ir.Value], init: ir.Value
) -> tuple[ir.Value, ir.Block]:
    """A reduction over the dims of ``like`` of its input (and of a tensor shaped as its
    results), without a body."""
    source_map, *result_maps = like.indexing_maps
    generic = linalg.GenericOp(
        [init.type],
        inputs,
        [init],
        ir.ArrayAttr.get([source_map, *result_maps[: len(inputs)]]),
        like.iterator_types,
    )
    types = [ir.RankedTensorType(value.type).element_type for value in (*inputs, init)]
    return generic.result, generic.regions[0].blocks.append(*types)


def _split(generic: linalg.GenericOp) -> None:
    from ..lowering import emit

    (source,) = generic.inputs
    best_init, index_init = generic.outputs
    (dim,) = (
        dim
        for dim, kind in enumerate(generic.iterator_types)
        if "reduction" in str(kind)
    )
    source_type = ir.RankedTensorType(source.type)
    element_type = source_type.element_type
    reduction = list(generic.regions[0].blocks[0].operations)[-1].operands[0].owner.name
    best, body = _reduction(generic, [source], best_init)
    with ir.InsertionPoint(body):
        op = ir.Operation.create(
            reduction, results=[element_type], operands=list(body.arguments)
        )
        linalg.YieldOp(op.results)

    source_map = ir.AffineMapAttr(generic.indexing_maps[0]).value
    extent = source_type.shape[
        list(source_map.results).index(ir.AffineDimExpr.get(dim))
    ]
    wide = ir.RankedTensorType(index_init.type).element_type
    fits = not ir.ShapedType.is_dynamic_size(extent) and extent < 2**31
    index_type = ir.IntegerType.get_signless(32) if fits else wide
    last = 2 ** (index_type.width - 1) - 1
    index, body = _reduction(
        generic, [source, best], emit.filled(emit.sizes(index_init), index_type, last)
    )
    with ir.InsertionPoint(body):
        element, extremum, so_far = body.arguments
        if isinstance(element_type, ir.FloatType):
            if element_type.width < 32:
                f32 = ir.F32Type.get()
                element, extremum = arith.extf(f32, element), arith.extf(f32, extremum)
            found = arith.ori(
                arith.cmpf(arith.CmpFPredicate.OEQ, element, extremum),
                arith.cmpf(arith.CmpFPredicate.UNO, element, element),
            )
        else:
            found = arith.cmpi(arith.CmpIPredicate.eq, element, extremum)
        position = arith.index_cast(index_type, linalg.IndexOp(dim).result)
        candidate = arith.select(found, position, emit.constant(index_type, last))
        linalg.YieldOp([arith.minsi(candidate, so_far)])
    generic.results[0].replace_all_uses_with(best)
    generic.results[1].replace_all_uses_with(emit.cast_tensor(index, wide))
    generic.operation.erase()
