"""``broadcast_select_conditions``: a select of vectors on one ``i1`` takes that
condition broadcast to the vectors' shape.

A kernel's choice between two tiles on a scalar (e.g. the weights of a head
block, ``torch.where(h.index < q_heads, wq, wk)`` with one head per tile, where
the tile index is a scalar) is an ``arith.select`` with an ``i1`` condition and
vector operands. XeGPU's distribution to work items turns its condition into a
``vector<1x...>`` that is cast to the lanes' vector, which the XeVM conversion
can't lower (an ``unrealized_conversion_cast`` left behind). The same select on
a condition vector of the operands' shape, the form the kernels' other selects
have, distributes like any elementwise op; it chooses the same elements.

The XPU target applies it after the vector-to-XeGPU conversion, whose
canonicalization folds a broadcast condition back to the scalar.

Exact pattern: an ``arith.select`` in a GPU kernel whose condition is a scalar
``i1`` and whose result is a vector. Selects of scalars and selects on vector
conditions are left alone.
"""

from mlir import ir
from mlir.dialects import vector


def _selects(module: ir.Module) -> list[ir.Operation]:
    found: list[ir.Operation] = []

    def visit(op: ir.Operation) -> ir.WalkResult:
        if op.name == "arith.select":
            found.append(op)
        return ir.WalkResult.ADVANCE

    def visit_kernels(op: ir.Operation) -> ir.WalkResult:
        if op.name == "gpu.module":
            op.walk(visit)
            return ir.WalkResult.SKIP
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit_kernels, ir.WalkOrder.PRE_ORDER)
    return found


def broadcast_select_conditions(module: ir.Module) -> int:
    """The rewrite of the module docstring wherever it matches; how many."""
    done = 0
    for select in _selects(module):
        condition = select.operands[0]
        result_type = select.results[0].type
        if not isinstance(result_type, ir.VectorType):
            continue
        if not isinstance(condition.type, ir.IntegerType):
            continue
        if ir.IntegerType(condition.type).width != 1:
            continue
        shape = ir.VectorType(result_type).shape
        with ir.InsertionPoint(select), select.location:
            mask_type = ir.VectorType.get(shape, condition.type)
            select.operands[0] = vector.BroadcastOp(mask_type, condition).result
        done += 1
    return done
