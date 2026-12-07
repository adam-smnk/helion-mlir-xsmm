"""``restore_exact_trig``: ``math.sin`` and ``math.cos`` without the ``afn`` flag
that lighthouse's vectorization adds.

Lighthouse's ``vectorize_schedule`` (``enable_fastmath_optimizations``, since
lighthouse ``1ac8665``) marks every ``math.exp``, ``math.sin`` and ``math.cos``
that has no fast-math flags ``afn``, and ``gpu-lower-to-xevm-pipeline`` then
calls the native OpenCL functions. A native ``exp`` is what the XPU target
wants, but a native sine or cosine is only accurate for small arguments, where
torch's are accurate over the whole range. Helion kernels set no fast-math flag
of their own on these ops, so an ``afn`` alone here is lighthouse's and is
dropped: the kernels keep OpenCL's ``sin`` and ``cos``, as before that change.
Other flags, other ops and ops with other flags are left alone.
"""

from __future__ import annotations

from mlir import ir

_OPS = frozenset({"math.sin", "math.cos"})
_AFN = "#arith.fastmath<afn>"
_NONE = "#arith.fastmath<none>"


def restore_exact_trig(module: ir.Module) -> int:
    """``module``'s ``math.sin`` and ``math.cos`` whose fast-math flags are
    exactly ``afn`` get none; returns how many changed."""
    found: list[ir.Operation] = []

    def visit(op: ir.Operation) -> ir.WalkResult:
        if (
            op.name in _OPS
            and "fastmath" in op.attributes
            and str(op.attributes["fastmath"]) == _AFN
        ):
            found.append(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    none = ir.Attribute.parse(_NONE, module.context)
    for op in found:
        op.attributes["fastmath"] = none
    return len(found)
