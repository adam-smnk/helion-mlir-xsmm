"""``scale_small_divisors``: in XeVM GPU modules, an f32 ``llvm.fdiv`` by a computed
divisor divides operands scaled by a power of two when the divisor is tiny:
``x / d`` becomes ``(x * s) / (d * s)`` with ``s = |d| < 2^-100 ? 2^64 : 1``.

The result is the same: the scaling is exact (a power of two, ``d * s`` stays normal,
and where ``x * s`` overflows, ``|x / d|`` is above the largest float anyway), and zeros,
infinities and NaNs divide as before. It works around a miscompile in IGC (no IGC patch,
by policy): a division by a value that is the same in every lane (a row mean or sum
broadcast to the row) can become a bare ``math.inv`` of the divisor, without the
scaling IGC's own division has, so a subnormal divisor gives inf (``1 / 1e-40``) where
the quotient is about 1. 38_L1Norm_ on rows of ``1e-40 * randn`` gave inf everywhere
(IGC 2.43, B50). The division's IR was the same where IGC scaled it (with an earlier
``fabs`` rewrite in the kernel) and where it did not, so the form cannot be told apart
here: every division by a computed value is scaled.

Bug and removal: reproduced in helion-mlir-dev's ``agent-wiki/upstream-repro/igc-vector-fdiv/``
(``one_row_chunk2.spv``: ``math.inv`` without scaling compares). This stage goes when, on
the IGC builds the XPU target supports, that reproducer's asm has the scaling compares
and ``tests/test_xpu_runtime.py``'s ``test_l1_norm_problem_with_a_subnormal_row_mean``
passes without the stage.

Matched exactly: ``llvm.fdiv`` of f32 scalars or vectors in a ``gpu.module`` with an
``#xevm.target`` whose divisor is not an ``llvm.mlir.constant``. Constant divisors,
other types and host code stay.
"""

from __future__ import annotations

from mlir import ir

from .xevm_alloca_arrays import xevm_modules

_OLT = 4
_SMALL = "0x0D800000"  # 2^-100
_SCALE = "0x5F800000"  # 2^64
_ONE = "0x3F800000"


def _is_f32(type_: ir.Type) -> bool:
    element = (
        ir.VectorType(type_).element_type if isinstance(type_, ir.VectorType) else type_
    )
    return isinstance(element, ir.F32Type)


def _constant(type_: ir.Type, bits: str) -> ir.Value:
    if isinstance(type_, ir.VectorType):
        attribute = ir.Attribute.parse(f"dense<{bits}> : {type_}")
    else:
        attribute = ir.Attribute.parse(f"{bits} : {type_}")
    return ir.Operation.create(
        "llvm.mlir.constant", results=[type_], attributes={"value": attribute}
    ).results[0]


def _scaled(fdiv: ir.Operation) -> None:
    x, d = fdiv.operands
    type_ = d.type
    none = ir.Attribute.parse("#llvm.fastmath<none>")
    condition_type = (
        ir.VectorType.get(ir.VectorType(type_).shape, ir.IntegerType.get_signless(1))
        if isinstance(type_, ir.VectorType)
        else ir.IntegerType.get_signless(1)
    )
    with ir.InsertionPoint(fdiv), fdiv.location:
        magnitude = ir.Operation.create(
            "llvm.intr.fabs",
            results=[type_],
            operands=[d],
            attributes={"fastmathFlags": none},
        ).results[0]
        small = ir.Operation.create(
            "llvm.fcmp",
            results=[condition_type],
            operands=[magnitude, _constant(type_, _SMALL)],
            attributes={
                "predicate": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), _OLT),
                "fastmathFlags": none,
            },
        ).results[0]
        scale = ir.Operation.create(
            "llvm.select",
            results=[type_],
            operands=[small, _constant(type_, _SCALE), _constant(type_, _ONE)],
        ).results[0]
        operands = [
            ir.Operation.create(
                "llvm.fmul",
                results=[type_],
                operands=[value, scale],
                attributes={"fastmathFlags": none},
            ).results[0]
            for value in (x, d)
        ]
    fdiv.operands[0] = operands[0]
    fdiv.operands[1] = operands[1]


def scale_small_divisors(module: ir.Module) -> int:
    """Rewrites the matching divisions of ``module``'s XeVM modules in place; returns
    how many."""
    divisions: list[ir.Operation] = []

    def visit(op: ir.Operation) -> ir.WalkResult:
        if op.name == "llvm.fdiv":
            divisions.append(op)
        return ir.WalkResult.ADVANCE

    for gpu_module in xevm_modules(module):
        gpu_module.walk(visit)
    count = 0
    for fdiv in divisions:
        divisor = fdiv.operands[1]
        if not _is_f32(divisor.type) or (
            isinstance(divisor, ir.OpResult)
            and divisor.owner.name == "llvm.mlir.constant"
        ):
            continue
        _scaled(fdiv)
        count += 1
    return count
