"""``carry_loop_inits``: a ``linalg.transpose`` yielded by an ``scf.for`` writes
into the loop's iter arg (it never reads its init), as an elementwise generic
does; transposes the loop doesn't yield, or defined outside it, are left
unchanged. Kernel level: a tile stored transposed under a loop with a
data-dependent trip count lowers (it failed bufferization: "Yield operand #0 is
not equivalent to the corresponding iter bbArg")."""

from __future__ import annotations

from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import carry_loop_inits


def _apply(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            carry_loop_inits(lh_transform.match_op(named_seq.bodyTarget, "func.func"))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


def _loop(body: str, yielded: str = "%t") -> str:
    return f"""
func.func @f(%a: tensor<128x64xbf16>, %o: tensor<64x128xbf16>, %n: index) -> tensor<64x128xbf16> {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %e = tensor.empty() : tensor<64x128xbf16>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %o) -> (tensor<64x128xbf16>) {{
    {body}
    scf.yield {yielded} : tensor<64x128xbf16>
  }}
  return %r : tensor<64x128xbf16>
}}
"""


_TRANSPOSE = (
    "%t = linalg.transpose ins(%a : tensor<128x64xbf16>) "
    "outs(%e : tensor<64x128xbf16>) permutation = [1, 0]"
)


def test_yielded_transpose_writes_the_iter_arg() -> None:
    text = _apply(_loop(_TRANSPOSE))
    assert "outs(%arg4 : tensor<64x128xbf16>) permutation = [1, 0]" in text
    assert "outs(%0 : tensor<64x128xbf16>)" not in text


def test_transpose_not_yielded_is_unchanged() -> None:
    source = _loop(_TRANSPOSE + "\n    %u = tensor.empty() : tensor<64x128xbf16>", "%u")
    assert _apply(source) == _parsed(source)


def test_transpose_outside_the_loop_is_unchanged() -> None:
    source = """
func.func @f(%a: tensor<128x64xbf16>, %o: tensor<64x128xbf16>, %n: index) -> tensor<64x128xbf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %e = tensor.empty() : tensor<64x128xbf16>
  %t = linalg.transpose ins(%a : tensor<128x64xbf16>) outs(%e : tensor<64x128xbf16>) permutation = [1, 0]
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %o) -> (tensor<64x128xbf16>) {
    scf.yield %t : tensor<64x128xbf16>
  }
  return %r : tensor<64x128xbf16>
}
"""
    assert _apply(source) == _parsed(source)
