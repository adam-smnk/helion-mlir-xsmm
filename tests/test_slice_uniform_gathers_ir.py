"""``slice_uniform_gather`` on handwritten IR: a gather at a uniform row becomes a
slice input and the module verifies; anything else is left untouched."""

from __future__ import annotations

from mlir import ir
from mlir.dialects import linalg
import pytest

import helion_mlir_backend  # noqa: F401
from helion_mlir_backend._compiler.mlir_transforms.slice_uniform_gathers import (
    slice_uniform_gather,
)

TEMPLATE = """
#scalar = affine_map<(d0) -> ()>
#first = affine_map<(d0) -> (0)>
#id = affine_map<(d0) -> (d0)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d1)>
func.func @f(%pos: tensor<i64>, %pos1: tensor<1xi64>, %vec: tensor<32xi64>, %table: tensor<8192x32xbf16>,
             %dyn: tensor<?x32xbf16>, %x: tensor<32xf32>, %init: tensor<32xf32>, %init2: tensor<4x32xf32>)
    -> (tensor<32xf32>, tensor<4x32xf32>) {{
  %c0_i64 = arith.constant 0 : i64
  %c8191_i64 = arith.constant 8191 : i64
  {body}
}}
"""

CLAMPED = """
      %i = linalg.index 0 : index
      %m = arith.minsi %in, %c8191_i64 : i64
      %n = arith.maxsi %m, %c0_i64 : i64
      %r = arith.index_cast %n : i64 to index
"""

CASES = {
    "positive: clamped scalar row, then extf": (
        True,
        f"""
  %g = linalg.generic {{indexing_maps = [#scalar, #id], iterator_types = ["parallel"]}}
      ins(%pos : tensor<i64>) outs(%init : tensor<32xf32>) {{
    ^bb0(%in: i64, %out: f32):
      {CLAMPED}
      %e = tensor.extract %table[%r, %i] : tensor<8192x32xbf16>
      %f = arith.extf %e : bf16 to f32
      linalg.yield %f : f32
  }} -> tensor<32xf32>
  return %g, %init2 : tensor<32xf32>, tensor<4x32xf32>
""",
    ),
    "positive: one-element index tensor, other inputs kept": (
        True,
        f"""
  %g = linalg.generic {{indexing_maps = [#first, #id, #id], iterator_types = ["parallel"]}}
      ins(%pos1, %x : tensor<1xi64>, tensor<32xf32>) outs(%init : tensor<32xf32>) {{
    ^bb0(%in: i64, %y: f32, %out: f32):
      {CLAMPED}
      %e = tensor.extract %table[%r, %i] : tensor<8192x32xbf16>
      %f = arith.extf %e : bf16 to f32
      %s = arith.mulf %f, %y : f32
      linalg.yield %s : f32
  }} -> tensor<32xf32>
  return %g, %init2 : tensor<32xf32>, tensor<4x32xf32>
""",
    ),
    "positive: row broadcast over a 2D tile": (
        True,
        f"""
  %g = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> ()>, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%pos : tensor<i64>) outs(%init2 : tensor<4x32xf32>) {{
    ^bb0(%in: i64, %out: f32):
      %i = linalg.index 1 : index
      %r = arith.index_cast %in : i64 to index
      %e = tensor.extract %table[%r, %i] : tensor<8192x32xbf16>
      %f = arith.extf %e : bf16 to f32
      linalg.yield %f : f32
  }} -> tensor<4x32xf32>
  return %init, %g : tensor<32xf32>, tensor<4x32xf32>
""",
    ),
    "per-element index (a gather)": (
        False,
        """
  %g = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%vec : tensor<32xi64>) outs(%init : tensor<32xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = linalg.index 0 : index
      %r = arith.index_cast %in : i64 to index
      %e = tensor.extract %table[%r, %i] : tensor<8192x32xbf16>
      %f = arith.extf %e : bf16 to f32
      linalg.yield %f : f32
  } -> tensor<32xf32>
  return %g, %init2 : tensor<32xf32>, tensor<4x32xf32>
""",
    ),
    "column index computed from the loop index": (
        False,
        f"""
  %g = linalg.generic {{indexing_maps = [#scalar, #id], iterator_types = ["parallel"]}}
      ins(%pos : tensor<i64>) outs(%init : tensor<32xf32>) {{
    ^bb0(%in: i64, %out: f32):
      {CLAMPED}
      %c1 = arith.constant 1 : index
      %j = arith.addi %i, %c1 : index
      %e = tensor.extract %table[%r, %j] : tensor<8192x32xbf16>
      %f = arith.extf %e : bf16 to f32
      linalg.yield %f : f32
  }} -> tensor<32xf32>
  return %g, %init2 : tensor<32xf32>, tensor<4x32xf32>
""",
    ),
    "one loop index twice (a diagonal)": (
        False,
        """
  %g = linalg.generic {indexing_maps = [#scalar, #id], iterator_types = ["parallel"]}
      ins(%pos : tensor<i64>) outs(%init : tensor<32xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = linalg.index 0 : index
      %e = tensor.extract %table[%i, %i] : tensor<8192x32xbf16>
      %f = arith.extf %e : bf16 to f32
      linalg.yield %f : f32
  } -> tensor<32xf32>
  return %g, %init2 : tensor<32xf32>, tensor<4x32xf32>
""",
    ),
    "table of dynamic shape": (
        False,
        f"""
  %g = linalg.generic {{indexing_maps = [#scalar, #id], iterator_types = ["parallel"]}}
      ins(%pos : tensor<i64>) outs(%init : tensor<32xf32>) {{
    ^bb0(%in: i64, %out: f32):
      {CLAMPED}
      %e = tensor.extract %dyn[%r, %i] : tensor<?x32xbf16>
      %f = arith.extf %e : bf16 to f32
      linalg.yield %f : f32
  }} -> tensor<32xf32>
  return %g, %init2 : tensor<32xf32>, tensor<4x32xf32>
""",
    ),
    "no gather (elementwise)": (
        False,
        """
  %g = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%x : tensor<32xf32>) outs(%init : tensor<32xf32>) {
    ^bb0(%in: f32, %out: f32):
      %f = arith.addf %in, %in : f32
      linalg.yield %f : f32
  } -> tensor<32xf32>
  return %g, %init2 : tensor<32xf32>, tensor<4x32xf32>
""",
    ),
}


def _generics(module: ir.Module) -> list[ir.Operation]:
    found = []

    def visit(op: ir.Operation) -> ir.WalkResult:
        if op.name == "linalg.generic":
            found.append(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    return found


@pytest.mark.parametrize("name", sorted(CASES))
def test_slice(name: str) -> None:
    expected, body = CASES[name]
    with ir.Context():
        module = ir.Module.parse(TEMPLATE.format(body=body))
        before = str(module)
        done = [slice_uniform_gather(op.opview) is not None for op in _generics(module)]
        assert module.operation.verify()
        assert done == [expected]
        if not expected:
            assert str(module) == before
            return
        text = str(module)
        assert "tensor.extract_slice %arg3[" in text  # the table, at the row
        (generic,) = _generics(module)
        assert "tensor.extract %arg3" not in str(generic)
        assert isinstance(generic.opview, linalg.GenericOp)
