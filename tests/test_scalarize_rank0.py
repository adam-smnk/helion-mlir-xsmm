"""``scalarize_rank0``: rank-0 tensors in ``linalg.generic`` ops as scalars (a length
read from a tensor, broadcast over a mask tile or rounded up to whole blocks)."""

from __future__ import annotations

import re

from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import scalarize_rank0


def _apply(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            scalarize_rank0(lh_transform.match_op(named_seq.bodyTarget, "func.func"))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


MASK = """
#scalar = affine_map<(d0) -> ()>
#row = affine_map<(d0) -> (d0)>
func.func @f(%lens: tensor<4xi32>, %b: index, %pos: tensor<64xi32>) -> tensor<64xi1> {
  %l = tensor.extract_slice %lens[%b] [1] [1] : tensor<4xi32> to tensor<i32>
  %e = tensor.empty() : tensor<64xi1>
  %m = linalg.generic {indexing_maps = [#scalar, #row, #row], iterator_types = ["parallel"]}
      ins(%l, %pos : tensor<i32>, tensor<64xi32>) outs(%e : tensor<64xi1>) {
  ^bb0(%a: i32, %p: i32, %o: i1):
    %c = arith.cmpi slt, %p, %a : i32
    linalg.yield %c : i1
  } -> tensor<64xi1>
  return %m : tensor<64xi1>
}
"""

ROUND_UP = """
#s = affine_map<() -> ()>
func.func @f(%lens: tensor<4xi32>, %b: index) -> i32 {
  %c63 = arith.constant 63 : i32
  %c64 = arith.constant 64 : i32
  %l = tensor.extract_slice %lens[%b] [1] [1] : tensor<4xi32> to tensor<i32>
  %e = tensor.empty() : tensor<i32>
  %n = linalg.generic {indexing_maps = [#s, #s], iterator_types = []}
      ins(%l : tensor<i32>) outs(%e : tensor<i32>) {
  ^bb0(%a: i32, %o: i32):
    %x = arith.addi %a, %c63 : i32
    %y = arith.floordivsi %x, %c64 : i32
    linalg.yield %y : i32
  } -> tensor<i32>
  %r = tensor.extract %n[] : tensor<i32>
  return %r : i32
}
"""


def test_scalarize_rank0_input() -> None:
    """The rank-0 input's argument is a ``tensor.extract`` made before the generic."""
    text = _apply(MASK)
    assert "tensor.extract %extracted_slice[] : tensor<i32>" in text
    assert re.search(r"arith.cmpi slt, %in\w*, %extracted : i32", text)


def test_scalarize_rank0_generic_without_loops() -> None:
    """A generic of no loops on rank-0 tensors is its body on scalars."""
    text = _apply(ROUND_UP)
    assert "linalg.generic" not in text
    assert "arith.floordivsi" in text
    assert "tensor.from_elements" in text


BUFFERS = """
#scalar = affine_map<(d0) -> ()>
#row = affine_map<(d0) -> (d0)>
func.func @f(%l: memref<i32>, %pos: memref<64xi32>, %m: memref<64xi1>) {
  linalg.generic {indexing_maps = [#scalar, #row, #row], iterator_types = ["parallel"]}
      ins(%l, %pos : memref<i32>, memref<64xi32>) outs(%m : memref<64xi1>) {
  ^bb0(%a: i32, %p: i32, %o: i1):
    %c = arith.cmpi slt, %p, %a : i32
    linalg.yield %c : i1
  }
  return
}
"""

RANK1 = """
#row = affine_map<(d0) -> (d0)>
func.func @f(%a: tensor<64xi32>, %b: tensor<64xi32>) -> tensor<64xi1> {
  %e = tensor.empty() : tensor<64xi1>
  %m = linalg.generic {indexing_maps = [#row, #row, #row], iterator_types = ["parallel"]}
      ins(%a, %b : tensor<64xi32>, tensor<64xi32>) outs(%e : tensor<64xi1>) {
  ^bb0(%x: i32, %y: i32, %o: i1):
    %c = arith.cmpi slt, %x, %y : i32
    linalg.yield %c : i1
  } -> tensor<64xi1>
  return %m : tensor<64xi1>
}
"""

RANK0_INIT = """
#row = affine_map<(d0) -> (d0)>
#scalar = affine_map<(d0) -> ()>
func.func @f(%a: tensor<64xf32>, %init: tensor<f32>) -> tensor<f32> {
  %s = linalg.generic {indexing_maps = [#row, #scalar], iterator_types = ["reduction"]}
      ins(%a : tensor<64xf32>) outs(%init : tensor<f32>) {
  ^bb0(%x: f32, %acc: f32):
    %y = arith.addf %x, %acc : f32
    linalg.yield %y : f32
  } -> tensor<f32>
  return %s : tensor<f32>
}
"""


def test_scalarize_rank0_leaves_others() -> None:
    """Generics on buffers, without rank-0 inputs, and a reduction into a rank-0
    init (its init is not an input) are left alone."""
    for source in (BUFFERS, RANK1, RANK0_INIT):
        assert _apply(source) == _parsed(source)
