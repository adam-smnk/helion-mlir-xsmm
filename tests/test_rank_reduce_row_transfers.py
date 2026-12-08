"""``rank_reduce_row_transfers``: a 2D tile written into a buffer whose other dims
it drops, keeping the innermost one (a ``[rows, D]`` tile of one head of a
``[tiles, rows, heads, D]`` buffer), moves onto the matrix view before upstream's
permutation patterns would make it a ``[rows, 1, D]`` write; a row vector written
into a column (innermost dim dropped) is left to those patterns."""

from __future__ import annotations

from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import rank_reduce_row_transfers


def _apply(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            rank_reduce_row_transfers(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


HEAD_TILE = """
#map = affine_map<(d0, d1, d2, d3) -> (d1, d3)>
func.func @f(%buf: memref<3x128x32x64xbf16>, %v: vector<128x64xbf16>, %t: index, %h: index) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %v, %buf[%t, %c0, %h, %c0] {in_bounds = [true, true], permutation_map = #map}
      : vector<128x64xbf16>, memref<3x128x32x64xbf16>
  return
}
"""


def test_rank_reduce_row_transfers_head_tile() -> None:
    """The head's tile is written as 2D rows of the head's matrix view."""
    text = _apply(HEAD_TILE)
    assert "memref.subview %arg0[%arg2, 0, %arg3, 0] [1, 128, 1, 64]" in text
    assert "vector.transfer_write %arg1, %collapse_shape[%c0, %c0]" in text
    assert "memref<128x64xbf16, strided<[2048, 1], offset: ?>>" in text


COLUMN = """
#map = affine_map<(d0, d1) -> (d0)>
func.func @f(%buf: memref<128x16xf32>, %v: vector<128xf32>, %j: index) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %v, %buf[%c0, %j] {in_bounds = [true], permutation_map = #map}
      : vector<128xf32>, memref<128x16xf32>
  return
}
"""

COLUMN_2D = """
#map = affine_map<(d0, d1, d2) -> (d0, d1)>
func.func @f(%buf: memref<128x4x16xf32>, %v: vector<128x4xf32>, %j: index) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %v, %buf[%c0, %c0, %j] {in_bounds = [true, true], permutation_map = #map}
      : vector<128x4xf32>, memref<128x4x16xf32>
  return
}
"""


def test_rank_reduce_row_transfers_leaves_columns() -> None:
    """A row vector into a column and a 2D tile that drops the innermost dim stay
    as they are."""
    for source in (COLUMN, COLUMN_2D):
        assert _apply(source) == _parsed(source)
