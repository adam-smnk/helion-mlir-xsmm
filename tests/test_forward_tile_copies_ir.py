"""``forward_tile_copies`` on handwritten bufferized IR: a scratch tile copied
into a view is written into the view, a self copy goes, a write that drops a
middle unit dim goes onto a rank-reduced view; anything else is left untouched.

The scratch form is what upstream one-shot bufferization gives two
``parallel_insert_slice`` ops into one ``scf.forall`` output (reproducer:
agent-wiki, the upstream issues page)."""

from __future__ import annotations

from mlir import ir
import pytest

import helion_mlir_backend  # noqa: F401
from helion_mlir_backend._compiler.mlir_transforms.forward_tile_copies import (
    forward_tile_copies,
)

TEMPLATE = """
#drop2 = affine_map<(d0, d1, d2, d3) -> (d1, d3)>
#drop0 = affine_map<(d0, d1, d2) -> (d1, d2)>
func.func @f(%o: memref<16x48x2x32xbf16>, %m: memref<4x8x32xbf16>, %v: vector<8x32xbf16>, %w: vector<4x32xbf16>,
             %i: index, %h: index) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %s0 = memref.subview %o[%i, %h, 0, 0] [1, 8, 1, 32] [1, 1, 1, 1] : memref<16x48x2x32xbf16> to memref<8x32xbf16, strided<[64, 1], offset: ?>>
  %s1 = memref.subview %o[%i, %h, 1, 0] [1, 8, 1, 32] [1, 1, 1, 1] : memref<16x48x2x32xbf16> to memref<8x32xbf16, strided<[64, 1], offset: ?>>
  %s1b = memref.subview %o[%i, %h, 1, 0] [1, 8, 1, 32] [1, 1, 1, 1] : memref<16x48x2x32xbf16> to memref<8x32xbf16, strided<[64, 1], offset: ?>>
  {body}
  return
}}
"""
CASES = {
    "scratch tile copied into a view": (
        1,
        """
  %a = memref.alloc() : memref<8x32xbf16>
  vector.transfer_write %v, %a[%c0, %c0] {in_bounds = [true, true]} : vector<8x32xbf16>, memref<8x32xbf16>
  memref.copy %a, %s0 : memref<8x32xbf16> to memref<8x32xbf16, strided<[64, 1], offset: ?>>
  memref.dealloc %a : memref<8x32xbf16>
""",
    ),
    "copy of a view onto the same view": (
        1,
        """
  memref.copy %s1, %s1b : memref<8x32xbf16, strided<[64, 1], offset: ?>> to memref<8x32xbf16, strided<[64, 1], offset: ?>>
""",
    ),
    "write at a fixed middle index": (
        1,
        """
  vector.transfer_write %v, %o[%i, %h, %c1, %c0] {in_bounds = [true, true], permutation_map = #drop2} : vector<8x32xbf16>, memref<16x48x2x32xbf16>
""",
    ),
    "scratch also read": (
        0,
        """
  %a = memref.alloc() : memref<8x32xbf16>
  vector.transfer_write %v, %a[%c0, %c0] {in_bounds = [true, true]} : vector<8x32xbf16>, memref<8x32xbf16>
  %pad = arith.constant 0.0 : bf16
  %r = vector.transfer_read %a[%c0, %c0], %pad {in_bounds = [true, true]} : memref<8x32xbf16>, vector<8x32xbf16>
  memref.copy %a, %s0 : memref<8x32xbf16> to memref<8x32xbf16, strided<[64, 1], offset: ?>>
""",
    ),
    "scratch written in part": (
        0,
        """
  %a = memref.alloc() : memref<8x32xbf16>
  vector.transfer_write %w, %a[%c0, %c0] {in_bounds = [true, true]} : vector<4x32xbf16>, memref<8x32xbf16>
  memref.copy %a, %s0 : memref<8x32xbf16> to memref<8x32xbf16, strided<[64, 1], offset: ?>>
""",
    ),
    "scratch written after the copy": (
        0,
        """
  %a = memref.alloc() : memref<8x32xbf16>
  memref.copy %a, %s0 : memref<8x32xbf16> to memref<8x32xbf16, strided<[64, 1], offset: ?>>
  vector.transfer_write %v, %a[%c0, %c0] {in_bounds = [true, true]} : vector<8x32xbf16>, memref<8x32xbf16>
""",
    ),
    "copy between two views": (
        0,
        """
  memref.copy %s0, %s1 : memref<8x32xbf16, strided<[64, 1], offset: ?>> to memref<8x32xbf16, strided<[64, 1], offset: ?>>
""",
    ),
    "write dropping a leading dim only": (
        0,
        """
  vector.transfer_write %v, %m[%i, %c0, %c0] {in_bounds = [true, true], permutation_map = #drop0} : vector<8x32xbf16>, memref<4x8x32xbf16>
""",
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_forward(name: str) -> None:
    expected, body = CASES[name]
    with ir.Context():
        module = ir.Module.parse(TEMPLATE.format(body=body))
        before = str(module)
        done = forward_tile_copies(module)
        assert module.operation.verify()
        assert done == expected
        text = str(module)
        if not expected:
            assert text == before
            return
        assert "memref.copy" not in text
        assert "memref.alloc" not in text
        assert "permutation_map" not in text


RUNTIME_ROWS = """
#drop2 = affine_map<(d0, d1, d2, d3) -> (d1, d3)>
func.func @f(%o: {buffer}, %v: vector<8x32xbf16>, %i: index, %h: index) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  vector.transfer_write %v, %o[%i, %h, %c1, %c0] {{in_bounds = [true, true], permutation_map = #drop2}} : vector<8x32xbf16>, {buffer}
  return
}}
"""


@pytest.mark.parametrize(
    ("buffer", "expected"),
    [("memref<?x48x2x32xbf16>", 1), ("memref<16x48x2x?xbf16>", 0)],
    ids=["runtime_tokens", "runtime_kept_stride"],
)
def test_forward_runtime_sizes(buffer: str, expected: int) -> None:
    """The slice store at a fixed middle index of a buffer with a runtime token count
    goes onto its rank-reduced view (static strides in the dims it keeps); with a
    runtime size in the last dim, the kept dims' strides are runtime: left alone."""
    with ir.Context():
        module = ir.Module.parse(RUNTIME_ROWS.format(buffer=buffer))
        before = str(module)
        assert forward_tile_copies(module) == expected
        assert module.operation.verify()
        text = str(module)
    if expected:
        assert "memref<8x32xbf16, strided<[64, 1], offset: ?>>" in text
        assert "permutation_map" not in text
    else:
        assert text == before
