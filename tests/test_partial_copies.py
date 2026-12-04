"""Copies of a part of a tile that has a buffer of its own and other uses.

Upstream's vectorization forwarded the copy to a read behind it, or to a write in front of
it, and deleted it. The rest of the tile and all other reads got old values."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.schedule.vectorization import vectorize_all
from mlir import ir
import pytest
import torch
from torch import Tensor

from helion_mlir_backend._compiler.helion_transforms import keep_partial_copies

if TYPE_CHECKING:
    from collections.abc import Callable


def _summed_after_the_rows(z: Tensor) -> Tensor:
    rows = hl.register_block_size(z.size(1))
    columns = hl.register_block_size(z.size(2))
    out = torch.empty([z.size(0)])
    for t in hl.tile(z.size(0)):
        a = hl.zeros([t, rows, columns])
        s = hl.zeros([t])
        for c in hl.tile(z.size(2), block_size=columns):
            for b in hl.tile(z.size(1), block_size=rows):
                a = a + z[t, b, c]
            s = a.sum(-1).sum(-1)
        out[t] = s
    return out


def _stored_after_the_rows(z: Tensor) -> Tensor:
    rows = hl.register_block_size(z.size(1))
    columns = hl.register_block_size(z.size(2))
    out = torch.empty([z.size(0)])
    for t in hl.tile(z.size(0)):
        a = hl.zeros([t, rows, columns])
        for c in hl.tile(z.size(2), block_size=columns):
            for b in hl.tile(z.size(1), block_size=rows):
                a = a + z[t, b, c]
            out[t] = a.sum(-1).sum(-1)
    return out


def _stored_per_step(z: Tensor) -> Tensor:
    rows = hl.register_block_size(z.size(1))
    columns = hl.register_block_size(z.size(2))
    out = torch.empty([z.size(0)])
    for t in hl.tile(z.size(0)):
        a = hl.zeros([t, rows, columns])
        for c in hl.tile(z.size(2), block_size=columns):
            for b in hl.tile(z.size(1), block_size=rows):
                a = a + z[t, b, c]
                out[t] = a.reshape(t, rows * columns).sum(-1)
    return out


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize(
    "body", [_summed_after_the_rows, _stored_after_the_rows, _stored_per_step]
)
def test_tile_summed_over_a_partial_one(body: Callable, columns: int) -> None:
    """6 rows in tiles of 4: the last tile updates a part of the running sums."""
    z = torch.randint(-3, 4, (16, 6, 16), generator=torch.Generator().manual_seed(0))
    z = z.float()
    out = helion.kernel(
        body,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[4, 4, columns]),
    )(z)
    assert torch.equal(out, z.sum((1, 2)))


_WRITE = """
  vector.transfer_write %v, %tile[%c0, %c0] {in_bounds = [true, true]}
      : vector<4x4xf32>, memref<4x4xf32>"""
_READ = """
  %{name} = vector.transfer_read %tile[%c0, %c0], %zero {{in_bounds = [true, true]}}
      : memref<4x4xf32>, vector<4x4xf32>"""
_PART = "memref<?x4xf32, strided<[4, 1], offset: ?>>"
_COPY_IN = f"""
  memref.copy %a, %view : memref<?x4xf32> to {_PART}"""
_COPY_OUT = f"""
  memref.copy %view, %a : {_PART} to memref<?x4xf32>"""
_OVERWRITE = """
  memref.copy %b, %a : memref<?x4xf32> to memref<?x4xf32>"""


def _fill(value: str) -> str:
    return f"\n  linalg.fill ins(%{value} : f32) outs(%tile : memref<4x4xf32>)"


def _view(first: str = "0") -> str:
    return f"""
  %view = memref.subview %tile[{first}, 0] [%n, 4] [1, 1]
      : memref<4x4xf32> to {_PART}"""


def _function(*ops: str, reads: str = "") -> str:
    """``ops`` on a tile of 4 rows, of which ``%view`` are the first ``%n``."""
    body = "".join(ops)
    if "%tile[0, 0]" in body:
        body = body.replace(", offset: ?", "")
    results = ", ".join(["vector<4x4xf32>"] * len(reads))
    values = ", ".join(f"%{name}" for name in reads)
    return f"""
func.func @f(%v: vector<4x4xf32>, %a: memref<?x4xf32>, %b: memref<?x4xf32>, %n: index)
    -> ({results}) {{
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %tile = memref.alloc() : memref<4x4xf32>{body}
  memref.dealloc %tile : memref<4x4xf32>
  return {f"{values} : {results}" if reads else ""}
}}
"""


def _vectorized(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = keep_partial_copies()
        schedule.body.operations[0].apply(module.operation)
        schedule = vectorize_all()
        schedule.body.operations[0].apply(module.operation)
        return str(module)


_FIRST = _READ.format(name="x")
_SECOND = _READ.format(name="y")


@pytest.mark.parametrize(
    "source",
    [
        _function(_WRITE, _view(), _COPY_IN, _FIRST, reads="x"),
        _function(_view(), _COPY_IN, _FIRST, _SECOND, reads="xy"),
        _function(_fill("one"), _view(), _COPY_IN, _FIRST, reads="x"),
        _function(_view("%n"), _COPY_IN, _FIRST, reads="x"),
        _function(_view(), _COPY_IN, _OVERWRITE, _FIRST, reads="x"),
        _function(_view(), _WRITE, _COPY_OUT, _FIRST, reads="x"),
    ],
    ids=["write", "two_reads", "fill", "offset", "source_written", "copy_out"],
)
def test_copies_with_other_uses_stay(source: str) -> None:
    after = _vectorized(source)
    # The copy is between the write and the reads, which are still of the tile.
    assert after.count("linalg.copy") == 1
    reads = [line for line in after.splitlines() if "vector.transfer_read" in line]
    assert reads
    assert all("memref<4x4xf32>" in line for line in reads)
    if "transfer_write" in source:
        write = next(line for line in after.splitlines() if "transfer_write" in line)
        assert "memref<4x4xf32>" in write


def test_copies_of_whole_buffers_are_left_alone() -> None:
    source = _function("\n  memref.copy %c, %tile : memref<4x4xf32> to memref<4x4xf32>")
    source = source.replace("%n: index", "%c: memref<4x4xf32>")
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        before = str(module)
        schedule = keep_partial_copies()
        schedule.body.operations[0].apply(module.operation)
        assert str(module) == before
