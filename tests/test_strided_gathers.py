"""Gathers along a dim that isn't contiguous in memory (``w[idx[t], 1]``, a column):
regression, the vector gather had no lowering to LLVM."""

from __future__ import annotations

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from helion_mlir_backend._compiler.helion_transforms import legalize_for_llvm


def _kernel(fn: object, *blocks: int, static: bool) -> object:
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )


def column(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for t in hl.tile(idx.size(0)):
        out[t] = w[idx[t], 1]
    return out


def columns(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for c in hl.grid(w.size(1)):
        for t in hl.tile(idx.size(0)):
            out[c, t] = w[idx[t], c]
    return out


def row(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Contiguous, for comparison."""
    for t in hl.tile(idx.size(0)):
        out[t] = w[1, idx[t]]
    return out


def plane(w: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r in hl.grid(w.size(0)):
        for t in hl.tile(idx.size(0)):
            out[r, t] = w[r, idx[t], 2]
    return out


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_columns(dtype: torch.dtype, static: bool) -> None:
    w = torch.arange(1, 22).view(7, 3).to(dtype)
    # Whole tiles and a partial one, some positions outside.
    for lanes in (8, 11):
        idx = torch.arange(lanes) * 3 % 14 - 4
        inside = idx.clamp(0, 6)
        out = torch.zeros(lanes, dtype=dtype)
        assert torch.equal(_kernel(column, 4, static=static)(w, idx, out), w[inside, 1])
        out = torch.zeros(3, lanes, dtype=dtype)
        assert torch.equal(_kernel(columns, 4, static=static)(w, idx, out), w[inside].T)


def test_other_dims() -> None:
    w, idx = torch.arange(1.0, 85).view(3, 7, 4), torch.arange(11) * 3 % 14 - 4
    got = _kernel(plane, 4, static=True)(w, idx, torch.zeros(3, 11))
    assert torch.equal(got, w[:, idx.clamp(0, 6), 2])
    got = _kernel(row, 4, static=True)(w[0], idx % 4, torch.zeros(11))
    assert torch.equal(got, w[0, 1, idx % 4])


def test_far_columns() -> None:
    """Elements past 2**31, of a tensor of which only the pages read are touched."""
    w = torch.empty(600_000, 4096, dtype=torch.int8)
    idx = torch.tensor([599_999, 0, 599_998, 530_000, 524_288], dtype=torch.int32)
    w[idx, 1] = torch.arange(1, 6, dtype=torch.int8)
    out = torch.zeros(5, dtype=torch.int8)
    got = _kernel(column, 4, static=True)(w, idx, out)
    assert got.tolist() == [1, 2, 3, 4, 5]


# --- the transform ----------------------------------------------------------------------------


def _legalize(layout: str, offset: str = "%c0", positions: str = "index") -> str:
    memref = f"memref<5xf32{layout}>"
    source = f"""
func.func @f(%m: {memref}, %at: vector<4x{positions}>, %mask: vector<4xi1>,
             %other: vector<4xf32>, %i: index) -> vector<4xf32> {{
  %c0 = arith.constant 0 : index
  %v = vector.gather %m[{offset}] [%at], %mask, %other : {memref}, vector<4x{positions}>,
      vector<4xi1>, vector<4xf32> into vector<4xf32>
  return %v : vector<4xf32>
}}
"""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = legalize_for_llvm()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


@pytest.mark.parametrize("layout", ["3", "?"])
def test_strides_move_into_the_positions(layout: str) -> None:
    text = _legalize(f", strided<[{layout}], offset: ?>", "%i")
    assert text.count("vector.gather") == 1
    assert "memref<?xf32, strided<[1], offset: ?>>, vector<4xindex>" in text
    assert "arith.muli" in text


def test_the_stride_is_applied_to_wide_positions() -> None:
    text = _legalize(", strided<[4096]>", positions="i32")
    assert "arith.index_cast %arg1 : vector<4xi32> to vector<4xindex>" in text
    products = [line for line in text.splitlines() if "arith.muli" in line]
    assert products and all(
        line.endswith("index") or "xindex>" in line for line in products
    )


@pytest.mark.parametrize("layout", ["", ", strided<[1], offset: ?>"])
def test_contiguous_ones_stay(layout: str) -> None:
    assert "reinterpret_cast" not in _legalize(layout)
