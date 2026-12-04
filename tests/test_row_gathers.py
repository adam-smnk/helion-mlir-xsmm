"""Gathers along an outer dim (``w[idx[t], :]``, an embedding): one slice per index,
where the target loops over lanes. Others stay one op over all elements."""

from __future__ import annotations

from unittest import mock

import helion
import helion.language as hl
import pytest
import torch

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.targets.cpu import CpuTarget


def _kernel(*blocks: int, static: bool = True) -> object:
    return helion.kernel(
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _index(lanes: int, rows: int) -> torch.Tensor:
    """Positions with both ends, some of them several times, and ones outside."""
    idx = torch.randint(0, rows, (lanes,))
    idx[:5] = torch.tensor([rows - 1, 0, -1, rows, -rows - 3])
    idx[-1] = idx[5 % lanes]
    return idx


def _rows(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """As in Helion's reference mode: a position outside loads the nearest row."""
    return w[idx.clamp(0, w.size(0) - 1)]


def embed(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty(idx.size(0), w.size(1), dtype=w.dtype)
    for t in hl.tile(idx.size(0)):
        out[t, :] = w[idx[t], :]
    return out


# One element, less than a register, no multiple of one, and rows long enough to be
# moved in parts, with a rest.
@pytest.mark.parametrize("width", [1, 5, 100, 1100])
@pytest.mark.parametrize("lanes", [16, 20])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rows(dtype: torch.dtype, lanes: int, width: int) -> None:
    w = torch.randn(30, width).to(dtype)
    idx = _index(lanes, 30)
    assert torch.equal(_kernel(8)(embed)(w, idx), _rows(w, idx))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int8])
def test_narrow_index(dtype: torch.dtype) -> None:
    w, idx = torch.randn(30, 9), _index(20, 30)
    assert torch.equal(_kernel(8)(embed)(w, idx.to(dtype)), _rows(w, idx))


def test_runtime_shapes() -> None:
    kernel = _kernel(8, static=False)(embed)
    for lanes, rows, width in ((20, 30, 9), (5, 40, 70), (16, 4, 9)):
        w, idx = torch.randn(rows, width), _index(lanes, rows)
        assert torch.equal(kernel(w, idx), _rows(w, idx))


@_kernel(8, 16)
def columns(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty(idx.size(0), w.size(1), dtype=w.dtype)
    for t, c in hl.tile(out.shape):
        out[t, c] = w[idx[t], c]
    return out


@pytest.mark.parametrize("width", [32, 41])
def test_part_of_the_row(width: int) -> None:
    w, idx = torch.randn(30, width), _index(20, 30)
    assert torch.equal(columns(w, idx), _rows(w, idx))


@_kernel(8, 16)
def column_sums(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """A reduction sees the padding of both dims."""
    out = torch.empty(idx.size(0), dtype=w.dtype)
    for t in hl.tile(idx.size(0)):
        acc = hl.zeros([t], dtype=w.dtype)
        for c in hl.tile(w.size(1)):
            acc = acc + torch.sum(w[idx[t], c], dim=1)
        out[t] = acc
    return out


def test_sum_of_part_of_the_row() -> None:
    w, idx = torch.randint(1, 9, (30, 41)).float(), _index(20, 30)
    assert torch.equal(column_sums(w, idx), _rows(w, idx).sum(1))


@_kernel(8)
def planes(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty(idx.size(0), w.size(1), w.size(2), dtype=w.dtype)
    for t in hl.tile(idx.size(0)):
        out[t, :, :] = w[idx[t], :, :]
    return out


@_kernel(8)
def middle(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty(w.size(0), idx.size(0), w.size(2), dtype=w.dtype)
    for t in hl.tile(idx.size(0)):
        out[:, t, :] = w[:, idx[t], :]
    return out


@_kernel(8)
def tokens(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """An index of two dims, one request at a time."""
    out = torch.empty(idx.size(0), idx.size(1), w.size(1), dtype=w.dtype)
    for r in hl.grid(idx.size(0)):
        for t in hl.tile(idx.size(1)):
            out[r, t, :] = w[idx[r, t], :]
    return out


@_kernel(8)
def per_request(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """A scalar dim outside of the gathered one."""
    out = torch.empty(idx.size(0), idx.size(1), w.size(2), dtype=w.dtype)
    for r in hl.grid(idx.size(0)):
        for t in hl.tile(idx.size(1)):
            out[r, t, :] = w[r, idx[r, t], :]
    return out


def test_other_dims() -> None:
    idx = _index(20, 30)
    w = torch.randn(30, 3, 7)
    assert torch.equal(planes(w, idx), _rows(w, idx))
    w = torch.randn(3, 30, 7)
    assert torch.equal(middle(w, idx), _rows(w.transpose(0, 1), idx).transpose(0, 1))
    two = torch.stack([idx, idx.flip(0), idx.roll(5)])
    assert torch.equal(tokens(w[0], two), _rows(w[0], two))
    expected = torch.stack([_rows(w[r], two[r]) for r in range(3)])
    assert torch.equal(per_request(w, two), expected)


@_kernel(8)
def masked(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty(idx.size(0), w.size(1), dtype=w.dtype)
    for t in hl.tile(idx.size(0)):
        out[t, :] = hl.load(w, [idx[t], slice(None)], extra_mask=(idx[t] > 4)[:, None])
    return out


def test_masked() -> None:
    w, idx = torch.randn(30, 9), _index(20, 30)
    loaded = (idx > 4) & (idx < 30)  # As in the reference mode, 0 outside.
    expected = torch.where(loaded[:, None], _rows(w, idx), 0.0)
    assert torch.equal(masked(w, idx), expected)


# --- the generated code -------------------------------------------------------------------

_HELPER = "aten_index_Tensor"


def _elements(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty(idx.size(0), dtype=w.dtype)
    for t in hl.tile(idx.size(0)):
        out[t] = w[0, idx[t]]
    return out


def test_only_rows_are_copied_one_by_one() -> None:
    args = [torch.randn(30, 40), torch.arange(16)]
    assert _HELPER not in str(generate_mlir(_kernel(8)(embed), args))
    assert _HELPER in str(generate_mlir(_kernel(8)(_elements), args))


def test_unchanged_on_other_targets() -> None:
    args = [torch.randn(30, 40), torch.arange(16)]
    with mock.patch.object(CpuTarget, "loops_over_lanes", False):
        assert _HELPER in str(generate_mlir(_kernel(8)(embed), args))
