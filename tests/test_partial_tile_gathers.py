"""Values gathered by an index tile (``w[idx[t]]``) in a loop's partial last tile: 0 past
its end, as every load, so that what Helion doesn't mask ignores them. The other forms
of index are in ``test_partial_tile_lanes_grid.py``."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

from helion_mlir_backend import generate_mlir

LANES = 20
"""Not a multiple of the block size."""


def _kernel(*blocks: int) -> object:
    return helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=list(blocks)),
    )


def _inputs(*shape: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Row 0 is what the index's padding selects; no index does."""
    w = torch.randint(2, 90, shape).float()
    w[0] = 1000.0
    return w, torch.randint(1, shape[0], (LANES,))


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def total(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty(1, dtype=w.dtype)
    for g in hl.grid(1):
        acc = hl.zeros([], dtype=w.dtype)
        for t in hl.tile(idx.size(0)):
            acc = acc + torch.sum(w[idx[t]])
        out[g] = acc
    return out


@_kernel(8, 8, 8)
def gathered_k(x: torch.Tensor, w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """The contracted dim is the partial one."""
    out = torch.empty(x.size(0), w.size(1), dtype=w.dtype)
    for r, c in hl.tile(out.shape):
        acc = hl.zeros([r, c], dtype=w.dtype)
        for t in hl.tile(idx.size(0)):
            acc = acc + x[r, t] @ w[idx[t], c]
        out[r, c] = acc
    return out


def test_product_of_gathered_rows() -> None:
    """The other operand's padding is 0, which hides 1000 but not an infinity."""
    w, idx = _inputs(50, 16)
    w[0] = torch.inf
    x = torch.randint(1, 5, (8, LANES)).float()
    assert torch.equal(gathered_k(x, w, idx), x @ w[idx])


@_kernel(8, 8)
def total_of_2d_index(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.empty(1, dtype=w.dtype)
    for g in hl.grid(1):
        acc = hl.zeros([], dtype=w.dtype)
        for r, c in hl.tile(idx.shape):
            acc = acc + torch.sum(torch.sum(w[idx[r, c]], dim=1))
        out[g] = acc
    return out


def test_sum_of_elements_at_a_2d_index() -> None:
    """Both dims of the index tile are partial."""
    w, _ = _inputs(50)
    idx = torch.randint(1, 50, (11, 13))
    assert torch.equal(total_of_2d_index(w, idx), w[idx].sum().view(1))


def test_whole_tiles_are_not_masked() -> None:
    w, idx = _inputs(50)
    kernel = _kernel(8)(total)
    partial = str(generate_mlir(kernel, [w, idx]))
    whole = str(generate_mlir(_kernel(8)(total), [w, idx[:16]]))
    assert "linalg.index" in partial
    assert "linalg.index" not in whole
