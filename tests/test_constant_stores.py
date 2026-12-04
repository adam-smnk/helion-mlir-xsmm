"""Stores of a Python number: ``out[t] = 1.0``."""

from __future__ import annotations

import math

import helion
import helion.language as hl
import pytest
import torch


def _kernel(fn: object, *blocks: int, static: bool = True) -> helion.Kernel:
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )


def tiles(x: torch.Tensor, number: hl.constexpr) -> torch.Tensor:
    for t in hl.tile(x.size(0) - 1):
        x[t] = number
    return x


def elements(x: torch.Tensor, number: hl.constexpr) -> torch.Tensor:
    for r in hl.grid(x.size(0) - 1):
        x[r] = number
    return x


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize(
    ("number", "dtype"),
    [
        (2.5, torch.float32),
        (-math.inf, torch.float32),
        (0.1, torch.bfloat16),
        (0.1, torch.float64),
        (3, torch.float32),
        (2.5, torch.int32),
        (-2.5, torch.int8),
        (200, torch.uint8),
        (0.5, torch.bool),
        (True, torch.int32),
    ],
)
def test_numbers(number: float, dtype: torch.dtype, static: bool) -> None:
    """Converted as torch does."""
    expected = torch.zeros(13, dtype=dtype)
    expected[:12] = number
    for fn, blocks in ((tiles, [8]), (elements, [])):
        x = torch.zeros(13, dtype=dtype)
        got = _kernel(fn, *blocks, static=static)(x, hl.constexpr(number))
        assert torch.equal(got, expected), fn.__name__


def literals(
    x: torch.Tensor, idx: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Where a tensor says, masked, and at one position."""
    a = torch.zeros_like(x)
    b = torch.zeros_like(x)
    c = torch.zeros_like(x)
    for r in hl.grid(x.size(0)):
        for t in hl.tile(x.size(1)):
            a[r, idx[r, t]] = 1.5
            hl.store(b, [r, t], float("-inf"), extra_mask=mask[r, t])
        c[r, idx[r, 0]] = float("inf")
    return a, b, c


def test_other_stores() -> None:
    """Positions outside are skipped, as of a loaded value."""
    idx = torch.tensor([[2, 9, -1, 0, 4], [3, 3, 5, 1, 8]])
    mask = torch.arange(10).view(2, 5) % 3 == 0
    a, b, c = _kernel(literals, 4)(torch.zeros(2, 5), idx, mask)
    assert a.tolist() == [[1.5, 0, 1.5, 0, 1.5], [0, 1.5, 0, 1.5, 0]]
    assert torch.equal(b, torch.where(mask, -math.inf, 0.0))
    expected = torch.zeros(2, 5)
    expected[0, 2] = expected[1, 3] = math.inf
    assert torch.equal(c, expected)
