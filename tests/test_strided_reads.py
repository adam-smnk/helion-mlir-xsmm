"""Reads of elements that lie a constant stride apart: one channel of interleaved
data."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch


@helion.kernel(backend="mlir", config=helion.Config(), static_shapes=True)
def _channel(x: torch.Tensor, channel: hl.constexpr, out: torch.Tensor) -> torch.Tensor:
    for tm, tn in hl.tile(out.size(), block_size=[4, 16]):
        out[tm, tn] = x[tm, tn, channel] * 0.5
    return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("stride", [2, 3, 8, 9])
def test_one_channel(stride: int, dtype: torch.dtype) -> None:
    x = torch.randn(7, 37, stride).to(dtype)
    for channel in (0, stride - 1):
        out = _channel(x, hl.constexpr(channel), torch.zeros(7, 37).to(dtype))
        assert torch.equal(out, x[..., channel] * 0.5)
