"""Kernels named like the C functions that compiled code calls."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

_config = helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[8])
)


@_config
def exp(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t] = torch.exp(x[t])
    return out


@_config
def memcpy(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t] = x[t]
    return out


@_config
def free(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t] = torch.cumsum(x[t].view(-1, 1) * x[t], dim=1).sum(-1)
    return out


@pytest.mark.isolated
def test_kernels_named_like_c_functions() -> None:
    """Regression: ``exp`` of f64 called itself until the stack was full."""
    x = torch.linspace(-2.0, 2.0, 21, dtype=torch.float64)
    assert torch.allclose(exp(x), x.exp(), rtol=1e-14, atol=0.0)
    assert torch.equal(memcpy(x), x)
    whole = x[:16]
    wanted = [(v[:, None] * v).cumsum(1).sum(-1) for v in whole.split(8)]
    assert torch.allclose(free(whole), torch.cat(wanted))
