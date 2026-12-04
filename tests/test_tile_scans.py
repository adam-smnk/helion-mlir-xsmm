"""Scans of a tile: along any dim, over several rows, in both directions, for floats,
integers and booleans."""

from __future__ import annotations

import math

import helion
import helion.language as hl
import torch


def _kernel(fn: object) -> helion.Kernel:
    return helion.kernel(backend="mlir", static_shapes=True, config=helion.Config())(fn)


# Tiles of 16 rows, all of x: dim 0 is scanned as a dim that isn't the last one.
@_kernel
def numeric(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    sums, reverse_sums = torch.empty_like(x), torch.empty_like(x)
    maxima, minima = torch.empty_like(x), torch.empty_like(x)
    products = torch.empty_like(x)
    for t in hl.tile(x.size(0), block_size=16):
        v = x[t, :]
        sums[t, :] = torch.cumsum(v, dim=0)
        reverse_sums[t, :] = hl.associative_scan(torch.add, v, dim=1, reverse=True)
        products[t, :] = torch.cumprod(v, dim=1)
        maxima[t, :] = hl.associative_scan(torch.maximum, v, dim=0)
        minima[t, :] = hl.associative_scan(torch.minimum, v, dim=0, reverse=True)
    return sums, reverse_sums, products, maxima, minima


def numeric_reference(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (
        x.cumsum(0).to(x.dtype),
        x.flip(1).cumsum(1).flip(1).to(x.dtype),
        x.cumprod(1).to(x.dtype),
        x.cummax(0).values,
        x.flip(0).cummin(0).values.flip(0),
    )


@_kernel
def middle_dim(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0), block_size=16):
        out[t, :, :] = torch.cumsum(x[t, :, :], dim=1)
    return out


@_kernel
def any_before(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    along_rows, along_columns = torch.empty_like(x), torch.empty_like(x)
    for t in hl.tile(x.size(0), block_size=16):
        along_rows[t, :] = hl.associative_scan(torch.logical_or, x[t, :], dim=1)
        along_columns[t, :] = hl.associative_scan(
            torch.logical_or, x[t, :], dim=0, reverse=True
        )
    return along_rows, along_columns


def test_floats_over_rows_and_columns() -> None:
    """NaN wins in both directions; infinities of one sign stay."""
    torch.manual_seed(0)
    x = torch.rand(16, 16) + 0.5
    x[5, 3] = math.nan
    x[3, 4], x[9, 5] = math.inf, -math.inf
    for out, expected in zip(numeric(x), numeric_reference(x), strict=True):
        torch.testing.assert_close(out, expected, equal_nan=True, rtol=1e-5, atol=1e-5)


def test_integers_over_rows_and_columns() -> None:
    torch.manual_seed(0)
    x = torch.randint(-3, 4, (16, 16), dtype=torch.int32)
    for out, expected in zip(numeric(x), numeric_reference(x), strict=True):
        assert torch.equal(out, expected)


def test_middle_dim() -> None:
    torch.manual_seed(0)
    x = torch.rand(16, 4, 4)
    torch.testing.assert_close(middle_dim(x), x.cumsum(1), rtol=1e-6, atol=1e-6)


def test_booleans() -> None:
    torch.manual_seed(0)
    x = torch.rand(16, 16) > 0.9
    rows, columns = any_before(x)
    assert torch.equal(rows, x.long().cummax(1).values.bool())
    assert torch.equal(columns, x.long().flip(0).cummax(0).values.flip(0).bool())
