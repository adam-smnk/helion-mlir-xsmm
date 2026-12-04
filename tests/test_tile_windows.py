"""Windows of a tile's values: pads with negative amounts, which crop, and loops of
runtime bounds a static distance apart."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch
import torch.nn.functional as F

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError


def _kernel(fn: object, *block_sizes: int) -> helion.Kernel:
    config = helion.Config(block_sizes=list(block_sizes))
    return helion.kernel(fn, backend="mlir", config=config)


def _pad_row(v: torch.Tensor, amounts: tuple, value: float) -> torch.Tensor:
    return F.pad(v, amounts, value=value)


def _pad_rows(
    x: torch.Tensor, low: hl.constexpr, high: hl.constexpr, n: hl.constexpr
) -> torch.Tensor:
    m, w = x.shape
    hl.specialize(w)
    out = torch.empty((m, n), dtype=x.dtype)
    for tm in hl.tile(m):
        doubled = x[tm.begin, :] * 2.0
        out[tm.begin, :] = _pad_row(doubled, (low, high), 1.5)
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("w", "low", "high"), [(128, -3, -5), (61, -3, 0), (64, -2, 7), (64, 5, -1)]
)
def test_a_pad_with_negative_amounts_crops(
    dtype: torch.dtype, w: int, low: int, high: int
) -> None:
    """Unfixed, some shapes failed to lower: the copy into the padded buffer started
    at a negative offset."""
    x = torch.randn(4, w).to(dtype)
    args = (x, *map(hl.constexpr, (low, high, w + low + high)))
    kernel = _kernel(_pad_rows, 1)
    ir = str(generate_mlir(kernel, args))
    assert "low[-" not in ir
    assert "high[-" not in ir
    assert torch.equal(kernel(*args), F.pad(x * 2.0, (low, high), value=1.5))


def test_a_pad_without_negative_amounts_stays_a_pad() -> None:
    args = (torch.randn(4, 64), *map(hl.constexpr, (2, 3, 69)))
    ir = str(generate_mlir(_kernel(_pad_rows, 1), args))
    assert "low[2] high[3]" in ir


def _three_taps(v: torch.Tensor) -> torch.Tensor:
    v = F.pad(v, (1, 1))
    return sum(F.pad(v, (-k, k - 2)) * (k + 1.0) for k in range(3))


def _padded_taps(x: torch.Tensor) -> torch.Tensor:
    m, w = x.shape
    hl.specialize(w)
    out = torch.empty_like(x)
    for tm in hl.tile(m):
        out[tm.begin, :] = _three_taps(x[tm.begin, :])
    return out


@pytest.mark.parametrize("w", [16, 35, 128])
def test_shifted_crops_of_a_padded_row(w: int) -> None:
    """The row of a depthwise convolution with padding. Unfixed, wrong values without
    an error."""
    x = torch.randn(4, w)
    weight = torch.tensor([[[1.0, 2.0, 3.0]]])
    expected = F.conv1d(x[:, None], weight, padding=1)[:, 0]
    torch.testing.assert_close(_kernel(_padded_taps, 1)(x), expected, rtol=0, atol=1e-5)


def _crop_tile(v: torch.Tensor) -> torch.Tensor:
    return F.pad(v, (0, -1)).sum(-1)


def test_a_crop_of_a_partial_tile_is_refused() -> None:
    """The end of a partial tile is its padding: the crop would take that."""

    def kernel(x: torch.Tensor) -> torch.Tensor:
        m, w = x.shape
        out = torch.zeros((m,), dtype=x.dtype)
        for tm in hl.tile(m):
            total = hl.zeros([tm], dtype=x.dtype)
            for tw in hl.tile(w, block_size=16):
                total = total + _crop_tile(x[tm, tw])
            out[tm] = total
        return out

    x = torch.randn(4, 48)
    expected = x.view(4, 3, 16)[..., :-1].sum((1, 2))
    torch.testing.assert_close(_kernel(kernel, 1)(x), expected, rtol=0, atol=1e-5)
    with pytest.raises(UnsupportedOperationError, match="partial tile"):
        generate_mlir(_kernel(kernel, 1), (torch.randn(4, 40),))


def _crop_padded_tile(v: torch.Tensor) -> torch.Tensor:
    return F.pad(F.pad(v, (0, 2)), (0, -3)).sum(-1)


def test_a_crop_of_a_size_computed_from_a_partial_tile_is_refused() -> None:
    def kernel(x: torch.Tensor) -> torch.Tensor:
        m, w = x.shape
        out = torch.zeros((m,), dtype=x.dtype)
        for tm in hl.tile(m):
            total = hl.zeros([tm], dtype=x.dtype)
            for tw in hl.tile(w, block_size=16):
                total = total + _crop_padded_tile(x[tm, tw])
            out[tm] = total
        return out

    x = torch.randn(4, 48)
    expected = x.view(4, 3, 16)[..., :-1].sum((1, 2))
    torch.testing.assert_close(_kernel(kernel, 1)(x), expected, rtol=0, atol=1e-5)
    with pytest.raises(UnsupportedOperationError, match="partial tile"):
        generate_mlir(_kernel(kernel, 1), (torch.randn(4, 40),))


def _crop_two_dims(v: torch.Tensor) -> torch.Tensor:
    return F.pad(v.reshape(8, 6), (-1, 2, -3, -1), value=0.5).reshape(28)


def test_a_crop_of_two_dims() -> None:
    """Amounts start from the last dim."""

    def kernel(x: torch.Tensor) -> torch.Tensor:
        m, w = x.shape
        hl.specialize(w)
        out = torch.empty((m, 28), dtype=x.dtype)
        for tm in hl.tile(m):
            out[tm.begin, :] = _crop_two_dims(x[tm.begin, :])
        return out

    x = torch.randn(3, 48)
    expected = F.pad(x.view(3, 8, 6), (-1, 2, -3, -1), value=0.5).reshape(3, 28)
    assert torch.equal(_kernel(kernel, 1)(x), expected)


def test_a_crop_of_a_runtime_size_is_refused() -> None:
    """Whether it leaves anything isn't known. Torch's tracing already raises."""

    def kernel(x: torch.Tensor) -> torch.Tensor:
        m, w = x.shape
        out = torch.zeros((m,), dtype=x.dtype)
        for tm in hl.tile(m):
            out[tm] = _crop_tile(x[tm, :])
        return out

    dynamic = helion.kernel(
        kernel,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(block_sizes=[1]),
    )
    with pytest.raises(helion.exc.Base):
        generate_mlir(dynamic, (torch.randn(4, 48),))


def _crop_all(v: torch.Tensor) -> torch.Tensor:
    return F.pad(v, (-20, 4))


def test_a_crop_that_leaves_nothing_is_refused() -> None:
    """By torch's tracing or by the lowering."""

    def kernel(x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((x.size(0),), dtype=x.dtype)
        for tm in hl.tile(x.size(0)):
            out[tm] = _crop_all(x[tm, :]).sum(-1)
        return out

    with pytest.raises(helion.exc.Base):
        generate_mlir(_kernel(kernel, 1), (torch.randn(4, 16),))


def _every_other(v: torch.Tensor) -> torch.Tensor:
    return F.pad(v.reshape(32, 2), (0, -1)).reshape(32)


def test_a_crop_of_an_inner_dim_selects_a_stride() -> None:
    def kernel(x: torch.Tensor) -> torch.Tensor:
        m, w = x.shape
        hl.specialize(w)
        out = torch.empty((m, 32), dtype=x.dtype)
        for tm in hl.tile(m):
            out[tm.begin, :] = _every_other(x[tm.begin, :])
        return out

    x = torch.randn(4, 64)
    assert torch.equal(_kernel(kernel, 1)(x), x[:, ::2])


def _window_sums(
    x: torch.Tensor, width: hl.constexpr, tile: hl.constexpr, positions: hl.constexpr
) -> torch.Tensor:
    """Sums of ``width`` elements from each multiple of 3."""
    m, w = x.shape
    hl.specialize(w)
    out = torch.empty((m, positions), dtype=x.dtype)
    for tm, tp in hl.tile([m, positions], block_size=[1, 1]):
        total = hl.zeros([tm], dtype=x.dtype)
        for tw in hl.tile(tp.begin * 3, tp.begin * 3 + width, block_size=tile):
            total = total + x[tm, tw].sum(-1)
        out[tm, tp.begin] = total
    return out


@pytest.mark.parametrize(
    ("width", "tile", "full"), [(16, 16, True), (32, 16, True), (20, 16, False)]
)
def test_a_loop_of_static_width_has_full_tiles(
    width: int, tile: int, full: bool
) -> None:
    """From a begin that is no multiple of the tile. Unfixed, every tile was padded,
    as the last one of a width that is no multiple of the tile still is."""
    x = torch.randn(3, 3 * 7 + width)
    args = (x, *map(hl.constexpr, (width, tile, 8)))
    kernel = helion.kernel(_window_sums, backend="mlir", config=helion.Config())
    assert ("tensor.pad" not in str(generate_mlir(kernel, args))) is full
    expected = x.unfold(1, width, 3)[:, :8].sum(-1)
    torch.testing.assert_close(kernel(*args), expected, rtol=1e-5, atol=1e-5)
