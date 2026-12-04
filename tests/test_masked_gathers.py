"""``hl.load(w, [idx[t]], extra_mask=m)``: lanes whose mask is false, or past a partial
tile's end, may hold any position, e.g. a sentinel far outside of ``w``. Nothing is read
there (regression: segmentation faults, so the kernels run in processes of their own)."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

LANES = 20
"""Not a multiple of the block size."""

SENTINELS = [
    (10**12, torch.int64),
    (-(10**12), torch.int64),
    (2**31 - 1, torch.int32),
    (-(2**31), torch.int32),
]


def _kernel(fn: object, *blocks: int, static: bool) -> object:
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )


def _check(
    fn: object,
    blocks: tuple[int, ...],
    w: torch.Tensor,
    idx: torch.Tensor,
    mask: torch.Tensor,
    expected: torch.Tensor,
    lanes: torch.Tensor,
    static: bool,
) -> None:
    """``lanes``: which positions of ``idx`` aren't replaced by a sentinel."""
    kernel = _kernel(fn, *blocks, static=static)
    for value, dtype in SENTINELS:
        at = torch.where(lanes, idx, value).to(dtype)
        assert torch.equal(kernel(w, at, mask, torch.full_like(expected, -1)), expected)


def by_mask(w, idx, mask, out):
    for t in hl.tile(idx.size(0)):
        out[t] = hl.load(w, [idx[t]], extra_mask=mask[t])
    return out


def by_bounds(w, idx, mask, out):
    """The usual guard against sentinels."""
    for t in hl.tile(idx.size(0)):
        at = idx[t]
        out[t] = hl.load(w, [at], extra_mask=(at >= 0) & (at < w.size(0)))
    return out


@pytest.mark.isolated
def test_elements() -> None:
    w, idx = torch.arange(1.0, 6), torch.arange(LANES) % 5
    mask = torch.arange(LANES) % 3 != 0
    expected = torch.where(mask, w[idx], 0.0)
    _check(by_mask, (8,), w, idx, mask, expected, mask, static=True)
    _check(by_bounds, (8,), w, idx, mask, expected, mask, static=False)


def rows(w, idx, mask, out):
    for t in hl.tile(idx.size(0)):
        out[t, :] = hl.load(w, [idx[t], slice(None)], extra_mask=mask[t][:, None])
    return out


def parts_of_rows(w, idx, mask, out):
    """The mask, true in the padding, varies over the row."""
    for t, c in hl.tile(out.shape):
        out[t, c] = hl.load(w, [idx[t], c], extra_mask=~(mask[t, c] == 0))
    return out


@pytest.mark.isolated
def test_rows() -> None:
    w, idx = torch.arange(1.0, 31).view(5, 6), torch.arange(LANES) % 5
    mask = torch.arange(LANES) % 3 != 0
    expected = torch.where(mask[:, None], w[idx], 0.0)
    _check(rows, (8,), w, idx, mask, expected, mask, static=False)
    part = (torch.arange(LANES * 6).view(LANES, 6) % 4 != 0) & mask[:, None]
    expected = torch.where(part, w[idx], 0.0)
    _check(parts_of_rows, (8, 4), w, idx, part, expected, mask, static=True)


def columns(w, idx, mask, out):
    for r, t in hl.tile(out.shape):
        out[r, t] = hl.load(w, [r, idx[t]], extra_mask=~(mask[r, t] == 0))
    return out


def of_2d_index(w, idx, mask, out):
    for a, b in hl.tile(idx.shape):
        out[a, b] = hl.load(w, [idx[a, b]], extra_mask=mask[b])
    return out


@pytest.mark.isolated
def test_masks_over_other_dims() -> None:
    idx = torch.arange(LANES) % 5
    w = torch.arange(1.0, 16).view(3, 5)
    lanes = torch.arange(LANES) % 3 != 0
    part = (torch.arange(3 * LANES).view(3, LANES) % 5 != 0) & lanes
    expected = torch.where(part, w[:, idx], 0.0)
    _check(columns, (2, 8), w, idx, part, expected, lanes, static=True)
    two = torch.arange(35).view(5, 7) % 5
    expected = torch.where(lanes[:7], w[0][two], 0.0)
    mask = lanes[:7]
    active = mask.expand(5, 7)
    _check(of_2d_index, (3, 4), w[0], two, mask, expected, active, static=False)


@pytest.mark.isolated
def test_empty_tensor() -> None:
    """Every lane is masked off: not even position 0 exists."""
    idx, mask = torch.arange(LANES), torch.zeros(LANES, dtype=torch.bool)
    for static in (True, False):
        expected = torch.zeros(LANES)
        _check(by_mask, (8,), torch.empty(0), idx, mask, expected, mask, static=static)
    expected = torch.zeros(LANES, 6)
    _check(rows, (8,), torch.empty(0, 6), idx, mask, expected, mask, static=False)


def far_below(w, idx, mask, out):
    """Past the end of the last tile, the index is computed from 0."""
    for t in hl.tile(idx.size(0)):
        out[t] = w[idx[t] - 10**12]
    return out


@pytest.mark.isolated
def test_computed_index_in_a_partial_tile() -> None:
    w, idx = torch.arange(1.0, 6), torch.arange(LANES) % 5
    for static in (True, False):
        out = torch.full((LANES,), -1.0)
        got = _kernel(far_below, 8, static=static)(w, idx + 10**12, idx, out)
        assert torch.equal(got, w[idx])


def from_bases(w, idx, base, out):
    """Past the end of the last tile, the index is ``base[g]``."""
    for t, g in hl.tile(out.shape):
        out[t, g] = w[idx[t][:, None] + base[g][None, :]]
    return out


def from_one_base(w, idx, base, out):
    for g in hl.grid(base.size(0)):
        for t in hl.tile(idx.size(0)):
            out[t, g] = w[idx[t] + base[g]]
    return out


@pytest.mark.isolated
def test_index_with_a_broadcast_base_in_a_partial_tile() -> None:
    w, at = torch.arange(1.0, 6), torch.arange(LANES) % 5
    for far in (10**12, -(10**12)):
        bases = torch.full((3,), far)
        for fn, blocks in ((from_bases, (8, 2)), (from_one_base, (8,))):
            for static in (True, False):
                out = torch.full((LANES, 3), -1.0)
                got = _kernel(fn, *blocks, static=static)(w, at - far, bases, out)
                assert torch.equal(got, w[at][:, None].expand(LANES, 3))


def one_position(x, at, element, row):
    for r in hl.grid(at.size(0)):
        position = at[r]
        element[r] = torch.where(position == -100, 0.0, x[r, position])
        for t in hl.tile(x.size(1)):
            row[r, t] = x[position, t]


@pytest.mark.isolated
def test_positions_without_dims_are_clamped() -> None:
    """Also one whose value the kernel doesn't take, as of an ignored label."""
    far = 10**12
    x, at = torch.randn(6, 13), torch.tensor([3, -100, 5, 13, far, -far])
    element = torch.where(at == -100, 0, x[torch.arange(6), at.clamp(0, 12)])
    row = x[at.clamp(0, 5)]
    for static in (True, False):
        outs = torch.empty(6), torch.empty(6, 13)
        _kernel(one_position, 8, static=static)(x, at, *outs)
        assert torch.equal(outs[0], element)
        assert torch.equal(outs[1], row)
