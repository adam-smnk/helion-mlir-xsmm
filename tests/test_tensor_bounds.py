"""Loops over ranges read from a tensor, ``hl.tile(starts[r], starts[r + 1])``: an empty
range does nothing, and one that leaves a tensor accesses nothing outside it."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING
from unittest import mock

import helion
import helion.language as hl
import pytest
import torch

from tests.harness import assert_as_reference
from tests.harness import assert_untouched
from tests.harness import guarded

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError
from helion_mlir_backend._compiler.targets import CpuTarget

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def kernel(*blocks: int, static: bool = True) -> Callable[[object], helion.Kernel]:
    return helion.kernel(
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )


@kernel(8)
def add_one(q: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r in hl.grid(q.size(0) - 1):
        for t in hl.tile(q[r], q[r + 1]):
            out[t] = x[t] + 1
    return out


@kernel(8)
def range_sums(q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(q.size(0) - 1, dtype=x.dtype)
    for r in hl.grid(q.size(0) - 1):
        total = hl.zeros([], dtype=x.dtype)
        for t in hl.tile(q[r], q[r + 1]):
            total = total + x[t].sum()
        out[r] = total
    return out


@kernel(8)
def clamped_sums(q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(q.size(0) - 1, dtype=x.dtype)
    for r in hl.grid(q.size(0) - 1):
        total = hl.zeros([], dtype=x.dtype)
        begin = torch.clamp(q[r], min=0)
        end = torch.clamp(q[r + 1], max=x.size(0))
        for t in hl.tile(begin, end):
            total = total + x[t].sum()
        out[r] = total
    return out


@kernel()
def prefix_sums(n: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(n.size(0), dtype=x.dtype)
    for r in hl.grid(n.size(0)):
        total = hl.zeros([], dtype=x.dtype)
        for i in hl.grid(n[r]):
            total = total + x[i]
        out[r] = total
    return out


@kernel(8)
def masked_copy(
    q: torch.Tensor, x: torch.Tensor, out: torch.Tensor, limit: hl.constexpr
) -> torch.Tensor:
    for r in hl.grid(q.size(0) - 1):
        for t in hl.tile(q[r], q[r + 1]):
            inside = t.index < limit
            hl.store(out, [t], hl.load(x, [t], extra_mask=inside), extra_mask=inside)
    return out


@kernel(8)
def tile_positions(q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Scalars computed from the range's tiles."""
    out = torch.zeros(q.size(0) - 1, dtype=x.dtype)
    for r in hl.grid(q.size(0) - 1):
        total = hl.zeros([], dtype=x.dtype)
        for t in hl.tile(q[r], q[r + 1]):
            total = total + x[t.begin] + 2 * x[t.begin + 1]
        out[r] = total
    return out


@kernel(8, 4)
def nested(q: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r in hl.grid(q.size(0) - 1):
        for t in hl.tile(q[r], q[r + 1]):
            for u in hl.tile(t.begin, t.end):
                out[u] = x[u] * 2
    return out


def offsets(*values: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype)


def ranges(q: torch.Tensor) -> list[tuple[int, int]]:
    return list(pairwise(q.tolist()))


# --- ranges in the tensor ----------------------------------------------------------------

RAGGED = (0, 3, 3, 19, 35, 36, 40)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_ragged_ranges(dtype: torch.dtype) -> None:
    q, x = offsets(*RAGGED, dtype=dtype), torch.randn(40)
    out = add_one(q, x, torch.zeros(40))
    assert torch.equal(out, x + 1)
    sums = torch.stack([x[a:b].sum() for a, b in ranges(q)])
    torch.testing.assert_close(range_sums(q, x), sums)


def test_empty_and_reversed_ranges_do_nothing() -> None:
    q, x = offsets(7, 7, 2, 2, 0), torch.randn(40)
    out = torch.full((40,), 5.0)
    add_one(q, x, out)
    assert (out == 5.0).all()
    assert torch.equal(range_sums(q, x), torch.zeros(4))


def test_ranges_outside_do_nothing_if_empty() -> None:
    """Wherever they are."""
    for q in (offsets(100, 100), offsets(-5, -5), offsets(100, 50)):
        assert torch.equal(range_sums(q, torch.randn(40)), torch.zeros(1))


def test_scalar_grid() -> None:
    n, x = offsets(0, 1, 40, 17, -3), torch.randn(40)
    expected = torch.stack([x[: max(int(k), 0)].sum() for k in n])
    torch.testing.assert_close(prefix_sums(n, x), expected)


def test_scalars_of_the_ranges_tiles() -> None:
    q, x = offsets(0, 3, 3, 19, 39), torch.randn(40)
    expected = [
        sum((x[b] + 2 * x[b + 1] for b in range(a, e, 8)), torch.zeros(()))
        for a, e in ranges(q)
    ]
    torch.testing.assert_close(tile_positions(q, x), torch.stack(expected))


def test_nested_loop_over_a_tile() -> None:
    q, x = offsets(*RAGGED), torch.randn(40)
    assert torch.equal(nested(q, x, torch.zeros(40)), x * 2)


def test_many_rows_in_parallel() -> None:
    q = torch.randint(0, 5000, (2001,)).sort().values
    x = torch.randint(-9, 9, (5000,)).float()
    assert "scf.forall" in str(generate_mlir(range_sums, [q, x]))
    expected = torch.stack([x[a:b].sum() for a, b in ranges(q)])
    assert torch.equal(range_sums(q, x), expected)


def test_runtime_shapes() -> None:
    dynamic = kernel(8, static=False)(range_sums.fn)
    for size, q in (
        (40, offsets(*RAGGED)),
        (19, offsets(0, 3, 19)),
        (70, offsets(5, 70)),
    ):
        x = torch.randn(size)
        expected = torch.stack([x[a:b].sum() for a, b in ranges(q)])
        torch.testing.assert_close(dynamic(q, x), expected)
        q[-1] = size + 1
        torch.testing.assert_close(dynamic(q, x), expected)


@kernel(8, static=False)
def gathered_sums(q: torch.Tensor, idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(q.size(0) - 1, dtype=x.dtype)
    for r in hl.grid(q.size(0) - 1):
        total = hl.zeros([], dtype=x.dtype)
        for t in hl.tile(q[r], q[r + 1]):
            total = total + x[idx[t]].sum()
        out[r] = total
    return out


def test_runtime_shapes_of_gathered_values() -> None:
    """The sum of a gather from a tensor of runtime size."""
    for size, q in ((40, offsets(*RAGGED)), (7, offsets(0, 3, 19))):
        x = torch.randint(1, 9, (size,)).float()
        idx = torch.randint(-3, size + 3, (int(q[-1]),))
        inside = idx.clamp(0, size - 1)
        expected = torch.stack([x[inside[a:b]].sum() for a, b in ranges(q)])
        assert torch.equal(gathered_sums(q, idx, x), expected)


# --- ranges that leave it -------------------------------------------------------------------


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize(
    "bounds",
    [(0, 41), (36, 60), (50, 60), (-3, 5)],
    ids=["by_one", "end", "all", "begin"],
)
def test_leaving_the_tensor(bounds: tuple[int, int], static: bool) -> None:
    """What lies in it is accessed, but nothing of a tile that begins before it."""
    q, x = offsets(*bounds), torch.arange(1.0, 41)
    assert_as_reference(kernel(8, static=static)(add_one.fn), q, x, torch.zeros(40))
    assert_as_reference(kernel(8, static=static)(range_sums.fn), q, x)


def test_leaving_the_tensor_on_both_sides() -> None:
    """In the reference mode, tiles before the tensor are Python's slices of it."""
    x, (out, base) = torch.ones(40), guarded(torch.zeros(40))
    add_one(offsets(-60, 60), x, out)
    assert out.tolist() == [0.0] * 4 + [2.0] * 36
    assert_untouched(base)


def test_scalars_that_leave_the_tensor() -> None:
    """Loads take the nearest element. The reference mode has Python integers here."""
    x = torch.randint(1, 9, (40,)).float()
    sums = prefix_sums(offsets(3, 42), guarded(x)[0])
    assert sums.tolist() == [x[:3].sum(), x.sum() + 2 * x[39]]
    (total,) = tile_positions(offsets(39, 40), guarded(x)[0])
    assert total == 3 * x[39]


@kernel(4)
def first_of_tiles(q: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r in hl.grid(q.size(0) - 1):
        total = hl.zeros([], dtype=x.dtype)
        for t in hl.tile(q[r], q[r + 1]):
            total = total + x[t.begin]
        out[r] = total
    return out


@kernel()
def copies(q: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r in hl.grid(q.size(0) - 1):
        for i in hl.grid(q[r], q[r + 1]):
            out[i] = x[r]
    return out


def test_positions_before_the_tensor_dont_count_from_the_end() -> None:
    x, total = torch.arange(40.0) + 1, torch.zeros(1)
    first_of_tiles(offsets(-8, 5), x, total)
    assert total == 1 + 1 + 1 + 5  # From -8, -4, 0 and 4.
    out, base = guarded(torch.zeros(40))
    copies(offsets(-3, 2), torch.ones(1), out)
    assert torch.equal(out, (torch.arange(40) < 2).float())
    assert_untouched(base)


def test_clamped_ranges() -> None:
    """As a kernel that expects such ranges has them."""
    q, x = offsets(-7, 12, 12, 99), torch.randn(40)
    expected = torch.stack([x[:12].sum(), x[12:12].sum(), x[12:].sum()])
    torch.testing.assert_close(clamped_sums(q, x), expected)


def test_masked_elements_may_lie_outside() -> None:
    q, x = offsets(0, 30, 57), torch.randn(40)
    for limit in (40, 41):
        out, base = guarded(torch.zeros(40))
        masked_copy(q, guarded(x)[0], out, hl.constexpr(limit))
        assert torch.equal(out, x)
        assert_untouched(base)


# --- positions shifted before the range ---------------------------------------------------


@kernel(16, 8)
def causal_window(
    q: torch.Tensor, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A causal convolution of each range over its own rows (vLLM's
    causal_conv1d_fwd_cpu): ``t.index`` plus a negative constant, masked at the
    range's start, is one position per lane, also in a tile that begins at 0."""
    for r, d in hl.tile([q.size(0) - 1, x.size(1)], block_size=[1, None]):
        start = q[r.begin]
        for t in hl.tile(start, q[r.begin + 1]):
            acc = hl.zeros([t, d], dtype=x.dtype)
            for k in hl.static_range(4):
                at = t.index + (k - 3)
                inside = (at >= start)[:, None]
                acc = acc + w[d, k][None, :] * hl.load(x, [at, d], extra_mask=inside)
            out[t, d] = acc
    return out


@kernel(16, 8)
def shifted_stores(q: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r, d in hl.tile([q.size(0) - 1, x.size(1)], block_size=[1, None]):
        start = q[r.begin]
        for t in hl.tile(start, q[r.begin + 1]):
            at = t.index + (-2)
            hl.store(out, [at, d], x[t, d], extra_mask=(at >= start)[:, None])
    return out


@kernel(8, 16)
def shifted_back(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for t, d in hl.tile(x.shape):
        at = t.index + (-1)
        out[t, d] = hl.load(x, [at, d], extra_mask=(at >= 0)[:, None])
    return out


def causal_window_reference(
    q: torch.Tensor, x: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for a, b in ranges(q):
        for i in range(a, b):
            for k in range(4):
                if i + k - 3 >= a:
                    out[i] += w[:, k] * x[i + k - 3]
    return out


@pytest.mark.parametrize("bounds", [(0, 7), RAGGED], ids=["one", "ragged"])
def test_positions_shifted_before_the_range(bounds: tuple[int, ...]) -> None:
    """Regression: such a tile was taken as a window of x beginning before it,
    so nothing of it was read (vLLM's causal_conv1d_fwd_cpu, seqlen 7)."""
    q = offsets(*bounds)
    x = torch.randint(-4, 5, (bounds[-1], 32)).float()
    w = torch.randint(-4, 5, (32, 4)).float()
    expected = causal_window_reference(q, x, w)
    assert torch.equal(causal_window(q, x, w, torch.zeros_like(x)), expected)
    assert_as_reference(causal_window, q, x, w, torch.zeros_like(x))
    out = torch.zeros_like(x)
    for a, b in ranges(q):
        out[a : max(a, b - 2)] = x[a + 2 : b]
    assert torch.equal(shifted_stores(q, x, torch.zeros_like(x)), out)


def test_positions_shifted_before_the_tensor() -> None:
    """Without bounds from a tensor; these were refused."""
    x = torch.randn(21, 32)
    assert_as_reference(shifted_back, x, torch.zeros_like(x))


# --- kernels as serving engines run them ----------------------------------------------------


@kernel(8, 8)
def positions_and_lengths(
    idx: torch.Tensor,
    starts: torch.Tensor,
    computed: torch.Tensor,
    pos: torch.Tensor,
    lengths: torch.Tensor,
) -> None:
    """The position of every token of the step and each request's length; the length
    of unused rows is 0."""
    requests = idx.size(0)
    for r in hl.grid(requests):
        before = computed[idx[r]]
        lengths[r] = before + (starts[r + 1] - starts[r])
        for t in hl.tile(starts[r], starts[r + 1]):
            pos[t] = before + (t.index - starts[r])
    hl.barrier()
    for t in hl.tile(requests, lengths.size(0)):
        lengths[t] = 0


@kernel(8, 4)
def prefill_chunks(
    idx: torch.Tensor,
    starts: torch.Tensor,
    tokens: torch.Tensor,
    prefill: torch.Tensor,
    computed: torch.Tensor,
    input_ids: torch.Tensor,
    ahead: torch.Tensor,
) -> None:
    """The next prompt tokens of the requests still in their prompt, and a few more."""
    for r in hl.grid(idx.size(0)):
        slot = idx[r]
        begin = computed[slot]
        count = starts[r + 1] - starts[r]
        if begin < prefill[slot]:
            for t in hl.tile(0, count):
                input_ids[starts[r] + t.index] = tokens[slot, begin + t.index]
            for u in hl.tile(ahead.size(0)):
                at = begin + count + u.index
                ahead[u, slot] = hl.load(
                    tokens, [slot, at], extra_mask=at < prefill[slot]
                )


@kernel(8, 8)
def slot_mapping(
    idx: torch.Tensor,
    starts: torch.Tensor,
    pos: torch.Tensor,
    table: torch.Tensor,
    page: hl.constexpr,
    slots: torch.Tensor,
) -> None:
    """Where each token's keys and values go: its page from the request's block table.
    Requests without a slot and the tail get -1."""
    for r in hl.grid(idx.size(0)):
        row = idx[r]
        for t in hl.tile(starts[r], starts[r + 1]):
            at = pos[t]
            block = hl.load(table, [row, at // page], extra_mask=row >= 0)
            slots[t] = torch.where(row >= 0, block * page + at % page, -1)
    hl.barrier()
    for _ in hl.grid(1):
        for t in hl.tile(starts[idx.size(0)], slots.size(0)):
            slots[t] = -1


def batch(requests: int = 12, slots: int = 32) -> tuple[torch.Tensor, ...]:
    idx = torch.randperm(slots)[:requests]
    lengths = torch.randint(0, 20, (requests,), dtype=torch.int32)
    starts = torch.cat([offsets(0), lengths.cumsum(0).int()])
    computed = torch.randint(0, 40, (slots,), dtype=torch.int32)
    return idx, starts, computed


def test_positions_and_lengths() -> None:
    idx, starts, computed = batch()
    total = int(starts[-1])
    pos = torch.full((total + 9,), -7)
    lengths = torch.full((32,), -7, dtype=torch.int32)
    expected, expected_lengths = pos.clone(), torch.zeros_like(lengths)
    for r, (a, b) in enumerate(ranges(starts)):
        before = int(computed[idx[r]])
        expected[a:b] = torch.arange(before, before + b - a)
        expected_lengths[r] = before + b - a
    positions_and_lengths(idx, starts, computed, pos, lengths)
    assert torch.equal(pos, expected)
    assert torch.equal(lengths, expected_lengths)


def test_prefill_chunks() -> None:
    idx, starts, computed = batch()
    tokens = torch.randint(0, 1000, (32, 64), dtype=torch.int32)
    prefill = torch.randint(0, 64, (32,), dtype=torch.int32)
    input_ids = torch.full((int(starts[-1]),), -7, dtype=torch.int32)
    ahead = torch.full((5, 32), -7, dtype=torch.int32)
    expected, expected_ahead = input_ids.clone(), ahead.clone()
    for r, (a, b) in enumerate(ranges(starts)):
        slot = int(idx[r])
        begin = int(computed[slot])
        if begin < prefill[slot]:
            expected[a:b] = tokens[slot, begin : begin + b - a]
            for j in range(5):
                at = begin + b - a + j
                inside = at < prefill[slot]
                expected_ahead[j, slot] = tokens[slot, at] if inside else 0
    prefill_chunks(idx, starts, tokens, prefill, computed, input_ids, ahead)
    assert torch.equal(input_ids, expected)
    assert torch.equal(ahead, expected_ahead)


def test_slot_mapping() -> None:
    idx, starts, computed = batch()
    idx[4] = -1
    page, total = 8, int(starts[-1])
    table = torch.randint(0, 500, (32, 8), dtype=torch.int32)
    pos = torch.empty(total, dtype=torch.int64)
    slots = torch.full((total + 13,), -7)
    expected = torch.full_like(slots, -1)
    for r, (a, b) in enumerate(ranges(starts)):
        before = int(computed[idx[r]])
        pos[a:b] = torch.arange(before, before + b - a)
        if idx[r] >= 0:
            at = pos[a:b]
            expected[a:b] = table[idx[r], at // page].long() * page + at % page
    slot_mapping(idx, starts, pos, table, hl.constexpr(page), slots)
    assert torch.equal(slots, expected)


# --- refused ----------------------------------------------------------------------------------


def test_bounds_must_be_signed_integers() -> None:
    q = torch.tensor([0, 3], dtype=torch.uint32)
    with pytest.raises(UnsupportedOperationError, match="signed integers"):
        generate_mlir(range_sums, [q, torch.randn(40)])


def test_targets_without_bounds_from_tensors_refuse_them() -> None:
    """A target's ``bounds_from_tensors`` decides, not ``loops_over_lanes`` (lane-wise
    stores): the XPU takes such bounds and refuses those stores."""
    with (
        mock.patch.object(CpuTarget, "bounds_from_tensors", False),
        pytest.raises(UnsupportedOperationError, match="loop bound read from a tensor"),
    ):
        generate_mlir(range_sums, [offsets(0, 3), torch.randn(40)])


def test_bounds_do_not_need_loops_over_lanes() -> None:
    with mock.patch.object(CpuTarget, "loops_over_lanes", False):
        generate_mlir(range_sums, [offsets(0, 3), torch.randn(40)])
