"""Values that don't depend on the block size, at partial tiles: running values that are
complete in all lanes, read where a loop's last tile is partial, and the combine functions of
``hl.reduce`` and ``hl.associative_scan``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import helion.language as hl
import pytest
import torch

import helion_mlir_backend  # noqa: F401

if TYPE_CHECKING:
    from collections.abc import Callable


def _kernel(fn: Callable, *blocks: int, static: bool = True) -> helion.Kernel:
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )


# --- running values -------------------------------------------------------------------


def second_loop(x: torch.Tensor) -> torch.Tensor:
    """Both loops have one block size. The sum has all lanes, also those past the second
    loop's partial tile."""
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        total = hl.zeros([t, block], dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            total = total + x[t, c]
        for d in hl.tile(n, block_size=block):
            out[t, d] = x[t, d] - total.sum(-1, keepdim=True)
    return out


def second_loop_of_its_own_size(x: torch.Tensor) -> torch.Tensor:
    n = x.size(1)
    block = hl.register_block_size(n)
    other = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        total = hl.zeros([t, block], dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            total = total + x[t, c]
        for d in hl.tile(n, block_size=other):
            out[t, d] = x[t, d] - total.sum(-1, keepdim=True)
    return out


def one_row(x: torch.Tensor) -> torch.Tensor:
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty_like(x)
    for r in hl.grid(x.size(0)):
        total = hl.zeros([block], dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            total = total + x[r, c]
        for d in hl.tile(n, block_size=block):
            out[r, d] = x[r, d] - total.sum(-1)
    return out


def own_loop(x: torch.Tensor) -> torch.Tensor:
    """The last iteration's store stays."""
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        total = hl.zeros([t, block], dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            total = total + x[t, c]
            out[t] = total.sum(-1)
    return out


def extremes(x: torch.Tensor) -> torch.Tensor:
    """No padding's 0 may win, in either direction."""
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        top = hl.full([t, block], float("-inf"), dtype=x.dtype)
        low = hl.full([t, block], float("inf"), dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            top = torch.maximum(top, -x[t, c])
            low = torch.minimum(low, x[t, c])
        for d in hl.tile(n, block_size=block):
            spread = low.amin(-1, keepdim=True) - 3 * top.amax(-1, keepdim=True)
            out[t, d] = x[t, d] + spread
    return out


def product(x: torch.Tensor) -> torch.Tensor:
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        scale = hl.full([t, block], 1.0, dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            scale = scale * (1.0 + x[t, c] / 64)
        for d in hl.tile(n, block_size=block):
            out[t, d] = x[t, d] * scale.prod(-1, keepdim=True)
    return out


def branch(x: torch.Tensor) -> torch.Tensor:
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        total = hl.zeros([t, block], dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            total = total + x[t, c]
        for d in hl.tile(n, block_size=block):
            value = x[t, d]
            if d.begin >= 0:
                value = value - total.sum(-1, keepdim=True)
            out[t, d] = value
    return out


def factor(x: torch.Tensor) -> torch.Tensor:
    """In a contraction, whose operands are masked too. The other operand is complete as
    well."""
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        total = hl.zeros([t, block], dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            total = total + x[t, c]
        ones = hl.full([block, 1], 1.0, dtype=x.dtype)
        for d in hl.tile(n, block_size=block):
            out[t, d] = x[t, d] - total @ ones
    return out


def changed(x: torch.Tensor) -> torch.Tensor:
    """Through a view and elementwise ops, which the second loop computes."""
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        total = hl.zeros([t, block], dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            total = total + x[t, c]
        for d in hl.tile(n, block_size=block):
            twice = (total * 2.0).unsqueeze(1).sum(-1)
            out[t, d] = x[t, d] - twice / 2.0
    return out


def two_passes(x: torch.Tensor) -> torch.Tensor:
    """A running value of elements less another one's reduction."""
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        total = hl.zeros([t, block], dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            total = total + x[t, c]
        squares = hl.zeros([t, block], dtype=x.dtype)
        for d in hl.tile(n, block_size=block):
            mean = total.sum(-1, keepdim=True) / n
            squares = squares + (x[t, d] - mean) * (x[t, d] - mean)
        out[t] = squares.sum(-1)
    return out


def third_loop(x: torch.Tensor) -> torch.Tensor:
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        top = hl.full([t, block], float("-inf"), dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            top = torch.maximum(top, x[t, c])
        total = hl.zeros([t, block], dtype=x.dtype)
        for d in hl.tile(n, block_size=block):
            total = total + torch.exp(x[t, d] - top.amax(-1, keepdim=True))
        for e in hl.tile(n, block_size=block):
            value = torch.exp(x[t, e] - top.amax(-1, keepdim=True))
            out[t, e] = value / total.sum(-1, keepdim=True)
    return out


def _centred(x: torch.Tensor) -> torch.Tensor:
    return x - x.sum(1, keepdim=True)


_READS: dict[Callable, Callable[[torch.Tensor], torch.Tensor]] = {
    second_loop: _centred,
    second_loop_of_its_own_size: _centred,
    one_row: _centred,
    own_loop: lambda x: x.sum(1),
    extremes: lambda x: x + x.amin(1, True) - 3 * (-x).amax(1, True),
    product: lambda x: x * (1 + x / 64).prod(1, True),
    branch: _centred,
    factor: _centred,
    changed: _centred,
    two_passes: lambda x: (x - x.mean(1, True)).pow(2).sum(1),
    third_loop: lambda x: x.softmax(1),
}


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("fn", _READS, ids=lambda fn: fn.__name__)
def test_reads_of_a_running_value(fn: Callable, static: bool) -> None:
    torch.manual_seed(0)
    blocks = {one_row: [8], second_loop_of_its_own_size: [8, 4, 4]}.get(fn, [8, 4])
    kernel = _kernel(fn, *blocks, static=static)
    # One partial tile after whole ones, whole ones only, a partial one only.
    for columns in (13, 16, 5):
        x = torch.rand(6, columns) + 1.0
        # The extremes are in lanes that the partial tile doesn't have.
        x[:, 6:7], x[:, 7:8] = 0.5, 3.0
        want = _READS[fn](x.double())
        assert (kernel(x) - want).abs().max() < 1e-5 * want.abs().max()


def nested(x: torch.Tensor) -> torch.Tensor:
    a, c = x.size(1), x.size(2)
    block_a = hl.register_block_size(a)
    block_c = hl.register_block_size(c)
    out = torch.empty([x.size(0), c], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        total = hl.zeros([t, block_a, block_c], dtype=x.dtype)
        for ta in hl.tile(a, block_size=block_a):
            for tc in hl.tile(c, block_size=block_c):
                total = total + x[t, ta, tc]
        for d in hl.tile(c, block_size=block_c):
            row = total.sum(-1).sum(-1)
            out[t, d] = x[t, 0, d] - row[:, None]
    return out


def nested_own_loops(x: torch.Tensor) -> torch.Tensor:
    """Read in the inner loop, where the tiles of both may be partial."""
    a, c = x.size(1), x.size(2)
    block_a = hl.register_block_size(a)
    block_c = hl.register_block_size(c)
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        top = hl.full([t, block_a], float("-inf"), dtype=x.dtype)
        for ta in hl.tile(a, block_size=block_a):
            for tc in hl.tile(c, block_size=block_c):
                top = torch.maximum(top, x[t, ta, tc].amax(-1))
                out[t] = top.amax(-1)
    return out


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize(
    ("fn", "reference"),
    [
        (nested, lambda x: x[:, 0] - x.sum((1, 2))[:, None]),
        (nested_own_loops, lambda x: x.amax((1, 2))),
    ],
    ids=["nested", "nested_own_loops"],
)
def test_reads_after_and_in_nested_loops(
    fn: Callable, reference: Callable, static: bool
) -> None:
    torch.manual_seed(0)
    kernel = _kernel(fn, 4, 8, 4, static=static)
    # The outer loop's last tile is partial, the inner one's, both, none.
    for shape in ((6, 7, 16), (6, 8, 13), (6, 7, 13), (6, 8, 16)):
        x = -torch.rand(*shape) - 1.0
        x[:, 3] += 0.5  # The maximum is in a lane that the partial tile doesn't have.
        want = reference(x.double())
        assert (kernel(x) - want).abs().max() < 1e-5 * want.abs().max()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int32], ids=str)
def test_reads_of_other_types(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    x = torch.randint(3, 6, (6, 13)).to(dtype)
    x[:, 6], x[:, 7] = 1, 9
    want = x + x.amin(1, True) - x.amax(1, True)
    assert torch.equal(_kernel(extremes_of_type, 8, 4)(x), want)


def extremes_of_type(x: torch.Tensor) -> torch.Tensor:
    n = x.size(1)
    block = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        top = hl.full([t, block], -100, dtype=x.dtype)
        low = hl.full([t, block], 100, dtype=x.dtype)
        for c in hl.tile(n, block_size=block):
            top = torch.maximum(top, x[t, c])
            low = torch.minimum(low, x[t, c])
        for d in hl.tile(n, block_size=block):
            low_row, top_row = low.amin(-1, keepdim=True), top.amax(-1, keepdim=True)
            out[t, d] = x[t, d] + low_row - top_row
    return out


# --- combine functions ----------------------------------------------------------------


def _minimum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.minimum(a, b)


def _multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # noqa: FURB118
    return a * b


def _logical_or(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.logical_or(a, b)


def _bitwise_or(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # noqa: FURB118
    return a | b


def reduce_product(x: torch.Tensor) -> torch.Tensor:
    hl.specialize(x.size(1))
    out = torch.empty([x.size(1)], dtype=x.dtype)
    for g in hl.grid(1):
        acc = hl.full([x.size(1)], 1.0, dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            acc = acc * hl.reduce(_multiply, x[t, :], dim=0)
        out[:] = acc + g
    return out


def reduce_min_with_identity(x: torch.Tensor) -> torch.Tensor:
    hl.specialize(x.size(1))
    out = torch.empty([x.size(1)], dtype=x.dtype)
    for g in hl.grid(1):
        acc = hl.full([x.size(1)], float("inf"), dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            tile = hl.reduce(_minimum, x[t, :], dim=0, other=float("inf"))
            acc = torch.minimum(acc, tile)
        out[:] = acc + g
    return out


def reduce_logical_or(x: torch.Tensor) -> torch.Tensor:
    """True in the padding: the comparison is of its 0."""
    hl.specialize(x.size(1))
    out = torch.empty([x.size(1)], dtype=x.dtype)
    for g in hl.grid(1):
        acc = hl.zeros([x.size(1)], dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            small = hl.reduce(_logical_or, x[t, :] < 1.1, dim=0)
            acc = torch.maximum(acc, small.to(x.dtype))
        out[:] = acc + g
    return out


def reduce_bitwise_or(x: torch.Tensor) -> torch.Tensor:
    hl.specialize(x.size(1))
    out = torch.empty([x.size(1)], dtype=x.dtype)
    for g in hl.grid(1):
        acc = hl.zeros([x.size(1)], dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            small = hl.reduce(_bitwise_or, x[t, :] < 1.1, dim=0)
            acc = torch.maximum(acc, small.to(x.dtype))
        out[:] = acc + g
    return out


def scan_min(x: torch.Tensor) -> torch.Tensor:
    """The smallest of a scan's elements is the tile's minimum."""
    hl.specialize(x.size(1))
    out = torch.empty([x.size(1)], dtype=x.dtype)
    for g in hl.grid(1):
        acc = hl.full([x.size(1)], float("inf"), dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            scan = hl.associative_scan(_minimum, x[t, :], dim=0)
            acc = torch.minimum(acc, scan.amin(0))
        out[:] = acc + g
    return out


def scan_min_reverse(x: torch.Tensor) -> torch.Tensor:
    """From the padding's end, if that isn't left out."""
    hl.specialize(x.size(1))
    out = torch.empty([x.size(1)], dtype=x.dtype)
    for g in hl.grid(1):
        acc = hl.full([x.size(1)], float("inf"), dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            scan = hl.associative_scan(_minimum, x[t, :], dim=0, reverse=True)
            acc = torch.minimum(acc, scan.amin(0))
        out[:] = acc + g
    return out


def _any_small(x: torch.Tensor) -> torch.Tensor:
    return (x < 1.1).any(0).to(x.dtype)


_COMBINED: dict[Callable, Callable[[torch.Tensor], torch.Tensor]] = {
    reduce_product: lambda x: x.prod(0),
    reduce_min_with_identity: lambda x: x.amin(0),
    reduce_logical_or: _any_small,
    reduce_bitwise_or: _any_small,
    scan_min: lambda x: x.amin(0),
    scan_min_reverse: lambda x: x.amin(0),
}


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("fn", _COMBINED, ids=lambda fn: fn.__name__)
def test_combine_functions_at_a_partial_tile(fn: Callable, static: bool) -> None:
    torch.manual_seed(0)
    kernel = _kernel(fn, 8, static=static)
    for rows in (13, 16, 5):
        x = torch.rand(rows, 6) + 1.0
        want = _COMBINED[fn](x.double())
        assert (kernel(x) - want).abs().max() < 1e-5 * want.abs().max().clamp(min=1)
