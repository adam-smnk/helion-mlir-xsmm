"""Nested tile loops of one block size: refused, as a block size is one symbol.

Regressions: both tiles indexed with the inner loop's position, so results were
silently wrong even with whole tiles, and with partial ones the sizes didn't match
(once a heap corruption). A tile loop over an enclosing tile of its own block size
hung the compiler (a cycle in ``enclosing_tiles``)."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

import helion_mlir_backend  # noqa: F401
from helion_mlir_backend._compiler.mlir.support.errors import UnsupportedOperationError


def one_symbol(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    b = hl.register_block_size(n)
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m, block_size=b):
        low = hl.full([tm], float("inf"), dtype=torch.float32)
        for tn in hl.tile(n, block_size=b):
            low = torch.minimum(low, x[tm, tn].amin(-1))
        out[tm] = low
    return out


def two_symbols(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    bm = hl.register_block_size(m)
    bn = hl.register_block_size(n)
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m, block_size=bm):
        low = hl.full([tm], float("inf"), dtype=torch.float32)
        for tn in hl.tile(n, block_size=bn):
            low = torch.minimum(low, x[tm, tn].amin(-1))
        out[tm] = low
    return out


def sub_tiles(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    outer = hl.register_block_size(n)
    inner = hl.register_block_size(outer)
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m):
        low = hl.full([tm, inner], float("inf"), dtype=torch.float32)
        for to in hl.tile(n, block_size=outer):
            for ti in hl.tile(to.begin, to.end, block_size=inner):
                low = torch.minimum(low, x[tm, ti])
        out[tm] = low.amin(-1)
    return out


def _kernel(fn: object, *blocks: int) -> helion.Kernel:
    return helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=list(blocks)),
    )(fn)


@pytest.mark.parametrize("shape", [(128, 256), (128, 252), (100, 256), (20, 60)])
def test_one_symbol_is_refused(shape: tuple[int, int]) -> None:
    x = torch.randn(*shape).abs() + 1.0
    with pytest.raises(UnsupportedOperationError, match="of one block size"):
        _kernel(one_symbol, 64)(x)


@pytest.mark.parametrize("shape", [(128, 256), (128, 252), (100, 256), (20, 60)])
def test_two_symbols_are_right(shape: tuple[int, int]) -> None:
    torch.manual_seed(0)
    x = torch.randn(*shape).abs() + 1.0
    got = _kernel(two_symbols, 64, 64)(x).double()
    assert (got - x.double().amin(-1)).abs().max() < 1e-5


@pytest.mark.isolated(timeout=120)
def test_sub_tiles_of_one_block_size_are_refused() -> None:
    x = torch.randn(16, 60).abs() + 1.0
    with pytest.raises(UnsupportedOperationError, match="of one block size"):
        _kernel(sub_tiles, 32, 8, 8)(x)


def root_grid_of_one_symbol(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    b = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tm, tn in hl.tile([m, n], block_size=[b, b]):
        out[tm, tn] = x[tm, tn] * 2.0
    return out


@pytest.mark.isolated(timeout=120)
@pytest.mark.parametrize("shape", [(32, 64), (20, 60)], ids=["32x64", "20x60"])
def test_root_grid_of_one_block_size_refused(shape: tuple[int, int]) -> None:
    """The form with one ``hl.tile``: a heap corruption at 32x64 and a ``KeyError`` at
    20x60 without the refusal."""
    kernel = helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[16]),
    )
    with pytest.raises(UnsupportedOperationError, match="nested tile loops"):
        kernel(root_grid_of_one_symbol)(torch.rand(*shape))


def root_grid_of_two_symbols(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    bm = hl.register_block_size(m)
    bn = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tm, tn in hl.tile([m, n], block_size=[bm, bn]):
        out[tm, tn] = x[tm, tn] * 2.0
    return out


def test_root_grid_of_two_block_sizes_of_one_value() -> None:
    x = torch.rand(32, 64)
    kernel = helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[16, 16]),
    )
    assert torch.equal(kernel(root_grid_of_two_symbols)(x), x * 2.0)


def square_auto_grid(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm, tn in hl.tile(x.size()):
        out[tm, tn] = x[tm, tn] * 2.0
    return out


def test_square_auto_grid_is_not_refused() -> None:
    x = torch.rand(32, 32)
    kernel = helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[16, 16]),
    )
    assert torch.equal(kernel(square_auto_grid)(x), x * 2.0)


def stored_sub_tiles(x: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
    """Inner tiles stored; the last inner tile of an outer tile ends inside ``o``."""
    m, n = x.size()
    outer = hl.register_block_size(n)
    inner = hl.register_block_size(outer)
    for tm in hl.tile(m):
        for to in hl.tile(n, block_size=outer):
            for ti in hl.tile(to.begin, to.end, block_size=inner):
                o[tm, ti] = x[tm, ti] * 2.0
    return o


@pytest.mark.isolated(timeout=120)
def test_stored_sub_tiles_do_not_hang() -> None:
    """Regression: the tile that owns a store was searched for around a cycle of
    enclosing tiles, forever."""
    x = torch.rand(32, 256)
    o = torch.full_like(x, 7.0)
    kernel = helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[64, 128, 48]),
    )
    with pytest.raises(UnsupportedOperationError, match="bounded by the other"):
        kernel(stored_sub_tiles)(x, o)


def stored_sub_tiles_bounded_by_the_size(
    x: torch.Tensor, o: torch.Tensor
) -> torch.Tensor:
    """As :func:`stored_sub_tiles` with what the refusal names: right."""
    m, n = x.size()
    outer = hl.register_block_size(n)
    inner = hl.register_block_size(n)
    for tm in hl.tile(m):
        for to in hl.tile(n, block_size=outer):
            for ti in hl.tile(to.begin, to.end, block_size=inner):
                o[tm, ti] = x[tm, ti] * 2.0
    return o


@pytest.mark.parametrize("blocks", [[64, 128, 48], [64, 128, 32]], ids=["48", "32"])
def test_the_refusals_alternative_for_sub_tiles_is_right(blocks: list[int]) -> None:
    x = torch.rand(32, 256)
    o = torch.full_like(x, 7.0)
    kernel = helion.kernel(
        backend="mlir", static_shapes=True, config=helion.Config(block_sizes=blocks)
    )
    kernel(stored_sub_tiles_bounded_by_the_size)(x, o)
    assert torch.equal(o, x * 2.0)


def last_element(x: torch.Tensor) -> torch.Tensor:
    """The loop's body takes the tile's size from the value it assigns."""
    out = torch.empty([1], device=x.device)
    b = hl.register_block_size(x.size(0))
    for g in hl.grid(1):
        value = hl.zeros([b])
        for t in hl.tile(x.size(0), block_size=b):
            value = x[t]
        out[g] = torch.amax(value)
    return out


def largest_of_two_loops(x: torch.Tensor) -> torch.Tensor:
    """Both tiles may have the size 1: which loop's one is an index?"""
    out = torch.empty([1], device=x.device)
    bm = hl.register_block_size(x.size(0))
    bn = hl.register_block_size(x.size(1))
    for g in hl.grid(1):
        value = hl.zeros([bm, bn])
        for m in hl.tile(x.size(0), block_size=bm):
            for n in hl.tile(x.size(1), block_size=bn):
                value = torch.maximum(value, x[m, n])
        out[g] = value.amax(1).amax(0)
    return out


@pytest.mark.parametrize(
    ("fn", "sizes", "blocks", "static"),
    [
        (last_element, (1,), (1,), True),
        (last_element, (1,), (1,), False),
        (last_element, (1,), (2,), False),
        (last_element, (2,), (1,), False),
        (largest_of_two_loops, (1, 1), (1, 1), True),
        (largest_of_two_loops, (1, 1), (1, 1), False),
        (largest_of_two_loops, (1, 4), (1, 2), True),
        (largest_of_two_loops, (4, 1), (2, 1), False),
    ],
)
def test_tiles_of_one_element_stay_in_the_tensor(
    fn: object, sizes: tuple, blocks: tuple, static: bool
) -> None:
    """Helion makes the block size of a dim of size 1 a constant, which is no position:
    the element behind the tensor was read."""
    numel = torch.Size(sizes).numel()
    buffer = torch.full((numel + 2,), 99.0)
    x = (
        buffer[1 : numel + 1]
        .view(sizes)
        .copy_(torch.arange(1.0, numel + 1).view(sizes))
    )
    kernel = helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )
    assert kernel(x).item() == numel


def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], device=a.device)
    bm, bk = hl.register_block_size(a.size(0)), hl.register_block_size(a.size(1))
    bn = hl.register_block_size(b.size(1))
    for m in hl.tile(a.size(0), block_size=bm):
        for n in hl.tile(b.size(1), block_size=bn):
            acc = hl.zeros([m, n])
            for k in hl.tile(a.size(1), block_size=bk):
                acc = acc + a[m, k] @ b[k, n]
            out[m, n] = acc
    return out


@pytest.mark.parametrize("sizes", [(5, 1, 5), (1, 5, 1)], ids=str)
def test_constant_block_size_wins_over_the_config(sizes: tuple[int, ...]) -> None:
    """Helion makes the block size of a dim of size 1 the constant 1. With the config's
    one, the tiles of K=1 were padded and multiplied element by element."""
    m, k, n = sizes
    a, b = (
        torch.arange(1.0, m * k + 1).view(m, k),
        torch.arange(1.0, k * n + 1).view(k, n),
    )
    kernel = helion.kernel(
        gemm,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(block_sizes=[4, 4, 4]),
    )
    assert torch.equal(kernel(a, b), a @ b)


def picked(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1], device=x.device)
    for g in hl.grid(1):
        acc = hl.zeros([])
        for t in hl.tile(x.size(0)):
            index = (x[t, :] > 3).to(torch.int64)
            acc = acc + torch.take_along_dim(x[t, :], index, 1).sum(1).sum(0)
        out[g] = acc
    return out


def test_other_constant_block_sizes_are_refused() -> None:
    """``take_along_dim`` fixes the block size to the one the kernel is traced with, 64,
    and the runtime number of columns to 8: no tile of 8 rows, and not 6 columns."""
    kernel = helion.kernel(
        picked,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(block_sizes=[8]),
    )
    with pytest.raises(UnsupportedOperationError):
        kernel(torch.rand(13, 6))
