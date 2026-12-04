"""Running values over a partial tile, against float64: a kernel's result doesn't
depend on its block sizes. Regression: the padding of the last tile entered values
an ``scf.for`` carries, which no mask reaches outside the loop. KernelBench's
softmax form had every row wrong (8 % at 128x252)."""

from __future__ import annotations

import linecache
import subprocess
import sys
import types
from typing import TYPE_CHECKING

import helion
import helion.language as hl
import pytest
import torch

import helion_mlir_backend  # noqa: F401
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError

if TYPE_CHECKING:
    from collections.abc import Callable


def softmax(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    block_n = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        top = hl.full([tile_m, block_n], float("-inf"), dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            top = torch.maximum(top, x[tile_m, tile_n])
        row_top = torch.amax(top, dim=-1, keepdim=True)
        total = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            total = total + torch.exp(x[tile_m, tile_n] - row_top)
        inv = 1.0 / total.sum(-1, keepdim=True)
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_m, tile_n] = torch.exp(x[tile_m, tile_n] - row_top) * inv
    return out


def _rows(x: torch.Tensor) -> tuple[int, int, torch.Tensor]:
    m, n = x.shape
    return m, n, torch.empty([m], dtype=torch.float32, device=x.device)


def running_min(x: torch.Tensor) -> torch.Tensor:
    m, n, out = _rows(x)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m):
        low = hl.full([tile_m, block_n], float("inf"), dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            low = torch.minimum(low, x[tile_m, tile_n])
        out[tile_m] = torch.amin(low, dim=-1)
    return out


def running_product(x: torch.Tensor) -> torch.Tensor:
    m, n, out = _rows(x)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m):
        product = hl.full([tile_m, block_n], 1.0, dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            product = product * x[tile_m, tile_n]
        out[tile_m] = product.sum(-1)
    return out


def running_sum(x: torch.Tensor) -> torch.Tensor:
    m, n, out = _rows(x)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m):
        total = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            total = total + x[tile_m, tile_n] * 2.0 + 1.0
        out[tile_m] = total.sum(-1)
    return out


def _kernel(fn: object) -> helion.Kernel:
    return helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[64, 64]),
    )(fn)


def _negative(*shape: int) -> torch.Tensor:
    return -torch.randn(*shape).abs() - 1.0


def _chunks(x: torch.Tensor, block: int) -> list[torch.Tensor]:
    return list(x.split(block, dim=1))


def _chunked_product(x: torch.Tensor) -> torch.Tensor:
    """Elements at one position of each column chunk multiply, chunks don't pad."""
    x = x.double()
    product = torch.ones(x.shape[0], 64, dtype=torch.float64)
    for chunk in _chunks(x, 64):
        product[:, : chunk.shape[1]] *= chunk
    return product.sum(-1)


FORMS = {
    "softmax": (softmax, lambda x: torch.softmax(x.double(), -1)),
    "min": (running_min, lambda x: x.double().amin(-1)),
    "product": (running_product, _chunked_product),
    "sum": (running_sum, lambda x: (x.double() * 2 + 1).sum(-1)),
}


@pytest.mark.parametrize(
    "shape", [(128, 252), (125, 252), (128, 256)], ids=lambda s: f"{s[0]}x{s[1]}"
)
@pytest.mark.parametrize("name", list(FORMS))
def test_running_values_ignore_padding(name: str, shape: tuple[int, int]) -> None:
    torch.manual_seed(0)
    fn, reference = FORMS[name]
    x = _negative(*shape) / 2 if name == "product" else _negative(*shape)
    if name == "min":
        x = -x  # A padded zero would be each row's minimum.
    got, ref = _kernel(fn)(x).double(), reference(x)
    if got.dim() == 1:
        errors = (got - ref).abs() / ref.abs().clamp_min(1e-30)
    else:
        errors = (got - ref).abs().amax(-1) / ref.abs().amax(-1)
    assert errors.max() < 1e-5


HEAD = """
def kernel(x):
    m, n = x.shape
    block = hl.register_block_size(n)
    rows = hl.register_block_size(m)
    out = torch.empty([m, n], dtype=x.dtype)
    for t in hl.tile(m, block_size=rows):
        acc = hl.full([t, block], 0.0, dtype=x.dtype)
        top = hl.full([t, block], float("-inf"), dtype=x.dtype)
"""
SUM = "for c in hl.tile(n, block_size=block): acc = acc + x[t, c]"
C, D = (f"for {tile} in hl.tile(n, block_size=block):" for tile in "cd")


def _total(x: torch.Tensor) -> torch.Tensor:
    return x.sum(1, keepdim=True).expand_as(x)


def _top(x: torch.Tensor) -> torch.Tensor:
    return x.amax(1, keepdim=True).expand_as(x)


WHOLE = {
    # In a second loop over the same tiles.
    "regrouped": (
        [
            SUM,
            D,
            "    v = acc.reshape(t, 2, block // 2).amax(1).amax(1)",
            "    out[t, d] = x[t, d] - acc.reshape(t, 2, block // 2).sum(1).sum(1)[:, None]",
        ],
        lambda x: x - _total(x),
    ),
    # In the loop itself: the last tile's store stays.
    "scaled_so_far": (
        [
            C,
            "    acc = acc + x[t, c]",
            "    out[t, :] = (acc * 2.0).sum(-1, keepdim=True)",
        ],
        lambda x: 2 * _total(x),
    ),
    "max_so_far_in_a_nested_loop": (
        [
            C,
            "    for k in hl.grid(2):",
            "        top = torch.maximum(top, x[t, c] + k)",
            "        out[t, :] = top.amax(-1, keepdim=True)",
        ],
        lambda x: _top(x) + 1,
    ),
    "max_so_far_by_a_while": (
        [
            C,
            "    i = hl.zeros([], dtype=torch.int32)",
            "    while i < 2:",
            "        top = torch.maximum(top, x[t, c])",
            "        i = i + 1",
            "    out[t, :] = top.amax(-1, keepdim=True)",
        ],
        _top,
    ),
    "matmul_of_a_tile_with_a_constant": (
        [
            "total = hl.zeros([t, 1], dtype=x.dtype)",
            C,
            "    total = total + (x[t, c] + 1.0) @ hl.full([c, 1], 2.0, dtype=x.dtype)",
            "out[t, :] = total",
        ],
        lambda x: 2 * _total(x + 1),
    ),
    "number_of_elements": (
        [
            "total = hl.zeros([t], dtype=x.dtype)",
            C,
            "    total = total + hl.full([t, c], 1.0, dtype=x.dtype).sum(-1)",
            "out[t, :] = total[:, None]",
        ],
        lambda x: torch.full_like(x, x.size(1)),
    ),
    "positions_of_maxima": (
        [
            "total = hl.zeros([t], dtype=x.dtype)",
            "at = hl.zeros([block], dtype=torch.int64)",
            "best = hl.full([block], -100.0, dtype=x.dtype)",
            C,
            "    first = x[0, c]",
            "    at = torch.where(first > best, c.index, at)",
            "    best = torch.maximum(best, first)",
            D,
            "    total = total + x[0, at].amax(-1)",
            "out[t, :] = total[:, None]",
        ],
        lambda x: torch.full_like(x, x[0].amax().item() * 2),
    ),
    # A tile of the loop times a value from outside of it still has padding.
    "weighted": (
        [
            "total = hl.zeros([t], dtype=x.dtype)",
            "weights = hl.full([block], 2.0, dtype=x.dtype)",
            C,
            "    total = total + ((x[t, c] + 1.0) * weights[None, :]).sum(-1)",
            "out[t, :] = total[:, None]",
        ],
        lambda x: 2 * _total(x + 1),
    ),
}


def _whole(lines: list[str], static: bool) -> helion.Kernel:
    text = HEAD + "".join(f"        {line}\n" for line in lines) + "    return out\n"
    name = f"<{hash(text)}>"
    linecache.cache[name] = (len(text), None, text.splitlines(keepends=True), name)
    module = types.ModuleType(f"whole_{abs(hash(text))}")
    module.__dict__.update(hl=hl, torch=torch)
    sys.modules[module.__name__] = module
    exec(compile(text, name, "exec"), module.__dict__)
    return helion.kernel(
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[8, 4]),
    )(module.kernel)


@pytest.mark.parametrize("static", [True, False], ids=["static", "runtime"])
@pytest.mark.parametrize("name", list(WHOLE))
def test_values_from_before_a_loop_have_no_padding(name: str, static: bool) -> None:
    """A running value has elements of earlier tiles where the last one has none."""
    lines, reference = WHOLE[name]
    x = torch.arange(1.0, 85.0).reshape(6, 14).cos() - 3.0
    got = _whole(lines, static)(x)
    torch.testing.assert_close(got, reference(x), rtol=1e-5, atol=1e-5)


def test_running_value_in_a_while_is_refused() -> None:
    """Only the loop over the tiles puts the earlier elements back."""
    lines = [C, "    i = hl.zeros([], dtype=torch.int32)", "    while i < 1:"]
    lines += ["        acc = acc + x[t, c]", "        i = i + 1"]
    lines += ["        out[t, :] = acc.sum(-1, keepdim=True)"]
    with pytest.raises(UnsupportedOperationError, match="running value"):
        _whole(lines, True)(torch.ones(6, 14))


def _by_number(
    x: torch.Tensor, name: hl.constexpr, start: hl.constexpr
) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        acc = hl.full([t, 64], start, dtype=x.dtype)
        for c in hl.tile(x.size(1), block_size=64):
            acc = _UPDATES[name](acc, x[t, c], x[t, 0][:, None])
        if name == "minimum":
            out[t] = acc.amin(-1)
        else:
            out[t] = acc.sum(-1)
    return out


_UPDATES = {
    "minimum": lambda acc, tile, _: torch.minimum(acc, tile),
    "shifted": lambda acc, tile, _: acc + (tile + 1.0),
    "scaled": lambda acc, tile, first: torch.maximum(acc + 1.0, tile * 2.0),
    "first": lambda acc, tile, first: acc + tile * first,
    "loads": lambda acc, tile, _: acc + tile,
    "squares": lambda acc, tile, _: tile * tile + acc,
}


@pytest.mark.parametrize("static", [True, False], ids=["static", "runtime"])
@pytest.mark.parametrize(
    ("name", "want"),
    [
        ("minimum", None),
        ("shifted", None),
        ("scaled", None),
        ("first", None),
        ("loads", lambda x: x.sum(1)),
        ("squares", lambda x: (x * x).sum(1)),
    ],
)
def test_running_value_sized_by_a_number(
    name: str, want: Callable | None, static: bool
) -> None:
    """The trace puts the number in place of the tile's size, so nothing tells the padding
    of a partial tile. It's 0 in a sum of loads."""
    kernel = helion.kernel(
        _by_number,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[4]),
    )
    x = torch.arange(1.0, 601.0).reshape(6, 100).cos() + 3.0
    start = hl.constexpr(100.0 if name == "minimum" else 0.0)
    if want is None:
        with pytest.raises(UnsupportedOperationError, match="sized by a number"):
            kernel(x, hl.constexpr(name), start)
    else:
        got = kernel(x, hl.constexpr(name), start)
        torch.testing.assert_close(got, want(x), rtol=1e-5, atol=0)


def test_running_value_sized_by_a_number_over_whole_tiles() -> None:
    kernel = helion.kernel(
        _by_number,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[4]),
    )
    x = torch.arange(1.0, 769.0).reshape(6, 128).cos() + 3.0
    got = kernel(x, hl.constexpr("minimum"), hl.constexpr(100.0))
    assert torch.equal(got, x.amin(1))


def _spans(size: int, block: int, begin: int = 0) -> list[tuple[int, int]]:
    return [(at, min(at + block, size)) for at in range(begin, size, block)]


def window(x: torch.Tensor, lo: hl.constexpr) -> torch.Tensor:
    m, n = x.shape
    block_n = hl.register_block_size(n)
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        low = hl.full([tile_m, block_n], 100.0, dtype=torch.float32)
        for tile_n in hl.tile(tile_m.begin + lo, tile_m.end, block_size=block_n):
            low = torch.minimum(low, x[tile_m, tile_n])
        out[tile_m] = low.amin(-1)
    return out


@pytest.mark.parametrize(
    ("lo", "block_m", "block_n"),
    [(10, 8, 16), (11, 8, 5), (3, 16, 8)],
    ids=["empty_lo10", "empty_lo11", "lo3"],
)
def test_window_runs_only_its_tiles(lo: int, block_m: int, block_n: int) -> None:
    """A window starting past its end runs no tile: splitting its bounds ran some."""
    x = torch.rand(40, 40) + 1.0
    kernel = helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[block_n, block_m]),
    )
    got = kernel(window)(x, hl.constexpr(lo)).double()
    ref = torch.empty(40, dtype=torch.float64)
    source = x.double()
    for begin, end in _spans(40, block_m):
        low = torch.full((end - begin, block_n), 100.0, dtype=torch.float64)
        for at, stop in _spans(end, block_n, begin + lo):
            low[:, : stop - at] = torch.minimum(
                low[:, : stop - at], source[begin:end, at:stop]
            )
        ref[begin:end] = low.amin(-1)
    assert (got - ref).abs().max() / ref.abs().max() < 1e-5


def counted(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    block_n = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        total = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            total = total + x[tile_m, tile_n]
            out[tile_m, tile_n] = total + tile_n.end + tile_n.count * 1000
    return out


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
def test_tile_count_counts_all_tiles(static: bool) -> None:
    """``tile.count`` counts the loop's tiles, with a partial one among them."""
    x = torch.rand(16, 60) + 1.0
    kernel = helion.kernel(
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[16, 16]),
    )
    source = x.double()
    ref = torch.empty_like(source)
    total = torch.zeros(16, 16, dtype=torch.float64)
    spans = _spans(60, 16)
    for begin, end in spans:
        total[:, : end - begin] += source[:, begin:end]
        ref[:, begin:end] = total[:, : end - begin] + end + len(spans) * 1000.0
    got = kernel(counted)(x).double()
    assert (got - ref).abs().max() / ref.abs().max() < 1e-5


_COMPILE_GUARD = """
import helion, helion.language as hl, torch
import helion_mlir_backend
from tests.test_partial_tile_running_values import softmax
x = torch.randn(4096, 4092, generator=torch.Generator().manual_seed(0))
kernel = helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes={blocks})
)
ref = torch.softmax(x.double(), -1)
assert ((kernel(softmax)(x).double() - ref).abs().max() / ref.abs().max()) < 1e-5
"""


@pytest.mark.parametrize(
    "blocks", [[1024, 256], [64, 256]], ids=["block1024", "block64"]
)
def test_large_partial_tile_compiles_in_time(blocks: list[int]) -> None:
    """A per-element select on the kept part took far longer to compile at this
    size."""
    subprocess.run(
        [sys.executable, "-c", _COMPILE_GUARD.format(blocks=blocks)],
        check=True,
        timeout=90,
    )
