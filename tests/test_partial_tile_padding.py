"""Reductions over a partial tile: the lanes past its end must not count, whatever the
reduced value is there. A load is 0 in them, but a value without the tile's dim is
broadcast into them, ``x + 1`` is 1, and ``x * log(x)`` is nan."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import helion
import helion.language as hl
import pytest
import torch

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir.lowering import padding
from helion_mlir_backend._compiler.mlir.support.errors import UnsupportedOperationError

if TYPE_CHECKING:
    from collections.abc import Callable

COLUMNS = 8
TILE = 4


# What each tile ``x`` (rows by columns) and the row ``c`` give: a row of columns.
_SUMS: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "added_row": lambda x, c: (x + c[None, :]).sum(0),
    "squared_distance": lambda x, c: ((x - c[None, :]) * (x - c[None, :])).sum(0),
    "scaled": lambda x, c: (x * c[None, :]).to(torch.int32).sum(0).to(torch.float32),
    "constant": lambda x, c: (x * 2.0 + 3.0).sum(0),
    "expanded": lambda x, c: c[None, :].expand(x.size(0), COLUMNS).sum(0),
    "chosen": lambda x, c: torch.where(x > 0, x, c[None, :]).sum(0),
    "stacked": lambda x, c: torch.stack([x + c[None, :], x], 1).sum(0).sum(0),
    "merged": lambda x, c: (x + c[None, :]).reshape(-1).sum() + c * 0,
    "merged_then_computed": lambda x, c: (
        (x + c[None, :]).reshape(-1, 4).abs().sum(0).repeat(2)
    ),
    "matmul": lambda x, c: ((x + c[None, :]).T @ (x + c[None, :])).sum(0),
    "einsum": lambda x, c: torch.einsum("tk,tj->kj", x + c[None, :], x + 1.0).sum(0),
    "einsum_of_inf": lambda x, c: torch.einsum("tk,tj->kj", 1.0 / x, 1.0 / x).sum(0),
    # Results of other dims first: the tile's lanes stay where they are.
    "row_means": lambda x, c: ((x - c[None, :]) ** 2).mean(1).sum() + c * 0,
    "row_variances": lambda x, c: (x * c[None, :]).var(1).sum() + c * 0,
    "centered": lambda x, c: torch.einsum(
        "tk,tj->kj", x - x.mean(1, keepdim=True), x - x.mean(1, keepdim=True)
    ).sum(0),
    "repeated": lambda x, c: (x + c[None, :]).repeat(1, 2).sum(0).sum() + c * 0,
    "padded": lambda x, c: (
        torch.nn.functional.pad(x + c[None, :], (1, 1)).sum(0).sum() + c * 0
    ),
    "gated": lambda x, c: (
        torch.nn.functional.glu(x * 0 + c[None, :], 1).sum(0).repeat(2)
    ),
    "addmm": lambda x, c: torch.addmm(x.T @ x, (x + c[None, :]).T, x + 1.0).sum(0),
    "any": lambda x, c: ((x + c[None, :]) == c[None, :]).any(0).to(torch.float32),
}
_EXTREMES: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "amax": lambda x, c: (c[None, :] - x * x - 50.0).amax(0),
    "max_dim": lambda x, c: (-x * x - c[None, :]).max(0).values,
    "amax_merged": lambda x, c: (-(x * x)).reshape(-1, 4).amax(0).repeat(2),
    "amax_of_one_column": lambda x, c: (
        (x.sum(1, keepdim=True) - 500.0).amax(1).amax(0) + c * 0
    ),
    "amax_of_nan": lambda x, c: (x * torch.log(x * x) - 99.0).amax(0),
}


def _tile(
    which: str, name: str, x: torch.Tensor, c: torch.Tensor, acc: torch.Tensor
) -> torch.Tensor:
    if which == "sum":
        return acc + _SUMS[name](x, c)
    return torch.maximum(acc, _EXTREMES[name](x, c))


def _by_tiles(
    x: torch.Tensor,
    c: torch.Tensor,
    which: hl.constexpr,
    name: hl.constexpr,
    start: hl.constexpr,
) -> torch.Tensor:
    out = torch.empty([1, x.size(1)])
    for g in hl.grid(1):
        acc = hl.full([COLUMNS], start)
        for t in hl.tile(x.size(0)):
            acc = _tile(which, name, x[t, :], c[:], acc)
        out[g, :] = acc
    return out


def _kernel(fn: Callable, *block_sizes: int, static: bool = True) -> helion.Kernel:
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(block_sizes)),
    )


def _inputs(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    x = torch.randint(1, 9, (rows, COLUMNS)) * (2 * torch.randint(0, 2, (rows, 1)) - 1)
    return x.float(), torch.arange(1.0, COLUMNS + 1)


@pytest.mark.parametrize(
    ("which", "name"),
    [("sum", name) for name in _SUMS] + [("max", name) for name in _EXTREMES],
)
def test_padding_does_not_count(which: str, name: str) -> None:
    x, c = _inputs(5)
    start = 0.0 if which == "sum" else -1e9
    want = torch.full((COLUMNS,), start)
    for tile in x.split(TILE):
        want = _tile(which, name, tile, c, want)
    got = _kernel(_by_tiles, TILE)(x, c, *map(hl.constexpr, (which, name, start)))
    torch.testing.assert_close(got[0], want, rtol=1e-6, atol=0)


def _add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # noqa: FURB118
    return a + b


def _reduce(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1, x.size(1)])
    for g in hl.grid(1):
        acc = hl.zeros([x.size(1)])
        for t in hl.tile(x.size(0)):
            acc = acc + hl.reduce(_add, x[t, :] + c[None, :], dim=0)
        out[g, :] = acc
    return out


def _reverse_scan(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """The largest partial sum from a tile's end is the tile's sum."""
    out = torch.empty([1, x.size(1)])
    for g in hl.grid(1):
        acc = hl.zeros([x.size(1)])
        for t in hl.tile(x.size(0)):
            sums = hl.associative_scan(
                _add, x[t, :].abs() + c[None, :], dim=0, reverse=True
            )
            acc = acc + sums.amax(0)
        out[g, :] = acc
    return out


def _sum_and_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a + b + a * b


def _unknown_combiner(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """``(1 + x).prod(0) - 1``"""
    out = torch.empty([1, x.size(1)])
    for g in hl.grid(1):
        acc = hl.zeros([x.size(1)])
        for t in hl.tile(x.size(0)):
            tile = hl.reduce(_sum_and_product, x[t, :] + c[None, :], dim=0)
            acc = acc + tile + acc * tile
        out[g, :] = acc
    return out


def _minimum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.minimum(a, b)


def _min_with_default(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1, x.size(1)])
    for g in hl.grid(1):
        acc = hl.full([x.size(1)], float("inf"))
        for t in hl.tile(x.size(0)):
            tile = hl.reduce(_minimum, x[t, :].abs() + c[None, :], dim=0)
            acc = torch.minimum(acc, tile)
        out[g, :] = acc
    return out


def _mean_times_size(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1, x.size(1)])
    for g in hl.grid(1):
        acc = hl.zeros([x.size(1)])
        for t in hl.tile(x.size(0)):
            acc = acc + (x[t, :] + c[None, :]).mean(0) * (t.end - t.begin)
        out[g, :] = acc
    return out


def _merged_before_an_if(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1])
    for g in hl.grid(1):
        acc = hl.zeros([])
        for t in hl.tile(x.size(0)):
            merged = (x[t, :] + c[None, :]).reshape(-1)
            if t.begin >= 0:
                acc = acc + merged.sum()
        out[g] = acc
    return out


def _halves(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """The padding is in both halves of a tile's columns."""
    out = torch.empty([x.size(0)])
    columns = hl.register_block_size(x.size(1))
    for r in hl.tile(x.size(0)):
        acc = hl.zeros([r])
        for t in hl.tile(x.size(1), block_size=columns):
            halves = (x[r, t] + c[t][None, :]).reshape(r, 2, columns // 2)
            acc = acc + halves.sum(2).sum(1)
        out[r] = acc
    return out


_LAYOUTS: dict[str, Callable[..., torch.Tensor]] = {
    "sum": lambda moved, tile, ones: ((moved + 1.0) + (tile + 1.0)).sum(),
    "amax": lambda moved, tile, ones: torch.maximum(moved - 9.0, tile - 9.0).amax(),
    "loads": lambda moved, tile, ones: (moved + tile).sum(),
    "alike": lambda moved, tile, ones: (torch.exp(moved) + (moved + 1.0) * 0.5).sum(),
    "product": lambda moved, tile, ones: (
        torch.exp(moved).reshape(1, -1) @ (moved + 1.0).reshape(-1, 1)
    ).sum(),
    "constant": lambda moved, tile, ones: (torch.exp(moved) + ones).sum(),
}


def _two_layouts(x: torch.Tensor, c: torch.Tensor, name: hl.constexpr) -> torch.Tensor:
    """``x``'s first column with both halves of a tile interleaved, with the second."""
    out = torch.empty([1])
    rows = hl.register_block_size(x.size(0))
    for g in hl.grid(1):
        acc = hl.full([], -100.0)
        for t in hl.tile(x.size(0), block_size=rows):
            moved = x[t, 0].reshape(2, rows // 2).transpose(0, 1).reshape(rows)
            value = _LAYOUTS[name](moved, x[t, 1], hl.full([rows], 1.0))
            if name == "amax":
                acc = torch.maximum(acc, value)
            else:
                acc = acc + value
        out[g] = acc
    return out


@pytest.mark.parametrize("name", ["sum", "amax"])
def test_padding_in_different_places_is_refused(name: str) -> None:
    """One operand has an element where the other one has padding."""
    with pytest.raises(UnsupportedOperationError, match="in the same places"):
        _kernel(_two_layouts, TILE)(*_inputs(6), hl.constexpr(name))


@pytest.mark.parametrize("name", ["loads", "alike", "product", "constant"])
def test_padding_in_the_same_places_or_zero(name: str) -> None:
    x, c = _inputs(6)
    got = _kernel(_two_layouts, TILE)(x, c, hl.constexpr(name))
    want = _LAYOUTS[name](x[:, 0], x[:, 1], torch.ones(6))[None] - 100.0
    torch.testing.assert_close(got, want, rtol=1e-5, atol=0)


def _regrouped_in_a_loop(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1])
    rows = hl.register_block_size(x.size(0))
    for g in hl.grid(1):
        acc = hl.zeros([])
        for t in hl.tile(x.size(0), block_size=rows):
            value = torch.exp(x[t, 0])
            for _k in hl.grid(2):
                acc = acc + value.sum()
                value = torch.exp(x[t, 1]).reshape(2, rows // 2).transpose(0, 1)
                value = value.reshape(rows)
        out[g] = acc
    return out


def test_regrouped_by_a_loop_is_refused() -> None:
    """The padding is elsewhere after the first trip."""
    with pytest.raises(UnsupportedOperationError, match="in the same places"):
        _kernel(_regrouped_in_a_loop, TILE)(*_inputs(6))


def _hl_dot(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1), x.size(1)])
    for m in hl.tile(x.size(1)):
        acc = hl.zeros([m, x.size(1)])
        for t in hl.tile(x.size(0)):
            acc = hl.dot((x[t, m] + c[m][None, :]).T, x[t, :] + 1.0, acc=acc)
        out[m, :] = acc
    return out


def _tiles_of_both(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Two partial tiles; the sums of the last rows are used in the padding of the
    columns, which the store leaves out."""
    out = torch.empty([x.size(1)])
    for u in hl.tile(x.size(1)):
        acc = hl.zeros([u])
        for t in hl.tile(x.size(0)):
            acc = acc + (x[t, u] + c[u][None, :]).sum(0)
        out[u] = acc
    return out


def _scalar(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)])
    for g in hl.grid(x.size(1)):
        acc = hl.zeros([])
        for t in hl.tile(x.size(0)):
            acc = acc + (x[t, g] + c[g]).sum()
        out[g] = acc
    return out


def _changed_by_a_loop(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)])
    for g in hl.grid(x.size(1)):
        acc = hl.zeros([])
        for t in hl.tile(x.size(0)):
            value = x[t, g] + c[g]
            i = hl.zeros([], dtype=torch.int32)
            while i < 2:
                value = value * 2.0
                i = i + 1
            acc = acc + value.sum()
        out[g] = acc
    return out


@pytest.mark.parametrize(
    ("fn", "block_sizes", "reference"),
    [
        (_reduce, (TILE,), lambda x, c: (x + c).sum(0, keepdim=True)),
        (_reverse_scan, (TILE,), lambda x, c: (x.abs() + c).sum(0, keepdim=True)),
        (_unknown_combiner, (TILE,), lambda x, c: (1 + x + c).prod(0, True) - 1),
        (_min_with_default, (TILE,), lambda x, c: (x.abs() + c).amin(0, True)),
        (_mean_times_size, (TILE,), lambda x, c: (x + c).sum(0, keepdim=True)),
        (_merged_before_an_if, (TILE,), lambda x, c: (x + c).sum()[None]),
        (_halves, (6, 2), lambda x, c: (x + c).sum(1)),
        (_hl_dot, (3, TILE), lambda x, c: (x + c).T @ (x + 1)),
        (_tiles_of_both, (3, TILE), lambda x, c: (x + c).sum(0)),
        (_scalar, (TILE,), lambda x, c: (x + c).sum(0)),
        (_changed_by_a_loop, (TILE,), lambda x, c: 4 * (x + c).sum(0)),
    ],
    ids=lambda v: getattr(v, "__name__", "").lstrip("_"),
)
def test_other_consumers(fn: Callable, block_sizes: tuple, reference: Callable) -> None:
    x, c = _inputs(5)
    assert torch.equal(_kernel(fn, *block_sizes)(x, c), reference(x, c))


def test_padding_does_not_count_with_runtime_shapes() -> None:
    kernel = _kernel(_tiles_of_both, 3, TILE, static=False)
    for rows in (5, 8, 3):
        x, c = _inputs(rows)
        assert torch.equal(kernel(x, c), (x + c).sum(0))


# A factor that is inf or nan at 0, which the padding holds.
_AT_ZERO = {
    "entropy": lambda p, q: p * torch.log(p),
    "divergence": lambda p, q: p * torch.log(p / q),
    "reciprocal": lambda p, q: p * (1.0 / q),
    "rsqrt": lambda p, q: p * torch.rsqrt(q),
}


def _of(name: str, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return _AT_ZERO[name](p, q)


def _of_products(
    p: torch.Tensor, q: torch.Tensor, name: hl.constexpr, count: hl.constexpr
) -> torch.Tensor:
    out = torch.empty([p.size(0)], dtype=torch.float32)
    for g in hl.grid(p.size(0)):
        acc = hl.zeros([])
        for t in hl.tile(p.size(1)):
            acc = acc + _of(name, p[g, t], q[g, t]).to(torch.float32).sum()
        out[g] = acc / count
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("name", _AT_ZERO)
def test_factors_that_are_not_finite_in_the_padding(
    name: str, dtype: torch.dtype
) -> None:
    """The mean over a row, as a sum and a count: ``mean`` would count the padding."""
    torch.manual_seed(0)
    p, q = ((torch.rand(2, 20) * 0.8 + 0.1).to(dtype) for _ in range(2))
    got = _kernel(_of_products, 8)(p, q, hl.constexpr(name), hl.constexpr(20))
    want = _of(name, p.double(), q.double()).mean(-1)
    limit = 1e-5 if dtype == torch.float32 else 2e-2
    assert (got.double() - want).abs().max() < limit * want.abs().max()


def _regrouped(x: torch.Tensor, c: torch.Tensor, shifted: hl.constexpr) -> torch.Tensor:
    out = torch.empty([1, x.size(1)])
    for g in hl.grid(1):
        acc = hl.zeros([x.size(1)])
        for t in hl.tile(x.size(0)):
            tile = x[t, :]
            if shifted:
                tile = tile + c[None, :]
            acc = acc + tile.reshape(x.size(1), t.block_size).sum(1)
        out[g, :] = acc
    return out


def test_sums_of_regrouped_tiles() -> None:
    """A load's padding is 0 wherever the reshape puts it."""
    x, c = _inputs(5)
    padded = torch.cat([x, torch.zeros(3, COLUMNS)])
    want = sum(tile.reshape(COLUMNS, TILE).sum(1) for tile in padded.split(TILE))
    assert torch.equal(_kernel(_regrouped, TILE)(x, c, hl.constexpr(False))[0], want)


def _groups_of_k(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)])
    block = hl.register_block_size(a.size(1))
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n])
        for k in hl.tile(a.size(1), block_size=block):
            left = a[m, k].reshape(m, 2, block // 2).transpose(0, 1)
            acc = acc + torch.bmm(left, b[k, n].reshape(2, block // 2, n)).sum(0)
        out[m, n] = acc
    return out


def test_product_over_groups_of_a_partial_tile() -> None:
    a, b = torch.arange(1.0, 13).view(2, 6), torch.arange(1.0, 13).view(6, 2)
    assert torch.equal(_kernel(_groups_of_k, 2, 2, 4, static=False)(a, b), a @ b)


@pytest.mark.parametrize(
    ("op", "args", "itself"),
    [
        (torch.ops.aten.sum.dim_IntList, ([0],), True),
        (torch.ops.aten.mean.dim, ([0],), True),
        (torch.ops.aten.mm.default, (), False),
        (torch.ops.aten.cumsum.default, (0,), False),
        (torch.ops.aten.flip.default, ([0],), False),
    ],
    ids=str,
)
def test_masks_in_front_of_other_ops_stay(
    op: object, args: tuple, itself: bool
) -> None:
    """Helion's mask is left out only for ops that leave the padding out themselves: of
    products, for those that are lowered as contractions."""
    graph = torch.fx.Graph()
    source = graph.placeholder("x")
    source.meta["val"] = torch.ones(4, 4)
    contractions = SimpleNamespace(roots={}, absorbed=set())
    node = graph.call_function(op, (source, *args))
    assert (
        padding.masks_itself(SimpleNamespace(contractions=contractions), node) == itself
    )


def _gathered_tile(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1])
    for g in hl.grid(1):
        acc = hl.zeros([])
        for t in hl.tile(x.size(0)):
            acc = acc + (torch.gather(x[t], 0, index[t]) + 1.0).sum()
        out[g] = acc
    return out


def test_gather_within_a_partial_tile() -> None:
    """The elements move, but the padding is where the index has it."""
    x, index = torch.arange(1.0, 7), torch.tensor([3, 2, 1, 0, 1, 0])
    assert torch.equal(_kernel(_gathered_tile, 4)(x, index), (x + 1).sum()[None])


def _gather_of_merged_tiles(w: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1])
    for g in hl.grid(1):
        acc = hl.zeros([])
        for a, b in hl.tile(index.shape):
            acc = acc + w[index[a, b].reshape(-1)].sum()
        out[g] = acc
    return out


def test_gather_of_merged_partial_tiles() -> None:
    """The index is 0 in the padding, which is an element of ``w``."""
    w, index = torch.arange(1.0, 6), torch.arange(35).view(5, 7) % 5
    for rows, columns in ((4, 4), (4, 7), (5, 7)):
        part = index[:rows, :columns].contiguous()
        got = _kernel(_gather_of_merged_tiles, 4, 4)(w, part)
        assert torch.equal(got, w[part].sum()[None])


def _gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)])
    for m, n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([m, n])
        for k in hl.tile(a.size(1)):
            acc = acc + a[m, k] @ b[k, n]
        out[m, n] = acc
    return out


def _sum_of_loads(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0)])
    for m in hl.tile(a.size(0)):
        acc = hl.zeros([m])
        for k in hl.tile(a.size(1)):
            acc = acc + (a[m, k] * -b[m, k]).sum(1)
        out[m] = acc
    return out


@pytest.mark.parametrize(
    ("fn", "block_sizes"),
    [(_gemm, (4, 4, 4)), (_sum_of_loads, (4, 4))],
    ids=["gemm", "products"],
)
def test_loads_need_no_mask(fn: Callable, block_sizes: tuple) -> None:
    module = generate_mlir(_kernel(fn, *block_sizes), [torch.ones(6, 6)] * 2)
    assert "arith.select" not in str(module)
