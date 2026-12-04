"""Inner tile loops whose last tile is partial: the whole tiles have a loop of their own,
without padding and masks, and the values are right."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch
from torch import Tensor

from helion_mlir_backend import generate_mlir


def _exp(x: Tensor) -> Tensor:
    out = torch.empty_like(x)
    for r in hl.grid(x.size(0)):
        for c in hl.tile(x.size(1)):
            out[r, c] = torch.exp(x[r, c])
    return out


def _exp_2d(x: Tensor) -> Tensor:
    """Two inner loops: not split if both have a partial tile."""
    out = torch.empty_like(x)
    for _ in hl.grid(1):
        for r, c in hl.tile([x.size(0), x.size(1)]):
            out[r, c] = torch.exp(x[r, c])
    return out


def _exp_of_rows(x: Tensor) -> Tensor:
    """The rows' tile is of the grid, which is versioned: its partial tile isn't split."""
    out = torch.empty_like(x)
    for r in hl.tile(x.size(0)):
        for c in hl.tile(x.size(1)):
            out[r, c] = torch.exp(x[r, c])
    return out


def _gemm(x: Tensor) -> Tensor:
    m, k = x.shape
    out = torch.empty([m, m], dtype=x.dtype)
    for i, j in hl.tile([m, m]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for c in hl.tile(k):
            acc = torch.addmm(acc, x[i, c], x[j, c].T)
        out[i, j] = acc
    return out


def _kernel(fn, *sizes: int, static: bool = True) -> helion.Kernel:
    config = helion.Config(block_sizes=list(sizes))
    return helion.kernel(fn, static_shapes=static, backend="mlir", config=config)


def _ops(fn, shape: tuple[int, int], sizes: list[int], static: bool = True) -> str:
    kernel = _kernel(fn, *sizes, static=static)
    return str(generate_mlir(kernel, [torch.zeros(shape)]))


@pytest.mark.parametrize(
    ("fn", "shape", "sizes", "bodies", "padded"),
    [
        (_exp, (4, 600), [256], 2, 1),
        (_exp, (4, 512), [256], 1, 0),
        (_exp, (4, 200), [256], 1, 0),
        (_exp_2d, (10, 600), [4, 256], 1, 1),
        (_exp_2d, (8, 600), [4, 256], 2, 1),
        (_exp_of_rows, (10, 600), [4, 256], 3, 2),
    ],
    ids=["partial", "whole", "one_tile", "two_dims", "one_of_two", "partial_rows"],
)
def test_whole_tiles_have_their_own_loop(
    fn, shape: tuple[int, int], sizes: list[int], bodies: int, padded: int
) -> None:
    ir = _ops(fn, shape, sizes)
    assert ir.count("call @_aten_exp") == bodies
    assert ir.count("tensor.pad ") == padded


@pytest.mark.parametrize(
    ("fn", "op", "sizes", "static"),
    [
        (_gemm, "linalg.contract", [16, 16, 64], True),
        (_exp, "call @_aten_exp", [256], False),
    ],
    ids=["contraction", "runtime_bounds"],
)
def test_other_loops_stay_one(fn, op: str, sizes: list[int], static: bool) -> None:
    ir = _ops(fn, (16, 600), sizes, static)
    assert ir.count(op) == 1


def _positions(x: Tensor) -> Tensor:
    """What a tile knows of its place in the loop is the same in both loops."""
    rows, columns = x.shape
    out = torch.zeros([rows, columns, 5], dtype=torch.int64)
    for r in hl.grid(rows):
        for c in hl.tile(3, columns):
            ones = (x[r, c] * 0 + 1).to(torch.int64)
            out[r, c, 0] = ones * c.begin
            out[r, c, 1] = ones * c.end
            out[r, c, 2] = ones * c.id
            out[r, c, 3] = ones * c.count
            out[r, c, 4] = c.index
    return out


@pytest.mark.parametrize(("columns", "tile"), [(30, 8), (27, 8), (9, 8), (12, 4)])
def test_positions_in_a_split_loop(columns: int, tile: int) -> None:
    expected = torch.zeros(2, columns, 5, dtype=torch.int64)
    count = (columns - 3 + tile - 1) // tile
    for begin in range(3, columns, tile):
        end = min(begin + tile, columns)
        place = torch.tensor([begin, end, begin // tile, count])
        expected[:, begin:end, :4] = place
        expected[:, begin:end, 4] = torch.arange(begin, end)
    assert torch.equal(_kernel(_positions, tile)(torch.ones(2, columns)), expected)


def _updated(x: Tensor) -> Tensor:
    """Rows updated in place where the tile's first element is positive, with a running
    value and a loop inside of the split one."""
    for r in hl.grid(x.size(0)):
        total = hl.zeros([], dtype=x.dtype)
        for c in hl.tile(x.size(1)):
            for step in hl.grid(2):
                x[r, c] = x[r, c] * 2 + step
            total = total + x[r, c].sum()
            if c.begin > 0:
                x[r, c] = x[r, c] + total
    return x


@pytest.mark.parametrize(("columns", "tile"), [(40, 16), (48, 16), (9, 16), (33, 32)])
def test_state_of_a_split_loop(columns: int, tile: int) -> None:
    x = torch.arange(3.0 * columns).view(3, columns) % 7 - 3
    expected = (x * 2) * 2 + 1
    total = torch.zeros(3, 1)
    for begin in range(0, columns, tile):
        part = expected[:, begin : begin + tile]
        total = total + part.sum(1, keepdim=True)
        if begin > 0:
            part += total
    assert torch.equal(_kernel(_updated, tile)(x.clone()), expected)


# Both dims whole, one partial, both, and fewer elements than a tile.
@pytest.mark.parametrize(
    "shape", [(8, 64), (8, 70), (10, 64), (10, 70), (3, 20)], ids=str
)
@pytest.mark.parametrize("fn", [_exp_2d, _exp_of_rows])
def test_two_dims(fn, shape: tuple[int, int]) -> None:
    x = torch.linspace(-3, 3, shape[0] * shape[1]).view(shape)
    result = _kernel(fn, 4, 32)(x)
    assert (result.double() - x.double().exp()).abs().max() < 1e-5
