"""Kernels with runtime shapes, called with sizes that the trace of an earlier call ruled
out: each call is right, with one compile per set of sizes the trace tells apart."""

from __future__ import annotations

import dataclasses
import operator
from typing import TYPE_CHECKING

import helion
import helion.language as hl
import pytest
import torch

from tests.harness import scalar_pipeline

from helion_mlir_backend import explain
from helion_mlir_backend._compiler.mlir import driver
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError

if TYPE_CHECKING:
    from collections.abc import Callable

BLOCK = 8
SIZES = (0, 1, 2, 7, BLOCK)


def _plain(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for a, b in hl.tile([x.size(0), x.size(1)]):
        out[a, b] = x[a, b] + 1
    return out


def _view(x: torch.Tensor) -> torch.Tensor:
    """The size only counts in the loop: no check of an array's shape can notice."""
    flat = x.view(-1)
    out = torch.zeros([2], dtype=x.dtype, device=x.device)
    for g in hl.grid(2):
        total = hl.zeros([], dtype=x.dtype)
        for a in hl.tile(x.size(0)):
            total = total + flat[a].sum()
        out[g] = total
    return out


def _reduction(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=x.dtype, device=x.device)
    for b in hl.tile(x.size(1)):
        out[b] = x[:, b].sum(0)
    return out


def _gemm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(1)], dtype=x.dtype, device=x.device)
    for m, n in hl.tile([x.size(0), y.size(1)]):
        total = hl.zeros([m, n], dtype=x.dtype)
        for k in hl.tile(x.size(1)):
            total = total + x[m, k] @ y[k, n]
        out[m, n] = total
    return out


def _broadcast(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for b in hl.tile(x.size(1)):
        out[:, b] = x[:, b] + y[:, b]
    return out


def _take(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for a in hl.tile(x.size(0)):
        index = (x[a, :] > 1).to(torch.int64)
        out[a] = torch.take_along_dim(x[a, :], index, 1).sum(1)
    return out


def _take_expected(x: torch.Tensor) -> torch.Tensor:
    return torch.take_along_dim(x, (x > 1).long(), 1).sum(1)


def _scaled(value: torch.Tensor, rows: int) -> torch.Tensor:
    return value * 2 if rows > 2 else value + 100


def _branch(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for a, b in hl.tile([x.size(0), x.size(1)]):
        out[a, b] = _scaled(x[a, b], x.size(0))
    return out


def _list(tensors: list[torch.Tensor]) -> torch.Tensor:
    x, y = tensors
    out = torch.empty_like(x)
    for a, b in hl.tile([x.size(0), x.size(1)]):
        out[a, b] = x[a, b] + y[a, b]
    return out


def _ints(*shape: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(sum(shape))
    return torch.randint(-3, 4, shape, generator=generator)


def _kernel(fn: Callable, *blocks: int, static: bool = False) -> helion.Kernel:
    config = helion.Config(block_sizes=list(blocks))
    return helion.kernel(fn, backend="mlir", static_shapes=static, config=config)


@dataclasses.dataclass
class _Case:
    fn: Callable
    blocks: tuple[int, ...]
    args: Callable[[int], tuple[torch.Tensor, ...]]
    expected: Callable[..., torch.Tensor]
    compiles: Callable[[int, int], int]
    """How many compiles calls with two sizes, in this order, need."""


def _one_first(first: int, second: int) -> int:
    """The trace of a call with size 1 is for 1 only, all others for any size."""
    return 1 + (first == 1)


def _any(first: int, second: int) -> int:
    """No trace asks about the size."""
    return 1


CASES = {
    "plain": _Case(
        _plain, (BLOCK, BLOCK), lambda n: (_ints(n, 5),), lambda x: x + 1, _one_first
    ),
    "view": _Case(
        _view,
        (BLOCK,),
        lambda n: (_ints(n, 5),),
        lambda x: x.flatten()[: len(x)].sum().expand(2),
        _one_first,
    ),
    "reduction": _Case(
        _reduction, (BLOCK,), lambda n: (_ints(n, 5),), lambda x: x.sum(0), _one_first
    ),
    "gemm_rows": _Case(
        _gemm,
        (BLOCK, BLOCK, BLOCK),
        lambda n: (_ints(n, 5).float(), _ints(5, 3).float()),
        operator.matmul,
        _any,
    ),
    "gemm_inner": _Case(
        _gemm,
        (BLOCK, BLOCK, BLOCK),
        lambda n: (_ints(3, n).float(), _ints(n, 4).float()),
        operator.matmul,
        _any,
    ),
    # Helion traces every tile with 64, and a number is needed.
    "take_rows": _Case(_take, (64,), lambda n: (_ints(n, 8),), _take_expected, _any),
    "branch": _Case(
        _branch,
        (BLOCK, BLOCK),
        lambda n: (_ints(n, 5),),
        lambda x: x * 2 if len(x) > 2 else x + 100,
        lambda first, second: 1 + (first == 1 or (first > 2) != (second > 2)),
    ),
}


@pytest.fixture
def compiles(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The kernels compiled so far."""
    names: list[str] = []
    original = driver.compile_kernel

    def counted(hf: object, *args: object, **kwargs: object) -> object:
        names.append(hf.name)
        return original(hf, *args, **kwargs)

    monkeypatch.setattr(driver, "compile_kernel", counted)
    return names


@pytest.mark.parametrize("first", SIZES)
@pytest.mark.parametrize("name", CASES)
def test_sizes_in_every_order(name: str, first: int, compiles: list[str]) -> None:
    case = CASES[name]
    with scalar_pipeline():
        for second in SIZES:
            if second == first:
                continue
            kernel = _kernel(case.fn, *case.blocks)
            compiles.clear()
            for size in (first, second, first, second):
                args = case.args(size)
                got = kernel(*args)
                assert torch.equal(got, case.expected(*args)), (first, second, size)
            assert len(compiles) == case.compiles(first, second), (first, second)


@pytest.mark.parametrize("name", ["plain", "view"])
def test_one_row_first(name: str, compiles: list[str]) -> None:
    """In the default pipeline, with later calls that the dispatch cache doesn't know."""
    case = CASES[name]
    kernel = _kernel(case.fn, *case.blocks)
    for size in (1, 3, 7, 1, 20, 3):
        (x,) = case.args(size)
        assert torch.equal(kernel(x), case.expected(x)), size
        assert torch.equal(kernel(x=x), case.expected(x)), size
    assert len(compiles) == 2
    assert "compile" not in explain(kernel, x=case.args(9)[0]).run
    kernel.reset()
    assert torch.equal(kernel(x), case.expected(x))
    assert len(compiles) == 3


def test_static_shapes_compile_per_shape(compiles: list[str]) -> None:
    with scalar_pipeline():
        kernel = _kernel(_plain, BLOCK, BLOCK, static=True)
        for size in (1, 3, 7, 1, 3):
            x = _ints(size, 5)
            assert torch.equal(kernel(x), x + 1)
    assert len(compiles) == 3


@pytest.mark.parametrize("rows", [(3, 3), (3, 1), (1, 1)])
def test_dims_that_broadcast_in_some_calls(
    rows: tuple[int, int], compiles: list[str]
) -> None:
    """The trace of equal sizes isn't for a broadcast, nor the other way round."""
    with scalar_pipeline():
        kernel = _kernel(_broadcast, BLOCK)
        for m, n in (rows, (3, 3), (4, 1), (1, 1), (5, 5), (6, 1)):
            x, y = _ints(m, 5), _ints(n, 5)
            assert torch.equal(kernel(x, y), x + y), (m, n)
    assert len(compiles) <= 3


def test_tensors_in_a_list(compiles: list[str]) -> None:
    with scalar_pipeline():
        kernel = _kernel(_list, BLOCK, BLOCK)
        for size in (1, 3, 1, 7):
            x, y = _ints(size, 5), _ints(size, 5) + 1
            assert torch.equal(kernel([x, y]), x + y), size
    assert len(compiles) == 2


def test_op_that_needs_the_size_of_a_slice() -> None:
    """``take_along_dim`` takes the numbers that Helion traces with: 8 for a slice of 6
    columns, which was silently wrong, and 64 for every tile."""
    with scalar_pipeline():
        kernel = _kernel(_take, 64)
        for columns in (8, 6, 1, 0, 8, 2, 7, 1):
            x = _ints(13, columns)
            if columns in (1, 2, 8):
                assert torch.equal(kernel(x), _take_expected(x)), columns
            else:
                with pytest.raises(
                    UnsupportedOperationError, match="static_shapes=True"
                ):
                    kernel(x)
        x = _ints(64, 6)
        assert torch.equal(_kernel(_take, 64, static=True)(x), _take_expected(x))
        with pytest.raises(UnsupportedOperationError, match="tiles of 64"):
            _kernel(_take, 32)(_ints(13, 8))


def test_bound_kernel_refuses_sizes_it_is_not_for() -> None:
    with scalar_pipeline():
        kernel = _kernel(_view, BLOCK)
        one, three = _ints(1, 5), _ints(3, 5)
        bound = kernel.bind((one,))
        for _ in range(2):  # before its compile and after it
            with pytest.raises(ValueError, match=r"x\.size\(0\) is 1, not 3"):
                bound(three)
            assert torch.equal(bound(one), one[0, :1].expand(2))
        assert torch.equal(kernel(three), three.flatten()[:3].sum().expand(2))
