"""Sizes of tensors that a kernel, or the loop nest that uses them, doesn't access, with
runtime shapes: such a tensor is no argument of the compiled function, so its size is."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import helion.language as hl
import pytest
import torch

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir.support import DynamicShapeError

if TYPE_CHECKING:
    from collections.abc import Callable

Tensor = torch.Tensor


def add_one(x: Tensor, y: Tensor, out: Tensor) -> None:
    for r in hl.grid(x.size(0)):
        out[r] = out[r] + 1


def fill_tiles(x: Tensor, y: Tensor, out: Tensor) -> None:
    for t in hl.tile(x.size(0)):
        out[t] = hl.zeros([t]) + t.index


def sum_of_a_loop(x: Tensor, y: Tensor, out: Tensor) -> None:
    """The bound is named by a local of the loop."""
    for r in hl.grid(out.size(0)):
        steps = x.size(1)
        total = hl.zeros([])
        for t in hl.tile(steps):
            total = total + (t.index + 1).float().sum()
        out[r] = total


def rest_after_a_barrier(x: Tensor, y: Tensor, out: Tensor) -> None:
    """``x`` is only read before the barrier."""
    n = x.size(0)
    for r in hl.grid(n):
        out[r] = x[r, 0]
    hl.barrier()
    for t in hl.tile(n, out.size(0)):
        out[t] = out[t] + 7


def between_sizes(x: Tensor, y: Tensor, out: Tensor) -> None:
    for t in hl.tile(x.size(0) // 2, x.size(0) + y.size(0)):
        out[t] = out[t] + 1


def two_tensors(x: Tensor, y: Tensor, out: Tensor) -> None:
    """Of one size in the first call."""
    for t in hl.tile(x.size(0)):
        out[t] = out[t] + 1
    hl.barrier()
    for t in hl.tile(y.size(0)):
        out[t] = out[t] + 2


def other_name(x: Tensor, y: Tensor, out: Tensor) -> None:
    """``x.size(0)`` is another size when the kernel starts."""
    n = x.size(0)
    x = x.view(-1)
    for t in hl.tile(n):
        out[t] = out[t] + 1


def expected(fn: Callable[..., None], x: Tensor, y: Tensor, out: Tensor) -> Tensor:
    n, m = x.shape
    at = torch.arange(out.numel())
    if fn is fill_tiles:
        return torch.where(at < n, at, out)
    if fn is sum_of_a_loop:
        return torch.full_like(out, m * (m + 1) / 2)
    if fn is rest_after_a_barrier:
        return torch.cat([x[:, 0], out[n:] + 7])
    if fn is between_sizes:
        return out + ((at >= n // 2) & (at < n + y.numel()))
    if fn is two_tensors:
        return out + (at < n) + 2 * (at < y.numel())
    return out + (at < n)


KERNELS: dict[Callable[..., None], list[int]] = {
    add_one: [],
    fill_tiles: [4],
    sum_of_a_loop: [4],
    rest_after_a_barrier: [4],
    between_sizes: [4],
    two_tensors: [4, 4],
    other_name: [4],
}


@pytest.mark.parametrize("static", [True, False], ids=["static", "runtime"])
@pytest.mark.parametrize("fn", KERNELS, ids=lambda fn: fn.__name__)
def test_calls_with_other_sizes(fn: Callable[..., None], static: bool) -> None:
    kernel = helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=KERNELS[fn]),
    )
    for n, m, size in (
        (5, 3, 5),
        (9, 6, 7),
        (2, 11, 6),
        (1, 1, 1),
        (0, 4, 0),
        (6, 2, 3),
    ):
        x, y, out = torch.randn(n, m), torch.empty(size), torch.ones(17)
        want = expected(fn, x, y, out)
        kernel(x, y, out)
        assert torch.equal(out, want), (n, m, size)


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[4]))
def up_to(out: Tensor, n: int) -> None:
    for t in hl.tile(n):
        out[t] = out[t] + 1


def test_a_number_as_the_only_bound() -> None:
    for n in (5, 9, 0):
        out = torch.ones(17)
        up_to(out, n)
        assert torch.equal(out, 1 + (torch.arange(17) < n).float())


def _runtime(fn: Callable[..., None]) -> helion.Kernel:
    config = helion.Config(block_sizes=[4])
    return helion.kernel(fn, backend="mlir", static_shapes=False, config=config)


def copy(x: Tensor, out: Tensor) -> None:
    for t in hl.tile(x.size(0)):
        out[t] = x[t]


def test_only_missing_sizes_are_arguments() -> None:
    assert '"scalar"' not in str(
        generate_mlir(_runtime(copy), [torch.ones(5), torch.ones(9)])
    )
    args = [torch.ones(5, 3), torch.ones(6), torch.ones(17)]
    text = str(generate_mlir(_runtime(fill_tiles), args))
    assert text.count('helion.name = "x.size(0)", helion.role = "scalar"') == 1


def shorter(x: Tensor, out: Tensor) -> None:
    x = x[1:]
    for t in hl.tile(x.size(0)):
        out[t] = out[t] + 1


def test_a_size_that_has_no_name_is_refused() -> None:
    """That of ``x`` before it was assigned, which isn't ``x.size(0)`` any more."""
    with pytest.raises(DynamicShapeError, match="cannot resolve"):
        _runtime(shorter)(torch.ones(5), torch.ones(17))
