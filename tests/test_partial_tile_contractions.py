"""Contractions over a partial tile, which Helion doesn't mask (``hl.dot``) or masks for
operands it can't see through, and a mean over other dims than the tile's."""

from __future__ import annotations

import operator

import helion
import helion.language as hl
import pytest
import torch

import helion_mlir_backend  # noqa: F401


def dot_of_shifted(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(a.size(1)):
            acc = hl.dot(a[tm, tk] + 1.0, b[tk, tn] + 1.0, acc=acc)
        out[tm, tn] = acc
    return out


def dot_of_one_shifted(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(a.size(1)):
            acc = hl.dot(a[tm, tk], b[tk, tn] + 1.0, acc=acc)
        out[tm, tn] = acc
    return out


def addmm_of_shifted(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tm, tk] + 1.0, b[tk, tn] + 1.0)
        out[tm, tn] = acc
    return out


def dot_of_loads(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(a.size(1)):
            acc = hl.dot(a[tm, tk], b[tk, tn], acc=acc)
        out[tm, tn] = acc
    return out


def dot_of_scaled(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(a.size(1)):
            acc = hl.dot(a[tm, tk] * 2.0, -b[tk, tn], acc=acc)
        out[tm, tn] = acc
    return out


def dot_of_casts(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(a.size(1)):
            first = a[tm, tk].to(torch.float32)
            acc = hl.dot(first, b[tk, tn].to(torch.float32), acc=acc)
        out[tm, tn] = acc
    return out


def _kernel(fn: object, static: bool = True) -> helion.Kernel:
    return helion.kernel(
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[16, 16]),
    )(fn)


def mean_of_columns(x: torch.Tensor) -> torch.Tensor:
    """A mean over whole columns, with partial rows: right."""
    m, n = x.shape
    bm = hl.register_block_size(m)
    out = torch.empty([m, 1], dtype=x.dtype, device=x.device)
    for tm in hl.tile(m, block_size=bm):
        out[tm, :] = x[tm, :].mean(-1, keepdim=True)
    return out


def test_mean_over_whole_columns_with_partial_rows() -> None:
    torch.manual_seed(0)
    x = torch.randn(60, 16)
    got = _kernel(mean_of_columns)(x).double()
    assert (got - x.double().mean(-1, keepdim=True)).abs().max() < 1e-5


def _dot_kernel(fn: object) -> helion.Kernel:
    return helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[16, 16, 16]),
    )(fn)


@pytest.mark.parametrize(
    ("fn", "ref"),
    [
        (addmm_of_shifted, lambda a, b: (a + 1) @ (b + 1)),
        # Helion masks no operand of hl.dot: this one was 2.1 % off.
        (dot_of_shifted, lambda a, b: (a + 1) @ (b + 1)),
        (dot_of_one_shifted, lambda a, b: a @ (b + 1)),
        (dot_of_loads, operator.matmul),
        (dot_of_scaled, lambda a, b: (a * 2) @ -b),
    ],
    ids=["addmm", "dot", "dot_of_one", "loads", "scaled"],
)
def test_right_contractions_at_a_partial_k(fn: object, ref: object) -> None:
    torch.manual_seed(0)
    a, b = torch.rand(32, 56) + 1.0, torch.rand(56, 32) + 1.0
    want = ref(a.double(), b.double())
    got = _dot_kernel(fn)(a, b).double()
    assert (got - want).abs().max() / want.abs().max() < 1e-5


def test_dot_of_a_computed_operand_at_a_whole_k() -> None:
    a, b = torch.rand(32, 64) + 1.0, torch.rand(64, 32) + 1.0
    want = (a.double() + 1) @ (b.double() + 1)
    got = _dot_kernel(dot_of_shifted)(a, b).double()
    assert (got - want).abs().max() / want.abs().max() < 1e-5


def test_dot_of_casts_at_a_partial_k() -> None:
    torch.manual_seed(0)
    a = (torch.rand(32, 56) + 1.0).to(torch.bfloat16)
    b = (torch.rand(56, 32) + 1.0).to(torch.bfloat16)
    want = a.double() @ b.double()
    got = _dot_kernel(dot_of_casts)(a, b).double()
    assert (got - want).abs().max() / want.abs().max() < 1e-5
