"""``helion_mlir_utils`` row sums, row dots and column sums at the shapes that
aborted LLVM's x86 code generation (AI-bench L2/14), and their contracts;
reductions over a middle dimension and sums of elementwise terms."""

from __future__ import annotations

import math
import os

import helion
import helion.language as hl
from helion.runtime.ref_mode import RefMode
from helion_mlir_utils import column_sum
from helion_mlir_utils import matmul
from helion_mlir_utils import pair_sum
from helion_mlir_utils import reduce_dim
from helion_mlir_utils import reduction
from helion_mlir_utils import row_dot
from helion_mlir_utils import row_sum
from helion_mlir_utils import softmax
from helion_mlir_utils import supports_pair_sum
from helion_mlir_utils import supports_reduce_dim
import pytest
import torch

_RAGGED = [(33, 65, 8), (33, 129, 8), (1025, 65, 64)]


@pytest.mark.isolated
@pytest.mark.parametrize(("m", "n", "threads"), _RAGGED)
def test_row_sum_ragged_rows_and_8k_plus_1_columns(
    m: int, n: int, threads: int
) -> None:
    """bf16 row sums with partial row tiles and 8k+1 > 32 columns aborted LLVM's
    x86 code generation."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    torch.manual_seed(0)
    x = torch.rand(m, n).to(torch.bfloat16)
    exact = x.double().sum(1, keepdim=True)
    assert (row_sum(x).double() - exact).abs().max() / exact.abs().max() < 2.0**-8


@pytest.mark.isolated
@pytest.mark.parametrize(("m", "n", "threads"), _RAGGED)
def test_row_dot_ragged_rows_and_8k_plus_1_columns(
    m: int, n: int, threads: int
) -> None:
    """The shapes of the row sum regression: partial row tiles aborted LLVM's x86
    code generation here too."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    torch.manual_seed(0)
    x = torch.rand(m, n).to(torch.bfloat16)
    v = torch.rand(n)
    exact = x.double() @ v.double()
    out = row_dot(x, v)[:, 0].double()
    assert (out - exact).abs().max() / exact.abs().max() < 2.0**-8


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("k", "threads"),
    [
        (577, 1),
        (641, 1),
        (1089, 1),
        (1153, 1),
        (4161, 8),
        (4225, 8),
        (32833, 64),
        (32897, 64),
    ],
)
def test_column_sum_of_one_row_with_a_partial_column_tile(k: int, threads: int) -> None:
    """The column sum of a one-row bf16 weight with a partial column tile aborted
    LLVM's x86 code generation."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    x = torch.rand(1, k).to(torch.bfloat16)
    assert torch.equal(column_sum(x), x[0].float())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_column_sum_of_one_row_is_new_memory(dtype: torch.dtype) -> None:
    """As a sum: not a view of the input, and +0.0 where the row has -0.0."""
    x = torch.tensor([[-0.0, 1.0, -2.0]]).to(dtype)
    out = column_sum(x)
    assert out.dtype == torch.float32
    assert torch.equal(out, x.float()[0])
    assert torch.signbit(out).tolist() == [False, False, True]
    x[0, 1] = 5.0
    assert out[1].item() == 1.0


def test_row_dot_rejects_bad_operands() -> None:
    with pytest.raises(ValueError, match="row_dot"):
        row_dot(torch.ones(4, 8), torch.ones(4))
    with pytest.raises(ValueError, match="f32 vector"):
        row_dot(torch.ones(4, 8), torch.ones(8, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    ("m", "k"), [(64, 1024), (32, 192), (64, 1000), (40, 1024)], ids=str
)
def test_matvec_bf16_matches_reference(m: int, k: int) -> None:
    """Whole AMX blocks and other shapes; fresh inputs on the second call."""
    from helion_mlir_utils import matvec

    for seed in (0, 1):
        generator = torch.Generator().manual_seed(seed)
        a = torch.randn(m, k, generator=generator).to(torch.bfloat16)
        x = torch.randn(k, 1, generator=generator).to(torch.bfloat16)
        expected = a.double() @ x.double()
        out = matvec(a, x)
        assert out.shape == (m, 1)
        assert (out.double() - expected).abs().max() / expected.abs().max() < 1e-2


def test_matvec_bf16_keeps_large_values() -> None:
    """The 16 equal columns are averaged without leaving f32's range."""
    from helion_mlir_utils import matvec

    a = torch.zeros(32, 64, dtype=torch.bfloat16)
    a[:, 0], a[1, 0] = 2.0**126, float("inf")
    x = torch.ones(64, 1, dtype=torch.bfloat16)
    assert torch.equal(matvec(a, x), a[:, :1])


_REDUCTIONS = {
    "sum": torch.sum,
    "mean": torch.mean,
    "amax": torch.amax,
    "amin": torch.amin,
    "argmax": torch.argmax,
    "argmin": torch.argmin,
}


def _with_special_values(shape: tuple[int, int, int]) -> torch.Tensor:
    """Ties everywhere; columns with two NaNs, only infinities, tied infinities, and
    an infinity before the largest finite value of its sign."""
    torch.manual_seed(0)
    x = torch.randint(-4, 5, shape).float() / 4
    x[:, [4, 9], 1] = math.nan
    x[:, :, 2] = -math.inf
    x[:, :, 3] = math.inf
    x[:, [3, 11], 4] = math.inf
    x[:, [5, 10], 5] = -math.inf
    limit = torch.finfo(torch.float32).max
    x[:, :, 6], x[:, 7, 6] = -math.inf, -limit
    x[:, :, 7], x[:, 7, 7] = math.inf, limit
    return x


# Rows split over the threads unevenly, and one batch entry per thread and more.
@pytest.mark.parametrize("shape", [(3, 45, 17), (9, 16, 33)])
@pytest.mark.parametrize("kind", list(_REDUCTIONS))
def test_reduce_dim_as_torch(
    kind: str, shape: tuple[int, int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ties give the first index and NaN wins, at its first index."""
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    x = _with_special_values(shape)
    out = reduce_dim(x, 1, kind)
    expected = _REDUCTIONS[kind](x, dim=1)
    if kind in ("sum", "mean"):
        torch.testing.assert_close(out, expected, equal_nan=True)
    else:
        torch.testing.assert_close(out, expected, equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["sum", "argmax"])
def test_reduction_kernels_take_one_part_per_tile(kind: str) -> None:
    """Also in the reference mode, where a loop without a block size is one tile: a tile
    of several parts read the rows of its first one for all of them."""
    torch.manual_seed(0)
    x = torch.rand(2, 45, 5)
    split = hl.constexpr(3), hl.constexpr(15)
    if kind == "sum":
        kernel = reduction._reduce_middle_kernel.body
        args = reduction._sum_rows, torch.add, hl.constexpr(0.0), hl.constexpr(1.0)
        args = hl.constexpr(8), *args
    else:
        kernel = reduction._arg_middle_kernel.body
        args = torch.gt, hl.constexpr(-math.inf)
    out = helion.kernel(kernel, ref_mode=RefMode.EAGER)(x, *split, *args)
    torch.testing.assert_close(out, _REDUCTIONS[kind](x, dim=1))


@pytest.mark.parametrize("view", ["transposed", "strided"])
def test_reductions_of_views_that_are_not_contiguous(view: str) -> None:
    torch.manual_seed(0)
    base = torch.rand(24, 10, 34)
    x = base.transpose(0, 2) if view == "transposed" else base[::2, :, 1::2]
    assert not x.is_contiguous()
    torch.testing.assert_close(reduce_dim(x, 1, "sum"), x.sum(1))
    assert torch.equal(reduce_dim(x, 1, "argmax"), x.argmax(1))
    out = pair_sum(x, x.flip(0), _one_plus_square)
    exact = _one_plus_square(x.double(), x.double().flip(0)).sum()
    torch.testing.assert_close(out.double(), exact, rtol=1e-6, atol=0)


def test_reduce_dim_views_and_bf16() -> None:
    """Other dims, ``keepdim``, and bf16 summed in f32 and rounded once."""
    torch.manual_seed(0)
    x = torch.rand(24, 3, 5).to(torch.bfloat16)
    exact = x.double().sum(0, keepdim=True)
    out = reduce_dim(x, -3, "sum", keepdim=True)
    assert out.dtype == torch.bfloat16
    assert out.shape == (1, 3, 5)
    assert ((out.double() - exact).abs() / exact).max() < 2.0**-8


def test_sum_error_does_not_grow_with_the_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """One f32 chain of 16384 equal terms is off by 1e-4, f32 sums of 32-row groups
    by 4e-6; one thread makes one part of them."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    x = torch.full((1, 16384, 8), 0.1)
    exact = x.double().sum(1)
    for kind, expected in (("sum", exact), ("mean", exact / 16384)):
        error = (reduce_dim(x, 1, kind).double() - expected).abs() / expected
        assert error.max() < 5e-7


def test_mean_of_ones_is_one() -> None:
    """The sum is divided by the rows, not multiplied by a rounded inverse."""
    for m in (41, 47):
        assert torch.equal(reduce_dim(torch.ones(1, m, 8), 1, "mean"), torch.ones(1, 8))


def test_reduce_dim_rejects_the_last_dim() -> None:
    assert not supports_reduce_dim(torch.ones(4, 8), 1)
    assert not supports_reduce_dim(torch.ones(4, 0, 8), 1)
    assert not supports_reduce_dim(torch.ones(4, 8), 2)
    with pytest.raises(ValueError, match="supports_reduce_dim"):
        reduce_dim(torch.ones(4, 8), 1, "sum")


def _one_plus_square(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = a - b
    return 1.0 + d * d


# One partial tile, whole tiles, several chunks with a partial last one.
@pytest.mark.parametrize("n", [1, 255, 512, 70001])
def test_pair_sum_ignores_padding(n: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The term is 1 for the zeros that pad a partial tile; the divisor isn't ``n``."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.manual_seed(0)
    a, b = torch.rand(n), torch.rand(n)
    exact = _one_plus_square(a.double(), b.double()).sum() / 3
    out = pair_sum(a, b, _one_plus_square, 3)
    assert out.shape == ()
    assert abs(out.item() - exact.item()) < 2e-7 * exact.item()


def test_pair_sum_of_another_type() -> None:
    """The f32 sum of bf16 operands isn't rounded to their type."""
    x = torch.full((1000,), 1.0078125, dtype=torch.bfloat16)
    out = pair_sum(x, x, torch.mul, dtype=torch.float32)
    assert out.dtype == torch.float32
    assert out.item() == pytest.approx((x.double() ** 2).sum().item(), rel=1e-6)


def test_pair_sum_rejects_mismatched_operands() -> None:
    assert not supports_pair_sum(torch.ones(4, 8), torch.ones(8))
    with pytest.raises(ValueError, match="supports_pair_sum"):
        pair_sum(torch.ones(8), torch.ones(8).double(), _one_plus_square)


_OF_THE_THREAD_COUNT = {
    "row_sum": (lambda x: row_sum(x), lambda x: x.sum(1, keepdim=True)),
    "row_dot": (lambda x: row_dot(x, x[0]), lambda x: x @ x[0, :, None]),
    "column_sum": (lambda x: column_sum(x), lambda x: x.sum(0)),
    "reduce_dim": (lambda x: reduce_dim(x, 0, "sum"), lambda x: x.sum(0)),
    "pair_sum": (lambda x: pair_sum(x, x, torch.mul), lambda x: (x * x).sum()),
    "softmax": (lambda x: softmax(x), lambda x: x.softmax(1)),
    "matmul": (lambda x: matmul(x, x.T.contiguous()), lambda x: x @ x.T),
}


@pytest.mark.parametrize("name", list(_OF_THE_THREAD_COUNT))
def test_helpers_take_a_list_of_thread_counts(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``OMP_NUM_THREADS=4,2`` sets nested levels; it was no number for most helpers."""
    monkeypatch.setenv("OMP_NUM_THREADS", "4,2")
    helper, reference = _OF_THE_THREAD_COUNT[name]
    torch.manual_seed(0)
    x = torch.rand(64, 64).to(torch.bfloat16 if name == "matmul" else torch.float32)
    expected = reference(x.double()).float()
    tolerance = 2.0**-8 if name == "matmul" else 1e-6
    torch.testing.assert_close(helper(x).float(), expected, rtol=tolerance, atol=0)
