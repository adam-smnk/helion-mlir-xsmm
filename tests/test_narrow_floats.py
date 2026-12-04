"""bf16 and f16 tiles: which ATen helpers compute in f32 (those that round more than one
step, whichever op it is), and the errors of sums, products and GEMMs of inexact data. The
elementwise results are in ``test_elementwise_ops.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir.aten_bridge.narrow_floats import rounds_steps

if TYPE_CHECKING:
    from collections.abc import Callable


NARROW = [torch.bfloat16, torch.float16]


def helper(body: str, kind: str = "parallel", result: str = "(d0) -> (d0)") -> str:
    size = "4x" if "d0)>" in f"{result}>" else ""
    return f"""
func.func @f(%x: tensor<4xbf16>, %init: tensor<{size}bf16>, %number: f64)
    -> tensor<{size}bf16> {{
  %one = arith.constant 1.0 : bf16
  %r = linalg.generic {{indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<{result}>],
      iterator_types = ["{kind}"]}}
      ins(%x : tensor<4xbf16>) outs(%init : tensor<{size}bf16>) {{
    ^bb0(%in: bf16, %out: bf16):
      {body}
      linalg.yield %r0 : bf16
  }} -> tensor<{size}bf16>
  return %r : tensor<{size}bf16>
}}"""


ROUNDED = {
    "two_steps": "%a = math.exp %in : bf16\n%r0 = arith.addf %a, %one : bf16",
    "unknown_op": "%a = math.cbrt %in : bf16\n%r0 = arith.mulf %a, %in : bf16",
}
KEPT = {
    "one_step": "%r0 = arith.mulf %in, %in : bf16",
    "one_step_with_number": "%a = arith.truncf %number : f64 to bf16\n"
    "%r0 = arith.addf %in, %a : bf16",
    # As torch, which rounds the quotient as well.
    "truncated_quotient": "%a = arith.divf %in, %one : bf16\n"
    "%r0 = math.trunc %a : bf16",
    "exact_steps": "%a = arith.remf %in, %one : bf16\n%r0 = arith.negf %a : bf16",
    "remainder": "%a = arith.remf %in, %one : bf16\n%b = arith.addf %a, %one : bf16\n"
    "%c = arith.cmpf olt, %a, %one : bf16\n%r0 = arith.select %c, %b, %a : bf16",
}


@pytest.mark.parametrize("name", [*ROUNDED, *KEPT])
def test_which_helpers_round_steps(name: str) -> None:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(helper({**ROUNDED, **KEPT}[name]))
        function = module.body.operations[0]
        assert rounds_steps(function) == (name in ROUNDED)


@pytest.mark.parametrize(
    ("step", "rounds"),
    [("arith.addf", True), ("arith.maximumf", False)],
    ids=["sum", "maximum"],
)
def test_reductions_round_for_each_element(step: str, rounds: bool) -> None:
    body = f"%r0 = {step} %in, %out : bf16"
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(helper(body, "reduction", "(d0) -> ()"))
        assert rounds_steps(module.body.operations[0]) == rounds


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[64])
)
def apply(x: torch.Tensor, y: torch.Tensor, op: Callable) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t] = op(x[t], y[t])
    return out


def test_products_and_sums_stay_narrow() -> None:
    """Targets have instructions for them."""
    x = torch.ones(64, dtype=torch.bfloat16)
    assert "f32" not in str(generate_mlir(apply, [x, x, lambda x, y: x * y + x]))
    assert "f32" not in str(generate_mlir(apply, [x, x, lambda x, y: x * 0.5 + y / 3]))
    assert "f32" in str(generate_mlir(apply, [x, x, lambda x, y: torch.sigmoid(x)]))


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[4])
)
def rows(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    total, mean, product, reduced, squares = [
        torch.empty([x.size(0)], dtype=x.dtype) for _ in range(5)
    ]
    for t in hl.tile(x.size(0)):
        v = x[t, :]
        total[t] = v.sum(1)
        mean[t] = v.mean(1)
        product[t] = torch.prod(v, 1)
        reduced[t] = hl.reduce(torch.add, v, dim=1, other=0.0)
        squares[t] = (v * v).sum(1)
    return total, mean, product, reduced, squares


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[4])
)
def running(x: torch.Tensor, scan: Callable) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t, :] = scan(x[t, :])
    return out


def running_sum(v: torch.Tensor) -> torch.Tensor:
    return hl.associative_scan(torch.add, v, dim=1)


def running_product(v: torch.Tensor) -> torch.Tensor:
    return hl.associative_scan(torch.mul, v, dim=1)


@pytest.mark.parametrize(
    ("dtype", "n"),
    [(torch.bfloat16, 1000), (torch.bfloat16, 4097), (torch.float16, 4097)],
    ids=["bf16_1000", "bf16_4097", "f16_4097"],
)
def test_reductions_and_scans_are_rounded_once(dtype: torch.dtype, n: int) -> None:
    """Regression: each partial sum was rounded: 50% off for a sum of 1000 bf16 elements."""
    torch.manual_seed(0)
    # With products that stay in f16's range.
    x = (1.0 + torch.rand(9, n) * 4 / n).to(dtype)
    f, squares = x.double(), (x * x).double()
    got = *rows(x), running(x, running_sum), running(x, running_product)
    wanted = (
        *(f.sum(1), f.mean(1), f.prod(1), f.sum(1), squares.sum(1)),
        *(f.cumsum(1), f.cumprod(1)),
    )
    for i, (result, exact) in enumerate(zip(got, wanted, strict=True)):
        error = ((result.double() - exact).abs() / exact).max().item()
        # One rounding; f32's own partial sums and products are exact next to it.
        assert error <= 0.51 * torch.finfo(dtype).eps, (i, error)


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[4])
)
def moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    variance, mean = [torch.empty([x.size(0)], dtype=x.dtype) for _ in range(2)]
    for t in hl.tile(x.size(0)):
        variance[t], mean[t] = torch.var_mean(x[t, :], 1)
    return variance, mean


@pytest.mark.parametrize("dtype", NARROW, ids=["bf16", "f16"])
def test_both_results_of_an_op_are_rounded_once(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    x = torch.rand(64, 777).to(dtype)
    for got, exact in zip(moments(x), torch.var_mean(x.double(), 1), strict=True):
        error = ((got.double() - exact).abs() / exact).max()
        assert error <= 0.51 * torch.finfo(dtype).eps


@pytest.mark.parametrize("dtype", NARROW, ids=["bf16", "f16"])
def test_numbers_of_the_call_are_rounded_as_constants(dtype: torch.dtype) -> None:
    """``alpha`` is rounded to the tile's type first, and a factor or divisor isn't, also if
    it is only known then."""

    @helion.kernel(
        backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[64])
    )
    def scaled(
        x: torch.Tensor, y: torch.Tensor, number: float, count: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        total, product, quotient, share = [torch.empty_like(x) for _ in range(4)]
        for t in hl.tile(x.size(0)):
            total[t] = torch.add(x[t], y[t], alpha=number)
            product[t] = x[t] * number
            quotient[t] = x[t] / number
            share[t] = x[t] / count
        return total, product, quotient, share

    x = torch.linspace(-9.0, 9.0, 1009).to(dtype)
    y = torch.linspace(0.3, 7.0, 1009).to(dtype).flip(0)
    total, *scalings = scaled(x, y, 0.3, 5001)
    assert (total != torch.add(x, y, alpha=0.3)).sum() <= 5
    for got, wanted in zip(scalings, (x * 0.3, x / 0.3, x / 5001), strict=True):
        assert torch.equal(got, wanted)


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[32, 32, 64])
)
def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=a.dtype)
    for i, j in hl.tile(out.size()):
        acc = hl.zeros([i, j], dtype=a.dtype)
        for k in hl.tile(a.size(1)):
            acc = acc + a[i, k] @ b[k, j]
        out[i, j] = acc
    return out


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[4, 64])
)
def row_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        acc = hl.zeros([t], dtype=x.dtype)
        for u in hl.tile(x.size(1)):
            acc = acc + x[t, u].sum(1)
        out[t] = acc
    return out


@pytest.mark.parametrize("dtype", NARROW, ids=["bf16", "f16"])
def test_narrow_accumulators_are_rounded_once_per_tile(dtype: torch.dtype) -> None:
    """Regression: a GEMM rounded its accumulator for each element of K."""
    torch.manual_seed(0)
    a, b = torch.rand(32, 1000).to(dtype), torch.rand(1000, 32).to(dtype)
    chunks = range(0, 1000, 64)
    by_hand = sum(a[:, k : k + 64] @ b[k : k + 64] for k in chunks)
    summed = sum(a[:, k : k + 64].sum(1) for k in chunks)
    for got, eager, exact in (
        (gemm(a, b), by_hand, a.double() @ b.double()),
        (row_sum(a), summed, a.double().sum(1)),
    ):
        error, as_eager = (
            ((value.double() - exact).abs() / exact).max() for value in (got, eager)
        )
        assert error <= 1.5 * as_eager
