"""Argmax and argmin as two reductions that vectorize (``index_reductions``): the
answers are torch's, the first of equal elements and the first NaN, in long rows too."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

from tests.harness import lower_opt_with_amx
from tests.ir_query import ops_named
from tests.ir_query import parse

from helion_mlir_backend import generate_mlir

NAN, INF = float("nan"), float("inf")


def kernel(*blocks: int, static: bool = True) -> object:
    return helion.kernel(
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )


@kernel(2)
def positions(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    largest, smallest, top_at = (
        torch.empty(x.size(0), dtype=torch.int64) for _ in range(3)
    )
    top = torch.empty(x.size(0), dtype=x.dtype)
    for tm in hl.tile(x.size(0)):
        row = x[tm, :]
        largest[tm] = torch.argmax(row, dim=-1)
        smallest[tm] = torch.argmin(row, dim=-1)
        value, index = torch.max(row, dim=-1)
        top[tm] = value
        top_at[tm] = index
    return largest, smallest, top, top_at


def check(x: torch.Tensor, fn: helion.Kernel = positions) -> None:
    largest, smallest, top, top_at = fn(x)
    assert torch.equal(largest, x.argmax(-1))
    assert torch.equal(smallest, x.argmin(-1))
    expected = x.max(-1)
    assert torch.equal(top_at, expected.indices)
    assert torch.equal(top.nan_to_num(7.0), expected.values.nan_to_num(7.0))


def rows(dtype: torch.dtype, width: int) -> torch.Tensor:
    """Extrema and NaNs at both ends, in the middle and in several vectors; ties."""
    torch.manual_seed(0)
    x = torch.randint(-90, 90, (14, width)).to(dtype)
    x[0, 0] = x[0, -1] = 99
    x[1, -1] = 99
    x[2, width // 2] = x[2, width // 2 + 1] = 99
    x[3, 0] = x[3, 130 % width] = -99
    x[4] = 5
    x[5, -1] = -99
    if dtype.is_floating_point:
        x[6, -1] = NAN
        x[7, 3] = INF
        x[7, width // 2] = x[7, -1] = NAN
        x[8, 0] = NAN
        x[9] = NAN
        x[10] = -INF
        x[11] = INF
        x[12] = -0.0
        x[12, 5] = 0.0
        x[13] = torch.finfo(dtype).min
    return x


@pytest.mark.parametrize("width", [1024, 1027, 37])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32], ids=str)
def test_positions_match_torch(dtype: torch.dtype, width: int) -> None:
    check(rows(dtype, width))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64, torch.int8], ids=str)
def test_other_types(dtype: torch.dtype) -> None:
    check(rows(dtype, 300))


def test_a_row_of_a_vocabulary() -> None:
    """As a sampler's, with the extremum in each part of it."""
    x = torch.zeros(6, 100_352)
    for row, at in enumerate((0, 77, 50_000, 65_536, 100_351)):
        x[row, at] = 1.0
        x[row, (at + 40_000) % 100_352] = -1.0
    x[5, 70_000] = NAN
    x[5, 90_000] = INF
    check(x)


def test_runtime_width() -> None:
    dynamic = kernel(2, static=False)(positions.fn)
    for width in (1024, 37):
        check(rows(torch.float32, width), dynamic)


@kernel(32)
def columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(1), dtype=torch.int64)
    for tn in hl.tile(x.size(1)):
        out[tn] = torch.argmax(x[:, tn], dim=0)
    return out


def test_over_the_outer_dim() -> None:
    x = rows(torch.float32, 300).T.contiguous()
    assert torch.equal(columns(x), x.argmax(0))


# --- the IR -----------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32], ids=str)
def test_one_reduction_per_result(dtype: torch.dtype) -> None:
    """None carries the value and its index."""
    module = parse(str(generate_mlir(positions, [rows(dtype, 64)])))
    ops = ops_named(module, "linalg.generic")
    assert all(len(op.results) == 1 for op in ops)
    reductions = [
        op for op in ops if "reduction" in str(op.attributes["iterator_types"])
    ]
    # The value and the index of argmax, argmin and max.
    assert len(reductions) == 6


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_the_loops_are_vectors(dtype: torch.dtype) -> None:
    """Nothing is left to the scalar loop lowering."""
    module = generate_mlir(positions, [rows(dtype, 1024)])
    before, _ = lower_opt_with_amx(
        module, "positions", lambda stage, _: "convert-linalg-to-loops" in stage
    )
    lowered = parse(before)
    assert not ops_named(lowered, "linalg.generic")
    assert ops_named(lowered, "vector.multi_reduction")
