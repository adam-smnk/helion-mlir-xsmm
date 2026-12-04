"""Rows read at positions, ``x[t, i, c]`` with ``t`` and ``i`` from grids: their stride in
memory stays known (``fold_unit_dim_collapses``), and their values are right."""

from __future__ import annotations

import re

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest
import torch
from torch import Tensor

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import fold_unit_dim_collapses


def _apply(source: str) -> tuple[str, str]:
    """``source`` as printed, and after the transform op alone."""
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            fold_unit_dim_collapses(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return before, str(module)


def _row(sizes: str, sliced: str, groups: str, row: str, source: str = "%s") -> str:
    """A slice of ``sizes`` and a collapse of ``source`` (it, or ``%other``)."""
    return f"""
func.func @f(%x: tensor<16x64x1008xf32>, %i: index, %n: index,
             %other: tensor<{sliced}xf32>) -> tensor<{row}xf32> {{
  %s = tensor.extract_slice %x[%i, %i, %i] [{sizes}] [1, 1, 1]
      : tensor<16x64x1008xf32> to tensor<{sliced}xf32>
  %r = tensor.collapse_shape {source} {groups}
      : tensor<{sliced}xf32> into tensor<{row}xf32>
  return %r : tensor<{row}xf32>
}}
"""


@pytest.mark.parametrize(
    ("sizes", "sliced", "groups", "row"),
    [
        ("1, 1, %n", "1x1x?", "[[0, 1, 2]]", "?"),
        ("1, 1, %n", "1x1x?", "[[0], [1, 2]]", "1x?"),
        ("8, 1, %n", "8x1x?", "[[0], [1, 2]]", "8x?"),
        ("%n, 1, 4", "?x1x4", "[[0, 1], [2]]", "?x4"),
    ],
    ids=["two_dropped", "a_unit_dim_kept", "one_dropped", "before_a_unit_dim"],
)
def test_slice_drops_the_unit_dims(
    sizes: str, sliced: str, groups: str, row: str
) -> None:
    _, after = _apply(_row(sizes, sliced, groups, row))
    assert "tensor.collapse_shape" not in after
    assert f"to tensor<{row}xf32>" in after


@pytest.mark.parametrize(
    "case",
    [
        ("1, 1, 100", "1x1x100", "[[0, 1, 2]]", "100"),
        ("1, 1, %n", "1x1x?", "[[0, 1, 2]]", "?", "%other"),
        ("8, 4, %n", "8x4x?", "[[0], [1, 2]]", "8x?"),
        ("8, 4, %n", "8x4x?", "[[0, 1], [2]]", "32x?"),
    ],
    ids=["static", "not_of_a_slice", "elements_joined", "other_dims_joined"],
)
def test_other_collapses_are_unchanged(case: tuple[str, ...]) -> None:
    before, after = _apply(_row(*case))
    assert after == before


def _largest(x: Tensor) -> Tensor:
    """The position of the largest value along the middle dim, row by row. The loaded row
    is used twice: else the vector reads would be of ``x`` itself, without a slice."""
    b, m, n = x.shape
    out = torch.empty([b, n], dtype=torch.int32)
    for t in hl.grid(b):
        for c in hl.tile(n):
            best = hl.full([c], float("-inf"), dtype=x.dtype)
            position = hl.zeros([c], dtype=torch.int32)
            for i in hl.grid(m):
                row = x[t, i, c]
                larger = row > best
                best = torch.where(larger, row, best)
                position = torch.where(larger, i, position)
            out[t, c] = position
    return out


def _largest_of_row_tiles(x: Tensor) -> Tensor:
    """The same with a tile of rows, which may be of one: a unit dim that stays."""
    b, m, n = x.shape
    out = torch.empty([b, n], dtype=torch.int32)
    for t, c in hl.tile([b, n]):
        best = hl.full([t, c], float("-inf"), dtype=x.dtype)
        position = hl.zeros([t, c], dtype=torch.int32)
        for i in hl.grid(m):
            rows = x[t, i, c]
            larger = rows > best
            best = torch.where(larger, rows, best)
            position = torch.where(larger, i, position)
        out[t, c] = position
    return out


def _running_sum(x: Tensor) -> Tensor:
    """Rows stored at positions too, and read back."""
    b, m, n = x.shape
    out = torch.empty_like(x)
    for t in hl.grid(b):
        for c in hl.tile(n):
            out[t, 0, c] = x[t, 0, c]
            for i in hl.grid(m - 1):
                out[t, i + 1, c] = out[t, i, c] + x[t, i + 1, c]
    return out


def _kernel(fn, *sizes: int) -> helion.Kernel:
    config = helion.Config(block_sizes=list(sizes))
    return helion.kernel(fn, static_shapes=True, backend="mlir", config=config)


def _distinct(b: int, m: int, n: int) -> Tensor:
    """Small integers, all different along the middle dim."""
    generator = torch.Generator().manual_seed(0)
    return torch.rand(b, m, n, generator=generator).argsort(1).float() - m // 2


def test_rows_at_positions_keep_their_stride() -> None:
    """The register tile of a row of 600 has a runtime size."""
    x = _distinct(2, 3, 600)
    lowered = lower_opt_with_amx(
        generate_mlir(_kernel(_largest, 600), [x]),
        "rows",
        lambda stage, _: "one-shot-bufferize" in stage,
    )
    reads = [
        line
        for line in str(lowered[1]).splitlines()
        if "vector.transfer_read" in line or "memref.collapse_shape" in line
    ]
    assert reads
    assert not [line for line in reads if re.search(r"strided<\[([^]]*, )?\?\]", line)]


# Whole tiles and partial ones, rows that are whole register tiles and that aren't.
@pytest.mark.parametrize(
    ("columns", "tile"), [(600, 600), (600, 256), (512, 512), (1, 1), (17, 16)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["f32", "bf16"])
def test_rows_at_positions(columns: int, tile: int, dtype: torch.dtype) -> None:
    x = _distinct(3, 5, columns).to(dtype)
    assert torch.equal(_kernel(_largest, tile)(x), x.argmax(1).int())
    assert torch.equal(_kernel(_running_sum, tile)(x), x.cumsum(1))


@pytest.mark.parametrize(("rows", "tile"), [(3, 1), (3, 2), (1, 1)])
def test_a_tile_of_one_row_stays_a_dim(rows: int, tile: int) -> None:
    x = _distinct(rows, 5, 600)
    assert torch.equal(_kernel(_largest_of_row_tiles, tile, 600)(x), x.argmax(1).int())
