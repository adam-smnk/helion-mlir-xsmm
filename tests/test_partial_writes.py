"""Writes of a part of a tile that bufferization computes in a buffer of its own.

Upstream took a ``vector.transfer_write`` of fewer dims than its tensor, through a
permutation, or with a mask operand for a write of the whole tensor: the buffer got no
copy of the old values, and what wasn't written came back as uninitialized memory."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
from mlir.passmanager import PassManager
import pytest
import torch
from torch import Tensor

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import mark_partial_writes

if TYPE_CHECKING:
    from collections.abc import Callable


def _first_row(x: Tensor, y: Tensor) -> None:
    """Swaps the first rows, one of them plus the sum of its tile."""
    for t in hl.tile(x.size(1)):
        a = x[0, t]
        b = y[0, t]
        y[0, t] = a + a.sum(-1, keepdim=True)
        x[0, t] = b


@pytest.mark.parametrize(("columns", "block"), [(4, 2), (17, 8)])
def test_other_rows_keep_their_values(columns: int, block: int) -> None:
    x = torch.arange(2.0 * columns).view(2, columns) + 1
    y = -x - 100
    expected_x, expected_y = x.clone(), y.clone()
    expected_x[0] = y[0]
    expected_y[0] = torch.cat([p + p.sum() for p in x[0].split(block)])
    helion.kernel(
        _first_row,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[block]),
    )(x, y)
    assert torch.equal(x, expected_x)
    assert torch.equal(y, expected_y)


def _half_rows(x: Tensor, y: Tensor) -> None:
    """Half a row of ``x`` is updated, its old value stored to half a row of ``y``."""
    half = x.size(1) // 2
    for i in hl.grid(x.size(0)):
        a = x[i, :half]
        x[i, :half] = a + 1
        y[i, half:] = a


def _tiled_half_rows(x: Tensor, y: Tensor) -> None:
    for t in hl.tile(x.size(0)):
        a = x[t, :2]
        x[t, :2] = a + 1
        y[t, 2:4] = a


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32], ids=["f32", "i32"])
@pytest.mark.parametrize(
    ("body", "sizes", "shape"),
    [
        (_half_rows, [], (31, 32)),
        (_half_rows, [], (33, 32)),
        (_tiled_half_rows, [1], (2, 4)),
        (_tiled_half_rows, [2], (7, 4)),
    ],
    ids=["grid_31", "grid_33", "one_row", "partial_tile"],
)
def test_other_columns_keep_their_values(
    body: Callable, sizes: list[int], shape: tuple[int, int], dtype: torch.dtype
) -> None:
    x = torch.arange(shape[0] * shape[1], dtype=dtype).view(shape) + 1
    y = -x - 1000
    half = shape[1] // 2
    expected_x, expected_y = x.clone(), y.clone()
    expected_x[:, :half] += 1
    expected_y[:, half:] = x[:, :half]
    helion.kernel(
        body,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=sizes),
    )(x, y)
    assert torch.equal(x, expected_x)
    assert torch.equal(y, expected_y)


def _accumulated(x: Tensor, y: Tensor, a: Tensor, b: Tensor) -> None:
    """An accumulator starts from a tile of ``x[1]``, which is never stored to."""
    for t in hl.tile(x.size(1)):
        acc = x[1, t, :]
        for k in hl.tile(a.size(1)):
            acc = acc + a[t, k] @ b[k, :]
        y[t, :] = acc
        x[0, t, :] = hl.zeros([t, x.size(2)], dtype=x.dtype)


def test_tile_an_accumulator_starts_from_keeps_its_values() -> None:
    """The accumulator was computed in the tile itself, not in a buffer."""
    x = torch.arange(32.0).view(2, 4, 4) % 7
    a, b = torch.arange(32.0).view(4, 8) % 5 - 2, torch.arange(32.0).view(8, 4) % 3 - 1
    y = torch.zeros(4, 4)
    start = x[1].clone()
    helion.kernel(
        _accumulated,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[2, 4]),
    )(x, y, a, b)
    assert torch.equal(y, start + a @ b)
    assert torch.equal(x, torch.stack([torch.zeros(4, 4), start]))


def _write(vector: str, tensor: str, attributes: str = "", mask: str = "") -> str:
    """A write into a copy of ``%t``, which is read afterwards."""
    rank = tensor.count("x")
    indices = ", ".join(["%c0"] * rank)
    operand = ", %m" if mask else ""
    argument = f", %m: {mask}" if mask else ""
    return f"""
func.func @f(%t: tensor<{tensor}>, %v: vector<{vector}>{argument})
    -> (tensor<{tensor}>, tensor<{tensor}>) {{
  %c0 = arith.constant 0 : index
  %w = vector.transfer_write %v, %t[{indices}]{operand} {attributes}
      : vector<{vector}>, tensor<{tensor}>
  return %t, %w : tensor<{tensor}>, tensor<{tensor}>
}}
"""


_PERMUTED = "{permutation_map = affine_map<(i, j) -> (j, i)>}"
_COLUMN = "{permutation_map = affine_map<(i, j) -> (i)>}"


def _generic(output: str, tensor: str) -> str:
    """As ``_write``, by a ``linalg.generic`` with the map ``output``."""
    return f"""
func.func @f(%t: tensor<{tensor}>, %v: tensor<4xf32>)
    -> (tensor<{tensor}>, tensor<{tensor}>) {{
  %w = linalg.generic {{indexing_maps = [affine_map<(i) -> (i)>, affine_map<{output}>],
      iterator_types = ["parallel"]}}
      ins(%v : tensor<4xf32>) outs(%t : tensor<{tensor}>) {{
  ^bb0(%a: f32, %b: f32):
    linalg.yield %a : f32
  }} -> tensor<{tensor}>
  return %t, %w : tensor<{tensor}>, tensor<{tensor}>
}}
"""


def _bufferized(source: str, marked: bool) -> tuple[str, str]:
    """``source`` before bufferization, as printed, and after it."""
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        if marked:
            with schedule_boilerplate() as (schedule, named_seq):
                mark_partial_writes(
                    lh_transform.match_op(named_seq.bodyTarget, "func.func")
                )
                transform.yield_()
            schedule.body.operations[0].apply(module.operation)
        before = str(module)
        PassManager.parse(
            "builtin.module(one-shot-bufferize{bufferize-function-boundaries "
            "allow-return-allocs-from-loops},canonicalize)"
        ).run(module.operation)
        return before, str(module)


@pytest.mark.parametrize(
    "source",
    [
        _write("2xf32", "2x2xf32"),
        _write("4xf32", "4x2xf32", _COLUMN),
        _write("4x8xf32", "4x8xf32", _PERMUTED),
        _write("4xf32", "4xf32", mask="vector<4xi1>"),
        _write("2xf32", "1x4xf32"),
        _generic("(i) -> (i, 0)", "4x2xf32"),
        _generic("(i) -> (i, i)", "4x4xf32"),
    ],
    ids=["row", "column", "permuted", "masked", "half_row", "generic", "diagonal"],
)
def test_partial_write_copies_the_rest(source: str) -> None:
    _, after = _bufferized(source, marked=True)
    write = "linalg.generic" if "linalg.generic" in source else "transfer_write"
    assert after.index("memref.copy") < after.index(write)
    # Folded again.
    assert "arith.addi" not in after
    assert "arith.select" not in after


@pytest.mark.parametrize(
    "source",
    [
        _write("2x4xf32", "2x4xf32"),
        _write("4xf32", "1x4xf32"),
        _write("4x2xf32", "2x4xf32", _PERMUTED),
        # Upstream is right about a vector smaller than its tensor.
        _write("1x4xf32", "2x4xf32")
        .replace("%t[%c0, %c0]", "%t[%c1, %c0]")
        .replace("%c0 = arith", "%c1 = arith.constant 1 : index\n  %c0 = arith"),
        _generic("(i) -> (i)", "4xf32"),
        _generic("(i) -> (i, 0)", "4x1xf32"),
    ],
    ids=["whole", "unit_dim", "whole_permuted", "at_an_offset", "generic", "unit_out"],
)
def test_other_writes_are_left_alone(source: str) -> None:
    with ir.Context():
        parsed = str(ir.Module.parse(source))
    assert _bufferized(source, marked=True)[0] == parsed
