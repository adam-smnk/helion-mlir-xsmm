"""Fills, copies and pads of too many elements for one vector (``split_large_moves``,
``vectorize_pads``): LLVM aborts above 32768 elements."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest
import torch
import torch.nn.functional as F

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import split_large_moves
from helion_mlir_backend._compiler.mlir_transforms import vectorize_pads

if TYPE_CHECKING:
    from collections.abc import Callable


def _apply(step: Callable, source: str, func: str = "func.func") -> str:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            step(lh_transform.match_op(named_seq.bodyTarget, func))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


def _ints(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, shape, generator=generator).to(dtype)


# --- split_large_moves

_FILL_VALUE = "%c = arith.constant 1.0 : f32"


def _large_copy(source: str, target: str) -> str:
    return f"""
func.func @f(%a: memref<{source}>, %b: memref<{target}>) {{
  memref.copy %a, %b : memref<{source}> to memref<{target}>
  return
}}
"""


def _large_map(target: str, body: str = "linalg.yield %c : f32", ins: str = "") -> str:
    return f"""
func.func @f(%a: memref<{target}>, %b: memref<{target}>) {{
  {_FILL_VALUE}
  linalg.map {ins} outs(%b : memref<{target}>)
    ({"%in: f32, " if ins else ""}%init: f32) {{
      {body}
    }}
  return
}}
"""


def _large_fill(target: str) -> str:
    return f"""
func.func @f(%b: memref<{target}>) {{
  {_FILL_VALUE}
  linalg.fill ins(%c : f32) outs(%b : memref<{target}>)
  return
}}
"""


_PADDED = "33x1568xf32"
_PADDED_VIEW = "33x1568xf32, strided<[2000, 1], offset: ?>"


@pytest.mark.parametrize(
    ("source", "op"),
    [
        pytest.param(_large_copy(_PADDED, _PADDED), "memref.copy", id="copy"),
        pytest.param(_large_copy(_PADDED_VIEW, _PADDED), "memref.copy", id="view"),
        pytest.param(_large_fill(_PADDED), "linalg.fill", id="fill"),
        pytest.param(_large_map(_PADDED), "linalg.fill", id="map"),
    ],
)
def test_large_moves_by_chunks(source: str, op: str) -> None:
    """A loop over the rows, with one over the whole chunks of a row in it and the rest
    of the row behind that."""
    text = _apply(split_large_moves, source)
    assert text.count("scf.for") == 2
    assert text.count(f"{op} ") == 2
    assert "linalg.map" not in text
    assert "memref<1x128xf32, strided" in text
    assert "memref<1x32xf32, strided" in text


def test_large_row_by_chunks() -> None:
    """One dim, a whole number of chunks: one loop, and nothing behind it."""
    text = _apply(split_large_moves, _large_copy("2048xbf16", "2048xbf16"))
    assert text.count("scf.for") == 1
    assert text.count("memref.copy") == 1


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(_large_copy("4x1024xf32", "4x1024xf32"), id="small-copy"),
        pytest.param(_large_fill("4x1024xf32"), id="small-fill"),
        pytest.param(_large_copy("?x2048xf32", "?x2048xf32"), id="runtime-size"),
        pytest.param(_large_map(_PADDED, "linalg.yield %init : f32"), id="own-value"),
        pytest.param(
            _large_map(
                _PADDED, "linalg.yield %in : f32", f"ins(%a : memref<{_PADDED}>)"
            ),
            id="map-with-input",
        ),
        pytest.param(
            _large_map(_PADDED, "%s = arith.addf %c, %c : f32\n linalg.yield %s : f32"),
            id="computed-value",
        ),
    ],
)
def test_other_fills_and_copies_are_unchanged(source: str) -> None:
    assert _apply(split_large_moves, source) == _parsed(source)


# --- Pads


@helion.kernel(backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[]))
def _padded(x: torch.Tensor, pad: hl.constexpr, out: torch.Tensor) -> torch.Tensor:
    for t in hl.tile(x.size(0), block_size=1):
        out[t.begin, :, :] = F.pad(x[t.begin, :, :], pad) * 2
    return out


@pytest.mark.isolated
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["f32", "bf16"])
@pytest.mark.parametrize(
    ("shape", "pad"),
    [
        # By rows: of the inner dim, of the outer one, of both.
        ((33, 700), (0, 4, 0, 0)),
        ((187, 64), (0, 0, 0, 5)),
        ((10, 60), (0, 4, 0, 90)),
        # Rows too wide for a vector: a fill and a copy, by chunks; a small copy.
        ((4, 3000), (0, 8, 0, 0)),
        ((2, 10), (0, 5000, 0, 0)),
        # With padding before the row.
        ((33, 700), (3, 1, 0, 0)),
    ],
)
def test_large_pad(dtype: torch.dtype, shape: tuple, pad: tuple) -> None:
    x = _ints((2, *shape), dtype, 0)
    expected = F.pad(x, pad) * 2
    out = torch.full_like(expected, 7)
    assert torch.equal(_padded(x, hl.constexpr(pad), out), expected)


def test_large_pad_of_a_partial_tile() -> None:
    """The rows of a partial tile are a runtime number, not a static one."""
    text = _apply(
        vectorize_pads,
        """
func.func @f(%tile: tensor<?x65xf32>, %high: index) -> tensor<160x96xf32> {
  %zero = arith.constant 0.0 : f32
  %padded = tensor.pad %tile low[0, 0] high[%high, 31] {
  ^bb0(%i: index, %j: index):
    tensor.yield %zero : f32
  } : tensor<?x65xf32> to tensor<160x96xf32>
  return %padded : tensor<160x96xf32>
}
""",
    )
    assert "tensor.pad" not in text
    rows = re.search(r"(%\w+) = tensor.dim %arg0, %c0", text).group(1)
    real, padding = re.findall(r"scf.for \S+ = (\S+) to (\S+) ", text)
    assert real[1] == rows and padding[0] == rows


# --- Kernels of partial last tiles. Tiling pads the operands of such a tile, with a tile
# of zeros for a slice without rows: one fill of all its elements.


def _row_dots(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        out[t] = (x[t, :] * w[t, :]).sum(1)
    return out


def _row_sums(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        out[t] = x[t, :].sum(1)
    return out


def _column_sums(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=x.dtype)
    for t in hl.tile(x.size(1)):
        out[t] = x[:, t].sum(0)
    return out


def _wide_tile_dots(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for row in hl.grid(x.size(0)):
        total = hl.zeros([], dtype=x.dtype)
        for t in hl.tile(x.size(1)):
            total = total + (x[row, t] * w[row, t]).sum()
        out[row] = total
    return out


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("fn", "shape", "block"),
    [
        (_row_dots, (19, 4096), 16),
        (_row_dots, (17, 4096), 16),
        (_row_dots, (19, 4097), 8),
        (_row_dots, (35, 1025), 32),
        (_column_sums, (4096, 24), 16),
        (_column_sums, (4097, 19), 8),
        # A row alone is too large.
        (_row_sums, (19, 40000), 16),
        # Two padded operands, which share their fill and are copied from it.
        (_wide_tile_dots, (2, 100000), 40000),
    ],
)
def test_large_partial_tile(fn: Callable, shape: tuple[int, int], block: int) -> None:
    x, w = (_ints(shape, torch.float32, seed) for seed in (0, 1))
    expected = {
        _row_dots: lambda: (x * w).sum(1),
        _row_sums: lambda: x.sum(1),
        _column_sums: lambda: x.sum(0),
        _wide_tile_dots: lambda: (x * w).sum(1),
    }[fn]()
    kernel = helion.kernel(
        fn,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[block]),
    )
    assert torch.equal(kernel(x, w), expected)
