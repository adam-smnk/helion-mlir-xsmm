"""Copies of tiles left to bufferization: ``split_strided_copies`` (a strided
``memref.copy`` is an element-wise library call) and ``decompose_concats``
(concatenated tiles are written in place)."""

from __future__ import annotations

import re

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.helion_transforms import decompose_concats
from helion_mlir_backend._compiler.helion_transforms import split_strided_copies


def _split(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = split_strided_copies()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


def _copy(source: str, target: str) -> str:
    return f"""
func.func @f(%a: memref<{source}>, %b: memref<{target}>) {{
  memref.copy %a, %b : memref<{source}> to memref<{target}>
  return
}}
"""


def _vectors(text: str) -> set[str]:
    return set(re.findall(r"vector<\S+x(?:bf16|f32|i8)>", text))


def test_split_strided_copies_static_rows() -> None:
    """One loop over the rows (the unit dim gets none), whole rows."""
    text = _split(
        _copy(
            "16x1x32xbf16, strided<[512, 128, 1]>",
            "16x1x32xbf16, strided<[64, 64, 1], offset: ?>",
        )
    )
    assert text.count("scf.for") == 1
    assert _vectors(text) == {"vector<1x1x32xbf16>"}
    assert "mask" not in text


def test_split_strided_copies_rows_of_inner_dims() -> None:
    """Innermost dims of one register are moved at once: pairs aren't rows."""
    text = _split(
        _copy(
            "5x32x16x2xbf16, strided<[1100, 34, 2, 1], offset: 2>",
            "5x32x16x2xbf16, strided<[1024, 32, 2, 1]>",
        )
    )
    assert text.count("scf.for") == 2
    assert _vectors(text) == {"vector<1x1x16x2xbf16>"}


@pytest.mark.parametrize(("dtype", "width"), [("bf16", 32), ("f32", 16), ("i8", 64)])
def test_split_strided_copies_runtime_rows(dtype: str, width: int) -> None:
    """Rows of runtime size: registers, masked past the row's end."""
    text = _split(
        _copy(f"8x?x{dtype}, strided<[128, 1]>", f"8x?x{dtype}, strided<[?, 1]>")
    )
    assert "memref.copy" not in text
    assert "linalg.copy" not in text
    assert text.count("scf.for") == 2
    assert "vector.create_mask" in text
    assert _vectors(text) == {f"vector<1x{width}x{dtype}>"}


@pytest.mark.parametrize(
    "source",
    [
        # Contiguous on both sides: upstream's llvm.memcpy.
        _copy("8x32xf32", "8x32xf32, strided<[32, 1], offset: ?>"),
        _copy("?x32xf32", "?x32xf32"),
        # Leading unit dims of any stride: llvm.memcpy too.
        _copy("1x32xf32, strided<[?, 1], offset: ?>", "1x32xf32"),
        # Elements of a row apart.
        _copy("8x32xf32, strided<[128, 2]>", "8x32xf32"),
        _copy("8x32xf32, strided<[128, ?]>", "8x32xf32"),
        # Elements smaller than a byte.
        _copy("8x32xi1, strided<[128, 1]>", "8x32xi1"),
        _copy("f32", "f32"),
    ],
    ids=["contiguous", "identity", "unit", "gaps", "runtime_stride", "i1", "rank_0"],
)
def test_split_strided_copies_leaves_others(source: str) -> None:
    assert _split(source) == _parsed(source)


def _scalar_row_store(x: torch.Tensor) -> torch.Tensor:
    """Tiles of columns stored at a scalar row: rank-reduced, partial at the end."""
    n, c, h, w = x.shape
    out = torch.empty_like(x)
    for tn, th, tw in hl.tile([n, h, w], block_size=[1, 1, 32]):
        out[tn.begin, :, th.begin, tw] = x[tn.begin, :, th.begin, tw] * 2
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("width", [33, 63, 64, 95])
def test_partial_tiles_at_scalar_rows(dtype: torch.dtype, width: int) -> None:
    kernel = helion.kernel(
        _scalar_row_store,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[]),
    )
    x = torch.randn(2, 5, 3, width).to(dtype)
    assert torch.equal(kernel(x), x * 2)


def test_partial_tiles_copied_without_library_calls() -> None:
    """A partial tile is copied into its region of the output by vectors, not by the
    runner library's element-wise copy."""
    kernel = helion.kernel(
        _scalar_row_store,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(),
    )
    lowered = lower_opt_with_amx(
        generate_mlir(kernel, (torch.randn(2, 5, 3, 33),)),
        "_scalar_row_store",
        lambda stage, _: "finalize-memref-to-llvm" in stage,
    )
    assert lowered is not None
    assert "@memrefCopy" not in str(lowered[1])


def _ragged_vector(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=32):
        out[tile] = x[tile] * 2
    return out


@pytest.mark.parametrize("static_shapes", [True, False], ids=["static", "dynamic"])
def test_ragged_vector(static_shapes: bool) -> None:
    """A partial tile of a vector is a copy without outer dims."""
    kernel = helion.kernel(
        _ragged_vector,
        backend="mlir",
        static_shapes=static_shapes,
        config=helion.Config(block_sizes=[]),
    )
    x = torch.randn(101)
    assert torch.equal(kernel(x), x * 2)


def _stacked_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """A 1-D convolution of three taps: the input tile at three offsets is the
    GEMM's operand, stacked in AMX's VNNI layout."""
    c, length = x.shape
    m = w.size(1)
    n = length - 2
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tn in hl.tile(n, block_size=32):
        b = torch.stack(
            [
                x[:, tn.index + tap].reshape(c // 2, 2, tn.block_size).permute(0, 2, 1)
                for tap in hl.static_range(3)
            ]
        )
        out[:, tn] = torch.einsum("tmcv,tcnv->mn", w[:, :, :, :], b).to(x.dtype)
    return out


def test_stacked_tiles_written_in_place() -> None:
    """Regression: every tile of a ``torch.stack`` was computed into a buffer of
    its own, copied to another, then to the stacked one."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(32, 66, generator=generator).to(torch.bfloat16)
    w = torch.randn(3, 32, 16, 2, generator=generator).to(torch.bfloat16)
    kernel = helion.kernel(
        _stacked_gemm,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[]),
    )
    lowered = lower_opt_with_amx(
        generate_mlir(kernel, (x, w)),
        "_stacked_gemm",
        lambda stage, _: "hoist_allocas" in stage,
    )
    assert lowered is not None
    after = str(lowered[1])
    # The stacked operand is the only bf16 buffer, written in place.
    buffers = re.findall(r"memref.alloca\(\) .*: (memref<\S*xbf16>)", after)
    assert buffers == ["memref<3x16x32x2xbf16>"]
    windows = torch.stack([x[:, tap : tap + 64] for tap in range(3)]).float()
    expected = torch.einsum("tmc,tcn->mn", w.reshape(3, 32, 32).float(), windows)
    out = kernel(x, w)
    assert ((out.float() - expected).abs().max() / expected.abs().max()).item() < 1e-2


def test_decompose_concats_leaves_others() -> None:
    source = """
func.func @f(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %s = tensor.extract_slice %a[0, 0] [2, 8] [1, 1] : tensor<4x8xf32> to tensor<2x8xf32>
  %r = tensor.insert_slice %s into %b[1, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}
"""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = decompose_concats()
        schedule.body.operations[0].apply(module.operation)
        assert str(module) == _parsed(source)
