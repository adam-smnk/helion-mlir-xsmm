"""Convolutions and pooling that LLVM's x86 code generation aborted on, or took minutes
for: bf16 vectors (``lower_bf16``) and vectors of many elements (``split_large_moves``)."""

from __future__ import annotations

from helion_mlir_utils import conv_nd
from helion_mlir_utils import conv_transpose_nd
from helion_mlir_utils import max_pool_nd
from helion_mlir_utils import reduce_dim
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.isolated
@pytest.mark.parametrize("op", ["amax", "max_pool"])
def test_bf16_rows_of_8k_plus_1(op: str) -> None:
    """LLVM aborted on a bf16 load of 8k+1 lanes."""
    torch.manual_seed(0)
    for width in range(9, 130, 8):
        if op == "amax":
            x = torch.randn(3, 7, width).bfloat16()
            out, expected = reduce_dim(x, 1, "amax"), x.amax(1)
        else:
            x = torch.randn(1, 1, 2, width).bfloat16()
            out, expected = max_pool_nd(x, 2, 2, 1), F.max_pool2d(x, 2, 1)
        assert torch.equal(out, expected), width


def _ints(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, shape, generator=generator).to(dtype)


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("dtype", "shape", "weight", "config"),
    [
        # A masked load with registers masked off.
        (torch.bfloat16, (1, 3, 3), (1, 3, 3), {"stride": 4}),
        (torch.bfloat16, (3, 15, 32), (3, 5, 1), {"stride": 2, "groups": 3}),
        # Vectors of more than 32768 elements: fills of padded tiles and of a long row.
        (torch.float32, (1, 31, 1830), (15, 31, 1), {"padding": 9}),
        (
            torch.float32,
            (1, 48, 972),
            (24, 48, 3),
            {"stride": 2, "padding": 2, "dilation": 2},
        ),
        (torch.bfloat16, (1, 48, 1428), (48, 48, 1), {"stride": 5, "padding": 6}),
        (torch.float32, (1, 1, 70000), (1, 1, 2), {}),
        # Minutes, of wide rows and of strided ones.
        (torch.float32, (1, 33, 684), (2, 33, 3), {}),
        (torch.float32, (1, 384, 3000), (384, 384, 3), {"stride": 2, "padding": 1}),
    ],
    ids=[
        "masked",
        "masked-groups",
        "fill",
        "fill-dilated",
        "fill-bf16",
        "row",
        "wide-rows",
        "strided-rows",
    ],
)
def test_convolution_compiles(
    dtype: torch.dtype, shape: tuple, weight: tuple, config: dict
) -> None:
    x, w = _ints(shape, dtype, 0), _ints(weight, dtype, 1)
    out, _ = conv_nd(x, w, **config)
    assert torch.equal(out, F.conv1d(x.double(), w.double(), **config).to(dtype))


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("shape", "weight", "config"),
    [
        ((2, 1, 64, 100), (16, 1, 5, 1), {"padding": (2, 0)}),
        (
            (1, 1, 5, 5, 128),
            (1, 1, 2, 1, 1),
            {"padding": (6, 0, 0), "dilation": (4, 1, 1)},
        ),
        ((2, 16, 16, 14, 14), (16, 16, 3, 1, 1), {"padding": (1, 0, 0)}),
    ],
    ids=["2d", "3d", "3d-channels"],
)
def test_joined_rows_compile(shape: tuple, weight: tuple, config: dict) -> None:
    """A kernel of size 1 in the last dims joins the rows to thousands of outputs: as
    one tile, two of these ran into the compile time limit."""
    x, w = _ints(shape, torch.bfloat16, 0), _ints(weight, torch.bfloat16, 1)
    out, _ = conv_nd(x, w, **config)
    reference = F.conv2d if x.dim() == 4 else F.conv3d
    expected = reference(x.double(), w.double(), **config)
    assert torch.equal(out, expected.to(torch.bfloat16))


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("shape", "weight", "stride"),
    [
        # LLVM shrinks a load to 8k+1 of its lanes.
        ((1, 1, 8, 1), (1, 4, 2, 4), (1, 4)),
        ((1, 3, 2, 1), (3, 5, 1, 3), (1, 2)),
        # Loads of 17 lanes, moved element by element.
        ((2, 33, 3, 2, 31), (33, 17, 3, 2, 4), (1, 1, 1)),
    ],
)
def test_transposed_convolution_compiles(
    shape: tuple, weight: tuple, stride: tuple
) -> None:
    x, w = _ints(shape, torch.bfloat16, 0), _ints(weight, torch.bfloat16, 1)
    out, _ = conv_transpose_nd(x, w, None, stride)
    reference = F.conv_transpose2d if x.dim() == 4 else F.conv_transpose3d
    expected = reference(x.double(), w.double(), None, stride)
    assert torch.equal(out, expected.to(torch.bfloat16))
