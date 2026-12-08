"""``x.view(dtype)`` between dtypes of one width: the bits of each element read as the
other type, against torch's own view (bit for bit). Views to another width, which
change the shape, and bool and complex views are refused."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import helion.language as hl
import pytest
import torch

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError

if TYPE_CHECKING:
    from collections.abc import Callable


def kernel(*blocks: int) -> Callable[[object], helion.Kernel]:
    return helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=list(blocks)),
    )


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def ids(dtype: object) -> str | None:
    return str(dtype).removeprefix("torch.") if isinstance(dtype, torch.dtype) else None


@kernel(8)
def viewed(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for t in hl.tile(x.size(0)):
        out[t] = x[t].view(out.dtype)
    return out


def floats_with_edges(dtype: torch.dtype, n: int = 21) -> torch.Tensor:
    """Random values plus signed zeros, infinities, a NaN and a subnormal; 21, so the
    last tile of 8 is partial."""
    x = torch.randn(n).to(dtype)
    tiny = torch.finfo(dtype).tiny / 4
    edges = [0.0, -0.0, float("inf"), float("-inf"), float("nan"), tiny]
    x[: len(edges)] = torch.tensor(edges).to(dtype)
    return x


PAIRS = [
    (torch.float32, torch.int32),
    (torch.int32, torch.float32),
    (torch.bfloat16, torch.int16),
    (torch.int16, torch.bfloat16),
    (torch.float16, torch.int16),
    (torch.bfloat16, torch.float16),
    (torch.int8, torch.uint8),
    (torch.uint8, torch.int8),
    (torch.float64, torch.int64),
]


@pytest.mark.parametrize(("src", "dst"), PAIRS, ids=ids)
def test_views_keep_the_bits(src: torch.dtype, dst: torch.dtype) -> None:
    if src.is_floating_point:
        x = floats_with_edges(src)
    else:
        info = torch.iinfo(src)
        x = torch.randint(info.min, info.max, (21,), dtype=torch.int64).to(src)
        x[:3] = torch.tensor([info.min, info.max, 0]).to(src)
    out = viewed(x, torch.empty(x.shape, dtype=dst))
    assert out.dtype == dst
    assert torch.equal(out.view(torch.uint8), x.view(dst).view(torch.uint8))


@kernel(16)
def abs_by_bits(x: torch.Tensor) -> torch.Tensor:
    """|x| by clearing the sign bit: a view, an integer op, a view back."""
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t] = (x[t].view(torch.int32) & 0x7FFFFFFF).view(torch.float32)
    return out


def test_integer_ops_between_views() -> None:
    x = floats_with_edges(torch.float32, 40)
    out = abs_by_bits(x)
    assert torch.equal(out.view(torch.int32), x.abs().view(torch.int32))


@kernel(16)
def e4m3_to_float(b: torch.Tensor) -> torch.Tensor:
    """fp8 e4m3fn bytes to f32: the byte's sign, exponent and mantissa moved into an
    f32's bits, then scaled by 2^120 (the exponent biases' difference). Subnormal
    bytes land on f32 subnormals, which the scale makes exact."""
    out = torch.empty(b.shape, dtype=torch.float32)
    for t in hl.tile(b.size(0)):
        v = b[t].to(torch.int32)
        bits = ((v & 0x80) << 24) | ((v & 0x7F) << 20)
        out[t] = bits.view(torch.float32) * 1.329227995784916e36
    return out


def test_fp8_decoding_by_bits() -> None:
    b = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    wanted = b.view(torch.float8_e4m3fn).float()
    out = e4m3_to_float(b)
    finite = ~torch.isnan(wanted)  # 0x7F/0xFF are NaN in e4m3fn, 480 here
    assert torch.equal(out[finite], wanted[finite])


@kernel()
def scalar_view(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for i in hl.grid(x.size(0)):
        out[i] = x[i].view(torch.int32) >> 23
    return out


def test_scalar_views() -> None:
    x = torch.tensor([1.0, 2.0, 0.5, -4.0, 3.0e38])
    out = scalar_view(x, torch.zeros(5, dtype=torch.int32))
    assert torch.equal(out, x.view(torch.int32) >> 23)


@pytest.mark.parametrize(
    ("src", "dst", "message"),
    [
        (torch.float32, torch.bfloat16, "another width"),
        (torch.int32, torch.int64, "another width"),
        (torch.uint8, torch.bool, "another width"),
    ],
    ids=["narrower", "wider", "bool"],
)
def test_other_views_are_refused(
    src: torch.dtype, dst: torch.dtype, message: str
) -> None:
    with pytest.raises(UnsupportedOperationError, match=message):
        generate_mlir(viewed, [torch.ones(16, dtype=src), torch.ones(16, dtype=dst)])


def test_complex_views_are_refused() -> None:
    """A view through a complex dtype of the same width is refused by the view
    itself (arith.bitcast takes no complex element), naming why."""

    @helion.kernel(
        backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16])
    )
    def through_complex(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            out[t] = x[t].view(torch.complex64).view(torch.int64)
        return out

    with pytest.raises(UnsupportedOperationError, match="a complex element"):
        generate_mlir(through_complex, [torch.ones(16, dtype=torch.int64)])
