"""``helion_mlir_utils`` kernels that slide a window over ``[N, C, *S]``:
padding, pooling and depthwise convolution, against torch."""

from __future__ import annotations

from helion_mlir_utils import avg_pool_nd
from helion_mlir_utils import depthwise_nd
from helion_mlir_utils import in_format_of
from helion_mlir_utils import max_pool_nd
from helion_mlir_utils import pad_nd
from helion_mlir_utils import supports_depthwise
from helion_mlir_utils import supports_pooling
from helion_mlir_utils.window import per_axis
import pytest
import torch
from torch import Tensor
import torch.nn.functional as F


def _torch_pad(x: Tensor, low: tuple, high: tuple, value: float) -> Tensor:
    amounts = [a for pair in zip(low[::-1], high[::-1], strict=True) for a in pair]
    return F.pad(x, amounts, value=value)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("shape", "low", "high", "value"),
    [
        ((3, 5, 37), (4,), (0,), 0.0),
        ((1, 2, 16), (0,), (3,), float("-inf")),
        ((1, 3, 5, 19), (1, 0), (2, 17), float("-inf")),
        ((2, 3, 4, 33), (0, 5), (0, 1), 0.0),
        ((2, 2, 3, 4, 18), (1, 2, 3), (2, 0, 1), 1.5),
        ((2, 2, 3, 4, 16), (2, 0, 0), (0, 0, 0), 0.0),
    ],
)
def test_pad_nd(
    dtype: torch.dtype, shape: tuple, low: tuple, high: tuple, value: float
) -> None:
    torch.manual_seed(0)
    for _ in range(2):
        x = torch.randn(shape).to(dtype)
        out = pad_nd(x, low, high, value)
        assert torch.equal(out, _torch_pad(x, low, high, value))
        assert out.is_contiguous()


def test_pad_nd_of_a_strided_input() -> None:
    x = torch.randn(6, 5, 4, 3).permute(3, 1, 2, 0)
    assert torch.equal(pad_nd(x, (1, 2), (2, 1)), _torch_pad(x, (1, 2), (2, 1), 0.0))
    assert torch.equal(pad_nd(x, (0, 0), (0, 0)), x)


def test_pad_nd_rejects_bad_operands() -> None:
    x = torch.ones(1, 1, 4, 4)
    with pytest.raises(ValueError, match="per spatial dim"):
        pad_nd(x, (1,), (1,))
    with pytest.raises(ValueError, match="at least 0"):
        pad_nd(x, (1, -1), (1, 1))
    with pytest.raises(ValueError, match="at least 0"):
        pad_nd(x.double(), (1, 1), (1, 1))


_MAX = (F.max_pool1d, F.max_pool2d, F.max_pool3d)
_AVG = (F.avg_pool1d, F.avg_pool2d, F.avg_pool3d)
_CONV = (F.conv1d, F.conv2d)
_DTYPES = [torch.float32, torch.bfloat16]

# Shape, window, stride, padding, dilation. Rows of 3 runs and more are made in runs: of
# 128 outputs at stride 1 (so from 384 on), 64 at stride 2, 16 from stride 8 on.
_WINDOWS = [
    # 1-D: short; one run short of runs; runs, with a last run of 128, 129 and 255.
    ((3, 5, 37), 8, 1, 4, 3),
    ((1, 2, 390), 8, 1, 0, 1),
    ((1, 3, 398), 8, 1, 4, 3),
    ((2, 1, 520), 5, 1, 2, 1),
    ((1, 2, 646), 8, 1, 0, 1),
    # Runs with a stride, and windows that stop short of the row's end.
    ((1, 2, 447), 3, 2, 1, 1),
    ((1, 2, 1001), 5, 3, 2, 2),
    ((1, 2, 600), 11, 11, 0, 1),
    # 2-D: every stride residue, a window larger than the input without padding,
    # everything different per axis.
    ((1, 3, 12, 33), 3, 3, 1, 1),
    ((1, 3, 13, 34), 3, 3, 1, 1),
    ((1, 3, 14, 35), 3, 3, 1, 1),
    ((1, 1, 3, 16), (5, 2), 1, (2, 1), 1),
    ((2, 17, 11, 23), (3, 5), (2, 3), (1, 2), (3, 2)),
    ((1, 2, 5, 460), (3, 4), (1, 2), (1, 2), 1),
    # More rows than are combined in one expression.
    ((1, 2, 22, 40), (17, 2), 1, (3, 0), 1),
    # 3-D.
    ((1, 3, 7, 8, 18), 3, 2, 1, 3),
    ((2, 1, 5, 6, 35), (2, 3, 4), (1, 2, 3), (1, 0, 2), (2, 1, 1)),
    # One output along an axis, whose window reaches into the padding, or with dilation
    # past the end.
    ((1, 2, 1, 6, 16), 3, 2, 1, 1),
    ((1, 2, 2, 6, 16), 3, 2, 1, 1),
    ((1, 2, 6, 1, 16), 3, 2, 1, 1),
    ((1, 2, 5, 8, 16), 3, 2, 1, 3),
    ((1, 2, 1, 16), 3, 2, 1, 1),
    # The widest window of a long row made in runs, and the next one.
    ((1, 1, 500), 63, 1, 31, 1),
    ((1, 1, 500), 64, 1, 0, 1),
    ((1, 1, 500), 8, 1, 4, 10),
    # More padding than a run is long.
    ((1, 1, 900), 40, 8, 20, 1),
]


def _error(out: Tensor, exact: Tensor) -> float:
    return ((out.double() - exact).abs().max() / exact.abs().max()).item()


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("shape", "kernel", "stride", "padding", "dilation"), _WINDOWS)
def test_max_pool(
    dtype: torch.dtype,
    shape: tuple,
    kernel: object,
    stride: object,
    padding: object,
    dilation: object,
) -> None:
    """Equal to torch, also for negative inputs (a padding of zeros would win) and
    for NaN and infinite ones."""
    torch.manual_seed(0)
    axes = len(shape) - 2
    window = (kernel, stride, padding, dilation)
    negative = -1 - torch.rand(shape)
    special = torch.randn(shape)
    special[torch.rand(shape) < 0.02] = float("nan")
    special[torch.rand(shape) < 0.05] = float("inf")
    special[torch.rand(shape) < 0.5] = float("-inf")
    for x in (negative.to(dtype), special.to(dtype)):
        out = max_pool_nd(x, axes, *window)
        expected = _MAX[axes - 1](x, *window)
        assert out.shape == expected.shape
        assert torch.equal(out.isnan(), expected.isnan())
        assert torch.equal(out.nan_to_num(), expected.nan_to_num())


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    ("shape", "kernel", "stride", "padding"),
    [window[:4] for window in _WINDOWS if window[0] != (1, 3, 13, 34)],
)
def test_avg_pool(
    dtype: torch.dtype, shape: tuple, kernel: object, stride: object, padding: object
) -> None:
    torch.manual_seed(0)
    axes = len(shape) - 2
    limit = 1e-6 if dtype == torch.float32 else 2.0**-8
    for _ in range(2):
        x = torch.randn(shape).to(dtype)
        out = avg_pool_nd(x, axes, kernel, stride, padding)
        # Padded first: 3-D average pooling in torch refuses an input smaller than the
        # window, also with padding.
        amounts = per_axis(padding, axes)
        padded = _torch_pad(x.double(), amounts, amounts, 0.0)
        exact = _AVG[axes - 1](padded, kernel, stride)
        assert out.shape == exact.shape
        assert _error(out, exact) < limit


@pytest.mark.parametrize(("w", "padding", "dilation"), [(64, 4, 3), (500, 2, 1)])
def test_max_pool_1d_keeps_the_first_zero(w: int, padding: int, dilation: int) -> None:
    """Of zeros of both signs, as eager does. (In 2-D and 3-D the sign may differ: the
    window's rows are combined first.)"""
    x = torch.zeros(2, 3, w)
    x[torch.rand(x.shape) < 0.5] = -0.0
    out = max_pool_nd(x, 1, 8, 1, padding, dilation)
    expected = F.max_pool1d(x, 8, 1, padding, dilation)
    assert torch.equal(out.signbit(), expected.signbit())


def test_avg_pool_spreads_nan_and_inf_over_their_windows_only() -> None:
    x = torch.zeros(1, 1, 9, 37)
    x[0, 0, 2, 3], x[0, 0, 5, 20], x[0, 0, 8, 36] = map(float, ("nan", "inf", "-inf"))
    out, expected = avg_pool_nd(x, 2, 3, 1, 1), F.avg_pool2d(x, 3, 1, 1)
    assert torch.equal(out.isnan(), expected.isnan())
    assert torch.equal(out.nan_to_num(), expected.nan_to_num())


def test_pooling_defaults_unbatched_and_strided_inputs() -> None:
    """Without a stride it is the window; ``[C, *S]``; a non-contiguous input."""
    x = torch.randn(3, 12, 33)
    assert torch.equal(max_pool_nd(x, 2, 2), F.max_pool2d(x, 2))
    x = torch.randn(33, 12, 3, 2).permute(3, 2, 1, 0)
    assert torch.equal(max_pool_nd(x, 2, 2), F.max_pool2d(x, 2))


def test_supports_pooling() -> None:
    x = torch.ones(1, 1, 8, 8)
    assert supports_pooling(x, 2, 3, None, 1)
    assert not supports_pooling(x, 1, 3)
    assert not supports_pooling(x.double(), 2, 3)
    assert not supports_pooling(x.half(), 2, 3)
    assert not supports_pooling(x, 2, 3, 1, 2)
    assert not supports_pooling(x, 2, 9)
    assert not supports_pooling(x, 2, 3, 0)
    assert not supports_pooling(x[:0], 2, 3)
    with pytest.raises(ValueError, match="supports_pooling"):
        max_pool_nd(x, 2, 9)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    ("shape", "kernel", "stride", "padding", "dilation", "bias"),
    [
        ((2, 3, 37), (5,), 1, 2, 1, True),
        ((1, 2, 450), (7,), 1, 3, 2, False),
        ((1, 2, 447), (3,), 2, 1, 1, True),
        ((1, 17, 9, 33), (3, 3), 1, 0, 1, False),
        ((3, 5, 8, 16), (3, 1), 1, 0, 1, True),
        ((1, 3, 13, 34), (3, 3), 3, 1, 1, False),
        ((1, 3, 14, 35), (3, 3), 3, 1, 1, False),
        ((2, 3, 11, 29), (3, 5), (2, 3), (4, 5), (3, 2), True),
        ((1, 2, 6, 400), (3, 7), 1, (1, 3), 1, True),
        ((1, 2, 2, 16), (5, 2), 1, (2, 1), 1, True),
        # One output row, in the padding.
        ((1, 2, 1, 16), (3, 3), 2, 1, 1, True),
        # A long row with dilation between its input rows, and one too wide for runs.
        ((1, 2, 7, 400), (3, 3), 1, 0, (2, 1), False),
        ((1, 1, 2, 500), (1, 4), 1, 0, (1, 21), False),
        # Many taps.
        ((1, 1, 1, 80), (1, 64), 1, 0, 1, False),
    ],
)
def test_depthwise(
    dtype: torch.dtype,
    shape: tuple,
    kernel: tuple,
    stride: object,
    padding: object,
    dilation: object,
    bias: bool,
) -> None:
    """Random inputs, then one nonzero input element: shifted or flipped taps."""
    torch.manual_seed(0)
    c = shape[1]
    conv = _CONV[len(shape) - 3]
    limit = 1e-6 if dtype == torch.float32 else 2.0**-8
    for _ in range(2):
        weight = torch.randn(c, 1, *kernel).to(dtype)
        b = torch.randn(c).to(dtype) if bias else None
        impulse = torch.zeros(shape)
        impulse[..., -1] = 1.0
        for x in (torch.randn(shape).to(dtype), impulse.to(dtype)):
            out = depthwise_nd(x, weight, b, stride, padding, dilation)
            exact = conv(
                x.double(),
                weight.double(),
                None if b is None else b.double(),
                stride,
                padding,
                dilation,
                c,
            )
            assert out.shape == exact.shape
            assert out.dtype == dtype
            assert (out.double() - exact).abs().max() <= limit * max(
                1.0, exact.abs().max().item()
            )


def test_depthwise_of_strided_operands() -> None:
    x = torch.randn(17, 9, 4, 2).permute(3, 2, 1, 0)
    weight = torch.randn(3, 3, 1, 4).permute(3, 2, 1, 0)
    expected = F.conv2d(x, weight, padding=1, groups=4)
    assert _error(depthwise_nd(x, weight, None, 1, 1), expected.double()) < 1e-6


def test_supports_depthwise() -> None:
    x, weight = torch.ones(1, 4, 8, 8), torch.ones(4, 1, 3, 3)
    assert supports_depthwise(x, weight, 1, 1)
    assert not supports_depthwise(x, torch.ones(8, 1, 3, 3))
    assert not supports_depthwise(x, torch.ones(4, 2, 3, 3))
    assert not supports_depthwise(x, weight, 1, "same")
    assert not supports_depthwise(x.bfloat16(), weight)
    assert not supports_depthwise(x, weight, 1, 0, 4)
    assert not supports_depthwise(x, weight, 0)
    many = torch.ones(4, 1, 13, 13)
    assert not supports_depthwise(x, many, 1, 6)
    with pytest.raises(ValueError, match="supports_depthwise"):
        depthwise_nd(x, weight, None, 1, 0, 4)


def test_in_format_of() -> None:
    """Torch's pooling returns the memory format of its input."""
    x = torch.randn(2, 3, 4, 5)
    last = x.contiguous(memory_format=torch.channels_last)
    for source in (x, last):
        expected = F.max_pool2d(source, 1)
        out = in_format_of(source, x.clone())
        assert out.stride() == expected.stride()
        assert torch.equal(out, expected)
    assert in_format_of(x[0], x[0]).stride() == x[0].stride()


@pytest.mark.isolated
def test_depthwise_bf16_row_with_a_tail_of_9() -> None:
    """KernelBench 82's kernel. LLVM aborted on the masked, rounded tail of the row."""
    torch.manual_seed(0)
    x = torch.rand(1, 4, 32, 521).bfloat16()
    weight = torch.randn(4, 1, 3, 3).bfloat16()
    out = depthwise_nd(x, weight, None, 1, 1)
    exact = F.conv2d(x.double(), weight.double(), padding=1, groups=4)
    assert _error(out, exact) < 2.0**-8
