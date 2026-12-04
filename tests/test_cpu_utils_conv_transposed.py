"""``helion_mlir_utils.conv_transposed``: the split into phases (plain torch, fp64)
and the kernels, against torch."""

from __future__ import annotations

import importlib
import random

import helion.language as hl
from helion_mlir_utils import conv_transpose_nd
from helion_mlir_utils import conv_transposed
from helion_mlir_utils import supports_conv_transposed
from helion_mlir_utils.conv_transposed import axis_plan
from helion_mlir_utils.conv_transposed import phase_parts
from helion_mlir_utils.conv_transposed import plan_axes
from helion_mlir_utils.conv_transposed import tap_weights
import pytest
import torch
from torch import Tensor
import torch.nn.functional as F

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir

_CONVT = (F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d)


def _by_phases(x: Tensor, weight: Tensor, groups: int, **options: object) -> Tensor:
    """The planned correlations with plain torch ops."""
    n, ic, *sizes = x.shape
    axes = plan_axes(sizes, weight.shape[2:], **options)
    pads = [a for axis in reversed(axes) for a in (axis.low, axis.high)]
    xp = F.pad(x, pads)
    xp = xp.view(n, groups, ic // groups, *xp.shape[2:])
    oc = weight.shape[1] * groups
    out = x.new_full((n, oc, *(a.size for a in axes)), float("nan"))
    for part in phase_parts(axes):
        y = x.new_zeros(n, groups, oc // groups, *part.counts)
        if part.kernel:
            taps = tap_weights(weight, groups, part.kernel).unbind(1)
            for w, offset in zip(taps, part.offsets, strict=True):
                assert min(offset) >= 0
                window = xp
                for axis, (c, j) in enumerate(zip(offset, part.counts, strict=True)):
                    window = window.narrow(3 + axis, c, j)
                y += torch.einsum("goi,ngi...->ngo...", w, window)
        where = [
            slice(p, None, a.stride) for p, a in zip(part.phase, axes, strict=True)
        ]
        out[(slice(None), slice(None), *where)] = y.reshape(n, oc, *part.counts)
    return out


# Kernel, stride, padding, output padding, dilation, groups of the KernelBench
# problems with transposed convolutions.
_KERNELBENCH = {
    57: ((3, 3), 1, 0, 0, 1, 1),
    58: ((3, 5, 7), 1, 0, 0, 1, 1),
    64: ((3,), 1, 0, 0, 1, 1),
    65: ((3, 7), 1, 0, 0, 1, 1),
    72: ((3, 5, 7), 2, (1, 2, 3), 1, 1, 4),
    73: ((3, 3, 3), 2, 1, 0, 1, 1),
    74: ((5,), 1, 0, 0, 3, 1),
    75: ((3, 5), (2, 3), (1, 2), 0, (2, 1), 4),
    77: ((3, 3, 3), 2, 1, 0, 2, 1),
    78: ((3, 7), 1, (1, 3), 0, 1, 1),
    79: ((3,), 2, 1, 0, 2, 1),
    81: ((3, 3), 5, 1, 0, 2, 1),
}


def _check_plan(sizes: list[int], config: tuple) -> None:
    kernel, stride, padding, output_padding, dilation, groups = config
    x = torch.randn(2, 2 * groups, *sizes, dtype=torch.float64)
    weight = torch.randn(2 * groups, 3, *kernel, dtype=torch.float64)
    options = {
        "stride": stride,
        "padding": padding,
        "output_padding": output_padding,
        "dilation": dilation,
    }
    exact = _CONVT[len(sizes) - 1](x, weight, groups=groups, **options)
    out = _by_phases(x, weight, groups, **options)
    assert out.shape == exact.shape
    assert (out - exact).abs().max() <= 1e-12 * exact.abs().max()


@pytest.mark.parametrize("problem", list(_KERNELBENCH))
def test_plan_of_kernelbench_configs(problem: int) -> None:
    torch.manual_seed(problem)
    config = _KERNELBENCH[problem]
    for sizes in ([6, 4, 5], [1, 3, 2], [9, 7, 8]):
        _check_plan(sizes[: len(config[0])], config)


def test_plan_of_random_configs() -> None:
    """Every axis its own kernel, stride, dilation (coprime or not), padding (also
    beyond the kernel's reach) and output padding."""
    rng = random.Random(0)
    torch.manual_seed(0)
    checked = 0
    while checked < 250:
        axes = rng.choice([1, 2, 2, 3])
        kernel = [rng.randrange(1, 5) for _ in range(axes)]
        stride = [rng.randrange(1, 6) for _ in range(axes)]
        dilation = [rng.randrange(1, 5) for _ in range(axes)]
        padding = [rng.randrange(4) for _ in range(axes)]
        extra = [
            rng.randrange(max(s, d)) for s, d in zip(stride, dilation, strict=True)
        ]
        sizes = [rng.randrange(1, 7) for _ in range(axes)]
        plans = plan_axes(sizes, kernel, stride, padding, extra, dilation)
        if min(p.size for p in plans) < 1:
            continue
        groups = rng.choice([1, 1, 2, 3])
        _check_plan(sizes, (kernel, stride, padding, extra, dilation, groups))
        checked += 1


def test_axis_plan() -> None:
    # Stride 1: one phase, the kernel flipped, its whole reach of zeros around.
    plan = axis_plan(10, 3, 1, 0, 0, 1)
    assert plan[:3] == (12, 2, 2)
    assert plan.phases == ((12, ((0, 2), (1, 1), (2, 0))),)
    # Stride 5, dilation 2, 3 taps: one tap in three of the phases, none in the rest.
    plan = axis_plan(32, 3, 5, 1, 0, 2)
    assert [len(p.taps) for p in plan.phases] == [0, 1, 0, 1, 1]
    # Padding beyond the kernel's reach crops the input: no zeros before.
    assert axis_plan(10, 1, 1, 2, 0, 1) == (6, 0, 0, ((6, ((0, 2),)),), 1)


# Shape, output channels, then kernel, stride, padding, output padding, dilation,
# groups.
_CASES = [
    # One phase: 1-D long, 2-D and 3-D, padding up to and beyond the kernel's reach.
    ((2, 32, 290), 17, (3,), 1, 0, 0, 1, 1),
    ((1, 33, 1001), 65, (5,), 1, 0, 0, 3, 1),
    ((1, 6, 33), 10, (5,), 1, 2, 0, 3, 2),
    ((3, 32, 7, 30), 33, (3, 5), 1, (2, 0), 0, (1, 2), 1),
    ((1, 3, 9, 40), 4, (2, 1), 1, (3, 1), 0, 1, 1),
    ((1, 8, 3, 4, 31), 16, (2, 3, 2), 1, (0, 1, 0), 0, (2, 1, 1), 1),
    # Planes as one run: ends that overlap the last run or a run only, channels that
    # aren't whole tiles, dilated rows, a kernel larger than the input.
    ((2, 33, 3, 2, 31), 17, (3, 2, 4), 1, 0, 0, 1, 1),
    ((1, 32, 2, 3, 40), 8, (2, 3, 3), 1, 0, 0, (1, 2, 3), 1),
    ((1, 6, 1, 1, 30), 40, (4, 3, 3), 1, 0, 0, 1, 1),
    # Planes that aren't neighbours.
    ((1, 4, 3, 4, 20), 8, (2, 3, 3), 1, 0, 0, (2, 1, 1), 1),
    # One tap along rows and columns, runs that cover planes, channels that are cut.
    ((1, 4, 1, 8, 8), 4, (3, 1, 1), 1, 0, 0, 1, 1),
    ((2, 1, 3, 4, 16), 40, (2, 1, 1), 1, 0, 0, 1, 1),
    # Two phases: rows of more and fewer outputs than a run, kernel 1 (a phase
    # without taps), all taps in one phase, more output than the stride reaches.
    ((2, 32, 131), 64, (3,), 2, 1, 0, 1, 1),
    ((1, 5, 100), 15, (4,), 2, 0, 1, 1, 1),
    ((1, 4, 50), 3, (1,), 2, 0, 1, 1, 1),
    ((2, 32, 70), 8, (3,), 2, 1, 0, 2, 1),
    ((1, 2, 2), 1, (2,), 4, 0, 2, 2, 1),
    # A row shorter than the stride.
    ((1, 4, 3), 8, (2,), 5, 5, 0, 1, 1),
    # Every length of the last run modulo the stride.
    ((1, 4, 33), 8, (5,), 3, 0, 0, 1, 1),
    ((1, 4, 33), 8, (5,), 3, 1, 0, 1, 1),
    ((1, 4, 33), 8, (5,), 3, 1, 1, 1, 1),
    # Dilation coprime with the stride, or not.
    ((1, 33, 40), 17, (4,), 3, 2, 0, 4, 1),
    ((1, 4, 40), 6, (3,), 4, 1, 3, 2, 1),
    # Rows with phases of their own, everything different per axis, groups.
    ((2, 8, 5, 37), 12, (3, 4), (2, 3), (1, 2), (1, 0), (2, 1), 4),
    ((1, 32, 4, 9), 64, (3, 3), 5, 1, 0, 2, 1),
    ((3, 6, 3, 4, 17), 4, (2, 3, 5), (2, 1, 2), (0, 1, 3), (1, 0, 1), 1, 2),
]


def _ids(case: tuple) -> str:
    shape, *rest = case
    return "x".join(map(str, shape)) + "-" + "-".join(map(str, rest)).replace(" ", "")


def _max_error(out: Tensor, exact: Tensor) -> float:
    return ((out.double() - exact).abs().max() / exact.abs().max()).item()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case", _CASES, ids=_ids)
def test_against_fp64(case: tuple, dtype: torch.dtype) -> None:
    """Random inputs, then an impulse (a shifted or flipped tap is off by its whole
    value), then other weights in the same tensor; contiguous outputs."""
    shape, oc, kernel, stride, padding, extra, dilation, groups = case
    options = (stride, padding, extra, groups, dilation)
    convolve = _CONVT[len(kernel) - 1]
    torch.manual_seed(0)
    weight = torch.randn(shape[1], oc // groups, *kernel).to(dtype)
    bias = torch.randn(oc).to(dtype)
    impulse = torch.zeros(shape)
    impulse[0, 0].view(-1)[0] = impulse[-1, -1].view(-1)[-1] = 1.0
    inputs = [torch.randn(shape), impulse, torch.randn(shape)]
    cache = None
    for i, x in enumerate(inputs):
        if i == 2:
            weight.mul_(-0.5).add_(0.25)
        x = x.to(dtype)
        out, cache = conv_transpose_nd(x, weight, bias, *options, cache=cache)
        exact = convolve(x.double(), weight.double(), bias.double(), *options)
        assert out.shape == exact.shape and out.dtype == dtype
        assert out.is_contiguous()
        limit = 2.0**-8 if dtype == torch.bfloat16 else 1e-6
        assert _max_error(out, exact) <= limit


def test_zeros_outside_the_window_are_zeros() -> None:
    """Infinite and NaN inputs reach only the outputs that read them."""
    weight = torch.ones(2, 3, 3, 3)
    x = torch.ones(1, 2, 6, 40)
    x[0, 0, 2, 5], x[0, 1, 5, 39] = float("nan"), float("inf")
    for stride in (1, 2):
        for dtype in (torch.float32, torch.bfloat16):
            out, _ = conv_transpose_nd(x.to(dtype), weight.to(dtype), None, stride, 1)
            exact = F.conv_transpose2d(x, weight, None, stride, 1)
            assert torch.equal(out.isfinite(), exact.isfinite())


def test_zeros_shared_by_rows_and_planes_are_zeros() -> None:
    weight = torch.ones(32, 8, 2, 3, 3, dtype=torch.bfloat16)
    x = torch.ones(1, 32, 3, 4, 20, dtype=torch.bfloat16)
    x[0, 0, 1, 3, 19], x[0, 1, 0, 2, 0] = float("nan"), float("inf")
    out, _ = conv_transpose_nd(x, weight)
    exact = F.conv_transpose3d(x.float(), weight.float())
    assert torch.equal(out.isfinite(), exact.isfinite())


@pytest.mark.isolated
def test_phases_reach_amx(monkeypatch: pytest.MonkeyPatch) -> None:
    """The products of the phases start from one constant."""
    module = importlib.import_module("helion_mlir_utils.conv_transposed")
    calls = []
    monkeypatch.setattr(module, "call_bound", lambda *call: calls.append(call))
    x = torch.zeros(2, 64, 9, dtype=torch.bfloat16)
    conv_transpose_nd(x, torch.zeros(64, 64, 3, dtype=x.dtype), None, 2, 1, 0, 1, 2)
    ((kernel, tensors, numbers),) = calls
    constants = [hl.constexpr(number) for number in numbers]
    lowered = lower_opt_with_amx(
        generate_mlir(kernel, [*tensors, *constants]),
        kernel.fn.__name__,
        lambda stage, _: "x86.vector_contract_to_amx_dot_product" in stage,
    )
    assert lowered is not None
    assert "memref.get_global @__constant_16x16xf32" in str(lowered[0])
    text = str(lowered[1])
    assert "vector.contract" not in text
    assert "x86.amx.tile_mulf" in text


def test_layer_and_fallbacks() -> None:
    torch.manual_seed(0)
    layer = torch.nn.ConvTranspose2d(4, 6, (3, 2), stride=(1, 2), bias=True)
    x = torch.randn(2, 4, 5, 36)
    with torch.no_grad():
        out, cache = conv_transposed(x, layer)
        assert cache is not None
        assert _max_error(out, layer.double()(x.double())) < 1e-6
        # fp64 and a single image without a batch: the layer itself.
        out, cache = conv_transposed(x.double(), layer)
        assert cache is None and torch.equal(out, layer(x.double()))
        layer.float()
        assert torch.equal(conv_transposed(x[0], layer)[0], layer(x[0]))
    weight = torch.ones(4, 2, 3, 3)
    assert not supports_conv_transposed(x, weight, 2, 0, 2)
    assert not supports_conv_transposed(x, weight, 1, 40)
    with pytest.raises(ValueError, match="does not support"):
        conv_transpose_nd(x.double(), weight.double())


def test_cache_is_of_one_config() -> None:
    """Options that keep the output's shape, and another bias, don't reuse a call."""
    torch.manual_seed(0)
    x, weight = torch.randn(1, 4, 40), torch.randn(4, 4, 3)
    cache = None
    for bias, dilation, padding in (
        (torch.randn(4), 1, 1),
        (torch.randn(4), 1, 1),
        (None, 1, 1),
        (None, 2, 2),
    ):
        options = (1, padding, 0, 1, dilation)
        out, cache = conv_transpose_nd(x, weight, bias, *options, cache=cache)
        exact = F.conv_transpose1d(x, weight, bias, *options)
        assert out.shape == x.shape and _max_error(out, exact.double()) < 1e-6


@pytest.mark.parametrize("shape", [(2, 4, 5, 36), (2, 4, 3, 4, 20)])
def test_output_has_the_layout_of_the_input(shape: tuple[int, ...]) -> None:
    kind = torch.nn.ConvTranspose2d if len(shape) == 4 else torch.nn.ConvTranspose3d
    last = torch.channels_last if len(shape) == 4 else torch.channels_last_3d
    layer = kind(4, 6, 3)
    x = torch.randn(shape)
    with torch.no_grad():
        for given in (x, x.contiguous(memory_format=last)):
            out, _ = conv_transposed(given, layer)
            exact = layer(given)
            assert out.stride() == exact.stride()
            assert _max_error(out, exact.double()) < 1e-6


def test_configs_of_many_kernels_are_not_supported() -> None:
    """Their first calls would compile for minutes."""

    def supported(shape: tuple, oc: int, kernel: tuple, dtype=torch.bfloat16, **opts):
        x, weight = torch.zeros(shape, dtype=dtype), torch.zeros(1, dtype=dtype)
        return supports_conv_transposed(x, weight.expand(shape[1], oc, *kernel), **opts)

    # 3 residues of planes with 5 x 7 contractions each, 9 of them.
    assert supported((1, 16, 16, 32, 64), 32, (3, 5, 7))
    assert not supported((1, 16, 16, 32, 64), 32, (9, 5, 7))
    # 2 x 2 phases before the last axis with all taps of the kernel, 5 x 5 phases.
    assert supported((1, 32, 16, 32, 32), 16, (3, 5, 7), stride=2, padding=1)
    assert not supported((1, 32, 16, 32, 32), 16, (3, 5, 7), stride=5)
    # Long rows with an input per tap.
    assert supported((1, 32, 16, 200), 32, (3, 7), torch.float32)
    assert not supported((1, 32, 16, 200), 32, (11, 11), torch.float32)
    assert not supported((1, 32, 16, 200), 32, (11, 11))
    # Interleaved phases of every 5th row, with channels that are whole vectors or not.
    f32 = torch.float32
    assert supported((1, 4, 6, 112), 32, (1, 2), f32, stride=5, padding=(6, 0))
    assert not supported((1, 4, 6, 112), 24, (1, 2), f32, stride=5, padding=(6, 0))
    # Long rows, channels that aren't a power of 2, phases of different taps.
    for dtype in (f32, torch.bfloat16):
        options = {"stride": (1, 2, 2), "padding": (2, 0, 0)}
        assert not supported((2, 31, 3, 4, 129), 16, (3, 3, 3), dtype, **options)
        assert supported((2, 32, 3, 4, 129), 16, (3, 3, 3), dtype, **options)
        assert supported((2, 31, 3, 4, 64), 16, (3, 3, 3), dtype, **options)
        assert supported((2, 31, 3, 4, 129), 16, (3, 3, 2), dtype, **options)
        assert supported((2, 31, 1000), 16, (3,), dtype, stride=2)
    # The layer runs them.
    layer = torch.nn.ConvTranspose2d(2, 2, 16, stride=8, padding=4)
    x = torch.randn(1, 2, 8, 8)
    with torch.no_grad():
        out, cache = conv_transposed(x, layer)
        assert cache is None and torch.equal(out, layer(x))

        # Also with the cache of a config that is supported, of the same input.
        other = torch.nn.ConvTranspose2d(2, 2, 3)
        _, cache = conv_transposed(x, other)
        assert cache is not None
        other.weight, other.bias = layer.weight, layer.bias
        other.stride, other.padding = layer.stride, layer.padding
        out, kept = conv_transposed(x, other, cache)
        assert kept is cache and torch.equal(out, layer(x))
