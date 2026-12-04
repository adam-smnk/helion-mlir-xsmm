"""``helion_mlir_utils`` convolutions against torch in fp64, on small integers: every
sum is exact in f32, so the result is the fp64 one rounded once."""

from __future__ import annotations

import importlib

from helion_mlir_utils import conv_layer
from helion_mlir_utils import conv_nd
from helion_mlir_utils import correlation
import pytest
import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir

_BF16 = torch.bfloat16
_F32 = torch.float32


def _ints(*shape: int, dtype: torch.dtype, seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, shape, generator=generator).to(dtype)


def _torch_conv(x: Tensor, w: Tensor, b: Tensor | None, config: dict) -> Tensor:
    conv = (F.conv1d, F.conv2d, F.conv3d)[w.dim() - 3]
    out = conv(x.double(), w.double(), None if b is None else b.double(), **config)
    return out.to(x.dtype)


def _check(
    shape: tuple[int, ...],
    oc: int,
    kernel: tuple[int, ...],
    dtype: torch.dtype,
    bias: bool,
    config: dict,
) -> None:
    """Two calls with other inputs, then one with other weights."""
    ic = shape[1] // config.get("groups", 1)
    w = _ints(oc, ic, *kernel, dtype=dtype, seed=1)
    b = _ints(oc, dtype=dtype, seed=2) if bias else None
    cache = None
    for seed in (3, 4, 5):
        if seed == 5:
            w = _ints(oc, ic, *kernel, dtype=dtype, seed=6)
        x = _ints(*shape, dtype=dtype, seed=seed)
        out, cache = conv_nd(x, w, b, cache=cache, **config)
        assert torch.equal(out, _torch_conv(x, w, b, config))
        assert out.is_contiguous()


# shape, output channels, kernel, bias, config
_CASES = {
    # K is whole AMX steps per shift; a last block overlapping the first.
    "whole_steps": ((2, 32, 6, 70), 32, (2, 3), False, {}),
    # Rows padded along every dim, dilated; K padded to whole steps.
    "dilated_padded": ((2, 6, 11, 41), 32, (3, 4), True, {"padding": (2, 4), "dilation": (2, 3)}),
    # A stride along every dim, odd channels: pairs run over the rows.
    "strided": ((1, 3, 13, 60), 32, (5, 5), True, {"stride": 4, "padding": 2}),
    "stride_3d": ((2, 4, 5, 6, 37), 16, (2, 3, 2), False, {"stride": (2, 1, 2), "dilation": (1, 2, 1)}),
    # A last kernel dim of 1 joins the rows of the dim before it.
    "joined_rows": ((2, 3, 6, 8, 10), 32, (3, 3, 1), False, {}),
    # A last kernel dim of 1 that does not: padded, or behind a stride.
    "padded_last_dim": ((2, 3, 6, 9), 16, (3, 1), False, {"padding": (0, 2)}),
    "stride_before": ((2, 3, 9, 10), 16, (3, 1), False, {"stride": (2, 1)}),
    "pointwise": ((2, 32, 5, 7), 48, (1, 1), True, {}),
    # Output channels short of a register block; groups.
    "ragged_channels": ((1, 20, 6, 45), 68, (3, 2), True, {"groups": 4}),
    "one_channel": ((1, 3, 5, 40), 1, (2, 3), False, {}),
    # Rows shorter than a register block.
    "short_rows": ((3, 16, 6, 20), 16, (3, 3), False, {}),
    "one_column": ((2, 16, 5, 3), 32, (3, 3), False, {}),
    "conv1d": ((2, 17, 67), 33, (3,), False, {}),
    # Two blocks of one tile start from equal accumulators: the second one's result
    # contained the first one's on AMX.
    "equal_accumulators": ((1, 2, 127), 64, (1,), True, {"stride": 3, "padding": 6, "groups": 2}),
}  # fmt: skip


@pytest.mark.parametrize("dtype", [_BF16, _F32], ids=["bf16", "f32"])
@pytest.mark.parametrize("case", _CASES)
def test_rows(case: str, dtype: torch.dtype) -> None:
    shape, oc, kernel, bias, config = _CASES[case]
    _check(shape, oc, kernel, dtype, bias, config)


@pytest.mark.parametrize("start", range(1, 131, 10))
def test_output_widths(start: int) -> None:
    """Every output width from 1 to 130, each with one of few output channels: one or
    two register blocks, alone or overlapping, with and without a loop over them.

    Two blocks of few channels (35 to 62 columns) compile to much more code than the
    rest: each channel count takes one width with at most 16 columns in the second
    block and one with more, and the other widths take 16 or 33 channels."""
    channels = (1, 3, 5, 16, 33)
    few = (35, 46, 47, 50, 61, 62)
    for width in range(start, start + 10):
        oc = channels[width % len(channels)]
        if 35 <= width <= 62 and oc <= 5 and width not in few:
            oc = 16 if width % 2 else 33
        x = _ints(1, 2, width + 1, dtype=_BF16)
        w = _ints(oc, 2, 2, dtype=_BF16, seed=1)
        out, _ = conv_nd(x, w)
        expected = _torch_conv(x, w, None, {})
        assert torch.equal(out, expected), f"{width} columns, {oc} channels"


@pytest.mark.parametrize("dtype", [_BF16, _F32], ids=["bf16", "f32"])
@pytest.mark.parametrize(
    ("channels", "length", "config"),
    [
        (32, 170, {}),
        (5, 101, {"stride": 3, "dilation": 4, "padding": 2}),
    ],
    ids=["whole_steps", "strided"],
)
def test_runs(
    monkeypatch: pytest.MonkeyPatch,
    channels: int,
    length: int,
    config: dict,
    dtype: torch.dtype,
) -> None:
    """Rows too long for a tile, in runs, the last one partial."""
    conv = importlib.import_module("helion_mlir_utils.conv")
    monkeypatch.setattr(conv, "_MAX_ROW_BYTES", 0)
    _check((2, channels, length), 32, (3,), dtype, True, config)


@pytest.mark.parametrize("dtype", [_BF16, _F32], ids=["bf16", "f32"])
def test_correlation_of_any_taps(dtype: torch.dtype) -> None:
    """Taps that aren't all pairs of a row and a shift, in no order."""
    taps = [(1, 0), (0, 3), (0, 0)]
    x = _ints(2, 4, 5, 40, dtype=dtype)
    w = _ints(2, 3, 32, 2, dtype=dtype, seed=1)
    out = correlation(w, taps, (4, 37))(x)
    expected = torch.zeros(2, 2, 32, 4, 37, dtype=torch.float64)
    groups = x.double().view(2, 2, 2, 5, 40)
    for t, (d, s) in enumerate(taps):
        tile = groups[..., d : d + 4, s : s + 37]
        expected += torch.einsum("goc,ngcdw->ngodw", w[:, t].double(), tile)
    assert torch.equal(out, expected.flatten(1, 2).to(dtype))


def test_cache_is_of_one_config() -> None:
    """Another bias or dilation with the cache of a call: no stale result."""
    x = _ints(1, 4, 6, 40, dtype=_BF16)
    w = _ints(16, 4, 3, 3, dtype=_BF16, seed=1)
    cache = None
    for bias, config in (
        (_ints(16, dtype=_BF16, seed=2), {}),
        (_ints(16, dtype=_BF16, seed=3), {}),
        (None, {}),
        (None, {"dilation": 2}),
        (None, {"dilation": (2, 1)}),
    ):
        out, cache = conv_nd(x, w, bias, cache=cache, **config)
        assert torch.equal(out, _torch_conv(x, w, bias, config))


def test_impulses() -> None:
    """Each weight reaches its own output: taps aren't swapped or shifted."""
    x = torch.zeros(1, 1, 5, 37, dtype=_BF16)
    x[0, 0, 2, 18] = 1
    w = torch.arange(1, 19, dtype=_F32).view(1, 1, 3, 6).to(_BF16)
    out, _ = conv_nd(x, w)
    assert torch.equal(out, _torch_conv(x, w, None, {}))
    assert sorted(out[out != 0].tolist()) == list(range(1, 19))


def _contractions_off_amx(
    monkeypatch: pytest.MonkeyPatch, shape: tuple, oc: int, kernel: tuple
) -> tuple[int, int]:
    """Contractions left as vector ops, and AMX ones, after the AMX rewrite."""
    conv = importlib.import_module("helion_mlir_utils.conv")
    calls = []
    monkeypatch.setattr(
        conv, "bound_kernel", lambda key, _: lambda *args: calls.append((key[0], args))
    )
    conv_nd(
        torch.zeros(shape, dtype=_BF16),
        torch.zeros(oc, shape[1], *kernel, dtype=_BF16),
    )
    ((helion_kernel, args),) = calls
    name = helion_kernel.fn.__name__
    lowered = lower_opt_with_amx(
        generate_mlir(helion_kernel, args),
        name,
        lambda stage, _: "x86.vector_contract_to_amx_dot_product" in stage,
    )
    assert lowered is not None
    text = str(lowered[1])
    return text.count("vector.contract"), text.count("x86.amx.tile_mulf")


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("shape", "oc", "kernel"),
    [
        # Several rows and shifts of whole steps: merged dims of K.
        ((2, 64, 6, 70), 64, (3, 3)),
        # K short of one AMX step.
        ((2, 3, 6, 70), 64, (3, 3)),
        ((2, 32, 170), 32, (1,)),
    ],
    ids=["merged", "short", "one_step"],
)
def test_contractions_reach_amx(
    monkeypatch: pytest.MonkeyPatch, shape: tuple, oc: int, kernel: tuple
) -> None:
    off, on = _contractions_off_amx(monkeypatch, shape, oc, kernel)
    assert off == 0
    assert on > 0


def test_layer() -> None:
    """The module's config; f16 in f32; channels-last in, channels-last out."""
    layer = nn.Conv2d(4, 16, (3, 2), stride=(1, 2), padding=1, dtype=torch.float16)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.copy_(_ints(*parameter.shape, dtype=torch.float16))
        x = _ints(2, 4, 6, 40, dtype=torch.float16)
        config = {"stride": (1, 2), "padding": 1}
        expected = _torch_conv(x, layer.weight, layer.bias, config)
        out, cache = conv_layer(x, layer)
        assert torch.equal(out, expected)
        last = x.contiguous(memory_format=torch.channels_last)
        out, second = conv_layer(last, layer, cache)
        assert torch.equal(out, expected)
        assert out.is_contiguous(memory_format=torch.channels_last)
        assert second is not None


def test_layer_with_tuples_of_one() -> None:
    """One value for all dims, as a tuple."""
    config = {"stride": (2,), "padding": (1,), "dilation": (2,)}
    layer = nn.Conv2d(4, 16, 3, dtype=_F32, **config).requires_grad_(False)
    for parameter in layer.parameters():
        parameter.copy_(_ints(*parameter.shape, dtype=_F32))
    x = _ints(2, 4, 9, 40, dtype=_F32)
    expected = _torch_conv(x, layer.weight, layer.bias, config)
    assert torch.equal(conv_layer(x, layer)[0], expected)


@pytest.mark.parametrize(
    "change", ["same", "reflect", "unbatched", "empty", "fp64", "mixed"]
)
def test_layer_falls_back(change: str) -> None:
    """What the kernels don't cover is the layer's own call."""
    options = {"same": {"padding": "same"}, "reflect": {"padding": 1}}.get(change, {})
    if change == "reflect":
        options["padding_mode"] = "reflect"
    layer = nn.Conv1d(4, 8, 3, **options)
    x = torch.randn({"unbatched": (4, 20), "empty": (0, 4, 20)}.get(change, (2, 4, 20)))
    if change == "fp64":
        layer, x = layer.double(), x.double()
    if change == "mixed":
        x = x.double()
        with pytest.raises(RuntimeError):
            conv_layer(x, layer)
        return
    with torch.no_grad():
        out, cache = conv_layer(x, layer)
        assert torch.equal(out, layer(x))
    assert cache is None


def test_too_short_raises_as_torch() -> None:
    layer = nn.Conv1d(4, 8, 5)
    with pytest.raises(RuntimeError):
        conv_layer(torch.randn(2, 4, 3), layer)
