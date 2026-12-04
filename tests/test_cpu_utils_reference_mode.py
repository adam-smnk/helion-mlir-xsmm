"""The kernels of the convolution and window helpers mean the same in Helion's
reference mode, which runs their code with torch: they don't rely on what only this
backend defines, nor on the block sizes of a config, which that mode ignores."""

from __future__ import annotations

from collections import OrderedDict
import importlib

import helion
from helion.runtime.ref_mode import RefMode
from helion_mlir_utils import avg_pool_nd
from helion_mlir_utils import conv_nd
from helion_mlir_utils import conv_transpose_nd
from helion_mlir_utils import depthwise_nd
from helion_mlir_utils import max_pool_nd
from helion_mlir_utils import pad_nd
import pytest
import torch
from torch import Tensor
import torch.nn.functional as F


@pytest.fixture(params=[torch.bfloat16, torch.float32], ids=["bf16", "f32"])
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


@pytest.fixture(autouse=True)
def kernels(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Runs every kernel that a helper binds in the reference mode; their names."""
    names = []
    bind_kernel = helion.Kernel.bind

    def bind(kernel: helion.Kernel, args: tuple) -> object:
        if kernel.settings.ref_mode == RefMode.EAGER:
            return bind_kernel(kernel, args)
        names.append(kernel.fn.__name__)
        assert not list(bind_kernel(kernel, args).config_spec.block_sizes)
        config = helion.Config()
        return helion.kernel(kernel.fn, ref_mode=RefMode.EAGER, config=config)

    monkeypatch.setattr(helion.Kernel, "bind", bind)
    window = importlib.import_module("helion_mlir_utils.window")
    monkeypatch.setattr(window, "_BOUND", OrderedDict())
    return names


def _ints(*shape: int, dtype: torch.dtype) -> Tensor:
    generator = torch.Generator().manual_seed(sum(shape))
    return torch.randint(-3, 4, shape, generator=generator).to(dtype)


def test_pad(kernels: list[str], dtype: torch.dtype) -> None:
    x = _ints(2, 3, 4, 5, 18, dtype=dtype)
    out = pad_nd(x, (1, 2, 3), (2, 0, 1), 1.5)
    assert torch.equal(out, F.pad(x, (3, 1, 2, 0, 1, 2), value=1.5))
    assert kernels == ["_pad_kernel"]


@pytest.mark.parametrize("stride", [1, 2])
def test_conv_rows(kernels: list[str], dtype: torch.dtype, stride: int) -> None:
    x, weight = _ints(2, 6, 5, 40, dtype=dtype), _ints(18, 3, 3, 3, dtype=dtype)
    bias, options = _ints(18, dtype=dtype), (stride, 1, 1, 2)
    out, _ = conv_nd(x, weight, bias, *options)
    expected = F.conv2d(x.double(), weight.double(), bias.double(), *options)
    assert torch.equal(out, expected.to(dtype))
    assert "_correlate_rows" in kernels


@pytest.mark.parametrize("options", [(1, 0), (3, 0, 2), (1, 1), (1, 2, 2), (2, 1)])
def test_conv_runs(
    monkeypatch: pytest.MonkeyPatch,
    kernels: list[str],
    dtype: torch.dtype,
    options: tuple[int, ...],
) -> None:
    """Long rows: ``(stride, padding, dilation)``. No tile reads past the end of the
    input, where the padding is."""
    conv = importlib.import_module("helion_mlir_utils.conv")
    monkeypatch.setattr(conv, "_MAX_ROW_BYTES", 0)
    x, weight = _ints(1, 4, 150, dtype=dtype), _ints(9, 4, 3, dtype=dtype)
    out, _ = conv_nd(x, weight, None, *options)
    expected = F.conv1d(x.double(), weight.double(), None, *options)
    assert torch.equal(out, expected.to(dtype))
    assert "_correlate_runs" in kernels


@pytest.mark.parametrize(
    ("shape", "oc", "kernel", "options", "name"),
    [
        ((1, 8, 5, 20), 9, (4, 4), (2, 1), "_row_kernel"),
        ((1, 8, 300), 9, (3,), (2, 1), "_run_kernel"),
        ((1, 8, 5, 20), 9, (3, 3), (2, 1, 0, 1, 2), "_bias_kernel"),
        ((1, 8, 3, 5, 14), 16, (2, 3, 3), (1, 0), "_plane_runs_kernel"),
    ],
)
def test_conv_transposed(
    kernels: list[str],
    dtype: torch.dtype,
    shape: tuple[int, ...],
    oc: int,
    kernel: tuple[int, ...],
    options: tuple[int, ...],
    name: str,
) -> None:
    x, weight = _ints(*shape, dtype=dtype), _ints(shape[1], oc, *kernel, dtype=dtype)
    bias = _ints(oc, dtype=dtype)
    out, _ = conv_transpose_nd(x, weight, bias, *options)
    convolve = (F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d)
    convolve = convolve[len(kernel) - 1]
    expected = convolve(x.double(), weight.double(), bias.double(), *options)
    assert torch.equal(out, expected.to(dtype))
    # (The planes are packed for bf16 only.)
    assert name in kernels or (name, dtype) == ("_plane_runs_kernel", torch.float32)


@pytest.mark.parametrize("width", [18, 400])
def test_pooling(kernels: list[str], dtype: torch.dtype, width: int) -> None:
    x = _ints(1, 2, 7, width, dtype=dtype)
    assert torch.equal(max_pool_nd(x, 2, 3, 1, 1), F.max_pool2d(x, 3, 1, 1))
    out = avg_pool_nd(x, 2, 2, 1, 1)
    assert torch.equal(out, F.avg_pool2d(x.double(), 2, 1, 1).to(dtype))
    assert set(kernels) == {"_pool_kernel"}


@pytest.mark.parametrize("width", [18, 400])
def test_depthwise(kernels: list[str], dtype: torch.dtype, width: int) -> None:
    x, weight = _ints(1, 3, 7, width, dtype=dtype), _ints(3, 1, 3, 3, dtype=dtype)
    out = depthwise_nd(x, weight, None, 1, 1)
    expected = F.conv2d(x.double(), weight.double(), None, 1, 1, 1, 3)
    assert torch.equal(out, expected.to(dtype))
    assert kernels == ["_depthwise_kernel"]
