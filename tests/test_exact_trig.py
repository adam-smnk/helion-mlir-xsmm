"""``exact_trig``: the ``afn`` lighthouse's vectorization puts on sines and cosines
is dropped, everything else is left alone; and a Helion sine reaches the XeVM IR as
OpenCL's ``sin``, not the native one. The rewrite is IR only; the kernel check
lowers XPU IR without a device."""

from __future__ import annotations

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from tests.harness import lower_xpu

from helion_mlir_backend._compiler.mlir_transforms.exact_trig import restore_exact_trig


def _module(body: str) -> str:
    return f"""
func.func @f(%x: vector<8xf32>, %s: f32) -> (vector<8xf32>, f32) {{
  {body}
  return %x, %s : vector<8xf32>, f32
}}"""


def _rewrite(text: str) -> tuple[int, str]:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(text)
        count = restore_exact_trig(module)
        assert module.operation.verify()
        return count, str(module)


def test_afn_sines_and_cosines_lose_it() -> None:
    count, text = _rewrite(
        _module(
            """%a = math.sin %x fastmath<afn> : vector<8xf32>
  %b = math.cos %s fastmath<afn> : f32"""
        )
    )
    assert count == 2
    assert "afn" not in text
    assert "math.sin %arg0 : vector<8xf32>" in text
    assert "math.cos %arg1 : f32" in text


@pytest.mark.parametrize(
    "body",
    [
        "%a = math.exp %x fastmath<afn> : vector<8xf32>",
        "%a = math.sin %x fastmath<fast> : vector<8xf32>",
        "%a = math.cos %s fastmath<nnan,afn> : f32",
        "%a = math.sin %x : vector<8xf32>",
        "%a = math.tan %s fastmath<afn> : f32",
    ],
    ids=["exp", "fast", "afn_and_more", "no_flags", "tan"],
)
def test_other_ops_and_flags_are_untouched(body: str) -> None:
    text = _module(body)
    count, rewritten = _rewrite(text)
    assert count == 0
    with ir.Context():
        assert str(ir.Module.parse(text)) == rewritten


def _sin_cos(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.sin(x[tile]) + torch.cos(x[tile])
    return out


@pytest.mark.isolated
def test_kernel_keeps_opencl_sin_and_cos() -> None:
    """Regression (lighthouse ``1ac8665``): without the stage, the kernel calls
    ``__spirv_ocl_native_sin`` and ``native_cos``."""
    x = torch.zeros(64, 256, dtype=torch.float32)
    kernel = helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[8, 256]),
    )(_sin_cos)
    text = lower_xpu(kernel, [x], stop_at="xevm")
    assert "native_sin" not in text
    assert "native_cos" not in text
    assert "__spirv_ocl_sin" in text
    assert "__spirv_ocl_cos" in text
