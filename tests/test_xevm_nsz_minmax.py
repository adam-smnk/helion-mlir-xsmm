"""``nsz_reductions``: maximum and minimum reductions get ``nsz``, which XeGPU's lowering
keeps down to the LLVM intrinsics; everything else is left alone. IR only: no XPU or
SPIR-V target needed."""

from __future__ import annotations

import re

import helion
import helion.language as hl
from mlir import ir
import torch

from tests.harness import xpu_tensor

from helion_mlir_backend import lower_mlir
from helion_mlir_backend._compiler.mlir_transforms.nsz_reductions import nsz_reductions


def amax_rows(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    block_n = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_m, tile_n] = x[tile_m, tile_n] - torch.amax(
                x[tile_m, tile_n], dim=-1, keepdim=True
            )
    return out


def _amax_ir(stage: str) -> str:
    kernel = helion.kernel(
        amax_rows,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[64, 64]),
    )
    args = [xpu_tensor(256, 512, dtype=torch.float32)]
    return str(lower_mlir(kernel, args, target="xpu", stop_at=stage))


_MAXIMA = r"llvm\.intr\.maximum[^\n]*"


def test_xegpu_keeps_the_reductions_flag() -> None:
    """``nsz_reductions`` sets ``nsz`` on the reductions, and XeGPU's lowering keeps it
    down to ``llvm.intr.maximum`` (llvm-project 92386596a, in the XPU LLVM 9af38dfa8),
    where a stage once had to put it back. If this fails after an LLVM update, the flag
    is dropped again: helion-mlir-dev's
    ``agent-wiki/upstream-repro/xegpu-reduction-fastmath/``."""
    for stage in ("xevm", "xevm-final"):
        maxima = re.findall(_MAXIMA, _amax_ir(stage))
        assert maxima
        assert all("<nsz>" in line for line in maxima), stage


def test_only_maximum_and_minimum_reductions_of_kernels_get_the_flag() -> None:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(
            """
module attributes {gpu.container_module} {
  gpu.module @k {
    gpu.func @f(%v: vector<64xf32>, %a: f32) kernel {
      %0 = vector.multi_reduction <maximumf>, %v, %a [0] : vector<64xf32> to f32
      %1 = vector.multi_reduction <minimumf>, %v, %a [0] : vector<64xf32> to f32
      %2 = vector.multi_reduction <add>, %v, %a [0] : vector<64xf32> to f32
      %3 = vector.multi_reduction <maximumf>, %v, %a [0] : vector<64xf32> to f32
      gpu.return
    }
  }
  func.func @host(%v: vector<64xf32>, %a: f32) -> f32 {
    %0 = vector.multi_reduction <maximumf>, %v, %a [0] : vector<64xf32> to f32
    return %0 : f32
  }
}"""
        )
        kernel_ops = []

        def visit(op: ir.Operation) -> ir.WalkResult:
            if op.name == "vector.multi_reduction":
                kernel_ops.append(op)
            return ir.WalkResult.ADVANCE

        module.operation.walk(visit)
        # A reduction with its own flags keeps them.
        kernel_ops[3].attributes["fastmath"] = ir.Attribute.parse(
            "#arith.fastmath<nnan>"
        )
        assert nsz_reductions(module) == 2
        assert module.operation.verify()
        text = str(module)
    host = text[text.index("func.func @host") :]
    assert "nsz" not in host
    assert text.count("nsz") == 2
    assert "nnan" in text
