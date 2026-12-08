"""``broadcast_select_conditions`` on handwritten IR: a select of vectors on a
scalar ``i1`` in a GPU kernel takes the condition broadcast; other selects and
selects outside GPU kernels are left untouched."""

from __future__ import annotations

from mlir import ir
import pytest

import helion_mlir_backend  # noqa: F401
from helion_mlir_backend._compiler.mlir_transforms.select_conditions import (
    broadcast_select_conditions,
)

KERNEL = """
module attributes {{gpu.container_module}} {{
  gpu.module @k {{
    gpu.func @f(%c: i1, %m: vector<64xi1>, %a: vector<64xf32>, %b: vector<64xf32>, %x: f32, %y: f32) kernel {{
      {body}
      gpu.return
    }}
  }}
  func.func @host(%c: i1, %a: vector<64xf32>, %b: vector<64xf32>) -> vector<64xf32> {{
    %h = arith.select %c, %a, %b : vector<64xf32>
    return %h : vector<64xf32>
  }}
}}
"""
CASES = {
    "vector select on a scalar condition": (1, "%s = arith.select %c, %a, %b : vector<64xf32>"),
    "vector select on a vector condition": (0, "%s = arith.select %m, %a, %b : vector<64xi1>, vector<64xf32>"),
    "scalar select": (0, "%s = arith.select %c, %x, %y : f32"),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_select(name: str) -> None:
    expected, body = CASES[name]
    with ir.Context():
        module = ir.Module.parse(KERNEL.format(body=body))
        before = str(module)
        assert broadcast_select_conditions(module) == expected
        assert module.operation.verify()
        text = str(module)
        host = text.split("func.func @host")[1]
        assert "vector.broadcast" not in host  # outside the kernel: untouched
        if not expected:
            assert text == before
            return
        kernel = text.split("gpu.module")[1].split("func.func @host")[0]
        assert "vector.broadcast %arg0 : i1 to vector<64xi1>" in kernel
