"""``scale_small_divisors``: f32 divisions by a computed divisor in XeVM modules divide
operands scaled when the divisor is tiny; what it leaves alone. On the device:
``tests/test_xpu_runtime.py``'s ``test_l1_norm_problem_with_a_subnormal_row_mean``."""

from __future__ import annotations

from mlir import ir
import numpy as np
import pytest

from helion_mlir_backend._compiler.mlir_transforms.xevm_fdiv_scale import (
    scale_small_divisors,
)

_XEVM = '[#xevm.target<chip = "bmg">]'


def _module(body: str, args: str, target: str = _XEVM) -> str:
    return f"""
module attributes {{gpu.container_module}} {{
  gpu.module @k {target} {{
    llvm.func spir_kernelcc @k({args}) {{
      {body}
      llvm.return
    }}
  }}
  llvm.func @host(%a: f32, %b: f32) -> f32 {{
    %h = llvm.fdiv %a, %b : f32
    llvm.return %h : f32
  }}
}}"""


def _rewrite(text: str) -> tuple[int, str]:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(text)
        count = scale_small_divisors(module)
        assert module.operation.verify()
        return count, str(module)


def _parsed(text: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(text))


@pytest.mark.parametrize(
    ("args", "type_"),
    [
        ("%x: f32, %d: f32", "f32"),
        ("%x: vector<8xf32>, %d: vector<8xf32>", "vector<8xf32>"),
    ],
    ids=["scalar", "vector"],
)
def test_a_computed_divisor_is_scaled(args: str, type_: str) -> None:
    count, text = _rewrite(
        _module(
            f"%q = llvm.fdiv %x, %d fastmath<arcp> : {type_}",
            args,
        )
    )
    assert count == 1
    kernel = text[text.index("gpu.module") : text.index("llvm.func @host")]
    assert "llvm.intr.fabs" in kernel
    assert '"olt"' in kernel
    assert kernel.count("llvm.fmul") == 2
    # The division keeps its flags; the host's is untouched.
    assert "fastmath<arcp>" in kernel
    host = text[text.index("llvm.func @host") :]
    assert "llvm.fmul" not in host


@pytest.mark.parametrize(
    ("body", "args"),
    [
        (
            "%c = llvm.mlir.constant(3.0 : f32) : f32\n%q = llvm.fdiv %x, %c : f32",
            "%x: f32",
        ),
        (
            "%c = llvm.mlir.constant(dense<3.0> : vector<8xf32>) : vector<8xf32>\n"
            "%q = llvm.fdiv %x, %c : vector<8xf32>",
            "%x: vector<8xf32>",
        ),
        ("%q = llvm.fdiv %x, %d : f64", "%x: f64, %d: f64"),
        ("%q = llvm.fdiv %x, %d : f16", "%x: f16, %d: f16"),
        ("%q = llvm.fmul %x, %d : f32", "%x: f32, %d: f32"),
    ],
    ids=["constant", "constant-vector", "f64", "f16", "no-division"],
)
def test_others_are_left_alone(body: str, args: str) -> None:
    text = _module(body, args)
    assert _rewrite(text) == (0, _parsed(text))


def test_modules_without_an_xevm_target_are_left_alone() -> None:
    text = _module("%q = llvm.fdiv %x, %d : f32", "%x: f32, %d: f32", target="")
    assert _rewrite(text) == (0, _parsed(text))


@pytest.mark.parametrize(
    "d",
    [1e-40, -1e-40, 1e-45, 7.8e-31, 8e-31, 1.0, -3.5, 0.0, -0.0, np.inf, np.nan],
)
@pytest.mark.parametrize("x", [1e-40, 1.0, -2.5e38, 3e19, 0.0, np.inf, np.nan])
def test_the_scaling_gives_the_quotient(x: float, d: float) -> None:
    """The arithmetic of the rewrite in numpy's f32 (round to nearest, subnormals
    kept), against the plain quotient, for the edge cases the module names."""
    x32, d32 = np.float32(x), np.float32(d)
    with np.errstate(all="ignore"):
        scale = (
            np.float32(2.0**64) if abs(d32) < np.float32(2.0**-100) else np.float32(1)
        )
        scaled = (x32 * scale) / (d32 * scale)
        plain = x32 / d32
    assert scaled.tobytes() == plain.tobytes() or (np.isnan(scaled) and np.isnan(plain))
