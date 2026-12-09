"""Products only added to something fused with the addition (``contract_mul_add`` +
upstream ``math-uplift-to-fma``): a polynomial in Horner form written in a kernel
lowers to fused multiply-adds, and other products stay as they are."""

from __future__ import annotations

import re

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
from mlir.passmanager import PassManager
import pytest
import torch
from torch import Tensor

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import contract_mul_add


def _apply(source: str, uplift: bool = True) -> tuple[str, str]:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            contract_mul_add(lh_transform.match_op(named_seq.bodyTarget, "func.func"))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        if uplift:
            PassManager.parse("builtin.module(func.func(math-uplift-to-fma))").run(
                module.operation
            )
        module.operation.verify()
        return before, str(module)


_F = """
func.func @f(%a: {t}, %b: {t}, %c: {t}) -> ({t}, {t}) {{
  %m = arith.mulf %a, %b {mflags}: {t}
  %s = {add} {lhs}, {rhs} : {t}
  {extra}
  return %s, {second} : {t}, {t}
}}
"""


def _source(**kw) -> str:
    args = {
        "t": "vector<16xf32>",
        "mflags": "",
        "add": "arith.addf",
        "lhs": "%m",
        "rhs": "%c",
        "extra": "",
        "second": "%c",
    }
    args.update(kw)
    return _F.format(**args)


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"lhs": "%c", "rhs": "%m"},
        {"t": "f32"},
        {"t": "vector<8xf64>"},
        {"mflags": "fastmath<nnan> "},
    ],
    ids=["vector", "product_second", "scalar", "f64", "other_flags_kept"],
)
def test_product_added_becomes_fma(kw) -> None:
    _, after = _apply(_source(**kw))
    assert "math.fma" in after
    assert "arith.mulf" not in after and "arith.addf" not in after


def test_flags_added_to_existing_ones() -> None:
    _, after = _apply(_source(mflags="fastmath<nnan> "), uplift=False)
    assert re.search(r"arith.mulf .*fastmath<nnan,contract>", after)
    assert re.search(r"arith.addf .*fastmath<contract>", after)


@pytest.mark.parametrize(
    "kw", [{}, {"lhs": "%c", "rhs": "%m"}], ids=["product_minus", "minus_product"]
)
def test_subtraction_is_marked(kw) -> None:
    _, after = _apply(_source(add="arith.subf", **kw), uplift=False)
    assert re.search(r"arith.mulf .*fastmath<contract>", after)
    assert re.search(r"arith.subf .*fastmath<contract>", after)


@pytest.mark.parametrize("flags", ["fast", "contract"])
def test_ops_allowing_contraction_keep_their_flags(flags: str) -> None:
    _, after = _apply(_source(mflags=f"fastmath<{flags}> "), uplift=False)
    assert re.search(rf"arith.mulf .*fastmath<{flags}>", after)
    assert re.search(r"arith.addf .*fastmath<contract>", after)


@pytest.mark.parametrize(
    "kw",
    [
        # The product is used elsewhere too: fusing would compute it twice.
        {"second": "%m"},
        # Not a float of f32/f64: bf16 and f16 values are computed with as f32 later.
        {"t": "vector<16xbf16>"},
        {"t": "vector<16xf16>"},
        # Integers.
        {"t": "vector<16xi32>", "add": "arith.addi"},
        # An addition of two non-products.
        {"lhs": "%a", "rhs": "%c", "second": "%m"},
    ],
    ids=["product_used_twice", "bf16", "f16", "integer", "no_product"],
)
def test_other_ops_are_unchanged(kw) -> None:
    source = _source(**kw)
    if kw.get("add") == "arith.addi":
        source = source.replace("arith.mulf", "arith.muli")
    before, after = _apply(source, uplift=False)
    assert before == after


def test_product_in_another_block_is_unchanged() -> None:
    source = """
func.func @f(%a: f32, %b: f32, %c: f32, %p: i1) -> f32 {
  %m = arith.mulf %a, %b : f32
  %r = scf.if %p -> (f32) {
    %s = arith.addf %m, %c : f32
    scf.yield %s : f32
  } else {
    scf.yield %c : f32
  }
  return %r : f32
}
"""
    before, after = _apply(source, uplift=False)
    assert before == after


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16, 64])
)
def horner(x: Tensor) -> Tensor:
    """A cubic in Horner form, as kernels write polynomial approximations."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tm, tn in hl.tile([m, n]):
        y = x[tm, tn]
        out[tm, tn] = 1.0 + y * (1.0 + y * (0.5 + y * (1.0 / 6.0)))
    return out


def test_horner_kernel_is_right_and_fused() -> None:
    torch.manual_seed(0)
    x = torch.randn(32, 128)
    want = (1.0 + x.double() * (1.0 + x.double() * (0.5 + x.double() / 6.0))).float()
    torch.testing.assert_close(horner(x), want, rtol=1e-6, atol=1e-6)
    lowered = lower_opt_with_amx(
        generate_mlir(horner, [x]),
        "horner",
        lambda stage, _: "legalize_for_llvm" in stage,
    )
    assert lowered is not None
    assert lowered[0].count("math.fma") >= 3
