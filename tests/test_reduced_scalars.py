"""Reductions of constants and scalars: one step per element, not one per tile
(``broadcast_reduced_scalars``)."""

from __future__ import annotations

import helion
import helion.language as hl
from mlir import ir
from mlir import passmanager
import pytest
import torch

from helion_mlir_backend._compiler.helion_transforms import broadcast_reduced_scalars
from helion_mlir_backend._compiler.helion_transforms import vectorize_linalg

_REDUCTION = """
func.func @f(%x: tensor<4x8xf32>, %init: tensor<4xf32>, %s: f32) -> tensor<4xf32> {
  %cst = arith.constant 3.0 : f32
  %0 = linalg.generic {
      indexing_maps = [affine_map<(m, k) -> (m, k)>$MAP, affine_map<(m, k) -> (m)>],
      iterator_types = ["parallel", "reduction"]}
      ins(%x$INPUT : tensor<4x8xf32>$TYPE) outs(%init : tensor<4xf32>) {
  ^bb0(%in: f32$ARGUMENT, %acc: f32):
$BODY
    linalg.yield %r : f32
  } -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
"""


def _reduction(body: str, scalar_input: bool = False) -> str:
    parts = {
        "$MAP": ", affine_map<(m, k) -> ()>",
        "$INPUT": ", %s",
        "$TYPE": ", f32",
        "$ARGUMENT": ", %v: f32",
    }
    source = _REDUCTION.replace("$BODY", body)
    for key, text in parts.items():
        source = source.replace(key, text if scalar_input else "")
    return source


def _transformed(source: str, *schedules) -> str:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        passmanager.PassManager.parse("builtin.module(canonicalize)").run(
            module.operation
        )
        for make_schedule in schedules:
            schedule = make_schedule()
            schedule.body.operations[0].apply(module.operation)
            module.operation.verify()
        return str(module)


_SCALARS = {
    "constant": _reduction("    %r = arith.addf %acc, %cst : f32"),
    "constant_first": _reduction("    %r = arith.mulf %cst, %acc : f32"),
    "maximum": _reduction("    %r = arith.maximumf %acc, %cst : f32"),
    "outside": _reduction("    %r = arith.addf %acc, %s : f32"),
    "scalar_input": _reduction("    %r = arith.addf %acc, %v : f32", True),
    "computed": _reduction(
        """    %p = arith.mulf %cst, %s : f32
    %e = math.exp %p : f32
    %r = arith.addf %acc, %e : f32"""
    ),
    "computed_from_input": _reduction(
        """    %p = arith.mulf %cst, %v : f32
    %r = arith.addf %p, %acc : f32""",
        True,
    ),
}


@pytest.mark.parametrize("case", _SCALARS)
def test_scalars_are_reduced_over_the_loop(case: str) -> None:
    out = _transformed(_SCALARS[case], broadcast_reduced_scalars)
    # Over the 8 iterations of the reduced loop, not the parallel one.
    assert "linalg.fill" in out and "tensor<8xf32>" in out
    out = _transformed(_SCALARS[case], broadcast_reduced_scalars, vectorize_linalg)
    assert "vector.multi_reduction" in out or "vector.reduction" in out


_UNCHANGED = {
    "tensor": _reduction("    %r = arith.addf %acc, %in : f32"),
    "tensor_and_constant": _reduction(
        """    %p = arith.mulf %in, %cst : f32
    %r = arith.addf %acc, %p : f32"""
    ),
    "index": _reduction(
        """    %i = linalg.index 1 : index
    %n = arith.index_cast %i : index to i32
    %v = arith.sitofp %n : i32 to f32
    %r = arith.addf %acc, %v : f32"""
    ),
    "other_combiner": _reduction(
        """    %p = arith.addf %acc, %cst : f32
    %r = math.exp %p : f32"""
    ),
    "no_reduction": _reduction("    %r = arith.addf %acc, %cst : f32")
    .replace('"reduction"', '"parallel"')
    .replace("affine_map<(m, k) -> (m)>", "affine_map<(m, k) -> (m, k)>")
    .replace("tensor<4xf32>", "tensor<4x8xf32>"),
}


@pytest.mark.parametrize("case", _UNCHANGED)
def test_other_reductions_are_left_alone(case: str) -> None:
    source = _UNCHANGED[case]
    assert _transformed(source, broadcast_reduced_scalars) == _transformed(source)


def test_scalars_of_several_results_and_runtime_sizes() -> None:
    source = """
#in = affine_map<(m, k) -> (m, k)>
#out = affine_map<(m, k) -> (m)>
func.func @f(%x: tensor<4x?xf32>, %a: tensor<4xf32>, %b: tensor<4xf32>, %s: f32)
    -> (tensor<4xf32>, tensor<4xf32>) {
  %cst = arith.constant 3.0 : f32
  %0:2 = linalg.generic {indexing_maps = [#in, #out, #out],
      iterator_types = ["parallel", "reduction"]}
      ins(%x : tensor<4x?xf32>) outs(%a, %b : tensor<4xf32>, tensor<4xf32>) {
  ^bb0(%in: f32, %p: f32, %q: f32):
    %r = arith.addf %p, %cst : f32
    %t = arith.mulf %q, %s : f32
    linalg.yield %r, %t : f32, f32
  } -> (tensor<4xf32>, tensor<4xf32>)
  return %0#0, %0#1 : tensor<4xf32>, tensor<4xf32>
}
"""
    out = _transformed(source, broadcast_reduced_scalars)
    assert out.count("linalg.fill") == 2 and out.count("outs(") == 3
    assert "tensor.dim %arg0, %c1" in out and "arith.addf %out, %in_" in out


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16])
)
def _reductions_of_constants(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        three = hl.full([t, x.size(1)], 3.0, dtype=x.dtype)
        out[0, t] = three.sum(-1)
        out[1, t] = torch.prod(hl.full([t, x.size(1)], 1.5, dtype=x.dtype), dim=-1)
        out[2, t] = three.amax(-1)
        out[3, t] = (hl.full([t, x.size(1)], 0.5, dtype=x.dtype) * 5.0).sum(-1)
        out[4, t] = x[t, 0] + hl.full([t, x.size(1)], 2.0, dtype=x.dtype).sum(-1)
    return out


def test_reductions_of_constant_tiles() -> None:
    x = torch.arange(32.0 * 16).view(32, 16)
    rows = [torch.full([32], v) for v in (48.0, 1.5**16, 3.0, 40.0)]
    assert torch.equal(
        _reductions_of_constants(x), torch.stack([*rows, x[:, 0] + 32.0])
    )


def _count(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1], dtype=x.dtype)
    for g in hl.grid(1):
        acc = hl.zeros([], dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            acc = acc + hl.full([t], 2.5, dtype=x.dtype).sum()
        out[g] = acc
    return out


def _scaled_count(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1], dtype=x.dtype)
    for g in hl.grid(1):
        acc = hl.zeros([], dtype=x.dtype)
        value = scale[g]  # from outside the loop
        for t in hl.tile(x.size(0)):
            acc = acc + (hl.full([t], 1.0, dtype=x.dtype) * value).sum()
        out[g] = acc
    return out


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("kernel,size", [(_count, 8), (_count, 9), (_scaled_count, 8)])
def test_running_sums_of_scalars(kernel, size: int, static: bool) -> None:
    compiled = helion.kernel(
        kernel,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[4]),
    )
    assert compiled(torch.zeros(size), torch.tensor([2.5])).item() == 2.5 * size
