"""Kernels of one tile that overwrite what they read: right, and where each element
depends only on the one it overwrites (``update_in_place``), without a buffer for the new
values."""

from __future__ import annotations

import re

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest
import torch
from torch import Tensor

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import update_in_place


def _scale(x: Tensor, g: Tensor) -> None:
    for i, j in hl.tile(x.shape):
        x[i, j] = x[i, j] * 2.0 + 1.0


def _masked_fill(x: Tensor, g: Tensor) -> None:
    for i, j in hl.tile(x.shape):
        x[i, j] = torch.where(g[i, j] > 0, 0.0, x[i, j])


def _scale_rows(x: Tensor, g: Tensor) -> None:
    """One op, which has a name by then (``linalg.elementwise``)."""
    for i, j in hl.tile(x.shape):
        x[i, j] = x[i, j] * g[i, 0][:, None]


def _momentum(x: Tensor, g: Tensor) -> None:
    for i, j in hl.tile(x.shape):
        v = g[i, j] * 0.5 + 1.0
        g[i, j] = v
        x[i, j] = x[i, j] - v


def _old_value_read_later(x: Tensor, g: Tensor) -> None:
    for i, j in hl.tile(x.shape):
        old = x[i, j]
        x[i, j] = old * 2.0
        g[i, j] = old + 1.0


def _old_value_read_before(x: Tensor, g: Tensor) -> None:
    for i, j in hl.tile(x.shape):
        old = x[i, j] + 1.0
        x[i, j] = g[i, j] * 2.0
        g[i, j] = old


def _swap(x: Tensor, g: Tensor) -> None:
    for i, j in hl.tile(x.shape):
        a = x[i, j]
        b = g[i, j]
        x[i, j] = b
        g[i, j] = a


def _transpose(x: Tensor, g: Tensor) -> None:
    for i, j in hl.tile(x.shape):
        x[i, j] = x[j, i].T


_KERNELS = {
    _scale: lambda x, g: (x * 2 + 1, g),
    _masked_fill: lambda x, g: (torch.where(g > 0, 0.0, x), g),
    _scale_rows: lambda x, g: (x * g[:, :1], g),
    _momentum: lambda x, g: (x - (g * 0.5 + 1), g * 0.5 + 1),
    _old_value_read_later: lambda x, g: (x * 2, x + 1),
    _old_value_read_before: lambda x, g: (g * 2, x + 1),
    _swap: lambda x, g: (g, x),
    _transpose: lambda x, g: (x.T, g),
}


def _kernel(fn, size: int) -> helion.Kernel:
    config = helion.Config(block_sizes=[size, size])
    return helion.kernel(fn, static_shapes=True, backend="mlir", config=config)


def _operands(size: int) -> tuple[Tensor, Tensor]:
    torch.manual_seed(0)
    return tuple(torch.randint(-8, 9, (size, size)).float() for _ in range(2))


# The larger one isn't a vector LLVM can represent.
@pytest.mark.isolated
@pytest.mark.parametrize("size", [64, 1024])
@pytest.mark.parametrize("fn", _KERNELS, ids=lambda fn: fn.__name__[1:])
def test_one_tile_that_overwrites_what_it_reads(fn, size: int) -> None:
    x, g = _operands(size)
    expected = [value.clone() for value in _KERNELS[fn](x, g)]
    _kernel(fn, size)(x, g)
    assert torch.equal(x, expected[0])
    assert torch.equal(g, expected[1])


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[8])
)
def _stored_back(y: Tensor, z: Tensor) -> None:
    for i in hl.tile(y.size(0)):
        old = y[i, :]
        z[i, :] = old
        z[i, 8:31] = y[i, 17:40] + 1
        y[i, :] = old


def test_tensor_stored_back_as_it_was() -> None:
    """Its commit writes what later ones read: it didn't bufferize."""
    y, z = torch.arange(384.0).view(8, 48), torch.zeros(8, 48)
    kept, expected = y.clone(), y.clone()
    expected[:, 8:31] = y[:, 17:40] + 1
    _stored_back(y, z)
    assert torch.equal(y, kept)
    assert torch.equal(z, expected)


@pytest.mark.parametrize("fn", [_scale, _masked_fill, _scale_rows])
def test_elementwise_updates_need_no_buffer(fn) -> None:
    lowered = lower_opt_with_amx(
        generate_mlir(_kernel(fn, 1024), list(_operands(1024))),
        fn.__name__,
        lambda stage, _: "split_large_moves" in stage,
    )
    assert not re.search(r"memref\.(alloca?|copy)\b", str(lowered[0]))


_IDENTITY = "affine_map<(i, j) -> (i, j)>"


def _update(
    source: str = "%old",
    source_map: str = _IDENTITY,
    init: str = "%empty",
    after: str = "",
) -> str:
    return f"""
func.func private @use(tensor<8x8xf32>)
func.func @f(%m: memref<8x8xf32>, %other: tensor<8x8xf32>) {{
  %old = bufferization.to_tensor %m restrict writable
      : memref<8x8xf32> to tensor<8x8xf32>
  %empty = tensor.empty() : tensor<8x8xf32>
  %new = linalg.generic {{indexing_maps = [{source_map}, {_IDENTITY}, {_IDENTITY}],
      iterator_types = ["parallel", "parallel"]}}
      ins({source}, %other : tensor<8x8xf32>, tensor<8x8xf32>)
      outs({init} : tensor<8x8xf32>) {{
  ^bb0(%a: f32, %b: f32, %out: f32):
    %sum = arith.addf %a, %b : f32
    linalg.yield %sum : f32
  }} -> tensor<8x8xf32>
  {after}
  bufferization.materialize_in_destination %new in writable %m
      : (tensor<8x8xf32>, memref<8x8xf32>) -> ()
  return
}}
"""


def _apply(source: str) -> tuple[str, str]:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            update_in_place(lh_transform.match_op(named_seq.bodyTarget, "func.func"))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return before, str(module)


def test_old_value_becomes_the_init() -> None:
    before, after = _apply(_update())
    old = re.search(r"(%\w+) = bufferization.to_tensor", before)[1]
    assert f"outs({old} :" not in before
    assert f"outs({old} :" in after


@pytest.mark.parametrize(
    "case",
    [
        {"source": "%other"},
        {"source_map": "affine_map<(i, j) -> (j, i)>"},
        {"init": "%other"},
        {"after": "func.call @use(%old) : (tensor<8x8xf32>) -> ()"},
        {"after": "func.call @use(%new) : (tensor<8x8xf32>) -> ()"},
    ],
    ids=["not_read", "transposed", "own_init", "old_read_later", "new_used_twice"],
)
def test_other_updates_are_left(case: dict[str, str]) -> None:
    before, after = _apply(_update(**case))
    assert after == before
