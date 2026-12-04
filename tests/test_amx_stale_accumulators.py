"""Contractions starting from equal accumulators must each start from them.

After CSE, two GEMMs of one tile that start from zeros (or one bias) share one
read of one buffer, the init of both K loops. Bufferization may write the first
result into that buffer, which is right: the second loop starts from the vector read
before. Upstream's AMX rewrite drops the read and loads the buffer before each K
loop, so the second GEMM silently started from the first one's result.
``widen_misread_amx_operands`` keeps such a GEMM off AMX."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.execution.target import TargetInfo
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest
import torch
from torch import Tensor

from tests.harness import amx_features

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import widen_misread_amx_operands

if TYPE_CHECKING:
    from collections.abc import Callable

amx_host_only = pytest.mark.skipif(
    not TargetInfo.host().is_supported("amx"), reason="executes AMX code"
)


def _apply(source: str, *steps: Callable[[ir.Value], object]) -> str:
    with (
        TargetInfo.override(features=amx_features(True)),
        ir.Context(),
        ir.Location.unknown(),
    ):
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            for step in steps:
                step(lh_transform.match_op(named_seq.bodyTarget, "func.func"))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


_V = "vector<16x16xf32>"
_IN = "{in_bounds = [true, true]}"
_K_LOOP = """%{r}:2 = scf.for %k{r} = %c0 to %n step %c16
      iter_args(%x{r} = %i0, %y{r} = %i1) -> ({v}, {v}) {{
    %a{r} = memref.subview %a[0, %k{r}, 0] [16, 16, 2] [1, 1, 1]
        : memref<16x64x2xbf16> to memref<16x16x2xbf16, strided<[128, 2, 1], offset: ?>>
    %b{r} = memref.subview %b[%k{r}, 0, 0] [16, 32, 2] [1, 1, 1]
        : memref<64x32x2xbf16> to memref<16x32x2xbf16, strided<[64, 2, 1], offset: ?>>
    %l{r} = vector.transfer_read %a{r}[%c0, %c0, %c0], %z
        {{in_bounds = [true, true, true]}}
        : memref<16x16x2xbf16, strided<[128, 2, 1], offset: ?>>, vector<16x16x2xbf16>
    %p{r} = vector.transfer_read %b{r}[%c0, %c0, %c0], %z
        {{in_bounds = [true, true, true]}}
        : memref<16x32x2xbf16, strided<[64, 2, 1], offset: ?>>, vector<16x16x2xbf16>
    %q{r} = vector.transfer_read %b{r}[%c0, %c16, %c0], %z
        {{in_bounds = [true, true, true]}}
        : memref<16x32x2xbf16, strided<[64, 2, 1], offset: ?>>, vector<16x16x2xbf16>
    %s{r} = vector.contract #t %l{r}, %p{r}, %x{r}
        : vector<16x16x2xbf16>, vector<16x16x2xbf16> into {v}
    %t{r} = vector.contract #t %l{r}, %q{r}, %y{r}
        : vector<16x16x2xbf16>, vector<16x16x2xbf16> into {v}
    scf.yield %s{r}, %t{r} : {v}, {v}
  }}"""


def _write(buffer: str, value: str = "%w", column: str = "%c0") -> str:
    return (
        f"vector.transfer_write {value}, {buffer}[%c0, {column}] {_IN} : "
        f"{_V}, memref<16x32xf32>"
    )


def _two_gemms(between: str, read: str = "%acc") -> str:
    """Two K loops starting from the same reads of ``%acc``, ``between`` them."""
    first, second = (_K_LOOP.format(r=r, v=_V) for r in ("f", "g"))
    return f"""
#a = affine_map<(m, n, k, v) -> (m, k, v)>
#b = affine_map<(m, n, k, v) -> (k, n, v)>
#c = affine_map<(m, n, k, v) -> (m, n)>
#t = {{indexing_maps = [#a, #b, #c], kind = #vector.kind<add>,
      iterator_types = ["parallel", "parallel", "reduction", "reduction"]}}
func.func @f(%a: memref<16x64x2xbf16>, %b: memref<64x32x2xbf16>, %n: index,
             %acc: memref<16x32xf32>, %other: memref<16x32xf32>, %w: {_V},
             %first: memref<16x32xf32>, %second: memref<16x32xf32>) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %z = arith.constant 0.0 : bf16
  %f0 = arith.constant 0.0 : f32
  %i0 = vector.transfer_read {read}[%c0, %c0], %f0 {_IN} : memref<16x32xf32>, {_V}
  %i1 = vector.transfer_read {read}[%c0, %c16], %f0 {_IN} : memref<16x32xf32>, {_V}
  {first}
  {_write("%first", "%f#0")}
  {_write("%first", "%f#1", "%c16")}
  {between}
  {second}
  {_write("%second", "%g#0")}
  {_write("%second", "%g#1", "%c16")}
  return
}}
"""


_VIEW = (
    "%v = memref.subview %acc[0, 0] [16, 16] [1, 1] : memref<16x32xf32> to "
    "memref<16x16xf32, strided<[32, 1]>>\n"
    "vector.transfer_write %w, %v[%c0, %c0] "
    + _IN
    + " : "
    + _V
    + ", memref<16x16xf32, strided<[32, 1]>>"
)
_WRITES = {
    "transfer_write": _write("%acc"),
    "through_a_view": _VIEW,
    "copy": "memref.copy %other, %acc : memref<16x32xf32> to memref<16x32xf32>",
    "in_a_loop": "scf.for %i = %c0 to %n step %c1 { " + _write("%acc") + " }",
}
_HARMLESS = {
    "nothing": "",
    "another_buffer": _write("%other"),
    "copied_from": "memref.copy %acc, %other : memref<16x32xf32> to memref<16x32xf32>",
}


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


@pytest.mark.parametrize("write", list(_WRITES))
def test_stale_accumulator_of_a_k_loop_is_kept_off_amx(write: str) -> None:
    """The second GEMM's operands are widened, the first one's aren't."""
    text = _apply(_two_gemms(_WRITES[write]), widen_misread_amx_operands)
    first, second = text.split("scf.for")[1], text.split("scf.for")[-1]
    assert "arith.extf" not in first
    assert second.count("arith.extf") == 4


@pytest.mark.parametrize("between", list(_HARMLESS))
def test_accumulator_unwritten_before_the_second_loop_is_left(between: str) -> None:
    source = _two_gemms(_HARMLESS[between])
    assert _apply(source, widen_misread_amx_operands) == _parsed(source)


@pytest.mark.parametrize("constant", [True, False])
def test_accumulators_that_start_from_a_global(constant: bool) -> None:
    """A constant is as good as memory of its own; what may write another global isn't
    known."""
    start = "constant @start" if constant else "@start"
    source = _two_gemms(_write("%other"), read="%global").replace(
        "  %f0 = arith.constant 0.0 : f32\n",
        "  %f0 = arith.constant 0.0 : f32\n"
        "  %global = memref.get_global @start : memref<16x32xf32>\n",
    )
    source += f'memref.global "private" {start} : memref<16x32xf32> = dense<1.5>\n'
    text = _apply(source, widen_misread_amx_operands)
    if constant:
        assert text == _parsed(source)
    else:
        assert text.count("arith.extf") == 8


def _two_outputs(
    a: Tensor, b: Tensor, bias: Tensor, out: Tensor, from_bias: hl.constexpr
) -> Tensor:
    """Two independent GEMMs per tile, each from zeros or ``bias``."""
    n = out.size(0)
    for tile in hl.tile(n, block_size=1):
        for s in hl.static_range(2):
            if from_bias:
                acc = bias[:, :].to(torch.float32)
            else:
                acc = hl.zeros([a.size(1), b.size(3)], dtype=torch.float32)
            acc = acc + torch.einsum(
                "mcv,cnv->mn", a[s, :, :, :], b[tile.begin, s, :, :, :]
            )
            out[tile.begin, s, :, :] = acc.to(out.dtype)
    return out


@amx_host_only
@pytest.mark.isolated
@pytest.mark.parametrize("from_bias", [False, True], ids=["zeros", "bias"])
def test_gemms_from_equal_accumulators_are_independent(from_bias: bool) -> None:
    """Small integers: exact."""
    generator = torch.Generator().manual_seed(0)

    def small(*shape: int) -> Tensor:
        return torch.randint(-1, 2, shape, generator=generator).to(torch.bfloat16)

    a, b, bias = small(2, 16, 64, 2), small(4, 2, 64, 16, 2), small(16, 16)
    out = torch.zeros(4, 2, 16, 16, dtype=torch.bfloat16)
    kernel = helion.kernel(
        _two_outputs,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=[]),
    )
    kernel(a, b, bias, out, hl.constexpr(from_bias))
    expected = torch.einsum("smcv,bscnv->bsmn", a.double(), b.double())
    assert torch.equal(out.double(), expected + from_bias * bias.double())
