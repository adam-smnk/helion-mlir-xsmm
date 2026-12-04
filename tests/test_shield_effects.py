"""Loops with side effects aren't copied into the tile loops of their users.

Upstream's ``transform.structured.fuse`` copies a producer before it finds out that it
can't tile it, and leaves the copy. With side effects the copy isn't dead code."""

from __future__ import annotations

from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
from mlir.dialects.transform import structured
import pytest

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import shield_effects

LOOP = """
func.func @f(%x: tensor<64xf32>, %init: tensor<f32>, %m: memref<64xf32>) -> tensor<f32> {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %one = arith.constant 1.0 : f32
  %loop = {loop} {{
    {body}
    {end}
  }}
  %sum = linalg.generic {{
    indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> ()>],
    iterator_types = ["reduction"]
  }} ins(%loop : tensor<64xf32>) outs(%init : tensor<f32>) {{
  ^bb0(%in: f32, %out: f32):
    %add = arith.addf %in, %out : f32
    linalg.yield %add : f32
  }} -> tensor<f32>
  return %sum : tensor<f32>
}}
"""
FOR = {
    "loop": "scf.for %i = %c0 to %c64 step %c1 iter_args(%a = %x) -> tensor<64xf32>",
    "end": "scf.yield %a : tensor<64xf32>",
}
FORALL = {
    "loop": "scf.forall (%i) in (64) shared_outs(%a = %x) -> tensor<64xf32>",
    "end": "scf.forall.in_parallel {}",
}
PRINT = 'gpu.printf "row"'
STORE = "memref.store %one, %m[%i] : memref<64xf32>"
NESTED = (
    "%first = arith.cmpi eq, %i, %c0 : index\n"
    "scf.if %first { memref.store %one, %m[%i] : memref<64xf32> }"
)
READ = "%v = memref.load %m[%i] : memref<64xf32>"


def _schedule(shield: bool, fuse: bool) -> ir.Module:
    HelionTransformDialect.load()
    with schedule_boilerplate() as (schedule, named_seq):
        if shield:
            shield_effects(lh_transform.match_op(named_seq.bodyTarget, "func.func"))
        if fuse:
            generic = lh_transform.match_op(named_seq.bodyTarget, "linalg.generic")
            structured.FuseOp(generic.results[0], tile_sizes=[16], apply_cleanup=True)
            lh_transform.cleanup(named_seq.bodyTarget)
        transform.yield_()
    return schedule


def _apply(text: str, *, shield: bool, fuse: bool) -> str:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(text)
        schedule = _schedule(shield, fuse)
        schedule.body.operations[0].apply(module)
        module.operation.verify()
        return str(module)


@pytest.mark.parametrize("loop", [FOR, FORALL], ids=["for", "forall"])
@pytest.mark.parametrize(
    ("body", "effect"),
    [(PRINT, "gpu.printf"), (STORE, "memref.store"), (NESTED, "memref.store")],
    ids=["print", "store", "nested"],
)
def test_effects_stay_single(loop: dict[str, str], body: str, effect: str) -> None:
    text = LOOP.format(body=body, **loop)
    # When this fails, upstream is fixed and shield_effects can go.
    assert _apply(text, shield=False, fuse=True).count(effect) == 2
    fused = _apply(text, shield=True, fuse=True)
    assert fused.count(effect) == 1
    assert "scf.execute_region" not in fused
    assert "tensor<16xf32>" in fused


@pytest.mark.parametrize("loop", [FOR, FORALL], ids=["for", "forall"])
@pytest.mark.parametrize("body", ["", READ], ids=["pure", "read"])
def test_loops_without_effects_are_left_alone(loop: dict[str, str], body: str) -> None:
    text = LOOP.format(body=body, **loop)
    assert _apply(text, shield=True, fuse=False) == _apply(
        text, shield=False, fuse=False
    )
