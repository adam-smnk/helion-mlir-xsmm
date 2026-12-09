"""``nowait_final_loops``: the worksharing loop that ends a parallel region skips
its own barrier (the region's join barrier follows); any other loop keeps it.
"""

from __future__ import annotations

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from helion_mlir_backend._compiler.helion_transforms import nowait_final_loops


def _apply(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = nowait_final_loops()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _loop(clauses: str = "", body: str = "") -> str:
    return f"""
    omp.wsloop {clauses} {{
      omp.loop_nest (%i) : index = (%c0) to (%c64) step (%c1) {{
        memref.store %v, %m[%i] : memref<64xf32>
        {body}
        omp.yield
      }}
    }}"""


def _parallel(region: str, clauses: str = "") -> str:
    return f"""
func.func @f(%m: memref<64xf32>, %v: f32) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  omp.parallel {clauses} {{
    {region}
    omp.terminator
  }}
  return
}}"""


def test_final_loop_gets_nowait() -> None:
    out = _apply(_parallel(_loop()))
    assert out.count("omp.wsloop nowait") == 1


def test_final_static_loop_gets_nowait() -> None:
    out = _apply(_parallel(_loop("schedule(static)")))
    assert out.count("omp.wsloop nowait schedule(static)") == 1


def test_only_the_last_of_two_loops() -> None:
    # The first loop's barrier orders it before the second.
    out = _apply(_parallel(_loop() + _loop()))
    assert out.count("omp.wsloop nowait") == 1
    assert out.index("omp.wsloop {") < out.index("omp.wsloop nowait")


def test_loop_followed_by_work_is_left() -> None:
    after = "memref.store %v, %m[%c0] : memref<64xf32>"
    source = _parallel(_loop() + "\n    " + after)
    assert "nowait" not in _apply(source)


@pytest.mark.parametrize(
    "clauses", ["schedule(dynamic)", "schedule(static = %c1 : index)", "ordered(0)"]
)
def test_loop_with_other_clauses_is_left(clauses: str) -> None:
    assert "nowait" not in _apply(_parallel(_loop(clauses)))


def test_region_with_clauses_is_left() -> None:
    source = _parallel(_loop(), "num_threads(%c1 : index)")
    assert "nowait" not in _apply(source)


def test_nested_loop_is_left() -> None:
    # A loop inside the region's control flow is not the region's last op.
    region = "%t = arith.constant true\n    scf.if %t {" + _loop() + "\n    }"
    assert "nowait" not in _apply(_parallel(region))


def test_existing_nowait_kept_once() -> None:
    out = _apply(_parallel(_loop("nowait")))
    assert out.count("nowait") == 1


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[4]))
def _two_phase(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2.0
    return out


@pytest.mark.parametrize("n", [1, 5, 64, 1000])
def test_parallel_grid_results(n: int) -> None:
    """Every grid size, one tile to many, right with the final loop's barrier
    dropped (the call returns after the region's join)."""
    x = torch.randn(n)
    for _ in range(3):
        assert torch.equal(_two_phase(x), x * 2.0)


def test_lowered_kernel_has_one_nowait_loop() -> None:
    from tests.harness import lower_opt_with_amx

    from helion_mlir_backend import generate_mlir

    x = torch.randn(64)
    lowered = lower_opt_with_amx(
        generate_mlir(_two_phase, (x,)),
        "_two_phase",
        lambda stage, _: "nowait_final_loops" in stage,
    )
    assert lowered is not None
    before, after = lowered
    assert "omp.wsloop" in before and "nowait" not in before
    assert str(after).count("omp.wsloop nowait") == 1
