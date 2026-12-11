"""``paged_prefetch``: a one-step-ahead prefetch for a block a loop picks by an id it
reads, exactly for that form (IR level; the device results are the vLLM attention
tests on the prefill and decode kernels)."""

from __future__ import annotations

from mlir import ir
import pytest

from helion_mlir_backend._compiler.mlir_transforms.paged_prefetch import (
    prefetch_paged_loads,
)

_KERNEL = """
gpu.module @k [#xevm.target<O = 3>] {
  gpu.func @k(%table: memref<?x15xi32>, %blocks: index, %kv: memref<?x64x8x2x64xbf16>,
              %out: memref<64x64xbf16>, %n: index, %row: index)
      kernel attributes {known_block_size = array<i32: THREADS, 1, 1>} {
    %c0 = arith.constant 0 : index
    %bound = arith.constant BOUND : index
    %c64 = arith.constant 64 : index
    %zero = arith.constant dense<0.0> : vector<64x64xbf16>
    %sum = scf.for %j = %c0 to %n step %c64 iter_args(%acc = %zero) -> (vector<64x64xbf16>) {
      %step = arith.floordivsi %j, %c64 : index
      %upper = arith.minsi %step, %bound : index
      %index = INDEX
      %id = memref.load %table[%row, %index] : memref<?x15xi32>
      STORE
      %idx = arith.index_cast %id : i32 to index
      %below = arith.minsi %idx, %blocks : index
      %block = arith.maxsi %below, %c0 : index
      %view = memref.subview %kv[%block, 0, 0, 0, 0] [1, 64, 1, 1, 64] [1, 1, 1, 1, 1]
          : memref<?x64x8x2x64xbf16>
          to memref<1x64x1x1x64xbf16, strided<[65536, 1024, 128, 64, 1], offset: ?>>
      %tile = memref.collapse_shape %view [[0, 1], [2, 3, 4]]
          : memref<1x64x1x1x64xbf16, strided<[65536, 1024, 128, 64, 1], offset: ?>>
          into memref<64x64xbf16, strided<[1024, 1], offset: ?>>
      %desc = xegpu.create_nd_tdesc %tile : memref<64x64xbf16, strided<[1024, 1], offset: ?>>
          -> !xegpu.tensor_desc<64x64xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
      %k = xegpu.load_nd %desc[0, 0] <{layout = #xegpu.layout<sg_layout = [1, 1],
          sg_data = [64, 64], inst_data = [16, 16]>}>
          : !xegpu.tensor_desc<64x64xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
          -> vector<64x64xbf16>
      %next = arith.addf %acc, %k : vector<64x64xbf16>
      scf.yield %next : vector<64x64xbf16>
    }
    %o = xegpu.create_nd_tdesc %out : memref<64x64xbf16>
        -> !xegpu.tensor_desc<64x64xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    xegpu.store_nd %sum, %o[0, 0] <{layout = #xegpu.layout<sg_layout = [4, 1],
        sg_data = [16, 64], inst_data = [8, 16]>}> : vector<64x64xbf16>,
        !xegpu.tensor_desc<64x64xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    gpu.return
  }
}
"""
_CLAMPED = "arith.maxsi %upper, %c0 : index"


def _rewrite(
    index: str = _CLAMPED, store: str = "", bound: int = 14, subgroup_threads: int = 64
) -> tuple[int, str]:
    text = (
        _KERNEL.replace("INDEX", index)
        .replace("STORE", store)
        .replace("BOUND", str(bound))
        .replace("THREADS", str(subgroup_threads))
    )
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(
            "module attributes {gpu.container_module} {" + text + "}"
        )
        gpu_module = module.body.operations[0].operation
        func = gpu_module.regions[0].blocks[0].operations[0].operation
        count = prefetch_paged_loads(func)
        assert module.operation.verify()
        return count, str(module)


def test_the_next_block_is_prefetched() -> None:
    count, text = _rewrite()
    assert count == 1
    # The first step's block before the loop, the next step's at the top of the body.
    assert text.count("xegpu.prefetch_nd") == 2
    assert text.count("memref.load") == 3
    assert "sg_layout = [2, 2], sg_data = [32, 32], inst_data = [32, 32]" in text


def test_one_subgroup_prefetches_the_tile_in_parts() -> None:
    count, text = _rewrite(subgroup_threads=16)
    assert count == 1
    assert "sg_layout = [1, 1], sg_data = [64, 64], inst_data = [32, 32]" in text


@pytest.mark.parametrize(
    ("index", "store", "bound"),
    [
        # An index the step past the end could take out of bounds.
        ("arith.addi %upper, %c0 : index", "", 14),
        # Clamped, but to a bound past the table's 15 columns.
        (_CLAMPED, "", 15),
        # A table the kernel writes: its next id isn't known a step early.
        (_CLAMPED, "memref.store %id, %table[%row, %index] : memref<?x15xi32>", 14),
    ],
    ids=["unclamped", "bound-past-end", "written"],
)
def test_other_forms_are_left_alone(index: str, store: str, bound: int) -> None:
    count, text = _rewrite(index, store, bound)
    assert count == 0
    assert "xegpu.prefetch_nd" not in text
