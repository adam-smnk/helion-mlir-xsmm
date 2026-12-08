"""Grids that store at positions read from a tensor, on the XPU: a KV-cache write
(vLLM's ``reshape_and_cache_flash``), a counting sort's scatter and a state updated by
slot are one GPU kernel whose workgroups are the grid's iterations
(``MLIRTarget.grid_programs``; the rule is in ``test_grid_programs.py``). The region
such an iteration takes of the tensor it stores spans every position, and is no tile:
the XPU checks take the tiles stored into it (``xpu_params.shared_region_tiles``).
A grid kept in order (a masked store, ``HELION_MLIR_GRID_PROGRAMS=0``, a refusal of
``check_programs_in_place``) is host code on the XPU, refused with its error. IR tests
run without a device; the runtime tests (``xpu_runtime``) compare exactly: the kernels
copy, or compute one exact step."""

from __future__ import annotations

import importlib
import logging
from unittest import mock

import helion
import helion.language as hl
from lighthouse.pipeline.driver import BackendDriver
from lighthouse.pipeline.stage import TransformStage
from lighthouse.schedule import xegpu
from mlir import ir
import pytest
import torch

from tests.harness import lower_xpu
from tests.harness import xpu_tensor
from tests.test_grid_programs import _HIDDEN
from tests.test_grid_programs import _MARK
from tests.test_grid_programs import _READ_AFTER
from tests.test_grid_programs import _SHARED
from tests.test_grid_programs import slot_rows

from helion_mlir_backend import compile_mlir
from helion_mlir_backend._compiler.mlir.support.errors import UnsupportedOperationError
from helion_mlir_backend._compiler.mlir_transforms import xegpu_layouts
from helion_mlir_backend._compiler.mlir_transforms.check_programs_in_place import (
    ProgramsCopyError,
)
from helion_mlir_backend._compiler.mlir_transforms.check_programs_in_place import (
    check_function,
)
from helion_mlir_backend._compiler.targets import xpu as xpu_target
from helion_mlir_backend._compiler.targets import xpu_checks
from helion_mlir_backend._compiler.targets.xpu_params import is_shared_region
from helion_mlir_backend._compiler.targets.xpu_params import shared_region_tiles

_CHECK = importlib.import_module(
    "helion_mlir_backend._compiler.mlir_transforms.check_programs_in_place"
)
_DRIVER = "helion_mlir_backend._compiler.mlir.driver"
BF16 = torch.bfloat16
HOST_CODE = "host code touches device memory"


def reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """vLLM's ``reshape_and_cache_flash``: token ``t`` goes to slot ``s =
    slot_mapping[t]``, row ``s % block_size`` of block ``s // block_size``; a negative
    slot (padding) skips it."""
    block_size = key_cache.size(1)
    for t in hl.grid(key.size(0)):
        s = slot_mapping[t]
        if s >= 0:
            key_cache[s // block_size, s % block_size, :, :] = key[t, :, :]
            value_cache[s // block_size, s % block_size, :, :] = value[t, :, :]


def scatter_rows(x: torch.Tensor, pos: torch.Tensor, out: torch.Tensor) -> None:
    """A counting sort's scatter: row ``t`` of ``x`` to row ``pos[t]``."""
    for t in hl.grid(x.size(0)):
        out[pos[t], :] = x[t, :]


def inverse_ids(pos: torch.Tensor, ids: torch.Tensor, inv: torch.Tensor) -> None:
    """MoE's inverse map: token id ``ids[t]`` at ``pos[t]``; one element per
    iteration, a kernel without tiles."""
    for t in hl.grid(pos.size(0)):
        inv[pos[t]] = ids[t]


def scatter_masked(
    x: torch.Tensor, pos: torch.Tensor, out: torch.Tensor, n: hl.constexpr
) -> None:
    """A masked store at positions read from a tensor: the grid stays in order."""
    for t, h in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        hl.store(out, [pos[t.begin], h], x[t.begin, h], extra_mask=h.index < n)


def _kernel(fn: object, *blocks: int) -> helion.Kernel:
    """A new kernel each time, so that none is reused from another setting."""
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=list(blocks)),
    )


def _cache_args(tokens: int, heads: int, d: int, blocks: int) -> list[torch.Tensor]:
    return [
        xpu_tensor(tokens, heads, d, dtype=BF16),
        xpu_tensor(tokens, heads, d, dtype=BF16),
        xpu_tensor(blocks, 64, heads, d, dtype=BF16),
        xpu_tensor(blocks, 64, heads, d, dtype=BF16),
        xpu_tensor(tokens, dtype=torch.int64),
    ]


def _host(text: str) -> str:
    return text.split("gpu.module")[0]


# --- one kernel, a workgroup per iteration ------------------------------------------


@pytest.mark.isolated
@pytest.mark.parametrize("d", [64, 128])
def test_kv_cache_write_is_one_kernel(d: int) -> None:
    text = lower_xpu(_kernel(reshape_and_cache), _cache_args(37, 8, d, 4))
    assert text.count("gpu.launch_func") == 1
    assert "scf.for" not in _host(text)
    assert "memref.load" not in _host(text)
    assert "known_grid_size = array<i32: 37, 1, 1>" in text
    # The [heads, d] tile of each token, as 2D block accesses into its slot.
    assert text.count("xegpu.store_nd") == 2
    assert text.count("helion.programs_shared = [0, 1]") == 2


@pytest.mark.isolated
def test_kv_cache_write_lowers_to_xevm() -> None:
    text = lower_xpu(_kernel(reshape_and_cache), _cache_args(37, 8, 128, 4), "xevm")
    assert "xegpu." not in text
    assert "mgpuMemAlloc" not in text


@pytest.mark.isolated
def test_scatter_rows_is_one_kernel() -> None:
    args = [xpu_tensor(48, 256, dtype=BF16), xpu_tensor(48, dtype=torch.int64),
            xpu_tensor(48, 256, dtype=BF16)]
    text = lower_xpu(_kernel(scatter_rows), args, "xevm")
    assert text.count("gpu.launch_func") == 1
    assert "scf.for" not in _host(text)
    assert "xegpu." not in text


@pytest.mark.isolated
def test_slot_rows_is_one_kernel() -> None:
    """``test_grid_programs.slot_rows``: a state row read and written at its slot."""
    args = [xpu_tensor(33, 64), xpu_tensor(33, dtype=torch.int64), xpu_tensor(90, 64)]
    text = lower_xpu(_kernel(slot_rows), args)
    assert text.count("gpu.launch_func") == 1
    assert "known_grid_size = array<i32: 33, 1, 1>" in text
    assert "scf.for" not in _host(text)


@pytest.mark.isolated
def test_inverse_ids_is_one_kernel() -> None:
    """Regression: lighthouse's vector-to-XeGPU conversion failed on a kernel with
    nothing to convert ("requires exactly one target handle"), then no layout plan
    took a kernel without tiles."""
    args = [xpu_tensor(64, dtype=torch.int64), xpu_tensor(64, dtype=torch.int32),
            xpu_tensor(64, dtype=torch.int32)]
    text = lower_xpu(_kernel(inverse_ids), args, "xevm")
    assert text.count("gpu.launch_func") == 1
    assert "scf.for" not in _host(text)
    assert "xegpu." not in text


# --- in order: host code, refused ----------------------------------------------------


@pytest.mark.isolated
def test_a_masked_store_keeps_the_grid_in_order() -> None:
    """Its masked-off lanes are written back with their old values, which may be
    another iteration's (``loops._rewrites_others``)."""
    args = [xpu_tensor(64, 256, dtype=BF16), xpu_tensor(64, dtype=torch.int64),
            xpu_tensor(64, 256, dtype=BF16), hl.constexpr(200)]
    with pytest.raises(UnsupportedOperationError, match=HOST_CODE):
        lower_xpu(_kernel(scatter_masked, 128), args)


@pytest.mark.isolated
def test_off_the_grid_runs_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELION_MLIR_GRID_PROGRAMS", "0")
    with pytest.raises(UnsupportedOperationError, match=HOST_CODE):
        lower_xpu(_kernel(reshape_and_cache), _cache_args(37, 8, 64, 4))


def test_a_refused_grid_is_compiled_in_order_and_refused(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check's refusal (forced; the forked lowering inherits the patch) compiles
    the grid in order, which the XPU target refuses: an error, not a wrong result."""
    caplog.set_level(logging.DEBUG, _DRIVER)
    monkeypatch.setenv("HELION_MLIR_XPU_STOP_AT", "xevm")

    def refuse(function: object) -> None:
        if _CHECK.MARK in str(function):
            raise ProgramsCopyError("forced")

    with (
        mock.patch.object(_CHECK, "check_function", refuse),
        pytest.raises(UnsupportedOperationError, match=HOST_CODE),
    ):
        compile_mlir(_kernel(reshape_and_cache), _cache_args(37, 8, 64, 4))
    assert any("runs in order: forced" in r.getMessage() for r in caplog.records)


# --- the check on the XPU pipeline's bufferization -------------------------------------


def _check_xpu(source: str) -> None:
    """``source`` bufferized by the XPU pipeline's stage (lighthouse's, with device
    allocations), then checked."""
    with ir.Context() as context, ir.Location.unknown():
        module = ir.Module.parse(source)
        BackendDriver(module, "k", result_to_args=False, benchmark=False)
        module = TransformStage(xegpu.bufferize_schedule("k"), context).apply(module)
        check_function(module.body.operations[0].operation)


def test_check_takes_a_region_kept_in_place() -> None:
    _check_xpu(_SHARED.format(mark=_MARK, later=""))


@pytest.mark.parametrize(
    "source",
    [_SHARED.format(mark=_MARK, later=_READ_AFTER), _HIDDEN],
    ids=["read-after", "hidden"],
)
def test_check_refuses_a_copied_shared_region(source: str) -> None:
    """Regression: the copy went into a ``gpu.alloc``, which the check didn't trace:
    it refused for that, as it did any copy into a device buffer in such a grid."""
    with pytest.raises(ProgramsCopyError, match="writes a copy back"):
        _check_xpu(source)


# --- the region is no tile ------------------------------------------------------------

_REGION = """
func.func @k(%arg0: memref<4x8x2x16xbf16> {{{mark}}}, %x: memref<6x2x16xbf16>,
             %pos: memref<6xindex>) {{
  %c4 = arith.constant 4 : index
  %t = bufferization.to_tensor %arg0 restrict writable
      : memref<4x8x2x16xbf16> to tensor<4x8x2x16xbf16>
  %xt = bufferization.to_tensor %x restrict : memref<6x2x16xbf16> to tensor<6x2x16xbf16>
  %r = scf.forall (%i) in (6) shared_outs(%o = %t) -> (tensor<4x8x2x16xbf16>) {{
    %p = memref.load %pos[%i] : memref<6xindex>
    %tile = tensor.extract_slice %xt[%i, 0, 0] [1, 2, 16] [1, 1, 1]
        : tensor<6x2x16xbf16> to tensor<2x16xbf16>
    %in = arith.cmpi ult, %p, %c4 : index
    %new = scf.if %in -> (tensor<4x8x2x16xbf16>) {{
      %a = tensor.insert_slice %tile into %o[%p, %p, 0, 0] [1, 1, 2, 16] [1, 1, 1, 1]
          : tensor<2x16xbf16> into tensor<4x8x2x16xbf16>
      scf.yield %a : tensor<4x8x2x16xbf16>
    }} else {{
      scf.yield %o : tensor<4x8x2x16xbf16>
    }}
    scf.forall.in_parallel {{
      tensor.parallel_insert_slice %new into %o[0, 0, 0, 0] [4, 8, 2, 16] [1, 1, 1, 1]
          : tensor<4x8x2x16xbf16> into tensor<4x8x2x16xbf16>
    }}
  }}
  bufferization.materialize_in_destination %r in restrict writable %arg0
      : (tensor<4x8x2x16xbf16>, memref<4x8x2x16xbf16>) -> ()
  return
}}
"""
_SHARED_BLOCKS = "helion.programs_shared = [0, 1]"


def _ops(module: ir.Module, name: str) -> list[ir.Operation]:
    found: list[ir.Operation] = []

    def visit(op: ir.Operation) -> ir.WalkResult:
        if op.name == name:
            found.append(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    return found


def test_the_tiles_stored_into_a_shared_region() -> None:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_REGION.format(mark=_SHARED_BLOCKS))
        (insert,) = _ops(module, "tensor.parallel_insert_slice")
        (tile,) = shared_region_tiles(insert)
        assert ir.ShapedType(tile.type).shape == [2, 16]
        (loop,) = _ops(module, "scf.forall")
        xpu_checks._check_tile_ranks(loop)


def test_an_unmarked_region_stays_a_tile() -> None:
    """Not stored at positions read from a tensor: the region is what the iteration
    stores, and refused as a 4D tile, as before."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_REGION.format(mark="helion.other"))
        (insert,) = _ops(module, "tensor.parallel_insert_slice")
        assert shared_region_tiles(insert) is None
        (loop,) = _ops(module, "scf.forall")
        with pytest.raises(UnsupportedOperationError, match="4D tiles"):
            xpu_checks._check_tile_ranks(loop)


def test_a_region_written_otherwise_counts_whole() -> None:
    """A write into the region the tracing doesn't know (a fill of all of it) leaves
    the region as the stored tile."""
    filled = _REGION.format(mark=_SHARED_BLOCKS).replace(
        "scf.yield %o : tensor<4x8x2x16xbf16>\n    }",
        "%z = arith.constant 0.0 : bf16\n"
        "      %f = linalg.fill ins(%z : bf16) outs(%o : tensor<4x8x2x16xbf16>)"
        " -> tensor<4x8x2x16xbf16>\n"
        "      scf.yield %f : tensor<4x8x2x16xbf16>\n    }",
    )
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(filled)
        (insert,) = _ops(module, "tensor.parallel_insert_slice")
        (tile,) = shared_region_tiles(insert)
        assert ir.ShapedType(tile.type).shape == [4, 8, 2, 16]


def test_a_shared_region_slice_and_a_load_from_it() -> None:
    """A region slice spans the tensor-position dims whole; a load there takes one
    position and stays a tile."""
    region = (
        "%s = tensor.extract_slice %o[0, 0, 1, 0] [4, 8, 1, 16] [1, 1, 1, 1]"
        " : tensor<4x8x2x16xbf16> to tensor<4x8x16xbf16>\n"
        "    %l = tensor.extract_slice %o[%p, %p, 0, 0] [1, 1, 2, 16] [1, 1, 1, 1]"
        " : tensor<4x8x2x16xbf16> to tensor<2x16xbf16>\n    %in ="
    )
    source = _REGION.format(mark=_SHARED_BLOCKS).replace("%in =", region, 1)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        slices = [
            s
            for s in _ops(module, "tensor.extract_slice")
            if isinstance(s.operands[0], ir.BlockArgument)  # of the shared output
        ]
        assert [is_shared_region(s) for s in slices] == [True, False]
        unmarked = ir.Module.parse(source.replace(_SHARED_BLOCKS, "helion.other"))
        assert not any(
            is_shared_region(s) for s in _ops(unmarked, "tensor.extract_slice")
        )


# --- a kernel without tiles -------------------------------------------------------------

_SCALAR_KERNEL = """
module attributes {gpu.container_module} {
  gpu.module @k_kernel {
    gpu.func @k_kernel(%pos: memref<64xi64>, %ids: memref<64xi32>, %inv: memref<64xi32>)
        kernel {
      %b = gpu.block_id x
      %p = memref.load %pos[%b] : memref<64xi64>
      %i = arith.index_cast %p : i64 to index
      %v = memref.load %ids[%b] : memref<64xi32>
      memref.store %v, %inv[%i] : memref<64xi32>
      gpu.return
    }
  }
  func.func @k(%pos: memref<64xi64>, %ids: memref<64xi32>, %inv: memref<64xi32>) {
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    gpu.launch_func @k_kernel::@k_kernel blocks in (%c64, %c1, %c1)
        threads in (%c1, %c1, %c1)
        args(%pos : memref<64xi64>, %ids : memref<64xi32>, %inv : memref<64xi32>)
    return
  }
}
"""


def test_vector_to_xegpu_skips_a_module_with_nothing_to_convert() -> None:
    """The workaround (``targets.xpu._VectorToXeGPU``) and the lighthouse failure it
    avoids, kept visible: once lighthouse's schedule takes the module, drop both."""
    with ir.Context() as context, ir.Location.unknown():
        module = ir.Module.parse(_SCALAR_KERNEL)
        BackendDriver(module, "k", result_to_args=False, benchmark=False)
        before = str(module)
        assert str(xpu_target._VectorToXeGPU().apply(module)) == before
        with pytest.raises(ValueError, match="exactly one target handle"):
            TransformStage(xegpu.vector_to_xegpu_schedule(), context).apply(module)


def _gpu_func(module: ir.Module) -> ir.Operation:
    (func,) = _ops(module, "gpu.func")
    return func


def test_a_kernel_without_tiles_takes_one_subgroup() -> None:
    with ir.Context(), ir.Location.unknown():
        plan = xegpu_layouts.plan_scalar(
            _gpu_func(ir.Module.parse(_SCALAR_KERNEL)), xegpu_layouts.Hints()
        )
        assert (plan.grid.subgroups, plan.threads, plan.anchors) == (1, 16, [])
        with pytest.raises(xegpu_layouts.HintError):
            xegpu_layouts.plan_scalar(
                _gpu_func(ir.Module.parse(_SCALAR_KERNEL)),
                xegpu_layouts.Hints(sg_tile=(1, 16)),
            )


@pytest.mark.parametrize(
    "line",
    [
        "memref.copy %ids, %inv : memref<64xi32> to memref<64xi32>",
        "%z = arith.constant 0 : i32\n"
        "      %w = vector.transfer_read %ids[%b], %z {in_bounds = [true]}"
        " : memref<64xi32>, vector<16xi32>",
    ],
    ids=["copy", "vector"],
)
def test_a_kernel_with_tiles_is_not_scalar(line: str) -> None:
    """A copy or a vector is a tile for the other plans (or their refusals)."""
    source = _SCALAR_KERNEL.replace("gpu.return", line + "\n      gpu.return")
    with ir.Context(), ir.Location.unknown():
        func = _gpu_func(ir.Module.parse(source))
        assert xegpu_layouts.plan_scalar(func, xegpu_layouts.Hints()) is None


# --- on the device: exact -------------------------------------------------------------


def _slots(tokens: int, blocks: int) -> torch.Tensor:
    slots = torch.randperm(blocks * 64)[:tokens]
    slots[::7] = -1
    return slots


def _cached(
    caches: list[torch.Tensor], sources: list[torch.Tensor], slots: torch.Tensor
) -> list[torch.Tensor]:
    """The caches with each token's rows at its slot (the reference)."""
    out = [cache.clone() for cache in caches]
    for t, s in enumerate(slots.tolist()):
        if s >= 0:
            for cache, source in zip(out, sources, strict=True):
                cache[s // 64, s % 64] = source[t]
    return out


@pytest.mark.xpu_runtime
@pytest.mark.isolated
@pytest.mark.parametrize("d", [64, 128])
def test_kv_cache_write_runs(d: int) -> None:
    """Slots shuffled, every 7th token padding; several calls (a race shows only
    some of the time); wrong slots must differ (negative control)."""
    torch.manual_seed(0)
    tokens, heads, blocks = 200, 8, 8
    key, value = (torch.randn(tokens, heads, d, dtype=BF16) for _ in range(2))
    caches = [torch.randn(blocks, 64, heads, d, dtype=BF16) for _ in range(2)]
    slots = _slots(tokens, blocks)
    want = _cached(caches, [key, value], slots)
    kernel = _kernel(reshape_and_cache)
    for mapping, right in ((slots, True), (torch.roll(slots, 1), False)):
        for _ in range(5 if right else 1):
            got = [cache.to("xpu") for cache in caches]
            kernel(key.to("xpu"), value.to("xpu"), *got, mapping.to("xpu"))
            torch.xpu.synchronize()
            same = all(
                torch.equal(g.cpu(), w) for g, w in zip(got, want, strict=True)
            )
            assert same == right


@pytest.mark.xpu_runtime
@pytest.mark.isolated
def test_scatter_rows_runs() -> None:
    torch.manual_seed(0)
    x = torch.randn(300, 256, dtype=BF16)
    pos = torch.randperm(300)
    want = torch.empty_like(x)
    want[pos] = x
    kernel = _kernel(scatter_rows)
    for order, right in ((pos, True), (torch.roll(pos, 1), False)):
        for _ in range(5 if right else 1):
            out = torch.full_like(x, -7.0, device="xpu")
            kernel(x.to("xpu"), order.to("xpu"), out)
            torch.xpu.synchronize()
            assert torch.equal(out.cpu(), want) == right


@pytest.mark.xpu_runtime
@pytest.mark.isolated
def test_slot_rows_runs() -> None:
    """``state[idx[r]] = state[idx[r]] * 0.5 + x[r]``: exact (``* 0.5`` is)."""
    torch.manual_seed(0)
    idx = torch.randperm(90)[:33]
    x, state = torch.randn(33, 64), torch.randn(90, 64)
    want = state.clone()
    want[idx] = want[idx] * 0.5 + x
    kernel = _kernel(slot_rows)
    for slots, right in ((idx, True), (torch.roll(idx, 1), False)):
        for _ in range(5 if right else 1):
            got = state.to("xpu")
            kernel(x.to("xpu"), slots.to("xpu"), got)
            torch.xpu.synchronize()
            assert torch.equal(got.cpu(), want) == right


@pytest.mark.xpu_runtime
@pytest.mark.isolated
def test_inverse_ids_runs() -> None:
    """A token id per iteration, at a shuffled position; the last stays unwritten."""
    torch.manual_seed(0)
    pos = torch.randperm(301)[:300]
    ids = torch.arange(300, dtype=torch.int32)
    want = torch.full((301,), -1, dtype=torch.int32)
    want[pos] = ids
    kernel = _kernel(inverse_ids)
    for order, right in ((pos, True), (torch.roll(pos, 1), False)):
        for _ in range(5 if right else 1):
            inv = torch.full((301,), -1, dtype=torch.int32, device="xpu")
            kernel(order.to("xpu"), ids.to("xpu"), inv)
            torch.xpu.synchronize()
            assert torch.equal(inv.cpu(), want) == right
