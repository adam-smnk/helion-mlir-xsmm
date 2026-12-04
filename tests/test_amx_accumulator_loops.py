"""Accumulators of AMX contractions that hoisting moved out of the rewrite's reach.

Upstream's AMX rewrite takes a contraction whose accumulator is carried by a K
loop, alone or in a batch-reduce loop of step 1, or read in the contraction's
own block. A grid tile of one register block (32x32) has no register loops, so
hoisting also carried its accumulator through the K chunk loop (problem 6 of
KernelBench's level 1, 256x256x16384 in two K chunks); with K one AMX step,
hoisting moved the first accumulator read out of the register loops. Both
contractions then compiled to per-element code.

AMX is forced on and nothing is executed, except by ``amx_host_only`` tests.
"""

from __future__ import annotations

import importlib
import math
import re
from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.execution.target import TargetInfo
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
from mlir.dialects.transform import loop as transform_loop
import pytest
import torch
from torch import Tensor

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import sink_accumulator_reads
from helion_mlir_backend._compiler.mlir_transforms import subset_hoist_loops

if TYPE_CHECKING:
    from collections.abc import Callable

# The package exports functions named like its modules.
mm = importlib.import_module("helion_mlir_utils.matmul")

amx_host_only = pytest.mark.skipif(
    not TargetInfo.host().is_supported("amx"), reason="executes AMX code"
)


# --- Kernels --------------------------------------------------------------------


def _gemm(a: Tensor, b: Tensor) -> Tensor:
    """The plain GEMM: row-major operands, K in chunks."""
    m, k = a.shape
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(a.dtype)
    return out


def _plain_case(m: int, n: int, k: int, tiles: tuple[int, int, int]) -> tuple:
    kernel = helion.kernel(
        _gemm,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=list(tiles)),
    )
    a = torch.empty(m, k, dtype=torch.bfloat16)
    return kernel, [a, torch.empty(k, n, dtype=torch.bfloat16)]


def _fused_pack_case(
    m: int,
    n: int,
    k: int,
    tiles: tuple[int, int, int] | None = None,
    trans_a: bool = False,
    trans_b: bool = False,
) -> tuple:
    """The helpers' kernel on ``tiles``, by default those of their heuristic."""
    blocks, k_chunked, k_even = mm._fused_pack_tiles(m, n, k, trans_a, tiles)
    kernel = helion.kernel(
        mm._matmul_fused_pack.body,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=blocks),
    )
    a = torch.empty((k, m) if trans_a else (m, k), dtype=torch.bfloat16)
    b = torch.empty((n, k) if trans_b else (k, n), dtype=torch.bfloat16)
    consts = map(hl.constexpr, (k_chunked, k_even, trans_a, trans_b))
    return kernel, [a, b, None, None, None, mm.identity_epilogue, *consts]


def _after(
    kernel: helion.Kernel,
    args: list[object],
    stage: str = "x86.vector_contract_to_amx_dot_product",
) -> str:
    """The module after the first stage whose description contains ``stage``."""
    lowered = lower_opt_with_amx(
        generate_mlir(kernel, args),
        kernel.fn.__name__,
        lambda applied, _: stage in applied,
    )
    assert lowered is not None
    return str(lowered[1])


def _assert_only_amx(text: str) -> None:
    assert "x86.amx.tile_mulf" in text
    assert "vector.contract" not in text


@pytest.mark.isolated
def test_large_k_small_output_reaches_amx(monkeypatch: pytest.MonkeyPatch) -> None:
    """Level 1 problem 6 on 64 threads, on one-register-block tiles with K in
    two chunks, as the helpers' heuristic chose them."""
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    kernel, args = _fused_pack_case(256, 256, 16384, (32, 32, 8192))
    _assert_only_amx(_after(kernel, args))


@pytest.mark.isolated
@pytest.mark.parametrize(
    "case",
    [
        # A rest chunk after the chunk loop, a ragged K, partial M and N tiles.
        (64, 64, 320, (32, 32, 128)),
        (48, 48, 130, (32, 32, 64)),
        (64, 64, 256, (32, 32, 64), True, False),
        (64, 64, 256, (32, 32, 64), False, True),
        # K of one AMX step, on tiles with register loops.
        (64, 64, 32, (64, 64, 32)),
        (80, 64, 32, (64, 32, 32), True, False),
    ],
    ids=["rest_chunk", "partial", "trans_a", "trans_b", "k32", "k32_partial"],
)
def test_fused_pack_reaches_amx(case: tuple) -> None:
    _assert_only_amx(_after(*_fused_pack_case(*case)))


@pytest.mark.isolated
@pytest.mark.parametrize("tiles", [(32, 32, 64), (32, 32, 32), (64, 64, 64)], ids=str)
def test_plain_gemm_reaches_amx(tiles: tuple[int, int, int]) -> None:
    """A GEMM of row-major operands, as users write it."""
    _assert_only_amx(_after(*_plain_case(64, 64, 128, tiles)))


def _split_k(a: Tensor, b: Tensor) -> Tensor:
    """Partial products ``[S, M, N]`` of a K split into S parts: one per tile, so
    the accumulator has a unit batch dim, and K in chunks."""
    m, splits, k = a.shape
    n = b.size(2)
    k = hl.specialize(k)
    hl.specialize(b.size(1))
    out = torch.empty([splits, m, n], dtype=torch.float32, device=a.device)
    for tile_s, tile_m, tile_n in hl.tile([splits, m, n]):
        acc = hl.zeros([tile_s, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            x, y = a[tile_m, tile_s, tile_k], b[tile_s, tile_k, tile_n]
            x = x.reshape(x.size(0), x.size(1), x.size(2) // 2, 2)
            y = y.reshape(y.size(0), y.size(1) // 2, 2, y.size(2)).permute(0, 1, 3, 2)
            acc = acc + torch.einsum("mscv,scnv->smn", x, y)
        out[tile_s, tile_m, tile_n] = acc
    return out


@pytest.mark.isolated
@pytest.mark.parametrize("tile", [32, 64])
def test_unit_batch_dim_accumulates_in_place(tile: int) -> None:
    """No chunk copies the tile's accumulator: with the chunk loop left out of
    hoisting, each did, as one vector of the whole tile (LLVM aborts on one of
    64k elements)."""
    kernel = helion.kernel(
        _split_k,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=[1, tile, tile, 128]),
    )
    a = torch.empty(128, 2, 512, dtype=torch.bfloat16)
    b = torch.empty(2, 512, 128, dtype=torch.bfloat16)
    # After the remaining copies and linalg ops are vectorized too.
    text = _after(kernel, [a, b], "convert-linalg-to-loops")
    _assert_only_amx(text)
    shapes = re.findall(r"vector<((?:\d+x)+)f32>", text)
    largest = max(math.prod(map(int, shape[:-1].split("x"))) for shape in shapes)
    assert largest < tile * tile


@amx_host_only
@pytest.mark.isolated
@pytest.mark.parametrize("tiles", [(32, 32, 64), (64, 32, 128)], ids=str)
def test_k_chunks_match_reference(tiles: tuple[int, int, int]) -> None:
    kernel, (a, b) = _plain_case(96, 64, 320, tiles)
    torch.manual_seed(0)
    a, b = (torch.randn(x.shape, dtype=torch.bfloat16) for x in (a, b))
    expected = a.double() @ b.double()
    error = (kernel(a, b).double() - expected).abs().max() / expected.abs().max()
    assert error.item() < 1e-2


# --- The transform ops ------------------------------------------------------------


def _apply(build: Callable[[ir.Value], object], source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            build(lh_transform.match_op(named_seq.bodyTarget, "func.func"))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _hoist(funcs: ir.Value) -> None:
    for loops in subset_hoist_loops(funcs):
        transform_loop.loop_hoist_loop_invariant_subsets(loops)


def _contract(dtype: str, acc: str, rows: int) -> str:
    return (
        "vector.contract {indexing_maps = [affine_map<(m, n, k, v) -> (m, k, v)>, "
        "affine_map<(m, n, k, v) -> (k, n, v)>, affine_map<(m, n, k, v) -> (m, n)>], "
        'iterator_types = ["parallel", "parallel", "reduction", "reduction"], '
        f"kind = #vector.kind<add>}} %a, %b, {acc} : vector<{rows}x16x2x{dtype}>, "
        f"vector<16x16x2x{dtype}> into vector<{rows}x16xf32>"
    )


def _chunk_loop(step: int, dtype: str = "bf16", rows: int = 16, depth: int = 1) -> str:
    """A loop of ``step`` around a K loop, or around a batch-reduce loop and a K
    loop (``depth`` 2), accumulating into one block."""
    opens = "\n".join(
        f"scf.for %j{d} = %c0 to %n step %c{16 if d == depth - 1 else 1} iter_args(%t{d + 1} = %t{d}) -> "
        "(tensor<32x32xf32>) {"
        for d in range(depth)
    )
    results = "\n".join(
        f"scf.yield %r{d + 1} : tensor<32x32xf32> }}" for d in reversed(range(depth))
    )
    for d in range(depth):
        opens = opens.replace(f"scf.for %j{d} ", f"%r{d} = scf.for %j{d} ")
    return f"""
func.func @f(%init: tensor<32x32xf32>, %n: index, %a: vector<{rows}x16x2x{dtype}>,
             %b: vector<16x16x2x{dtype}>) -> tensor<32x32xf32> {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %step = arith.constant {step} : index
  %pad = arith.constant 0.0 : f32
  %out = scf.for %i = %c0 to %n step %step iter_args(%t0 = %init)
      -> (tensor<32x32xf32>) {{
    {opens}
    %acc = vector.transfer_read %t{depth}[%c0, %c16], %pad {{in_bounds = [true, true]}}
        : tensor<32x32xf32>, vector<{rows}x16xf32>
    %y = {_contract(dtype, "%acc", rows)}
    %r{depth} = vector.transfer_write %y, %t{depth}[%c0, %c16]
        {{in_bounds = [true, true]}} : vector<{rows}x16xf32>, tensor<32x32xf32>
    {results}
    scf.yield %r0 : tensor<32x32xf32>
  }}
  return %out : tensor<32x32xf32>
}}
"""


def _loops_around_read(text: str) -> int:
    """``scf.for`` loops open where the accumulator is read."""
    return text[: text.index("vector.transfer_read")].count("scf.for")


@pytest.mark.parametrize(
    ("loop", "kept"),
    [
        ({"step": 8192}, 1),  # a K chunk loop: the accumulator stays in it
        ({"step": 1, "depth": 2}, 1),  # three loops: one more than the rewrite takes
        ({"step": 1}, 0),  # a batch-reduce loop
        ({"step": 8192, "dtype": "f32"}, 0),  # not an AMX contraction: element type
        ({"step": 8192, "rows": 8}, 0),  # and block
    ],
    ids=["chunks", "three_loops", "batch_reduce", "f32", "8_rows"],
)
def test_subset_hoist_loops(loop: dict[str, object], kept: int) -> None:
    assert _loops_around_read(_apply(_hoist, _chunk_loop(**loop))) == kept


def _distant_read(read: str) -> str:
    """A contraction in a register loop, ``read`` above it."""
    return f"""
func.func @f(%zeros: tensor<32x32xf32>, %buf: memref<32x32xf32>, %n: index,
             %a: vector<16x16x2xbf16>, %b: vector<16x16x2xbf16>) {{
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %pad = arith.constant 0.0 : f32
  %acc = {read}
  scf.for %i = %c0 to %n step %c16 {{
    %y = {_contract("bf16", "%acc", 16)}
    vector.transfer_write %y, %buf[%c0, %c0] {{in_bounds = [true, true]}}
        : vector<16x16xf32>, memref<32x32xf32>
  }}
  return
}}
"""


_READ = (
    "vector.transfer_read {}[%c0, %c16], %pad {{in_bounds = [true, true]}} : "
    "{}<32x32xf32>, vector<16x16xf32>"
)


def test_sink_accumulator_reads_moves_tensor_read() -> None:
    text = _apply(
        sink_accumulator_reads, _distant_read(_READ.format("%zeros", "tensor"))
    )
    assert text.count("vector.transfer_read") == 1
    assert _loops_around_read(text) == 1


@pytest.mark.parametrize(
    "read",
    [_READ.format("%buf", "memref"), "arith.constant dense<0.0> : vector<16x16xf32>"],
    ids=["memref", "constant"],
)
def test_sink_accumulator_reads_leaves_others(read: str) -> None:
    source = _distant_read(read)
    with ir.Context():
        expected = str(ir.Module.parse(source))
    assert _apply(sink_accumulator_reads, source) == expected
