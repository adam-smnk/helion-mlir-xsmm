"""End-to-end execution under the backend's optimizing lighthouse pipeline.

f32 only: bf16 needs AMX hardware to execute (covered at IR level by test_amx_ir_gate.py).
"""

from __future__ import annotations

import importlib
import re
from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir import passmanager
from mlir.dialects import transform
from mlir.dialects.transform import structured
import pytest
import torch

from tests.harness import lower_opt_with_amx
from tests.harness import opt_pipeline

from helion_mlir_backend import generate_mlir
from helion_mlir_backend import lower_mlir
from helion_mlir_backend._compiler.helion_transforms import align_operand_rows
from helion_mlir_backend._compiler.helion_transforms import amx_move_offsets
from helion_mlir_backend._compiler.helion_transforms import fold_empty_slices
from helion_mlir_backend._compiler.helion_transforms import forward_rows
from helion_mlir_backend._compiler.helion_transforms import hoist_allocas
from helion_mlir_backend._compiler.helion_transforms import legalize_for_llvm
from helion_mlir_backend._compiler.helion_transforms import linearize_vector_ops
from helion_mlir_backend._compiler.helion_transforms import lower_transposes
from helion_mlir_backend._compiler.helion_transforms import materialize_operand_pads
from helion_mlir_backend._compiler.helion_transforms import schedule_amx_loads
from helion_mlir_backend._compiler.helion_transforms import split_contraction_operands
from helion_mlir_backend._compiler.helion_transforms import split_copies
from helion_mlir_backend._compiler.helion_transforms import split_transfers
from helion_mlir_backend._compiler.helion_transforms import unroll_transfers
from helion_mlir_backend._compiler.helion_transforms import vectorize_linalg
from helion_mlir_backend._compiler.helion_transforms import version_padded_operands
from helion_mlir_backend._compiler.helion_transforms import x86_contractions
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import expand_atan2
from helion_mlir_backend._compiler.mlir_transforms import (
    forward_rows as forward_rows_op,
)
from helion_mlir_backend._compiler.mlir_transforms import match_scalar_contractions
from helion_mlir_backend._compiler.mlir_transforms import reduce_periodic_arguments
from helion_mlir_backend._compiler.mlir_transforms import (
    split_contraction_operands as split_contraction_operands_op,
)

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.isolated, pytest.mark.slow]


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[32, 32])
)
def opt_elementwise_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm, tn in hl.tile(x.size()):
        out[tm, tn] = torch.relu(x[tm, tn] * 2.0 + y[tm, tn])
    return out


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[32, 32, 32])
)
def opt_addmm_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[32, 128])
)
def opt_row_sum_loop_kernel(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tm in hl.tile(m):
        acc = hl.zeros([tm], dtype=torch.float32)
        for tn in hl.tile(n):
            acc = acc + x[tm, tn].sum(dim=-1)
        out[tm] = acc
    return out


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[32, 128])
)
def opt_row_max_kernel(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tm in hl.tile(m):
        acc = hl.full([tm], float("-inf"), dtype=torch.float32)
        for tn in hl.tile(n):
            acc = torch.maximum(acc, x[tm, tn].amax(dim=-1))
        out[tm] = acc
    return out


@helion.kernel(
    backend="mlir",
    static_shapes=True,
    config=helion.Config(block_sizes=[1, 32, 32, 32]),
)
def opt_ragged_k_bmm_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    batch, m, k = x.size()
    _, _, n = y.size()
    out = torch.empty([batch, m, n], dtype=x.dtype, device=x.device)
    for tb, tm, tn in hl.tile([batch, m, n]):
        acc = hl.zeros([tb, tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.baddbmm(acc, x[tb, tm, tk], y[tb, tk, tn])
        out[tb, tm, tn] = acc
    return out


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[32, 32])
)
def opt_col_sum_kernel(x: torch.Tensor) -> torch.Tensor:
    k, n = x.size()
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tn in hl.tile(n):
        acc = hl.zeros([tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = acc + x[tk, tn].sum(dim=0)
        out[tn] = acc
    return out


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[32])
)
def opt_tile_sums_kernel(x: torch.Tensor) -> torch.Tensor:
    n = x.size(0)
    out = torch.ones([(n + 31) // 32, x.size(1)], dtype=x.dtype, device=x.device)
    for t in hl.tile(n):
        out[t.id, :] = out[t.id, :] + x[t, :].sum(0)
    return out


@helion.kernel(
    backend="mlir",
    static_shapes=True,
    config=helion.Config(block_sizes=[32, 128, 128]),
)
def opt_online_softmax_kernel(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tm in hl.tile(m):
        mi = hl.full([tm], float("-inf"), dtype=torch.float32)
        di = hl.zeros([tm], dtype=torch.float32)
        for tn in hl.tile(n):
            values = x[tm, tn]
            mi_next = torch.maximum(mi, torch.amax(values, dim=1))
            di = di * torch.exp(mi - mi_next) + torch.exp(
                values - mi_next[:, None]
            ).sum(dim=1)
            mi = mi_next
        for tn in hl.tile(n):
            out[tm, tn] = torch.exp(x[tm, tn] - mi[:, None]) / di[:, None]
    return out


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[2, 4, 4])
)
def opt_packed_gemm_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pack A and B into 32x32 blocks, then a blocked contraction over tiles of
    blocks (partial ones too)."""
    m, k = a.size()
    _, n = b.size()
    mb, kb, nb = (m + 31) // 32, (k + 31) // 32, (n + 31) // 32
    a4 = torch.empty((mb, kb, 32, 32), dtype=a.dtype, device=a.device)
    b4 = torch.empty((nb, kb, 32, 32), dtype=b.dtype, device=b.device)
    out4 = torch.empty((mb, 32, nb, 32), dtype=a.dtype, device=a.device)
    for tm, tk in hl.tile([mb * 32, kb * 32], block_size=[32, 32]):
        a4[tm.id, tk.id, :, :] = a[tm, tk]
    for tn, tk in hl.tile([nb * 32, kb * 32], block_size=[32, 32]):
        b4[tn.id, tk.id, :, :] = b[tk, tn]
    hl.barrier()
    for tbm, tbn in hl.tile([mb, nb]):
        acc = hl.zeros([tbm, tbn, 32, 32], dtype=torch.float32)
        for tbk in hl.tile(kb):
            acc = acc + torch.einsum(
                "akmc,bkcn->abmn", a4[tbm, tbk, :, :], b4[tbn, tbk, :, :]
            )
        out4[tbm, :, tbn, :] = acc.permute(0, 2, 1, 3)
    return out4.view(mb * 32, nb * 32)[:m, :n]


def _cpu_utils_cases() -> dict[str, tuple[Callable[[], object], Callable[[], object]]]:
    import helion_mlir_utils as cpu

    a, b = torch.randn(256, 192), torch.randn(192, 320)
    bias = torch.randn(320)
    batch_a, batch_b = torch.randn(2, 64, 96), torch.randn(2, 96, 128)
    layer = torch.nn.Linear(192, 160)
    rows, ragged_rows = torch.randn(64, 1024), torch.randn(64, 1000)
    ragged_a, ragged_b = torch.randn(2, 32, 40), torch.randn(2, 40, 32)
    ragged_cols = torch.randn(70, 64)
    gemm_a, gemm_b = torch.randn(70, 200), torch.randn(200, 150)
    return {
        "matmul": (lambda: cpu.matmul(a, b), lambda: a @ b),
        "matmul_bias_relu": (
            lambda: cpu.matmul(a, b, bias=bias, epilogue=torch.relu),
            lambda: torch.relu(a @ b + bias),
        ),
        "matmul_trans_b": (
            lambda: cpu.matmul(a, b.t().contiguous(), trans_b=True),
            lambda: a @ b,
        ),
        "bmm": (lambda: cpu.bmm(batch_a, batch_b), lambda: batch_a @ batch_b),
        "linear": (lambda: cpu.linear(a, layer)[0], lambda: layer(a).detach()),
        "elementwise": (
            lambda: opt_elementwise_kernel(
                a[:, :64].contiguous(), a[:, 64:128].contiguous()
            ),
            lambda: torch.relu(a[:, :64] * 2.0 + a[:, 64:128]),
        ),
        "addmm": (
            lambda: opt_addmm_kernel(a[:64], b[:, :64].contiguous()),
            lambda: a[:64] @ b[:, :64],
        ),
        "row_sum_loop": (lambda: opt_row_sum_loop_kernel(rows), lambda: rows.sum(-1)),
        "row_max_ragged": (
            lambda: opt_row_max_kernel(ragged_rows),
            lambda: ragged_rows.amax(-1),
        ),
        "online_softmax": (
            lambda: opt_online_softmax_kernel(ragged_rows),
            lambda: ragged_rows.softmax(-1),
        ),
        # Padded batch_matmul operands (miscompiled to NaNs without vectorize_pads).
        "ragged_k_bmm": (
            lambda: opt_ragged_k_bmm_kernel(ragged_a, ragged_b),
            lambda: ragged_a @ ragged_b,
        ),
        # Reductions over padded tiles (wrong without vectorize_pads).
        "col_sum_ragged": (
            lambda: opt_col_sum_kernel(ragged_cols),
            lambda: ragged_cols.sum(0),
        ),
        "tile_sums_ragged": (
            lambda: opt_tile_sums_kernel(ragged_cols),
            lambda: (
                1
                + torch.nn.functional.pad(ragged_cols, (0, 0, 0, 26))
                .reshape(-1, 32, 64)
                .sum(1)
            ),
        ),
        "packed_gemm_ragged": (
            lambda: opt_packed_gemm_kernel(gemm_a, gemm_b),
            lambda: gemm_a @ gemm_b,
        ),
    }


@pytest.mark.parametrize(
    "case",
    [
        "matmul",
        "matmul_bias_relu",
        "matmul_trans_b",
        "bmm",
        "linear",
        "elementwise",
        "addmm",
        "row_sum_loop",
        "row_max_ragged",
        "online_softmax",
        "ragged_k_bmm",
        "col_sum_ragged",
        "tile_sums_ragged",
        "packed_gemm_ragged",
    ],
)
def test_optimizing_pipeline_f32(case: str) -> None:
    torch.manual_seed(0)
    run, reference = _cpu_utils_cases()[case]
    with opt_pipeline():
        actual = run()
    torch.testing.assert_close(actual, reference(), atol=1e-3, rtol=1e-3)


RANK_REDUCING_TRANSFERS = """
func.func @f(%m: memref<?x?xf32>, %i: index, %v: vector<32xf32>) -> vector<32xf32> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %read = vector.transfer_read %m[%i, %c0], %pad : memref<?x?xf32>, vector<32xf32>
  vector.transfer_write %v, %m[%i, %c0] : vector<32xf32>, memref<?x?xf32>
  return %read : vector<32xf32>
}
"""


def _apply(make_schedule: Callable[[], ir.Module], source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = make_schedule()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def test_split_transfers_rank_reducing() -> None:
    text = _apply(split_transfers, RANK_REDUCING_TRANSFERS)
    # The read and the write, each on its in-bounds path (cleanup merges the ifs).
    assert "scf.if" in text
    assert text.count("in_bounds = [true]") == 2


READ_BEFORE_WRITE = """
func.func @f(%m: memref<16xf32>, %new: vector<16xf32>) -> vector<16xf32> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %old = vector.transfer_read %m[%c0], %pad {in_bounds = [true]}
      : memref<16xf32>, vector<16xf32>
  vector.transfer_write %new, %m[%c0] {in_bounds = [true]}
      : vector<16xf32>, memref<16xf32>
  %sum = arith.addf %old, %new : vector<16xf32>
  return %sum : vector<16xf32>
}
"""


def test_x86_contractions_keeps_read_above_write() -> None:
    text = _apply(x86_contractions, READ_BEFORE_WRITE)
    assert text.index("vector.transfer_read") < text.index("vector.transfer_write")


def test_pipeline_does_not_sink_reads() -> None:
    """No stage applies upstream's sinking of reads, which crosses writes."""
    from mlir.dialects.transform import x86

    assert hasattr(x86, "apply_patterns_x86_sink_vector_producer_ops")
    stages: list[str] = []
    x = torch.empty(32, 32)
    lower_opt_with_amx(
        generate_mlir(opt_elementwise_kernel, [x, x]),
        "opt_elementwise_kernel",
        lambda stage, _: bool(stages.append(stage)),
    )
    assert any("x86.vector_contract_to_amx_dot_product" in stage for stage in stages)
    assert not any("sink_vector_producer_ops" in stage for stage in stages)


# The copy of a partial tile into a padded block (e.g. a pad or an operand pack),
# of a block into a partial tile, and of a whole block.
PARTIAL_TILE_COPIES = """
func.func @f(%src: memref<?x?xf32, strided<[33, 1], offset: ?>>,
             %dst: memref<32x32xf32, strided<[64, 1], offset: ?>>,
             %out: memref<?x32xf32>, %buf: memref<32x32xf32>,
             %copy: memref<32x32xf32>) {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %tile = vector.transfer_read %src[%c0, %c0], %pad
      : memref<?x?xf32, strided<[33, 1], offset: ?>>, vector<32x32xf32>
  vector.transfer_write %tile, %dst[%c0, %c0] {in_bounds = [true, true]}
      : vector<32x32xf32>, memref<32x32xf32, strided<[64, 1], offset: ?>>
  %block = vector.transfer_read %buf[%c0, %c0], %pad {in_bounds = [true, true]}
      : memref<32x32xf32>, vector<32x32xf32>
  vector.transfer_write %block, %out[%c0, %c0] {in_bounds = [false, true]}
      : vector<32x32xf32>, memref<?x32xf32>
  %whole = vector.transfer_read %buf[%c0, %c0], %pad {in_bounds = [true, true]}
      : memref<32x32xf32>, vector<32x32xf32>
  vector.transfer_write %whole, %copy[%c0, %c0] {in_bounds = [true, true]}
      : vector<32x32xf32>, memref<32x32xf32>
  return
}
"""


def test_split_copies_copies_edge_tiles_by_rows() -> None:
    text = _apply(split_copies, PARTIAL_TILE_COPIES)
    # The partial copies row by row, in bounds if they fit, else with rows past
    # the source's end padding, past the destination's end not written, masked
    # past the source's last column. The whole copy is left as is.
    assert text.count("vector<32x32xf32>") == 2
    rows = re.findall(r"vector\.transfer_(read|write)[^\n]*vector<32xf32>", text)
    assert rows.count("read") == rows.count("write") == 2 * (32 + 32)
    assert text.count("vector.create_mask") == 1
    assert text.count("-> (vector<32xf32>)") == 32
    assert text.count("scf.if %") == 2 + 32 + 32


def test_split_copies_copies_many_rows_in_a_loop() -> None:
    # 128x4 of a padded tile: no unrolled row, and no n-D vector left.
    text = _apply(
        split_copies,
        """
func.func @f(%src: memref<?x?xf32>, %dst: memref<128x?xf32>) {
  %c0 = arith.constant 0 : index
  %z = arith.constant 0.0 : f32
  %r = vector.transfer_read %src[%c0, %c0], %z : memref<?x?xf32>, vector<128x4xf32>
  vector.transfer_write %r, %dst[%c0, %c0] {in_bounds = [true, false]} : vector<128x4xf32>, memref<128x?xf32>
  return
}
""",
    )
    assert "vector<128x4xf32>" not in text
    assert text.count("scf.for") == 2  # the in-bounds and the edge path
    assert text.count("vector.transfer_read") == 2


def test_unroll_split_copies_keeps_rows() -> None:
    # Unrolled, no copy is rebuilt from its rows (element by element).
    text = _apply(unroll_transfers, _apply(split_copies, PARTIAL_TILE_COPIES))
    assert "elements" not in text and "vector.insert " not in text


@pytest.mark.parametrize(
    ("name", "shape"),
    [("_pad_kernel", (33, 33)), ("_pack_a_kernel_t", (45, 70))],
    ids=["pad", "pack_a_t"],
)
def test_partial_tile_copies_lower_by_rows(name: str, shape: tuple[int, int]) -> None:
    """Regression: the edge tiles of a 32x32 copy lowered to about 10 MB of
    per-element LLVM code (shuffles of 1024 elements)."""
    matmul = importlib.import_module("helion_mlir_utils.matmul")
    padded = [hl.constexpr(-(-size // 32) * 32) for size in shape]
    if name.endswith("_t"):
        padded.reverse()
    text = str(lower_mlir(getattr(matmul, name), [torch.randn(shape), *padded]))
    assert not re.search(r"llvm\.shufflevector[^\n]*vector<\d{3,}x", text)
    assert text.count("llvm.insertelement") + text.count("llvm.extractelement") < 100
    assert len(text) < 200_000


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """AI-bench's 39_L2Norm_ kernel: ``x / ||x||_2`` per row, in two passes over
    column chunks."""
    m, n = x.shape
    hl.specialize(n)
    block_n = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            v = x[tile_m, tile_n].to(torch.float32)
            acc = acc + v * v
        inv = torch.rsqrt(acc.sum(-1, keepdim=True))
        for tile_n in hl.tile(n, block_size=block_n):
            out[tile_m, tile_n] = (x[tile_m, tile_n].to(torch.float32) * inv).to(
                x.dtype
            )
    return out


l2_normalize_kernel = helion.kernel(
    _l2_normalize, backend="mlir", config=helion.Config(block_sizes=[513, 8])
)


def test_ragged_bf16_l2_normalize_runs() -> None:
    """Regression: copying the partial last row tile of a 129x513 bf16 output
    by rows of 513 aborted LLVM code generation ("Do not know how to soft
    promote this operator's operand")."""
    torch.manual_seed(0)
    x = torch.randn(129, 513, dtype=torch.bfloat16)
    expected = x.float() / x.float().norm(dim=1, keepdim=True)
    actual = l2_normalize_kernel(x)
    torch.testing.assert_close(
        actual.float(), expected.to(torch.bfloat16).float(), rtol=1e-2, atol=1e-2
    )


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[8, 1024]))
def scalar_mul_kernel(a: torch.Tensor, s: hl.constexpr) -> torch.Tensor:
    """AI-bench's 5_Matrix_scalar_multiplication kernel."""
    out = torch.empty_like(a)
    for tile in hl.tile(a.shape):
        out[tile] = a[tile] * s
    return out


def test_ragged_bf16_scalar_mul_runs() -> None:
    """Regression: the rows of the partial last row tile of a 9x33 bf16 input,
    loaded as vectors of 33 elements, aborted LLVM code generation ("Do not
    know how to soft promote this operator's operand")."""
    torch.manual_seed(0)
    a = torch.randn(9, 33, dtype=torch.bfloat16)
    actual = scalar_mul_kernel(a, hl.constexpr(3.0))
    expected = (a.float() * 3.0).to(torch.bfloat16)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=1e-2, atol=1e-2)


def _apply_bare(make_op: Callable[[ir.Value], object], source: str) -> tuple[str, str]:
    """``source`` as printed, and after the transform op alone (no cleanup)."""
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            make_op(lh_transform.match_op(named_seq.bodyTarget, "func.func"))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return before, str(module)


# Rows of the 16x16x2 VNNI transpose, scaled down: four rows read and rebuilt
# before the bitcast and the row extracts (the input side), four shuffled rows
# rebuilt, bitcast and extracted to be written (the output side).
ROWS_INPUT_SIDE = """
func.func @f(%r0: vector<8xbf16>, %r1: vector<8xbf16>, %r2: vector<8xbf16>,
             %r3: vector<8xbf16>) -> (vector<4xi32>, vector<4xi32>) {
  %a:8 = vector.to_elements %r0 : vector<8xbf16>
  %b:8 = vector.to_elements %r1 : vector<8xbf16>
  %c:8 = vector.to_elements %r2 : vector<8xbf16>
  %d:8 = vector.to_elements %r3 : vector<8xbf16>
  %v = vector.from_elements %a#0, %a#1, %a#2, %a#3, %a#4, %a#5, %a#6, %a#7,
      %b#0, %b#1, %b#2, %b#3, %b#4, %b#5, %b#6, %b#7,
      %c#0, %c#1, %c#2, %c#3, %c#4, %c#5, %c#6, %c#7,
      %d#0, %d#1, %d#2, %d#3, %d#4, %d#5, %d#6, %d#7 : vector<4x4x2xbf16>
  %i = vector.bitcast %v : vector<4x4x2xbf16> to vector<4x4x1xi32>
  %s = vector.shape_cast %i : vector<4x4x1xi32> to vector<4x4xi32>
  %e0 = vector.extract %s[0] : vector<4xi32> from vector<4x4xi32>
  %e3 = vector.extract %s[3] : vector<4xi32> from vector<4x4xi32>
  return %e0, %e3 : vector<4xi32>, vector<4xi32>
}
"""

ROWS_OUTPUT_SIDE = """
func.func @f(%r0: vector<4xi32>, %r1: vector<4xi32>, %r2: vector<4xi32>,
             %r3: vector<4xi32>, %m: memref<4x64xbf16>, %j: index) {
  %c0 = arith.constant 0 : index
  %a:4 = vector.to_elements %r0 : vector<4xi32>
  %b:4 = vector.to_elements %r1 : vector<4xi32>
  %c:4 = vector.to_elements %r2 : vector<4xi32>
  %d:4 = vector.to_elements %r3 : vector<4xi32>
  %v = vector.from_elements %a#0, %a#1, %a#2, %a#3, %b#0, %b#1, %b#2, %b#3,
      %c#0, %c#1, %c#2, %c#3, %d#0, %d#1, %d#2, %d#3 : vector<4x4x1xi32>
  %p = vector.bitcast %v : vector<4x4x1xi32> to vector<4x4x2xbf16>
  %e0 = vector.extract %p[0] : vector<4x2xbf16> from vector<4x4x2xbf16>
  %f0 = vector.shape_cast %e0 : vector<4x2xbf16> to vector<8xbf16>
  vector.transfer_write %f0, %m[%c0, %j] {in_bounds = [true]}
      : vector<8xbf16>, memref<4x64xbf16>
  %e1 = vector.extract %p[1] : vector<4x2xbf16> from vector<4x4x2xbf16>
  %f1 = vector.shape_cast %e1 : vector<4x2xbf16> to vector<8xbf16>
  vector.transfer_write %f1, %m[%c0, %j] {in_bounds = [true]}
      : vector<8xbf16>, memref<4x64xbf16>
  return
}
"""

# Built from two rows, written whole: to a memref and to a tensor.
ROWS_WHOLE_WRITES = """
func.func @f(%r0: vector<4xf32>, %r1: vector<4xf32>, %m: memref<8x4xf32>,
             %t: tensor<8x4xf32>, %i: index) -> tensor<8x4xf32> {
  %c0 = arith.constant 0 : index
  %a:4 = vector.to_elements %r0 : vector<4xf32>
  %b:4 = vector.to_elements %r1 : vector<4xf32>
  %v = vector.from_elements %a#0, %a#1, %a#2, %a#3, %b#0, %b#1, %b#2, %b#3
      : vector<2x4xf32>
  vector.transfer_write %v, %m[%i, %c0] {in_bounds = [true, true]}
      : vector<2x4xf32>, memref<8x4xf32>
  %w = vector.transfer_write %v, %t[%i, %c0] {in_bounds = [true, true]}
      : vector<2x4xf32>, tensor<8x4xf32>
  return %w : tensor<8x4xf32>
}
"""


def test_forward_rows_input_side() -> None:
    _, text = _apply_bare(forward_rows_op, ROWS_INPUT_SIDE)
    assert "from_elements" not in text
    # Each row cast flat: no 2-D bitcast (lowered one element at a time).
    assert text.count("vector.bitcast %arg0 : vector<8xbf16> to vector<4xi32>") == 1
    assert text.count("vector.bitcast %arg3 : vector<8xbf16> to vector<4xi32>") == 1
    assert "x1xi32" not in text
    assert "return %4, %7 : vector<4xi32>, vector<4xi32>" in text


def test_forward_rows_output_side() -> None:
    text = _apply(forward_rows, ROWS_OUTPUT_SIDE)
    assert "from_elements" not in text and "to_elements" not in text
    assert "vector.bitcast %arg0 : vector<4xi32> to vector<8xbf16>" in text
    assert "vector.bitcast %arg1 : vector<4xi32> to vector<8xbf16>" in text
    assert text.count("vector.transfer_write") == 2
    assert "shape_cast" not in text


def test_forward_rows_whole_writes() -> None:
    text = _apply(forward_rows, ROWS_WHOLE_WRITES)
    assert "from_elements" not in text and "to_elements" not in text
    writes = re.findall(r"vector\.transfer_write (%\w+), (%\w+)\[", text)
    assert writes.count(("%arg0", "%arg2")) == writes.count(("%arg1", "%arg2")) == 1
    # On the tensor, chained: the second row into the first row's result.
    assert ("%arg0", "%arg3") in writes and ("%arg1", "%1") in writes


# Each left alone: not whole rows in order, or a use not row by row.
_TWO_ROWS = """
func.func @f(%r0: vector<4xf32>, %r1: vector<4xf32>, %s: f32, %m: memref<8x4xf32>,
             %i: index) -> {result_type} {{
  %c0 = arith.constant 0 : index
  %a:4 = vector.to_elements %r0 : vector<4xf32>
  %b:4 = vector.to_elements %r1 : vector<4xf32>
  %v = vector.from_elements {elements} : {built_type}
  {use}
}}
"""
_ROWS = "%a#0, %a#1, %a#2, %a#3, %b#0, %b#1, %b#2, %b#3"
_EXTRACT = (
    "%e = vector.extract %v[1] : vector<4xf32> from vector<2x4xf32>\n"
    "  return %e : vector<4xf32>"
)
_UNCHANGED = {
    "partial_row": ("%a#0, %a#1, %b#0, %b#1, %a#2, %a#3, %b#2, %b#3", _EXTRACT),
    "out_of_order": ("%a#1, %a#0, %a#2, %a#3, %b#0, %b#1, %b#2, %b#3", _EXTRACT),
    "row_twice_in_part": ("%a#0, %a#1, %a#2, %a#3, %a#0, %a#1, %b#2, %b#3", _EXTRACT),
    "scalar": ("%a#0, %a#1, %a#2, %a#3, %b#0, %b#1, %b#2, %s", _EXTRACT),
    "returned": (_ROWS, "return %v : vector<2x4xf32>"),
    "flattened": (
        _ROWS,
        (
            "%f = vector.shape_cast %v : vector<2x4xf32> to vector<8xf32>\n"
            "  return %f : vector<8xf32>"
        ),
    ),
    "leading_dim_changed": (
        _ROWS,
        (
            "%f = vector.shape_cast %v : vector<2x4xf32> to vector<4x2xf32>\n"
            "  %e = vector.extract %f[0] : vector<2xf32> from vector<4x2xf32>\n"
            "  return %e : vector<2xf32>"
        ),
    ),
    "element_extract": (
        _ROWS,
        "%e = vector.extract %v[1, 2] : f32 from vector<2x4xf32>\n  return %e : f32",
    ),
    "dynamic_extract": (
        _ROWS,
        (
            "%e = vector.extract %v[%i] : vector<4xf32> from vector<2x4xf32>\n"
            "  return %e : vector<4xf32>"
        ),
    ),
    "masked_write": (
        _ROWS,
        (
            "%k = vector.create_mask %i, %i : vector<2x4xi1>\n"
            "  vector.transfer_write %v, %m[%c0, %c0], %k {in_bounds = [true, true]}"
            " : vector<2x4xf32>, memref<8x4xf32>\n  return"
        ),
    ),
    "out_of_bounds_write": (
        _ROWS,
        (
            "vector.transfer_write %v, %m[%i, %c0] {in_bounds = [false, true]}"
            " : vector<2x4xf32>, memref<8x4xf32>\n  return"
        ),
    ),
    "permuted_write": (
        _ROWS,
        (
            "vector.transfer_write %v, %m[%c0, %c0] {in_bounds = [true, true],"
            " permutation_map = affine_map<(d0, d1) -> (d1, d0)>}"
            " : vector<2x4xf32>, memref<8x4xf32>\n  return"
        ),
    ),
    "one_row_use_other_not": (
        _ROWS,
        (
            "%e = vector.extract %v[1] : vector<4xf32> from vector<2x4xf32>\n"
            "  return %v : vector<2x4xf32>"
        ),
    ),
}


def _unchanged_case(elements: str, use: str) -> str:
    result = re.search(r"return( %\w+ : ([^\n]+))?$", use)
    result_type = result.group(2) if result.group(1) else "()"
    return _TWO_ROWS.format(
        elements=elements,
        built_type="vector<2x4xf32>",
        use=use,
        result_type=result_type,
    )


def test_forward_rows_forwards_whole_rows_of_the_template() -> None:
    # The cases below differ from this one only in what they name.
    before, after = _apply_bare(forward_rows_op, _unchanged_case(_ROWS, _EXTRACT))
    assert "from_elements" in before and "from_elements" not in after
    assert "return %arg1 : vector<4xf32>" in after


@pytest.mark.parametrize("case", sorted(_UNCHANGED))
def test_forward_rows_leaves_others_alone(case: str) -> None:
    before, after = _apply_bare(forward_rows_op, _unchanged_case(*_UNCHANGED[case]))
    assert after == before


# A row taken from casts of a vector that isn't built of rows here.
_CAST_ROWS = """
func.func @f(%v: {source}, %i: index) -> {row} {{
  {casts}
  %e = vector.extract %c[{position}] : {row} from {result}
  return %e : {row}
}}
"""
_VNNI_CASTS = (
    "%b = vector.bitcast %v : vector<32x16xi32> to vector<32x32xbf16>\n"
    "  %c = vector.shape_cast %b : vector<32x32xbf16> to vector<32x16x2xbf16>"
)


def _cast_rows(casts: str, position: str, source: str, result: str, row: str) -> str:
    return _CAST_ROWS.format(
        casts=casts, position=position, source=source, result=result, row=row
    )


def test_forward_rows_takes_a_row_out_before_its_casts() -> None:
    types = ("vector<32x16xi32>", "vector<32x16x2xbf16>", "vector<16x2xbf16>")
    before, after = _apply_bare(forward_rows_op, _cast_rows(_VNNI_CASTS, "5", *types))
    assert "vector.extract %arg0[5] : vector<16xi32> from vector<32x16xi32>" in after
    assert re.search(r"bitcast %\w+ : vector<16xi32> to vector<32xbf16>", after)
    assert re.search(r"shape_cast %\w+ : vector<32xbf16> to vector<16x2xbf16>", after)
    assert "vector.extract %arg0" not in before


@pytest.mark.parametrize(
    ("casts", "position", "types"),
    [
        # The cast changes the leading dim.
        (
            "%c = vector.shape_cast %v : vector<4x8xf32> to vector<8x4xf32>",
            "1",
            ("vector<4x8xf32>", "vector<8x4xf32>", "vector<4xf32>"),
        ),
        # A dynamic position; more than a row's position.
        (
            _VNNI_CASTS,
            "%i",
            ("vector<32x16xi32>", "vector<32x16x2xbf16>", "vector<16x2xbf16>"),
        ),
        (
            _VNNI_CASTS,
            "5, 3",
            ("vector<32x16xi32>", "vector<32x16x2xbf16>", "vector<2xbf16>"),
        ),
        # A vector of rank 1.
        (
            "%c = vector.shape_cast %v : vector<32xf32> to vector<4x8xf32>",
            "1",
            ("vector<32xf32>", "vector<4x8xf32>", "vector<8xf32>"),
        ),
    ],
    ids=["leading_dim", "dynamic", "part_of_a_row", "rank_1"],
)
def test_forward_rows_leaves_other_cast_rows(
    casts: str, position: str, types: tuple[str, str, str]
) -> None:
    before, after = _apply_bare(forward_rows_op, _cast_rows(casts, position, *types))
    assert after == before


def test_transposed_vnni_pack_moves_no_pairs() -> None:
    """Regression: the rows of the transposed A, packed as ``[rows, pairs, 2]``, were
    rebuilt pair by pair, which LLVM undid for bf16 vectors but not for i16 ones."""
    matmul = importlib.import_module("helion_mlir_utils.matmul")
    consts = [hl.constexpr(v) for v in (512, 512, True, False)]
    a, b = torch.randn(512, 256).bfloat16(), torch.randn(512, 128).bfloat16()
    args = [a, b, None, None, None, matmul.identity_epilogue, *consts, None]
    text = str(lower_mlir(matmul._matmul_fused_pack((256, 128, 512)), args))
    assert "llvm.shufflevector" in text
    assert not re.search(r"vector<2x(bf16|i16)>", text)


RANK_1_ROWS = """
func.func @f(%r0: vector<4xf32>) -> vector<4xf32> {
  %a:4 = vector.to_elements %r0 : vector<4xf32>
  %v = vector.from_elements %a#0, %a#1, %a#2, %a#3 : vector<4xf32>
  return %v : vector<4xf32>
}
"""


def test_forward_rows_leaves_rank_1_alone() -> None:
    before, after = _apply_bare(forward_rows_op, RANK_1_ROWS)
    assert after == before


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[8]))
def reciprocal_rows_kernel(x: torch.Tensor) -> torch.Tensor:
    """Rows scaled by the reciprocal of their sum of magnitudes (AI-bench's
    38_L1Norm_, in one pass)."""
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        out[tile_m, :] = row * (1.0 / row.abs().sum(-1, keepdim=True))
    return out


def _softmax(x: torch.Tensor) -> torch.Tensor:
    """AI-bench's 23_Softmax kernel: row softmax in passes over column chunks."""
    m, n = x.shape
    hl.specialize(n)
    block_n = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        top = hl.full([tile_m, block_n], float("-inf"), dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            top = torch.maximum(top, x[tile_m, tile_n].to(torch.float32))
        row_top = torch.amax(top, dim=-1, keepdim=True)
        total = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            total = total + torch.exp(x[tile_m, tile_n].to(torch.float32) - row_top)
        inv = 1.0 / total.sum(-1, keepdim=True)
        for tile_n in hl.tile(n, block_size=block_n):
            e = torch.exp(x[tile_m, tile_n].to(torch.float32) - row_top)
            out[tile_m, tile_n] = (e * inv).to(x.dtype)
    return out


softmax_kernel = helion.kernel(
    _softmax, backend="mlir", config=helion.Config(block_sizes=[64, 2])
)


def test_ragged_reciprocal_runs() -> None:
    """Regression: torch-mlir's reciprocal asserts its input is nonzero; the
    zero-padded rows of the partial last row tile (9 rows, tiles of 8) failed
    it and aborted the kernel."""
    torch.manual_seed(0)
    x = torch.randn(9, 16)
    expected = x / x.abs().sum(-1, keepdim=True)
    torch.testing.assert_close(reciprocal_rows_kernel(x), expected)


def test_ragged_softmax_runs() -> None:
    """Regression: as for the reciprocal, on a 33x64 input in tiles of 2 rows."""
    torch.manual_seed(0)
    x = torch.randn(33, 64)
    torch.testing.assert_close(softmax_kernel(x), torch.softmax(x, dim=-1))


def test_lowered_reciprocal_has_no_asserts() -> None:
    # A cf.assert lowers to a call to abort (its message is dropped).
    text = str(lower_mlir(reciprocal_rows_kernel, [torch.randn(9, 16)]))
    assert "@abort" not in text


# A cast of VNNI pairs between the reshapes of flattened transfers.
CAST_BETWEEN_RESHAPES = """
func.func @f(%src: memref<64xf32>, %dst: memref<64xbf16>) {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %read = vector.transfer_read %src[%c0], %pad {in_bounds = [true]}
      : memref<64xf32>, vector<32xf32>
  %pairs = vector.shape_cast %read : vector<32xf32> to vector<16x2xf32>
  %cast = arith.truncf %pairs : vector<16x2xf32> to vector<16x2xbf16>
  %flat = vector.shape_cast %cast : vector<16x2xbf16> to vector<32xbf16>
  vector.transfer_write %flat, %dst[%c0] {in_bounds = [true]}
      : vector<32xbf16>, memref<64xbf16>
  return
}
"""


def test_linearize_vector_ops_casts_whole_vectors() -> None:
    # Lowered 2-D, the cast would be unrolled into 16 casts of pairs.
    text = _apply(linearize_vector_ops, CAST_BETWEEN_RESHAPES)
    assert "arith.truncf %0 : vector<32xf32> to vector<32xbf16>" in text
    assert "vector.shape_cast" not in text


CONSTANT_OFFSET_READS = """
func.func @f(%a: memref<64x64xbf16>, %i: index)
    -> (vector<16x16xbf16>, vector<16x16xbf16>) {
  %pad = arith.constant 0.0 : bf16
  %i16 = affine.apply affine_map<(d0) -> (d0 + 16)>(%i)
  %0 = vector.transfer_read %a[%i, %i], %pad {in_bounds = [true, true]}
      : memref<64x64xbf16>, vector<16x16xbf16>
  %1 = vector.transfer_read %a[%i, %i16], %pad {in_bounds = [true, true]}
      : memref<64x64xbf16>, vector<16x16xbf16>
  return %0, %1 : vector<16x16xbf16>, vector<16x16xbf16>
}
"""


def _subviews(text: str) -> list[tuple[str, str]]:
    """The source and offsets of every ``memref.subview`` in ``text``."""
    return re.findall(r"memref\.subview (%\w+)\[([^\]]*)\]", text)


def test_amx_move_offsets_constant_offsets_share_subview() -> None:
    text = _apply(amx_move_offsets, CONSTANT_OFFSET_READS)
    assert _subviews(text) == [("%arg0", "%arg1, %arg1")]
    assert "vector.transfer_read %subview[%c0, %c16]" in text


# A K loop over a runtime-shape operand, at an offset of k + j + 16.
LOOP_OFFSET_READ = """
func.func @f(%a: memref<?x?xbf16>, %j: index, %n: index) -> vector<16x16xbf16> {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %pad = arith.constant 0.0 : bf16
  %init = arith.constant dense<0.0> : vector<16x16xbf16>
  %r = scf.for %k = %c0 to %n step %c16 iter_args(%acc = %init) -> vector<16x16xbf16> {
    %off = affine.apply affine_map<(d0)[s0] -> (d0 + s0 + 16)>(%k)[%j]
    %v = vector.transfer_read %a[%c0, %off], %pad {in_bounds = [true, true]}
        : memref<?x?xbf16>, vector<16x16xbf16>
    %s = arith.addf %acc, %v : vector<16x16xbf16>
    scf.yield %s : vector<16x16xbf16>
  }
  return %r : vector<16x16xbf16>
}
"""


def test_amx_move_offsets_splits_loop_offset() -> None:
    text = _apply(amx_move_offsets, LOOP_OFFSET_READ)
    # The K loop's induction variable is the offset of an inner subview, the
    # rest of the offset of an outer one; the constant stays in the read.
    assert _subviews(text) == [("%arg0", "%c0, %arg1"), ("%subview", "%c0, %arg3")]
    assert "vector.transfer_read %subview_2[%c0, %c16]" in text
    assert text.count("memref.dim") == 2


# Reads whose bounds are checked or masked: a subview would change their bounds.
UNSAFE_READS = """
func.func @f(%a: memref<?x?xf32>, %i: index, %m: vector<16xi1>)
    -> (vector<16xf32>, vector<16xf32>, vector<16xf32>) {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %0 = vector.transfer_read %a[%c0, %i], %pad : memref<?x?xf32>, vector<16xf32>
  %1 = vector.transfer_read %a[%c0, %i], %pad, %m {in_bounds = [true]}
      : memref<?x?xf32>, vector<16xf32>
  %2 = vector.mask %m {
    vector.transfer_read %a[%c0, %i], %pad {in_bounds = [true]}
        : memref<?x?xf32>, vector<16xf32>
  } : vector<16xi1> -> vector<16xf32>
  return %0, %1, %2 : vector<16xf32>, vector<16xf32>, vector<16xf32>
}
"""


def test_amx_move_offsets_keeps_bounded_reads() -> None:
    assert _subviews(_apply(amx_move_offsets, UNSAFE_READS)) == []


# A batch-reduce and a K loop reading at offsets of their bare induction variables.
TWO_REDUCTION_LOOPS_READ = """
func.func @f(%a: memref<16x64x64xbf16>, %m: index) -> vector<1x16x16xbf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %pad = arith.constant 0.0 : bf16
  %init = arith.constant dense<0.0> : vector<1x16x16xbf16>
  %r = scf.for %b = %c0 to %c16 step %c1 iter_args(%acc = %init) -> vector<1x16x16xbf16> {
    %r2 = scf.for %k = %c0 to %c64 step %c16 iter_args(%acc2 = %acc) -> vector<1x16x16xbf16> {
      %v = vector.transfer_read %a[%b, %m, %k], %pad {in_bounds = [true, true, true]}
          : memref<16x64x64xbf16>, vector<1x16x16xbf16>
      %s = arith.addf %acc2, %v : vector<1x16x16xbf16>
      scf.yield %s : vector<1x16x16xbf16>
    }
    scf.yield %r2 : vector<1x16x16xbf16>
  }
  return %r : vector<1x16x16xbf16>
}
"""


def test_amx_move_offsets_keeps_reduction_ivs_in_one_subview() -> None:
    # The AMX rewrite finds the induction variables of both reduction loops in
    # the offsets of the same subview.
    text = _apply(amx_move_offsets, TWO_REDUCTION_LOOPS_READ)
    assert _subviews(text) == [("%arg0", "%arg2, %arg1, %arg4")]


# A K loop around a loop over N tiles: the read is in the N loop.
OUTER_REDUCTION_LOOP_READ = """
func.func @f(%a: memref<64x128xbf16>, %j: index, %out: memref<64x128xbf16>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %pad = arith.constant 0.0 : bf16
  scf.for %k = %c0 to %c64 step %c16 {
    scf.for %n = %c0 to %c32 step %c16 {
      %off = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%k)[%j]
      %v = vector.transfer_read %a[%c0, %off], %pad {in_bounds = [true, true]}
          : memref<64x128xbf16>, vector<16x16xbf16>
      vector.transfer_write %v, %out[%c0, %n] {in_bounds = [true, true]}
          : vector<16x16xbf16>, memref<64x128xbf16>
    }
  }
  return
}
"""


def test_amx_move_offsets_splits_innermost_loop_only() -> None:
    # Only the innermost loop's induction variable is split out: the K offset
    # stays whole in a single subview.
    text = _apply(amx_move_offsets, OUTER_REDUCTION_LOOP_READ)
    assert _subviews(text) == [("%arg0", "0, %0")]
    assert "%0 = affine.apply #map(%arg3)[%arg1]" in text


# A 16x16 block of VNNI pairs transposed, as a pack of [N, K] into [K/2, N, 2].
PAIR_TRANSPOSE = """
func.func @f(%v: vector<16x16x2xbf16>) -> vector<16x16x2xbf16> {
  %t = vector.transpose %v, [1, 0, 2] : vector<16x16x2xbf16> to vector<16x16x2xbf16>
  return %t : vector<16x16x2xbf16>
}
"""


def test_lower_transposes_widens_kept_inner_dims() -> None:
    """Pairs kept whole are one i32 each: a 16x16 transpose of i32, lowered to
    the shuffle sequence, not per-element extracts."""
    text = _apply(lower_transposes, PAIR_TRANSPOSE)
    assert "vector.transpose" not in text
    assert "vector<16x16xi32>" in text or "vector<16xi32>" in text
    assert text.count("vector.bitcast") == 2
    assert "vector.shuffle" in text


# A 32x16 block of bf16 transposed (e.g. a transposed A tile).
NARROW_TRANSPOSE = """
func.func @f(%v: vector<32x16xbf16>) -> vector<16x32xbf16> {
  %t = vector.transpose %v, [1, 0] : vector<32x16xbf16> to vector<16x32xbf16>
  return %t : vector<16x32xbf16>
}
"""


def test_lower_transposes_pairs_narrow_elements() -> None:
    """Row pairs interleaved, then a 16x16 transpose of the i32 pairs: shuffles
    only."""
    text = _apply(lower_transposes, NARROW_TRANSPOSE)
    assert "vector.transpose" not in text
    assert "vector.bitcast" in text
    assert "vector.shuffle" in text
    assert ": bf16 from" not in text


# A [K, M] tile of bf16 packed into VNNI pairs [M, K/2, 2] (a transposed A).
PAIR_PACK_TRANSPOSE = """
func.func @f(%v: vector<16x2x32xbf16>) -> vector<32x16x2xbf16> {
  %t = vector.transpose %v, [2, 0, 1] : vector<16x2x32xbf16> to vector<32x16x2xbf16>
  return %t : vector<32x16x2xbf16>
}
"""


def test_lower_transposes_merges_adjacent_dims() -> None:
    """K/2 and the pair stay adjacent: a 32x32 transpose of bf16, lowered to
    shuffles, not per element."""
    text = _apply(lower_transposes, PAIR_PACK_TRANSPOSE)
    assert "vector.transpose" not in text
    assert "vector.shuffle" in text
    assert ": bf16 from" not in text


# A 16x16x2 block of a strided source: rows of 32 contiguous elements.
STRIDED_BLOCK_READ = """
func.func @f(%m: memref<128x1024x2xbf16, strided<[4096, 2, 1]>>) -> vector<16x16x2xbf16> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : bf16
  %r = vector.transfer_read %m[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]}
      : memref<128x1024x2xbf16, strided<[4096, 2, 1]>>, vector<16x16x2xbf16>
  return %r : vector<16x16x2xbf16>
}
"""


def test_unroll_transfers_reads_contiguous_rows() -> None:
    text = _apply(unroll_transfers, STRIDED_BLOCK_READ)
    reads = re.findall(r"vector\.transfer_read[^\n]*(vector<[^>]*>)", text)
    assert reads and set(reads) == {"vector<32xbf16>"} and len(reads) == 16
    assert "memref.alloca" not in text


ZERO_D_TRANSFERS = """
func.func @f(%m: memref<1x1xf32, strided<[?, ?], offset: ?>>) {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %read = vector.transfer_read %m[%c0, %c0], %pad : memref<1x1xf32, strided<[?, ?], offset: ?>>, vector<f32>
  vector.transfer_write %read, %m[%c0, %c0] : vector<f32>, memref<1x1xf32, strided<[?, ?], offset: ?>>
  return
}
"""


def test_legalize_0d_transfers() -> None:
    text = _apply(legalize_for_llvm, ZERO_D_TRANSFERS)
    assert "vector.transfer" not in text
    assert "memref.load" in text
    assert "memref.store" in text


# A local mask written whole and read back in pieces, as a mask with two
# consumers is after bufferization; {extra} adds another use of the buffer.
BOOL_BUFFER = """
func.func @f(%x: vector<64xf32>, %i: index, %b: i1) -> (vector<16xi1>, i1) {{
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %false = arith.constant false
  %zero = arith.constant 0.0 : f32
  %splat = vector.broadcast %zero : f32 to vector<64xf32>
  %buf = {alloc}() alignment = 64 : memref<64xi1>
  %mask = arith.cmpf oeq, %x, %splat : vector<64xf32>
  vector.transfer_write %mask, %buf[%c0] {{in_bounds = [true]}} : vector<64xi1>, memref<64xi1>
  memref.store %b, %buf[%i] : memref<64xi1>
  %part = vector.transfer_read %buf[%c16], %false {{in_bounds = [true]}} : memref<64xi1>, vector<16xi1>
  %one = memref.load %buf[%i] : memref<64xi1>
  {extra}
  return %part, %one : vector<16xi1>, i1
}}
"""


@pytest.mark.parametrize("alloc", ["memref.alloca", "memref.alloc"])
def test_local_bool_buffers_are_stored_as_bytes(alloc: str) -> None:
    extra = "memref.dealloc %buf : memref<64xi1>" if alloc == "memref.alloc" else ""
    text = _apply(legalize_for_llvm, BOOL_BUFFER.format(alloc=alloc, extra=extra))
    assert "xi1>" not in text.replace("vector<64xi1>", "").replace("vector<16xi1>", "")
    assert f"{alloc}() alignment = 64 : memref<64xi8>" in text
    # The transfers stay vectors (no per-element loads and stores).
    assert "vector<64xi8>, memref<64xi8>" in text
    assert "memref<64xi8>, vector<16xi8>" in text
    assert "arith.extui" in text and "arith.trunci" in text
    assert text.count("memref.store") == 1 and text.count("memref.load") == 1


@pytest.mark.parametrize(
    "extra",
    [
        # A view, a copy and a call keep the buffer's element type.
        "%v = memref.subview %buf[0] [16] [1] : memref<64xi1> to memref<16xi1, strided<[1]>>",
        "memref.copy %buf, %buf : memref<64xi1> to memref<64xi1>",
        "func.call @g(%buf) : (memref<64xi1>) -> ()",
    ],
)
def test_bool_buffers_with_other_uses_are_scalarized(extra: str) -> None:
    source = BOOL_BUFFER.format(alloc="memref.alloca", extra=extra)
    source += "func.func private @g(memref<64xi1>)\n"
    text = _apply(legalize_for_llvm, source)
    assert "memref<64xi8>" not in text
    assert "vector.transfer" not in text
    assert text.count("memref.store") == 65 and text.count("memref.load") == 17


SCALAR_BOOL_BUFFER = """
func.func @f(%v: vector<i1>) -> i1 {
  %buf = memref.alloca() alignment = 64 : memref<i1>
  vector.transfer_write %v, %buf[] : vector<i1>, memref<i1>
  %r = memref.load %buf[] : memref<i1>
  return %r : i1
}
"""


def test_bool_buffers_of_scalar_accesses_stay_i1() -> None:
    text = _apply(legalize_for_llvm, SCALAR_BOOL_BUFFER)
    assert "memref<i1>" in text
    assert "i8" not in text
    assert "vector.transfer" not in text


CONTRACTION = """
func.func @f(%lhs: vector<{lhs}>, %rhs: vector<{rhs}>, %acc: {acc}) -> {acc} {{
  %r = vector.contract {{
    indexing_maps = [affine_map<(d0, d1) -> ({on_lhs})>,
                     affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ({on_acc})>],
    iterator_types = ["reduction", "{last}"], kind = #vector.kind<{kind}>
  }} %lhs, %rhs, %acc : vector<{lhs}>, vector<{rhs}> into {acc}
  return %r : {acc}
}}
"""


@pytest.mark.parametrize(
    ("rows", "element", "ops"),
    [
        (1, "f32", ["vector.fma"]),
        (3, "f32", ["vector.fma"]),
        (3, "i32", ["arith.muli", "arith.addi"]),
    ],
)
def test_rows_of_products_are_added_up_row_by_row(
    rows: int, element: str, ops: list[str]
) -> None:
    factor = f"{rows}x16x{element}"
    text = _apply(
        legalize_for_llvm,
        CONTRACTION.format(
            lhs=factor,
            rhs=factor,
            acc=f"vector<16x{element}>",
            on_lhs="d0, d1",
            on_acc="d1",
            last="parallel",
            kind="add",
        ),
    )
    assert "vector.contract" not in text
    assert [text.count(op) for op in ops] == [rows] * len(ops)


@pytest.mark.parametrize(
    ("lhs", "on_lhs", "kind"),
    [
        ("3x16xf32", "d0, d1", "maximumf"),
        ("16x3xf32", "d1, d0", "add"),
        ("3xf32", "d0", "add"),
    ],
)
def test_other_contractions_are_left_alone(lhs: str, on_lhs: str, kind: str) -> None:
    text = _apply(
        legalize_for_llvm,
        CONTRACTION.format(
            lhs=lhs,
            rhs="3x16xf32",
            acc="vector<16xf32>",
            on_lhs=on_lhs,
            on_acc="d1",
            last="parallel",
            kind=kind,
        ),
    )
    assert "vector.contract" in text


def test_full_sum_of_products_is_left_alone() -> None:
    text = _apply(
        legalize_for_llvm,
        CONTRACTION.format(
            lhs="3x16xf32",
            rhs="3x16xf32",
            acc="f32",
            on_lhs="d0, d1",
            on_acc="",
            last="reduction",
            kind="add",
        ),
    )
    assert "vector.contract" in text


ALLOCA_IN_LOOP = """
func.func @f(%n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %buffer = memref.alloca() : memref<f32>
    %value = memref.load %buffer[] : memref<f32>
    memref.store %value, %buffer[] : memref<f32>
  }
  return
}
"""


def test_hoist_allocas_out_of_loops() -> None:
    text = _apply(hoist_allocas, ALLOCA_IN_LOOP)
    assert text.index("memref.alloca") < text.index("scf.for")


REGISTER_TILE_TEMPORARY = """
func.func @f(%x: tensor<4x32xf32>) -> tensor<4x32xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %cst = arith.constant 0.0 : f32
  %whole = tensor.empty() : tensor<4x32xf32>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%out = %x) -> (tensor<4x32xf32>) {
    %slice = tensor.extract_slice %whole[%i, 0] [1, 32] [1, 1] : tensor<4x32xf32> to tensor<1x32xf32>
    %zero = linalg.fill ins(%cst : f32) outs(%slice : tensor<1x32xf32>) -> tensor<1x32xf32>
    %next = tensor.insert_slice %zero into %out[%i, 0] [1, 32] [1, 1] : tensor<1x32xf32> into tensor<4x32xf32>
    scf.yield %next : tensor<4x32xf32>
  }
  return %r : tensor<4x32xf32>
}
"""


def test_fold_empty_slices_sizes_temporaries_per_register_tile() -> None:
    text = _apply(fold_empty_slices, REGISTER_TILE_TEMPORARY)
    assert "tensor.empty() : tensor<1x32xf32>" in text
    assert "tensor.empty() : tensor<4x32xf32>" not in text


# A register tile of a partial tile's padded operand, as tiling fuses the pad: a
# guard for an empty source slice, else a pad of the slice.
GUARDED_PADDED_OPERAND = """
func.func @f(%a: tensor<?x64xf32>, %b: tensor<64x32xf32>, %c: tensor<32x32xf32>,
             %n: index) -> tensor<32x32xf32> {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %empty = arith.cmpi eq, %n, %c0 : index
  %high = affine.apply affine_map<()[s0] -> (32 - s0)>()[%n]
  %lhs = scf.if %empty -> (tensor<32x64xf32>) {
    %g = tensor.generate {
    ^bb0(%i: index, %j: index):
      tensor.yield %zero : f32
    } : tensor<32x64xf32>
    scf.yield %g : tensor<32x64xf32>
  } else {
    %s = tensor.extract_slice %a[0, 0] [%n, 64] [1, 1] : tensor<?x64xf32> to tensor<?x64xf32>
    %p = tensor.pad %s low[0, 0] high[%high, 0] {
    ^bb0(%i: index, %j: index):
      tensor.yield %zero : f32
    } : tensor<?x64xf32> to tensor<32x64xf32>
    scf.yield %p : tensor<32x64xf32>
  }
  %r = linalg.matmul ins(%lhs, %b : tensor<32x64xf32>, tensor<64x32xf32>)
                     outs(%c : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %r : tensor<32x32xf32>
}
"""


def test_version_padded_operands() -> None:
    """The contraction is sunk into the guard and branched on the pad padding
    nothing: all padding, the source in place, or the padded source."""
    text = _apply(version_padded_operands, GUARDED_PADDED_OPERAND)
    assert text.count("linalg.matmul") == 3
    assert text.count("scf.if") == 2
    assert text.count("tensor.pad") == 1
    assert "tensor.cast" in text or "[32, 64] [1, 1]" in text


def test_materialize_versioned_operand_pad_by_rows() -> None:
    """Only the padded version copies its operand, row by row into a register
    tile buffer, filling the rows past the source."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(GUARDED_PADDED_OPERAND)
        for make_schedule in (version_padded_operands, materialize_operand_pads):
            schedule = make_schedule()
            schedule.body.operations[0].apply(module.operation)
            module.operation.verify()
        text = str(module)
    assert "tensor.pad" not in text
    assert "tensor.generate" not in text
    assert "linalg.copy" in text
    assert "linalg.fill" in text
    assert text.count("linalg.matmul") == 3


# A K-tail register tile: rows padded at runtime, columns statically, read
# through reshapes (e.g. into VNNI pairs and back).
GUARDED_TAIL_OPERAND = """
func.func @f(%a: tensor<?x16xf32>, %b: tensor<64x32xf32>, %c: tensor<32x32xf32>,
             %n: index) -> tensor<32x32xf32> {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %empty = arith.cmpi eq, %n, %c0 : index
  %high = affine.apply affine_map<()[s0] -> (32 - s0)>()[%n]
  %lhs = scf.if %empty -> (tensor<32x64xf32>) {
    %g = tensor.generate {
    ^bb0(%i: index, %j: index):
      tensor.yield %zero : f32
    } : tensor<32x64xf32>
    scf.yield %g : tensor<32x64xf32>
  } else {
    %s = tensor.extract_slice %a[0, 0] [%n, 16] [1, 1] : tensor<?x16xf32> to tensor<?x16xf32>
    %p = tensor.pad %s low[0, 0] high[%high, 48] {
    ^bb0(%i: index, %j: index):
      tensor.yield %zero : f32
    } : tensor<?x16xf32> to tensor<32x64xf32>
    scf.yield %p : tensor<32x64xf32>
  }
  %pairs = tensor.expand_shape %lhs [[0], [1, 2]] output_shape [32, 32, 2]
      : tensor<32x64xf32> into tensor<32x32x2xf32>
  %rows = tensor.collapse_shape %pairs [[0], [1, 2]]
      : tensor<32x32x2xf32> into tensor<32x64xf32>
  %r = linalg.matmul ins(%rows, %b : tensor<32x64xf32>, tensor<64x32xf32>)
                     outs(%c : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %r : tensor<32x32xf32>
}
"""


def test_version_padded_operands_sinks_reshaped_static_pad() -> None:
    """A statically padded operand is never read in place, but its guard is
    sunk so the pad, read through the reshapes, is materialized by rows."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(GUARDED_TAIL_OPERAND)
        for make_schedule in (version_padded_operands, materialize_operand_pads):
            schedule = make_schedule()
            schedule.body.operations[0].apply(module.operation)
            module.operation.verify()
        text = str(module)
    assert text.count("linalg.matmul") == 2
    assert "tensor.cast" not in text
    padded = re.findall(
        r"tensor\.pad[\s\S]*?\} : tensor<[^>]*> to (tensor<[^>]*>)", text
    )
    assert padded and set(padded) == {"tensor<64xf32>"}


# Register tiles along N reading the same A tile in place, from rows of
# ``{cols}`` bf16 elements.
_ROW_TILE_OPERAND = """
func.func @f(%a: tensor<64x{cols}xbf16>, %b: tensor<32x128xbf16>,
             %c: tensor<32x128xf32>, %m: index) -> tensor<32x128xf32> {{
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c128 = arith.constant 128 : index
  %r = scf.for %j = %c0 to %c128 step %c32 iter_args(%acc = %c) -> (tensor<32x128xf32>) {{
    %row = affine.apply affine_map<()[s0] -> (s0 * 32)>()[%m]
    %s = tensor.extract_slice %a[%row, 0] [32, 32] [1, 1]
        : tensor<64x{cols}xbf16> to tensor<32x32xbf16>
    %bs = tensor.extract_slice %b[0, %j] [32, 32] [1, 1]
        : tensor<32x128xbf16> to tensor<32x32xbf16>
    %cs = tensor.extract_slice %acc[0, %j] [32, 32] [1, 1]
        : tensor<32x128xf32> to tensor<32x32xf32>
    %mm = linalg.matmul ins(%s, %bs : tensor<32x32xbf16>, tensor<32x32xbf16>)
                        outs(%cs : tensor<32x32xf32>) -> tensor<32x32xf32>
    %next = tensor.insert_slice %mm into %acc[0, %j] [32, 32] [1, 1]
        : tensor<32x32xf32> into tensor<32x128xf32>
    scf.yield %next : tensor<32x128xf32>
  }}
  return %r : tensor<32x128xf32>
}}
"""


def test_align_operand_rows_copies_misaligned_rows_once() -> None:
    """Rows of 36 bf16 (72 bytes) are copied into an aligned buffer, before
    the loop over N tiles: once per A tile."""
    text = _apply(align_operand_rows, _ROW_TILE_OPERAND.format(cols=36))
    assert "linalg.copy" in text
    assert text.index("-> (tensor<32x32xbf16>)") < text.index("-> (tensor<32x128xf32>)")


def test_align_operand_rows_reads_aligned_rows_in_place() -> None:
    text = _apply(align_operand_rows, _ROW_TILE_OPERAND.format(cols=64))
    assert "linalg.copy" not in text
    # Hoisted all the same: the A tile does not vary along N.
    assert text.index("tensor.extract_slice %arg0") < text.index("scf.for")


# GUARDED_PADDED_OPERAND of a source with misaligned rows (36 bf16).
GUARDED_MISALIGNED_OPERAND = """
func.func @f(%a: tensor<64x36xbf16>, %b: tensor<32x32xbf16>, %c: tensor<32x32xf32>,
             %n: index) -> tensor<32x32xf32> {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : bf16
  %empty = arith.cmpi eq, %n, %c0 : index
  %high = affine.apply affine_map<()[s0] -> (32 - s0)>()[%n]
  %lhs = scf.if %empty -> (tensor<32x32xbf16>) {
    %g = tensor.generate {
    ^bb0(%i: index, %j: index):
      tensor.yield %zero : bf16
    } : tensor<32x32xbf16>
    scf.yield %g : tensor<32x32xbf16>
  } else {
    %s = tensor.extract_slice %a[0, 0] [%n, 32] [1, 1] : tensor<64x36xbf16> to tensor<?x32xbf16>
    %p = tensor.pad %s low[0, 0] high[%high, 0] {
    ^bb0(%i: index, %j: index):
      tensor.yield %zero : bf16
    } : tensor<?x32xbf16> to tensor<32x32xbf16>
    scf.yield %p : tensor<32x32xbf16>
  }
  %r = linalg.matmul ins(%lhs, %b : tensor<32x32xbf16>, tensor<32x32xbf16>)
                     outs(%c : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %r : tensor<32x32xf32>
}
"""


def test_misaligned_padded_operand_is_copied_unversioned() -> None:
    """Misaligned rows are never read in place: no version, and the guard of
    the empty slice folds into the row copy (which fills every row)."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(GUARDED_MISALIGNED_OPERAND)
        for make_schedule in (version_padded_operands, materialize_operand_pads):
            schedule = make_schedule()
            schedule.body.operations[0].apply(module.operation)
            module.operation.verify()
        text = str(module)
    assert text.count("linalg.matmul") == 1
    assert "tensor.generate" not in text
    assert "tensor.pad" not in text
    assert "tensor.cast" not in text
    assert "linalg.copy" in text


_TILE_A = "!x86.amx.tile<16x32xbf16>"
_TILE_C = "!x86.amx.tile<16x16xf32>"


def _amx_block(body: str, accumulators: int = 4) -> str:
    """A K loop of AMX dot-products on 32x64 operands ``%a``/``%b``."""
    accs = ", ".join(f"%x{i} = %zero" for i in range(accumulators))
    types = ", ".join([_TILE_C] * accumulators)
    return f"""
func.func @f(%a: memref<32x64xbf16>, %b: memref<32x128xbf16>, %c: memref<16x16xf32>, %n: index) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c96 = arith.constant 96 : index
  %zero = x86.amx.tile_zero : {_TILE_C}
  %r:{accumulators} = scf.for %i = %c0 to %n step %c1 iter_args({accs}) -> ({types}) {{
{body}
  }}
  x86.amx.tile_store %c[%c0, %c0], %r#0 : memref<16x16xf32>, {_TILE_C}
  return
}}
"""


def _load(name: str, buffer: str, row: str, col: str) -> str:
    shape = "32x64" if buffer == "a" else "32x128"
    return (
        f"    %{name} = x86.amx.tile_load %{buffer}[%{row}, %{col}] : "
        f"memref<{shape}xbf16> into {_TILE_A}"
    )


def _dot(name: str, lhs: str, rhs: str, acc: str) -> str:
    return (
        f"    %{name} = x86.amx.tile_mulf %{lhs}, %{rhs}, %{acc} : "
        f"{_TILE_A}, {_TILE_A}, {_TILE_C}"
    )


_AMX_2X2_BODY = "\n".join(
    [
        _load("a0", "a", "c0", "c0"),
        _load("b0", "b", "c0", "c0"),
        _load("b1", "b", "c0", "c32"),
        _load("a1", "a", "c16", "c0"),
        _dot("d0", "a0", "b0", "x0"),
        _dot("d1", "a0", "b1", "x1"),
        _dot("d2", "a1", "b0", "x2"),
        _dot("d3", "a1", "b1", "x3"),
        f"    scf.yield %d0, %d1, %d2, %d3 : {', '.join([_TILE_C] * 4)}",
    ]
)


def _amx_order(text: str) -> list[str]:
    """The AMX loads (``L``) and dot-products (``D``) of the K loop, in order."""
    body = text[text.index("scf.for") : text.index("scf.yield")]
    return [
        "L" if "tile_load" in line else "D"
        for line in body.splitlines()
        if "tile_load" in line or "tile_mulf" in line
    ]


def test_schedule_amx_loads_interleaves() -> None:
    text = _apply(schedule_amx_loads, _amx_block(_AMX_2X2_BODY))
    # oneDNN's order: A0, B0, B1, dot, A1, dot, dot, dot.
    assert _amx_order(text) == ["L", "L", "L", "D", "L", "D", "D", "D"]


def test_schedule_amx_loads_keeps_blocks_writing_memory() -> None:
    body = _AMX_2X2_BODY.replace(
        _dot("d1", "a0", "b1", "x1"),
        f"    x86.amx.tile_store %c[%c0, %c0], %d0 : memref<16x16xf32>, {_TILE_C}\n"
        + _dot("d1", "a0", "b1", "x1"),
    )
    text = _apply(schedule_amx_loads, _amx_block(body))
    assert _amx_order(text) == ["L", "L", "L", "L", "D", "D", "D", "D"]


def test_schedule_amx_loads_keeps_tile_register_limit() -> None:
    # 1x5 blocking: 5 accumulators, all 6 operand tiles loaded ahead would need 11.
    loads = [_load("a0", "a", "c0", "c0")] + [
        _load(f"b{j}", "b", f"c{16 * (j % 2)}", col)
        for j, col in enumerate(["c0", "c32", "c64", "c96", "c0"])
    ]
    dots = [_dot(f"d{j}", "a0", f"b{j}", f"x{j}") for j in range(5)]
    interleaved = [loads[0], loads[1], dots[0]]
    for j in range(1, 5):
        interleaved += [loads[j + 1], dots[j]]
    body = "\n".join(
        [
            *interleaved,
            f"    scf.yield {', '.join(f'%d{j}' for j in range(5))} : {', '.join([_TILE_C] * 5)}",
        ]
    )
    text = _apply(lambda: schedule_amx_loads(distance=5), _amx_block(body, 5))
    assert _amx_order(text) == ["L", "L", "D", "L", "D", "L", "D", "L", "D", "L", "D"]


# A contraction generic, as elementwise fusion leaves it: $A, $B, $C are the
# element types of the inputs and the init, $BODY computes %r from %x, %y and
# %acc (the block arguments).
_CONTRACTION = """
#a = affine_map<(m, n, k) -> (m, k)>
#b = affine_map<(m, n, k) -> (k, n)>
#c = affine_map<(m, n, k) -> (m, n)>
func.func @f(%a: tensor<$Mx8x$A>, %b: tensor<8x16x$B>, %c: tensor<$Mx16x$C>)
    -> tensor<$Mx16x$C> {
  %0 = linalg.generic {indexing_maps = [#a, #b, #c],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : tensor<$Mx8x$A>, tensor<8x16x$B>) outs(%c : tensor<$Mx16x$C>) {
  ^bb0(%x: $A, %y: $B, %acc: $C):
$BODY
    linalg.yield %r : $C
  } -> tensor<$Mx16x$C>
  return %0 : tensor<$Mx16x$C>
}
"""


def _contraction(body: str, a: str = "f32", b: str = "f32", c: str = "f32") -> str:
    return (
        _CONTRACTION.replace("$BODY", body)
        .replace("$M", "4")
        .replace("$A", a)
        .replace("$B", b)
        .replace("$C", c)
    )


def _split_and_raise(source: str) -> tuple[str, str]:
    """``source`` after ``split_contraction_operands``, and then raised to
    named contractions as ``linalg_contract_fold_unit_dims`` does."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = split_contraction_operands()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        split = str(module)
        passmanager.PassManager.parse(
            "builtin.module(func.func(linalg-morph-ops{generic-to-category}))"
        ).run(module.operation)
        return split, str(module)


def _contract_inputs(text: str) -> str:
    """The input types of the one ``linalg.contract`` in ``text``."""
    (line,) = [line for line in text.splitlines() if "linalg.contract" in line]
    return line[line.index("ins(") : line.index(") outs(")].split(" : ")[1]


def test_split_contraction_operands_exp() -> None:
    body = """    %e = math.exp %x : f32
    %m = arith.mulf %e, %y : f32
    %r = arith.addf %acc, %m : f32"""
    split, raised = _split_and_raise(_contraction(body))
    # exp over A's 4x8 elements, then the contraction of its result.
    assert split.count("math.exp") == 1
    assert "outs(%0 : tensor<4x8xf32>)" in split
    assert "linalg.elementwise <exp> ins(%arg0 : tensor<4x8xf32>)" in raised
    assert _contract_inputs(raised) == "tensor<4x8xf32>, tensor<8x16xf32>"


def test_split_contraction_operands_keeps_trailing_cast() -> None:
    # The bf16 rounding of A (a fused `.to(bf16)`): split, A is a bf16 tensor.
    body = """    %t = arith.truncf %x : f32 to bf16
    %e = arith.extf %t : bf16 to f32
    %ye = arith.extf %y : bf16 to f32
    %m = arith.mulf %e, %ye : f32
    %r = arith.addf %acc, %m : f32"""
    split, raised = _split_and_raise(_contraction(body, b="bf16"))
    assert "arith.truncf %in : f32 to bf16" in split
    assert split.count("arith.extf") == 2
    assert _contract_inputs(raised) == "tensor<4x8xbf16>, tensor<8x16xbf16>"


def test_split_contraction_operands_splits_casts_of_mixed_inputs() -> None:
    # bf16 A widened, f32 B: the vectorizer casts no float inputs of a
    # linalg.contract, so A is widened in an elementwise op of its own.
    body = """    %e = arith.extf %x : bf16 to f32
    %m = arith.mulf %e, %y : f32
    %r = arith.addf %acc, %m : f32"""
    split, raised = _split_and_raise(_contraction(body, a="bf16"))
    assert "outs(%0 : tensor<4x8xf32>)" in split
    assert _contract_inputs(raised) == "tensor<4x8xf32>, tensor<8x16xf32>"


def test_split_contraction_operands_runtime_shape() -> None:
    body = """    %e = math.exp %y : f32
    %m = arith.mulf %x, %e : f32
    %r = arith.addf %m, %acc : f32"""
    source = _contraction(body).replace("tensor<4x", "tensor<?x")
    split, raised = _split_and_raise(source)
    # Only B is split: its shape is static.
    assert "tensor.dim" not in split and "outs(%0 : tensor<8x16xf32>)" in split
    source = source.replace("%e = math.exp %y", "%e = math.exp %x")
    source = source.replace("arith.mulf %x, %e", "arith.mulf %e, %y")
    split, raised = _split_and_raise(source)
    assert "tensor.dim %arg0, %c0" in split
    assert "tensor.empty(%dim) : tensor<?x8xf32>" in split
    assert _contract_inputs(raised) == "tensor<?x8xf32>, tensor<8x16xf32>"


def test_split_contraction_operands_moves_signs_of_the_product() -> None:
    # -(a * b) = (-a) * b, below a cast; |a * b| = |a| * |b|.
    body = """    %xe = arith.extf %x : bf16 to f32
    %ye = arith.extf %y : bf16 to f32
    %m = arith.mulf %xe, %ye : f32
    %n = arith.negf %m : f32
    %r = arith.addf %acc, %n : f32"""
    split, raised = _split_and_raise(_contraction(body, a="bf16", b="bf16"))
    assert split.count("arith.negf %in : bf16") == split.count("arith.negf") == 1
    assert _contract_inputs(raised) == "tensor<4x8xbf16>, tensor<8x16xbf16>"
    split, raised = _split_and_raise(
        _contraction(body.replace("arith.negf", "math.absf"), a="bf16", b="bf16")
    )
    assert split.count("math.absf %in : bf16") == split.count("math.absf") == 2
    assert _contract_inputs(raised) == "tensor<4x8xbf16>, tensor<8x16xbf16>"


_PRODUCT = "    %m = arith.mulf %x, %y : f32\n"
_UNARY_BODIES = {
    "product": "%n = math.exp %m : f32\n %r = arith.addf %acc, %n : f32",
    "product_after_sign": """%s = arith.negf %m : f32
    %n = math.exp %s : f32
    %r = arith.addf %n, %acc : f32""",
    "product_before_sign": """%s = math.exp %m : f32
    %n = arith.negf %s : f32
    %r = arith.addf %n, %acc : f32""",
    "accumulator": "%n = math.absf %acc : f32\n %r = arith.addf %n, %m : f32",
    "result": "%n = arith.addf %acc, %m : f32\n %r = arith.negf %n : f32",
}


@pytest.mark.parametrize("shape", ["static", "runtime", "unit_dims"])
@pytest.mark.parametrize("case", _UNARY_BODIES)
def test_split_contraction_operands_splits_the_product(case: str, shape: str) -> None:
    source = _contraction(_PRODUCT + _UNARY_BODIES[case])
    if shape == "runtime":
        source = source.replace("tensor<4x", "tensor<?x")
    elif shape == "unit_dims":
        source = source.replace("-> (m, k)>", "-> (m, 0, k)>")
        source = source.replace("tensor<4x8x", "tensor<4x1x8x")
    split, raised = _split_and_raise(source)
    ops = ["math.exp", "math.absf", "arith.negf"]
    for op in ops:
        assert raised.count(op) + raised.count(f"<{op[5:]}>") == source.count(op)
    assert "linalg.contract" not in raised and "linalg.matmul" not in raised
    size = "?" if shape == "runtime" else "4"
    assert f"tensor<{size}x16x8xf32>" in split


def test_split_contraction_operands_of_operands_with_unit_dims() -> None:
    # As x[:, None, :].exp() * y[None, :, :]: projected permutations once the raising's
    # schedule has folded the unit dims.
    source = _contraction(_EXP_A + _MUL_ADD.replace("%x, %y", "%e, %y"))
    source = source.replace("-> (m, k)>", "-> (m, 0, k)>")
    source = source.replace("tensor<4x8x", "tensor<4x1x8x")
    split, _ = _split_and_raise(source)
    assert "outs(%0 : tensor<4x1x8xf32>)" in split


_ROWS_TIMES_VECTOR = """
func.func @f(%x: tensor<4x16xf32>, %c: tensor<16xf32>, %init: tensor<16xf32>)
    -> tensor<16xf32> {
  %0 = linalg.generic {
      indexing_maps = [affine_map<(k, n) -> (k, n)>, affine_map<(k, n) -> (n)>,
                       affine_map<(k, n) -> (n)>],
      iterator_types = ["reduction", "parallel"]}
      ins(%x, %c : tensor<4x16xf32>, tensor<16xf32>) outs(%init : tensor<16xf32>) {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %m = arith.mulf %a, %b : f32
    %r = arith.addf %acc, %m : f32
    linalg.yield %r : f32
  } -> tensor<16xf32>
  return %0 : tensor<16xf32>
}
"""


def test_split_contraction_operands_of_a_dim_of_one_operand() -> None:
    # (x * c[None, :]).sum(0): as a linalg.contract it doesn't verify.
    split, raised = _split_and_raise(_ROWS_TIMES_VECTOR)
    assert "outs(%0 : tensor<4x16xf32>)" in split
    assert "linalg.contract" not in raised
    # Of one row, the loop is folded and nothing is reduced.
    source = _ROWS_TIMES_VECTOR.replace("4x16", "1x16")
    _, after = _apply_bare(split_contraction_operands_op, source)
    assert after.count("linalg.generic") == 1


def test_split_contraction_operands_scaled_operand() -> None:
    # A binary op of an operand and a constant of the body: split with the constant.
    body = """    %cst = arith.constant 2.0 : f32
    %e = arith.mulf %x, %cst : f32
    %m = arith.mulf %e, %y : f32
    %r = arith.addf %acc, %m : f32"""
    split, raised = _split_and_raise(_contraction(body))
    assert (
        "outs(%0 : tensor<4x8xf32>)" in split and split.count("arith.constant 2.0") == 1
    )
    assert _contract_inputs(raised) == "tensor<4x8xf32>, tensor<8x16xf32>"


def test_split_contraction_operands_operand_graph() -> None:
    # An fp8 (e4m3) decode of B as fused into the contraction: bit operations that read
    # the byte twice, a bitcast and a scale by a constant from outside the body.
    source = _contraction(
        """    %w = arith.extui %y : i8 to i32
    %lo = arith.andi %w, %c127 : i32
    %ls = arith.shli %lo, %c20 : i32
    %hi = arith.andi %w, %c128 : i32
    %hs = arith.shli %hi, %c24 : i32
    %o = arith.ori %hs, %ls : i32
    %f = arith.bitcast %o : i32 to f32
    %e = arith.mulf %f, %scale : f32
    %m = arith.mulf %x, %e : f32
    %r = arith.addf %acc, %m : f32""",
        b="i8",
    ).replace(
        "  %0 = linalg.generic",
        """  %c127 = arith.constant 127 : i32
  %c20 = arith.constant 20 : i32
  %c128 = arith.constant 128 : i32
  %c24 = arith.constant 24 : i32
  %scale = arith.constant 1.329228e+36 : f32
  %0 = linalg.generic""",
    )
    split, raised = _split_and_raise(source)
    # The decode over B's 8x16 elements, then an f32 x f32 contraction.
    assert "outs(%0 : tensor<8x16xf32>)" in split and split.count("arith.ori") == 1
    assert _contract_inputs(raised) == "tensor<4x8xf32>, tensor<8x16xf32>"


def test_split_contraction_operands_shared_constant() -> None:
    # Both operands scaled by one body constant (as CSE leaves it): each split
    # generic gets its own copy.
    body = """    %cst = arith.constant 2.0 : f32
    %e = arith.mulf %x, %cst : f32
    %f = arith.mulf %y, %cst : f32
    %m = arith.mulf %e, %f : f32
    %r = arith.addf %acc, %m : f32"""
    split, raised = _split_and_raise(_contraction(body))
    assert split.count("linalg.generic") == 3
    assert split.count("arith.constant 2.0") == 2
    assert _contract_inputs(raised) == "tensor<4x8xf32>, tensor<8x16xf32>"


def _fp8_decode(byte: str, out: str) -> str:
    """An fp8 (e4m3) decode of ``byte`` into ``out`` with the body constants below."""
    return f"""    %{out}w = arith.extui %{byte} : i8 to i32
    %{out}lo = arith.andi %{out}w, %c127 : i32
    %{out}ls = arith.shli %{out}lo, %c20 : i32
    %{out}hi = arith.andi %{out}w, %c128 : i32
    %{out}hs = arith.shli %{out}hi, %c24 : i32
    %{out}o = arith.ori %{out}hs, %{out}ls : i32
    %{out}f = arith.bitcast %{out}o : i32 to f32
    %{out} = arith.mulf %{out}f, %scale : f32
"""


def test_split_contraction_operands_fp8_times_fp8() -> None:
    # Both operands fp8, decoded in the body with the same (CSE'd) body constants:
    # both decodes split, then an f32 x f32 contraction.
    body = (
        """    %c127 = arith.constant 127 : i32
    %c20 = arith.constant 20 : i32
    %c128 = arith.constant 128 : i32
    %c24 = arith.constant 24 : i32
    %scale = arith.constant 1.329228e+36 : f32
"""
        + _fp8_decode("x", "da")
        + _fp8_decode("y", "db")
        + """    %m = arith.mulf %da, %db : f32
    %r = arith.addf %acc, %m : f32"""
    )
    split, raised = _split_and_raise(_contraction(body, a="i8", b="i8"))
    assert split.count("linalg.generic") == 3 and split.count("arith.ori") == 2
    assert _contract_inputs(raised) == "tensor<4x8xf32>, tensor<8x16xf32>"


def test_split_contraction_operands_keeps_integer_products_whole() -> None:
    # |a * b| isn't |a| * |b| if a * b wraps.
    body = """    %m = arith.muli %x, %y : i32
    %n = math.absi %m : i32
    %r = arith.addi %acc, %n : i32"""
    split, raised = _split_and_raise(_contraction(body, a="i32", b="i32", c="i32"))
    assert split.count("math.absi") == 1 and "tensor<4x16x8xi32>" in split
    assert "linalg.contract" not in raised


_MUL_ADD = """    %m = arith.mulf %x, %y : f32
    %r = arith.addf %acc, %m : f32"""
_CAST_BODIES = {
    "rounded_product": _PRODUCT
    + """    %t = arith.truncf %m : f32 to bf16
    %e = arith.extf %t : bf16 to f32
    %r = arith.addf %acc, %e : f32""",
    "negated_rounded_product": _PRODUCT
    + """    %n = arith.negf %m : f32
    %t = arith.truncf %n : f32 to bf16
    %e = arith.extf %t : bf16 to f32
    %r = arith.addf %acc, %e : f32""",
    "truncated_product": _PRODUCT
    + """    %t = arith.fptosi %m : f32 to i32
    %e = arith.sitofp %t : i32 to f32
    %r = arith.addf %acc, %e : f32""",
    "rounded_accumulator": _PRODUCT
    + """    %t = arith.truncf %acc : f32 to bf16
    %e = arith.extf %t : bf16 to f32
    %r = arith.addf %e, %m : f32""",
    "rounded_result": _PRODUCT
    + """    %s = arith.addf %acc, %m : f32
    %t = arith.truncf %s : f32 to bf16
    %r = arith.extf %t : bf16 to f32""",
}


@pytest.mark.parametrize("case", _CAST_BODIES)
def test_contractions_with_casts_of_the_product_are_not_raised(case: str) -> None:
    """What ``split_contraction_operands`` relies on to leave them alone."""
    split, raised = _split_and_raise(_contraction(_CAST_BODIES[case]))
    assert "linalg.contract" not in raised
    for op in ("truncf", "fptosi", "negf"):
        assert raised.count(op) == split.count(op) == _CAST_BODIES[case].count(op)


_EXP_A = "    %e = math.exp %x : f32\n"
_SPLIT_UNCHANGED = {
    # Nothing to split: what linalg.contract computes.
    "plain": _contraction(_MUL_ADD),
    "widened_bf16": _contraction(
        """    %xe = arith.extf %x : bf16 to f32
    %ye = arith.extf %y : bf16 to f32
    %m = arith.mulf %xe, %ye : f32
    %r = arith.addf %acc, %m : f32""",
        a="bf16",
        b="bf16",
    ),
    "widened_i8": _contraction(
        """    %xe = arith.extsi %x : i8 to i32
    %ye = arith.extsi %y : i8 to i32
    %m = arith.muli %xe, %ye : i32
    %r = arith.addi %acc, %m : i32""",
        a="i8",
        b="i8",
        c="i32",
    ),
    # Without a reduction.
    "elementwise": _contraction(
        _PRODUCT + "    %n = math.exp %m : f32\n    %r = arith.addf %acc, %n : f32"
    )
    .replace('"reduction"', '"parallel"')
    .replace("affine_map<(m, n, k) -> (m, n)>", "affine_map<(m, n, k) -> (m, n, k)>")
    .replace("tensor<4x16xf32>", "tensor<4x16x8xf32>"),
    # Casts on the product, the accumulator or the result: never raised, see
    # test_contractions_with_casts_of_the_product_are_not_raised.
    **{name: _contraction(body) for name, body in _CAST_BODIES.items()},
    # A chain op with another use.
    "shared_chain_op": _contraction(
        _EXP_A
        + """    %m = arith.mulf %e, %y : f32
    %s = arith.addf %acc, %m : f32
    %r = arith.addf %s, %e : f32"""
    ),
    # Not a contraction of mul+add.
    "max_plus": _contraction(
        _EXP_A
        + """    %m = arith.addf %e, %y : f32
    %r = arith.maximumf %acc, %m : f32"""
    ),
    "square": _contraction(
        """    %e = math.exp %x : f32
    %m = arith.mulf %e, %e : f32
    %r = arith.addf %acc, %m : f32"""
    ),
    # An operand graph that reads the accumulator too.
    "graph_reads_accumulator": _contraction(
        """    %e = arith.mulf %x, %acc : f32
    %m = arith.mulf %e, %y : f32
    %r = arith.addf %acc, %m : f32"""
    ),
    # An op of an operand graph read elsewhere (by the result).
    "graph_op_with_other_use": _contraction(
        """    %cst = arith.constant 2.0 : f32
    %s = arith.mulf %x, %cst : f32
    %e = arith.addf %s, %x : f32
    %m = arith.mulf %e, %y : f32
    %t = arith.addf %acc, %m : f32
    %r = arith.addf %t, %s : f32"""
    ),
    # An operand graph with an op of another dialect.
    # A body constant of an operand graph that the result reads too: no
    # contraction body upstream raises (the result's chain isn't unary).
    "graph_constant_read_by_result": _contraction(
        """    %cst = arith.constant 2.0 : f32
    %e = arith.mulf %x, %cst : f32
    %m = arith.mulf %e, %y : f32
    %t = arith.addf %acc, %m : f32
    %r = arith.mulf %t, %cst : f32"""
    ),
    "graph_with_linalg_index": _contraction(
        """    %i = linalg.index 0 : index
    %j = arith.index_cast %i : index to i32
    %f = arith.sitofp %j : i32 to f32
    %e = arith.mulf %x, %f : f32
    %m = arith.mulf %e, %y : f32
    %r = arith.addf %acc, %m : f32"""
    ),
    # Maps that are not projected permutations.
    "strided_map": _contraction(_EXP_A + _MUL_ADD.replace("%x, %y", "%e, %y")).replace(
        "#a = affine_map<(m, n, k) -> (m, k)>",
        "#a = affine_map<(m, n, k) -> (m, k floordiv 2)>",
    ),
    # Buffers.
    "memref": """
#a = affine_map<(m, n, k) -> (m, k)>
#b = affine_map<(m, n, k) -> (k, n)>
#c = affine_map<(m, n, k) -> (m, n)>
func.func @f(%a: memref<4x8xf32>, %b: memref<8x16xf32>, %c: memref<4x16xf32>) {
  linalg.generic {indexing_maps = [#a, #b, #c],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : memref<4x8xf32>, memref<8x16xf32>) outs(%c : memref<4x16xf32>) {
  ^bb0(%x: f32, %y: f32, %acc: f32):
    %e = math.exp %x : f32
    %m = arith.mulf %e, %y : f32
    %r = arith.addf %acc, %m : f32
    linalg.yield %r : f32
  }
  return
}
""",
}


@pytest.mark.parametrize("case", sorted(_SPLIT_UNCHANGED))
def test_split_contraction_operands_leaves_others_alone(case: str) -> None:
    before, after = _apply_bare(split_contraction_operands_op, _SPLIT_UNCHANGED[case])
    assert after == before


_SCALAR_CONTRACTIONS = """
func.func @f(%a: tensor<16xf32>, %b: tensor<16xf32>, %c: tensor<f32>,
             %m: tensor<4x16xf32>, %n: tensor<16x4xf32>, %o: tensor<4x4xf32>)
    -> (tensor<f32>, tensor<f32>, tensor<4x4xf32>) {
  %0 = linalg.contract
      indexing_maps = [affine_map<(k) -> (k)>, affine_map<(k) -> (k)>,
                       affine_map<(k) -> ()>]
      ins(%a, %b : tensor<16xf32>, tensor<16xf32>) outs(%c : tensor<f32>)
      -> tensor<f32>
  %1 = linalg.dot ins(%b, %a : tensor<16xf32>, tensor<16xf32>)
      outs(%c : tensor<f32>) -> tensor<f32>
  %2 = linalg.contract
      indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                       affine_map<(i, j, k) -> (k, j)>,
                       affine_map<(i, j, k) -> (i, j)>]
      ins(%m, %n : tensor<4x16xf32>, tensor<16x4xf32>) outs(%o : tensor<4x4xf32>)
      -> tensor<4x4xf32>
  return %0, %1, %2 : tensor<f32>, tensor<f32>, tensor<4x4xf32>
}
"""


def test_match_scalar_contractions() -> None:
    def generalize(funcs: ir.Value) -> None:
        structured.structured_generalize(
            transform.AnyOpType.get(), match_scalar_contractions(funcs)
        )

    _, text = _apply_bare(generalize, _SCALAR_CONTRACTIONS)
    # The dot products only; the 4x4 matmul stays named.
    assert text.count("linalg.generic") == 2
    assert "linalg.dot" not in text
    assert text.count("linalg.contract") == 1


def test_vectorize_linalg_dot_products() -> None:
    # Named, the dot products vectorize to vector.contract ops of vector<f32>
    # accumulators, which do not verify.
    text = _apply(vectorize_linalg, _SCALAR_CONTRACTIONS)
    assert "linalg." not in text
    assert text.count("into f32") == 2
    assert text.count("into vector<4x4xf32>") == 1


_SINES = """
func.func @f(%x: vector<16x{t}>, %y: {t}) -> (vector<16x{t}>, {t}) {{
  %0 = math.sin %x : vector<16x{t}>
  %1 = math.cos %y : {t}
  return %0, %1 : vector<16x{t}>, {t}
}}
"""


@pytest.mark.parametrize("element", ["f32", "bf16"])
def test_reduce_periodic_arguments(element: str) -> None:
    _, text = _apply_bare(reduce_periodic_arguments, _SINES.format(t=element))
    assert len(re.findall(r"math\.sin %\d+ : vector<16xf32>", text)) == 1
    assert len(re.findall(r"math\.cos %\d+ : f32", text)) == 1
    # The count of periods, and one per part of 2 pi: of the vector and of the scalar.
    assert text.count("math.fma") == 8
    assert text.count("arith.extf") == text.count("arith.truncf")
    assert text.count("arith.extf") == (2 if element == "bf16" else 0)


def test_reduce_periodic_arguments_leaves_f64_and_other_functions() -> None:
    before, text = _apply_bare(reduce_periodic_arguments, _SINES.format(t="f64"))
    assert text == before
    tangents = _SINES.replace("math.sin", "math.tan").replace("math.cos", "math.exp")
    before, text = _apply_bare(reduce_periodic_arguments, tangents.format(t="f32"))
    assert text == before


_ATAN2 = """
func.func @f(%y: vector<16x{t}>, %x: vector<16x{t}>) -> vector<16x{t}> {{
  %0 = math.atan2 %y, %x : vector<16x{t}>
  return %0 : vector<16x{t}>
}}
"""


@pytest.mark.parametrize("element", ["f32", "bf16"])
def test_expand_atan2(element: str) -> None:
    _, text = _apply_bare(expand_atan2, _ATAN2.format(t=element))
    assert "math.atan2" not in text
    assert len(re.findall(r"math\.atan %\d+ : vector<16xf32>", text)) == 1


def test_expand_atan2_leaves_f64() -> None:
    before, text = _apply_bare(expand_atan2, _ATAN2.format(t="f64"))
    assert text == before
