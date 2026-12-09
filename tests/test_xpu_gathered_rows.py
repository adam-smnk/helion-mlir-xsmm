"""Rows of a table gathered at positions loaded from another tensor, and two
stores into one output per iteration, on the XPU: RoPE (vLLM's
``rotary_embedding``, NeoX style) and Qwen3's per-head RMSNorm + RoPE over a
``[T, heads, 2, half]`` view of a qkv buffer, the cos/sin rows of each token
read from a ``[P, 2, half]`` cache at its position.

The lowering needs ``slice_uniform_gathers`` (the row read as a slice at the
loaded position), ``fold_region_inserts`` on a chain of two stores (each half
stored on its own) and ``forward_tile_copies`` (the first half written into
its view, not a scratch buffer). IR tests run without a device; the runtime
tests (``xpu_runtime``) check against fp64 with bf16's bound."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

from tests.harness import lower_xpu
from tests.harness import xpu_tensor

import helion_mlir_backend  # noqa: F401

BF16 = torch.bfloat16
F32 = torch.float32


def rope(x4: torch.Tensor, positions: torch.Tensor, cache3: torch.Tensor, heads: hl.constexpr) -> torch.Tensor:
    tokens = x4.shape[0]
    half = x4.shape[3]
    for t, h, d in hl.tile([tokens, heads, half]):
        p = positions[t]
        c = cache3[p, 0, d].to(F32)[:, None, :]
        s = cache3[p, 1, d].to(F32)[:, None, :]
        a = x4[t, h, 0, d].to(F32)
        b = x4[t, h, 1, d].to(F32)
        x4[t, h, 0, d] = (a * c - b * s).to(x4.dtype)
        x4[t, h, 1, d] = (b * c + a * s).to(x4.dtype)
    return x4


def qk_norm_rope(
    x4: torch.Tensor,
    positions: torch.Tensor,
    cache3: torch.Tensor,
    wq2: torch.Tensor,
    wk2: torch.Tensor,
    q_heads: hl.constexpr,
    heads: hl.constexpr,
    eps: hl.constexpr,
) -> torch.Tensor:
    tokens = x4.shape[0]
    half = x4.shape[3]
    for t, h, d in hl.tile([tokens, heads, half]):
        p = positions[t]
        c = cache3[p, 0, d].to(F32)[:, None, :]
        s = cache3[p, 1, d].to(F32)[:, None, :]
        a = x4[t, h, 0, d].to(F32)
        b = x4[t, h, 1, d].to(F32)
        ms = (torch.sum(a * a, -1, keepdim=True) + torch.sum(b * b, -1, keepdim=True)) / (2 * half)
        r = torch.rsqrt(ms + eps)
        is_q = (h.index < q_heads)[None, :, None]
        wa = torch.where(is_q, wq2[0, d].to(F32)[None, None, :], wk2[0, d].to(F32)[None, None, :])
        wb = torch.where(is_q, wq2[1, d].to(F32)[None, None, :], wk2[1, d].to(F32)[None, None, :])
        ya = (a * r * wa).to(x4.dtype).to(F32)
        yb = (b * r * wb).to(x4.dtype).to(F32)
        x4[t, h, 0, d] = (ya * c - yb * s).to(x4.dtype)
        x4[t, h, 1, d] = (yb * c + ya * s).to(x4.dtype)
    return x4


def gather_rows(positions: torch.Tensor, table: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A gather of whole rows stored unchanged (an embedding): no compute op."""
    tokens, cols = out.shape
    for t, d in hl.tile([tokens, cols]):
        out[t, d] = table[positions[t], d]
    return out


def _kernel(fn: object, blocks: list[int]) -> helion.Kernel:
    return helion.kernel(fn, backend="mlir", static_shapes=True, config=helion.Config(block_sizes=blocks))


def _rope_args(tokens: int, q: int, kv: int, d: int, rows: int, fake: bool = True) -> list[object]:
    make = xpu_tensor if fake else (lambda *s, dtype: torch.randn(*s, dtype=dtype, device="xpu"))
    positions = (xpu_tensor(tokens, dtype=torch.int64) if fake
                 else torch.randint(0, rows, (tokens,), device="xpu"))
    return [make(tokens, q + 2 * kv, 2, d // 2, dtype=BF16), positions, make(rows, 2, d // 2, dtype=BF16),
            hl.constexpr(q + kv)]


@pytest.mark.isolated
@pytest.mark.parametrize(("tokens", "block"), [(16, 8), (16, 1), (1, 8)])
def test_rope_lowers_without_scratch_buffers(tokens: int, block: int) -> None:
    ir = lower_xpu(_kernel(rope, [1, block, 32]), _rope_args(tokens, 32, 8, 64, 8192), stop_at="xevm")
    assert "xegpu." not in ir
    assert "mgpuMemAlloc" not in ir


@pytest.mark.isolated
def test_rope_reads_the_cache_row_as_a_slice() -> None:
    ir = lower_xpu(_kernel(rope, [1, 8, 32]), _rope_args(16, 32, 8, 64, 8192))
    kernel = ir.split("gpu.func")[1].split("gpu.return")[0]
    assert "memref.load" in kernel  # the position, once
    assert "gpu.alloc" not in kernel
    assert "memref.copy" not in kernel


@pytest.mark.isolated
def test_qk_norm_rope_lowers() -> None:
    args = [xpu_tensor(16, 40, 2, 64, dtype=BF16), xpu_tensor(16, dtype=torch.int64),
            xpu_tensor(40960, 2, 64, dtype=BF16), xpu_tensor(2, 64, dtype=BF16), xpu_tensor(2, 64, dtype=BF16),
            hl.constexpr(32), hl.constexpr(36), hl.constexpr(1e-6)]
    ir = lower_xpu(_kernel(qk_norm_rope, [1, 4, 64]), args, stop_at="xevm")
    assert "xegpu." not in ir
    assert "mgpuMemAlloc" not in ir


@pytest.mark.isolated
def test_qk_norm_rope_one_head_tiles_lower() -> None:
    """Regression: with one head per tile the q/k weight choice is a select of
    vectors on a scalar condition, which reached XeVM as a cast of a one-element
    vector (``select_conditions``)."""
    args = [xpu_tensor(16, 40, 2, 64, dtype=BF16), xpu_tensor(16, dtype=torch.int64),
            xpu_tensor(40960, 2, 64, dtype=BF16), xpu_tensor(2, 64, dtype=BF16), xpu_tensor(2, 64, dtype=BF16),
            hl.constexpr(32), hl.constexpr(36), hl.constexpr(1e-6)]
    ir = lower_xpu(_kernel(qk_norm_rope, [1, 1, 64]), args, stop_at="xevm")
    assert "xegpu." not in ir
    assert "unrealized_conversion_cast" not in ir.split("gpu.module")[1]


@pytest.mark.isolated
def _gather_args(fake: bool = True) -> list[object]:
    if fake:
        return [xpu_tensor(16, dtype=torch.int64), xpu_tensor(8192, 256, dtype=BF16),
                xpu_tensor(16, 256, dtype=BF16)]
    ids = torch.randint(0, 8192, (16,), device="xpu")
    return [ids, torch.randn(8192, 256, dtype=BF16, device="xpu"),
            torch.full((16, 256), float("nan"), dtype=BF16, device="xpu")]


def test_gather_copy_lowers_one_row_per_tile() -> None:
    """A gathered row stored unchanged (an embedding lookup), one row per tile: the
    rank-reducing store is a ``linalg.copy`` at the row's rank
    (``materialize_tile_copies``), which lowers as a 1D elementwise kernel."""
    ir = lower_xpu(_kernel(gather_rows, [1, 32]), _gather_args(), stop_at="xevm")
    assert "xegpu." not in ir
    assert "mgpuMemAlloc" not in ir


def test_gather_copy_of_several_rows_is_still_unsupported() -> None:
    """Limit, kept visible: several gathered rows per tile are a gather of a vector
    of positions, which no layout takes."""
    with pytest.raises(Exception, match="no XeGPU layout derived from its IR"):
        lower_xpu(_kernel(gather_rows, [8, 32]), _gather_args())


@pytest.mark.xpu_runtime
@pytest.mark.isolated
@pytest.mark.parametrize("cols", [32, 256])
def test_gather_copy_runs(cols: int) -> None:
    """Exact rows, every row written; another position order gives other rows."""
    torch.manual_seed(0)
    ids, table, out = _gather_args(fake=False)
    _kernel(gather_rows, [1, cols])(ids, table, out)
    torch.xpu.synchronize()
    assert torch.equal(out.cpu(), table.cpu()[ids.cpu()])
    assert not torch.equal(out.cpu(), table.cpu()[ids.roll(1).cpu()])


def _rope64(x4: torch.Tensor, positions: torch.Tensor, cache3: torch.Tensor, heads: int) -> torch.Tensor:
    x = x4.double().cpu()[:, :heads]
    cs = cache3.double().cpu()[positions.cpu()]
    c, s = cs[:, None, 0], cs[:, None, 1]
    a, b = x[:, :, 0], x[:, :, 1]
    return torch.stack([a * c - b * s, b * c + a * s], 2)


def _error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.double().cpu() - ref).abs().max() / ref.abs().max()).item()


@pytest.mark.xpu_runtime
@pytest.mark.isolated
@pytest.mark.parametrize(("tokens", "q", "kv", "d", "block"), [(16, 32, 8, 64, 8), (1, 64, 8, 128, 8),
                                                               (33, 32, 4, 128, 4), (16, 32, 8, 64, 1)])
def test_rope_runs(tokens: int, q: int, kv: int, d: int, block: int) -> None:
    torch.manual_seed(0)
    x4, positions, cache3, heads = _rope_args(tokens, q, kv, d, 4096, fake=False)
    before = x4.clone()
    ref = _rope64(x4, positions, cache3, q + kv)
    _kernel(rope, [1, block, d // 2])(x4, positions, cache3, heads)
    torch.xpu.synchronize()
    assert _error(x4[:, : q + kv], ref) < 2**-7
    assert torch.equal(x4[:, q + kv :], before[:, q + kv :])  # v untouched


@pytest.mark.xpu_runtime
@pytest.mark.isolated
@pytest.mark.parametrize(("tokens", "block"), [(1, 4), (16, 4), (128, 4), (16, 1)])
def test_qk_norm_rope_runs(tokens: int, block: int) -> None:
    torch.manual_seed(0)
    q, kv, d, eps = 32, 4, 128, 1e-6
    x4 = torch.randn(tokens, q + 2 * kv, 2, d // 2, dtype=BF16, device="xpu")
    positions = torch.randint(0, 4096, (tokens,), device="xpu")
    cache3 = torch.randn(4096, 2, d // 2, dtype=F32, device="xpu")
    wq = torch.empty(d, dtype=BF16, device="xpu").normal_(1.0, 0.1)
    wk = torch.empty(d, dtype=BF16, device="xpu").normal_(1.0, 0.1)
    x = x4.double().cpu()[:, : q + kv].reshape(tokens, q + kv, d)
    w = torch.cat([wq.double().cpu().expand(q, d), wk.double().cpu().expand(kv, d)])
    y = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w).view(tokens, q + kv, 2, d // 2)
    ref = _rope64(y, positions, cache3, q + kv)
    _kernel(qk_norm_rope, [1, block, d // 2])(x4, positions, cache3, wq.view(2, d // 2), wk.view(2, d // 2),
                                          hl.constexpr(q), hl.constexpr(q + kv), hl.constexpr(eps))
    torch.xpu.synchronize()
    assert _error(x4[:, : q + kv], ref) < 2**-7
