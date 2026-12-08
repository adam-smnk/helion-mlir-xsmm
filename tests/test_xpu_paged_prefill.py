"""Causal paged prefill on the XPU (vLLM's cache layout): query tiles of 128 tokens
of one request and one head (``q`` viewed ``[T / 128, 128, HQ, D]``: the head is a
unit dim between the tile's rows and columns), the tile's request and first
position read from tensors, keys before the tile unmasked, the tile's own two
blocks masked by a bias read from memory. Needs ``rank_reduce_row_transfers``
(the ``[128, D]`` output tile of one head is a 2D block store)."""

from __future__ import annotations

import math

import helion
import helion.language as hl
import pytest
import torch

from tests.harness import lower_xpu
from tests.harness import xpu_tensor

BF16 = torch.bfloat16
F32 = torch.float32
NEG = -3.4028234663852886e38


def prefill(q4, kc, vc, bt, tile_req, tile_pos, out4, bias, scale: hl.constexpr):  # noqa: ANN001, ANN201
    nt, rows, hq, d = q4.shape
    hkv = kc.size(2)
    hl.specialize(rows)
    hl.specialize(d)
    hl.specialize(hq)
    hl.specialize(hkv)
    for tq, tm, th in hl.tile([nt, rows, hq]):
        r = tile_req[tq.begin]
        p0 = tile_pos[tq.begin]
        kvh = th.begin // (hq // hkv)
        qt = q4[tq.begin, tm, th.begin, :]
        m = hl.full([tm], -3.4028234663852886e38, dtype=F32)
        s_sum = hl.zeros([tm], dtype=F32)
        acc = hl.zeros([tm, d], dtype=F32)
        for j in hl.grid(0, p0, 64):
            blk = bt[r, j // 64]
            k = kc[blk, :, kvh, :]
            v = vc[blk, :, kvh, :]
            s = hl.dot(qt, k.T, out_dtype=F32) * scale
            new_m = torch.maximum(m, s.amax(-1))
            p = torch.exp(s - new_m[:, None])
            alpha = torch.exp(m - new_m)
            s_sum = s_sum * alpha + p.sum(-1)
            acc = acc * alpha[:, None] + hl.dot(p.to(v.dtype), v, out_dtype=F32)
            m = new_m
        for j in hl.grid(p0, p0 + 128, 64):
            blk = bt[r, j // 64]
            k = kc[blk, :, kvh, :]
            v = vc[blk, :, kvh, :]
            s = hl.dot(qt, k.T, out_dtype=F32) * scale
            s = s + bias[tm, (j - p0) // 64, :]
            new_m = torch.maximum(m, s.amax(-1))
            p = torch.exp(s - new_m[:, None])
            alpha = torch.exp(m - new_m)
            s_sum = s_sum * alpha + p.sum(-1)
            acc = acc * alpha[:, None] + hl.dot(p.to(v.dtype), v, out_dtype=F32)
            m = new_m
        out4[tq.begin, tm, th.begin, :] = (acc / s_sum[:, None]).to(out4.dtype)
    return out4

SHAPES = {"d64": (32, 8, 64), "d128": (64, 8, 128), "g16": (64, 4, 128)}
QLENS, PREFIX = [256, 128], [0, 128]
"""Two requests: 256 new tokens, and 128 after a cached prefix of 128."""


def _kernel() -> helion.Kernel:
    return helion.kernel(
        backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[1, 128, 1])
    )(prefill)


def _tiles() -> tuple[list[int], list[int]]:
    req, pos = [], []
    for r, (qn, pre) in enumerate(zip(QLENS, PREFIX, strict=True)):
        for i in range(qn // 128):
            req.append(r)
            pos.append(pre + 128 * i)
    return req, pos


@pytest.mark.isolated
@pytest.mark.parametrize("name", list(SHAPES))
def test_paged_prefill_lowers(name: str) -> None:
    """One GPU kernel; the output tile a 2D block store (no ``[128, 1, D]`` vector)."""
    hq, hkv, d = SHAPES[name]
    nt = sum(QLENS) // 128
    nb = 2 * 4 + 1
    args = [
        xpu_tensor(nt, 128, hq, d, dtype=BF16),
        xpu_tensor(nb, 64, hkv, d, dtype=BF16),
        xpu_tensor(nb, 64, hkv, d, dtype=BF16),
        xpu_tensor(2, 4, dtype=torch.int32),
        xpu_tensor(nt, dtype=torch.int32),
        xpu_tensor(nt, dtype=torch.int32),
        xpu_tensor(nt, 128, hq, d, dtype=BF16),
        xpu_tensor(128, 2, 64, dtype=F32),
        hl.constexpr(1.0 / math.sqrt(d)),
    ]
    wg = lower_xpu(_kernel(), args)
    assert "x1x" not in "".join(
        line for line in wg.splitlines() if "xegpu.store_nd" in line
    )
    text = lower_xpu(_kernel(), args, "xevm")
    assert text.count("gpu.launch_func") == 1


@pytest.mark.xpu_runtime
@pytest.mark.isolated
@pytest.mark.parametrize("name", list(SHAPES))
def test_paged_prefill_device(name: str) -> None:
    """Against float64, causal over each request's prefix and new tokens."""
    torch.manual_seed(0)
    hq, hkv, d = SHAPES[name]
    g = hq // hkv
    dev = "xpu"
    t = sum(QLENS)
    kv = [q + p for q, p in zip(QLENS, PREFIX, strict=True)]
    nblk = max(kv) // 64
    nb = 2 * nblk + 1
    q = torch.randn(t, hq, d, dtype=BF16, device=dev)
    kc = torch.randn(nb, 64, hkv, d, dtype=BF16, device=dev)
    vc = torch.randn(nb, 64, hkv, d, dtype=BF16, device=dev)
    bt = torch.randperm(nb)[: 2 * nblk].view(2, nblk).to(torch.int32).to(dev)
    req, pos = _tiles()
    rows = torch.arange(128)[:, None]
    bias = torch.where(torch.arange(128)[None, :] <= rows, 0.0, NEG).to(F32).view(128, 2, 64)
    out = torch.full_like(q, float("nan"))
    _kernel()(
        q.view(t // 128, 128, hq, d), kc, vc, bt,
        torch.tensor(req, dtype=torch.int32, device=dev),
        torch.tensor(pos, dtype=torch.int32, device=dev),
        out.view(t // 128, 128, hq, d), bias.to(dev), hl.constexpr(1.0 / math.sqrt(d)),
    )
    ref = torch.empty(t, hq, d, dtype=torch.float64)
    t0 = 0
    for r, (qn, n) in enumerate(zip(QLENS, kv, strict=True)):
        idx = bt[r, : n // 64].long().cpu()
        k = kc.cpu()[idx].reshape(-1, hkv, d).double().repeat_interleave(g, 1)
        v = vc.cpu()[idx].reshape(-1, hkv, d).double().repeat_interleave(g, 1)
        s = torch.einsum("qhd,khd->hqk", q[t0:t0 + qn].cpu().double(), k) / math.sqrt(d)
        s = s.masked_fill(torch.arange(n)[None, :] > torch.arange(n - qn, n)[:, None], float("-inf"))
        ref[t0:t0 + qn] = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), v)
        t0 += qn
    err = (out.cpu().double() - ref).abs().max() / ref.abs().max()
    assert torch.isfinite(out).all()
    assert err < 1e-2, f"error {err:.2e}"
