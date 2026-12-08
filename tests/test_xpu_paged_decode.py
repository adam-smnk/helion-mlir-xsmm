"""Paged decode attention on the XPU (vLLM's cache layout): K/V blocks read by an id
loaded from a block table, a K/V loop bounded by a length read from a tensor, the
last block masked by an index compare, and a split over K/V with a combine kernel.

What each needs of the target: the bound (``bounds_from_tensors``), the length as a
scalar in tile math (``scalarize_rank0``; ``vector.transfer_read`` only reads), the
``[1, G, D]`` query tile folded to 2D (``fold_unit_reshape_pairs``), and no prefetch
of a block the loop picks (``xegpu_layouts``). The IR tests lower on fake tensors;
the device tests compare with a float64 reference (error over ``max|ref|``)."""

from __future__ import annotations

import math

import helion
import helion.language as hl
import pytest
import torch

from tests.harness import lower_xpu
from tests.harness import xpu_tensor

from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError

BF16 = torch.bfloat16
F32 = torch.float32
BLOCK = 64


def decode(q, kc, vc, bt, lens, out, scale: hl.constexpr):  # noqa: ANN001, ANN201
    """``q``/``out`` ``[B * HKV, G, D]``, caches ``[NB, 64, HKV, D]``, ``bt`` ``[B, NBLK]``,
    ``lens`` ``[B]``: request ``b``'s first ``lens[b]`` positions."""
    rows, group, d = q.shape
    hkv = kc.size(2)
    hl.specialize(group)
    hl.specialize(d)
    hl.specialize(hkv)
    for tr, tg in hl.tile([rows, group]):
        b = tr.begin // hkv
        h = tr.begin - (tr.begin // hkv) * hkv
        length = lens[b]
        qt = q[tr, tg, :]
        m = hl.full([tr, tg], -3.4028234663852886e38, dtype=F32)
        s_sum = hl.zeros([tr, tg], dtype=F32)
        acc = hl.zeros([tr, tg, d], dtype=F32)
        for j in hl.grid(0, length, 64):
            blk = bt[b, j // 64]
            k = kc[blk, :, h, :][None, :, :]
            v = vc[blk, :, h, :][None, :, :]
            s = hl.dot(qt, k.transpose(1, 2), out_dtype=F32) * scale
            pos = j + hl.arange(64)
            s = torch.where(
                pos[None, None, :] < length,
                s,
                hl.full([tr, tg, 64], -3.4028234663852886e38, dtype=F32),
            )
            new_m = torch.maximum(m, s.amax(-1))
            p = torch.exp(s - new_m[:, :, None])
            alpha = torch.exp(m - new_m)
            s_sum = s_sum * alpha + p.sum(-1)
            acc = acc * alpha[:, :, None] + hl.dot(p.to(v.dtype), v, out_dtype=F32)
            m = new_m
        out[tr, tg, :] = (acc / s_sum[:, :, None]).to(out.dtype)
    return out


def decode_full_blocks(q, kc, vc, bt, out, scale: hl.constexpr):  # noqa: ANN001, ANN201
    """Every request has ``bt.size(1)`` full blocks: a static K/V loop."""
    rows, group, d = q.shape
    hkv = kc.size(2)
    nblk = bt.size(1)
    hl.specialize(group)
    hl.specialize(d)
    hl.specialize(hkv)
    for tr, tg in hl.tile([rows, group]):
        b = tr.begin // hkv
        h = tr.begin - (tr.begin // hkv) * hkv
        qt = q[tr, tg, :]
        m = hl.full([tr, tg], -3.4028234663852886e38, dtype=F32)
        s_sum = hl.zeros([tr, tg], dtype=F32)
        acc = hl.zeros([tr, tg, d], dtype=F32)
        for j in hl.grid(nblk):
            blk = bt[b, j]
            k = kc[blk, :, h, :][None, :, :]
            v = vc[blk, :, h, :][None, :, :]
            s = hl.dot(qt, k.transpose(1, 2), out_dtype=F32) * scale
            new_m = torch.maximum(m, s.amax(-1))
            p = torch.exp(s - new_m[:, :, None])
            alpha = torch.exp(m - new_m)
            s_sum = s_sum * alpha + p.sum(-1)
            acc = acc * alpha[:, :, None] + hl.dot(p.to(v.dtype), v, out_dtype=F32)
            m = new_m
        out[tr, tg, :] = (acc / s_sum[:, :, None]).to(out.dtype)
    return out


def decode_split(q, kc, vc, bt, lens, out, obuf, mbuf, lbuf, scale: hl.constexpr, per: hl.constexpr):  # noqa: ANN001, ANN201, E501
    """Split ``s`` takes positions ``[s * per * 64, min(L, (s + 1) * per * 64))``; its
    maximum and sum are stored as ``[G, 16]`` tiles; a second kernel combines."""
    rows, group, d = q.shape
    hkv = kc.size(2)
    splits = obuf.size(1)
    hl.specialize(group)
    hl.specialize(d)
    hl.specialize(hkv)
    hl.specialize(splits)
    for tr, ts, tg in hl.tile([rows, splits, group]):
        b = tr.begin // hkv
        h = tr.begin - (tr.begin // hkv) * hkv
        length = lens[b]
        j0 = ts.begin * (per * 64)
        j1 = torch.clamp(length, max=j0 + per * 64)
        qt = q[tr, tg, :]
        m = hl.full([tr, tg], -3.4028234663852886e38, dtype=F32)
        s_sum = hl.zeros([tr, tg], dtype=F32)
        acc = hl.zeros([tr, tg, d], dtype=F32)
        for j in hl.grid(j0, j1, 64):
            blk = bt[b, j // 64]
            k = kc[blk, :, h, :][None, :, :]
            v = vc[blk, :, h, :][None, :, :]
            s = hl.dot(qt, k.transpose(1, 2), out_dtype=F32) * scale
            pos = j + hl.arange(64)
            s = torch.where(
                pos[None, None, :] < length,
                s,
                hl.full([tr, tg, 64], -3.4028234663852886e38, dtype=F32),
            )
            new_m = torch.maximum(m, s.amax(-1))
            p = torch.exp(s - new_m[:, :, None])
            alpha = torch.exp(m - new_m)
            s_sum = s_sum * alpha + p.sum(-1)
            acc = acc * alpha[:, :, None] + hl.dot(p.to(v.dtype), v, out_dtype=F32)
            m = new_m
        obuf[tr, ts, tg, :] = (acc / (s_sum[:, :, None] + 1.0e-37))[:, None, :, :]
        cols = hl.zeros([tr, tg, 16], dtype=F32)
        mbuf[tr, ts, tg, :] = (m[:, :, None] + cols)[:, None, :, :]
        lbuf[tr, ts, tg, :] = (s_sum[:, :, None] + cols)[:, None, :, :]
    hl.barrier()
    for tr, tg in hl.tile([rows, group]):
        top = mbuf[tr, 0, tg, :].amax(-1)
        for c in hl.static_range(1, splits):
            top = torch.maximum(top, mbuf[tr, c, tg, :].amax(-1))
        num = hl.zeros([tr, tg, d], dtype=F32)
        den = hl.zeros([tr, tg], dtype=F32)
        for c in hl.static_range(splits):
            w = lbuf[tr, c, tg, :].amax(-1) * torch.exp(mbuf[tr, c, tg, :].amax(-1) - top)
            num = num + obuf[tr, c, tg, :] * w[:, :, None]
            den = den + w
        out[tr, tg, :] = (num / den[:, :, None]).to(out.dtype)
    return out


def scatter_rows(x, out, slots):  # noqa: ANN001, ANN201
    """``out[slots[t], :] = x[t, :]``: rows stored at positions read from a tensor."""
    t = x.size(0)
    for tt in hl.tile(t):
        out[slots[tt], :] = x[tt, :]
    return out


def _kernel(fn: object, blocks: list[int]) -> helion.Kernel:
    return helion.kernel(
        backend="mlir", static_shapes=True, config=helion.Config(block_sizes=blocks)
    )(fn)


SHAPES = {"d64": (32, 8, 64), "d128": (64, 8, 128), "g16": (64, 4, 128)}
"""Query heads, KV heads, head dim: Llama-3.2-1B, Llama-3 70B, Qwen3-235B's attention."""
B, NBLK, SPLITS, PER = 4, 8, 4, 2


def _shapes(name: str) -> tuple[int, int, int, int]:
    hq, hkv, d = SHAPES[name]
    return hq, hkv, d, hq // hkv


def _fake_args(name: str, kind: str) -> list[object]:
    _, hkv, d, g = _shapes(name)
    nb = B * NBLK + 1
    q = xpu_tensor(B * hkv, g, d, dtype=BF16)
    caches = [xpu_tensor(nb, BLOCK, hkv, d, dtype=BF16) for _ in range(2)]
    bt = xpu_tensor(B, NBLK, dtype=torch.int32)
    lens = xpu_tensor(B, dtype=torch.int32)
    out = xpu_tensor(B * hkv, g, d, dtype=BF16)
    scale = hl.constexpr(1.0 / math.sqrt(d))
    if kind == "full_blocks":
        return [q, *caches, bt, out, scale]
    if kind == "lengths":
        return [q, *caches, bt, lens, out, scale]
    bufs = [
        xpu_tensor(B * hkv, SPLITS, g, d, dtype=F32),
        xpu_tensor(B * hkv, SPLITS, g, 16, dtype=F32),
        xpu_tensor(B * hkv, SPLITS, g, 16, dtype=F32),
    ]
    return [q, *caches, bt, lens, out, *bufs, scale, hl.constexpr(PER)]


_FN = {"full_blocks": decode_full_blocks, "lengths": decode, "split": decode_split}


def _blocks(kind: str, g: int) -> list[int]:
    return [1, 1, g, 1, g] if kind == "split" else [1, g]


@pytest.mark.isolated
@pytest.mark.parametrize("kind", list(_FN))
@pytest.mark.parametrize("name", list(SHAPES))
def test_paged_decode_lowers(name: str, kind: str) -> None:
    """Each form reaches XeVM: one GPU kernel (two with the split), the block ids and
    the lengths as scalar loads, the Q tile 2D, no prefetch of the K/V blocks."""
    *_, g = _shapes(name)
    wg = lower_xpu(_kernel(_FN[kind], _blocks(kind, g)), _fake_args(name, kind))
    assert "xegpu.prefetch_nd" not in wg
    assert "vector<i32>" not in wg  # no 0-d vectors of the length
    text = lower_xpu(_kernel(_FN[kind], _blocks(kind, g)), _fake_args(name, kind), "xevm")
    assert text.count("gpu.launch_func") == (2 if kind == "split" else 1)


@pytest.mark.isolated
def test_lane_scatter_still_refused() -> None:
    """``bounds_from_tensors`` is not ``loops_over_lanes``: a tile stored at positions
    read from a tensor stays refused on the XPU."""
    args = [
        xpu_tensor(16, 64, dtype=BF16),
        xpu_tensor(256, 64, dtype=BF16),
        xpu_tensor(16, dtype=torch.int64),
    ]
    with pytest.raises(UnsupportedOperationError, match="scatter"):
        lower_xpu(_kernel(scatter_rows, [16]), args)


def _ref(q, kc, vc, bt, lens):  # noqa: ANN001, ANN202
    rows, g, d = q.shape
    hkv = kc.shape[2]
    out = torch.empty(rows, g, d, dtype=torch.float64)
    for r in range(rows):
        b, h = divmod(r, hkv)
        n = int(lens[b])
        idx = bt[b, : (n + BLOCK - 1) // BLOCK].long().cpu()
        k = kc.cpu()[idx, :, h].reshape(-1, d)[:n].double()
        v = vc.cpu()[idx, :, h].reshape(-1, d)[:n].double()
        s = q[r].cpu().double() @ k.T / math.sqrt(d)
        out[r] = torch.softmax(s, -1) @ v
    return out


@pytest.mark.xpu_runtime
@pytest.mark.isolated
@pytest.mark.parametrize("kind", list(_FN))
@pytest.mark.parametrize("name", list(SHAPES))
def test_paged_decode_device(name: str, kind: str) -> None:
    """On the device, against float64: full blocks; lengths 512, 300, 1, 129 (one
    position, a partial last block, an empty split)."""
    torch.manual_seed(0)
    _, hkv, d, g = _shapes(name)
    nb = B * NBLK + 1
    dev = "xpu"
    q = torch.randn(B * hkv, g, d, dtype=BF16, device=dev)
    kc = torch.randn(nb, BLOCK, hkv, d, dtype=BF16, device=dev)
    vc = torch.randn(nb, BLOCK, hkv, d, dtype=BF16, device=dev)
    bt = torch.randperm(nb)[: B * NBLK].view(B, NBLK).to(torch.int32).to(dev)
    full = kind == "full_blocks"
    lens = torch.tensor(
        [NBLK * BLOCK] * B if full else [512, 300, 1, 129], dtype=torch.int32, device=dev
    )
    out = torch.full_like(q, float("nan"))
    scale = hl.constexpr(1.0 / math.sqrt(d))
    kernel = _kernel(_FN[kind], _blocks(kind, g))
    if kind == "full_blocks":
        kernel(q, kc, vc, bt, out, scale)
    elif kind == "lengths":
        kernel(q, kc, vc, bt, lens, out, scale)
    else:
        bufs = [
            torch.empty(B * hkv, SPLITS, g, d, dtype=F32, device=dev),
            torch.empty(B * hkv, SPLITS, g, 16, dtype=F32, device=dev),
            torch.empty(B * hkv, SPLITS, g, 16, dtype=F32, device=dev),
        ]
        kernel(q, kc, vc, bt, lens, out, *bufs, scale, hl.constexpr(PER))
    ref = _ref(q, kc, vc, bt, lens)
    err = (out.cpu().double() - ref).abs().max() / ref.abs().max()
    assert torch.isfinite(out).all()
    assert err < 1e-2, f"error {err:.2e}"
