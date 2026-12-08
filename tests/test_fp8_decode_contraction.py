"""Regression: a contraction whose operand is an fp8 decode (integer bit operations, a
bitcast and a scale, fused into it by elementwise fusion) did not finish compiling:
``split_contraction_operands`` moved only unary chains out of contractions, and the
fused generic was vectorized with the decoded operand broadcast over the rows.

The kernel is AI-bench's paged attention (``helion_mlir_cpu_utils.vllm_paged_attention``,
copied as it was), in the case vLLM's ``test_varlen_with_paged_kv_normal_vec`` fp8 tests
found: vLLM's vec cache layout (column-major K blocks), fp8 e4m3 caches, bf16 queries,
8 query heads on 2 KV heads, head dim 96, blocks of 128, one prefill request of 40
tokens over 300 positions (three work items of 16 tokens x 4 heads = 64 rows). It
compiles in well under the timeouts below; a hang runs into them."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch
from torch import Tensor

pytestmark = [pytest.mark.isolated(timeout=120)]


def _dot_nt(a: Tensor, b: Tensor, vnni: bool) -> Tensor:
    """``a @ b.T`` of ``[M, K]`` and ``[N, K]``; bf16 operands in AMX's VNNI
    layouts, ``[M, K/2, 2]`` and ``[K/2, N, 2]``. Plain dots as ``torch.matmul``:
    Helion's Triton code generation of a 2-D einsum fails below 16 rows."""
    if not vnni:
        return torch.matmul(a, b.permute(1, 0))
    a3 = a.reshape(a.size(0), a.size(1) // 2, 2)
    b3 = b.reshape(b.size(0), b.size(1) // 2, 2).permute(1, 0, 2)
    return torch.einsum("mcv,cnv->mn", a3, b3)


def _dot_nn(a: Tensor, b: Tensor, vnni: bool) -> Tensor:
    """``a @ b`` of ``[M, K]`` and ``[K, N]``, VNNI layouts as in ``_dot_nt``."""
    if not vnni:
        return torch.matmul(a, b)
    a3 = a.reshape(a.size(0), a.size(1) // 2, 2)
    b3 = b.reshape(b.size(0) // 2, 2, b.size(1)).permute(0, 2, 1)
    return torch.einsum("mcv,cnv->mn", a3, b3)


def _exp_bf16(x: Tensor) -> Tensor:
    """``exp(x)`` of f32 ``x <= _RESCALE_THRESHOLD`` at bf16's accuracy (the
    weights are rounded to bf16 for the AMX dot anyway): a cubic in ``x / 64``,
    squared six times; relative error below 8e-4 for ``|x| <= 8``. The clamp is
    past where the 64th power underflows, so masked scores weigh nothing."""
    y = torch.clamp(x, min=-96.0) * 0.015625
    p = 1.0 + y * (1.0 + y * (0.5 + y * (1.0 / 6.0)))
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    return p * p


# Hand-picked configs (CPU):
# Rows (query tokens x heads of a group) per prefill work item. Fewer rows spend
# the per-block K/V loads and AMX packing on fewer rows; more leave threads idle
# on short prompts. 32, 64 and 128 were compared; 64 was best overall.
ROWS_TARGET = 64
# KV split: an item's blocks go in chunks of about (all blocks of all items) /
# threads, so the longest item takes about one thread's share. At least
# SPLIT_MIN_BLOCKS per chunk, so a chunk's fixed cost (loading its queries,
# writing a partial result) is spread over more than one block; at most
# SPLIT_MAX chunks, as phase 2 combines the chunks in an unrolled loop.
SPLIT_MIN_BLOCKS = 2
SPLIT_MAX = 32
# Fewest rows per item for AMX (bf16 VNNI) dots: a one-row item lowers to slow
# AMX code (decode with one query head per KV head); f32 vector dots are faster.
AMX_MIN_ROWS = 2
# Cache blocks larger than this are walked in sub-blocks (the largest divisor of
# the block size up to SUB_BLOCK, a multiple of 16): a block's scores are one
# [rows, block] tile, and the lowering's time grows with the tile.
SUB_BLOCK_MAX = 512
SUB_BLOCK = 128
_FP8_KINDS = {"auto": 0, "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 2}


def _fp8_decode(b: Tensor, kind: int) -> Tensor:
    """fp8 bytes (as int32) to f32: sign, exponent and mantissa moved into an f32's
    bits, scaled by 2^(127 - bias); subnormal bytes land on f32 subnormals, which the
    scale makes exact. e4m3fn's NaN bytes (0x7F, 0xFF) read as +-480."""
    if kind == 1:  # e4m3fn: bias 7, 3 mantissa bits
        bits = ((b & 0x80) << 24) | ((b & 0x7F) << 20)
        return bits.view(torch.float32) * 1.329227995784916e36  # 2^120
    bits = ((b & 0x80) << 24) | ((b & 0x7F) << 21)  # e5m2: bias 15, 2 mantissa bits
    return bits.view(torch.float32) * 5.192296858534828e33  # 2^112


def _paged_attention(
    q: Tensor,
    kc: Tensor,
    vc: Tensor,
    bt: Tensor,
    work: Tensor,
    tok: Tensor,
    slopes: Tensor,
    sinks: Tensor,
    out: Tensor,
    obuf: Tensor,
    mbuf: Tensor,
    lbuf: Tensor,
    scale: hl.constexpr,
    softcap: hl.constexpr,
    group: hl.constexpr,
    q_tile: hl.constexpr,
    nsplit: hl.constexpr,
    block: hl.constexpr,
    nsub: hl.constexpr,
    k_row0: hl.constexpr,
    v_row0: hl.constexpr,
    vnni: hl.constexpr,
    use_alibi: hl.constexpr,
    use_sink: hl.constexpr,
    fp8: hl.constexpr,
    k_scale: hl.constexpr,
    v_scale: hl.constexpr,
    k_cols: hl.constexpr,
) -> Tensor:
    """``q`` is the query viewed ``[T * H, D]``. ``kc`` holds a block's K: with
    ``k_cols`` transposed (``[NB, HK, RK, BS]``, rows ``k_row0...+D``), else row-major
    (``[NB, HK, RK, D]``, rows ``k_row0...+BS``); ``vc`` ``[NB, HK, RV, D]`` its V in
    rows ``v_row0...+BS``. With ``nsub > 1`` a cache block is walked as ``nsub``
    sub-blocks of ``block`` rows: the views then split the block dim
    (``kc`` ``[NB, HK, RK, nsub, block]`` with ``k_cols``, else ``[NB, HK, RK / block,
    block, D]``; ``vc`` ``[NB, HK, RV / block, block, D]``), ``k_row0``/``v_row0``
    count sub-blocks in the row-major views, and the work items' block ranges
    count sub-blocks. Rows of a work item: token ``i``, head ``g`` of the item's KV head at ``i * group + g``;
    its partial result goes to ``obuf[w, hk]`` (normalized), ``mbuf``/``lbuf``
    (the softmax's maximum and sum). ``tok[t]`` = (first item, row) of token t."""
    _, D = q.shape
    T, H, _ = out.shape
    HK = kc.size(1)
    W = work.size(0)
    hl.specialize(D)
    hl.specialize(H)
    BS = block
    rows = q_tile * group
    for w, hk in hl.grid([W, HK]):
        req = work[w, 0]
        qb = work[w, 1]
        qe = work[w, 2]
        kvl = work[w, 3]
        p0 = work[w, 4]
        kb0 = work[w, 5]
        kb1 = work[w, 6]
        lo = work[w, 7]
        hi = work[w, 8]
        # Row i: token i // group of the item, head i % group of its KV head.
        ri = hl.arange(rows)
        ti = ri // group
        gi = ri % group
        # Rows past the item's tokens read its last token: finite, never stored.
        tokens = torch.minimum(qb + ti, qe - 1)
        idx = tokens * H + hk * group + gi
        if vnni:
            qt = q[idx, :]
        else:
            qt = q[idx, :].to(torch.float32)
        qpos = p0 + ti
        if use_alibi:
            slope = slopes[hk * group + gi]
        top = hl.full([rows], -3.4028234663852886e38, dtype=torch.float32)
        total = hl.zeros([rows], dtype=torch.float32)
        acc = hl.zeros([rows, D], dtype=torch.float32)
        for j in hl.grid(kb0, kb1):
            # j counts walked blocks of BS rows: cache blocks, or nsub sub-blocks of one.
            if nsub > 1:
                blk = bt[req, j // nsub]
                sb = j % nsub
                if k_cols:
                    kraw = kc[blk, hk, k_row0 : k_row0 + D, sb, :]
                else:
                    kraw = kc[blk, hk, k_row0 + sb, :, :]
                vraw = vc[blk, hk, v_row0 + sb, :, :]
            else:
                blk = bt[req, j]
                if k_cols:
                    kraw = kc[blk, hk, k_row0 : k_row0 + D, :]
                else:
                    kraw = kc[blk, hk, k_row0 : k_row0 + BS, :]
                vraw = vc[blk, hk, v_row0 : v_row0 + BS, :]
            if fp8 > 0:
                # fp8 bytes to f32 (times the scales), then the dots' type.
                kf = _fp8_decode(kraw.to(torch.int32), fp8) * k_scale
                vf = _fp8_decode(vraw.to(torch.int32), fp8) * v_scale
                if vnni:
                    kt = kf.to(q.dtype)
                    v = vf.to(q.dtype)
                else:
                    kt = kf
                    v = vf
            elif vnni:
                kt = kraw
                v = vraw
            else:
                kt = kraw.to(torch.float32)
                v = vraw.to(torch.float32)
            s = hl.zeros([rows, BS], dtype=torch.float32)
            if k_cols:  # K blocks [D, BS]
                s = s + _dot_nn(qt, kt, vnni)
            else:  # K blocks [BS, D]
                s = s + _dot_nt(qt, kt, vnni)
            s = s * scale
            if softcap > 0.0:
                s = softcap * torch.tanh(s * (1.0 / softcap))
            kpos = j * BS + hl.arange(BS)
            if use_alibi:
                s = s + slope[:, None] * (kpos[None, :] - qpos[:, None]).to(
                    torch.float32
                )
            ok = (
                (kpos[None, :] >= (qpos + lo)[:, None])
                & (kpos[None, :] <= (qpos + hi)[:, None])
                & (kpos[None, :] < kvl)
            )
            s = torch.where(ok, s, -3.4028234663852886e38)
            maxima = torch.amax(s, dim=-1)
            # Not "> threshold": a NaN row must open this too.
            # _RESCALE_THRESHOLD as a literal: a module float is a run-time scalar
            # argument, which keeps the call off the native path.
            if torch.logical_not(torch.amax(maxima - top) <= 8.0):
                new_top = torch.maximum(top, maxima)
                alpha = torch.exp(top - new_top)
                total = total * alpha
                acc = acc * alpha[:, None]
                top = new_top
            x = s - top[:, None]
            if vnni:
                p = _exp_bf16(x)
                acc = acc + _dot_nn(p.to(q.dtype), v, vnni)
            else:
                p = torch.exp(x)
                acc = acc + _dot_nn(p, v, vnni)
            total = total + p.sum(-1)
        obuf[w, hk, :, :] = acc / (total[:, None] + 1.0e-37)
        mbuf[w, hk, :] = top
        lbuf[w, hk, :] = total
    hl.barrier()
    for t, h in hl.grid([T, H]):
        w0 = tok[t, 0]
        r = tok[t, 1] * group + h % group
        kh = h // group
        if nsplit == 1 and not use_sink:
            out[t, h, :] = obuf[w0, kh, r, :].to(out.dtype)
        else:
            mx = mbuf[w0, kh, r]
            if nsplit > 1:  # (an empty static_range fails in Helion's type propagation)
                for s in hl.static_range(1, nsplit):
                    mx = torch.maximum(mx, mbuf[w0 + s, kh, r])
            if use_sink:
                sink = sinks[h]
                mx = torch.maximum(mx, sink)
            num = hl.zeros([D], dtype=torch.float32)
            den = hl.zeros([], dtype=torch.float32)
            for s in hl.static_range(nsplit):
                wgt = lbuf[w0 + s, kh, r] * torch.exp(mbuf[w0 + s, kh, r] - mx)
                num = num + obuf[w0 + s, kh, r, :] * wgt
                den = den + wgt
            if use_sink:
                den = den + torch.exp(sink - mx)
            out[t, h, :] = (num / (den + 1.0e-37)).to(out.dtype)
    return out


_FAR = 1 << 30


def _case():
    g = torch.Generator().manual_seed(0)
    h, hk, d, bs, ql, kl = 8, 2, 96, 128, 40, 300
    q = torch.randn(ql, h, d, generator=g).to(torch.bfloat16)
    k = torch.randn(kl, hk, d, generator=g).clamp(-1, 1).to(torch.float8_e4m3fn)
    v = torch.randn(kl, hk, d, generator=g).clamp(-1, 1).to(torch.float8_e4m3fn)
    nb = -(-kl // bs)
    kpad = torch.zeros(nb * bs, hk, d, dtype=torch.float8_e4m3fn)
    vpad = torch.zeros_like(kpad)
    kpad[:kl], vpad[:kl] = k, v
    # Block b of the request at cache block nb - 1 - b; K column-major [D, BS] per block.
    order = list(range(nb - 1, -1, -1))
    kc = (
        kpad.view(nb, bs, hk, d)
        .permute(0, 2, 3, 1)[order]
        .contiguous()
        .view(torch.uint8)
    )
    vc = (
        vpad.view(nb, bs, hk, d)
        .permute(0, 2, 1, 3)[order]
        .contiguous()
        .view(torch.uint8)
    )
    bt = torch.tensor([order], dtype=torch.int32)
    q_tile, group = 16, h // hk
    work, tok = [], []
    for b in range(0, ql, q_tile):
        qe = min(ql, b + q_tile)
        p_first, p_last = kl - ql + b, kl - ql + qe - 1
        hi = min(kl, p_last + 1)
        work.append((0, b, qe, kl, p_first, 0, -(-hi // bs), -_FAR, 0))
        tok += [(len(work) - 1, i) for i in range(qe - b)]
    work = torch.tensor(work, dtype=torch.int32)
    tok = torch.tensor(tok, dtype=torch.int32)
    rows = q_tile * group
    w = work.size(0)
    args = [
        q.reshape(ql * h, d),
        kc,
        vc,
        bt,
        work,
        tok,
        torch.zeros(1),
        torch.zeros(1),
        torch.empty(ql, h, d, dtype=torch.bfloat16),
        torch.empty(w, hk, rows, d),
        torch.empty(w, hk, rows),
        torch.empty(w, hk, rows),
    ]
    consts = {
        "scale": d**-0.5,
        "softcap": 0.0,
        "group": group,
        "q_tile": q_tile,
        "nsplit": 1,
        "block": bs,
        "nsub": 1,
        "k_row0": 0,
        "v_row0": 0,
        "vnni": False,
        "use_alibi": False,
        "use_sink": False,
        "fp8": 1,
        "k_scale": 1.0,
        "v_scale": 1.0,
        "k_cols": True,
    }
    # f64 causal attention over the decoded caches.
    qq = q.double() * d**-0.5
    kk = k.double().repeat_interleave(group, 1)
    vv = v.double().repeat_interleave(group, 1)
    s = torch.einsum("qhd,khd->hqk", qq, kk)
    s.masked_fill_(
        torch.triu(torch.ones(ql, kl), diagonal=kl - ql + 1).bool(), float("-inf")
    )
    want = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv)
    return args, consts, want


def test_paged_attention_vec_fp8_compiles_and_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HELION_MLIR_COMPILE_TIMEOUT", "100")
    args, consts, want = _case()
    kernel = helion.kernel(
        _paged_attention, backend="mlir", config=helion.Config(block_sizes=[])
    )
    out = kernel(*args, *[hl.constexpr(c) for c in consts.values()])
    torch.testing.assert_close(out.double(), want, atol=1.5e-2, rtol=1e-2)
