"""Kernels whose token count (rows) is a runtime size: ``static_shapes=False``, every
other dim fixed by ``hl.specialize``, in-place outputs' rows tied to the token count
by ``torch._check`` (the forms of AI-bench's ``helion_mlir_xpu_utils.vllm_rt``)."""

from __future__ import annotations

import helion.language as hl
import torch

F32 = torch.float32


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    k = hl.specialize(k)
    n = hl.specialize(weight.size(0))
    hl.specialize(weight.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], weight[tn, tk].T)
        out[tm, tn] = acc.to(x.dtype)
    return out


def linear_into(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """:func:`linear` into ``out``, whose rows are tied to ``x``'s."""
    m, k = x.size()
    k = hl.specialize(k)
    n = hl.specialize(weight.size(0))
    hl.specialize(weight.size(1))
    hl.specialize(out.size(1))
    torch._check(out.size(0) == m)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], weight[tn, tk].T)
        out[tm, tn] = acc.to(x.dtype)
    return out


def linear_into_untied(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """:func:`linear_into` without the tie: ``out``'s rows are a runtime size of
    their own, so the store is clamped to them."""
    m, k = x.size()
    k = hl.specialize(k)
    n = hl.specialize(weight.size(0))
    hl.specialize(weight.size(1))
    hl.specialize(out.size(1))
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], weight[tn, tk].T)
        out[tm, tn] = acc.to(x.dtype)
    return out


def rows_scale(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out = 2 x`` of runtime-sized rows and columns."""
    torch._check(out.size(0) == x.size(0))
    torch._check(out.size(1) == x.size(1))
    for tile in hl.tile(x.shape):
        out[tile] = x[tile] * 2.0
    return out


def silu_and_mul(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    t, _, d = x.shape
    d = hl.specialize(d)
    hl.specialize(x.size(1))
    hl.specialize(out.size(1))
    hl.specialize(out.size(2))
    torch._check(out.size(0) == t)
    for tile_t, tile_d in hl.tile([t, d]):
        g = x[tile_t, 0, tile_d].to(torch.float32)
        u = x[tile_t, 1, tile_d].to(torch.float32)
        a = (g / (1.0 + torch.exp(-g))).to(out.dtype).to(torch.float32)
        out[tile_t, 0, tile_d] = (a * u).to(out.dtype)
    return out


def fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, w: torch.Tensor, eps: hl.constexpr
) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    hl.specialize(residual.size(1))
    hl.specialize(w.size(0))
    torch._check(residual.size(0) == m)
    for tile_m in hl.tile(m):
        z = x[tile_m, :].to(torch.float32) + residual[tile_m, :].to(torch.float32)
        residual[tile_m, :] = z.to(x.dtype)
        inv = torch.rsqrt(torch.sum(z * z, dim=-1, keepdim=True) / n + eps)
        x[tile_m, :] = (z * inv * w[None, :].to(torch.float32)).to(x.dtype)
    return x


def rope(
    x4: torch.Tensor,
    positions: torch.Tensor,
    cache3: torch.Tensor,
    heads: hl.constexpr,
) -> torch.Tensor:
    tokens = x4.shape[0]
    half = hl.specialize(x4.shape[3])
    hl.specialize(x4.size(1))
    hl.specialize(x4.size(2))
    hl.specialize(cache3.size(0))
    hl.specialize(cache3.size(1))
    hl.specialize(cache3.size(2))
    torch._check(positions.size(0) == tokens)
    for t, h, d in hl.tile([tokens, heads, half]):
        p = positions[t]
        c = cache3[p, 0, d].to(F32)[:, None, :]
        s = cache3[p, 1, d].to(F32)[:, None, :]
        a = x4[t, h, 0, d].to(F32)
        b = x4[t, h, 1, d].to(F32)
        x4[t, h, 0, d] = (a * c - b * s).to(x4.dtype)
        x4[t, h, 1, d] = (b * c + a * s).to(x4.dtype)
    return x4
