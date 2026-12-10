"""Tensors of no elements on the native call paths.

A kernel call with a tensor of no elements (a grid over zero rows) runs natively
like any other: the kernel gets a zeroed stand-in of the tensor's sizes, each at
least 1, as the Python paths pass, and accesses none of its elements. Static
entries with an empty dim and runtime sizes of 0 both take the native run.
"""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

import helion_mlir_backend
from helion_mlir_backend._compiler import native

needs_native = pytest.mark.skipif(
    native.module() is None, reason="the native extension could not be built"
)


def _write_groups(
    xg: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    bad: torch.Tensor,
    block: hl.constexpr,
    row0: hl.constexpr,
    kind: hl.constexpr,
) -> torch.Tensor:
    """AI-bench's ``vllm_paged_attention._write_groups`` (attn branch
    ``bc4aab6``): VNNI K/V cache writes of whole groups of ``G`` tokens with
    consecutive slots; other groups are flagged in ``bad``."""
    N, G, HK, D = xg.shape
    hl.specialize(G)
    hl.specialize(D)
    for h, i in hl.grid([HK, N]):
        sl = slots[i, :]
        s0 = slots[i, 0]
        gap = torch.amax(torch.abs(sl - s0 - hl.arange(G)))
        whole = (s0 >= 0) & (s0 % G == 0) & (gap == 0)
        bad[h, i] = torch.where(whole, 0, 1).to(bad.dtype)
        if whole:
            b = s0 // block
            r = s0 % block
            x = xg[i, :, h, :]
            if kind == 2:  # _VNNI_K (else _VNNI_V)
                k = x.reshape(G, D // 2, 2).permute(1, 0, 2).reshape(D // 2, 2 * G)
                cache[b, h, row0 : row0 + D // 2, r // G, :] = k.to(cache.dtype)
            else:
                v = x.reshape(G // 2, 2, D).permute(0, 2, 1).reshape(G * D)
                cache[b, h, row0 + r // G, :] = v.to(cache.dtype)
    return cache


write_groups = helion.kernel(
    _write_groups, backend="mlir", config=helion.Config(block_sizes=[])
)


def _vnni_k_args(groups: int) -> tuple[torch.Tensor, ...]:
    """A decode step's K write (T=1, so no whole group): tokens ``[0, 16, 8,
    64]``, the K cache of 4 blocks of 128 tokens as ``[NB, HK, D/2, BS/16,
    32]``, slots ``[0, 16]`` and flags ``[HK, 1]``, as reshape_and_cache made
    them (bf16, head dim 64)."""
    g, hk, d, nb, bs = 16, 8, 64, 4, 128
    xg = torch.randn(groups, g, hk, d).to(torch.bfloat16)
    cache = torch.zeros(nb, hk, d // 2, bs // g, 2 * g, dtype=torch.bfloat16)
    slots = torch.arange(groups * g, dtype=torch.int64).view(groups, g)
    bad = torch.zeros(hk, max(groups, 1), dtype=torch.int32)
    return xg, cache, slots, bad


@needs_native
def test_zero_groups_write_runs_natively() -> None:
    """Regression: the prepared call of a decode step's group write (no whole
    group: ``slots`` ``[0, 16]``) had no native run, the entry having an empty
    dim; each call took the Python run."""
    args = _vnni_k_args(0)
    bound = (hl.constexpr(128), hl.constexpr(0), hl.constexpr(2))
    everything = (*args, *bound)
    assert write_groups(*everything) is args[1]
    call = helion_mlir_backend.prepared_call(
        write_groups.bind(everything), everything, range(4), lambda *v: "fallback"
    )
    assert call is not None
    before = call.native_calls
    for _ in range(3):
        xg, cache, slots, bad = _vnni_k_args(0)
        bad.fill_(7)
        assert call(xg, cache, slots, bad) is cache
        assert not cache.any() and bool((bad == 7).all())
    assert call.native_calls == before + 3


@needs_native
def test_group_write_with_groups_unchanged() -> None:
    """The same kernel with whole groups writes them, natively from the second
    call (control for the empty case)."""
    args = _vnni_k_args(2)
    bound = (hl.constexpr(128), hl.constexpr(0), hl.constexpr(2))
    expected = write_groups(*args, *bound).clone()
    assert expected.any() and not args[3].any()
    run = write_groups.bind((*args, *bound))._run
    before = run.native_calls
    xg, cache, slots, bad = _vnni_k_args(2)
    xg.copy_(args[0])
    assert torch.equal(write_groups(xg, cache, slots, bad, *bound), expected)
    assert run.native_calls == before + 1


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[4, 4]))
def static_scale(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] * 2.0
    for tile in hl.tile(y.size(0)):
        y[tile] = y[tile] + 1.0
    return out


@needs_native
@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: torch.randn(0, 8), id="fresh"),
        # No elements, but a data pointer inside another tensor (not aligned).
        pytest.param(lambda: torch.randn(5, 8)[3:3], id="slice"),
    ],
)
def test_static_empty_dim_runs_natively(make) -> None:
    """A static kernel compiled for zero rows of ``x``: a grid over them runs
    nothing, the other grid runs; native from the second call."""
    y = torch.zeros(6)
    out = static_scale(make(), y)
    assert out.shape == (0, 8) and torch.equal(y, torch.ones(6))
    x = make()
    run = static_scale.bind((x, y))._run
    before = run.native_calls
    for step in range(2, 5):
        out = static_scale(make(), y)
        assert out.shape == (0, 8) and torch.equal(y, torch.full((6,), float(step)))
    assert run.native_calls == before + 3


@helion.kernel(
    backend="mlir", static_shapes=False, config=helion.Config(block_sizes=[4, 16])
)
def scale_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] * w[tn][None, :]
    return out


@needs_native
def test_runtime_zero_rows_run_natively() -> None:
    """A runtime row count of 0 after the plan: native, a fresh result of
    zero rows; rows again after it are right."""
    w = torch.randn(32)
    x = torch.randn(4, 32)
    assert torch.equal(scale_rows(x, w), x * w)
    run = scale_rows.bind((x, w))._run
    before = run.native_calls
    for m in (0, 3, 0, 9):
        x = torch.randn(m, 32)
        out = scale_rows(x, w)
        assert out.shape == (m, 32) and torch.equal(out, x * w)
    assert run.native_calls == before + 4
    assert run.refusals == (0, 0, 0, 0, 0, 0, 0)


def test_static_empty_dim_in_place_without_native(monkeypatch) -> None:
    """With the native paths off, the Python in-place call takes a static entry
    with an empty dim too (its stand-in): no general-path packing per call."""
    from helion_mlir_backend._compiler import execution

    y = torch.zeros(6)
    static_scale(torch.randn(5, 8)[3:3], y)
    helion_mlir_backend.set_native_call(False)
    try:

        def packed(*_):
            raise AssertionError("the general path packed the arguments")

        monkeypatch.setattr(execution, "_packed_args", packed)
        for step in range(2, 4):
            out = static_scale(torch.randn(5, 8)[3:3], y)
            assert out.shape == (0, 8)
            assert torch.equal(y, torch.full((6,), float(step)))
    finally:
        helion_mlir_backend.set_native_call(True)
