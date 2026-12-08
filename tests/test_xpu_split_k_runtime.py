"""The split of a GEMM's K steps across subgroup groups (``xegpu_sg_tiles`` entries
``[sg_m, sg_n, sg_k]``) on the device: per row against float64, NaN-poisoned outputs,
the same bits again after other kernels ran (the partial tiles in SLM and their sum in
group order are deterministic), and only its own output written."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

pytestmark = [pytest.mark.xpu_runtime, pytest.mark.isolated]

F32 = torch.float32
_BOUND = 2**-7
"""Two roundings to bf16 of nearly the same value, doubled: as ``test_xpu_runtime``."""


@pytest.fixture(autouse=True)
def _full_lowering(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HELION_MLIR_TARGET", "HELION_MLIR_XPU_STOP_AT"):
        monkeypatch.delenv(name, raising=False)


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
        out[tm, tn] = acc.to(x.dtype)
    return out


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
        out[tm, tn] = acc.to(a.dtype)
    return out


def linear_residual(x: torch.Tensor, w: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
        out[tm, tn] = (acc + r[tm, tn].to(F32)).to(x.dtype)
    return out


def linear_onto(x: torch.Tensor, w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = c[tm, tn]
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
        out[tm, tn] = acc
    return out


def linear_into(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    n = w.size(0)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
        out[tm, tn] = acc.to(x.dtype)


def _kernel(
    fn: object, blocks: list[int], sg_tile: list[int], **more: object
) -> helion.Kernel:
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=blocks, xegpu_sg_tiles=[sg_tile], **more),
    )


def _randn(*shape: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=generator) * scale).bfloat16()


def _row_errors(out: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    errors = (out.double().cpu() - ref).abs()
    return errors.reshape(ref.shape[0], -1).max(-1).values / ref.abs().max()


def _poison(shape: torch.Size) -> None:
    block = torch.full(tuple(shape), float("nan"), dtype=torch.bfloat16, device="xpu")
    torch.xpu.synchronize()
    del block


def _noise() -> None:
    """Other kernels' registers and SLM: an unsplit GEMM and torch's own ops."""
    kernel = helion.kernel(
        linear,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[16, 64, 32]),
    )
    kernel(_randn(16, 256, seed=1).to("xpu"), _randn(128, 256, seed=2).to("xpu"))
    x = torch.randn(1024, 1024, device="xpu")
    (x * 2.0).exp().sum()
    torch.xpu.synchronize()


def _check(
    kernel: helion.Kernel, inputs: list[torch.Tensor], ref: torch.Tensor
) -> None:
    device_inputs = [t.to("xpu") for t in inputs]
    results = []
    for _ in range(2):
        _poison(ref.shape)
        out = kernel(*device_inputs)
        torch.xpu.synchronize()
        assert not out.isnan().any()
        errors = _row_errors(out, ref)
        assert errors.max() < _BOUND, f"worst row {errors.argmax()}: {errors.max()}"
        results.append(out.cpu())
        _noise()
    assert torch.equal(results[0].float(), results[1].float())


@pytest.mark.parametrize(
    ("m", "n", "k", "blocks", "sg_tile"),
    [
        (2, 512, 1024, [2, 64, 64], [2, 16, 32]),
        (16, 512, 1024, [16, 64, 128], [16, 16, 32]),
        (16, 512, 2048, [16, 64, 256], [16, 16, 32]),
        (8, 512, 1024, [8, 64, 256], [8, 16, 64]),
        (64, 256, 1024, [64, 64, 128], [32, 16, 64]),
        (128, 256, 512, [128, 64, 64], [64, 16, 32]),
    ],
    ids=["m2-s2", "m16-s4", "m16-s8", "m8-s4-k64", "m64-2x8-s2", "m128-2x4-s2"],
)
def test_linear_rows(
    m: int, n: int, k: int, blocks: list[int], sg_tile: list[int]
) -> None:
    x, w = _randn(m, k, seed=m + k), _randn(n, k, seed=n + k, scale=0.05)
    _check(_kernel(linear, blocks, sg_tile), [x, w], x.double() @ w.double().T)


def test_matmul_rows() -> None:
    a, b = _randn(16, 1024, seed=3), _randn(1024, 512, seed=4, scale=0.05)
    _check(
        _kernel(matmul, [16, 64, 128], [16, 16, 32]), [a, b], a.double() @ b.double()
    )


def test_residual_epilogue_rows() -> None:
    x, w, r = (
        _randn(16, 1024, seed=5),
        _randn(512, 1024, seed=6, scale=0.05),
        _randn(16, 512, seed=7),
    )
    ref = x.double() @ w.double().T + r.double()
    _check(_kernel(linear_residual, [16, 64, 128], [16, 16, 32]), [x, w, r], ref)


def test_accumulating_from_a_tile_counts_it_once() -> None:
    """Group 0 starts from ``c``'s tile, the others from zero: ``c`` is added once."""
    x, w = _randn(16, 1024, seed=8), _randn(512, 1024, seed=9, scale=0.05)
    c = torch.randn(16, 512, generator=torch.Generator().manual_seed(10)) * 4.0
    ref = c.double() + x.double() @ w.double().T
    kernel = _kernel(linear_onto, [16, 64, 128], [16, 16, 32])
    out = kernel(x.to("xpu"), w.to("xpu"), c.to("xpu"))
    torch.xpu.synchronize()
    errors = _row_errors(out, ref)
    # f32 output: only the sum's order differs from float64.
    assert errors.max() < 1e-5, f"worst row {errors.argmax()}: {errors.max()}"


def test_writes_only_its_output() -> None:
    m, n, k = 16, 512, 1024
    x, w = _randn(m, k, seed=11), _randn(n, k, seed=12, scale=0.05)
    ref = x.double() @ w.double().T
    buffer = torch.full(
        (m + 64, n + 128), float("nan"), dtype=torch.bfloat16, device="xpu"
    )
    kernel = helion.kernel(
        linear_into,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[16, 64, 128], xegpu_sg_tiles=[[16, 16, 32]]),
    )
    kernel(x.to("xpu"), w.to("xpu"), buffer[32 : 32 + m, 64 : 64 + n])
    torch.xpu.synchronize()
    host = buffer.cpu().float()
    outside = torch.ones_like(host, dtype=torch.bool)
    outside[32 : 32 + m, 64 : 64 + n] = False
    assert host[outside].isnan().all()
    inside = host[32 : 32 + m, 64 : 64 + n]
    assert not inside.isnan().any()
    assert _row_errors(inside, ref).max() < _BOUND
