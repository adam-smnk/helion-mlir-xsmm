"""Native calls of XPU kernels on torch's queue (``HELION_MLIR_XPU_TORCH_QUEUE``).

A planned kernel runs as a native ``KernelRun``: the arguments are checked
against the plan (XPU tensors of the plan's device, dtypes, sizes, strides),
the host code's ``torch._check`` of tied runtime sizes per call, and torch's
current stream against the runtime's queue. Any other call takes the Python
run. Without the torch queue, XPU calls stay on the Python run."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

import helion_mlir_backend
from helion_mlir_backend._compiler import call_trace
from helion_mlir_backend._compiler import native

DEVICE = "xpu"
BF16 = torch.bfloat16
ROWS = helion.Config(block_sizes=[1, 256])
# KernelRun refusal kinds (native/call.cpp Refusal).
ARGUMENT, HOOKS, QUEUE = 3, 2, 6

pytestmark = [
    pytest.mark.xpu_runtime,
    pytest.mark.isolated,
    pytest.mark.skipif(
        native.module() is None, reason="the native extension could not be built"
    ),
]


def add_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    hl.specialize(y.size(1))  # no runtime size in a last dim on the XPU
    torch._check(y.size(0) == m)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] + y[tm, tn]
    return out


@pytest.fixture
def torch_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELION_MLIR_XPU_TORCH_QUEUE", "1")
    helion_mlir_backend.set_native_call(True)


def _kernel(static: bool) -> helion.Kernel:
    return helion.kernel(add_rows, backend="mlir", static_shapes=static, config=ROWS)


def _args(m: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.randn(m, 256, dtype=BF16, device=DEVICE),
        torch.randn(m, 256, dtype=BF16, device=DEVICE),
    )


def _run(kernel: helion.Kernel, args: tuple[object, ...]) -> object:
    return kernel.bind(args)._run


@pytest.mark.parametrize("static", [True, False], ids=["static", "runtime_rows"])
def test_native_and_python_runs_agree_bit_for_bit(torch_queue, static: bool) -> None:
    kernel = _kernel(static)
    rows = (3,) * 4 if static else (3, 2, 17, 3)  # no 1: a bound kernel of its own
    for m in rows:
        x, y = _args(m)
        kernel(x, y)
    run = _run(kernel, (x, y))
    assert type(run).__name__ == "KernelRun" and run.planned
    assert run.native_calls == len(rows) - 1
    for m in rows[:2]:
        x, y = _args(m)
        native_out = run(x, y)
        python_out = run.general(x, y)
        torch.xpu.synchronize()
        assert torch.equal(native_out.view(torch.int16), python_out.view(torch.int16))
        assert torch.equal(native_out.cpu(), (x.float() + y.float()).to(BF16).cpu())
    assert run.refusals == (0,) * 7


def test_broken_host_tie_takes_python_run_which_raises(torch_queue) -> None:
    kernel = _kernel(static=False)
    for m in (4, 5):
        kernel(*_args(m))
    run = _run(kernel, _args(4))
    before = run.native_calls
    x, _ = _args(4)
    _, y = _args(6)
    assert run.check(x, y) == (ARGUMENT, 0)  # the tie's second side: x's rows
    with pytest.raises(RuntimeError):
        run(x, y)
    assert run.native_calls == before
    assert run.last_refusal == (ARGUMENT, 0)


def test_arguments_the_plan_does_not_take_are_refused(torch_queue) -> None:
    kernel = _kernel(static=True)
    x, y = _args(8)
    kernel(x, y)
    run = _run(kernel, (x, y))
    assert run.planned and run.check(x, y) is None
    assert run.check(x.cpu(), y) == (ARGUMENT, 0)
    assert run.check(x, y.float()) == (ARGUMENT, 1)
    wide = torch.randn(8, 512, dtype=BF16, device=DEVICE)
    assert run.check(x, wide[:, :256]) == (ARGUMENT, 1)  # strides
    assert run.check(x, _args(9)[1]) == (ARGUMENT, 1)  # sizes


def test_another_stream_is_refused_once_then_native(torch_queue) -> None:
    kernel = _kernel(static=True)
    x, y = _args(8)
    kernel(x, y)
    kernel(x, y)
    run = _run(kernel, (x, y))
    before = run.native_calls
    stream = torch.xpu.Stream()
    with torch.xpu.stream(stream):
        first = kernel(x, y)
        assert run.last_refusal == (QUEUE, -1)
        second = kernel(x, y)
        stream.synchronize()
    assert run.native_calls == before + 1
    assert torch.equal(first.cpu(), second.cpu())


def test_without_torch_queue_calls_stay_on_python_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HELION_MLIR_XPU_TORCH_QUEUE", raising=False)
    kernel = _kernel(static=True)
    x, y = _args(8)
    kernel(x, y)
    kernel(x, y)
    torch.xpu.synchronize()
    assert type(_run(kernel, (x, y))).__name__ != "KernelRun"
    assert "no native call path" in str(call_trace.explain(kernel, x, y))


def test_a_replaced_prepare_hook_takes_python_run(torch_queue) -> None:
    """Regression: the hook native calls stand for is XpuTarget's own, not
    whatever the class holds now (test_in_place_calls_wait_for_the_stream
    with the torch queue)."""
    from unittest import mock

    from helion_mlir_backend._compiler.targets.xpu import XpuTarget

    kernel = _kernel(static=True)
    x, y = _args(8)
    kernel(x, y)
    run = _run(kernel, (x, y))
    with mock.patch.object(
        XpuTarget, "prepare_call", autospec=True, side_effect=XpuTarget.prepare_call
    ) as prepare:
        out = kernel(x, y)
    torch.xpu.synchronize()
    assert prepare.call_count == 1
    assert run.last_refusal == (HOOKS, -1)
    assert torch.equal(out.cpu(), (x.float() + y.float()).to(BF16).cpu())


def test_native_call_off_switch(torch_queue) -> None:
    kernel = _kernel(static=True)
    x, y = _args(8)
    kernel(x, y)
    run = _run(kernel, (x, y))
    helion_mlir_backend.set_native_call(False)
    try:
        before = run.native_calls
        out = kernel(x, y)
        torch.xpu.synchronize()
        assert run.native_calls == before
        assert torch.equal(out.cpu(), (x.float() + y.float()).to(BF16).cpu())
    finally:
        helion_mlir_backend.set_native_call(True)


def _kv_write_qkv(
    qkv: torch.Tensor, kv: torch.Tensor, slot_mapping: torch.Tensor, hq: hl.constexpr
) -> None:
    """AI-bench's vLLM KV-cache write (``vllm_attn._kv_write_qkv`` at aib 6643612):
    a runtime token count tied to the slot mapping's by a host ``torch._check``."""
    tokens = qkv.size(0)
    hl.specialize(qkv.size(1))
    d = hl.specialize(qkv.size(2))
    hl.specialize(kv.size(0))
    block_size = hl.specialize(kv.size(1))
    hkv = hl.specialize(kv.size(2))
    hl.specialize(kv.size(3))
    torch._check(slot_mapping.size(0) == tokens)
    for t in hl.grid(tokens):
        s = slot_mapping[t]
        if s >= 0:
            kv[s // block_size, s % block_size, :, :d] = qkv[t, hq : hq + hkv, :]
            kv[s // block_size, s % block_size, :, d:] = qkv[t, hq + hkv :, :]


def test_vllm_kv_write_runs_natively(torch_queue) -> None:
    """The kernel as vLLM serving calls it (Llama-3.2-1B heads: 32 Q, 8 KV, 64
    wide; 64-row blocks): native at every token count, bit for bit the Python
    run's cache, and a slot mapping of another length raises."""
    hq, hkv, d, blocks, block = 32, 8, 64, 4, 64
    kernel = helion.kernel(
        _kv_write_qkv, backend="mlir", static_shapes=False, config=helion.Config()
    )

    def args(t: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        qkv = torch.randn(t, hq + 2 * hkv, d, generator=g).to(BF16).to(DEVICE)
        slots = torch.randperm(blocks * block, generator=g)[:t]
        slots[::3] = -1  # padding tokens: no write
        return qkv, slots.to(DEVICE)

    kv = torch.zeros(blocks, block, hkv, 2 * d, dtype=BF16, device=DEVICE)
    const = hl.constexpr(hq)
    for t in (5, 2, 17):  # no 1: a bound kernel of its own
        qkv, slots = args(t, 0)
        kernel(qkv, kv, slots, const)
    run = _run(kernel, (qkv, kv, slots, const))
    assert type(run).__name__ == "KernelRun" and run.planned
    assert run.native_calls == 2
    for t in (3, 32):
        qkv, slots = args(t, t)
        native_kv, python_kv = kv.clone(), kv.clone()
        run(qkv, native_kv, slots, hl.constexpr(hq))
        run.general(qkv, python_kv, slots, hl.constexpr(hq))
        torch.xpu.synchronize()
        assert torch.equal(native_kv.view(torch.int16), python_kv.view(torch.int16))
        want = kv.clone().cpu()
        for i, s in enumerate(slots.tolist()):
            if s >= 0:
                rows = qkv[i, hq:].cpu().reshape(2, hkv, d)
                want[s // block, s % block] = torch.cat((rows[0], rows[1]), dim=-1)
        assert torch.equal(native_kv.cpu(), want)
    assert run.native_calls == 4 and run.refusals == (0,) * 7
    qkv, slots = args(4, 1)
    assert run.check(qkv, kv, slots[:3], const) == (ARGUMENT, 0)
    with pytest.raises(RuntimeError):
        run(qkv, kv, slots[:3], const)
    assert run.native_calls == 4 and run.last_refusal == (ARGUMENT, 0)
