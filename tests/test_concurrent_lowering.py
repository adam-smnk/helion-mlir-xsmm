"""Kernels compiled by several threads at a time. filelock, which torch loads, refuses a
fork while another thread is inside one; two threads that loaded a dialect into the
shared MLIR context at once aborted the process."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import os
import sys
import threading
import time
from typing import TYPE_CHECKING
import warnings

import filelock  # noqa: F401 (installs its fork check)
import helion
from helion._compiler import device_ir
import helion.language as hl
from lighthouse.dialects import register_and_load
from mlir import ir
import pytest
import torch
import torch._inductor.lowering as inductor_lowering
import torch.fx.experimental._config

from helion_mlir_backend._compiler import execution
from helion_mlir_backend._compiler.mlir.codegen import MLIRModuleBuilder
from helion_mlir_backend._compiler.mlir.codegen import _get_shared_mlir_context
from helion_mlir_backend._compiler.mlir.support.compile_lock import compile_lock
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect

if TYPE_CHECKING:
    from collections.abc import Callable

THREADS = 8
REFUSED = "os.fork is unsafe while filelock is changing descriptor ownership"


class _Nothing:
    """A target whose lowering does nothing: only its process is left."""

    def lowering(self, *_: object) -> _Nothing:
        return self

    def enter_lowering_child(self) -> None:
        pass

    def apply(self, module: ir.Module) -> ir.Module:
        return module


def _lower() -> None:
    with ir.Context():
        module = ir.Module.parse("module {}")
        execution._lower(module, "entry", _Nothing(), "pipeline")


def _together(call: object, threads: int = THREADS) -> None:
    """``call(i)`` in ``threads`` threads that start at once."""
    barrier = threading.Barrier(threads)

    def run(i: int) -> None:
        barrier.wait()
        call(i)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(run, range(threads)))


@pytest.mark.isolated
def test_forks_of_several_threads() -> None:
    def lower(_: int) -> None:
        for _ in range(3):
            _lower()

    _together(lower)


@pytest.mark.isolated
def test_first_lowerings_of_several_threads() -> None:
    """Their dialects are loaded once into the context they share."""
    # The modules they import, so that the threads don't wait for each other there.
    with ir.Context():
        register_and_load()
        HelionTransformDialect.load()
    with ir.Context() as context:
        context.enable_multithreading(False)
        modules = [
            ir.Module.parse(f"func.func @f{i}() {{ return }}") for i in range(THREADS)
        ]
    _together(lambda i: execution.lower_entry(modules[i], f"f{i}", pipeline="scalar"))


@pytest.mark.isolated
def test_threads_share_one_context() -> None:
    found: list[ir.Context] = []
    _together(lambda _: found.append(_get_shared_mlir_context()))
    assert len({id(context) for context in found}) == 1


class _Alone:
    """Records how many threads were in the wrapped functions at once."""

    def __init__(self) -> None:
        self.inside: list[int] = []
        self.most = 0

    def __call__(self, function: Callable[..., object]) -> Callable[..., object]:
        def wrapped(*args: object, **kwargs: object) -> object:
            self.inside.append(threading.get_ident())
            self.most = max(self.most, len(set(self.inside)))
            time.sleep(0.005)
            try:
                return function(*args, **kwargs)
            finally:
                self.inside.remove(threading.get_ident())

        return wrapped


def _scaling(factor: int) -> helion.Kernel:
    @helion.kernel(
        backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16])
    )
    def scale(x: torch.Tensor, by: hl.constexpr) -> torch.Tensor:
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            out[t] = x[t] * by
        return out

    return lambda x: scale(x, hl.constexpr(factor))


@pytest.mark.isolated(timeout=120)
def test_first_calls_of_several_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: one thread's trace put its node metadata into another's, and Helion's
    lowerings stayed in Inductor's table. Tracing and building take turns; the lowering
    processes overlap."""

    def patched() -> tuple[object, ...]:
        check = torch.fx.experimental._config.skip_dtype_check_in_meta_registrations
        ours = [f for f in warnings.filters if "multi-threaded" in str(f[1])]
        return dict(inductor_lowering.lowerings), check, ours

    alone, lowering = _Alone(), _Alone()
    trace = alone(device_ir.lower_to_device_ir)
    monkeypatch.setattr(device_ir, "lower_to_device_ir", trace)
    build = alone(MLIRModuleBuilder._build_phase_function)
    monkeypatch.setattr(
        MLIRModuleBuilder, "_build_phase_function", lambda *args: build(*args)
    )
    lower = lowering(execution._lower)
    monkeypatch.setattr(execution, "_lower", lower)
    kernels = [_scaling(i + 2) for i in range(THREADS)]
    x = torch.arange(32.0)

    def call(i: int) -> None:
        assert torch.equal(kernels[i](x), x * (i + 2))

    before = patched()
    _together(call)
    assert patched() == before
    assert alone.most == 1
    assert lowering.most > 1


class _Fork:
    """Raises ``message`` for the next ``times`` forks of this process. The hook stays:
    only for isolated tests."""

    def __init__(self, message: str, times: int) -> None:
        self.message, self.times = message, times
        sys.addaudithook(self)

    def __call__(self, event: str, _: object) -> None:
        if event == "os.fork" and self.times:
            self.times -= 1
            raise RuntimeError(self.message)


def _open_files() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.mark.isolated
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_refused_forks_are_retried() -> None:
    _lower()
    before = _open_files()
    fork = _Fork(REFUSED, times=3)
    _lower()
    assert fork.times == 0
    assert _open_files() == before


@pytest.mark.isolated
def test_retries_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(execution, "_FORK_RETRY_SECONDS", 0.05)
    _Fork(REFUSED, times=-1)
    with pytest.raises(RuntimeError, match="os.fork is unsafe"):
        _lower()


@pytest.mark.isolated
def test_other_errors_of_a_fork_pass() -> None:
    fork = _Fork("no", times=2)
    with pytest.raises(RuntimeError, match="^no$"):
        _lower()
    assert fork.times == 1


@pytest.mark.isolated(timeout=60)
def test_forked_process_compiles() -> None:
    """A fork while another thread holds the lock, e.g. of a DataLoader worker."""
    worker = multiprocessing.get_context("fork").Process(target=_lower)
    held, done = threading.Event(), threading.Event()

    def hold() -> None:
        with compile_lock():
            held.set()
            done.wait()

    with ThreadPoolExecutor(1) as pool:
        pool.submit(hold)
        held.wait()
        worker.start()
        worker.join(30)
        done.set()
    if worker.exitcode is None:
        worker.kill()
    assert worker.exitcode == 0
