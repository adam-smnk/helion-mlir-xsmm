"""Compiles in a daemonic process, such as a worker of a multiprocessing pool or of a
serving engine: multiprocessing refuses such a process children, and the lowering runs
in a forked child under the compile timeout."""

from __future__ import annotations

import multiprocessing
import time
from typing import TYPE_CHECKING

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from helion_mlir_backend._compiler import execution
from helion_mlir_backend._compiler.mlir.support.errors import CompileTimeoutError

if TYPE_CHECKING:
    from collections.abc import Callable
    from multiprocessing.connection import Connection


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16])
)
def _scale(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t] = x[t] * 3.0
    return out


def _compile() -> str:
    x = torch.arange(40.0)
    return "ok" if torch.equal(_scale(x), x * 3.0) else "wrong result"


class _Hanging:
    """A target whose lowering does not end."""

    def lowering(self, *_: object) -> _Hanging:
        return self

    def enter_lowering_child(self) -> None:
        pass

    def apply(self, module: ir.Module) -> ir.Module:
        time.sleep(600)
        return module


def _hang() -> str:
    with ir.Context():
        module = ir.Module.parse("module {}")
        try:
            execution._lower(module, "entry", _Hanging(), "pipeline")
        except CompileTimeoutError:
            return "ok"
    return "no timeout"


def _send(call: Callable[[], str], sender: Connection) -> None:
    try:
        sender.send(call())
    except Exception as error:
        sender.send(f"{type(error).__name__}: {error}")


def _in_daemonic_process(call: Callable[[], str]) -> str:
    receiver, sender = multiprocessing.Pipe(duplex=False)
    worker = multiprocessing.get_context("fork").Process(
        target=_send, args=(call, sender), daemon=True
    )
    worker.start()
    sender.close()
    try:
        return receiver.recv() if receiver.poll(90) else "no answer"
    except EOFError:
        return "died"
    finally:
        worker.join(30)
        if worker.exitcode is None:
            worker.kill()
            worker.join()


@pytest.mark.isolated(timeout=180)
def test_compile_in_a_daemonic_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELION_MLIR_COMPILE_TIMEOUT", "60")
    result = _in_daemonic_process(_compile)
    assert result == "ok", result


@pytest.mark.isolated(timeout=180)
def test_timeout_in_a_daemonic_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELION_MLIR_COMPILE_TIMEOUT", "0.5")
    result = _in_daemonic_process(_hang)
    assert result == "ok", result
