"""XPU kernels on torch's queue (``HELION_MLIR_XPU_TORCH_QUEUE=1``): the JIT engine's GPU
runtime functions (``mgpu*``) come from :file:`xpu_torch_queue.cpp` instead of MLIR's
``libmlir_levelzero_runtime.so``. That runtime appends the kernels to the Level Zero
immediate command list behind torch's current SYCL queue, in torch's context: they
run in order with torch's work, so a call neither waits for torch's stream nor
synchronizes after its launches, and the host runs ahead of the GPU as with torch's
own ops (vLLM's decode steps: no host sync per kernel).

The library is built on first use with the host C++ compiler (``CXX``, else ``g++``)
against the SYCL headers and runtime of torch's environment and Level Zero's loader
(``CPATH``/``LIBRARY_PATH`` of the GPU stack), into ``HELION_MLIR_XPU_RUNTIME_DIR``
(default: a directory under the system temp dir), named by a hash of the source and
the environment, so a rebuild never overwrites another's library."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

ENV = "HELION_MLIR_XPU_TORCH_QUEUE"
_SOURCE = Path(__file__).with_name("xpu_torch_queue.cpp")


def enabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() in ("1", "true", "yes", "on")


@functools.cache
def library() -> str:
    """The built runtime library's path (built if missing)."""
    prefix = Path(sys.prefix)
    cxx = os.environ.get("CXX", "g++")
    source = _SOURCE.read_bytes()
    key = hashlib.sha256(source + f"{cxx}|{prefix}".encode()).hexdigest()[:16]
    root = Path(
        os.environ.get("HELION_MLIR_XPU_RUNTIME_DIR")
        or Path(tempfile.gettempdir()) / f"helion-mlir-xpu-runtime-{os.getuid()}"
    )
    path = root / f"libhmd_torch_queue_{key}.so"
    if path.is_file():
        return str(path)
    root.mkdir(parents=True, exist_ok=True)
    partial = root / f".{path.name}.{os.getpid()}"
    command = [
        cxx, "-std=c++17", "-O2", "-shared", "-fPIC", "-w",
        "-DSYCL_DISABLE_FSYCL_SYCLHPP_WARNING",
        f"-I{prefix / 'include'}", str(_SOURCE), "-o", str(partial),
        f"-L{prefix / 'lib'}", "-lsycl", "-lze_loader", f"-Wl,-rpath,{prefix / 'lib'}",
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"building the torch-queue XPU runtime failed ({' '.join(command)}):\n"
            + result.stderr[-4000:]
        )
    partial.replace(path)
    return str(path)


@functools.cache
def _handle() -> ctypes.CDLL:
    lib = ctypes.CDLL(library())
    lib.hmdSetQueueKey.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
    lib.hmdSetQueueKey.restype = ctypes.c_int
    lib.hmdSynchronize.restype = None
    return lib


def queue_check_address() -> int:
    """The address of ``int hmdIsQueue(int64 device, int64 stream id)``: whether
    kernels launch on that torch stream (for the native call path)."""
    return ctypes.cast(_handle().hmdIsQueue, ctypes.c_void_p).value or 0


def synchronize() -> None:
    """Wait on the host for the queue's command list (``zeCommandListHostSynchronize``),
    which also writes the printf output of the kernels it ran."""
    _handle().hmdSynchronize()


def set_queue(device_index: int) -> None:
    """Launch on torch's current queue of the device (cheap when it is unchanged)."""
    stream = torch.xpu.current_stream(device_index)
    if _handle().hmdSetQueueKey(stream.sycl_queue, device_index, stream.stream_id) != 0:
        raise RuntimeError(
            f"{ENV}: torch's queue has no Level Zero immediate command list"
        )
