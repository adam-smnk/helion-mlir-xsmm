"""The lock of the parts of a compile that use state the process has once:

- Helion's tracing and building the module, which enter ``torch.fx``'s metadata of the
  current node: another thread's would get into this one's nodes;
- what Helion patches in torch while it traces (Inductor's table of lowerings, a check of
  meta functions): of two threads, the last to finish would restore the other's patch;
- the shared MLIR context: creating it, and loading dialects into it (a check and then a
  load, so two threads could load one twice, which aborts);
- forking the lowering process, which copies that context, with a warning filtered.

It isn't held while that process runs, so kernels are lowered at the same time. Without
one (no compile timeout) it is held for the whole lowering, which loads dialects as it
goes. Every other use of the context is single calls into MLIR, which hold the GIL.
Bindings from llvm-project f2f65acafb421 on (the wheel lighthouse pins since 46e5b44)
release it while passes run and engines are created, so those hold the lock too: another
thread loading a dialect while a pass runs aborts the process ("Loading a dynamic dialect
... while in a multi-threaded execution context").

Nothing that holds it waits for another thread, and a thread may take it again: building
a module does, for the context. A trace can't start another compile, which Helion
refuses."""

from __future__ import annotations

import os
import threading

_lock = threading.RLock()


def compile_lock() -> threading.RLock:
    return _lock


def _renew() -> None:
    global _lock
    _lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    # In a forked process that compiles (e.g. a DataLoader worker), nobody would release
    # the lock another thread of the parent held.
    os.register_at_fork(after_in_child=_renew)
