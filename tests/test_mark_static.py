"""``torch._dynamo.mark_static`` dims of ``static_shapes=False`` kernels are static
sizes of the compile, as ``hl.specialize`` makes them; the other dims stay runtime
sizes."""

from __future__ import annotations

import helion
import helion.language as hl
import torch

from helion_mlir_backend._compiler import native
from helion_mlir_backend._compiler.mlir import driver


def _cfg(*block_sizes: int) -> helion.Config:
    return helion.Config(block_sizes=list(block_sizes))


def _entry_shapes(
    kernel: helion.Kernel, args: tuple[object, ...]
) -> list[tuple[int, ...]]:
    seen: list[object] = []
    original = driver.call_entry

    def spy(entry, values, sizes=None):
        seen.append(entry)
        return original(entry, values, sizes)

    driver.call_entry = spy
    try:
        native.set_native_call(False)
        kernel(*args)
    finally:
        native.set_native_call(True)
        driver.call_entry = original
    return [arg.shape for arg in seen[-1].args if arg.role != "scalar"]


def test_mark_static_makes_static_dims() -> None:
    @helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
    def plus_one(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tm, tn in hl.tile(x.size()):
            out[tm, tn] = x[tm, tn] + 1.0
        return out

    x = torch.randn(6, 48)
    torch._dynamo.mark_static(x, 1)
    assert _entry_shapes(plus_one, (x,))[0] == (-1, 48)
    # Another static size: its own compile, right.
    y = torch.randn(6, 40)
    torch._dynamo.mark_static(y, 1)
    assert torch.equal(plus_one(y), y + 1.0)
    # Unmarked: both dims runtime sizes.
    z = torch.randn(5, 24)
    assert _entry_shapes(plus_one, (z,))[0] == (-1, -1)
