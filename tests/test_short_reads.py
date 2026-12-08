"""Loads of a tensor dim shorter than the tile loop reading it read zeros past its
end (``slice_plan.tile_window``), as main's pad helpers rely on: ``pad_2d`` pads a
one-row input this way. A dim at least as long as the loop reads its first elements.

This is the backend's rule, not Helion's: Helion's reference mode broadcasts a dim
of one element over the loop and raises for other shorter sizes, and Helion's
Triton code reads past the end. The tests pin the rule on the native and Python
paths, for static and runtime sizes.
"""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

from helion_mlir_backend._compiler import native


def _add_row(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x + y[None, :]`` with ``y`` read by the tile loop over x's columns."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] + y[tn][None, :]
    return out


def _zero_read(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``y`` zero-padded, or cut, to x's columns, added to each row."""
    row = torch.zeros(x.shape[1])
    count = min(len(y), x.shape[1])
    row[:count] = y[:count]
    return x + row


@pytest.mark.parametrize("native_call", [True, False], ids=["native", "python"])
@pytest.mark.parametrize("static_shapes", [True, False], ids=["static", "dynamic"])
def test_shorter_dims_read_zeros_past_their_end(
    static_shapes: bool, native_call: bool
) -> None:
    native.set_native_call(native_call)
    try:
        k = helion.kernel(
            backend="mlir",
            static_shapes=static_shapes,
            config=helion.Config(block_sizes=[4, 16]),
        )(_add_row)
        x, y = torch.randn(6, 32), torch.randn(32)
        assert torch.equal(k(x, y), x + y)
        for size in (1, 16, 17, 64):
            for m in (1, 3):
                x, y = torch.randn(m, 32), torch.randn(size)
                assert torch.equal(k(x, y), _zero_read(x, y)), (size, m)
        if native_call and not static_shapes:
            # One bound kernel for every size, and its calls run natively.
            assert k.bind((x, y))._run.native_calls >= 7
    finally:
        native.set_native_call(True)
