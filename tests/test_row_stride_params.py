"""Runtime-size parameters whose rows are a fixed stride apart.

A ``static_shapes=False`` kernel first called with a tensor of runtime rows
held apart, each row dense (K of a fused QKV, ``[T, HK, D]`` of a
``[T, (H + 2 HK) D]`` tensor), takes such tensors in place: its entry memref
has a row stride given per call, so any tensor of dense rows held apart runs
natively; others (rows not dense, or overlapping) take the Python path,
which copies them.
"""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

from helion_mlir_backend._compiler import native

needs_native = pytest.mark.skipif(
    native.module() is None, reason="the native extension could not be built"
)

HK, D, H = 2, 16, 4
WIDTH = (H + 2 * HK) * D  # a fused QKV row: Q, K, V


def _cfg() -> helion.Config:
    return helion.Config(block_sizes=[])


def _new_kernels() -> tuple[helion.Kernel, helion.Kernel]:
    """Fresh kernels per test: the layout comes from a kernel's first call."""

    def double_rows(x: torch.Tensor) -> torch.Tensor:
        t, hk, d = x.shape
        hk = hl.specialize(hk)
        d = hl.specialize(d)
        out = torch.empty([t, hk, d], dtype=x.dtype, device=x.device)
        for i in hl.grid(t):
            out[i, :, :] = x[i, :, :] * 2.0
        return out

    def add_into(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        t, hk, d = x.shape
        hk = hl.specialize(hk)
        d = hl.specialize(d)
        hl.specialize(y.size(1))
        hl.specialize(y.size(2))
        for i in hl.grid(t):
            y[i, :, :] = y[i, :, :] + x[i, :, :]
        return y

    def make(fn: object) -> helion.Kernel:
        return helion.kernel(fn, backend="mlir", static_shapes=False, config=_cfg())

    return make(double_rows), make(add_into)


def _k(qkv: torch.Tensor) -> torch.Tensor:
    """K of a fused QKV: ``[T, HK, D]``, rows ``WIDTH`` apart."""
    return qkv[:, H * D : (H + HK) * D].view(-1, HK, D)


def _run(kernel: helion.Kernel, args: tuple[object, ...]) -> object:
    return kernel.bind(args)._run


@needs_native
def test_strided_rows_read_natively() -> None:
    double_rows, _ = _new_kernels()
    first = _k(torch.randn(5, WIDTH))
    assert torch.equal(double_rows(first), first * 2.0)
    run = _run(double_rows, (first,))
    assert run.planned
    before = run.native_calls
    for t in (3, 9, 1, 4):
        x = _k(torch.randn(t, WIDTH))
        out = double_rows(x)
        assert torch.equal(out, x * 2.0)
        assert torch.equal(out, run.general(x))
    assert run.native_calls == before + 4
    assert run.refusals == (0, 0, 0, 0, 0, 0, 0)


@needs_native
def test_strided_rows_written_in_place_natively() -> None:
    """A written parameter of that layout: written in place (the rest of the
    fused rows untouched), natively, bit for bit as the Python path."""
    _, add_into = _new_kernels()
    qkv = torch.randn(6, WIDTH)
    x = torch.randn(6, HK, D)
    add_into(x, _k(qkv))
    run = _run(add_into, (x, _k(qkv)))
    before = run.native_calls
    for t in (2, 7):
        qkv = torch.randn(t, WIDTH)
        expected = qkv.clone()
        x = torch.randn(t, HK, D)
        _k(expected).add_(x)
        twin = qkv.clone()
        result = add_into(x, _k(qkv))
        assert result.data_ptr() == _k(qkv).data_ptr()
        assert torch.equal(qkv, expected)
        run.general(x, _k(twin))
        assert torch.equal(twin, qkv)
    assert run.native_calls == before + 2


@needs_native
def test_any_row_stride_of_dense_rows_runs_natively() -> None:
    """The entry takes the row stride per call: rows another distance apart,
    or dense, run natively too."""
    double_rows, _ = _new_kernels()
    double_rows(_k(torch.randn(5, WIDTH)))
    run = _run(double_rows, (_k(torch.randn(5, WIDTH)),))
    before = run.native_calls
    wider = torch.randn(4, WIDTH + D)[:, H * D : (H + HK) * D].view(-1, HK, D)
    dense = torch.randn(4, HK, D)
    for x in (wider, dense):
        out = run(x)
        assert torch.equal(out, x * 2.0)
        assert torch.equal(out, run.general(x))
    assert run.native_calls == before + 2


@needs_native
def test_rows_not_dense_or_not_apart_are_refused() -> None:
    """Rows whose inner dims aren't dense, or rows closer than a row's size
    (overlapping), are refused natively and copied on the Python path."""
    double_rows, _ = _new_kernels()
    double_rows(_k(torch.randn(5, WIDTH)))
    run = _run(double_rows, (_k(torch.randn(5, WIDTH)),))
    before = run.native_calls
    sparse = torch.randn(4, HK, 2 * D)[:, :, ::2]
    overlapping = torch.randn(4 * D + HK * D).as_strided((4, HK, D), (D, D, 1))
    for x in (sparse, overlapping):
        assert torch.equal(run(x), x * 2.0)
        assert run.last_refusal[0] == 3  # the argument
    assert run.native_calls == before


@needs_native
def test_dense_first_call_stays_contiguous() -> None:
    """A kernel first called with dense rows keeps its contiguous layout and
    native dense calls; strided rows are refused and copied."""
    double_rows, _ = _new_kernels()
    double_rows(torch.randn(5, HK, D))
    run = _run(double_rows, (torch.randn(5, HK, D),))
    before = run.native_calls
    x = torch.randn(3, HK, D)
    assert torch.equal(double_rows(x), x * 2.0)
    assert run.native_calls == before + 1
    strided = _k(torch.randn(3, WIDTH))
    assert torch.equal(run(strided), strided * 2.0)
    assert run.native_calls == before + 1


@needs_native
def test_rows_with_a_strided_inner_dim_stay_contiguous() -> None:
    """Rows whose inner dims aren't dense get no row stride: the entry is
    contiguous, and such calls take the Python path's copy."""
    double_rows, _ = _new_kernels()
    first = torch.randn(5, HK, 2 * D)[:, :, ::2]
    assert torch.equal(double_rows(first), first * 2.0)
    run = _run(double_rows, (first,))
    before = run.native_calls
    x = torch.randn(4, HK, D)
    assert torch.equal(run(x), x * 2.0)
    assert run.native_calls == before + 1
    y = torch.randn(4, HK, 2 * D)[:, :, ::2]
    assert torch.equal(run(y), y * 2.0)
    assert run.native_calls == before + 1
