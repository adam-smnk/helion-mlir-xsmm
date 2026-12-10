"""A token count (rows) as a runtime size on the XPU: one compile for every count.

The grid is sized from the rows at launch and the last row tile is partial: its 2D
block loads and stores run off the end of the row surface, whose height is the
runtime size (``partial_tiles`` with a runtime extent, proven against the surface by
the entry arguments' ``helion.runtime_sizes``). IR tests need no XPU; the device
tests check the results against float64 at ragged row counts, with guard rows past
the inputs (NaN) and outputs (a sentinel)."""

from __future__ import annotations

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from tests import xpu_runtime_size_kernels as rk
from tests.harness import lower_xpu
from tests.harness import lower_xpu_stages

from helion_mlir_backend._compiler.execution import EntryArg
from helion_mlir_backend._compiler.execution import _StaticCall
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError
from helion_mlir_backend._compiler.mlir.support import XeGPUConfigError
from helion_mlir_backend._compiler.mlir_transforms import partial_tiles

BF16 = torch.bfloat16
GEMMS = {
    "few16": helion.Config(block_sizes=[16, 64, 32], xegpu_prefetch_depths=[[0, 0]]),
    "rows128": helion.Config(
        block_sizes=[128, 128, 64], xegpu_prefetch_depths=[[0, 0]]
    ),
    "square": helion.Config(
        block_sizes=[256, 256, 32],
        xegpu_load_tiles=[[32, 32, 16, 16]],
        xegpu_store_write_back=[True],
    ),
}
"""AI-bench ``vllm_linear``'s decode and prefill tiles."""
SILU = helion.Config(block_sizes=[1, 256])
NORM = helion.Config(block_sizes=[1], xegpu_sg_tiles=[[1, 128]])
ROPE = helion.Config(block_sizes=[1, 8, 32])


def _runtime(fn: object, config: helion.Config) -> helion.Kernel:
    return helion.kernel(fn, backend="mlir", static_shapes=False, config=config)


def _gemm_args(m: int, n: int = 3072, k: int = 2048) -> list[torch.Tensor]:
    # Real tensors: Helion keeps the sizes of fake ones static.
    return [torch.empty(m, k, dtype=BF16), torch.empty(n, k, dtype=BF16)]


def _rope_args(m: int) -> list[object]:
    return [
        torch.empty(m, 40, 2, 32, dtype=BF16),
        torch.empty(m, dtype=torch.int64),
        torch.empty(4096, 2, 32, dtype=BF16),
        hl.constexpr(40),
    ]


def _entry_line(text: str) -> str:
    return next(line for line in text.splitlines() if "func.func public" in line)


# --- IR --------------------------------------------------------------------


@pytest.mark.isolated
@pytest.mark.parametrize("name", sorted(GEMMS))
def test_runtime_rows_gemm_blocks_on_the_row_surface(name: str) -> None:
    """The partial row tile loads ``x`` and stores ``out`` with 2D blocks of the
    whole arguments (the rows' runtime size their surface height): no subview of
    the tile, no version of the full tile."""
    wg, xevm = lower_xpu_stages(_runtime(rk.linear, GEMMS[name]), _gemm_args(300))
    entry = _entry_line(wg)
    assert entry.count("helion.runtime_sizes = array<i64: 0, -1>") == 2
    assert 'memref<3072x2048xbf16> {helion.name = "weight"' in entry
    assert "memref.dim" in wg.split("gpu.launch_func")[0]
    kernel = wg.split("gpu.module")[1]
    assert "memref.subview" not in kernel
    assert "scf.if" not in kernel
    descs = [line for line in kernel.splitlines() if "xegpu.create_nd_tdesc" in line]
    assert any("memref<?x2048xbf16> -> !xegpu.tensor_desc" in d for d in descs)
    assert any("memref<?x3072xbf16> -> !xegpu.tensor_desc" in d for d in descs)
    assert "boundary_check = false" not in next(d for d in descs if "?x3072" in d)
    assert "llvm.func" in xevm


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("fn", "config", "args"),
    [
        (
            rk.silu_and_mul,
            SILU,
            [
                torch.empty(300, 2, 8192, dtype=BF16),
                torch.empty(300, 1, 8192, dtype=BF16),
            ],
        ),
        (
            rk.fused_add_rms_norm,
            NORM,
            [
                torch.empty(300, 2048, dtype=BF16),
                torch.empty(300, 2048, dtype=BF16),
                torch.empty(2048, dtype=BF16),
                hl.constexpr(1e-5),
            ],
        ),
        (rk.rope, ROPE, _rope_args(300)),
    ],
    ids=["silu_and_mul", "fused_add_rms_norm", "rope"],
)
def test_runtime_rows_one_row_tiles(
    fn: object, config: helion.Config, args: list
) -> None:
    """Row tiles of one row: no partial tile, the grid's rows a runtime size; each
    tile read and stored in the tile's rank (rank-reduced views of the runtime-sized
    buffers), as with static rows."""
    wg, xevm = lower_xpu_stages(_runtime(fn, config), args)
    assert "helion.runtime_sizes" in _entry_line(wg)
    kernel = wg.split("gpu.module")[1]
    assert "scf.if" not in kernel
    assert "memref.collapse_shape" in kernel or fn is rk.fused_add_rms_norm
    assert "llvm.func" in xevm


@pytest.mark.isolated
def test_static_kernels_have_no_runtime_sizes() -> None:
    static = helion.kernel(
        rk.linear, backend="mlir", static_shapes=True, config=GEMMS["square"]
    )
    assert "helion.runtime_sizes" not in lower_xpu(static, _gemm_args(512))


@pytest.mark.isolated
def test_runtime_size_in_a_last_dim_is_refused() -> None:
    kernel = _runtime(rk.rows_scale, helion.Config(block_sizes=[16, 64]))
    args = [torch.empty(64, 256), torch.empty(64, 256)]
    with pytest.raises(
        UnsupportedOperationError, match="a runtime size in a tensor's last dim"
    ):
        lower_xpu(kernel, args)


@pytest.mark.isolated
def test_store_into_rows_of_another_runtime_size_is_refused() -> None:
    """Without ``torch._check`` tying ``out``'s rows to ``x``'s, the store is clamped
    to ``out``'s rows: a partial tile that may lie past them, refused."""
    kernel = _runtime(rk.linear_into_untied, GEMMS["few16"])
    args = [*_gemm_args(300), torch.empty(300, 3072, dtype=BF16)]
    with pytest.raises(UnsupportedOperationError, match="partial tiles on XPU"):
        lower_xpu(kernel, args)


@pytest.mark.isolated
def test_space_filling_walk_needs_a_static_grid() -> None:
    config = helion.Config(
        block_sizes=[256, 256, 32], xegpu_sfc_walk=[True], xegpu_store_write_back=[True]
    )
    with pytest.raises(XeGPUConfigError, match="the kernel's grid has no known size"):
        lower_xpu(_runtime(rk.linear, config), _gemm_args(3000), stop_at="xevm")


_FOLD = """
#extent = affine_map<(d0)[s0] -> (d0 * -16 + s0, 16)>
#offset = affine_map<(d0) -> (d0 * 16)>
func.func @f(%out: memref<?x64xbf16> {{helion.runtime_sizes = array<i64: {out_rows}, -1>}},
             %x: memref<?x64xbf16> {{helion.runtime_sizes = array<i64: 0, -1>}},
             %v: vector<16x64xbf16>, %i: index) {{
  %c0 = arith.constant 0 : index
  %rows = memref.dim %x, %c0 : memref<?x64xbf16>
  %off = affine.apply #offset(%i)
  %size = affine.min #extent(%i)[%rows]
  %tile = memref.subview %out[%off, 0] [%size, 64] [1, 1]
      : memref<?x64xbf16> to memref<?x64xbf16, strided<[64, 1], offset: ?>>
  vector.transfer_write %v, %tile[%c0, %c0] {{in_bounds = [false, true]}}
      : vector<16x64xbf16>, memref<?x64xbf16, strided<[64, 1], offset: ?>>
  return
}}
"""


@pytest.mark.parametrize(("out_rows", "folded"), [(0, True), (1, False)])
def test_partial_tile_of_a_runtime_extent_moves_to_its_surface(
    out_rows: int, folded: bool
) -> None:
    """A partial tile ``min(16, rows - 16 i)`` of ``x``'s runtime rows, written into
    ``out``: onto ``out`` itself if its rows are the same runtime size (number 0),
    else left on the tile's view (number 1: ``out`` may have more rows)."""
    with ir.Context():
        module = ir.Module.parse(_FOLD.format(out_rows=out_rows))
        partial_tiles.fold_tile_views(module)
        assert module.operation.verify()
        write = next(
            line for line in str(module).splitlines() if "vector.transfer_write" in line
        )
    assert ("%arg0[" in write or "%out[" in write) is folded
    assert ("%subview[" in write or "%tile[" in write) is not folded


# --- In-place calls with runtime sizes -------------------------------------


def _entry_args() -> tuple[EntryArg, ...]:
    """``out[?, 8]``, ``x[?, 4]`` of one runtime size (number 0), ``w[8, 4]``."""
    return (
        EntryArg("out", "inout", None, (-1, 8), torch.float32, runtime_sizes=(0, -1)),
        EntryArg("x", "in", 0, (-1, 4), torch.float32, runtime_sizes=(0, -1)),
        EntryArg("w", "in", 1, (8, 4), torch.float32),
    )


def test_in_place_call_plans_plain_runtime_sizes() -> None:
    static = _StaticCall.build(_entry_args(), runtime=True)
    assert static is not None and static.runtime
    assert _StaticCall.build(_entry_args(), runtime=False) is None
    computed = (
        EntryArg("out", "inout", None, (-1, 8), torch.float32, runtime_sizes=(-2, -1)),
        *_entry_args()[1:],
    )
    assert _StaticCall.build(computed, runtime=True) is None


def test_in_place_call_checks_runtime_sizes() -> None:
    static = _StaticCall.build(_entry_args(), runtime=True)
    w = torch.zeros(8, 4)

    def sizes(out: torch.Tensor, x: torch.Tensor) -> list[int] | None:
        return static.runtime_sizes([out, x, w], lambda _: True)

    assert sizes(torch.zeros(5, 8), torch.zeros(5, 4)) == [160, 80, 128]
    assert sizes(torch.zeros(5, 8), torch.zeros(6, 4)) is None  # number 0 differs
    assert sizes(torch.zeros(0, 8), torch.zeros(0, 4)) is None  # empty
    assert sizes(torch.zeros(5, 9), torch.zeros(5, 4)) is None  # static dim
    assert sizes(torch.zeros(8, 5).T, torch.zeros(5, 4)) is None  # strided
    assert sizes(torch.zeros(5, 8, dtype=torch.float64), torch.zeros(5, 4)) is None
    out, x = torch.zeros(3, 8), torch.zeros(3, 4)
    static.write_sizes([out, x, w])
    first, second = static.slots[:2]
    assert list(static.buffer[first + 3 : first + 7]) == [3, 8, 8, 1]
    assert list(static.buffer[second + 3 : second + 7]) == [3, 4, 4, 1]


# --- Device ----------------------------------------------------------------

DEVICE = "xpu"
GUARD_ROWS = 8
SENTINEL = 7.0


def _rel(out: torch.Tensor, ref: torch.Tensor) -> float:
    ref = ref.double().cpu()
    return (out.double().cpu() - ref).abs().max().item() / (
        ref.abs().max().item() or 1.0
    )


def _guarded(rows: torch.Tensor, fill: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``rows`` on the device as the first rows of a buffer with ``GUARD_ROWS`` of
    ``fill`` after them; the buffer and the view."""
    base = torch.full(
        (rows.shape[0] + GUARD_ROWS, *rows.shape[1:]),
        fill,
        dtype=rows.dtype,
        device=DEVICE,
    )
    base[: rows.shape[0]].copy_(rows.to(DEVICE))
    return base, base[: rows.shape[0]]


@pytest.mark.xpu_runtime
@pytest.mark.isolated
def test_runtime_rows_calls_go_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calls of other row counts take the packed in-place call (sizes written into
    the descriptors), not the general path, and stay right; a call whose tied rows
    disagree takes the general path, which raises."""
    from helion_mlir_backend._compiler.mlir import driver

    general: list[int] = []
    check_sizes = driver._check_sizes

    def counted(*args: object) -> None:
        general.append(1)
        check_sizes(*args)

    monkeypatch.setattr(driver, "_check_sizes", counted)
    kernel = _runtime(rk.linear_into, GEMMS["few16"])
    w = (torch.randn(3072, 2048) / 2048**0.5).to(BF16)
    wd = w.to(DEVICE)
    for m in (3, 17, 3, 9):
        x = torch.randn(m, 2048).to(BF16)
        base, out = _guarded(torch.zeros(m, 3072, dtype=BF16), SENTINEL)
        kernel(x.to(DEVICE), wd, out)
        torch.xpu.synchronize()
        assert _rel(out, x.double() @ w.double().T) < 2**-7, m
        assert bool((base[m:].cpu() == SENTINEL).all()), m
    assert general == []
    # Refused by the host code's torch._check or the general path's size check.
    with pytest.raises((RuntimeError, ValueError)):
        kernel(torch.zeros(4, 2048, dtype=BF16, device=DEVICE), wd, out)


@pytest.mark.xpu_runtime
@pytest.mark.isolated
@pytest.mark.parametrize(
    ("name", "rows"),
    [
        ("few16", (1, 2, 3, 16, 17)),
        ("rows128", (65, 100, 128)),
        ("square", (129, 300, 1000)),
    ],
)
def test_runtime_rows_gemm_on_device(name: str, rows: tuple[int, ...]) -> None:
    """One compile for every row count; rows past it, NaN in ``x``'s buffer, are not
    read into the result, and ``out``'s guard rows are not written."""
    kernel = _runtime(rk.linear, GEMMS[name])
    into = _runtime(rk.linear_into, GEMMS[name])
    n, k = 3072, 2048
    w = (torch.randn(n, k) / k**0.5).to(BF16)
    wd = w.to(DEVICE)
    for m in rows:
        x = torch.randn(m, k).to(BF16)
        ref = x.double() @ w.double().T
        _, xd = _guarded(x, float("nan"))
        out = kernel(xd, wd)
        base, view = _guarded(torch.zeros(m, n, dtype=BF16), SENTINEL)
        into(xd, wd, view)
        torch.xpu.synchronize()
        assert _rel(out, ref) < 2**-7, m
        assert torch.equal(view.cpu(), out.cpu()), m
        assert bool((base[m:].cpu() == SENTINEL).all()), m
    assert len(kernel._bound_kernels) == 1
    assert len(into._bound_kernels) == 1


@pytest.mark.xpu_runtime
@pytest.mark.isolated
def test_runtime_rows_one_row_tiles_on_device() -> None:
    """SiLU-and-mul, add + RMSNorm and RoPE at ragged row counts: equal to the static
    kernels, near float64, guard rows of the in-place outputs kept."""
    silu = _runtime(rk.silu_and_mul, SILU)
    norm = _runtime(rk.fused_add_rms_norm, NORM)
    rope = _runtime(rk.rope, ROPE)
    statics = {
        fn: helion.kernel(fn, backend="mlir", static_shapes=True, config=config)
        for fn, config in (
            (rk.silu_and_mul, SILU),
            (rk.fused_add_rms_norm, NORM),
            (rk.rope, ROPE),
        )
    }
    p = 4096
    inv = 1.0 / (10000 ** (torch.arange(32, dtype=torch.float64) / 32))
    angles = torch.arange(p, dtype=torch.float64)[:, None] * inv
    cache = torch.stack([angles.cos(), angles.sin()], 1).to(BF16)
    cached = cache.to(DEVICE)
    for m in (1, 3, 17, 300):
        x = torch.randn(m, 2, 8192).to(BF16)
        base, out = _guarded(torch.zeros(m, 1, 8192, dtype=BF16), SENTINEL)
        silu(x.to(DEVICE), out)
        expected = torch.empty(m, 1, 8192, dtype=BF16, device=DEVICE)
        statics[rk.silu_and_mul](x.to(DEVICE), expected)
        g, u = x[:, 0].double(), x[:, 1].double()
        torch.xpu.synchronize()
        assert torch.equal(out.cpu(), expected.cpu()), m
        assert _rel(out[:, 0], g / (1 + torch.exp(-g)) * u) < 2**-7, m
        assert bool((base[m:].cpu() == SENTINEL).all()), m

        h = torch.randn(m, 2048).to(BF16)
        r = torch.randn(m, 2048).to(BF16)
        w = (1 + 0.1 * torch.randn(2048)).to(BF16)
        hb, hv = _guarded(h, SENTINEL)
        rb, rv = _guarded(r, SENTINEL)
        norm(hv, rv, w.to(DEVICE), hl.constexpr(1e-5))
        hs, rs = h.to(DEVICE), r.to(DEVICE)
        statics[rk.fused_add_rms_norm](hs, rs, w.to(DEVICE), hl.constexpr(1e-5))
        z = h.double() + r.double()
        torch.xpu.synchronize()
        assert torch.equal(hv.cpu(), hs.cpu()) and torch.equal(rv.cpu(), rs.cpu()), m
        assert (
            _rel(
                hv, z * torch.rsqrt((z * z).mean(-1, keepdim=True) + 1e-5) * w.double()
            )
            < 2**-7
        )
        assert bool(
            (hb[m:].cpu() == SENTINEL).all() and (rb[m:].cpu() == SENTINEL).all()
        )

        q = torch.randn(m, 40, 2, 32).to(BF16)
        pos = torch.randint(0, p, (m,))
        qb, qv = _guarded(q, SENTINEL)
        rope(qv, pos.to(DEVICE), cached, hl.constexpr(40))
        qs = q.to(DEVICE)
        statics[rk.rope](qs, pos.to(DEVICE), cached, hl.constexpr(40))
        c = cache[pos, 0].double()[:, None]
        s = cache[pos, 1].double()[:, None]
        a, b = q[:, :, 0].double(), q[:, :, 1].double()
        torch.xpu.synchronize()
        assert torch.equal(qv.cpu(), qs.cpu()), m
        assert _rel(qv, torch.stack([a * c - b * s, b * c + a * s], 2)) < 2**-7, m
        assert bool((qb[m:].cpu() == SENTINEL).all()), m
    for kernel in (silu, norm, rope):
        assert len(kernel._bound_kernels) == 1
