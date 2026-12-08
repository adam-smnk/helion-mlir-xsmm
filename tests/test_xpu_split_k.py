"""A GEMM's K steps split across groups of subgroups (``xegpu_sg_tiles`` entries
``[sg_m, sg_n, sg_k]``, :mod:`xegpu_split_k`) at the IR level: the regions and their
layouts, the lowering to XeVM, the config's checks, and the forms the rewrite refuses,
which it leaves as they were."""

from __future__ import annotations

import math
import re

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from tests.harness import lower_xpu
from tests.harness import lower_xpu_stages
from tests.harness import xpu_tensor

import helion_mlir_backend  # noqa: F401
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError
from helion_mlir_backend._compiler.mlir.support import XeGPUConfigError
from helion_mlir_backend._compiler.mlir_transforms import xegpu_split_k as sk

BF16 = torch.bfloat16
F32 = torch.float32


def _kernel(fn: object, **config: object) -> helion.Kernel:
    return helion.kernel(
        fn, backend="mlir", static_shapes=True, config=helion.Config(**config)
    )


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
    """``c + x @ w.T``, accumulated from ``c``'s tile."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = c[tm, tn]
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
        out[tm, tn] = acc
    return out


def linear_row_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
        out[tm, tn] = (acc / acc.sum(-1, keepdim=True)).to(x.dtype)
    return out


def computed_a(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            a = (x[tm, tk].to(F32) * 2.0).to(x.dtype)
            acc = torch.addmm(acc, a, w[tn, tk].T)
        out[tm, tn] = acc.to(x.dtype)
    return out


def swiglu(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = gate.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        g = hl.zeros([tm, tn], dtype=F32)
        u = hl.zeros([tm, tn], dtype=F32)
        for tk in hl.tile(k):
            a = x[tm, tk]
            g = torch.addmm(g, a, gate[tn, tk].T)
            u = torch.addmm(u, a, up[tn, tk].T)
        out[tm, tn] = (g / (1.0 + torch.exp(-g)) * u).to(x.dtype)
    return out


def scale(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] * 2.0
    return out


M, N, K = 16, 1024, 1024
SPLIT4 = {"block_sizes": [16, 64, 128], "xegpu_sg_tiles": [[16, 16, 32]]}
"""4 groups of 4 subgroups (16x16 each, 32 of each 128-element K step)."""


def _bf(*shape: int) -> torch.Tensor:
    return xpu_tensor(*shape, dtype=BF16)


def _linear_args(m: int = M) -> list[torch.Tensor]:
    return [_bf(m, K), _bf(N, K)]


def _linear_m64_args() -> list[torch.Tensor]:
    return _linear_args(64)


def _matmul_args() -> list[torch.Tensor]:
    return [_bf(M, K), _bf(K, N)]


def _residual_args() -> list[torch.Tensor]:
    return [*_linear_args(), _bf(M, N)]


def _onto_args() -> list[torch.Tensor]:
    return [*_linear_args(), xpu_tensor(M, N, dtype=F32)]


def _swiglu_args() -> list[torch.Tensor]:
    return [_bf(M, K), _bf(N, K), _bf(N, K)]


def _ranges(ir_text: str) -> list[tuple[int, int]]:
    return [
        (int(a), int(b))
        for a, b in re.findall(r"#xegpu\.range<\[(\d+) : i64, (\d+) : i64\]>", ir_text)
    ]


def _sg_layouts(ir_text: str) -> list[list[int]]:
    return [
        [int(v) for v in text.split(",")]
        for text in re.findall(r"sg_layout = \[([\d, ]+)\]", ir_text)
    ]


def _mads(lowered: str) -> int:
    return len(re.findall(r"llvm\.call [^\n]*matrix_mad", lowered))


# --- The rewrite and its layouts -----------------------------------------------------


@pytest.mark.isolated
def test_groups_regions_and_layouts() -> None:
    text, lowered = lower_xpu_stages(
        _kernel(linear), _linear_args(), config=helion.Config(**SPLIT4)
    )
    # One region per group of 4 subgroups, then group 0's epilogue.
    assert _ranges(text) == [(0, 4), (4, 8), (8, 12), (12, 16), (0, 4)]
    assert text.count("gpu.barrier") == 1
    assert text.count("xegpu.store_matrix") == 4
    assert text.count("xegpu.load_matrix") == 4
    assert text.count("xegpu.dpas") == 4
    # Each group reads 32 K elements per step, at its own offset.
    assert "tensor_desc<16x32xbf16" in text and "tensor_desc<64x32xbf16" in text
    assert "tensor_desc<16x128xbf16" not in text
    for offset in (32, 64, 96):
        assert re.search(rf"arith\.addi %\w+, %c{offset}(_\d+)?\b", text)
    # Every layout spans one group: upstream's sg_id_range takes no other.
    assert {math.prod(layout) for layout in _sg_layouts(text)} == {4}
    assert "known_block_size = array<i32: 256, 1, 1>" in text
    assert re.search(r"threads in \(%c256,", text)
    assert "xegpu." not in lowered
    # 4 groups x (2 DPAS rows x 2 K steps), one barrier.
    assert _mads(lowered) == 16
    assert len(re.findall(r"llvm\.call [^\n]*@_Z7barrierj", lowered)) == 1


@pytest.mark.isolated
def test_one_group_is_the_unsplit_kernel() -> None:
    blocks = [16, 64, 32]
    split = lower_xpu(
        _kernel(linear, block_sizes=blocks, xegpu_sg_tiles=[[16, 16, 32]]),
        _linear_args(),
    )
    plain = lower_xpu(
        _kernel(linear, block_sizes=blocks, xegpu_sg_tiles=[[16, 16]]), _linear_args()
    )
    assert split.replace("[16, 16, 32]", "[16, 16]") == plain
    assert "sg_id_range" not in split


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("fn", "args", "config", "groups", "subgroups"),
    [
        (linear, _linear_args, {**SPLIT4, "block_sizes": [16, 64, 64]}, 2, 4),
        (linear, _linear_args, {**SPLIT4, "block_sizes": [16, 64, 256]}, 8, 4),
        (
            linear,
            _linear_m64_args,
            {"block_sizes": [64, 64, 128], "xegpu_sg_tiles": [[32, 16, 64]]},
            2,
            8,
        ),
        (matmul, _matmul_args, SPLIT4, 4, 4),
        (
            linear,
            _linear_args,
            {**SPLIT4, "xegpu_prefetch_depths": [[1, 2]]},
            4,
            4,
        ),
        (linear_residual, _residual_args, SPLIT4, 4, 4),
        (linear_onto, _onto_args, SPLIT4, 4, 4),
    ],
    ids=[
        "linear-2",
        "linear-8",
        "linear-m64-2x8",
        "matmul-4",
        "prefetch-4",
        "residual-4",
        "onto-4",
    ],
)
def test_split_lowers(
    fn: object, args: object, config: dict, groups: int, subgroups: int
) -> None:
    text, lowered = lower_xpu_stages(
        _kernel(fn), args(), config=helion.Config(**config)
    )
    assert len(_ranges(text)) == groups + 1
    assert {math.prod(layout) for layout in _sg_layouts(text)} == {subgroups}
    assert f"known_block_size = array<i32: {groups * subgroups * 16}, 1, 1>" in text
    assert "xegpu." not in lowered
    assert len(re.findall(r"llvm\.call [^\n]*@_Z7barrierj", lowered)) == 1


@pytest.mark.isolated
def test_prefetches_span_a_group() -> None:
    text = lower_xpu(
        _kernel(linear, **SPLIT4, xegpu_prefetch_depths=[[1, 2]]), _linear_args()
    )
    prefetches = [line for line in text.splitlines() if "xegpu.prefetch_nd" in line]
    assert prefetches
    assert {math.prod(layout) for layout in _sg_layouts("\n".join(prefetches))} == {4}


@pytest.mark.isolated
def test_only_the_first_group_runs_the_epilogue() -> None:
    text = lower_xpu(_kernel(linear_residual, **SPLIT4), _residual_args())
    epilogue = text[text.index("gpu.barrier") :]
    assert _ranges(epilogue) == [(0, 4)]
    assert epilogue.count("xegpu.store_nd") == 1
    assert epilogue.count("xegpu.load_nd") == 1
    assert "xegpu.store_nd" not in text[: text.index("gpu.barrier")]


# --- The config -------------------------------------------------------------------


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("config", "match"),
    [
        (
            {"block_sizes": [16, 64, 128], "xegpu_sg_tiles": [[16, 16, 24]]},
            "multiple of 16",
        ),
        (
            {"block_sizes": [16, 64, 128], "xegpu_sg_tiles": [[16, 16, 48]]},
            "does not divide the K tile of 128",
        ),
        (
            {"block_sizes": [16, 64, 256], "xegpu_sg_tiles": [[16, 16, 16]]},
            "16 groups of 4 subgroups exceed the maximum of 32",
        ),
        (
            {"block_sizes": [128, 128, 128], "xegpu_sg_tiles": [[64, 128, 32]]},
            "262144 bytes of shared local memory",
        ),
        (
            {"block_sizes": [16, 64, 128], "xegpu_sg_tiles": [[16, 24, 32]]},
            "does not divide",
        ),
        ({"block_sizes": [16, 64, 128], "xegpu_sg_tiles": [[16, 16, 0]]}, "positive"),
        (
            {"block_sizes": [16, 64, 128], "xegpu_sg_tiles": [[16, 16, 32, 1]]},
            r"expected 2 non-negative ints \(3 for a GEMM kernel split along K",
        ),
        (
            {**SPLIT4, "xegpu_layouts": ["lighthouse"]},
            "needs the derived layouts",
        ),
    ],
    ids=[
        "sg-k-not-dpas-k",
        "sg-k-not-dividing",
        "too-many-subgroups",
        "too-much-slm",
        "sg-n-not-dividing",
        "sg-k-zero",
        "four-entries",
        "lighthouse",
    ],
)
def test_split_config_errors(config: dict, match: str) -> None:
    m = config["block_sizes"][0]
    with pytest.raises(XeGPUConfigError, match=match):
        lower_xpu(_kernel(linear, **config), _linear_args(m))


@pytest.mark.isolated
def test_split_of_a_kernel_without_gemm_is_refused() -> None:
    with pytest.raises(XeGPUConfigError, match="applies to GEMM kernels"):
        lower_xpu(
            _kernel(scale, block_sizes=[16, 64], xegpu_sg_tiles=[[16, 16, 32]]),
            [_bf(64, 256)],
        )


@pytest.mark.isolated
def test_split_of_a_computed_operand_is_refused() -> None:
    """Math on A in the K loop fuses into the contraction: no GEMM kernel."""
    with pytest.raises(XeGPUConfigError, match="applies to GEMM kernels"):
        lower_xpu(_kernel(computed_a, **SPLIT4), _linear_args())


# --- Forms refused ------------------------------------------------------------------


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("fn", "args", "match"),
    [
        (swiglu, _swiglu_args, "2 DPAS ops"),
        (linear_row_norm, _linear_args, r"after the K loop"),
    ],
    ids=["sibling-gemms", "row-reduction-epilogue"],
)
def test_other_forms_are_refused(fn: object, args: object, match: str) -> None:
    with pytest.raises(UnsupportedOperationError, match=match):
        lower_xpu(_kernel(fn, **SPLIT4), args())


# --- The rewrite on IR ------------------------------------------------------------

_A = "!xegpu.tensor_desc<16x64xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>"
_B = "!xegpu.tensor_desc<64x64xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>"
_C = "!xegpu.tensor_desc<16x64xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>"
_GEMM = """
gpu.module @m [#xevm.target<O = 3>] {{
  gpu.func @k(%x: memref<16x1024xbf16>, %w: memref<1024x1024xbf16>,
              %y: memref<16x1024xbf16>) kernel {{
    %zero = arith.constant dense<0.0> : vector<16x64xf32>
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %c1024 = arith.constant 1024 : index
    %a = xegpu.create_nd_tdesc %x : memref<16x1024xbf16> -> {a}
    %b = xegpu.create_nd_tdesc %w : memref<1024x1024xbf16> -> {b}
    %r = scf.for %k = %c0 to %c1024 step %c64 iter_args(%acc = %zero) -> (vector<16x64xf32>) {{
      %la = xegpu.load_nd %a[0, %k] : {a} -> vector<16x64xbf16>
      %lb = xegpu.load_nd %b[0, %k] : {b} -> vector<64x64xbf16>
      %t = vector.transpose %lb, [1, 0] : vector<64x64xbf16> to vector<64x64xbf16>
      %d = xegpu.dpas %la, %t, %acc : vector<16x64xbf16>, vector<64x64xbf16>, vector<16x64xf32> -> vector<16x64xf32>
      {extra}
      scf.yield %d : vector<16x64xf32>
    }}
    %o = arith.truncf %r : vector<16x64xf32> to vector<16x64xbf16>
    %c = xegpu.create_nd_tdesc %y : memref<16x1024xbf16> -> {c}
    xegpu.store_nd %o, %c[0, 0] : vector<16x64xbf16>, {c}
    gpu.return
  }}
}}
"""


def _gemm(extra: str = "") -> tuple[ir.Module, ir.Operation]:
    module = ir.Module.parse(_GEMM.format(a=_A, b=_B, c=_C, extra=extra))
    gpu_module = next(iter(module.body.operations)).operation
    return module, next(iter(gpu_module.regions[0].blocks[0].operations)).operation


@pytest.fixture
def _context() -> object:
    with ir.Context() as context, ir.Location.unknown():
        context.allow_unregistered_dialects = True
        yield context


def test_rewrite_on_ir(_context: object) -> None:
    module, func = _gemm()
    split = sk.split_k(func, [16, 16, 16])
    assert split == sk.Split(groups=4, subgroups=4)
    module.operation.verify()
    text = str(module)
    assert _ranges(text) == [(0, 4), (4, 8), (8, 12), (12, 16), (0, 4)]
    assert "vector<16x16xbf16>" in text and "vector<64x16xbf16>" in text
    assert "memref<16384xi8, 3>" in text
    assert "!xegpu.mem_desc<64x64xf32>" in text
    assert text.count("scf.for") == 4
    assert text.count("xegpu.store_nd") == 1


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ('"test.use"(%la) : (vector<16x64xbf16>) -> ()', "'test.use' in the K loop"),
        (
            "%again = xegpu.load_nd %a[0, %k] : " + _A + " -> vector<16x64xbf16>",
            "reads in the K loop other than",
        ),
    ],
    ids=["other-op", "other-read"],
)
def test_other_ir_is_left_as_it_was(_context: object, extra: str, match: str) -> None:
    module, func = _gemm(extra)
    before = str(module)
    with pytest.raises(sk.SplitKError, match=match):
        sk.split_k(func, [16, 16, 16])
    assert str(module) == before


def test_tile_that_does_not_fit_leaves_ir(_context: object) -> None:
    module, func = _gemm()
    before = str(module)
    with pytest.raises(sk.SplitKError, match="does not divide the K tile"):
        sk.split_k(func, [16, 16, 48])
    assert str(module) == before


@pytest.mark.parametrize(
    ("wg_tile", "k_tile", "sg_tile", "expected"),
    [
        ((16, 64), 128, (16, 16, 32), sk.Split(4, 4)),
        ((2, 64), 256, (2, 16, 32), sk.Split(8, 4)),
        ((64, 128), 64, (16, 32, 32), sk.Split(2, 16)),
        ((16, 64), 32, (16, 16, 32), sk.Split(1, 4)),
    ],
)
def test_split_counts(
    wg_tile: tuple[int, int],
    k_tile: int,
    sg_tile: tuple[int, int, int],
    expected: sk.Split,
) -> None:
    assert sk.split_counts(wg_tile, k_tile, sg_tile) == expected
