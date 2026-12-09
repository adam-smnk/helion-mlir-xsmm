"""``sfc_remap_runtime_forall``: a contraction's 2-D grid of runtime extent
visits its tiles in the space-filling-curve order lighthouse's
``sfc_remap_forall`` gives a grid of static extent (which it leaves).

- The per-iteration point computation (gilbert2d's index-to-point descent) is
  the order of lighthouse's ``gilbert2d`` table, for every rectangle up to
  24 x 24 and a few long ones (JIT).
- The runtime grid becomes the static one's structure: one 1-D forall over
  rows * cols whose body no longer uses 2-D induction variables.
- Left as they are: static extents, steps other than 1, contractions whose
  slices use only one induction variable, grids without a contraction.
- Runtime-row matmuls (partial tiles, more rows than columns and the
  reverse) compute what torch does.
"""

from __future__ import annotations

import ctypes
import re
import sys

import helion
import helion.language as hl
from lighthouse.dialects.transform.transform_ext import TransformExtensionDialect
from lighthouse.dialects.transform.transform_ext.utils.sfc import gilbert2d
from lighthouse.schedule.sfc import remap
from mlir import ir
from mlir.execution_engine import ExecutionEngine
from mlir.passmanager import PassManager
import pytest
import torch

from helion_mlir_backend import lower_mlir
from helion_mlir_backend._compiler.helion_transforms import sfc_remap_runtime
from helion_mlir_backend._compiler.mlir_transforms.sfc_remap_runtime_forall import (
    _D2XY,
)


def _apply(source: str, *, static_remap: bool = False) -> str:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        if static_remap:
            TransformExtensionDialect.load()
            lighthouse_schedule = remap()
            lighthouse_schedule.body.operations[0].apply(module.operation)
        schedule = sfc_remap_runtime()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


_WRAPPER = """
func.func @point(%idx: i64, %w: i64, %h: i64) -> i64
    attributes {llvm.emit_c_interface} {
  %i = arith.index_cast %idx : i64 to index
  %wi = arith.index_cast %w : i64 to index
  %hi = arith.index_cast %h : i64 to index
  %x, %y = func.call @d2xy(%i, %wi, %hi) : (index, index, index) -> (index, index)
  %c = arith.constant 65536 : index
  %xs = arith.muli %x, %c : index
  %r = arith.addi %xs, %y : index
  %ri = arith.index_cast %r : index to i64
  return %ri : i64
}
"""


def test_point_order_is_gilbert2d() -> None:
    with ir.Context():
        module = ir.Module.parse(_D2XY + _WRAPPER)
        PassManager.parse(
            "builtin.module(arith-expand,convert-scf-to-cf,convert-to-llvm,"
            "reconcile-unrealized-casts)"
        ).run(module.operation)
        engine = ExecutionEngine(module, opt_level=2)

        def point(idx: int, w: int, h: int) -> tuple[int, int]:
            args = [ctypes.c_int64(v) for v in (idx, w, h)]
            result = ctypes.c_int64()
            engine.invoke("point", *map(ctypes.pointer, args), ctypes.pointer(result))
            return divmod(result.value, 65536)

        sizes = [(w, h) for w in range(1, 25) for h in range(1, 25)]
        sizes += [(9, 130), (130, 9), (5, 333), (1, 70), (70, 1)]
        for w, h in sizes:
            expected = list(gilbert2d(w, h))
            got = [point(i, w, h) for i in range(w * h)]
            assert got == expected, (w, h)


def _grid(
    rows: str = "%rows",
    cols: str = "9",
    *,
    lower: str = "0",
    step: str = "1",
    use_n: bool = True,
    tile: tuple[int, int, int] = (128, 128, 64),
    k_steps: int = 8,
    guarded: bool = False,
    third: str | None = None,
    grids: int = 1,
) -> str:
    """A tiled matmul's grid of ``rows`` x ``cols`` tiles of ``tile``
    (rows, cols, K step), a K loop of ``k_steps`` steps per tile (0: one
    matmul, no loop). ``guarded``: the K loop under an ``scf.if``; ``third``:
    a third grid dim of that extent; ``grids``: that many grids in a row."""
    tm, tn, tk = tile
    ty = "tensor<?x?xf32>"
    ivs = "%i, %j" + (", %t" if third else "")
    uppers = f"{rows}, {cols}" + (f", {third}" if third else "")
    lowers = f"{lower}, 0" + (", 0" if third else "")
    steps = f"{step}, 1" + (", 1" if third else "")
    n0 = "%n0" if use_n else "%c0"
    if k_steps:
        product = f"""
    %p = scf.for %kk = %c0 to %ck step %ctk iter_args(%acc = %sc) -> (tensor<{tm}x{tn}xf32>) {{
      %sa = tensor.extract_slice %a[%m0, %kk] [{tm}, {tk}] [1, 1] : {ty} to tensor<{tm}x{tk}xf32>
      %sb = tensor.extract_slice %b[%kk, {n0}] [{tk}, {tn}] [1, 1] : {ty} to tensor<{tk}x{tn}xf32>
      %q = linalg.matmul ins(%sa, %sb : tensor<{tm}x{tk}xf32>, tensor<{tk}x{tn}xf32>) outs(%acc : tensor<{tm}x{tn}xf32>) -> tensor<{tm}x{tn}xf32>
      scf.yield %q : tensor<{tm}x{tn}xf32>
    }}"""
    else:
        product = f"""
    %sa = tensor.extract_slice %a[%m0, 0] [{tm}, {tk}] [1, 1] : {ty} to tensor<{tm}x{tk}xf32>
    %sb = tensor.extract_slice %b[0, {n0}] [{tk}, {tn}] [1, 1] : {ty} to tensor<{tk}x{tn}xf32>
    %p = linalg.matmul ins(%sa, %sb : tensor<{tm}x{tk}xf32>, tensor<{tk}x{tn}xf32>) outs(%sc : tensor<{tm}x{tn}xf32>) -> tensor<{tm}x{tn}xf32>"""
    if guarded:
        product = (
            f"""
    %p = scf.if %cond -> (tensor<{tm}x{tn}xf32>) {{"""
            + product.replace("%p = ", "%g = ")
            + f"""
      scf.yield %g : tensor<{tm}x{tn}xf32>
    }} else {{
      scf.yield %sc : tensor<{tm}x{tn}xf32>
    }}"""
        )
    loops, init = [], "%c"
    for index in range(grids):
        loops.append(f"""
  %r{index} = scf.forall ({ivs}) = ({lowers}) to ({uppers}) step ({steps})
      shared_outs(%o = {init}) -> ({ty}) {{
    %m0 = affine.apply affine_map<(d0) -> (d0 * {tm})>(%i)
    %n0 = affine.apply affine_map<(d0) -> (d0 * {tn})>(%j)
    %sc = tensor.extract_slice %o[%m0, {n0}] [{tm}, {tn}] [1, 1] : {ty} to tensor<{tm}x{tn}xf32>{product}
    scf.forall.in_parallel {{
      tensor.parallel_insert_slice %p into %o[%m0, {n0}] [{tm}, {tn}] [1, 1] : tensor<{tm}x{tn}xf32> into {ty}
    }}
  }}""")
        init = f"%r{index}"
    return f"""
func.func @f(%a: {ty}, %b: {ty}, %c: {ty}, %rows: index, %cols: index, %lb: index, %cond: i1) -> {ty} {{
  %c0 = arith.constant 0 : index
  %ck = arith.constant {tk * k_steps} : index
  %ctk = arith.constant {tk} : index{"".join(loops)}
  return {init} : {ty}
}}"""


def _ranks(out: str) -> list[int]:
    """The number of induction variables of each scf.forall."""
    return [
        len(match.group(1).split(","))
        for match in re.finditer(r"scf\.forall \(([^)]*)\)", out)
    ]


def _body_ops(out: str) -> list[str]:
    """The tensor and linalg ops in the forall's body, in order, but the
    reads of the static order's tables (``tensor.extract``)."""
    body = out.split("scf.forall (", 1)[1]
    ops = re.findall(r"= ((?:tensor|linalg)\.\w+)", body)
    return [op for op in ops if op != "tensor.extract"]


@pytest.mark.parametrize(
    "source, ranks",
    [
        (_grid(), [1]),
        (_grid(cols="%cols"), [1]),  # both bounds runtime
        (_grid(guarded=True), [1]),  # the contraction under an scf.if
        (_grid(grids=2), [1, 1]),
        (_grid(tile=(128, 128, 512), k_steps=0), [1]),  # one large matmul
    ],
    ids=["rows", "rows-cols", "guarded", "two-grids", "no-k-loop"],
)
def test_runtime_grid_remapped(source: str, ranks: list[int]) -> None:
    out = _apply(source)
    assert _ranks(out) == ranks and out.count("scf.while") == len(ranks)
    # The curve only with enough tiles per thread (decided per call), else
    # the row-major point.
    assert out.count("call @omp_get_max_threads()") == len(ranks)
    assert out.count("arith.divui") == len(ranks)
    # rows * cols iterations, from the runtime bounds.
    count = re.search(r"(%\w+) = arith\.muli %arg3, (%\w+) : index", out)
    assert count and f"in ({count.group(1)})" in out


def test_runtime_grid_gets_static_structure() -> None:
    """The static grid after lighthouse's remap and the runtime grid after
    this op: one 1-D forall each, the same body past the tile's point."""
    static = _apply(_grid(rows="16"), static_remap=True)
    runtime = _apply(_grid())
    assert _ranks(static) == _ranks(runtime) == [1]
    assert "scf.while" not in static and "scf.while" in runtime
    assert _body_ops(static) == _body_ops(runtime)


@pytest.mark.parametrize(
    "source, ranks",
    [
        (_grid(rows="16"), [2]),  # static extent: lighthouse's
        (_grid(step="2"), [2]),
        (_grid(lower="%lb"), [2]),  # a runtime lower bound
        (_grid(lower="1"), [2]),
        (_grid(use_n=False), [2]),  # slices use one induction variable only
        (_grid(third="2"), [3]),
        # Small tiles: the per-tile descent would cost more than the order
        # saves (MIN_TILE_WORK). 128 x 128 x 64 with no K loop, and 16 x 16
        # with a K loop of 8 steps of 32.
        (_grid(k_steps=0), [2]),
        (_grid(tile=(16, 16, 32)), [2]),
    ],
    ids=["static", "step", "runtime-lb", "lb-1", "one-iv", "3-d", "one-k-step", "small-tile"],
)
def test_grids_left(source: str, ranks: list[int]) -> None:
    out = _apply(source)
    assert _ranks(out) == ranks and "scf.while" not in out


def test_tile_work_counts_the_k_loop() -> None:
    """Work per tile: the matmul's domain times the K loop's trip count, on
    either side of MIN_TILE_WORK."""
    module = sys.modules[
        "helion_mlir_backend._compiler.mlir_transforms.sfc_remap_runtime_forall"
    ]
    tile = (128, 128, 64)
    per_step = 128 * 128 * 64
    steps = -(-module.MIN_TILE_WORK // per_step)
    assert _ranks(_apply(_grid(tile=tile, k_steps=steps))) == [1]
    assert _ranks(_apply(_grid(tile=tile, k_steps=steps - 1))) == [2]


def test_grid_without_contraction_left() -> None:
    source = """
func.func @f(%x: tensor<?x32xf32>, %rows: index) -> tensor<?x32xf32> {
  %r = scf.forall (%i, %j) in (%rows, 2) shared_outs(%o = %x) -> (tensor<?x32xf32>) {
    %n0 = affine.apply affine_map<(d0) -> (d0 * 16)>(%j)
    %s = tensor.extract_slice %o[%i, %n0] [1, 16] [1, 1] : tensor<?x32xf32> to tensor<1x16xf32>
    %e = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>],
                         iterator_types = ["parallel", "parallel"]} outs(%s : tensor<1x16xf32>) {
    ^bb0(%v: f32):
      %d = arith.addf %v, %v : f32
      linalg.yield %d : f32
    } -> tensor<1x16xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %e into %o[%i, %n0] [1, 16] [1, 1] : tensor<1x16xf32> into tensor<?x32xf32>
    }
  }
  return %r : tensor<?x32xf32>
}"""
    out = _apply(source)
    assert _ranks(out) == [2] and "scf.while" not in out


def _rows_matmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    _, n = w.shape
    k = hl.specialize(k)
    n = hl.specialize(n)
    hl.specialize(w.size(0))
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        out[tm, tn] = acc
    return out


def _kernel(*block_sizes: int) -> object:
    return helion.kernel(
        _rows_matmul,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(block_sizes=list(block_sizes)),
    )


_LARGE = _kernel(64, 64, 64)  # 64 x 64 x 1024 per tile: remapped
_SMALL = _kernel(16, 16, 16)  # 16 x 16 x 64 per tile: left


@pytest.mark.parametrize("m", [1, 63, 65, 1000])
def test_runtime_rows_matmul(m: int) -> None:
    """Remapped grids of 1 x 3 up to 16 x 3 tiles (either side longer),
    partial row tiles, with few tiles per thread (row-major) and many (the
    curve); one compile serves every row count."""
    w = torch.randint(-3, 4, (1024, 192)).float()
    x = torch.randint(-3, 4, (m, 1024)).float()
    torch.testing.assert_close(_LARGE(x, w), x @ w, rtol=0, atol=0)


def _parallel_ranks(kernel: object, k: int) -> list[int]:
    x, w = torch.zeros(100, k), torch.zeros(k, 192)
    text = str(lower_mlir(kernel, [x, w]))
    return [
        len(match.group(1).split(","))
        for match in re.finditer(r"omp\.loop_nest \(([^)]*)\)", text)
    ]


def test_kernels_rank_of_parallel_loop() -> None:
    """Through the whole pipeline: the large-tile grid runs as one loop over
    its tiles, the small-tile grid keeps its two dims."""
    assert _parallel_ranks(_LARGE, 1024) == [1]
    assert _parallel_ranks(_SMALL, 64) == [2]
