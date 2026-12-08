"""Bf16 contractions of sizes that aren't whole AMX blocks (16 rows, 16 columns, 16 VNNI
pairs or 32 elements of K), as in an attention with a head dim of 40: the whole blocks
are split off and the rests padded (``split_amx_rests``), and the parts of K pass their
accumulator through memory (``write_chained_accumulators``).

Without that, the register tiles were masked, the whole ones too, and nothing went to
AMX: pairs were added one by one, in kernels of very much code."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.execution.target import TargetInfo
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest
import torch
from torch import Tensor
import torch.nn.functional as F

from tests.harness import amx_features
from tests.harness import attention_kernel
from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.helion_transforms import split_amx_rests
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import write_chained_accumulators

if TYPE_CHECKING:
    from collections.abc import Callable

amx_host_only = pytest.mark.skipif(
    not TargetInfo.host().is_supported("amx"), reason="executes AMX code"
)

# --- split_amx_rests ----------------------------------------------------------------

_PAIRS = ("m, n, k, p", "m, k, p", "k, n, p", "m, n")
_FLAT = ("m, n, k", "m, k", "k, n", "m, n")


def _contract(
    lhs: str,
    rhs: str,
    acc: str,
    layout: tuple[str, str, str, str] = _PAIRS,
    inputs: str = "bf16",
    attrs: str = "",
) -> str:
    """A ``linalg.contract`` of operands of these shapes, the loops and maps ``layout``."""
    loops, *maps = layout
    maps = ", ".join(f"affine_map<({loops}) -> ({dims})>" for dims in maps)
    a, b, c = f"tensor<{lhs}x{inputs}>", f"tensor<{rhs}x{inputs}>", f"tensor<{acc}xf32>"
    return f"""
    func.func @f(%a: {a}, %b: {b}, %c: {c}) -> {c} {{
      %r = linalg.contract indexing_maps = [{maps}] {attrs}
          ins(%a, %b : {a}, {b}) outs(%c : {c}) -> {c}
      return %r : {c}
    }}"""


def _apply(build: Callable[[], ir.Module], source: str, *, amx: bool = True) -> str:
    """``source`` after the schedule ``build`` makes, on a target with or without AMX."""
    with (
        TargetInfo.override(features=amx_features(amx)),
        ir.Context(),
        ir.Location.unknown(),
    ):
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        schedule = build()  # kept: the sequence alone doesn't keep its module alive
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parts(text: str) -> list[tuple[str, str, str]]:
    """The operand shapes of the contractions, in order."""
    types = r"tensor<([\dx?]+)x(?:bf16|f32)>"
    return re.findall(
        rf"linalg\.contract .*ins\(.* : {types}, {types}\) outs\(.* : {types}\)", text
    )


@pytest.mark.parametrize(
    ("sizes", "parts", "pads"),
    [
        # The head dim of 40: 20 pairs in the scores, 40 columns in the output.
        ((64, 64, 20), [(64, 64, 16), (64, 64, 16)], 2),
        ((64, 40, 32), [(64, 32, 32), (64, 16, 32)], 2),
        ((40, 64, 32), [(32, 64, 32), (16, 64, 32)], 2),
        # A whole block after the register tiles of two.
        ((48, 32, 16), [(32, 32, 16), (16, 32, 16)], 0),
        ((32, 56, 16), [(32, 32, 16), (32, 16, 16), (32, 16, 16)], 2),
        # Less than a block.
        ((32, 32, 10), [(32, 32, 16)], 2),
        # A rest of one pair would be mostly zeros.
        ((32, 32, 17), [(32, 32, 16), (32, 32, 1)], 0),
        # Rests of rows alone are padded however few: a GEMM of one row, or of 17.
        ((1, 32, 16), [(16, 32, 16)], 2),
        ((17, 32, 16), [(16, 32, 16), (16, 32, 16)], 2),
        ((33, 64, 32), [(32, 64, 32), (16, 64, 32)], 2),
    ],
)
def test_pairs_are_split_and_padded(
    sizes: tuple[int, int, int], parts: list[tuple[int, int, int]], pads: int
) -> None:
    m, n, k = sizes
    source = _contract(f"{m}x{k}x2", f"{k}x{n}x2", f"{m}x{n}")
    text = _apply(split_amx_rests, source)
    assert _parts(text) == [
        (f"{m}x{k}x2", f"{k}x{n}x2", f"{m}x{n}") for m, n, k in parts
    ]
    assert text.count("tensor.pad") == pads


@pytest.mark.parametrize(
    ("sizes", "parts"),
    [
        ((32, 32, 80), [(32, 32, 64), (32, 32, 32)]),
        ((32, 40, 64), [(32, 32, 64), (32, 16, 64)]),
        ((40, 32, 64), [(32, 32, 64), (16, 32, 64)]),
        ((32, 32, 40), [(32, 32, 32), (32, 32, 8)]),
        # Rests of rows alone, padded however few (1/16 to 1/4 of a block).
        ((3, 32, 64), [(16, 32, 64)]),
        ((17, 32, 64), [(16, 32, 64), (16, 32, 64)]),
        ((20, 64, 32), [(16, 64, 32), (16, 64, 32)]),
    ],
)
def test_flat_operands_are_split_and_padded(
    sizes: tuple[int, int, int], parts: list[tuple[int, int, int]]
) -> None:
    m, n, k = sizes
    text = _apply(split_amx_rests, _contract(f"{m}x{k}", f"{k}x{n}", f"{m}x{n}", _FLAT))
    assert _parts(text) == [(f"{m}x{k}", f"{k}x{n}", f"{m}x{n}") for m, n, k in parts]


_BATCHED = ("b, m, n, k, p", "b, m, k, p", "b, k, n, p", "b, m, n")


@pytest.mark.parametrize(
    "source",
    [
        _contract("64x32x2", "32x64x2", "64x64"),
        _contract("16x16x2", "16x16x2", "16x16"),
        _contract("64x20x2", "20x64x2", "64x64", inputs="f32"),
        _contract("64x20x2", "20x64x2", "?x64").replace("64x20x2xbf16", "?x20x2xbf16"),
        _contract("2x64x20x2", "2x20x64x2", "2x64x64", _BATCHED),
        _contract("64x20", "64x20", "64x64", ("m, n, k", "m, k", "n, k", "m, n")),
        _contract("64x20x4", "20x64x4", "64x64"),
        _contract("64x20x2", "20x64x2", "64x64", attrs="{helion.amx_off}"),
        _contract("4x2x2", "2x4x2", "4x4"),
        _contract("1x16x2", "16x1x2", "1x1"),
        _contract("3x32", "32x3", "3x3", _FLAT),
        _contract("1x16x2", "16x16x2", "1x16", inputs="f32"),
    ],
    ids=[
        "whole_tiles",
        "one_block",
        "f32",
        "runtime_size",
        "batch_dim",
        "transposed_rhs",
        "four_elements",
        "kept_off_amx",
        "mostly_zeros",
        "one_row_and_one_column",
        "flat_rows_and_columns",
        "one_row_f32",
    ],
)
def test_other_contractions_are_left_alone(source: str) -> None:
    with ir.Context():
        expected = str(ir.Module.parse(source))
    assert _apply(split_amx_rests, source) == expected


def test_nothing_is_split_without_amx() -> None:
    source = _contract("64x20x2", "20x64x2", "64x64")
    with ir.Context():
        expected = str(ir.Module.parse(source))
    assert _apply(split_amx_rests, source, amx=False) == expected


# --- write_chained_accumulators -----------------------------------------------------

_CHAIN = """
#a = affine_map<(m, n, k, p) -> (m, k, p)>
#b = affine_map<(m, n, k, p) -> (k, n, p)>
#c = affine_map<(m, n, k, p) -> (m, n)>
#t = {{indexing_maps = [#a, #b, #c],
       iterator_types = ["parallel", "parallel", "reduction", "reduction"]}}
func.func @f(%a: vector<16x16x2x{t}>, %b: vector<16x16x2x{t}>, %m: memref<{size}xf32>,
             %v: vector<16x16xf32>, %n: index) -> vector<16x16xf32> {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f32
  {start}
  %r = vector.contract #t %a, %b, %acc
      : vector<16x16x2x{t}>, vector<16x16x2x{t}> into vector<16x16xf32>
  return %r : vector<16x16xf32>
}}
"""
_PRODUCT = (
    "vector.contract #t %a, %b, {acc} "
    ": vector<16x16x2x{t}>, vector<16x16x2x{t}> into vector<16x16xf32>"
)
_READ = (
    "%acc = vector.transfer_read %m[%c0, %c0], %zero {{in_bounds = [{0}, {0}]}} "
    ": memref<{1}xf32>, vector<16x16xf32>"
)
_LOOP = (
    "%acc = scf.for %i = %c0 to %n step %c1 iter_args(%x = %v) -> (vector<16x16xf32>) "
    "{ %y = " + _PRODUCT + " scf.yield %y : vector<16x16xf32> }"
)


def _chained(start: str, t: str = "bf16", size: str = "16x16") -> str:
    start = start.replace("{acc}", "%x" if "scf.for" in start else "%v")
    return _CHAIN.format(start=start.replace("{t}", t), t=t, size=size)


def _write_chained(source: str) -> str:
    def build() -> ir.Module:
        with schedule_boilerplate() as (schedule, named_seq):
            funcs = lh_transform.match_op(named_seq.bodyTarget, "func.func")
            write_chained_accumulators(funcs)
            transform.yield_()
        return schedule

    return _apply(build, source)


@pytest.mark.parametrize(
    "source",
    [
        _chained("%acc = " + _PRODUCT),
        _chained(_LOOP),
        _chained(_READ.format("false", "8x8"), size="8x8"),
    ],
    ids=["contraction", "loop", "padded_read"],
)
def test_chained_accumulator_goes_through_memory(source: str) -> None:
    text = _write_chained(source)
    buffer = re.search(r"(%\w+) = memref\.alloca\(\).* : memref<16x16xf32>", text)
    assert buffer is not None
    assert re.search(rf"vector\.transfer_write .*, {buffer[1]}\[", text)
    read = re.search(rf"(%\w+) = vector\.transfer_read {buffer[1]}\[", text)
    assert read is not None
    assert re.search(rf"vector\.contract .* %arg0, %arg1, {read[1]} :", text)


@pytest.mark.parametrize(
    "source",
    [
        _chained(_READ.format("true", "16x16")),
        _chained("%acc = arith.constant dense<0.0> : vector<16x16xf32>"),
        _chained("%acc = arith.negf %v : vector<16x16xf32>"),
        _chained("%acc = " + _PRODUCT, t="f32"),
    ],
    ids=["read", "constant", "other_op", "f32"],
)
def test_other_accumulators_are_left_alone(source: str) -> None:
    with ir.Context():
        expected = str(ir.Module.parse(source))
    assert _write_chained(source) == expected


# --- kernels ------------------------------------------------------------------------


def _gemm(a: Tensor, b: Tensor) -> Tensor:
    m, _ = a.shape
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for _ in hl.grid(1):
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            out[tm, tn] = acc + a[tm, :] @ b[:, tn]
    return out


def _gemm_of_pairs(a: Tensor, b: Tensor) -> Tensor:
    m, _, _ = a.shape
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for _ in hl.grid(1):
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            product = torch.einsum("mkp,knp->mn", a[tm, :, :], b[:, tn, :])
            out[tm, tn] = acc + product
    return out


@amx_host_only
@pytest.mark.parametrize("pairs", [True, False], ids=["pairs", "flat"])
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (32, 32, 40),  # a rest of K after one step, in one register tile
        (32, 32, 100),  # after a loop
        (64, 64, 40),  # with register loops
        (20, 32, 64),  # a rest of rows
        (32, 33, 64),  # of columns
        (8, 8, 32),  # of both, in one block
        (24, 24, 40),  # of all
        (17, 17, 18),
        (1, 32, 64),  # one row: padded to a block
        (17, 64, 64),  # a block and one row
    ],
)
def test_products_are_exact(m: int, n: int, k: int, pairs: bool) -> None:
    """Small integers: every product and sum is exact."""
    torch.manual_seed(0)
    a, b = (torch.randint(-3, 4, size).bfloat16() for size in ((m, k), (k, n)))
    expected = a.float() @ b.float()
    if pairs:
        a = a.view(m, k // 2, 2)
        b = b.view(k // 2, 2, n).permute(0, 2, 1).contiguous()
    kernel = helion.kernel(
        _gemm_of_pairs if pairs else _gemm,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=[m, n]),
    )
    assert torch.equal(kernel(a, b), expected)


def _contractions_and_amx_products(
    kernel: helion.Kernel, name: str, args: list[object]
) -> tuple[int, int]:
    """The kernel's contractions left after the AMX rewrite, and its tile products."""
    lowered = lower_opt_with_amx(
        generate_mlir(kernel, args),
        name,
        lambda stage, _: "x86.vector_contract_to_amx_dot_product" in stage,
    )
    assert lowered is not None
    text = str(lowered[1])
    return text.count("vector.contract"), text.count("amx.tile_mulf")


@pytest.mark.parametrize(
    ("m", "n", "k", "expected"), [(32, 32, 40, 8), (8, 8, 32, 1), (32, 33, 64, 4)]
)
def test_products_in_one_register_tile_are_on_amx(
    m: int, n: int, k: int, expected: int
) -> None:
    """The steps of K after each other, without loops around them, and a padded
    accumulator: they go through memory. A rest of one column stays off AMX."""
    kernel = helion.kernel(
        _gemm_of_pairs,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=[m, n]),
    )
    shapes = (m, k // 2, 2), (k // 2, n, 2)
    args = [torch.zeros(shape, dtype=torch.bfloat16) for shape in shapes]
    left, products = _contractions_and_amx_products(kernel, "_gemm_of_pairs", args)
    assert products == expected
    assert (left > 0) == (n == 33)


@pytest.mark.parametrize("m", [17, 33])
def test_a_rest_of_one_row_is_on_amx(m: int) -> None:
    """A block of rows and one more (a GEMM of 17 rows): the row is padded to a
    block, and no contraction is left off AMX (it was, element by element)."""
    kernel = helion.kernel(
        _gemm_of_pairs,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=[m, 32]),
    )
    shapes = (m, 32, 2), (32, 32, 2)
    args = [torch.zeros(shape, dtype=torch.bfloat16) for shape in shapes]
    left, products = _contractions_and_amx_products(kernel, "_gemm_of_pairs", args)
    assert left == 0
    assert products > 0


def test_one_row_stays_off_amx() -> None:
    """One row alone: the unit dim is folded before the rests are matched, so the
    product of a row and a matrix isn't padded (a known limit)."""
    kernel = helion.kernel(
        _gemm_of_pairs,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=[1, 32]),
    )
    args = [
        torch.zeros(shape, dtype=torch.bfloat16) for shape in ((1, 32, 2), (32, 32, 2))
    ]
    left, products = _contractions_and_amx_products(kernel, "_gemm_of_pairs", args)
    assert (left, products) != (0, 0) and products == 0


@pytest.mark.parametrize("dim", [20, 40, 48, 80])
def test_attention_is_all_on_amx(dim: int) -> None:
    """The 64x64 attention of ``test_attention_bf16_vnni_head_dim_40`` (with 40) had no
    AMX product, and one scalar product per pair and output element."""
    tensors = [torch.zeros(2, 64, dim, dtype=torch.bfloat16)] * 3
    args = [*tensors, hl.constexpr(dim**-0.5), hl.constexpr(True)]
    left, products = _contractions_and_amx_products(
        attention_kernel(64, 64), "_attention", args
    )
    assert left == 0
    assert products > 0


@amx_host_only
@pytest.mark.parametrize("dim", [20, 36, 48, 80])
def test_attention_values(dim: int) -> None:
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 64, dim).bfloat16() for _ in range(3))
    out = attention_kernel(64, 64)(q, k, v, hl.constexpr(dim**-0.5), hl.constexpr(True))
    expected = F.scaled_dot_product_attention(q.double(), k.double(), v.double())
    error = (out.double() - expected).abs().max() / expected.abs().max()
    assert error < 1e-2
