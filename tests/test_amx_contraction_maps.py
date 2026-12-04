"""Contractions whose dims aren't in the order the AMX rewrite takes them for.

Upstream's rewrite goes by the sizes of the operands: the ``[n, k]`` right operand of
``a @ b.T`` with ``16x32`` elements passed for ``32`` rows of K, so it read past the
end of ``b``, silently. It also took one row or column of 16 for a tile, and the results
of a K loop for the blocks of the tile row by row, in whatever order they came.
``widen_misread_amx_operands`` keeps off AMX what isn't ``(m, k) x (k, n) -> (m, n)``,
plain or in pairs along K, of whole blocks in that order."""

from __future__ import annotations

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

from tests.harness import amx_features

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import widen_misread_amx_operands

if TYPE_CHECKING:
    from collections.abc import Callable


def _right_transposed(a: Tensor, b: Tensor) -> Tensor:
    out = torch.empty([a.size(0), b.size(0)])
    for i, j in hl.tile([a.size(0), b.size(0)]):
        out[i, j] = a[i, :] @ b[j, :].T
    return out


def _right_transposed_k(a: Tensor, b: Tensor) -> Tensor:
    """K in steps of 32."""
    out = torch.empty([a.size(0), b.size(0)])
    for i, j in hl.tile([a.size(0), b.size(0)]):
        acc = hl.zeros([i, j])
        for k in hl.tile(a.size(1), block_size=32):
            acc = acc + a[i, k] @ b[j, k].T
        out[i, j] = acc
    return out


def _output_transposed(a: Tensor, b: Tensor) -> Tensor:
    """``(a @ b.T).T``: the accumulator is ``[n, m]``."""
    out = torch.empty([b.size(0), a.size(0)])
    for j, i in hl.tile([b.size(0), a.size(0)]):
        out[j, i] = torch.einsum("mk,nk->nm", a[i, :], b[j, :])
    return out


_KERNELS = {
    "right": (_right_transposed, lambda a, b: a @ b.T),
    "right_k": (_right_transposed_k, lambda a, b: a @ b.T),
    "output": (_output_transposed, lambda a, b: b @ a.T),
}


def _small(*shape: int) -> Tensor:
    """Small integers: products and sums of them are exact."""
    return torch.randint(-1, 2, shape).to(torch.bfloat16)


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("name", "m", "n", "k", "sizes"),
    [
        ("right", 16, 16, 32, (16, 16)),
        ("right_k", 32, 16, 32, (32, 16)),
        ("right_k", 30, 20, 40, (16, 16)),
        ("output", 16, 16, 32, (16, 16)),
        ("output", 32, 32, 64, (32, 32)),
    ],
    ids=str,
)
def test_transposed_operands(
    name: str, m: int, n: int, k: int, sizes: tuple[int, int]
) -> None:
    torch.manual_seed(0)
    body, expected = _KERNELS[name]
    a, b = _small(m, k), _small(n, k)
    kernel: Callable = helion.kernel(
        body,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=sizes),
    )
    assert torch.equal(kernel(a, b), expected(a.float(), b.float()))


def _plain(a: Tensor, b: Tensor, bias: Tensor, out: Tensor) -> None:
    """Whole rows of the output."""
    for i in hl.tile(a.size(0)):
        out[i, :] = (bias[i, :] + a[i, :] @ b[:, :]).to(out.dtype)


def _packed(a: Tensor, b: Tensor, bias: Tensor, out: Tensor) -> None:
    """The same with K in pairs."""
    k = b.size(0) // 2
    for i in hl.tile(a.size(0)):
        left = a[i, :]
        pairs = b[:, :].reshape(k, 2, b.size(1)).permute(0, 2, 1)
        product = torch.einsum("mcv,cnv->mn", left.reshape(left.size(0), k, 2), pairs)
        out[i, :] = (bias[i, :] + product).to(out.dtype)


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("body", "m", "n", "k"),
    [
        (_plain, 17, 32, 32),
        (_plain, 32, 17, 32),
        (_packed, 17, 17, 32),
    ],
    ids=lambda value: getattr(value, "__name__", str(value)),
)
def test_one_row_or_column_next_to_a_whole_block(
    body: Callable, m: int, n: int, k: int
) -> None:
    """A last tile of 17 rows didn't compile."""
    torch.manual_seed(0)
    a, b, bias = _small(m, k), _small(k, n), _small(m, n).float()
    out = torch.zeros(m, n, dtype=torch.bfloat16)
    helion.kernel(
        body,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[32]),
    )(a, b, bias, out)
    assert torch.equal(out.float(), bias + a.float() @ b.float())


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[1, 16])
)
def _attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Attention without the softmax, so that it's exact."""
    out = torch.empty(q.shape)
    for b, i in hl.tile([q.size(0), q.size(1)]):
        weights = torch.einsum("bqd,bkd->bqk", q[b, i, :], k[b, :, :])
        out[b, i, :] = torch.einsum("bqk,bkd->bqd", weights, v[b, :, :])
    return out


@pytest.mark.isolated
def test_attention_of_one_amx_step() -> None:
    torch.manual_seed(0)
    q, k, v = (_small(2, 16, 32) for _ in range(3))
    weights = q.float() @ k.float().mT
    assert torch.equal(_attention(q, k, v), weights @ v.float())


def _contraction(
    lhs: str, rhs: str, acc: str, maps: tuple[str, str, str], loops: str
) -> str:
    """One contraction reading its operands whole."""
    read = "{in_bounds = [%s]}"
    reads = "\n".join(
        f"  %{name} = vector.transfer_read %m{name}"
        f"[{', '.join(['%c0'] * shape.count('x'))}], %z{element} "
        f"{read % ', '.join(['true'] * shape.count('x'))} "
        f": memref<{shape}>, vector<{shape}>"
        for name, shape, element in (
            ("l", lhs, "b"),
            ("r", rhs, "b"),
            ("a", acc, "f"),
        )
    )
    kinds = ", ".join(
        '"reduction"' if loop in "kv" else '"parallel"' for loop in loops.split(", ")
    )
    indexing = ", ".join(f"affine_map<({loops}) -> ({m})>" for m in maps)
    return f"""
func.func @f(%ml: memref<{lhs}>, %mr: memref<{rhs}>, %ma: memref<{acc}>) {{
  %c0 = arith.constant 0 : index
  %zb = arith.constant 0.0 : bf16
  %zf = arith.constant 0.0 : f32
{reads}
  %c = vector.contract {{indexing_maps = [{indexing}], iterator_types = [{kinds}],
      kind = #vector.kind<add>}} %l, %r, %a
      : vector<{lhs}>, vector<{rhs}> into vector<{acc}>
  vector.transfer_write %c, %ma[{", ".join(["%c0"] * acc.count("x"))}]
      {read % ", ".join(["true"] * acc.count("x"))} : vector<{acc}>, memref<{acc}>
  return
}}
"""


def _widened(source: str, products: int = 1) -> bool:
    """Whether the op changes ``source``; it then widens both operands of each of the
    ``products``."""
    with (
        TargetInfo.override(features=amx_features(True)),
        ir.Context(),
        ir.Location.unknown(),
    ):
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            widen_misread_amx_operands(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        after = str(module)
    assert after == before or after.count("arith.extf") == 2 * products
    return after != before


_BLOCK = "16x16xf32"
_FLAT = "m, n, k"
_PAIRS = "m, n, k, v"


@pytest.mark.parametrize(
    "contraction",
    [
        ("16x32xbf16", "16x32xbf16", _BLOCK, ("m, k", "n, k", "m, n"), _FLAT),
        ("32x16xbf16", "32x16xbf16", _BLOCK, ("k, m", "k, n", "m, n"), _FLAT),
        ("16x32xbf16", "32x16xbf16", _BLOCK, ("m, k", "k, n", "n, m"), _FLAT),
        ("32x16xbf16", "16x32xbf16", _BLOCK, ("k, n", "m, k", "m, n"), _FLAT),
        (
            "16x16x2xbf16",
            "16x16x2xbf16",
            _BLOCK,
            ("m, k, v", "n, k, v", "m, n"),
            _PAIRS,
        ),
        (
            "16x16x2xbf16",
            "16x16x2xbf16",
            _BLOCK,
            ("k, m, v", "k, n, v", "m, n"),
            _PAIRS,
        ),
        (
            "16x16x2xbf16",
            "16x16x2xbf16",
            _BLOCK,
            ("m, k, v", "k, n, v", "n, m"),
            _PAIRS,
        ),
        # A single row or column.
        ("1x32xbf16", "32x16xbf16", "1x16xf32", ("m, k", "k, n", "m, n"), _FLAT),
        ("16x32xbf16", "32x1xbf16", "16x1xf32", ("m, k", "k, n", "m, n"), _FLAT),
    ],
    ids=[
        "right",
        "left",
        "output",
        "swapped",
        "right_2",
        "left_2",
        "output_2",
        "row",
        "column",
    ],
)
def test_other_maps_are_kept_off_amx(contraction: tuple) -> None:
    assert _widened(_contraction(*contraction))


@pytest.mark.parametrize(
    "contraction",
    [
        ("16x32xbf16", "32x16xbf16", _BLOCK, ("m, k", "k, n", "m, n"), _FLAT),
        (
            "16x16x2xbf16",
            "16x16x2xbf16",
            _BLOCK,
            ("m, k, v", "k, n, v", "m, n"),
            _PAIRS,
        ),
        # A dim of one batch.
        (
            "1x16x16x2xbf16",
            "1x16x16x2xbf16",
            "1x16x16xf32",
            ("b, m, k, v", "b, k, n, v", "b, m, n"),
            "b, m, n, k, v",
        ),
        # No AMX block.
        ("8x32xbf16", "16x32xbf16", "8x16xf32", ("m, k", "n, k", "m, n"), _FLAT),
    ],
    ids=["plain", "pairs", "batch", "other_size"],
)
def test_amx_maps_are_left_alone(contraction: tuple) -> None:
    assert not _widened(_contraction(*contraction))


def _k_loop(blocks: list[tuple[int, int]]) -> str:
    """A flat 2x2 tile whose products are in the order of ``blocks``."""
    v = "vector<16x16xf32>"
    read = "{in_bounds = [true, true]}"
    starts = "\n".join(
        f"  %i{i} = vector.transfer_read %c[%c{16 * m}, %c{16 * n}], %zf {read} "
        f": memref<32x32xf32>, {v}"
        for i, (m, n) in enumerate(blocks)
    )
    products = "\n".join(
        f"""    %s{i} = vector.contract {{indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
        affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
        iterator_types = ["parallel", "parallel", "reduction"],
        kind = #vector.kind<add>}} %l{m}, %r{n}, %x{i}
        : vector<16x32xbf16>, vector<32x16xbf16> into {v}"""
        for i, (m, n) in enumerate(blocks)
    )
    writes = "\n".join(
        f"  vector.transfer_write %t#{i}, %c[%c{16 * m}, %c{16 * n}] {read} "
        f": {v}, memref<32x32xf32>"
        for i, (m, n) in enumerate(blocks)
    )
    arguments = ", ".join(f"%x{i} = %i{i}" for i in range(4))
    types = ", ".join([v] * 4)
    slice_a = "memref<32x32xbf16, strided<[64, 1], offset: ?>>"
    slice_b = "memref<32x32xbf16, strided<[32, 1], offset: ?>>"
    return f"""
func.func @f(%a: memref<32x64xbf16>, %b: memref<64x32xbf16>, %c: memref<32x32xf32>) {{
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %zb = arith.constant 0.0 : bf16
  %zf = arith.constant 0.0 : f32
{starts}
  %t:4 = scf.for %k = %c0 to %c64 step %c32 iter_args({arguments}) -> ({types}) {{
    %sa = memref.subview %a[0, %k] [32, 32] [1, 1] : memref<32x64xbf16> to {slice_a}
    %sb = memref.subview %b[%k, 0] [32, 32] [1, 1] : memref<64x32xbf16> to {slice_b}
    %l0 = vector.transfer_read %sa[%c0, %c0], %zb {read} : {slice_a}, vector<16x32xbf16>
    %l1 = vector.transfer_read %sa[%c16, %c0], %zb {read} : {slice_a}, vector<16x32xbf16>
    %r0 = vector.transfer_read %sb[%c0, %c0], %zb {read} : {slice_b}, vector<32x16xbf16>
    %r1 = vector.transfer_read %sb[%c0, %c16], %zb {read} : {slice_b}, vector<32x16xbf16>
{products}
    scf.yield %s0, %s1, %s2, %s3 : {types}
  }}
{writes}
  return
}}
"""


@pytest.mark.parametrize(
    ("blocks", "widened"),
    [
        ([(0, 0), (0, 1), (1, 0), (1, 1)], False),
        ([(0, 0), (1, 0), (0, 1), (1, 1)], True),
        ([(1, 0), (1, 1), (0, 0), (0, 1)], True),
        ([(0, 1), (0, 0), (1, 1), (1, 0)], True),
    ],
    ids=["by_row", "by_column", "rows_swapped", "columns_swapped"],
)
def test_order_of_the_blocks_in_a_k_loop(
    blocks: list[tuple[int, int]], widened: bool
) -> None:
    assert _widened(_k_loop(blocks), 4) == widened
