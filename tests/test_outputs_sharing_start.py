"""Several outputs of one tile, computed from one value, e.g. the zeros two products
start from.

Empty tensor elimination computes the first output's value right in the output; the
later ones, computed from the same start in the same memory, were then overwritten by
it: ``second`` came out as ``first``. ``copy_overwritten_sources`` gives them a start
of their own, or copies them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest
import torch
from torch import Tensor

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import copy_overwritten_sources

if TYPE_CHECKING:
    from collections.abc import Callable


def _whole(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> tuple[Tensor, Tensor]:
    """Whole K, no accumulators."""
    m, n = a.size(0), b.size(1)
    first = torch.empty([m, n], dtype=a.dtype)
    second = torch.empty([m, n], dtype=a.dtype)
    for i, j in hl.tile([m, n]):
        first[i, j] = a[i, :] @ b[:, j]
        second[i, j] = c[i, :] @ b[:, j]
    return first, second


def _nests(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> tuple[Tensor, Tensor]:
    """A loop nest per output."""
    m, n = a.size(0), b.size(1)
    first = torch.empty([m, n], dtype=a.dtype)
    second = torch.empty([m, n], dtype=a.dtype)
    for i, j in hl.tile([m, n]):
        first[i, j] = a[i, :] @ b[:, j]
    for i, j in hl.tile([m, n]):
        second[i, j] = c[i, :] @ b[:, j]
    return first, second


def _pair(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> tuple[Tensor, Tensor]:
    """Two products in K loops of their own."""
    m, n = a.size(0), b.size(1)
    first = torch.empty([m, n], dtype=torch.float32)
    second = torch.empty([m, n], dtype=torch.float32)
    for i, j in hl.tile([m, n]):
        x = hl.zeros([i, j], dtype=torch.float32)
        y = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            x = x + a[i, k] @ b[k, j]
        for k in hl.tile(a.size(1)):
            y = y + c[i, k] @ b[k, j]
        first[i, j] = x
        second[i, j] = y
    return first, second


def _zeros(
    a: Tensor, b: Tensor, c: Tensor, d: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Three products, each in a K loop of its own, and a reduction."""
    m, n = a.size(0), b.size(1)
    first = torch.empty([m, n], dtype=torch.float32)
    second = torch.empty([m, n], dtype=torch.float32)
    third = torch.empty([m, n], dtype=torch.float32)
    total = torch.empty([m, n], dtype=torch.float32)
    for i, j in hl.tile([m, n]):
        x = hl.zeros([i, j], dtype=torch.float32)
        y = hl.zeros([i, j], dtype=torch.float32)
        z = hl.zeros([i, j], dtype=torch.float32)
        s = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            x = x + a[i, k] @ b[k, j]
        for k in hl.tile(a.size(1)):
            y = y + c[i, k] @ b[k, j]
            z = z - a[i, k] @ b[k, j]
            s = s + c[i, k].to(torch.float32).sum(1, keepdim=True)
        first[i, j] = x
        second[i, j] = y
        third[i, j] = z
        total[i, j] = s
    return first, second, third, total


def _tile(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Two products from a tile of ``d``; the outputs aren't in the order of the
    steps of their accumulator."""
    m, n = a.size(0), b.size(1)
    last = torch.empty([m, n], dtype=torch.float32)
    middle = torch.empty([m, n], dtype=torch.float32)
    other = torch.empty([m, n], dtype=torch.float32)
    for i, j in hl.tile([m, n]):
        start = d[i, j].to(torch.float32) + 1.0
        x = start
        for k in hl.tile(a.size(1)):
            x = x + a[i, k] @ b[k, j]
        y = x
        z = start
        for k in hl.tile(a.size(1)):
            y = y + c[i, k] @ b[k, j]
            z = z - c[i, k] @ b[k, j]
        last[i, j] = y
        middle[i, j] = x
        other[i, j] = z
    return last, middle, other


def _expected(name: str, *args: Tensor) -> tuple[Tensor, ...]:
    a, b, c, d = (x.double() for x in args)
    ab, cb = a @ b, c @ b
    if name == "zeros":
        return ab, cb, -ab, c.sum(1, keepdim=True).expand_as(ab)
    if name == "tile":
        return d + 1 + ab + cb, d + 1 + ab, d + 1 - cb
    return ab, cb


# With their number of block sizes.
_KERNELS = {
    "whole": (_whole, 2),
    "nests": (_nests, 4),
    "pair": (_pair, 4),
    "zeros": (_zeros, 4),
    "tile": (_tile, 4),
}


def _check(name: str, m: int, n: int, k: int, dtype: torch.dtype, static: bool) -> None:
    """Small integers: exact."""
    body, sizes = _KERNELS[name]
    generator = torch.Generator().manual_seed(0)
    args = [
        torch.randint(-1, 2, shape, generator=generator).to(dtype)
        for shape in ((m, k), (k, n), (m, k), (m, n))
    ]
    kernel = helion.kernel(
        body,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[32] * sizes),
    )
    for out, expected in zip(kernel(*args), _expected(name, *args), strict=True):
        assert torch.equal(out.double(), expected)


@pytest.mark.parametrize("pipeline", ["opt", "scalar"])
@pytest.mark.parametrize("name", _KERNELS)
def test_one_small_tile(
    name: str, pipeline: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HELION_MLIR_PIPELINE", pipeline)
    _check(name, 8, 8, 8, torch.float32, True)


@pytest.mark.parametrize(
    ("name", "shape", "dtype", "static"),
    [
        ("zeros", (64, 64, 64), torch.bfloat16, True),
        ("tile", (40, 64, 64), torch.float32, False),  # partial tiles, runtime shapes
    ],
    ids=str,
)
def test_outputs_of_one_tile_are_independent(
    name: str, shape: tuple[int, int, int], dtype: torch.dtype, static: bool
) -> None:
    _check(name, *shape, dtype, static)


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[4]))
def _scans(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Their first column is the same."""
    total = torch.empty_like(x)
    product = torch.empty_like(x)
    again = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        total[t, :] = torch.cumsum(x[t, :], dim=1)
        product[t, :] = torch.cumprod(x[t, :], dim=1)
        again[t, :] = torch.cumsum(2 * x[t, :], dim=1)
    return product, total, again


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[4]))
def _extremes(x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Two values and their positions."""
    largest = torch.empty([x.size(0)], dtype=x.dtype)
    at_largest = torch.empty([x.size(0)], dtype=torch.int64)
    smallest = torch.empty([x.size(0)], dtype=x.dtype)
    at_smallest = torch.empty([x.size(0)], dtype=torch.int64)
    for t in hl.tile(x.size(0)):
        at_largest[t] = torch.argmax(x[t, :], dim=1)
        largest[t] = torch.amax(x[t, :], dim=1)
        at_smallest[t] = torch.argmin(x[t, :], dim=1)
        smallest[t] = torch.amin(x[t, :], dim=1)
    return largest, at_largest, smallest, at_smallest


@pytest.mark.parametrize("rows", [4, 13])
def test_scans_and_reductions_of_one_tile(rows: int) -> None:
    x = (torch.arange(rows * 5.0).view(rows, 5) * 7) % 11 + 1
    for out, expected in zip(
        _scans(x), (x.cumprod(1), x.cumsum(1), 2 * x.cumsum(1)), strict=True
    ):
        assert torch.equal(out, expected)
    expected = (x.amax(1), x.argmax(1), x.amin(1), x.argmin(1))
    for out, value in zip(_extremes(x), expected, strict=True):
        assert torch.equal(out, value)


def _moments(x: Tensor) -> tuple[Tensor, Tensor]:
    """Running sums of the values and of their squares."""
    total = torch.empty([x.size(0)], dtype=x.dtype)
    squares = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        s = hl.zeros([t], dtype=x.dtype)
        for u in hl.tile(x.size(1)):
            s = s + x[t, u].sum(1)
        total[t] = s
        q = hl.zeros([t], dtype=x.dtype)
        for u in hl.tile(x.size(1)):
            q = q + (x[t, u] * x[t, u]).sum(1)
        squares[t] = q
    return total, squares


def _sum_and_zeros(x: Tensor) -> tuple[Tensor, Tensor]:
    total = torch.empty([x.size(0)], dtype=x.dtype)
    zeros = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        s = hl.zeros([t], dtype=x.dtype)
        zeros[t] = s
        for u in hl.tile(x.size(1)):
            s = s + x[t, u].sum(1)
        total[t] = s
    return total, zeros


# An inner loop of one trip, which folds away, of two, and of several.
@pytest.mark.parametrize(
    ("shape", "block"), [((16, 8), 8), ((9, 2), 1), ((64, 64), 16)], ids=str
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64], ids=["f32", "i64"])
@pytest.mark.parametrize("pipeline", ["opt", "scalar"])
def test_running_sums_of_one_tile(
    shape: tuple[int, int],
    block: int,
    dtype: torch.dtype,
    pipeline: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HELION_MLIR_PIPELINE", pipeline)
    x = (torch.arange(shape[0] * shape[1]).view(shape) % 7 - 2).to(dtype)

    def run(body: Callable, loops: int) -> tuple[Tensor, Tensor]:
        config = helion.Config(block_sizes=[16] + [block] * loops)
        return helion.kernel(body, backend="mlir", static_shapes=True, config=config)(x)

    total, squares = run(_moments, 2)
    assert torch.equal(total, x.sum(1))
    assert torch.equal(squares, (x * x).sum(1))
    total, zeros = run(_sum_and_zeros, 1)
    assert torch.equal(total, x.sum(1))
    assert torch.equal(zeros, torch.zeros_like(total))


def _applied(body: str, first: str, second: str) -> tuple[str, str]:
    """Tiles ``first`` and ``second`` committed to ``%x`` and ``%y``, as printed, and
    after the transform op alone."""
    tile = "tensor<8x8xf32>"
    whole = "tensor<4x8x8xf32>"
    slice_ = f"[%i, 0, 0] [1, 8, 8] [1, 1, 1] : {tile} into {whole}"
    source = f"""
func.func @f(%a: {tile}, %b: {tile}, %c: {tile}, %x0: {whole}, %y0: {whole})
    -> ({whole}, {whole}) {{
  %f0 = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %v0 = arith.constant dense<0.0> : vector<8xf32>
  %r:2 = scf.forall (%i) in (4) shared_outs(%x = %x0, %y = %y0) -> ({whole}, {whole}) {{
    %e = tensor.empty() : {tile}
    {body}
    scf.forall.in_parallel {{
      tensor.parallel_insert_slice {first} into %x{slice_}
      tensor.parallel_insert_slice {second} into %y{slice_}
    }}
  }}
  return %r#0, %r#1 : {whole}, {whole}
}}
"""
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            copy_overwritten_sources(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return before, str(module)


def _product(result: str, left: str, start: str) -> str:
    return (
        f"{result} = linalg.matmul ins({left}, %b : tensor<8x8xf32>, tensor<8x8xf32>) "
        f"outs({start} : tensor<8x8xf32>) -> tensor<8x8xf32>\n"
    )


def _fill(result: str, dest: str = "%e") -> str:
    return (
        f"{result} = linalg.fill ins(%f0 : f32) outs({dest} : tensor<8x8xf32>) "
        "-> tensor<8x8xf32>\n"
    )


_ROW = """%s{0} = vector.transfer_write %v0, {1}[{2}, %c0] {{in_bounds = [true]}}
      : vector<8xf32>, tensor<8x8xf32>
"""
_STARTS = {
    "fill": (_fill("%s"), "linalg.fill"),
    "writes": (_ROW.format("0", "%e", "%c0") + _ROW.format("", "%s0", "%c1"), "write"),
    "loop": (
        "%s = scf.for %j = %c0 to %c8 step %c1 iter_args(%t = %e) -> (tensor<8x8xf32>) {\n"
        + _ROW.format("1", "%t", "%j")
        + "scf.yield %s1 : tensor<8x8xf32>\n}\n",
        "scf.for %",
    ),
}


@pytest.mark.parametrize("start", _STARTS)
def test_second_product_gets_its_own_start(start: str) -> None:
    ops, name = _STARTS[start]
    body = ops + _product("%p", "%a", "%s") + _product("%q", "%c", "%s")
    before, after = _applied(body, "%p", "%q")
    assert "alloc_tensor" not in after
    assert after.count(name) == 2 * before.count(name)
    starts = [
        line.split("outs(")[1].split()[0]
        for line in after.splitlines()
        if "linalg.matmul" in line
    ]
    assert len(starts) == len(set(starts)) == 2


# A scan's first column.
_INSERTED = """%k = tensor.extract_slice %a[0, 0] [8, 1] [1, 1]
        : tensor<8x8xf32> to tensor<8x1xf32>
    %s = tensor.insert_slice %k into %e[0, 0] [8, 1] [1, 1]
        : tensor<8x1xf32> into tensor<8x8xf32>
"""
_LOADED = """%s = linalg.map { arith.addf } ins(%a, %c : tensor<8x8xf32>, tensor<8x8xf32>)
        outs(%e : tensor<8x8xf32>)
"""


@pytest.mark.parametrize(
    ("body", "first", "second"),
    [
        # A start that's not made of constants.
        (_LOADED + _product("%p", "%a", "%s") + _product("%q", "%c", "%s"), "%p", "%q"),
        (
            _INSERTED + _product("%p", "%a", "%s") + _product("%q", "%c", "%s"),
            "%p",
            "%q",
        ),
        # The first output is computed from the second one.
        (
            _fill("%s") + _product("%p", "%a", "%s") + _product("%q", "%c", "%p"),
            "%q",
            "%p",
        ),
    ],
    ids=["computed_start", "inserted_start", "later_step_first"],
)
def test_second_source_is_copied(body: str, first: str, second: str) -> None:
    _, after = _applied(body, first, second)
    copies = [line for line in after.splitlines() if "alloc_tensor() copy" in line]
    assert len(copies) == 1
    copy = copies[0].split(" = ")[0].strip()
    assert f"parallel_insert_slice {copy} into" in after


@pytest.mark.parametrize(
    ("body", "first", "second"),
    [
        # Each from its own start, also in one empty tensor: every use gets its own.
        (
            _fill("%s")
            + _fill("%t")
            + _product("%p", "%a", "%s")
            + _product("%q", "%c", "%t"),
            "%p",
            "%q",
        ),
        # The second output is computed from the first one, which is read again.
        (
            _fill("%s") + _product("%p", "%a", "%s") + _product("%q", "%c", "%p"),
            "%p",
            "%q",
        ),
        (_fill("%s") + _product("%p", "%a", "%s"), "%p", "%p"),
        (_fill("%s") + _product("%p", "%a", "%s"), "%p", "%c"),
    ],
    ids=["own_starts", "later_step_second", "same_value", "another_tensor"],
)
def test_other_outputs_are_left_alone(body: str, first: str, second: str) -> None:
    before, after = _applied(body, first, second)
    assert after == before
