"""bf16 GEMMs accumulated in loops that upstream's AMX rewrite rebuilds wrong.

The rewrite moves the products of a K loop (and of the loop around it) into new loops
above the old ones. For a flat right operand it packs each block one iteration ahead.
That's right for some loops only, and it doesn't check them: wrong values, silently.
``widen_misread_amx_operands`` keeps the other ones off AMX."""

from __future__ import annotations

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

amx_host_only = pytest.mark.skipif(
    not TargetInfo.host().is_supported("amx"), reason="executes AMX code"
)


def _small(*shape: int) -> Tensor:
    """Small integers: their GEMMs are exact."""
    return torch.randint(-1, 2, shape).to(torch.bfloat16)


def _run(fn, *args) -> Tensor:
    config = helion.Config(block_sizes=[])
    return helion.kernel(fn, static_shapes=True, backend="mlir", config=config)(*args)


def _batch_sum(
    a: Tensor, b: Tensor, first: hl.constexpr, first_k: hl.constexpr
) -> Tensor:
    """The sum of ``a[t] @ b[t]`` from batch ``first`` and element ``first_k`` of K."""
    out = torch.empty([a.size(1), b.size(2)])
    for i, j in hl.tile([a.size(1), b.size(2)], block_size=[32, 32]):
        acc = hl.zeros([i, j])
        for t in hl.tile(first, a.size(0), block_size=1):
            for k in hl.tile(first_k, a.size(2), block_size=32):
                acc = acc + torch.einsum("tmk,tkn->mn", a[t, i, k], b[t, k, j])
        out[i, j] = acc
    return out


def _batches_apart(a: Tensor, b: Tensor) -> Tensor:
    """The sum of ``a[t] @ b[t + 1]``."""
    out = torch.empty([a.size(1), b.size(2)])
    for i, j in hl.tile([a.size(1), b.size(2)], block_size=[32, 32]):
        acc = hl.zeros([i, j])
        for t in hl.tile(a.size(0), block_size=1):
            acc = acc + torch.einsum("tmk,tkn->mn", a[t, i, :], b[t.index + 1, :, j])
        out[i, j] = acc
    return out


def _next_batches(a: Tensor, b: Tensor) -> Tensor:
    """The sum of ``a[t] @ b[t, t + 1]``: two offsets move with the loop."""
    out = torch.empty([a.size(1), b.size(3)])
    for i, j in hl.tile([a.size(1), b.size(3)], block_size=[32, 32]):
        acc = hl.zeros([i, j])
        for t in hl.tile(a.size(0), block_size=1):
            acc = acc + torch.einsum("tmk,tkn->mn", a[t, i, :], b[t, t.begin + 1, :, j])
        out[i, j] = acc
    return out


def _suffix_sums(a: Tensor, b: Tensor) -> Tensor:
    """``out[s]`` is the sum of ``a[t] @ b[t]`` from batch ``s``, also of none."""
    out = torch.empty([a.size(0) + 1, a.size(1), b.size(2)])
    for s in hl.grid(a.size(0) + 1):
        for i, j in hl.tile([a.size(1), b.size(2)], block_size=[32, 32]):
            acc = hl.zeros([i, j])
            for t in hl.tile(s, a.size(0), block_size=1):
                acc = acc + torch.einsum("tmk,tkn->mn", a[t, i, :], b[t, :, j])
            out[s, i, j] = acc
    return out


def _negated_each_step(a: Tensor, x: Tensor) -> Tensor:
    out = torch.empty([a.size(0), x.size(1)])
    for _ in hl.grid(1):
        acc = hl.zeros([32, 32])
        for k in hl.tile(a.size(1), block_size=32):
            acc = acc + a[:, k] @ x[k, :]
            x[:, :] = -x[:, :]
        out[:, :] = acc
    return out


def _negated_each_step_vnni(a: Tensor, x: Tensor) -> Tensor:
    out = torch.empty([a.size(0), x.size(1)])
    for _ in hl.grid(1):
        acc = hl.zeros([32, 32])
        for k in hl.tile(a.size(1), block_size=16):
            acc = acc + torch.einsum("mcv,cnv->mn", a[:, k, :], x[k, :, :])
            x[:, :, :] = -x[:, :, :]
        out[:, :] = acc
    return out


@amx_host_only
@pytest.mark.isolated
@pytest.mark.parametrize(
    ("k", "first", "first_k"), [(64, 0, 0), (64, 1, 0), (96, 0, 32)]
)
def test_batch_sums_from_any_start(k: int, first: int, first_k: int) -> None:
    torch.manual_seed(0)
    a, b = _small(4, 32, k), _small(4, k, 32)
    out = _run(_batch_sum, a, b, hl.constexpr(first), hl.constexpr(first_k))
    expected = torch.einsum(
        "tmk,tkn->mn", a[first:, :, first_k:].double(), b[first:, first_k:].double()
    )
    assert torch.equal(out.double(), expected)


@amx_host_only
@pytest.mark.isolated
def test_batch_sums_from_a_start_known_at_run_time() -> None:
    torch.manual_seed(0)
    a, b = _small(3, 32, 64), _small(3, 64, 32)
    products = a.double() @ b.double()
    expected = [products[s:].sum(0) for s in range(4)]
    assert torch.equal(_run(_suffix_sums, a, b).double(), torch.stack(expected))


@amx_host_only
@pytest.mark.isolated
def test_batches_of_the_operands_apart() -> None:
    torch.manual_seed(0)
    a, b = _small(3, 32, 64), _small(4, 64, 32)
    expected = (a.double() @ b[1:].double()).sum(0)
    assert torch.equal(_run(_batches_apart, a, b).double(), expected)


@amx_host_only
@pytest.mark.isolated
def test_two_offsets_that_move_with_the_loop() -> None:
    torch.manual_seed(0)
    a, b = _small(3, 32, 64), _small(3, 4, 64, 32)
    expected = sum(a[t].double() @ b[t, t + 1].double() for t in range(3))
    assert torch.equal(_run(_next_batches, a, b).double(), expected)


@amx_host_only
@pytest.mark.isolated
@pytest.mark.parametrize("vnni", [False, True], ids=["flat", "vnni"])
def test_operand_written_in_the_k_loop(vnni: bool) -> None:
    """Every second block of K is of the negated operand."""
    torch.manual_seed(0)
    a, x = _small(32, 96), _small(96, 32)
    signs = torch.tensor([1.0, -1.0, 1.0]).repeat_interleave(32)
    expected = (a.double() * signs.double()) @ x.double()
    if vnni:
        pairs = x.view(48, 2, 32).transpose(1, 2).contiguous()
        out = _run(_negated_each_step_vnni, a.view(32, 48, 2), pairs)
    else:
        out = _run(_negated_each_step, a, x)
    assert torch.equal(out.double(), expected)


def _nest(
    *,
    outer: tuple[str, str, str] = ("%c0", "%c4", "%c1"),
    inner: tuple[str, str, str] = ("%c0", "%c96", "%c32"),
    lhs: str = "%t, %i, %k",
    row: str = "%i",
    body: str = "",
    vnni: bool = False,
) -> str:
    """A 32x32 tile accumulated over ``t`` and K in four blocks, as the rewrite takes
    it. ``lhs``: the offsets of the left operand's view; ``row``: what ``%j``, which
    may be one of them, is twice of."""
    v, pair, dim = ("x2", ", 2", ", v") if vnni else ("", "", "")
    k, strides = (16, ("192, 2", "64, 2")) if vnni else (32, ("96", "32"))
    a_type, b_type = f"memref<4x64x96{v}xbf16>", f"memref<4x96x32{v}xbf16>"
    a_view = f"memref<32x{k}{v}xbf16, strided<[{strides[0]}, 1], offset: ?>>"
    b_view = f"memref<{k}x32{v}xbf16, strided<[{strides[1]}, 1], offset: ?>>"
    zeros, ones = (", 0" if vnni else ""), (", 1" if vnni else "")
    at = ", %c0" if vnni else ""
    a_vector, b_vector = f"vector<16x{k}{v}xbf16>", f"vector<{k}x16{v}xbf16>"
    bounds = f"{{in_bounds = [true, true{', true' if vnni else ''}]}}"
    blocks = [(row, column) for row in (0, 1) for column in (0, 1)]
    at16 = ["%c0", "%c16"]
    reads = "\n".join(
        f"%l{x} = vector.transfer_read %a[{at16[x]}, %c0{at}], %z {bounds}"
        f" : {a_view}, {a_vector}\n"
        f"%r{x} = vector.transfer_read %b[%c0, {at16[x]}{at}], %z {bounds}"
        f" : {b_view}, {b_vector}"
        for x in (0, 1)
    )
    products = "\n".join(
        f"%p{n} = vector.contract #t %l{row}, %r{column}, %y{n}"
        f" : {a_vector}, {b_vector} into vector<16x16xf32>"
        for n, (row, column) in enumerate(blocks)
    )
    writes = "\n".join(
        f"vector.transfer_write %s#{n}, %out[{at16[row]}, {at16[column]}]"
        " {in_bounds = [true, true]} : vector<16x16xf32>, memref<32x32xf32>"
        for n, (row, column) in enumerate(blocks)
    )
    tiles = ", ".join(["vector<16x16xf32>"] * 4)
    starts = ", ".join(f"%x{n} = %zero" for n in range(4))
    carried = ", ".join(f"%y{n} = %x{n}" for n in range(4))
    reductions = ", ".join(['"reduction"'] * (2 if vnni else 1))
    return f"""
#a = affine_map<(m, n, k{dim}) -> (m, k{dim})>
#b = affine_map<(m, n, k{dim}) -> (k, n{dim})>
#c = affine_map<(m, n, k{dim}) -> (m, n)>
#t = {{indexing_maps = [#a, #b, #c], kind = #vector.kind<add>,
      iterator_types = ["parallel", "parallel", {reductions}]}}
func.func @f(%arg0: {a_type}, %arg1: {b_type}, %out: memref<32x32xf32>, %n: index,
             %i: index, %w: {b_vector}) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c80 = arith.constant 80 : index
  %c96 = arith.constant 96 : index
  %z = arith.constant 0.0 : bf16
  %zero = arith.constant dense<0.0> : vector<16x16xf32>
  %s:4 = scf.for %t = {outer[0]} to {outer[1]} step {outer[2]} iter_args(
      {starts}) -> ({tiles}) {{
    %q:4 = scf.for %k = {inner[0]} to {inner[1]} step {inner[2]} iter_args(
        {carried}) -> ({tiles}) {{
      %j = arith.addi {row}, {row} : index
      %a = memref.subview %arg0[{lhs}{zeros}] [1, 32, {k}{pair}] [1, 1, 1{ones}]
          : {a_type} to {a_view}
      %b = memref.subview %arg1[%t, %k, 0{zeros}] [1, {k}, 32{pair}] [1, 1, 1{ones}]
          : {b_type} to {b_view}
      {reads}
      {products}
      {body}
      scf.yield %p0, %p1, %p2, %p3 : {tiles}
    }}
    scf.yield %q#0, %q#1, %q#2, %q#3 : {tiles}
  }}
  {writes}
  return
}}
"""


def _is_kept_on_amx(source: str) -> bool:
    with (
        TargetInfo.override(features=amx_features(True)),
        ir.Context(),
        ir.Location.unknown(),
    ):
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            widen_misread_amx_operands(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        widened = str(module).count("arith.extf")
    assert widened in (0, 8)
    return widened == 0


@pytest.mark.parametrize("vnni", [False, True], ids=["flat", "vnni"])
def test_known_nest_stays_on_amx(vnni: bool) -> None:
    step = "%c16" if vnni else "%c32"
    assert _is_kept_on_amx(_nest(inner=("%c0", "%c96", step), vnni=vnni))


@pytest.mark.parametrize("vnni", [False, True], ids=["flat", "vnni"])
def test_nest_that_writes_an_operand(vnni: bool) -> None:
    inner = ("%c0", "%c96", "%c16" if vnni else "%c32")
    at, size = ("%c0, %c0, %c0, %c0", "x2") if vnni else ("%c0, %c0, %c0", "")
    body = f"memref.store %z, %arg1[{at}] : memref<4x96x32{size}xbf16>"
    assert not _is_kept_on_amx(_nest(inner=inner, body=body, vnni=vnni))


_BOUNDS = {
    "batch_from_2": {"outer": ("%c2", "%c4", "%c1")},
    "batch_to_a_runtime_bound": {"outer": ("%c0", "%n", "%c1")},
    "k_from_32": {"inner": ("%c32", "%c96", "%c32")},
    "k_to_a_runtime_bound": {"inner": ("%c0", "%n", "%c32")},
    "no_iteration": {"outer": ("%c4", "%c4", "%c1")},
    "partial_step": {"inner": ("%c0", "%c80", "%c32")},
    "steps_of_1": {"inner": ("%c0", "%c96", "%c1")},
}


@pytest.mark.parametrize("case", list(_BOUNDS))
def test_bounds_the_packing_ahead_gets_wrong(case: str) -> None:
    assert not _is_kept_on_amx(_nest(**_BOUNDS[case]))


@pytest.mark.parametrize(
    ("lhs", "kept"),
    [("%t, %i, %k", True), ("0, %i, %k", False), ("0, 0, %k", True)],
    ids=["moves", "fixed", "fixed_k_first"],
)
def test_operand_that_doesnt_move_with_the_outer_loop(lhs: str, kept: bool) -> None:
    """The rewrite takes the first dynamic offset for the batch, here the row ``i``."""
    assert _is_kept_on_amx(_nest(lhs=lhs)) == kept


@pytest.mark.parametrize("row", ["%t", "%k", "%i"])
def test_offset_computed_in_the_loops(row: str) -> None:
    """The view made in the new loops would use the one in the old ones. (Computed from
    ``%i`` alone, it has been moved out before.)"""
    assert not _is_kept_on_amx(_nest(lhs="%t, %j, %k", row=row))


def test_nest_the_rewrite_leaves_is_left() -> None:
    """An outer loop in steps, such as over chunks of K whose operand is packed in it."""
    body = "memref.store %z, %arg1[%c0, %c0, %c0] : memref<4x96x32xbf16>"
    assert _is_kept_on_amx(_nest(outer=("%c0", "%c4", "%c2"), body=body))
