"""Loop-carried leading slices of larger tiles written into the carried buffer
(``yield_slices_in_place``): an accumulator of 4 rows padded to an AMX tile's 16 rows is
right and needs no buffer (malloc/free) per iteration."""

from __future__ import annotations

import re

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
from mlir.passmanager import PassManager
import pytest
import torch
from torch import Tensor

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import yield_slices_in_place

_LOOP = """
func.func @f(%init: tensor<4x8xf32>, %x: vector<16x8xf32>, %n: index) -> tensor<4x8xf32> {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %e = tensor.empty() : {big}
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %init) -> (tensor<4x8xf32>) {{
    {body}
    scf.yield {yielded} : tensor<4x8xf32>
  }}
  return %r : tensor<4x8xf32>
}}
"""

_PADDED = (
    "%cst = arith.constant 0.0 : f32\n"
    "    %v = vector.transfer_read %s[%c0, %c0], %cst {{in_bounds = [false, true]}} : tensor<4x8xf32>, vector<16x8xf32>\n"
    "    %a = arith.addf %v, %x : vector<16x8xf32>\n"
    "    %w = vector.transfer_write %a, %e[%c0, %c0] {{in_bounds = [true, true]}} : vector<16x8xf32>, tensor<16x8xf32>\n"
    "    %y = tensor.extract_slice %w[{off}, 0] [4, 8] [1, 1] : tensor<16x8xf32> to tensor<4x8xf32>"
)


def _apply(source: str) -> tuple[str, str]:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            yield_slices_in_place(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return before, str(module)


def test_leading_slice_is_written_into_the_carried_value() -> None:
    _, after = _apply(
        _LOOP.format(big="tensor<16x8xf32>", body=_PADDED.format(off=0), yielded="%y")
    )
    m = re.search(
        r"(%\w+) = bufferization.materialize_in_destination (%\w+) in (%\w+)", after
    )
    assert m
    carried = re.search(r"iter_args\((%\w+) = ", after)[1]
    assert m[3] == carried
    assert re.search(rf"scf.yield {m[1]} :", after)


@pytest.mark.parametrize(
    ("big", "body", "yielded"),
    [
        # A slice at an offset: not the leading rows.
        ("tensor<16x8xf32>", _PADDED.format(off=4), "%y"),
        # The carried value itself, unchanged.
        ("tensor<16x8xf32>", "", "%s"),
        # A slice of the iter_arg (same size: nothing larger).
        (
            "tensor<16x8xf32>",
            "%y = tensor.extract_slice %s[0, 0] [4, 8] [1, 1] : tensor<4x8xf32> to tensor<4x8xf32>",
            "%y",
        ),
        # A slice at the loop's index.
        (
            "tensor<16x8xf32>",
            _PADDED.format(off="%i"),
            "%y",
        ),
        # A rank-reducing slice (of a 3-d tile) of the iter_arg's type.
        (
            "tensor<2x16x8xf32>",
            (
                "%y = tensor.extract_slice %e[0, 0, 0] [1, 4, 8] [1, 1, 1]"
                " : tensor<2x16x8xf32> to tensor<4x8xf32>"
            ),
            "%y",
        ),
    ],
    ids=[
        "offset_slice",
        "unchanged_value",
        "same_size_slice",
        "runtime_offset",
        "rank_reducing",
    ],
)
def test_other_yields_are_unchanged(big: str, body: str, yielded: str) -> None:
    before, after = _apply(_LOOP.format(big=big, body=body, yielded=yielded))
    assert before == after


def test_runtime_shaped_slice_is_unchanged() -> None:
    source = """
func.func @f(%init: tensor<4x8xf32>, %big: tensor<?x8xf32>, %n: index) -> tensor<4x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %init) -> (tensor<4x8xf32>) {
    %y = tensor.extract_slice %big[0, 0] [4, 8] [1, 1] : tensor<?x8xf32> to tensor<4x8xf32>
    scf.yield %y : tensor<4x8xf32>
  }
  return %r : tensor<4x8xf32>
}
"""
    before, after = _apply(source)
    assert before == after


_TWO = """
func.func @f(%i0: tensor<4x8xf32>, %i1: tensor<4x8xf32>, %x: vector<16x8xf32>, %n: index)
    -> (tensor<4x8xf32>, tensor<4x8xf32>) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<16x8xf32>
  %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %i0, %t = %i1)
      -> (tensor<4x8xf32>, tensor<4x8xf32>) {{
    %v = vector.transfer_read %t[%c0, %c0], %cst {{in_bounds = [false, true]}} : tensor<4x8xf32>, vector<16x8xf32>
    %a = arith.addf %v, %x : vector<16x8xf32>
    %w = vector.transfer_write %a, %e[%c0, %c0] {{in_bounds = [true, true]}} : vector<16x8xf32>, tensor<16x8xf32>
    %y = tensor.extract_slice %w[0, 0] [4, 8] [1, 1] : tensor<16x8xf32> to tensor<4x8xf32>
    {body}
    scf.yield %y, {second} : tensor<4x8xf32>, tensor<4x8xf32>
  }}
  return %r#0, %r#1 : tensor<4x8xf32>, tensor<4x8xf32>
}}
"""


def test_slice_next_to_another_carried_value_is_written() -> None:
    _, after = _apply(_TWO.format(body="", second="%t"))
    assert "bufferization.materialize_in_destination" in after


@pytest.mark.parametrize(
    "body",
    [
        # Read from the carried value in a branch (an accumulator rescaled where the
        # maximum moves), which yields another buffer for the second slot.
        (
            "%p = arith.cmpi slt, %i, %c1 : index\n"
            "    %z = scf.if %p -> (tensor<4x8xf32>) {\n"
            "      %r0 = vector.transfer_read %s[%c0, %c0], %cst {in_bounds = [true, true]} : tensor<4x8xf32>, vector<4x8xf32>\n"
            "      %w0 = vector.transfer_write %r0, %t[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf32>, tensor<4x8xf32>\n"
            "      scf.yield %w0 : tensor<4x8xf32>\n"
            "    } else { scf.yield %t : tensor<4x8xf32> }"
        ),
        # Read from it outside a region.
        (
            "%r0 = vector.transfer_read %s[%c0, %c0], %cst {in_bounds = [true, true]} : tensor<4x8xf32>, vector<4x8xf32>\n"
            "    %z = vector.transfer_write %r0, %t[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf32>, tensor<4x8xf32>"
        ),
    ],
    ids=["read_in_branch", "read"],
)
def test_slot_whose_values_are_only_read_elsewhere_is_written(body: str) -> None:
    """Another yielded value computed from ``%s``'s values (not its buffer): the slice
    goes into ``%s``."""
    _, after = _apply(_TWO.format(body=body, second="%z"))
    assert "bufferization.materialize_in_destination" in after


@pytest.mark.parametrize(
    ("body", "second"),
    [
        # A rotation: the slot's own carried value moves to another slot.
        ("", "%s"),
        # A view of it.
        (
            "%z = tensor.extract_slice %s[0, 0] [4, 8] [1, 1] : tensor<4x8xf32> to tensor<4x8xf32>",
            "%z",
        ),
        # Written into another value.
        (
            "%z = tensor.insert_slice %s into %t[0, 0] [4, 8] [1, 1] : tensor<4x8xf32> into tensor<4x8xf32>",
            "%z",
        ),
        # Chosen in a region.
        (
            (
                "%p = arith.cmpi slt, %i, %c1 : index\n"
                "    %z = scf.if %p -> (tensor<4x8xf32>) { scf.yield %s : tensor<4x8xf32> }"
                " else { scf.yield %t : tensor<4x8xf32> }"
            ),
            "%z",
        ),
        # Chosen in other region ops, which may yield a captured tensor.
        (
            (
                "%z = scf.index_switch %i -> tensor<4x8xf32>\n"
                "    case 0 { scf.yield %s : tensor<4x8xf32> }\n"
                "    default { scf.yield %t : tensor<4x8xf32> }"
            ),
            "%z",
        ),
        (
            "%z = scf.execute_region -> tensor<4x8xf32> { scf.yield %s : tensor<4x8xf32> }",
            "%z",
        ),
        # A nested loop's result that rotates it into another position.
        (
            (
                "%zz:2 = scf.for %k = %c0 to %n step %c1 iter_args(%q = %s, %q2 = %t)"
                " -> (tensor<4x8xf32>, tensor<4x8xf32>) {\n"
                "      scf.yield %q2, %q : tensor<4x8xf32>, tensor<4x8xf32>\n"
                "    }"
            ),
            "%zz#1",
        ),
        # The slot's init, yielded at the other position.
        ("", "%i0"),
    ],
    ids=[
        "rotation",
        "view",
        "written_into_other",
        "region",
        "index_switch",
        "execute_region",
        "nested_loop",
        "init_elsewhere",
    ],
)
def test_slot_whose_value_is_yielded_elsewhere_is_unchanged(
    body: str, second: str
) -> None:
    """Writing the slice into ``%s``'s buffer would clobber the other yielded value:
    one-shot bufferization then rejects the loop."""
    before, after = _apply(_TWO.format(body=body, second=second))
    assert before == after


@helion.kernel(backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[]))
def decode_pv(s: Tensor, top: Tensor, v: Tensor, bt: Tensor) -> Tensor:
    """A decode item's PV pass: acc[4, D] += exp(s[j] - top) @ V[bt[j]] over its blocks,
    V in VNNI rows, then divided by the weights' sum (4 rows, padded to 16 for AMX)."""
    nb, m, bs = s.shape
    _, _, d, _ = v.shape
    out = torch.empty([m, d], dtype=torch.float32, device=s.device)
    for _ in hl.grid(1):
        t = top[:]
        total = hl.zeros([m], dtype=torch.float32)
        acc = hl.zeros([m, d], dtype=torch.float32)
        for j in hl.grid(nb):
            p = torch.exp(s[j, :, :] - t[:, None])
            p3 = p.to(torch.bfloat16).reshape(m, bs // 2, 2)
            acc = acc + torch.einsum("mcv,cnv->mn", p3, v[bt[j], :, :, :])
            total = total + p.sum(-1)
        out[:, :] = acc / total[:, None]
    return out


def _decode_pv_args() -> list[Tensor]:
    torch.manual_seed(0)
    s = torch.randn(3, 4, 32)
    return [
        s,
        s.amax(dim=(0, 2)),
        torch.randn(3, 16, 64, 2).to(torch.bfloat16),
        torch.tensor([2, 0, 1], dtype=torch.int32),
    ]


def test_decode_pv_loop_is_right_without_a_buffer_per_iteration() -> None:
    s, top, v, bt = _decode_pv_args()
    p = torch.exp(s.double() - top.double()[None, :, None])
    rows = v[bt.long()].permute(0, 1, 3, 2).reshape(3, 32, 64).double()
    want = torch.einsum("bmc,bcn->mn", p.to(torch.bfloat16).double(), rows)
    want = (want / p.sum((0, 2))[:, None]).float()
    torch.testing.assert_close(decode_pv(s, top, v, bt), want, rtol=1e-4, atol=1e-4)
    module = generate_mlir(decode_pv, [s, top, v, bt])
    stage = lower_opt_with_amx(
        module, "decode_pv", lambda stage, _: "yield_slices_in_place" in stage
    )
    assert stage is not None
    assert "bufferization.materialize_in_destination" in str(stage[1])
    bufferized = lower_opt_with_amx(
        generate_mlir(decode_pv, [s, top, v, bt]),
        "decode_pv",
        lambda stage, _: "convert-bufferization-to-memref" in stage,
    )
    assert bufferized is not None
    assert not re.search(r"memref\.alloc\(", bufferized[0])


_BUFFERIZE = (
    "builtin.module(eliminate-empty-tensors,one-shot-bufferize{"
    "function-boundary-type-conversion=identity-layout-map bufferize-function-boundaries "
    "allow-return-allocs-from-loops},drop-equivalent-buffer-results,"
    "buffer-deallocation-pipeline)"
)


@pytest.mark.parametrize("rewrite", [False, True], ids=["unchanged", "rewritten"])
def test_no_buffer_per_iteration_after_bufferization(rewrite: bool) -> None:
    """As in a decode item's PV loop: without the rewrite, one-shot bufferization
    allocates (and frees) a buffer for the yielded slice every iteration."""
    source = _LOOP.format(
        big="tensor<16x8xf32>", body=_PADDED.format(off=0), yielded="%y"
    )
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        if rewrite:
            with schedule_boilerplate() as (schedule, named_seq):
                yield_slices_in_place(
                    lh_transform.match_op(named_seq.bodyTarget, "func.func")
                )
                transform.yield_()
            schedule.body.operations[0].apply(module.operation)
        PassManager.parse(_BUFFERIZE).run(module.operation)
        text = str(module)
    loop = text[text.index("scf.for") :]
    allocs = len(re.findall(r"memref\.alloc\(", loop))
    assert allocs == (0 if rewrite else 1)


def test_slot_read_in_a_branch_bufferizes_without_a_buffer_per_iteration() -> None:
    """The rewritten loop of ``read_in_branch`` bufferizes (the slice's copy into
    ``%s`` clobbers no other yielded value) and allocates nothing per iteration."""
    body = (
        "%p = arith.cmpi slt, %i, %c1 : index\n"
        "    %z = scf.if %p -> (tensor<4x8xf32>) {\n"
        "      %r0 = vector.transfer_read %s[%c0, %c0], %cst {in_bounds = [true, true]} : tensor<4x8xf32>, vector<4x8xf32>\n"
        "      %w0 = vector.transfer_write %r0, %t[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf32>, tensor<4x8xf32>\n"
        "      scf.yield %w0 : tensor<4x8xf32>\n"
        "    } else { scf.yield %t : tensor<4x8xf32> }"
    )
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(_TWO.format(body=body, second="%z"))
        with schedule_boilerplate() as (schedule, named_seq):
            yield_slices_in_place(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        PassManager.parse(_BUFFERIZE).run(module.operation)
        text = str(module)
    loop = text[text.index("scf.for") :]
    assert not re.search(r"memref\.alloc\(", loop)


@helion.kernel(backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[]))
def decode_block(
    q: Tensor, kc: Tensor, vc: Tensor, bt: Tensor, kvl: hl.constexpr
) -> Tensor:
    """A decode item's block loop as vLLM's paged attention kernel (AI-bench) writes it:
    4 query rows (one KV head's group), K and V blocks in VNNI layouts read through a
    block table, the running maximum rescaled in a branch when it moves by more than 8,
    an accumulator of 4 rows (padded to 16 for AMX) and the weights' sum carried."""
    m, d = q.shape
    nb, _, bs, _ = kc.shape
    out = torch.empty([m, d], dtype=torch.float32, device=q.device)
    for _ in hl.grid(1):
        qt = q[:, :]
        top = hl.full([m], -3.4028234663852886e38, dtype=torch.float32)
        total = hl.zeros([m], dtype=torch.float32)
        acc = hl.zeros([m, d], dtype=torch.float32)
        for j in hl.grid(nb):
            blk = bt[j]
            s = hl.zeros([m, bs], dtype=torch.float32)
            s = s + torch.einsum(
                "mcv,cnv->mn", qt.reshape(m, d // 2, 2), kc[blk, :, :, :]
            )
            s = s * 0.125
            kpos = j * bs + hl.arange(bs)
            s = torch.where(kpos[None, :] < kvl, s, -3.4028234663852886e38)
            maxima = torch.amax(s, dim=-1)
            if torch.logical_not(torch.amax(maxima - top) <= 8.0):
                new_top = torch.maximum(top, maxima)
                alpha = torch.exp(top - new_top)
                total = total * alpha
                acc = acc * alpha[:, None]
                top = new_top
            p = torch.exp(s - top[:, None])
            p3 = p.to(torch.bfloat16).reshape(m, bs // 2, 2)
            acc = acc + torch.einsum("mcv,cnv->mn", p3, vc[blk, :, :, :])
            total = total + p.sum(-1)
        out[:, :] = acc / total[:, None]
    return out


def _decode_block_args(m: int = 4) -> list[Tensor]:
    torch.manual_seed(0)
    d, bs, nb = 64, 32, 3
    return [
        torch.randn(m, d).to(torch.bfloat16),
        torch.randn(nb, d // 2, bs, 2).to(torch.bfloat16),
        torch.randn(nb, bs // 2, d, 2).to(torch.bfloat16),
        torch.tensor([2, 0, 1], dtype=torch.int32),
    ]


def _decode_block_ref(q, kc, vc, bt, kvl) -> Tensor:
    """fp64 attention of the 4 rows over the blocks' first kvl keys."""
    k = torch.cat([kc[b].permute(1, 0, 2).reshape(kc.size(2), -1) for b in bt.tolist()])
    v = torch.cat([vc[b].permute(0, 2, 1).reshape(-1, vc.size(2)) for b in bt.tolist()])
    s = (q.double() @ k.double().T * 0.125)[:, :kvl]
    return torch.softmax(s, dim=-1) @ v.double()[:kvl]


@pytest.mark.parametrize("rows", [4, 32], ids=["decode_g4", "prefill_32_rows"])
def test_decode_block_loop_is_right_without_calls_per_block(rows: int) -> None:
    """No buffer (malloc/free, and so no AMX tile configuration reload) per block: the
    rescaled sum is kept in its iter_arg, the accumulator's leading rows (4 rows) are
    written into its own although the rescale branch reads it, and the maximum updated
    16 lanes at a time (32 rows) is read for its old values before it is written."""
    args = _decode_block_args(rows)
    kvl = 80
    got = decode_block(*args, kvl)
    want = _decode_block_ref(*args, kvl)
    err = (got.double() - want).abs().max() / want.abs().max()
    assert err < 1e-2
    lowered = lower_opt_with_amx(
        generate_mlir(decode_block, [*args, kvl]),
        "decode_block",
        lambda stage, _: "convert-bufferization-to-memref" in stage,
    )
    assert lowered is not None
    assert not re.search(r"memref\.alloc\(", lowered[0])
    assert "dealloc_helper" not in lowered[0]
