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
    ],
    ids=["rotation", "view", "written_into_other", "region"],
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
