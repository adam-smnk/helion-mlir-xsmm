"""Values a loop carries, written where the loop carries them (``carried_in_place``):
right, and a running state of a scan bufferized without a buffer (and a copy) per
iteration."""

from __future__ import annotations

import re

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest
import torch
from torch import Tensor

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import carried_in_place


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16])
)
def scan(x: Tensor, d: Tensor, state: Tensor) -> Tensor:
    """state [N] scanned over the rows of x [T, N]: s = s * d[t] + x[t]; out[t] = s."""
    rows, n = x.shape
    out = torch.empty([rows, n], dtype=x.dtype, device=x.device)
    for c in hl.tile(n):
        s = state[c]
        for t in hl.grid(rows):
            s = s * d[t] + x[t, c]
            out[t, c] = s
        state[c] = s
    return out


def _scan_ref(x: Tensor, d: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
    s, out = state.clone(), []
    for t in range(x.size(0)):
        s = s * d[t] + x[t]
        out.append(s)
    return torch.stack(out), s


def _scan_args() -> tuple[Tensor, Tensor, Tensor]:
    torch.manual_seed(0)
    return torch.randn(9, 48), torch.rand(9), torch.randn(48)


def test_scan_is_right() -> None:
    x, d, state = _scan_args()
    expected, final = _scan_ref(x, d, state)
    out = scan(x, d, state)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(state, final)


def test_scan_state_needs_no_buffer_per_iteration() -> None:
    lowered = lower_opt_with_amx(
        generate_mlir(scan, list(_scan_args())),
        "scan",
        lambda stage, _: "convert-bufferization-to-memref" in stage,
    )
    assert lowered is not None
    assert not re.search(r"memref\.alloc\(", lowered[0])
    assert "strided<[?]" not in lowered[0]


_LOOP = """
func.func @f(%init: tensor<16xf32>, %x: vector<16xf32>, %n: index) -> tensor<16xf32> {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  {outside}
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %init) -> (tensor<16xf32>) {{
    {inside}
    %w = vector.transfer_write %x, {dest}[%c0] {{in_bounds = [true]}} : vector<16xf32>, tensor<16xf32>
    {after}
    scf.yield {yielded} : tensor<16xf32>
  }}
  return %r : tensor<16xf32>
}}
"""

_RESHAPED = {
    "outside": "%e = tensor.empty() : tensor<16xf32>\n  %e2 = tensor.empty() : tensor<1x16xf32>",
    "inside": "",
    "dest": "%e",
    "after": (
        "%ins = tensor.insert_slice %w into %e2[0, 0] [1, 16] [1, 1] : tensor<16xf32> into tensor<1x16xf32>\n"
        "    %col = tensor.collapse_shape %ins [[0, 1]] : tensor<1x16xf32> into tensor<16xf32>"
    ),
    "yielded": "%col",
}


def _apply(source: str) -> tuple[str, str]:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            carried_in_place(lh_transform.match_op(named_seq.bodyTarget, "func.func"))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return before, str(module)


def _dest_and_carried(text: str) -> tuple[str, str]:
    write = re.search(r"vector.transfer_write \S+, (%\w+)\[", text)[1]
    return write, re.search(r"iter_args\((%\w+) = ", text)[1]


@pytest.mark.parametrize(
    ("outside", "inside"),
    [
        ("%e = tensor.empty() : tensor<16xf32>", ""),
        ("", "%e = tensor.empty() : tensor<16xf32>"),
    ],
    ids=["hoisted", "in_loop"],
)
def test_empty_becomes_the_iter_arg(outside: str, inside: str) -> None:
    """Hoisted out of the loop or not, an empty's values are undefined."""
    before, after = _apply(
        _LOOP.format(outside=outside, inside=inside, dest="%e", after="", yielded="%w")
    )
    assert len(set(_dest_and_carried(before))) == 2
    assert len(set(_dest_and_carried(after))) == 1


def test_reshaped_yield_takes_the_written_value() -> None:
    _, after = _apply(_LOOP.format(**_RESHAPED))
    write = re.search(r"(%\w+) = vector.transfer_write \S+, (%\w+)\[", after)
    carried = re.search(r"iter_args\((%\w+) = ", after)[1]
    assert write[2] == carried
    assert re.search(rf"scf.yield {write[1]} :", after)


@pytest.mark.parametrize(
    "case",
    [
        # Not an empty: the values written over are defined.
        {"outside": "", "inside": "", "dest": "%init", "after": "", "yielded": "%w"},
        # The yielded value isn't from the chain of writes.
        {
            "outside": "%e = tensor.empty() : tensor<16xf32>",
            "inside": "",
            "dest": "%e",
            "after": "%y = tensor.empty() : tensor<16xf32>",
            "yielded": "%y",
        },
        # A partial insert into the empty: its other values aren't the written ones.
        dict(
            _RESHAPED,
            after=(
                "%ins = tensor.insert_slice %w into %e2[0, 0] [1, 16] [1, 1] : tensor<16xf32> into tensor<1x16xf32>\n"
                "    %big = tensor.empty() : tensor<2x16xf32>\n"
                "    %ins2 = tensor.insert_slice %ins into %big[0, 0] [1, 16] [1, 1] : tensor<1x16xf32> into tensor<2x16xf32>\n"
                "    %col = tensor.extract_slice %ins2[1, 0] [1, 16] [1, 1] : tensor<2x16xf32> to tensor<16xf32>"
            ),
        ),
    ],
    ids=["defined_dest", "other_yield", "partial_insert"],
)
def test_other_loops_are_unchanged(case) -> None:
    before, after = _apply(_LOOP.format(**case))
    assert before == after


_WRITE_AFTER_RESHAPE = """
#id1 = affine_map<(d0) -> (d0)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
func.func @f(%init: tensor<16xf32>, %x: tensor<16xf32>, %n: index) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %e = tensor.empty() : tensor<16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %init) -> (tensor<16xf32>) {
    %a = linalg.generic {indexing_maps = [#id1, #id1, #id1], iterator_types = ["parallel"]}
        ins(%s, %x : tensor<16xf32>, tensor<16xf32>) outs(%e : tensor<16xf32>) {
      ^bb0(%p: f32, %q: f32, %o: f32):
        %m = arith.addf %p, %q : f32
        linalg.yield %m : f32
    } -> tensor<16xf32>
    %b = tensor.expand_shape %a [[0, 1]] output_shape [1, 16]
        : tensor<16xf32> into tensor<1x16xf32>
    %c = linalg.generic {indexing_maps = [#id2], iterator_types = ["parallel", "parallel"]}
        outs(%b : tensor<1x16xf32>) {
      ^bb0(%o: f32):
        %m = arith.mulf %o, %o : f32
        linalg.yield %m : f32
    } -> tensor<1x16xf32>
    %d = tensor.collapse_shape %c [[0, 1]] : tensor<1x16xf32> into tensor<16xf32>
    scf.yield %d : tensor<16xf32>
  }
  return %r : tensor<16xf32>
}
"""


def test_write_after_a_reshape_stays_yielded() -> None:
    """A chain with a write past a reshape (yield <- collapse <- square <- expand <- add
    into the empty): the add writes into the iter_arg, and the loop still yields the
    collapsed square, not the add's value, which would drop the square."""
    before, after = _apply(_WRITE_AFTER_RESHAPE)
    assert before != after
    carried = re.search(r"iter_args\((%\w+) = ", after)[1]
    assert re.search(rf"outs\({carried} : tensor<16xf32>\)", after)
    collapsed = re.search(r"(%\w+) = tensor.collapse_shape", after)[1]
    assert re.search(rf"scf.yield {collapsed} :", after)
