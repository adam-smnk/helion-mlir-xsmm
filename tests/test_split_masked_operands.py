"""``split_masked_operands``: a contraction operand's mask of a partial tile's padding,
fused into the body of the contraction, computed by an elementwise generic of its own;
anything else left alone."""

from __future__ import annotations

import re

from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import linalg
from mlir.dialects import transform
import pytest

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import split_masked_operands

_MAPS = {
    "lhs": "affine_map<(m, n, d) -> (m, n)>",
    "lhs_t": "affine_map<(m, n, d) -> (n, m)>",
    "rhs": "affine_map<(m, n, d) -> (n, d)>",
    "out": "affine_map<(m, n, d) -> (m, d)>",
}

# A ``p @ v`` contraction over ``n``, its body built from ``{lhs}`` (the value
# multiplied for ``%a``), ``{rhs}`` (for ``%b``) and ``{ops}``.
_TEMPLATE = """
func.func @f(%p: tensor<{p_shape}xf32>, %v: tensor<64x64xbf16>,
             %acc: tensor<128x64xf32>, %bound: index) -> tensor<128x64xf32> {{
  %zero = arith.constant 0.0 : bf16
  %r = linalg.generic {{indexing_maps = [{lhs_map}, {rhs_map}, {out_map}],
                       iterator_types = [{iterators}]}}
      ins(%p, %v : tensor<{p_shape}xf32>, tensor<64x64xbf16>)
      outs(%acc : tensor<128x64xf32>) {{
  ^bb0(%a: f32, %b: bf16, %c: f32):
{ops}
    %m = arith.mulf %x, %y : f32
    %sum = arith.addf %c, %m : f32
    linalg.yield %sum : f32
  }} -> tensor<128x64xf32>
  return %r : tensor<128x64xf32>
}}
"""

_MASKED_P = """
    %i = linalg.index {loop} : index
    %t = arith.truncf %a : f32 to bf16
    %in = arith.cmpi ult, %i, %bound : index
    %s = arith.select %in, %t, %zero : bf16
    %x = arith.extf %s : bf16 to f32"""
_PLAIN_V = """
    %y = arith.extf %b : bf16 to f32"""
_MASKED_V = """
    %j = linalg.index 1 : index
    %jn = arith.cmpi ult, %j, %bound : index
    %sv = arith.select %jn, %b, %zero : bf16
    %y = arith.extf %sv : bf16 to f32"""


def _module(
    ops: str,
    *,
    lhs: str = "lhs",
    iterators: str = '"parallel", "reduction", "parallel"',
) -> str:
    return _TEMPLATE.format(
        p_shape="64x128" if lhs == "lhs_t" else "128x64",
        lhs_map=_MAPS[lhs],
        rhs_map=_MAPS["rhs"],
        out_map=_MAPS["out"],
        iterators=iterators,
        ops=ops,
    )


def _apply(source: str) -> tuple[str, list[bool]]:
    """The module after the transform, and whether each ``linalg.generic`` in it
    is a contraction."""
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            split_masked_operands(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        func = module.body.operations[0]
        generics = [
            op
            for op in func.regions[0].blocks[0].operations
            if op.operation.name == "linalg.generic"
        ]
        return str(module), [linalg.isa_contraction_op(op) for op in generics]


def _elementwise_body(text: str) -> str:
    """The body of the first generic, the split-out one."""
    return text.split("linalg.generic")[1].split("linalg.yield")[0]


@pytest.mark.parametrize(("lhs", "operand_dim"), [("lhs", 1), ("lhs_t", 0)])
def test_masked_operand_is_split(lhs: str, operand_dim: int) -> None:
    """The mask moves to a generic over the operand, indexing the operand's dim that
    reads the masked loop; what's left is a contraction."""
    text, contractions = _apply(_module(_MASKED_P.format(loop=1) + _PLAIN_V, lhs=lhs))
    assert contractions == [False, True]
    body = _elementwise_body(text)
    assert f"linalg.index {operand_dim} : index" in body
    assert "arith.truncf" in body
    assert "arith.select" in body
    contraction = text.split("linalg.generic")[2]
    assert "arith.select" not in contraction
    assert "linalg.index" not in contraction
    # The contraction reads the split-out generic's result, which reads %p.
    assert re.search(r"ins\(%arg0 : tensor<", text.split("linalg.generic")[1])
    assert re.search(r"ins\(%\d+, %arg1 : tensor<", contraction)


def test_both_masked_operands_are_split() -> None:
    text, contractions = _apply(_module(_MASKED_P.format(loop=1) + _MASKED_V))
    assert contractions == [False, False, True]
    assert text.count("arith.select") == 2


def test_shared_condition_is_copied() -> None:
    """Both operands masked on the same loop, with one condition after CSE: each
    split generic computes it, and none is left in the contraction."""
    ops = _MASKED_P.format(loop=1) + _MASKED_V.replace(
        "    %j = linalg.index 1 : index\n    %jn = arith.cmpi ult, %j, %bound : index\n",
        "",
    ).replace("%jn", "%in")
    text, contractions = _apply(_module(ops))
    assert contractions == [False, False, True]
    contraction = text.split("linalg.generic")[3]
    assert "linalg.index" not in contraction
    assert "arith.cmpi" not in contraction
    assert text.count("arith.cmpi") == 2


def test_constant_in_the_body_is_cloned() -> None:
    ops = _MASKED_P.format(loop=1).replace(
        "%s = arith.select %in, %t, %zero",
        "%z = arith.constant 0.0 : bf16\n    %s = arith.select %in, %t, %z",
    )
    text, contractions = _apply(_module(ops + _PLAIN_V))
    assert contractions == [False, True]
    assert "arith.constant" in _elementwise_body(text)


_LEFT_ALONE = {
    # The operand doesn't read the masked loop.
    "other_loop": _MASKED_P.format(loop=2) + _PLAIN_V,
    # The value outside the tile is computed in the body.
    "computed_other": _MASKED_P.format(loop=1).replace(
        "%s = arith.select %in, %t, %zero",
        "%bt = arith.addf %zero, %zero : bf16\n    %s = arith.select %in, %t, %bt",
    )
    + _PLAIN_V,
    # The operand is what's selected where the condition fails.
    "swapped": _MASKED_P.format(loop=1).replace(
        "arith.select %in, %t, %zero", "arith.select %in, %zero, %t"
    )
    + _PLAIN_V,
    # The condition reads a value of the body.
    "value_condition": _MASKED_P.format(loop=1).replace(
        "%in = arith.cmpi ult, %i, %bound : index",
        "%in = arith.cmpf olt, %a, %a : f32",
    )
    + _PLAIN_V,
    # The masked value has another use.
    "other_use": _MASKED_P.format(loop=1).replace(
        "%x = arith.extf %s : bf16 to f32",
        "%x0 = arith.extf %s : bf16 to f32\n    %x1 = arith.extf %t : bf16 to f32\n"
        "    %x = arith.addf %x0, %x1 : f32",
    )
    + _PLAIN_V,
}


@pytest.mark.parametrize("name", list(_LEFT_ALONE))
def test_other_bodies_are_left_alone(name: str) -> None:
    source = _module(_LEFT_ALONE[name])
    text, _ = _apply(source)
    assert text.count("linalg.generic") == 1
    assert "arith.select" in text


def test_no_reduction_loop_is_left_alone() -> None:
    """An elementwise generic: its mask isn't in a contraction's way."""
    source = _module(
        _MASKED_P.format(loop=1) + _PLAIN_V,
        iterators='"parallel", "parallel", "parallel"',
    )
    text, contractions = _apply(source)
    assert contractions == [False]
    assert "arith.select" in text
