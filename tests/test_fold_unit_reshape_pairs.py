"""``fold_unit_reshape_pairs``: a collapse of an expand that together only add or
drop static unit dims becomes one reshape (a ``[1, G, D]`` query tile reaching a
contraction as ``expand [1, G, 1, D]`` then ``collapse [G, D]``)."""

from __future__ import annotations

from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import fold_unit_reshape_pairs
from helion_mlir_backend._compiler.mlir_transforms.fold_unit_reshape_pairs import (
    unit_groups,
)


def _apply(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            fold_unit_reshape_pairs(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


def _pair(source: str, expand: str, collapse: str) -> str:
    """``%t`` of type ``source``, expanded by ``expand``, collapsed by ``collapse``
    (each ``"[[groups]] ... into type"`` without the operand)."""
    mid = expand.split(" into ")[1]
    result = collapse.split(" into ")[1]
    return f"""
func.func @f(%t: {source}) -> {result} {{
  %e = tensor.expand_shape %t {expand.split(" : ")[0]} : {source} into {mid}
  %r = tensor.collapse_shape %e {collapse.split(" : ")[0]} : {mid} into {result}
  return %r : {result}
}}
"""


@pytest.mark.parametrize(
    ("source", "expand", "collapse", "expected"),
    [
        (
            "tensor<1x4x64xbf16>",
            "[[0], [1], [2, 3]] output_shape [1, 4, 1, 64] : into tensor<1x4x1x64xbf16>",
            "[[0, 1, 2], [3]] : into tensor<4x64xbf16>",
            "tensor.collapse_shape %arg0 [[0, 1], [2]] : tensor<1x4x64xbf16> into "
            "tensor<4x64xbf16>",
        ),
        (
            "tensor<4x64xf32>",
            "[[0, 1, 2], [3]] output_shape [1, 4, 1, 64] : into tensor<1x4x1x64xf32>",
            "[[0], [1], [2, 3]] : into tensor<1x4x64xf32>",
            "tensor.expand_shape %arg0 [[0, 1], [2]] output_shape [1, 4, 64] : "
            "tensor<4x64xf32> into tensor<1x4x64xf32>",
        ),
        (
            "tensor<4x64xf32>",
            "[[0, 1], [2]] output_shape [4, 1, 64] : into tensor<4x1x64xf32>",
            "[[0, 1], [2]] : into tensor<4x64xf32>",
            "return %arg0 : tensor<4x64xf32>",
        ),
    ],
    ids=["drops_unit_dims", "adds_unit_dim", "identity"],
)
def test_fold_unit_reshape_pairs(
    source: str, expand: str, collapse: str, expected: str
) -> None:
    text = _apply(_pair(source, expand, collapse))
    assert expected in text
    # The pair's collapse is gone (its expand is left to dead-code elimination).
    assert "tensor.collapse_shape %expanded" not in text


@pytest.mark.parametrize(
    ("source", "expand", "collapse"),
    [
        # Splits 64 into 2 x 32 and merges 4 x 2: a real reshape.
        (
            "tensor<4x64xf32>",
            "[[0], [1, 2]] output_shape [4, 2, 32] : into tensor<4x2x32xf32>",
            "[[0, 1], [2]] : into tensor<8x32xf32>",
        ),
        # Moves the unit dim across a dim that is not 1 (4x1x64 to 4x64x1).
        (
            "tensor<4x1x64xf32>",
            "[[0], [1], [2, 3]] output_shape [4, 1, 64, 1] : into tensor<4x1x64x1xf32>",
            "[[0], [1, 2], [3]] : into tensor<4x64x1xf32>",
        ),
    ],
    ids=["merges_dims", "moves_unit_dim"],
)
def test_fold_unit_reshape_pairs_leaves_others(
    source: str, expand: str, collapse: str
) -> None:
    source_text = _pair(source, expand, collapse)
    assert _apply(source_text) == _parsed(source_text)


def test_fold_unit_reshape_pairs_leaves_dynamic() -> None:
    source = """
func.func @f(%t: tensor<?x64xf32>, %n: index) -> tensor<?x64xf32> {
  %e = tensor.expand_shape %t [[0, 1], [2]] output_shape [1, %n, 64] : tensor<?x64xf32> into tensor<1x?x64xf32>
  %r = tensor.collapse_shape %e [[0, 1], [2]] : tensor<1x?x64xf32> into tensor<?x64xf32>
  return %r : tensor<?x64xf32>
}
"""
    assert _apply(source) == _parsed(source)


def test_fold_unit_reshape_pairs_leaves_collapse_of_non_expand() -> None:
    source = """
func.func @f(%t: tensor<1x4x64xf32>) -> tensor<4x64xf32> {
  %r = tensor.collapse_shape %t [[0, 1], [2]] : tensor<1x4x64xf32> into tensor<4x64xf32>
  return %r : tensor<4x64xf32>
}
"""
    assert _apply(source) == _parsed(source)


@pytest.mark.parametrize(
    ("high", "low", "groups"),
    [
        ([1, 4, 1, 64], [4, 64], [[0, 1], [2, 3]]),
        ([1, 4, 1, 64], [1, 4, 64], [[0], [1], [2, 3]]),
        ([1, 4, 64, 1], [4, 64], [[0, 1], [2, 3]]),
        ([4, 64, 1], [4, 1, 64], None),
        ([2, 32], [64], None),
        ([1, 1, 4], [4, 1], None),
    ],
)
def test_unit_groups(high: list[int], low: list[int], groups: list | None) -> None:
    assert unit_groups(high, low) == groups
