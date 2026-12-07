"""``unit_dim_reads``: a whole read of leading unit dims that a shape cast drops
becomes a read without them; other reads are left alone. IR only."""

from __future__ import annotations

from mlir import ir
import pytest

from helion_mlir_backend._compiler.mlir_transforms.unit_dim_reads import (
    drop_unit_dim_reads,
)


def _module(body: str, result: str = "vector<128x64xbf16>") -> str:
    return f"""
func.func @f(%t: tensor<1x1x128x64xbf16>, %m: vector<1x1x128x64xi1>) -> {result} {{
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : bf16
  {body}
  return %r : {result}
}}"""


_READ = (
    "%v = vector.transfer_read %t[%c0, %c0, %c0, %c0], %pad"
    " {{in_bounds = [true, true, true, true]}}"
    " : tensor<1x1x128x64xbf16>, vector<{shape}xbf16>"
)


def _rewrite(text: str) -> tuple[int, str]:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(text)
        count = drop_unit_dim_reads(module)
        assert module.operation.verify()
        return count, str(module)


def test_read_loses_the_unit_dims() -> None:
    body = (
        _READ.format(shape="1x1x128x64")
        + "\n  %r = vector.shape_cast %v : vector<1x1x128x64xbf16> to vector<128x64xbf16>"
    )
    count, text = _rewrite(_module(body))
    assert count == 1
    assert "vector.shape_cast" not in text
    # The minor identity (d0, d1, d2, d3) -> (d2, d3), which the printer omits.
    assert "permutation_map" not in text
    assert (
        "{in_bounds = [true, true]} : tensor<1x1x128x64xbf16>, vector<128x64xbf16>"
        in text
    )


def test_one_of_two_unit_dims() -> None:
    body = (
        _READ.format(shape="1x1x128x64")
        + "\n  %r = vector.shape_cast %v : vector<1x1x128x64xbf16> to vector<1x128x64xbf16>"
    )
    count, text = _rewrite(_module(body, "vector<1x128x64xbf16>"))
    assert count == 1
    assert (
        "{in_bounds = [true, true, true]} : tensor<1x1x128x64xbf16>, vector<1x128x64xbf16>"
        in text
    )


@pytest.mark.parametrize(
    ("body", "result"),
    [
        (  # the cast merges inner dims too
            _READ.format(shape="1x1x128x64")
            + "\n  %r = vector.shape_cast %v : vector<1x1x128x64xbf16> to vector<8192xbf16>",
            "vector<8192xbf16>",
        ),
        (  # no shape cast
            _READ.format(shape="1x1x128x64")
            + "\n  %r = arith.addf %v, %v : vector<1x1x128x64xbf16>",
            "vector<1x1x128x64xbf16>",
        ),
        (  # another use besides the cast
            _READ.format(shape="1x1x128x64")
            + "\n  %c = vector.shape_cast %v : vector<1x1x128x64xbf16> to vector<128x64xbf16>"
            + "\n  %r = arith.addf %v, %v : vector<1x1x128x64xbf16>",
            "vector<1x1x128x64xbf16>",
        ),
        (  # masked
            "%v = vector.transfer_read %t[%c0, %c0, %c0, %c0], %pad, %m"
            " : tensor<1x1x128x64xbf16>, vector<1x1x128x64xbf16>"
            "\n  %r = vector.shape_cast %v : vector<1x1x128x64xbf16> to vector<128x64xbf16>",
            "vector<128x64xbf16>",
        ),
        (  # already reads fewer dims
            "%r = vector.transfer_read %t[%c0, %c0, %c0, %c0], %pad"
            " {in_bounds = [true, true], permutation_map = affine_map<(d0, d1, d2, d3) -> (d2, d3)>}"
            " : tensor<1x1x128x64xbf16>, vector<128x64xbf16>",
            "vector<128x64xbf16>",
        ),
    ],
    ids=["merging_cast", "no_cast", "other_use", "masked", "rank_reduced"],
)
def test_other_reads_are_untouched(body: str, result: str) -> None:
    text = _module(body, result)
    count, rewritten = _rewrite(text)
    assert count == 0
    with ir.Context():
        assert str(ir.Module.parse(text)) == rewritten
