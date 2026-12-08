"""``fold_region_insert`` on chains of inserts into one region (handwritten IR):
disjoint static slices are stored on their own and reads of parts of the region
read the destination; overlapping or dynamic ones are left untouched."""

from __future__ import annotations

from mlir import ir
import pytest

import helion_mlir_backend  # noqa: F401
from helion_mlir_backend._compiler.mlir_transforms.fold_region_inserts import (
    fold_region_insert,
)

TEMPLATE = """
func.func @f(%x: tensor<8x32xbf16>, %y: tensor<8x32xbf16>, %c: tensor<16x48x2x32xbf16>, %p: index)
    -> tensor<16x48x2x32xbf16> {{
  %r = scf.forall (%i, %j) in (16, 6) shared_outs(%o = %c) -> tensor<16x48x2x32xbf16> {{
    %h = affine.apply affine_map<(d0) -> (d0 * 8)>(%j)
    %l = tensor.extract_slice %o[%i, %h, 0, 0] [1, 8, 2, 32] [1, 1, 1, 1] : tensor<16x48x2x32xbf16> to tensor<1x8x2x32xbf16>
    {body}
    scf.forall.in_parallel {{
      tensor.parallel_insert_slice %s into %o[%i, %h, 0, 0] [1, 8, 2, 32] [1, 1, 1, 1] : tensor<1x8x2x32xbf16> into tensor<16x48x2x32xbf16>
    }}
  }}
  return %r : tensor<16x48x2x32xbf16>
}}
"""
READS = """
    %a = tensor.extract_slice %l[0, 0, 0, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<1x8x2x32xbf16> to tensor<8x32xbf16>
    %b = tensor.extract_slice %l[0, 0, 1, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<1x8x2x32xbf16> to tensor<8x32xbf16>
"""
CASES = {
    "two halves (RoPE)": (
        True,
        READS
        + """
    %s0 = tensor.insert_slice %b into %l[0, 0, 0, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<8x32xbf16> into tensor<1x8x2x32xbf16>
    %s = tensor.insert_slice %a into %s0[0, 0, 1, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<8x32xbf16> into tensor<1x8x2x32xbf16>
""",
    ),
    "two halves, no reads": (
        True,
        """
    %s0 = tensor.insert_slice %x into %l[0, 0, 0, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<8x32xbf16> into tensor<1x8x2x32xbf16>
    %s = tensor.insert_slice %y into %s0[0, 0, 1, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<8x32xbf16> into tensor<1x8x2x32xbf16>
""",
    ),
    "overlapping slices": (
        False,
        """
    %s0 = tensor.insert_slice %x into %l[0, 0, 0, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<8x32xbf16> into tensor<1x8x2x32xbf16>
    %s = tensor.insert_slice %y into %s0[0, 0, 0, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<8x32xbf16> into tensor<1x8x2x32xbf16>
""",
    ),
    "dynamic offset in the chain": (
        False,
        """
    %s0 = tensor.insert_slice %x into %l[0, 0, 0, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<8x32xbf16> into tensor<1x8x2x32xbf16>
    %s = tensor.insert_slice %y into %s0[0, 0, %p, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<8x32xbf16> into tensor<1x8x2x32xbf16>
""",
    ),
    "inner insert used twice": (
        False,
        """
    %s0 = tensor.insert_slice %x into %l[0, 0, 0, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<8x32xbf16> into tensor<1x8x2x32xbf16>
    %u = tensor.extract_slice %s0[0, 0, 0, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<1x8x2x32xbf16> to tensor<8x32xbf16>
    %s = tensor.insert_slice %u into %s0[0, 0, 1, 0] [1, 8, 1, 32] [1, 1, 1, 1] : tensor<8x32xbf16> into tensor<1x8x2x32xbf16>
""",
    ),
}


def _inserts(module: ir.Module) -> list[ir.Operation]:
    found = []

    def visit(op: ir.Operation) -> ir.WalkResult:
        if op.name == "tensor.parallel_insert_slice":
            found.append(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    return found


@pytest.mark.parametrize("name", sorted(CASES))
def test_chain(name: str) -> None:
    expected, body = CASES[name]
    with ir.Context():
        module = ir.Module.parse(TEMPLATE.format(body=body))
        before = str(module)
        folded = [fold_region_insert(op.opview) for op in _inserts(module)]
        assert module.operation.verify()
        assert folded == [expected]
        if not expected:
            assert str(module) == before
            return
        text = str(module)
        assert text.count("tensor.parallel_insert_slice") == 2
        assert "tensor.insert_slice" not in text
        assert "[1, 8, 2, 32]" not in text  # no region load or store left
        assert "tensor<8x32xbf16> into tensor<16x48x2x32xbf16>" in text
