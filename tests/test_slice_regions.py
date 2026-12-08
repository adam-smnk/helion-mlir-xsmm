"""``slice_regions``: a store into a forall iteration's region takes its tile from the
region again, after merging consecutive slices made it a slice of the shared argument
(else bufferization copies the region in and back)."""

from __future__ import annotations

import importlib

from mlir import ir
import pytest

_SLICES = importlib.import_module(
    "helion_mlir_backend._compiler.mlir_transforms.slice_regions"
)

# Rows at %r (a position read from a tensor), column tile %j * 16 of a 71 x 40 output.
_IR = """
#map = affine_map<(d0) -> (d0 * 16)>
func.func @k(%out: tensor<71x40xf32>, %v: vector<16xf32>, %r: index) -> tensor<71x40xf32> {{
  %c0 = arith.constant 0 : index
  %res = scf.forall (%j) in (2) shared_outs(%o = %out) -> (tensor<71x40xf32>) {{
    %col = affine.apply #map(%j)
    %region = tensor.extract_slice %o[0, %col] [71, 16] [1, 1]
        : tensor<71x40xf32> to tensor<71x16xf32>
    %col2 = affine.apply #map(%j)
    %tile = tensor.extract_slice %o[{x_row}, {x_col}] [1, 16] [1, 1]
        : tensor<71x40xf32> to tensor<16xf32>
    %w = vector.transfer_write %v, %tile[%c0] : vector<16xf32>, tensor<16xf32>
    %new = tensor.insert_slice %w into {dest}[%r, 0] [1, 16] [1, 1]
        : tensor<16xf32> into tensor<71x16xf32>
    scf.forall.in_parallel {{
      tensor.parallel_insert_slice %new into %o[0, %col] [71, 16] [1, 1]
          : tensor<71x16xf32> into tensor<71x40xf32>
    }}
  }}
  return %res : tensor<71x40xf32>
}}
"""


def _rewired(**parts: str) -> tuple[bool, str]:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_IR.format(**parts))
        forall = None

        def visit(op: ir.Operation) -> ir.WalkResult:
            nonlocal forall
            if op.name == "scf.forall":
                forall = op
            return ir.WalkResult.ADVANCE

        module.operation.walk(visit)
        changed = _SLICES._rewire(forall)
        module.operation.verify()
        return changed, str(module)


def test_the_tile_comes_from_the_region() -> None:
    changed, text = _rewired(x_row="%r", x_col="%col2", dest="%region")
    assert changed
    assert "[1, 16] [1, 1] : tensor<71x16xf32> to tensor<16xf32>" in text
    assert "[1, 16] [1, 1] : tensor<71x40xf32> to tensor<16xf32>" not in text


@pytest.mark.parametrize(
    ("x_row", "x_col", "dest"),
    [
        ("%c0", "%col2", "%region"),  # another row than the insert's
        ("%r", "%c0", "%region"),  # another column than the region's
    ],
    ids=["row", "column"],
)
def test_other_positions_are_unchanged(x_row: str, x_col: str, dest: str) -> None:
    changed, text = _rewired(x_row=x_row, x_col=x_col, dest=dest)
    assert not changed
    assert "[1, 16] [1, 1] : tensor<71x40xf32> to tensor<16xf32>" in text


def test_the_tile_of_a_loop_comes_from_the_region() -> None:
    """The tile is carried and written in a loop before its insert."""
    source = _IR.replace(
        "    %w = vector.transfer_write %v, %tile[%c0] : vector<16xf32>, tensor<16xf32>",
        "    %c1 = arith.constant 1 : index\n"
        "    %c3 = arith.constant 3 : index\n"
        "    %w = scf.for %k = %c0 to %c3 step %c1 iter_args(%t = %tile) -> (tensor<16xf32>) {{\n"
        "      %u = vector.transfer_write %v, %t[%c0] : vector<16xf32>, tensor<16xf32>\n"
        "      scf.yield %u : tensor<16xf32>\n"
        "    }}",
    )
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(
            source.format(x_row="%r", x_col="%col2", dest="%region")
        )
        forall = []
        module.operation.walk(
            lambda op: (
                (forall.append(op) if op.name == "scf.forall" else None)
                or ir.WalkResult.ADVANCE
            )
        )
        assert _SLICES._rewire(forall[0])
        module.operation.verify()
        assert "[1, 16] [1, 1] : tensor<71x40xf32> to tensor<16xf32>" not in str(module)


def test_an_insert_into_something_else_is_unchanged() -> None:
    """The insert's destination is a slice of the region, not the region itself."""
    other = """%region2"""
    source = _IR.replace(
        "    %col2 = affine.apply",
        "    %region2 = tensor.extract_slice %region[0, 0] [71, 16] [1, 1]\n"
        "        : tensor<71x16xf32> to tensor<71x16xf32>\n    %col2 = affine.apply",
    )
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source.format(x_row="%r", x_col="%col2", dest=other))
        forall = []
        module.operation.walk(
            lambda op: (
                (forall.append(op) if op.name == "scf.forall" else None)
                or ir.WalkResult.ADVANCE
            )
        )
        assert not _SLICES._rewire(forall[0])


# The probe IR of review round 3: the tile is sliced before the region, or its row
# offset is an affine.apply equal to the insert's, which is made after the tile.
_LATE = """
#map = affine_map<(d0) -> (d0 * 16)>
#m2 = affine_map<(d0) -> (d0 + 1)>
func.func @k(%out: tensor<71x40xf32>, %v: vector<16xf32>, %r: index, %q: index)
    -> tensor<71x40xf32> {
  %c0 = arith.constant 0 : index
  %res = scf.forall (%j) in (2) shared_outs(%o = %out) -> (tensor<71x40xf32>) {
    %col = affine.apply #map(%j)
BODY
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %new into %o[0, %col] [71, 16] [1, 1]
          : tensor<71x16xf32> into tensor<71x40xf32>
    }
  }
  return %res : tensor<71x40xf32>
}
"""
_REGION = """
    %region = tensor.extract_slice %o[0, %col] [71, 16] [1, 1]
        : tensor<71x40xf32> to tensor<71x16xf32>"""
_WRITE = """
    %w = vector.transfer_write %v, %tile[%c0] : vector<16xf32>, tensor<16xf32>"""


def _rewired_late(body: str) -> tuple[bool, str]:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_LATE.replace("BODY", body))
        forall = []
        module.operation.walk(
            lambda op: (
                (forall.append(op) if op.name == "scf.forall" else None)
                or ir.WalkResult.ADVANCE
            )
        )
        changed = _SLICES._rewire(forall[0])
        module.operation.verify()
        return changed, str(module)


def test_a_region_made_after_the_tile_is_unchanged() -> None:
    changed, text = _rewired_late(
        """
    %tile = tensor.extract_slice %o[%r, %col] [1, 16] [1, 1]
        : tensor<71x40xf32> to tensor<16xf32>"""
        + _REGION
        + _WRITE
        + """
    %new = tensor.insert_slice %w into %region[%r, 0] [1, 16] [1, 1]
        : tensor<16xf32> into tensor<71x16xf32>"""
    )
    assert not changed
    assert "[1, 16] [1, 1] : tensor<71x40xf32> to tensor<16xf32>" in text


def test_the_tile_keeps_its_own_offsets() -> None:
    """The insert's row offset is made after the tile: the tile's own is used."""
    changed, text = _rewired_late(
        _REGION
        + """
    %ra = affine.apply #m2(%q)
    %tile = tensor.extract_slice %o[%ra, %col] [1, 16] [1, 1]
        : tensor<71x40xf32> to tensor<16xf32>"""
        + _WRITE
        + """
    %rb = affine.apply #m2(%q)
    %new = tensor.insert_slice %w into %region[%rb, 0] [1, 16] [1, 1]
        : tensor<16xf32> into tensor<71x16xf32>"""
    )
    assert changed
    assert "[1, 16] [1, 1] : tensor<71x16xf32> to tensor<16xf32>" in text
