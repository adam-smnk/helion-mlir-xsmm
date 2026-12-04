"""Tiles stored at positions, ``out[r, t] = ...`` with ``r`` from a grid: they're written
where they're stored (``insert_uncollapsed_tiles``), and their values are right."""

from __future__ import annotations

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
from helion_mlir_backend._compiler.mlir_transforms import insert_uncollapsed_tiles


def _apply(source: str) -> tuple[str, str]:
    """``source`` as printed, and after the transform op alone."""
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            insert_uncollapsed_tiles(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return before, str(module)


_COMPUTED = """%t = linalg.generic {{
      indexing_maps = [affine_map<({dims}) -> ({dims})>, affine_map<({dims}) -> ({dims})>],
      iterator_types = [{loops}]
    }} ins(%x : tensor<{tile}xf32>) outs(%x : tensor<{tile}xf32>) {{
  ^bb0(%in: f32, %old: f32):
    %e = math.exp %in : f32
    linalg.yield %e : f32
  }} -> tensor<{tile}xf32>"""


def _store(
    tile: str, groups: str, collapsed: str, sizes: str, *, computed: bool = True
) -> str:
    """An elementwise op's tile (or ``%x``) collapsed and inserted into a slice of
    ``sizes``."""
    dims = [f"d{dim}" for dim in range(tile.count("x") + 1)]
    op = _COMPUTED.format(
        tile=tile, dims=", ".join(dims), loops=", ".join(['"parallel"'] * len(dims))
    )
    return f"""
func.func @f(%x: tensor<{tile}xf32>, %out: tensor<16x64x256xf32>, %i: index,
             %n: index) -> tensor<16x64x256xf32> {{
  {op if computed else ""}
  %c = tensor.collapse_shape {"%t" if computed else "%x"} {groups}
      : tensor<{tile}xf32> into tensor<{collapsed}xf32>
  %r = tensor.insert_slice %c into %out[%i, %i, 0] [{sizes}] [1, 1, 1]
      : tensor<{collapsed}xf32> into tensor<16x64x256xf32>
  return %r : tensor<16x64x256xf32>
}}
"""


@pytest.mark.parametrize(
    ("tile", "groups", "collapsed", "sizes"),
    [
        ("1x1x256", "[[0, 1, 2]]", "256", "1, 1, 256"),
        ("1x1x256", "[[0, 1], [2]]", "1x256", "1, 1, 256"),
        ("1x256", "[[0, 1]]", "256", "1, 1, 256"),
        ("8x1x256", "[[0], [1, 2]]", "8x256", "8, 1, 256"),
        ("8x8x1", "[[0], [1, 2]]", "8x8", "8, 8, 1"),
        ("1x1x?", "[[0, 1, 2]]", "?", "1, 1, %n"),
    ],
    ids=["row", "one_kept", "fewer_dims", "middle", "last", "runtime_size"],
)
def test_tile_is_inserted_with_its_unit_dims(
    tile: str, groups: str, collapsed: str, sizes: str
) -> None:
    _, after = _apply(_store(tile, groups, collapsed, sizes))
    insert = next(line for line in after.splitlines() if "insert_slice" in line)
    assert f": tensor<{tile}xf32> into" in insert
    assert f"[{sizes}]".replace("%n", "%arg3") in insert


@pytest.mark.parametrize(
    "source",
    [
        _store("4x64", "[[0, 1]]", "256", "1, 1, 256"),
        _store("1x8", "[[0, 1]]", "8", "8, 1, 1"),
        _store("1x1x1x256", "[[0, 1, 2, 3]]", "256", "1, 1, 256"),
        _store("1x1x256", "[[0, 1, 2]]", "256", "1, 1, 256", computed=False),
    ],
    ids=["elements_joined", "unit_dim_elsewhere", "more_dims", "not_computed"],
)
def test_other_inserts_are_unchanged(source: str) -> None:
    before, after = _apply(source)
    assert after == before


def _store_in_branch(sizes: str, whole: str) -> str:
    """A tile of ``1x256`` stored in a branch, into a region of ``whole``."""
    op = _COMPUTED.format(tile="1x256", dims="d0, d1", loops='"parallel", "parallel"')
    return f"""
func.func @f(%x: tensor<1x256xf32>, %out: tensor<{whole}xf32>, %p: i1)
    -> tensor<{whole}xf32> {{
  %r = scf.if %p -> (tensor<{whole}xf32>) {{
    {op}
    %c = tensor.collapse_shape %t [[0, 1]] : tensor<1x256xf32> into tensor<256xf32>
    %s = tensor.insert_slice %c into %out[0, 0] [{sizes}] [1, 1]
        : tensor<256xf32> into tensor<{whole}xf32>
    scf.yield %s : tensor<{whole}xf32>
  }} else {{
    scf.yield %out : tensor<{whole}xf32>
  }}
  return %r : tensor<{whole}xf32>
}}
"""


@pytest.mark.parametrize(("whole", "changed"), [("1x256", False), ("1x512", True)])
def test_yielded_tile_as_large_as_the_region_is_left(whole: str, changed: bool) -> None:
    before, after = _apply(_store_in_branch("1, 256", whole))
    assert (after != before) == changed


def _by_constant(x: Tensor, s: Tensor, out: Tensor) -> None:
    for r in hl.grid(x.size(0)):
        for c in hl.tile(x.size(1)):
            out[r, c] = x[r, c] * 2.5


def _by_element(x: Tensor, s: Tensor, out: Tensor) -> None:
    for r in hl.grid(x.size(0)):
        factor = s[r]
        for c in hl.tile(x.size(1)):
            out[r, c] = x[r, c] * factor


def _by_sum(x: Tensor, s: Tensor, out: Tensor) -> None:
    for r in hl.grid(x.size(0)):
        factor = x[r, :8].sum()
        for c in hl.tile(x.size(1)):
            out[r, c] = x[r, c] * factor


def _columns(x: Tensor, s: Tensor, out: Tensor) -> None:
    """The unit dim is the last one."""
    for c in hl.grid(x.size(1)):
        for r in hl.tile(x.size(0)):
            out[r, c] = x[r, c] * 2.5


def _stored_and_summed(x: Tensor, s: Tensor, out: Tensor) -> None:
    """The collapsed tile has a use besides the store."""
    for r in hl.grid(x.size(0)):
        total = hl.zeros([], dtype=x.dtype)
        for c in hl.tile(x.size(1)):
            scaled = x[r, c] * 2.5
            out[r, c] = scaled
            total = total + scaled.sum()
        s[r] = total


def _padded_rows(x: Tensor, s: Tensor, out: Tensor) -> None:
    """Rows of zeros and copied ones."""
    for r in hl.grid(out.size(0)):
        out[r, :] = hl.zeros([out.size(1)], dtype=x.dtype)
        if r >= 1:
            if r < 1 + x.size(0):
                out[r, :] = x[r - 1, :]


def _updated_in_steps(x: Tensor, s: Tensor, out: Tensor) -> None:
    for r in hl.grid(x.size(0)):
        for _ in hl.grid(3):
            out[r, :] = out[r, :] * 2 + x[r, :]


def _overwritten(x: Tensor, s: Tensor, out: Tensor) -> None:
    for r in hl.grid(x.size(0)):
        out[r, :] = x[r, :] * 2.5
        if r > 1:
            out[r, :] = x[r, :] * 3 + x[r - 1, :]


def _operands(rows: int, columns: int) -> tuple[Tensor, Tensor, Tensor]:
    """Small integers, of which all results are exact."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-3, 4, (rows, columns), generator=generator).float()
    return x, torch.arange(rows) - 1.0, torch.full((rows, columns), -1.0)


def _kernel(fn, tile: int) -> helion.Kernel:
    config = helion.Config(block_sizes=[tile])
    return helion.kernel(fn, static_shapes=True, backend="mlir", config=config)


@pytest.mark.parametrize("fn", [_by_constant, _by_element, _by_sum])
def test_rows_are_written_in_place(fn) -> None:
    lowered = lower_opt_with_amx(
        generate_mlir(_kernel(fn, 256), list(_operands(4, 1024))),
        fn.__name__,
        lambda stage, _: "split_copies" in stage,
    )
    buffers = lowered[0].splitlines()
    assert any("vector.transfer_write" in line for line in buffers)
    assert not [line for line in buffers if "memref.copy" in line]
    # The sum has a buffer of one element.
    assert not [
        line for line in buffers if "memref.alloc" in line and "256xf32" in line
    ]


@pytest.mark.parametrize(
    ("fn", "buffers"),
    [(_padded_rows, 0), (_updated_in_steps, 1), (_overwritten, 1)],
)
def test_whole_rows_get_no_more_buffers(fn, buffers: int) -> None:
    """As many as without the step."""
    x, s, _ = _operands(4, 64)
    out = torch.full((6, 64) if fn is _padded_rows else (4, 64), -1.0)
    kernel = helion.kernel(
        fn, static_shapes=True, backend="mlir", config=helion.Config()
    )
    lowered = lower_opt_with_amx(
        generate_mlir(kernel, [x, s, out]),
        fn.__name__,
        lambda stage, _: "split_copies" in stage,
    )
    assert lowered[0].count("memref.alloc") == buffers
    old = out.clone()
    kernel(x, s, out)
    if fn is _padded_rows:
        expected = torch.zeros(6, 64)
        expected[1:5] = x
    elif fn is _updated_in_steps:
        expected = old * 8 + x * 7
    else:
        late = torch.arange(4)[:, None] > 1
        expected = torch.where(late, x * 3 + x.roll(1, 0), x * 2.5)
    assert torch.equal(out, expected)


# Whole tiles, a partial last one, and only a partial one.
@pytest.mark.parametrize(
    ("rows", "columns", "tile"), [(4, 512, 256), (3, 600, 256), (40, 17, 64), (1, 1, 1)]
)
@pytest.mark.parametrize(
    "fn", [_by_constant, _by_element, _by_sum, _columns, _stored_and_summed]
)
def test_stored_tiles(fn, rows: int, columns: int, tile: int) -> None:
    x, s, out = _operands(rows, columns)
    factor = {_by_element: s[:, None], _by_sum: x[:, :8].sum(1, keepdim=True)}
    expected = x * factor.get(fn, 2.5)
    _kernel(fn, tile)(x, s, out)
    assert torch.equal(out, expected)
    if fn is _stored_and_summed:
        assert torch.equal(s, expected.sum(1))
