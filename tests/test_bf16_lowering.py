"""bf16 values, which LLVM's x86 code generation aborts on in many vectors: ``lower_bf16``
moves them as i16 and computes with them as f32."""

from __future__ import annotations

import ctypes
import re
from typing import TYPE_CHECKING

import helion
import helion.language as hl
from helion_mlir_utils import normalization
from helion_mlir_utils import relu
from helion_mlir_utils import scalar_mul
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
from mlir.execution_engine import ExecutionEngine
import pytest
import torch

from tests.harness import scalar_pipeline

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import lower_bf16

if TYPE_CHECKING:
    from collections.abc import Callable


def _ints(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, shape, generator=generator).to(dtype)


def _apply(step: Callable, source: str, func: str = "func.func") -> str:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            step(lh_transform.match_op(named_seq.bodyTarget, func))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


def _moves(element: str, suffix: str = "") -> str:
    vector = f"vector<64x{element}>"
    return f"""
llvm.func @f(%p: !llvm.ptr, %m: vector<64xi1>, %v: {vector}) {{
  %a = llvm.load {suffix}%p <alignment = 2> : !llvm.ptr -> {vector}
  %b = llvm.intr.masked.load(%p, %m, %v), alignment(2)
    : (!llvm.ptr, vector<64xi1>, {vector}) -> {vector}
  %c = llvm.shufflevector %a, %b [0, 64, 1, 65] : {vector}
  llvm.store {suffix}%c, %p <alignment = 2> : vector<4x{element}>, !llvm.ptr
  "llvm.intr.masked.store"(%b, %p, %m) <{{alignment = 2 : i64}}>
    : ({vector}, !llvm.ptr, vector<64xi1>) -> ()
  %i = llvm.mlir.constant(3 : i64) : i64
  %e = llvm.extractelement %a[%i : i64] : {vector}
  %g = llvm.insertelement %e, %b[%i : i64] : {vector}
  llvm.store {suffix}%g, %p <alignment = 2> : {vector}, !llvm.ptr
  llvm.return
}}
"""


def test_bf16_moves_are_integers() -> None:
    text = _apply(lower_bf16, _moves("bf16"), "llvm.func")
    ops = ("load", "store", "intr.masked.load", "intr.masked.store")
    ops += ("shufflevector", "extractelement", "insertelement")
    for op in ops:
        lines = [line for line in text.splitlines() if f"llvm.{op}" in line]
        assert len(lines) == (2 if op == "store" else 1), op
        assert all("xi16>" in line and "bf16" not in line for line in lines)
    # Bitcasts are all that is left of the type, between two ops or at the argument.
    others = [line for line in text.splitlines() if "bf16" in line]
    assert all("llvm.bitcast" in line or "llvm.func" in line for line in others)


def test_roundings_to_bf16_are_fenced() -> None:
    text = _apply(
        lower_bf16,
        """
llvm.func @f(%v: vector<8xf32>, %d: vector<8xf64>, %s: f32) -> bf16 {
  %a = llvm.fptrunc %v : vector<8xf32> to vector<8xbf16>
  %b = llvm.fptrunc %d : vector<8xf64> to vector<8xf32>
  %c = llvm.fptrunc %s : f32 to bf16
  llvm.return %c : bf16
}
""",
        "llvm.func",
    )
    # Not the other rounding, nor the scalar.
    fence = re.search(r"(%\w+) = llvm.intr.arithmetic.fence\(%arg0", text).group(1)
    assert text.count("arithmetic.fence") == 1
    assert f"llvm.fptrunc {fence} : vector<8xf32> to vector<8xbf16>" in text


def test_widened_single_lanes_are_fenced() -> None:
    text = _apply(
        lower_bf16,
        """
llvm.func @f(%v: vector<1xbf16>, %w: vector<2xbf16>, %s: bf16, %p: !llvm.ptr) {
  %a = llvm.fpext %v : vector<1xbf16> to vector<1xf32>
  %b = llvm.fpext %w : vector<2xbf16> to vector<2xf32>
  %c = llvm.fpext %s : bf16 to f32
  llvm.store %a, %p : vector<1xf32>, !llvm.ptr
  llvm.store %b, %p : vector<2xf32>, !llvm.ptr
  llvm.store %c, %p : f32, !llvm.ptr
  llvm.return
}
""",
        "llvm.func",
    )
    # Not the other vector, nor the scalar.
    fences = re.findall(r"(%\w+) = llvm.intr.arithmetic.fence", text)
    assert len(fences) == 1
    assert f"llvm.store {fences[0]}, %arg3 : vector<1xf32>" in text


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(_moves("f16"), id="f16"),
        pytest.param(_moves("f32"), id="f32"),
        pytest.param(
            """
llvm.func @f(%p: !llvm.ptr) {
  %a = llvm.load volatile %p : !llvm.ptr -> vector<64xbf16>
  llvm.store volatile %a, %p : vector<64xbf16>, !llvm.ptr
  %c = llvm.load %p : !llvm.ptr -> vector<[16]xbf16>
  llvm.store %c, %p : vector<[16]xbf16>, !llvm.ptr
  llvm.return
}
""",
            id="volatile-scalable",
        ),
    ],
)
def test_other_moves_are_unchanged(source: str) -> None:
    assert _apply(lower_bf16, source, "llvm.func") == _parsed(source)


@pytest.mark.isolated
@pytest.mark.parametrize("op", ["relu", "scalar_mul"])
def test_bf16_rows_of_8k_plus_1(op: str) -> None:
    """Rows converted as they are loaded: LLVM aborted on a bf16 load of 8k+1 lanes."""
    for width in range(9, 130, 8):
        x = torch.randn(3, width).bfloat16()
        if op == "relu":
            out, expected = relu(x), torch.relu(x)
        else:
            out, expected = scalar_mul(x, 2.5), x * 2.5
        assert torch.equal(out, expected), width


def _run(source: str, *arguments: torch.Tensor) -> None:
    """``@f`` of ``source`` through the step and the JIT, of the tensors' addresses."""
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            lower_bf16(named_seq.bodyTarget)
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        engine = ExecutionEngine(module, opt_level=3)
        # The packed entry point: one array of pointers to the arguments.
        addresses = [ctypes.c_void_p(x.data_ptr()) for x in arguments]
        packed = (ctypes.c_void_p * len(addresses))(*map(ctypes.addressof, addresses))
        ctypes.CFUNCTYPE(None, ctypes.c_void_p)(engine.raw_lookup("f"))(packed)


def _run_rounding(
    width: int,
    loaded: list[bool],
    stored: list[bool] | None,
    runtime: bool = False,
    source_type: str = "f32",
) -> None:
    """Load the ``loaded`` lanes of ``width`` (all lanes of bf16: no mask), add 1, round
    to bf16 and store the ``stored`` lanes (None: no mask), through the step and the JIT. With
    ``runtime``, the stored prefix is compared with a count in a loop that LLVM
    unrolls, as the last vector of a partial tile's rows."""
    f32, bf16, masks = (f"vector<{width}x{type_}>" for type_ in ("f32", "bf16", "i1"))
    lanes = ", ".join("true" if lane else "false" for lane in loaded)
    count = width if stored is None else sum(stored)
    if stored is None:
        store = f"llvm.store %r, %o <alignment = 2> : {bf16}, !llvm.ptr"
        mask = ""
    else:
        store = (
            f"llvm.intr.masked.store(%r, %o, %m), alignment(2) : {bf16}, {masks}"
            " into !llvm.ptr"
        )
        kept = ", ".join("true" if lane else "false" for lane in stored)
        steps = ", ".join(map(str, range(width)))
        mask = f"%m = llvm.mlir.constant(dense<[{kept}]> : {masks}) : {masks}"
        if runtime:
            mask = f"""
    %steps = llvm.mlir.constant(dense<[{steps}]> : vector<{width}xi64>) : vector<{width}xi64>
    %left = llvm.sub %n, %i : i64
    %one = llvm.insertelement %left, %none[%zero : i64] : vector<{width}xi64>
    %all = llvm.shufflevector %one, %none [{", ".join(["0"] * width)}] : vector<{width}xi64>
    %m = llvm.icmp "slt" %steps, %all : vector<{width}xi64>"""
    read = f"vector<{width}x{source_type}>"
    load = f"""%l = llvm.mlir.constant(dense<[{lanes}]> : {masks}) : {masks}
    %pad = llvm.mlir.poison : {read}
    %w = llvm.intr.masked.load(%p, %l, %pad), alignment(2)
      : (!llvm.ptr, {masks}, {read}) -> {read}"""
    if source_type == "bf16" and all(loaded):
        load = f"%w = llvm.load %p <alignment = 2> : !llvm.ptr -> {read}"
    if source_type == "bf16":
        load += f"\n    %v = llvm.fpext %w : {read} to {f32}"
    load = load.replace("%w", "%v") if source_type == "f32" else load
    body = f"""
    {load}
    %a = llvm.fadd %v, %ones : {f32}
    %r = llvm.fptrunc %a : {f32} to {bf16}
    {mask}
    {store}"""
    source = f"""
llvm.func @f(%p: !llvm.ptr, %o: !llvm.ptr) {{
  %ones = llvm.mlir.constant(dense<1.0> : {f32}) : {f32}
  %zero = llvm.mlir.constant(0 : i64) : i64
  %n = llvm.mlir.constant({count} : i64) : i64
  %step = llvm.mlir.constant({width} : i64) : i64
  %none = llvm.mlir.poison : vector<{width}xi64>
  llvm.br ^loop(%zero : i64)
^loop(%i: i64):
  {body}
  %next = llvm.add %i, %step : i64
  %again = llvm.icmp "slt" %next, %n : i64
  llvm.cond_br %again, ^loop(%next : i64), ^end
^end:
  llvm.return
}}
"""
    values = torch.arange(width, dtype=torch.float32) * 0.37 - 3
    values = values.bfloat16() if source_type == "bf16" else values
    out = torch.full((width,), 7, dtype=torch.bfloat16)
    expected = torch.where(
        torch.tensor(stored or [True] * width), (values.float() + 1).bfloat16(), out
    )
    _run(source, values, out)
    # Lanes that aren't loaded are unspecified.
    known = torch.tensor(loaded) | ~torch.tensor(stored or [True] * width)
    assert torch.equal(out[known], expected[known])


# Masks that LLVM aborted on (a register masked off, 32k+1 lanes) and others, the cases
# of the step that split such stores by registers.
_PREFIXES = [(32, 9), (32, 16), (64, 33), (64, 41), (40, 17), (40, 33)]
_PREFIXES += [(16, 9), (32, 17), (40, 34), (32, 3), (64, 47), (96, 80), (48, 2)]


@pytest.mark.isolated
@pytest.mark.parametrize("store", ["masked", "masked_in_loop", "unmasked"])
def test_rounded_prefixes(store: str) -> None:
    for width, kept in _PREFIXES:
        prefix = [lane < kept for lane in range(width)]
        stored = None if store == "unmasked" else prefix
        _run_rounding(width, prefix, stored, runtime=store == "masked_in_loop")


@pytest.mark.isolated
def test_rounded_lanes_of_any_mask_and_width() -> None:
    holes = [lane in {0, 2} for lane in range(32)]
    _run_rounding(32, holes, holes)
    for width in range(9, 130, 8):
        full = [True] * width
        _run_rounding(width, full, None)
        _run_rounding(width, full, full)
        _run_rounding(width, [lane < width - 1 for lane in range(width)], full)


@pytest.mark.isolated
def test_bf16_loads() -> None:
    for width in [32, 34, *range(9, 130, 8)]:
        _run_rounding(width, [True] * width, None, source_type="bf16")
    # Prefixes of 32k+1 lanes and others, with holes or of one lane.
    prefixes = [(64, 33), (96, 65), (192, 161), (40, 33), (96, 64), (96, 66)]
    for width, kept in [*prefixes, (64, 17), (32, 1)]:
        prefix = [lane < kept for lane in range(width)]
        _run_rounding(width, prefix, prefix, source_type="bf16")
    holes = [lane != 0 and lane < 34 for lane in range(64)]
    _run_rounding(64, holes, holes, source_type="bf16")


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[8, 16])
)
def _running_sum(x: torch.Tensor, negated: hl.constexpr, out: torch.Tensor) -> None:
    for q in hl.tile(x.size(0)):
        total = hl.zeros([q], dtype=out.dtype)
        for t in hl.tile(x.size(1)):
            if negated:
                total = total + (-x[q, t]).sum(-1)
            else:
                total = total + torch.clamp(x[q, t], min=0.0).sum(-1)
        out[q] = total


@pytest.mark.isolated
@pytest.mark.parametrize("negated", [True, False], ids=["negated", "clamped"])
def test_running_sums_of_bf16(negated: bool) -> None:
    """LLVM made bf16 vectors of the scalars of partial tiles and aborted on them."""
    for rows, columns in [(9, 31), (9, 13), (3, 49), (5, 13)]:
        x = _ints((rows, columns), torch.bfloat16, 0)
        out = torch.zeros(rows, dtype=torch.bfloat16)
        _running_sum(x, hl.constexpr(negated), out)
        expected = -x.float() if negated else x.float().clamp(min=0)
        assert torch.equal(out, expected.sum(1).bfloat16()), (rows, columns)


@pytest.mark.isolated
def test_reductions_of_bf16_round_once() -> None:
    """In bf16, ones stop adding up at 256."""
    ones = torch.ones(1000).bfloat16()
    total, masked = torch.ones(1).bfloat16(), torch.ones(1).bfloat16()
    row = "vector<1000xbf16>"
    source = f"""
llvm.func @f(%p: !llvm.ptr, %o: !llvm.ptr, %q: !llvm.ptr) {{
  %v = llvm.load %p <alignment = 2> : !llvm.ptr -> {row}
  %s = llvm.load %o <alignment = 2> : !llvm.ptr -> bf16
  %r = "llvm.intr.vector.reduce.fadd"(%s, %v) : (bf16, {row}) -> bf16
  llvm.store %r, %o <alignment = 2> : bf16, !llvm.ptr
  %m = llvm.mlir.constant(dense<true> : vector<1000xi1>) : vector<1000xi1>
  %n = llvm.mlir.constant(600 : i32) : i32
  %k = "llvm.intr.vp.reduce.fadd"(%s, %v, %m, %n)
    : (bf16, {row}, vector<1000xi1>, i32) -> bf16
  llvm.store %k, %q <alignment = 2> : bf16, !llvm.ptr
  llvm.return
}}
"""
    _run(source, ones, total, masked)
    # 1001 and 601, rounded to bf16.
    assert total[0] == torch.tensor(1001.0).bfloat16()
    assert masked[0] == torch.tensor(601.0).bfloat16()


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[1, 32])
)
def _larger_or_next(x: torch.Tensor, y: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for t, u in hl.tile([y.size(0), y.size(1)]):
        a, c = x[t, i[u]], y[t, u]
        out[t, u] = torch.where(a > c, a, c + 1)
    return out


@pytest.mark.isolated
def test_where_of_gathered_bf16() -> None:
    """A scalar loop that LLVM vectorized, next to the copy of the tile."""
    for width in (24, 32, 33, 64):
        x = _ints((1, 200), torch.bfloat16, 0)
        y = _ints((1, width), torch.bfloat16, 1)
        i = torch.randint(0, 200, (width,), generator=torch.Generator().manual_seed(0))
        a = x[:, i]
        expected = torch.where(a > y, a, y + 1)
        assert torch.equal(_larger_or_next(x, y, i), expected), width


@pytest.mark.isolated
def test_softmax_of_one_bf16_column_in_one_tile() -> None:
    """65 rows of one column, which a single thread computes in one tile."""
    x = torch.randn(65, 1, generator=torch.Generator().manual_seed(0)).bfloat16()
    out = normalization._softmax_one_kernel((65,))(x)
    assert torch.equal(out, torch.ones_like(x))


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16, 4])
)
def _sums_of_tiles(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([16, 9], dtype=torch.bfloat16)
    for t, u in hl.tile([x.size(0), x.size(1)]):
        out[t, u.id] = torch.sum(x[t, u], dim=1)
    return out


@pytest.mark.isolated
def test_bf16_sums_in_the_scalar_pipeline() -> None:
    """LLVM vectorized the scalar loops and aborted."""
    x = _ints((16, 33), torch.bfloat16, 0)
    with scalar_pipeline():
        out = _sums_of_tiles(x)
    expected = torch.stack([tile.float().sum(1) for tile in x.split(4, 1)], 1)
    assert torch.equal(out, expected.bfloat16())


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[4])
)
def _negated_product_sum(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for t in hl.tile(x.size(0)):
        out[t] = (-(x[t, :] * y[t, :])).sum(-1)


@pytest.mark.isolated
def test_negated_product_sum_of_bf16() -> None:
    for width in (2, 3, 9, 17, 25, 33):
        x = _ints((5, width), torch.bfloat16, 0)
        y = _ints((5, width), torch.bfloat16, 1)
        out = torch.zeros(5, dtype=torch.bfloat16)
        _negated_product_sum(x, y, out)
        expected = -(x.float() * y.float()).sum(1)
        assert torch.equal(out, expected.bfloat16()), width


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[32, 64])
)
def _add_pair_product(out: torch.Tensor, b: torch.Tensor, a: torch.Tensor) -> None:
    for tm, tn in hl.tile(out.shape):
        total = out[tm, tn].to(torch.float32)
        shifted = b[:, tn] + 1
        pairs = shifted.reshape(1, 2, shifted.size(1)).permute(0, 2, 1)
        total = total + torch.einsum("mcv,cnv->mn", a[tm, :, :], pairs)
        out[tm, tn] = total.to(torch.bfloat16)


@pytest.mark.isolated
@pytest.mark.parametrize("rows", [32, 17])
def test_bf16_product_of_16_and_1_columns(rows: int) -> None:
    """The accumulator is widened in vectors of 16 lanes and of 1, and joined to 17: LLVM
    asserted where it followed the joined lanes back through the widening."""
    out = _ints((rows, 17), torch.bfloat16, 0)
    b = _ints((2, 17), torch.bfloat16, 1)
    a = _ints((rows, 1, 2), torch.bfloat16, 2)
    expected = out.float() + a.float()[:, 0] @ (b.float() + 1)
    _add_pair_product(out, b, a)
    assert torch.equal(out, expected.bfloat16())


_ARITHMETIC = """
llvm.func @f(%p: !llvm.ptr, %m: vector<9xi1>, %s: bf16, %n: i32) {
  %a = llvm.load %p <alignment = 2> : !llvm.ptr -> vector<9xbf16>
  %b = llvm.fadd %a, %a : vector<9xbf16>
  %c = llvm.fcmp "ogt" %b, %a : vector<9xbf16>
  %d = llvm.select %c, %b, %a : vector<9xi1>, vector<9xbf16>
  %e = llvm.fneg %d : vector<9xbf16>
  %g = "llvm.intr.maximum"(%e, %a) : (vector<9xbf16>, vector<9xbf16>) -> vector<9xbf16>
  %h = "llvm.intr.vector.reduce.fadd"(%s, %g) : (bf16, vector<9xbf16>) -> bf16
  %i = "llvm.intr.vp.reduce.fadd"(%h, %g, %m, %n)
    : (bf16, vector<9xbf16>, vector<9xi1>, i32) -> bf16
  llvm.br ^next(%g, %i : vector<9xbf16>, bf16)
^next(%j: vector<9xbf16>, %k: bf16):
  %l = llvm.fsub %k, %s : bf16
  llvm.store %j, %p <alignment = 2> : vector<9xbf16>, !llvm.ptr
  llvm.store %l, %p <alignment = 2> : bf16, !llvm.ptr
  llvm.return
}
"""


def test_no_bf16_is_computed_with() -> None:
    text = _apply(lower_bf16, _ARITHMETIC, "llvm.func")
    # Left: bits read as bf16 or the other way round, roundings and constants.
    left = r"llvm\.(func|bitcast|fptrunc|mlir\.constant|mlir\.poison)"
    others = [line for line in text.splitlines() if "bf16" in line]
    assert others and all(re.search(left, line) for line in others)
    assert "llvm.fneg" not in text


@helion.kernel(
    backend="mlir", static_shapes=False, config=helion.Config(block_sizes=[8])
)
def _row_max(x: torch.Tensor, position: torch.Tensor, value: torch.Tensor) -> None:
    for t in hl.tile(x.size(0)):
        value[t], position[t] = torch.max(x[t, :], -1)


@helion.kernel(
    backend="mlir", static_shapes=False, config=helion.Config(block_sizes=[8])
)
def _row_min(x: torch.Tensor, value: torch.Tensor, first: torch.Tensor) -> None:
    for t in hl.tile(x.size(0)):
        value[t] = torch.amin(x[t, :], -1)
        first[t] = x[t, 0].to(torch.float32)


@pytest.mark.isolated
@pytest.mark.parametrize("rows", [8, 33])
def test_row_max_of_bf16(rows: int) -> None:
    """The start values, -inf, rounded to a vector of 8, were folded to a constant that
    LLVM couldn't select."""
    # 1 last: a kernel compiled for it takes no other width.
    for width in [*range(2, 34), 64, 1]:
        x = torch.stack([torch.randperm(width) for _ in range(rows)]).bfloat16()
        position, value = torch.zeros(rows, dtype=torch.int64), x.new_zeros(rows)
        _row_max(x, position, value)
        assert torch.equal(position, x.argmax(1)), width
        assert torch.equal(value, x.amax(1)), width
        first = torch.zeros(rows)
        _row_min(x, value, first)
        assert torch.equal(value, x.amin(1)), width
        assert torch.equal(first, x[:, 0].float()), width
