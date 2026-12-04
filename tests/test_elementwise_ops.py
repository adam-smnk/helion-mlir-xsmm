"""Elementwise ops against torch, one line each in a table: integers exactly, floats
against f64 with the same NaNs and infinities. The values are all pairs of some special
ones (the ends of the types, integers that no float holds, zeros of both signs,
infinities) and random ones of many sizes. The last tile is partial.

What needs a kernel or a check of its own comes after the tables."""

# Helion compiles the source of the ops: ``operator.add`` has none.
# ruff: noqa: FURB118

from __future__ import annotations

from typing import Callable

import helion
import helion.language as hl
import pytest
import torch
import torch.nn.functional as F

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError

Op = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

_kernel = helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16])
)


def ids(dtype: object) -> str | None:
    return str(dtype).removeprefix("torch.") if isinstance(dtype, torch.dtype) else None


@_kernel
def eight_ops(
    x: torch.Tensor,
    y: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
    out2: torch.Tensor,
    out3: torch.Tensor,
    out4: torch.Tensor,
    out5: torch.Tensor,
    out6: torch.Tensor,
    out7: torch.Tensor,
    op0: Op,
    op1: Op,
    op2: Op,
    op3: Op,
    op4: Op,
    op5: Op,
    op6: Op,
    op7: Op,
) -> None:
    for t in hl.tile(x.size(0)):
        out0[t] = op0(x[t], y[t])
        out1[t] = op1(x[t], y[t])
        out2[t] = op2(x[t], y[t])
        out3[t] = op3(x[t], y[t])
        out4[t] = op4(x[t], y[t])
        out5[t] = op5(x[t], y[t])
        out6[t] = op6(x[t], y[t])
        out7[t] = op7(x[t], y[t])


def results(
    ops: dict[str, Op], x: torch.Tensor, y: torch.Tensor, like: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor | str]:
    """The ops' results by name, of the types of ``like``, or why one has none. Eight ops
    to a kernel, or if one of them is refused, one."""
    found: dict[str, torch.Tensor | str] = {}

    def run(names: list[str]) -> None:
        group = (names * 8)[:8]
        outs = [torch.empty_like(like[name]) for name in group]
        try:
            eight_ops(x, y, *outs, *(ops[name] for name in group))
        except Exception as error:
            if len(names) == 1:
                found[names[0]] = f"{type(error).__name__}: {str(error).strip()[:80]}"
            for name in names if len(names) > 1 else ():
                run([name])
            return
        found.update(zip(names, outs, strict=False))

    names = list(ops)
    for start in range(0, len(names), 8):
        run(names[start : start + 8])
    return found


def expect_equal(
    got: dict[str, torch.Tensor | str],
    wanted: dict[str, torch.Tensor],
    differing: int = 0,
) -> None:
    """At most ``differing`` elements of each are others."""
    wrong = {}
    for name, value in got.items():
        if isinstance(value, str):
            wrong[name] = value
            continue
        same = (value == wanted[name]) | (
            (value != value) & (wanted[name] != wanted[name])
        )
        if (count := int((~same).sum())) > differing:
            wrong[name] = count
    assert not wrong, wrong  # (an isolated test's message has no values of its own)


DIVISIONS: dict[str, Op] = {
    "trunc": lambda x, y: torch.div(x, y, rounding_mode="trunc"),
    "remainder": lambda x, y: x % y,
    "fmod": lambda x, y: torch.fmod(x, y),
    "floor": lambda x, y: x // y,
}
INTEGER_OPS: dict[str, Op] = {
    **DIVISIONS,
    "neg": lambda x, y: -x,
    "neg_widened": lambda x, y: (-x).to(torch.int64),
    "abs": lambda x, y: torch.abs(x),
    "root": lambda x, y: (x & 15) ** 0.5,
    "floor_by_1": lambda x, y: x // 1,
    "floor_by_8": lambda x, y: x // 8,
    "floor_by_7": lambda x, y: x // 7,
    "floor_by_minus_3": lambda x, y: x // -3,
    "remainder_by_7": lambda x, y: x % 7,
    "remainder_of_100": lambda x, y: 100 % y,
    "bool_gt": lambda x, y: (y > 3) > x,
    "bool_lt": lambda x, y: (y > 3) < x,
    "bool_ge": lambda x, y: (y > 3) >= x,
    "bool_le": lambda x, y: (y > 3) <= x,
    "bool_eq": lambda x, y: (y > 3) == x,
    "gt_bool": lambda x, y: x > (y > 3),
    "bool_mul": lambda x, y: (y > 3) * x,
    "bool_maximum": lambda x, y: torch.maximum(x, y > 3),
    "bool_where": lambda x, y: torch.where(x > 0, y > 3, x),
}


def shifted(x: torch.Tensor, by: torch.Tensor, *, left: bool) -> torch.Tensor:
    """``x`` shifted by ``by``; by the width or more, or a negative amount, nothing of it
    is left but the sign."""
    bits = torch.iinfo(x.dtype).bits
    inside = (by >= 0) & (by < bits)
    if left:
        return torch.where(inside, x << torch.where(inside, by, 0), 0)
    return x >> torch.where(inside, by, bits - 1)


@_kernel
def two_ops_with_number(
    x: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
    op0: Op,
    op1: Op,
    n: hl.constexpr,
) -> None:
    """The number is a constant of the kernel (one of a lambda's own closure isn't)."""
    for t in hl.tile(x.size(0)):
        out0[t] = op0(x[t], n)
        out1[t] = op1(x[t], n)


def integers(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Without a 0 to divide by, and without -1 for the least integer, where the CPU's
    division traps in torch."""
    info = torch.iinfo(dtype)
    edges = [info.min, info.min + 1, info.max, info.max // 3, 0, 1, 3, 8, -1, -7, 100]
    edges += [v for v in (2**24 + 1, 2**31 + 1, 2**53 + 1) if v <= info.max]
    generator = torch.Generator().manual_seed(0)
    low, high = max(info.min, -(2**62)), min(info.max, 2**62)
    many = torch.randint(low, high, (2, 301), dtype=dtype, generator=generator)
    pairs = torch.cartesian_prod(*[torch.tensor(edges, dtype=dtype)] * 2)
    x, y = torch.cat((pairs, many.T)).T.contiguous()
    return x, torch.where((y == 0) | ((y == -1) & (x == info.min)), 3, y)


def expect_divisions_by_minus_1(x: torch.Tensor) -> None:
    """The least integer wraps."""
    wanted = {"trunc": -x, "remainder": 0 * x, "fmod": 0 * x, "floor": -x}
    expect_equal(results(DIVISIONS, x, torch.full_like(x, -1), wanted), wanted)


INTEGERS = [torch.int8, torch.int16, torch.int32, torch.int64]


@pytest.mark.parametrize(
    "dtype",
    # torch-mlir has crashed on bytes.
    [pytest.param(torch.int8, marks=pytest.mark.isolated), *INTEGERS[1:]],
    ids=ids,
)
def test_integers(dtype: torch.dtype) -> None:
    x, y = integers(dtype)
    table = {
        **INTEGER_OPS,
        "shl": lambda x, y: x << y,
        "shr": lambda x, y: x >> y,
    }
    wanted = {name: op(x, y) for name, op in INTEGER_OPS.items()}
    wanted["shl"] = shifted(x, y, left=True)
    wanted["shr"] = shifted(x, y, left=False)
    expect_equal(results(table, x, y, wanted), wanted)
    expect_divisions_by_minus_1(x)


@pytest.mark.parametrize("dtype", INTEGERS, ids=ids)
def test_integers_shifted_by_a_constant(dtype: torch.dtype) -> None:
    x, _ = integers(dtype)
    bits = torch.iinfo(dtype).bits
    # 259 wraps to the tile's type first, to 3 for int8.
    for n in (bits - 1, bits, 259):
        outs = torch.empty_like(x), torch.empty_like(x)
        ops = (lambda x, n: x << n), (lambda x, n: x >> n)
        two_ops_with_number(x, *outs, *ops, hl.constexpr(n))
        by = torch.full_like(x, 3 if (bits, n) == (8, 259) else min(n, 127))
        for out, left in zip(outs, (True, False), strict=True):
            assert torch.equal(out, shifted(x, by, left=left)), (n, left)


@pytest.mark.parametrize("dtype", INTEGERS[:3], ids=ids)
def test_integers_clamped_outside_their_type(dtype: torch.dtype) -> None:
    x, _ = integers(dtype)
    beyond = torch.iinfo(dtype).max + 45
    both = (lambda x, n: torch.clamp(x, -n, n)), (lambda x, n: torch.clamp(x, -3, n))
    one = (lambda x, n: torch.clamp(x, min=-n)), (lambda x, n: torch.clamp(x, max=n))
    for ops in (both, one):
        outs = torch.empty_like(x), torch.empty_like(x)
        two_ops_with_number(x, *outs, *ops, hl.constexpr(beyond))
        for out, op in zip(outs, ops, strict=True):
            assert torch.equal(out, op(x, beyond))


# The error allowed for f32 in units of its eps: 1 is correctly rounded or nearly, the rest
# is that of MLIR's polynomials.
FLOAT_OPS: dict[str, tuple[Op, float]] = {
    "floor": (lambda x, y: x // y, 1),
    # f32's 0.1, so that f64 divides by the same number.
    "floor_by_number": (lambda x, y: x // 0.10000000149011612, 1),
    "floor_of_number": (lambda x, y: 3.0 // y, 1),
    "remainder": (lambda x, y: x % y, 1),
    "fmod": (lambda x, y: torch.fmod(x, y), 1),
    "fmod_by_number": (lambda x, y: torch.fmod(x, 2.5), 1),
    "pow_0.5": (lambda x, y: x**0.5, 2),
    "pow_-0.5": (lambda x, y: x**-0.5, 2),
    "pow_-1": (lambda x, y: x**-1, 2),
    "pow_-2": (lambda x, y: x**-2, 3),
    "pow_-3": (lambda x, y: x**-3, 3),
    "pow_-1.0": (lambda x, y: x**-1.0, 2),
    "pow_-2.0": (lambda x, y: x**-2.0, 3),
    "pow_-3.0": (lambda x, y: x**-3.0, 3),
    "sin": (lambda x, y: torch.sin(x), 2),
    "cos": (lambda x, y: torch.cos(x), 2),
    "atan2": (lambda x, y: torch.atan2(x, y), 40),
    "sigmoid": (lambda x, y: torch.sigmoid(x), 5),
    "gelu": (lambda x, y: F.gelu(x), 8),
    "gelu_tanh": (lambda x, y: F.gelu(x, approximate="tanh"), 8),
}
# Near a zero of the function, and where a polynomial ends in 0.
ABSOLUTE = {"sin": 1e-6, "cos": 1e-6, "gelu": 1e-6, "gelu_tanh": 1e-6}
# The inputs of these functions aren't reduced for all of f32's range.
LARGEST = {"sin": 2.0**26, "cos": 2.0**26}
EXACT_ZEROS = ("floor", "fmod", "remainder", "pow_", "atan2")


def floats(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inf = float("inf")
    edges = [0.0, 1.0, 0.1, 1.5, 2.5, 7.0, 1e-20, 1e20, inf]
    edges += [-edge for edge in edges] + [float("nan")]
    # Quotients that round up to an integer, and large ones.
    x = [3.0, 4.2, -4.2, 5.9604645e-08, -5.9604645e-08, 3338.56, -1e6, 8e5, 0.3]
    y = [0.1, 0.7, 0.7, -3.0, 3.0, -1.3e-3, 0.01, 1e-3, 0.1]
    generator = torch.Generator().manual_seed(0)
    many = torch.randn(2, 601, dtype=torch.float64, generator=generator)
    many[0] *= torch.logspace(-3, 6, 601, dtype=torch.float64)
    many[1] *= torch.logspace(-2, 2, 601, dtype=torch.float64).flip(0)
    pairs = torch.cartesian_prod(*[torch.tensor(edges, dtype=torch.float64)] * 2)
    quotients = torch.tensor([x, y], dtype=torch.float64).T
    x, y = torch.cat((pairs, quotients, many.T)).T.to(dtype).contiguous()
    return x, y


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64], ids=ids
)
def test_floats(dtype: torch.dtype) -> None:
    x, y = floats(dtype)
    table = {name: op for name, (op, _) in FLOAT_OPS.items()}
    exact = {name: op(x.double(), y.double()) for name, op in table.items()}
    wanted = {name: value.to(dtype) for name, value in exact.items()}
    eps, smallest = torch.finfo(dtype).eps, torch.finfo(dtype).tiny
    wrong = {}
    for name, got in results(table, x, y, wanted).items():
        if isinstance(got, str):
            wrong[name] = got
            continue
        # Narrower types are computed in f32 and rounded once.
        error = FLOAT_OPS[name][1] * eps if eps <= 2**-23 else 0.51 * eps
        absolute = smallest + (ABSOLUTE.get(name, 0.0) if eps >= 2**-23 else 4 * eps)
        same = (got == wanted[name]) | (got.isnan() & wanted[name].isnan())
        close = (got.double() - exact[name]).abs() <= error * exact[
            name
        ].abs() + absolute
        good = same | (got.isfinite() & wanted[name].isfinite() & close)
        good |= x.abs() > LARGEST.get(name, float("inf"))
        if name.startswith(EXACT_ZEROS):
            zeros = (got == 0) & (wanted[name] == 0)
            good &= ~zeros | (got.signbit() == wanted[name].signbit())
        for i in (~good).nonzero().flatten()[:1].tolist():
            values = (x, y, got, wanted[name])
            wrong[name] = int((~good).sum()), *(value[i].item() for value in values)
    assert not wrong


NARROW_OPS: dict[str, Op] = {
    "addcmul": lambda x, y: torch.addcmul(x, x, y, value=0.1),
    "addcdiv": lambda x, y: torch.addcdiv(x, x, y, value=0.1),
    "product": lambda x, y: x * 0.1,
    "quotient": lambda x, y: x / 0.3,
    "quotient_by_integer": lambda x, y: x / 5001,
    # Beyond the largest f16 value.
    "product_with_large": lambda x, y: x * 1e5,
    "quotient_of_number": lambda x, y: 0.3 / y,
    # It rounds these numbers first, but not those above.
    "add_alpha": lambda x, y: torch.add(x, y, alpha=0.3),
    "sub_alpha": lambda x, y: torch.sub(x, y, alpha=0.3),
    "rsub_alpha": lambda x, y: torch.rsub(x, y, alpha=0.3),
    "number_minus_multiple": lambda x, y: torch.rsub(x, 0.7, alpha=0.3),
    # torch rounds the quotient of tiles here, too.
    "trunc": lambda x, y: torch.div(x, y, rounding_mode="trunc"),
    # It divides by the number, but takes the remainder by its rounding.
    "floor_by_number": lambda x, y: x // 0.1,
    "remainder_by_number": lambda x, y: x % 0.1,
    "fmod_by_number": lambda x, y: torch.fmod(x, 0.1),
    "sigmoid": lambda x, y: torch.sigmoid(x),
}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=ids)
def test_steps_and_numbers_are_rounded_as_in_torch(dtype: torch.dtype) -> None:
    x = torch.linspace(-9.0, 9.0, 1009).to(dtype)
    y = torch.linspace(0.3, 7.0, 1009).to(dtype).flip(0)
    wanted = {name: op(x, y) for name, op in NARROW_OPS.items()}
    # The approximated exponential can be on the other side of a tie, and a product that
    # is fused with a sum.
    expect_equal(results(NARROW_OPS, x, y, wanted), wanted, differing=10)


@_kernel
def sine_and_cosine(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sine, cosine = torch.empty_like(x), torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        sine[t] = torch.sin(x[t])
        cosine[t] = torch.cos(x[t])
    return sine, cosine


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=ids)
def test_sine_and_cosine_of_large_arguments(dtype: torch.dtype) -> None:
    """Their error grows, but they stay between -1 and 1, as long as there is a result."""
    for got in sine_and_cosine(torch.tensor([1e9, -3e10, 6e10], dtype=dtype)):
        assert (got.abs() <= 1.0 + 1e-6).all()


@pytest.mark.isolated
@pytest.mark.parametrize("dtype", INTEGERS, ids=ids)
def test_divisions_of_a_partial_tile_in_the_scalar_pipeline(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tile's padding isn't divided by its 0, nor the least integer by -1. Both trap,
    unlike in the vectors of the default pipeline."""
    monkeypatch.setenv("HELION_MLIR_PIPELINE", "scalar")
    x = torch.arange(-17, 18).to(dtype)
    y = torch.tensor(([3, -3, 7, 1, 8, 5, -100, 2] * 5)[:35], dtype=dtype)
    wanted = {name: op(x, y) for name, op in DIVISIONS.items()}
    expect_equal(results(DIVISIONS, x, y, wanted), wanted)
    expect_divisions_by_minus_1(torch.full_like(x, torch.iinfo(dtype).min))


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[4])
)
def scans(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sums, products = [torch.empty_like(x, dtype=torch.int64) for _ in range(2)]
    for t in hl.tile(x.size(0)):
        sums[t, :] = torch.cumsum(x[t, :], dim=1)
        products[t, :] = x[t, :].cumprod(-1)
    return sums, products


@pytest.mark.parametrize("dtype", [torch.bool, *INTEGERS], ids=ids)
def test_scans_of_integers_are_in_int64(dtype: torch.dtype) -> None:
    if dtype == torch.bool:
        x = (torch.arange(35) % 3 != 0).view(5, 7)
    else:
        x = integers(dtype)[0][-35:].view(5, 7)
    sums, products = scans(x)
    assert torch.equal(sums, x.cumsum(1))
    assert torch.equal(products, x.cumprod(1))


@pytest.mark.isolated
def test_refusals_name_the_op() -> None:
    """Of what would kill the process, be silently wrong, or raises in torch."""

    @_kernel
    def apply(out: torch.Tensor, x: torch.Tensor, y: torch.Tensor, op: Op) -> None:
        for t in hl.tile(x.size(0)):
            out[t] = op(x[t], y[t])

    def generate(op: Op, dtype: torch.dtype) -> None:
        x = torch.ones(35, dtype=dtype)
        generate_mlir(apply, [op(x, x), x, x, op])

    with pytest.raises(
        UnsupportedOperationError, match=r"(?s)aten\.pow.*i8 tensor with a Python float"
    ):
        generate(lambda x, y: x**0.3, torch.int8)
    with pytest.raises(UnsupportedOperationError, match=r"(?s)clamp.*torch\.bool"):
        generate(lambda x, y: torch.clamp(x, min=y), torch.bool)
    with pytest.raises(UnsupportedOperationError, match="division by 0"):
        generate_mlir(apply, [x := torch.ones(35).int(), x, x, lambda x, y: x // 0])
