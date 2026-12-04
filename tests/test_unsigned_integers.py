"""Unsigned integers, and what mixes them with signed ones, against Python's integers:
torch's CPU kernels have no shifts or additions of uint32 and uint64."""

from __future__ import annotations

from itertools import starmap
from typing import TYPE_CHECKING

import helion
import helion.language as hl
import pytest
import torch

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError

if TYPE_CHECKING:
    from collections.abc import Callable

SIGNED = [torch.int16, torch.int32, torch.int64]
UNSIGNED = [torch.uint8, torch.uint16, torch.uint32, torch.uint64]


def ids(dtype: object) -> str | None:
    return str(dtype).removeprefix("torch.") if isinstance(dtype, torch.dtype) else None


def kernel(*blocks: int) -> Callable[[object], helion.Kernel]:
    return helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=list(blocks)),
    )


def wrapped(value: int, dtype: torch.dtype) -> int:
    info = torch.iinfo(dtype)
    return (value - info.min) % (1 << info.bits) + info.min


def edge_values(dtype: torch.dtype) -> torch.Tensor:
    """21 values, so that the last tile of 8 is partial."""
    info = torch.iinfo(dtype)
    values = [
        0,
        1,
        2,
        3,
        7,
        100,
        info.max,
        info.max - 1,
        info.max // 2,
        info.max // 2 + 1,
    ]
    values += [info.max // 3, -1, -2, -7, -100, info.min, info.min + 1, info.min // 3]
    values += [0x9E3779B97F4A7C15, 0x5555555555555555, 0xC2B2AE3D27D4EB4F]
    return torch.tensor([wrapped(value, dtype) for value in values], dtype=dtype)


def expect(result: torch.Tensor, wanted: list[int]) -> None:
    assert result.tolist() == [wrapped(value, result.dtype) for value in wanted]


def shifted(x: int, by: int, bits: int, left: bool) -> int:
    """Nothing is left beyond the width."""
    by = min(by, bits)
    return x << by if left else x >> by


@kernel(8)
def shift_constant(
    x: torch.Tensor, by: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    left, right = torch.empty_like(x), torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        left[t] = x[t] << by
        right[t] = x[t] >> by
    return left, right


@kernel(8)
def shift_tensor(
    x: torch.Tensor, by: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    left, right = torch.empty_like(x), torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        left[t] = x[t] << by[t]
        right[t] = x[t] >> by[t]
    return left, right


@pytest.mark.parametrize("dtype", UNSIGNED, ids=ids)
def test_shift_by_a_constant(dtype: torch.dtype) -> None:
    x = edge_values(dtype)
    bits = torch.iinfo(dtype).bits
    for by in (1, bits - 1, bits, bits + 3):
        left, right = shift_constant(x, hl.constexpr(by))
        expect(left, [shifted(v, by, bits, left=True) for v in x.tolist()])
        expect(right, [shifted(v, by, bits, left=False) for v in x.tolist()])


@pytest.mark.parametrize("dtype", UNSIGNED, ids=ids)
def test_shift_by_a_tensor(dtype: torch.dtype) -> None:
    x = edge_values(dtype)
    bits = torch.iinfo(dtype).bits
    amounts = [0, 1, bits - 1, bits, bits + 1, 100, 3, 5, 2, 7]
    by = torch.tensor((amounts * 3)[:21], dtype=dtype)
    left, right = shift_tensor(x, by)
    pairs = list(zip(x.tolist(), by.tolist(), strict=True))
    expect(left, [shifted(v, s, bits, left=True) for v, s in pairs])
    expect(right, [shifted(v, s, bits, left=False) for v, s in pairs])
    if dtype is torch.uint8:
        assert torch.equal(left, x << by)
        assert torch.equal(right, x >> by)


@kernel(8)
def arithmetic(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    both, either, differ, flipped, mixed = (torch.empty_like(x) for _ in range(5))
    for t in hl.tile(x.size(0)):
        a, b = x[t], y[t]
        both[t] = a & b
        either[t] = a | b
        differ[t] = a ^ b
        flipped[t] = ~a
        mixed[t] = (a * b + 3) * 0x5E3779B1 - a
    return both, either, differ, flipped, mixed


@pytest.mark.parametrize("dtype", [*SIGNED, *UNSIGNED], ids=ids)
def test_bitwise_and_wrapping_arithmetic(dtype: torch.dtype) -> None:
    x = edge_values(dtype)
    y = x.flip(0)
    both, either, differ, flipped, mixed = arithmetic(x, y)
    pairs = list(zip(x.tolist(), y.tolist(), strict=True))
    expect(both, [a & b for a, b in pairs])
    expect(either, [a | b for a, b in pairs])
    expect(differ, [a ^ b for a, b in pairs])
    expect(flipped, [~a for a, _ in pairs])
    expect(mixed, [(a * b + 3) * 0x5E3779B1 - a for a, b in pairs])


@kernel(8)
def order(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    below, above = (torch.empty(x.size(0), dtype=torch.bool) for _ in range(2))
    top, low, picked = (torch.empty_like(x) for _ in range(3))
    for t in hl.tile(x.size(0)):
        a, b = x[t], y[t]
        below[t] = a < b
        above[t] = a >= 100
        top[t] = torch.maximum(a, b)
        low[t] = torch.minimum(a, b)
        picked[t] = torch.where(a > b, a, b + 1)
    return below, above, top, low, picked


@pytest.mark.parametrize("dtype", UNSIGNED, ids=ids)
def test_unsigned_order(dtype: torch.dtype) -> None:
    x = edge_values(dtype)
    y = x.roll(5)
    below, above, top, low, picked = order(x, y)
    pairs = list(zip(x.tolist(), y.tolist(), strict=True))
    assert below.tolist() == [a < b for a, b in pairs]
    assert above.tolist() == [a >= 100 for a, _ in pairs]
    expect(top, list(starmap(max, pairs)))
    expect(low, list(starmap(min, pairs)))
    expect(picked, [a if a > b else b + 1 for a, b in pairs])


@kernel(8)
def chosen(
    x: torch.Tensor, y: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    for t in hl.tile(x.size(0)):
        left[t] = torch.where(x[t] > 100, x[t], y[t])
        right[t] = torch.where(x[t] > 100, y[t], x[t])
    return left, right


@pytest.mark.parametrize(
    "other",
    [torch.int8, torch.int16, torch.int32, torch.int64, torch.float32, torch.bfloat16],
    ids=ids,
)
def test_where_of_two_types(other: torch.dtype) -> None:
    """Each side is converted by its own sign."""
    x, y = edge_values(torch.uint8), (torch.arange(21) - 8).to(other)
    results = torch.where(x > 100, x, y), torch.where(x > 100, y, x)
    outs = [torch.zeros_like(result) for result in results]
    for out, result in zip(chosen(x, y, *outs), results, strict=True):
        assert torch.equal(out, result)


@kernel(8)
def to_integers(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    i16 = torch.empty(x.size(0), dtype=torch.int16)
    i32 = torch.empty(x.size(0), dtype=torch.int32)
    i64 = torch.empty(x.size(0), dtype=torch.int64)
    u8 = torch.empty(x.size(0), dtype=torch.uint8)
    u16 = torch.empty(x.size(0), dtype=torch.uint16)
    u32 = torch.empty(x.size(0), dtype=torch.uint32)
    u64 = torch.empty(x.size(0), dtype=torch.uint64)
    for t in hl.tile(x.size(0)):
        v = x[t]
        i16[t] = v.to(torch.int16)
        i32[t] = v.to(torch.int32)
        i64[t] = v.to(torch.int64)
        u8[t] = v.to(torch.uint8)
        u16[t] = v.to(torch.uint16)
        u32[t] = v.to(torch.uint32)
        u64[t] = v.to(torch.uint64)
    return i16, i32, i64, u8, u16, u32, u64


@kernel(8)
def to_others(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    f32 = torch.empty(x.size(0), dtype=torch.float32)
    f64 = torch.empty(x.size(0), dtype=torch.float64)
    bf16 = torch.empty(x.size(0), dtype=torch.bfloat16)
    flag = torch.empty(x.size(0), dtype=torch.bool)
    for t in hl.tile(x.size(0)):
        v = x[t]
        f32[t] = v.to(torch.float32)
        f64[t] = v.to(torch.float64)
        bf16[t] = v.to(torch.bfloat16)
        flag[t] = v.to(torch.bool)
    return f32, f64, bf16, flag


@pytest.mark.parametrize("source", [torch.int32, torch.int64, *UNSIGNED], ids=ids)
def test_integer_conversions(source: torch.dtype) -> None:
    x = edge_values(source)
    for out in to_integers(x):
        expect(out, x.tolist())


@pytest.mark.parametrize("source", UNSIGNED, ids=ids)
def test_conversions_from_unsigned(source: torch.dtype) -> None:
    x = edge_values(source)
    for out in to_others(x):
        assert torch.equal(out, x.to(out.dtype))


def test_conversions_to_unsigned() -> None:
    x = torch.arange(21, dtype=torch.float32) * 11.7
    flags = torch.arange(21) % 3 == 0
    for out in to_integers(x):
        expect(out, [int(v) for v in x.tolist()])
    for out in to_integers(flags):
        expect(out, flags.int().tolist())


# --- MurmurHash3, as vLLM's sampler draws its noise -----------------------------------

M32 = 0xFFFFFFFF


def rotl32(value: torch.Tensor, shift: int) -> torch.Tensor:
    return (value << shift) | (value >> (32 - shift))


def murmur3_mix(h: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    key = rotl32(key * 0xCC9E2D51, 15) * 0x1B873593
    return rotl32(h ^ key, 13) * 5 + 0xE6546B64


def murmur3_fmix32(h: torch.Tensor) -> torch.Tensor:
    h = (h ^ (h >> 16)) * 0x85EBCA6B
    h = (h ^ (h >> 13)) * 0xC2B2AE35
    return h ^ (h >> 16)


def murmur3_hash32(
    seed: torch.Tensor, pos: torch.Tensor, offset: torch.Tensor
) -> torch.Tensor:
    h = (seed ^ seed).to(torch.uint32)
    h = murmur3_mix(h, (seed & M32).to(torch.uint32))
    h = murmur3_mix(h, ((seed >> 32) & M32).to(torch.uint32))
    h = murmur3_mix(h, (pos & M32).to(torch.uint32))
    h = murmur3_mix(h, offset.to(torch.uint32))
    return murmur3_fmix32(h ^ 16)


def uniform32(random32: torch.Tensor) -> torch.Tensor:
    high = (random32 >> 16).to(torch.int32)
    low = (random32 & 0xFFFF).to(torch.int32)
    return (
        high.to(torch.float32) * 1.52587890625e-05
        + (low.to(torch.float32) + 0.5) * 2.3283064365386963e-10
    )


@kernel(32)
def hash_tokens(
    seeds: torch.Tensor, pos: torch.Tensor, tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per request, the hash of every token id and its uniform number."""
    hashes = torch.empty(seeds.size(0), tokens.size(0), dtype=torch.uint32)
    uniforms = torch.empty(seeds.size(0), tokens.size(0), dtype=torch.float32)
    for r in hl.grid(seeds.size(0)):
        for t in hl.tile(tokens.size(0)):
            h = murmur3_hash32(seeds[r], pos[r], tokens[t])
            hashes[r, t] = h
            uniforms[r, t] = uniform32(h)
    return hashes, uniforms


def python_hash(seed: int, pos: int, token: int) -> int:
    def rotl(value: int, shift: int) -> int:
        return (value << shift | value >> (32 - shift)) & M32

    h = 0
    for key in (seed & M32, seed >> 32 & M32, pos & M32, token & M32):
        key = rotl(key * 0xCC9E2D51 & M32, 15) * 0x1B873593 & M32
        h = (rotl(h ^ key, 13) * 5 + 0xE6546B64) & M32
    h ^= 16
    h = (h ^ h >> 16) * 0x85EBCA6B & M32
    h = (h ^ h >> 13) * 0xC2B2AE35 & M32
    return h ^ h >> 16


def test_murmur3_bit_for_bit() -> None:
    seeds = torch.tensor(
        [0, 1, -1, 0x0123456789ABCDEF, -(1 << 63), 0x80000000FFFFFFFF - (1 << 64)]
    )
    pos = torch.tensor([0, 1, 77, -1, 2**31, 5])
    tokens = torch.cat([torch.arange(90), torch.tensor([-1, 2**31 - 1, 262207])])
    hashes, uniforms = hash_tokens(seeds, pos, tokens)
    wanted = [
        [python_hash(seed, at, token) for token in tokens.tolist()]
        for seed, at in zip(seeds.tolist(), pos.tolist(), strict=True)
    ]
    assert hashes.tolist() == wanted
    # The correctly rounded (h + 0.5) / 2**32, exact in f64.
    exact = (torch.tensor(wanted, dtype=torch.float64) + 0.5) * 2.0**-32
    assert torch.equal(uniforms, exact.to(torch.float32))


@kernel(8)
def to_uniform(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0), dtype=torch.float32)
    for t in hl.tile(x.size(0)):
        out[t] = uniform32(x[t])
    return out


def test_uniform_at_its_ends() -> None:
    """The smallest is 2**-33, far from denormal; the largest rounds to 1."""
    x = torch.tensor([0, 1, 2, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, M32 - 200, M32])
    result = to_uniform(x.to(torch.uint32))
    exact = (x.to(torch.float64) + 0.5) * 2.0**-32
    assert torch.equal(result, exact.to(torch.float32))
    assert result[0] == 2.0**-33
    assert result[-1] == 1.0


@kernel(32)
def gumbel_noise(u: torch.Tensor) -> torch.Tensor:
    """``-log(-log(1 - u))`` as vLLM computes it in f32: a series near 0."""
    out = torch.empty_like(u)
    for t in hl.tile(u.size(0)):
        v = u[t]
        p = 1.0 / 7.0 + v * (1.0 / 8.0)
        p = 1.0 / 6.0 + v * p
        p = 1.0 / 5.0 + v * p
        p = 1.0 / 4.0 + v * p
        p = 1.0 / 3.0 + v * p
        p = 1.0 / 2.0 + v * p
        p = 1.0 + v * p
        direct = torch.log(torch.clamp(1.0 - v, min=5.960464477539063e-08))
        out[t] = -torch.log(-torch.where(v < 0.25, -v * p, direct))
    return out


def test_gumbel_noise() -> None:
    """Over the whole range of uniform numbers; the smallest decide the sample."""
    u = torch.cat(
        [2.0 ** torch.arange(-33.0, 0.0, 0.25), torch.linspace(0.01, 0.999, 400)]
    )
    exact = -torch.log(-torch.log1p(-u.double()))
    assert (gumbel_noise(u).double() - exact).abs().max() < 2e-5 * exact.abs().max()
    assert torch.isfinite(gumbel_noise(torch.ones(32))).all()


# --- refused ------------------------------------------------------------------------------


@kernel(8)
def total(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0), dtype=torch.int64)
    for t in hl.tile(x.size(0)):
        out[t] = torch.sum(x[t, :], dim=-1)
    return out


@kernel(8)
def halved(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0), dtype=torch.float32)
    for t in hl.tile(x.size(0)):
        out[t] = x[t] * 0.5
    return out


@kernel(8)
def divided(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        out[t] = x[t] // 3
    return out


@pytest.mark.parametrize(
    ("fn", "shape", "message"),
    [
        (total, (16, 8), "no lowering for unsigned integers"),
        (halved, (16,), "an implicit conversion"),
        (divided, (16,), "no lowering for unsigned integers"),
    ],
    ids=["sum", "float_scalar", "division"],
)
def test_other_unsigned_operations_are_refused(
    fn: helion.Kernel, shape: tuple[int, ...], message: str
) -> None:
    with pytest.raises(UnsupportedOperationError, match=message):
        generate_mlir(fn, [torch.ones(shape, dtype=torch.uint32)])


@kernel(8)
def gather_rows(idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty(idx.size(0), dtype=w.dtype)
    for t in hl.tile(idx.size(0)):
        out[t] = w[idx[t]]
    return out


def test_unsigned_positions_are_refused() -> None:
    with pytest.raises(UnsupportedOperationError, match="signed integers"):
        generate_mlir(gather_rows, [torch.ones(16, dtype=torch.uint32), torch.ones(40)])
