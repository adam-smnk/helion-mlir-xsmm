"""Regressions of contractions the CPU opt pipeline got wrong or rejected:
ops on the operands or on the product, fused into a contraction, that raising it to
``linalg.contract`` dropped (``split_contraction_operands``), and dot products of a 1x1
output tile vectorized to an invalid ``vector.contract`` (``vectorize_linalg``).
Also attention whose head dim is not a power of two, which Helion's
power-of-two factory padding broke (``test_slice_sizes.py``)."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch
import torch.nn.functional as F

from tests.harness import attention_kernel

import helion_mlir_backend  # noqa: F401


def _normalized_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.to(ref.dtype) - ref).abs().max() / ref.abs().max()).item()


def _check_attention(
    heads: int,
    seq: int,
    dim: int,
    dtype: torch.dtype,
    blocks: tuple[int, int],
    *,
    vnni: bool = False,
) -> None:
    torch.manual_seed(0)
    q, k, v = (torch.randn(heads, seq, dim).to(dtype) for _ in range(3))
    out = attention_kernel(*blocks)(
        q, k, v, hl.constexpr(dim**-0.5), hl.constexpr(vnni)
    )
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    tolerance = 1e-2 if dtype == torch.bfloat16 else 1e-5
    assert _normalized_error(out, ref) < tolerance


def test_attention_bf16_without_vnni() -> None:
    """The ``p.to(bf16)`` rounding fused into the P@V contraction was dropped
    when raised, leaving an f32 x bf16 contraction that failed to vectorize.
    AI-bench's 97 at B=1, H=2, S=64, D=32 with ``vnni=False``."""
    _check_attention(2, 64, 32, torch.bfloat16, (64, 64))


def test_attention_f32_sequence_length_1() -> None:
    """1x1 score tiles: the QK^T contraction folds to a dot product, which
    vectorized to a ``vector.contract`` of a ``vector<f32>`` accumulator.
    AI-bench's 97 at B=1, H=2, S=1, D=32 in f32 (blocks 1, 1)."""
    _check_attention(2, 1, 32, torch.float32, (1, 1))


def test_attention_bf16_vnni_head_dim_40() -> None:
    """The ``acc`` factory padded D=40 to 64, so ``q_tile.size(1) // 2`` in
    the VNNI reshape was 32: ``aten.view`` of a 64x40 tile to [64, 32, 2]
    failed. 97's VNNI kernel at heads=2, S=64, D=40 unpadded (blocks 64, 64)."""
    _check_attention(2, 64, 40, torch.bfloat16, (64, 64), vnni=True)


def test_attention_f32_head_dim_7() -> None:
    """``acc`` padded D=7 to 8, which failed to broadcast with the 7 wide
    P@V product in Helion's tracing. AI-bench's 97 at B=1, H=2, S=16, D=7
    in f32 (blocks 16, 16)."""
    _check_attention(2, 16, 7, torch.float32, (16, 16))


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[16, 16]))
def exp_bmm_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    h, m, k = a.shape
    n = b.size(2)
    hl.specialize(k)
    out = torch.empty([h, m, n], dtype=torch.float32, device=a.device)
    for g in hl.grid(h):
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            acc = acc + torch.einsum("mk,kn->mn", torch.exp(a[g, tm, :]), b[g, :, tn])
            out[g, tm, tn] = acc
    return out


def test_exp_fused_into_batched_contraction() -> None:
    """The exp fused into the contraction of 3-D slices was dropped when
    raised: the kernel silently computed ``a @ b``."""
    torch.manual_seed(0)
    a, b = torch.randn(2, 32, 16), torch.randn(2, 16, 32)
    torch.testing.assert_close(
        exp_bmm_kernel(a, b), torch.exp(a) @ b, atol=1e-4, rtol=1e-4
    )


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16, 16, 16])
)
def dot_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = hl.dot(x[tm, tk], y[tk, tn], acc=acc)
        out[tm, tn] = acc
    return out


def test_dot_of_a_1x1_output_tile() -> None:
    """A 1x16 by 16x1 product: one 1x1 output tile, folded to a dot product."""
    torch.manual_seed(0)
    x, y = torch.randn(1, 16), torch.randn(16, 1)
    torch.testing.assert_close(dot_kernel(x, y), x @ y, atol=1e-5, rtol=1e-5)


def _apply_op(p: torch.Tensor, op: str) -> torch.Tensor:
    if op == "neg":
        return -p
    if op == "abs":
        return p.abs()
    if op == "exp":
        return p.exp()
    if op == "neg_sqrt":
        return -(p.abs().sqrt())
    if op == "floor_neg":
        return (-p).floor()
    if op == "round":
        return p.to(torch.bfloat16).float()
    if op == "neg_round":
        return (-p).to(torch.bfloat16).float()
    if op == "round_neg":
        return -(p.to(torch.bfloat16).float())
    return p.int().float()


# One product and one op on it per kernel: elementwise fusion leaves a product of
# several uses alone.
def _rows(x: torch.Tensor, y: torch.Tensor, op: hl.constexpr) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        out[t] = _apply_op(x[t, :] * y[t, :], op).sum(1)
    return out


def _running(x: torch.Tensor, y: torch.Tensor, op: hl.constexpr) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for i in hl.grid(x.size(0)):
        acc = hl.zeros([], dtype=x.dtype)
        for t in hl.tile(x.size(1)):
            acc = acc + _apply_op(x[i, t] * y[i, t], op).sum()
        out[i] = acc
    return out


def _all_pairs(x: torch.Tensor, y: torch.Tensor, op: hl.constexpr) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(0)], dtype=x.dtype)
    for t, s in hl.tile([x.size(0), y.size(0)]):
        a, b = x[t, :], y[s, :]
        out[t, s] = _apply_op(a[:, None, :] * b[None, :, :], op).sum(-1)
    return out


def _all_pairs_of_ops(
    x: torch.Tensor, y: torch.Tensor, op: hl.constexpr
) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(0)], dtype=x.dtype)
    for t, s in hl.tile([x.size(0), y.size(0)]):
        a, b = x[t, :], y[s, :]
        out[t, s] = (a[:, None, :] * _apply_op(b, op)[None, :, :]).sum(-1)
    return out


_FORMS = {
    "rows": (_rows, [16], lambda x, y, op: _apply_op(x * y, op).sum(1)),
    "running": (_running, [16], lambda x, y, op: _apply_op(x * y, op).sum(1)),
    "all_pairs": (
        _all_pairs,
        [16, 16],
        lambda x, y, op: _apply_op(x[:, None] * y[None], op).sum(-1),
    ),
    "all_pairs_of_ops": (
        _all_pairs_of_ops,
        [16, 16],
        lambda x, y, op: (x[:, None] * _apply_op(y, op)[None]).sum(-1),
    ),
}


def _signed(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return (torch.randint(-12, 13, shape) / 8).to(dtype)


@pytest.mark.parametrize(
    "form,op,dtype,static",
    [
        *(("rows", op, "float32", True) for op in ("neg", "abs", "exp", "neg_sqrt")),
        ("rows", "floor_neg", "float32", True),
        ("rows", "neg", "float64", True),
        ("rows", "neg", "float32", False),
        ("rows", "exp", "float32", False),
        ("running", "neg", "float32", True),
        ("running", "abs", "float32", False),
        *(("all_pairs", op, "float32", True) for op in ("neg", "abs", "exp")),
        ("all_pairs", "neg", "float32", False),
        *(("all_pairs_of_ops", op, "float32", True) for op in ("neg", "abs", "exp")),
    ],
)
def test_sums_of_ops_of_products(form: str, op: str, dtype: str, static: bool) -> None:
    kernel, blocks, reference = _FORMS[form]
    if form == "all_pairs" and op == "exp":
        blocks = [4, 4]  # whole tiles: partial ones compile for long
    compiled = helion.kernel(
        kernel,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=blocks),
    )
    torch.manual_seed(0)
    x = _signed(20, 24, dtype=getattr(torch, dtype))
    y = _signed(20, 24, dtype=getattr(torch, dtype))
    out = compiled(x, y, op)
    assert _normalized_error(out, reference(x.double(), y.double(), op)) < 1e-6


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[32, 32])
)
def _negated_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.float32)
    for t, u in hl.tile([a.size(0), b.size(1)]):
        out[t, u] = -(a[t, :].float() @ b[:, u].float())
    return out


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16])
)
def _negated_column_products(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([b.size(1)], dtype=torch.float32)
    for u in hl.tile(b.size(1)):
        out[u] = (-(a[:, None].float() * b[:, u].float())).sum(0)
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_negated_contractions(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    a, b = _signed(40, 64, dtype=dtype), _signed(64, 70, dtype=dtype)
    x, y = a.double(), b.double()
    assert _normalized_error(_negated_gemm(a, b), -(x @ y)) < 1e-6
    out = _negated_column_products(a[0], b)
    assert _normalized_error(out, -(x[0] @ y)) < 1e-6


@pytest.mark.parametrize("op", ["round", "neg_round", "round_neg", "int"])
def test_products_are_rounded_before_their_sum(op: str) -> None:
    """All products are 3/8 of a bf16 step above a bf16 value."""
    torch.manual_seed(0)
    x, y = 1 + (8 * torch.randint(0, 100, (20, 24)) + 3) / 1024, torch.ones(20, 24)
    ref = _apply_op(x, op).sum(1)
    assert (x.sum(1) - ref.abs()).min() > 0.05
    kernel = helion.kernel(
        _rows,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[16]),
    )
    assert torch.equal(kernel(x, y, op), ref)


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16])
)
def _sums_of_integer_products(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        out[t] = (x[t, :] * y[t, :]).abs().sum(1, dtype=x.dtype)
    return out


def test_sums_of_absolute_integer_products() -> None:
    """Also of products that wrap."""
    torch.manual_seed(0)
    x = torch.randint(-(2**20), 2**20, (20, 24), dtype=torch.int32)
    y = torch.randint(-(2**20), 2**20, (20, 24), dtype=torch.int32)
    ref = (x * y).abs().sum(1).to(torch.int32)
    assert torch.equal(_sums_of_integer_products(x, y), ref)


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[4])
)
def _column_sums(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=x.dtype)
    for _ in hl.grid(1):
        acc = hl.zeros([x.size(1)], dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            acc = acc + (x[t, :] * c[None, :]).sum(0)
        out[:] = acc
    return out


@helion.kernel(
    backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[16])
)
def _scaled_row_sums(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        out[t] = (x[t, :] * c[t, None]).sum(1)
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [8, 10])
def test_sums_over_a_dim_of_one_operand(rows: int, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    x = torch.randint(-4, 5, (rows, 24)).to(dtype)
    c = torch.randint(-2, 3, (24,)).to(dtype)
    assert torch.equal(_column_sums(x, c), (x * c).sum(0))
    r = torch.randint(-2, 3, (rows,)).to(dtype)
    assert torch.equal(_scaled_row_sums(x, r), (x * r[:, None]).sum(1))


def _dot_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32)
    for t in hl.tile(x.size(0)):
        acc = hl.zeros([t])
        for k in hl.tile(x.size(1)):
            acc = acc + (x[t, k].float() * y[t, k].float()).sum(1)
        out[t] = acc
    return out


def _gemm_of_floats(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(1)], dtype=torch.float32)
    for tm, tn in hl.tile([x.size(0), y.size(1)]):
        acc = hl.zeros([tm, tn])
        for k in hl.tile(x.size(1)):
            acc = acc + x[tm, k].float() @ y[k, tn].float()
        out[tm, tn] = acc
    return out


def _integers(dtype: str, *shape: int) -> torch.Tensor:
    if dtype == "bool":
        return torch.randint(0, 2, shape).bool()
    if dtype == "uint8":
        return torch.randint(0, 256, shape, dtype=torch.uint8)
    return torch.randint(-100, 100, shape, dtype=getattr(torch, dtype))


@pytest.mark.parametrize("static", [True, False], ids=["static", "runtime"])
@pytest.mark.parametrize(
    "types",
    [
        ("int8", "int8"),
        ("int16", "int16"),
        ("int32", "int32"),
        ("int64", "int64"),
        ("bool", "bool"),
        ("int8", "int32"),
        ("bool", "int16"),
        ("uint8", "uint8"),
        ("uint8", "int8"),
        ("int32", "float32"),
    ],
    ids="_".join,
)
def test_products_of_integers_as_floats(types: tuple[str, str], static: bool) -> None:
    """The casts went into the contraction, and the dot products of integers with a float
    result failed to compile."""
    torch.manual_seed(0)
    x, y = _integers(types[0], 10, 37), _integers(types[1], 10, 37)
    dots = helion.kernel(
        _dot_rows,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[4, 8]),
    )
    assert torch.equal(dots(x, y), (x.float() * y.float()).sum(1))
    gemm = helion.kernel(
        _gemm_of_floats,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[4, 8, 16]),
    )
    assert torch.equal(gemm(x, y.T.contiguous()), x.float() @ y.T.float())
