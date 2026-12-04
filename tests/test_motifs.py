"""Kernels as people write them, against torch in f64.

Each is a motif of a model, a loss or an update: the comment or docstring says where
its form is from. Sizes are next to the ends of tiles and vectors: a partial last tile,
whole tiles with the same lowering where sizes are known at run time only, and for matrix
products 16, 17 and 33 rows, next to AMX's registers of 16."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import helion.language as hl
import pytest
import torch
from torch import Tensor
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Callable

F32_ERROR = 2e-6
BF16_ERROR = 2e-2
"""Of results rounded to bf16, some of them from operands that were rounded as well."""


def _kernel(*blocks: int, static: bool = False) -> Callable[..., helion.Kernel]:
    return helion.kernel(
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )


def _check(got: object, expected: object, error: float = F32_ERROR) -> None:
    """The error of each output relative to its largest element."""
    got, expected = ((x,) if isinstance(x, Tensor) else x for x in (got, expected))
    for i, (g, e) in enumerate(zip(got, expected, strict=True)):
        assert g.shape == e.shape, i
        assert ((g.double() - e).abs().max() / e.abs().max()).item() <= error, i


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _random(*shape: int, dtype: torch.dtype = torch.float32) -> Tensor:
    return torch.randn(shape).to(dtype)


sizes = pytest.mark.parametrize(
    ("rows", "columns"), [(19, 100), (16, 96)], ids=["partial", "whole"]
)
"""Of tiles of 8 rows and 32 columns."""


@_kernel(8, 8, 32, 8, 32, 8, 32)
def losses(
    logits: Tensor, labels: Tensor, log_total: Tensor, probs: Tensor, target: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The vocabulary is in tiles but for the first loss, whose mean is taken here."""
    rows, columns = logits.shape
    flat = logits.view(-1)
    mean = torch.empty([1])
    of_probs = torch.empty([rows])
    of_logits = torch.empty([rows])
    divergence = torch.empty([rows])
    # Cross entropy; the label's logit is gathered as in Helion's cross_entropy.py.
    for g in hl.grid(1):
        total = hl.zeros([])
        for r in hl.tile(rows):
            top = torch.amax(logits[r, :], dim=1, keepdim=True)
            lse = top.squeeze(1) + torch.log(torch.exp(logits[r, :] - top).sum(1))
            total = total + (lse - flat[r.index * columns + labels[r]]).sum()
        mean[g] = total / rows
    # Entropy of probabilities.
    for r in hl.tile(rows):
        plogp = hl.zeros([r])
        for c in hl.tile(columns):
            plogp = plogp + (probs[r, c] * torch.log(probs[r, c])).sum(1)
        of_probs[r] = -plogp
    # The same from logits whose log-sum-exp another kernel computed, as in Helion's
    # grpo_loss.py: typical sampling, entropy bonuses.
    for r in hl.tile(rows):
        entropy = hl.zeros([r])
        for c in hl.tile(columns):
            log_p = logits[r, c] - log_total[r][:, None]
            entropy = entropy + (torch.exp(log_p) * log_p).sum(1)
        of_logits[r] = -entropy
    # KL divergence of log probabilities, as torch's kl_div with log_target.
    for r in hl.tile(rows):
        kl = hl.zeros([r])
        for c in hl.tile(columns):
            t = target[r, c]
            kl = kl + (torch.exp(t) * (t - logits[r, c])).sum(1)
        divergence[r] = kl
    return mean, of_probs, of_logits, divergence


@sizes
def test_losses(rows: int, columns: int) -> None:
    logits = _random(rows, columns)
    labels = torch.randint(0, columns, (rows,))
    probs = _random(rows, columns).softmax(1)
    target = _random(rows, columns).log_softmax(1)
    x, p, t = logits.double(), probs.double(), target.double()
    expected = (
        F.cross_entropy(x, labels)[None],
        -(p * p.log()).sum(1),
        -(x.softmax(1) * x.log_softmax(1)).sum(1),
        (t.exp() * (t - x)).sum(1),
    )
    log_total = x.logsumexp(1).float()
    _check(losses(logits, labels, log_total, probs, target), expected)


@_kernel(8, 32, 32, 32)
def layer_norm(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Each row in tiles, in three passes: mean, variance, output. Helion's layer_norm.py
    returns all three for its backward."""
    rows, columns = x.shape
    out = torch.empty_like(x)
    means, deviations = torch.empty([rows]), torch.empty([rows])
    for r in hl.tile(rows):
        total = hl.zeros([r])
        for c in hl.tile(columns):
            total = total + x[r, c].sum(1)
        mean = total / columns
        squares = hl.zeros([r])
        for c in hl.tile(columns):
            squares = squares + ((x[r, c] - mean[:, None]) ** 2).sum(1)
        scale = torch.rsqrt(squares / columns + 1e-5)
        for c in hl.tile(columns):
            out[r, c] = (x[r, c] - mean[:, None]) * scale[:, None]
        means[r] = mean
        deviations[r] = scale
    return out, means, deviations


@_kernel(8, 32, 8, 8, 8, 32)
def statistics(
    x: Tensor, row_means: Tensor, column_means: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The second pass of a normalization, with means that another kernel computed: of the
    rows as in layer norms, of the columns as in batch norms; sum and sum of squares of
    each row in one pass, as Helion's welford.py has them per chunk."""
    rows, columns = x.shape
    of_rows, of_columns = torch.empty([rows]), torch.empty([columns])
    sums, squares = torch.empty([rows]), torch.empty([rows])
    for r in hl.tile(rows):
        mean = row_means[r]
        of_row = hl.zeros([r])
        for c in hl.tile(columns):
            of_row = of_row + ((x[r, c] - mean[:, None]) ** 2).sum(1)
        of_rows[r] = of_row / columns
    for j in hl.tile(columns):
        of_column = hl.zeros([j])
        for i in hl.tile(rows):
            of_column = of_column + ((x[i, j] - column_means[j][None, :]) ** 2).sum(0)
        of_columns[j] = of_column / rows
    for r in hl.tile(rows):
        first = hl.zeros([r])
        second = hl.zeros([r])
        for c in hl.tile(columns):
            chunk = x[r, c]
            first = first + chunk.sum(1)
            second = second + (chunk * chunk).sum(1)
        sums[r] = first
        squares[r] = second
    return of_rows, of_columns, sums, squares


@sizes
def test_norms(rows: int, columns: int) -> None:
    x = _random(rows, columns) + 3
    exact = x.double()
    means, variances = exact.mean(1), exact.var(1, unbiased=False)
    normalized = F.layer_norm(exact, [columns])
    _check(layer_norm(x), (normalized, means, 1 / (variances + 1e-5).sqrt()))
    expected = (
        variances,
        exact.var(0, unbiased=False),
        exact.sum(1),
        exact.pow(2).sum(1),
    )
    got = statistics(x, means.float(), exact.mean(0).float())
    _check(got, expected)


@_kernel(8, 8, 8, 32)
def scores(x: Tensor, w: Tensor, weights: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Sums of an operation on a product."""
    rows, columns = x.shape
    sizes = torch.empty([rows])
    negative = torch.empty([rows])
    weighted = torch.empty([rows])
    # The size of a layer's contributions, or gradient times weight, to prune by.
    for r in hl.tile(rows):
        sizes[r] = torch.abs(x[r, :] * w[r, :]).sum(1)
    # Cross entropy with soft labels.
    for r in hl.tile(rows):
        negative[r] = (-(x[r, :] * w[r, :])).sum(1)
    # A weight per sample.
    for r in hl.tile(rows):
        total = hl.zeros([r])
        for c in hl.tile(columns):
            total = total + (x[r, c] * weights[r][:, None]).sum(1)
        weighted[r] = total
    return sizes, negative, weighted


@sizes
def test_scores(rows: int, columns: int) -> None:
    x = _random(rows, columns).softmax(1)
    w = _random(rows, columns).log_softmax(1)
    weights = torch.rand(rows) + 0.5
    product = x.double() * w.double()
    expected = (product.abs().sum(1), -product.sum(1), x.double().sum(1) * weights)
    _check(scores(x, w, weights), expected)


@_kernel(8, 8, 8, 8, 8)
def covariance_and_distances(
    x: Tensor, mean: Tensor, centres: Tensor
) -> tuple[Tensor, Tensor]:
    rows, columns = x.shape
    covariance = torch.empty([columns, columns])
    distances = torch.empty([rows, centres.size(0)])
    # As torch.cov but for its factor, with the samples in tiles.
    for i, j in hl.tile([columns, columns]):
        products = hl.zeros([i, j])
        for s in hl.tile(rows):
            left = x[s, i] - mean[i][None, :]
            right = x[s, j] - mean[j][None, :]
            products = products + left.T @ right
        covariance[i, j] = products
    # Nearest centres: k-means, the codebook of a vector quantization.
    for r in hl.tile(rows):
        for g in hl.grid(centres.size(0)):
            total = hl.zeros([r])
            for c in hl.tile(columns):
                total = total + ((x[r, c] - centres[g, c][None, :]) ** 2).sum(1)
            distances[r, g] = total
    return covariance, distances


def test_covariance_and_distances() -> None:
    x, centres = _random(19, 20) + 2, _random(4, 20)
    exact = x.double()
    centred = exact - exact.mean(0)
    expected = centred.T @ centred, torch.cdist(exact, centres.double()) ** 2
    _check(covariance_and_distances(x, exact.mean(0).float(), centres), expected)


def gate_and_up(x: Tensor, gate: Tensor, up: Tensor) -> tuple[Tensor, Tensor]:
    """Two projections of one input, as of a gated MLP (SwiGLU)."""
    first = torch.empty([x.size(0), gate.size(1)])
    second = torch.empty([x.size(0), gate.size(1)])
    for i, j in hl.tile([x.size(0), gate.size(1)]):
        left = hl.zeros([i, j])
        right = hl.zeros([i, j])
        for k in hl.tile(x.size(1)):
            left = left + x[i, k] @ gate[k, j]
        for k in hl.tile(x.size(1)):
            right = right + x[i, k] @ up[k, j]
        first[i, j] = left
        second[i, j] = right
    return first, second


def qkv(
    x: Tensor, query: Tensor, key: Tensor, value: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """The three projections of an attention, in one K loop."""
    rows, columns = x.size(0), query.size(1)
    queries = torch.empty([rows, columns])
    keys = torch.empty([rows, columns])
    values = torch.empty([rows, columns])
    for i, j in hl.tile([rows, columns]):
        q = hl.zeros([i, j])
        k = hl.zeros([i, j])
        v = hl.zeros([i, j])
        for step in hl.tile(x.size(1)):
            q = q + x[i, step] @ query[step, j]
            k = k + x[i, step] @ key[step, j]
            v = v + x[i, step] @ value[step, j]
        queries[i, j] = q
        keys[i, j] = k
        values[i, j] = v
    return queries, keys, values


def linear(x: Tensor, weight: Tensor) -> Tensor:
    """The weight is [outputs, inputs], as in torch's linear layers."""
    out = torch.empty([x.size(0), weight.size(0)])
    for i, j in hl.tile([x.size(0), weight.size(0)]):
        total = hl.zeros([i, j])
        for k in hl.tile(x.size(1)):
            total = total + x[i, k] @ weight[j, k].T
        out[i, j] = total
    return out


def linear_with_bias(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """The weight transposed beforehand, the inputs whole."""
    out = torch.empty([x.size(0), weight.size(1)])
    for i, j in hl.tile([x.size(0), weight.size(1)]):
        out[i, j] = bias[j] + x[i, :] @ weight[:, j]
    return out


def matmul(a: Tensor, b: Tensor) -> Tensor:
    out = torch.empty([a.size(0), b.size(1)])
    for i, j in hl.tile([a.size(0), b.size(1)]):
        total = hl.zeros([i, j])
        for k in hl.tile(a.size(1)):
            total = total + a[i, k] @ b[k, j]
        out[i, j] = total
    return out


def add_matmul(c: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """``c += a @ b``, as torch's addmm_: a residual, a low-rank update."""
    for i, j in hl.tile([a.size(0), b.size(1)]):
        total = c[i, j]
        for k in hl.tile(a.size(1)):
            total = total + a[i, k] @ b[k, j]
        c[i, j] = total
    return c


def attention_scores(q: Tensor, k: Tensor) -> Tensor:
    """Of one head, with few features."""
    out = torch.empty([q.size(0), k.size(0)])
    for i, j in hl.tile([q.size(0), k.size(0)]):
        out[i, j] = (q[i, :] @ k[j, :].T).to(torch.float32)
    return out


def _both(x: Tensor, gate: Tensor, up: Tensor) -> tuple[Tensor, Tensor]:
    return x @ gate, x @ up


# The kernel; block sizes; type; rows, columns and K; the operands: x [rows, K],
# w [K, columns], t [columns, K], and in f32 b [columns] and c [rows, columns]; what they
# give; the bound of the error. One dim is partial per kernel: each multiplies the code.
_PRODUCTS = {
    "gate_and_up": (
        (gate_and_up, [16, 16, 32, 32], torch.bfloat16, (33, 48, 64), "xww"),
        (_both, F32_ERROR),
    ),
    "gate_and_up_f32": (
        (gate_and_up, [16, 16, 32, 32], torch.float32, (33, 48, 64), "xww"),
        (_both, F32_ERROR),
    ),
    "qkv": (
        (qkv, [32, 32, 32], torch.bfloat16, (32, 64, 64), "xwww"),
        (lambda x, q, k, v: (x @ q, x @ k, x @ v), F32_ERROR),
    ),
    "linear": (
        (linear, [32, 16, 32], torch.bfloat16, (33, 48, 64), "xt"),
        (lambda x, weight: x @ weight.T, F32_ERROR),
    ),
    "linear_with_bias": (
        (linear_with_bias, [32, 32], torch.bfloat16, (17, 64, 64), "xwb"),
        (lambda x, weight, bias: x @ weight + bias, BF16_ERROR),
    ),
    "matmul_17_rows": (
        (matmul, [32, 32, 32], torch.bfloat16, (17, 32, 64), "xw"),
        (torch.matmul, F32_ERROR),
    ),
    "matmul_16_rows": (
        (matmul, [32, 32, 64], torch.bfloat16, (16, 33, 64), "xw"),
        (torch.matmul, F32_ERROR),
    ),
    "add_matmul": (
        (add_matmul, [32, 32, 32], torch.bfloat16, (33, 32, 64), "cxw"),
        (torch.addmm, F32_ERROR),
    ),
    "attention_scores": (
        (attention_scores, [32, 16], torch.bfloat16, (32, 48, 32), "xt"),
        (lambda q, k: q @ k.T, BF16_ERROR),
    ),
}


@pytest.mark.isolated
@pytest.mark.parametrize("name", _PRODUCTS)
def test_matrix_products(name: str) -> None:
    """Each in a kernel of its own. Sums over tiles of K are in f32, a product of the
    whole K is rounded to its operands' type."""
    (function, blocks, dtype, (rows, columns, k), operands), (reference, error) = (
        _PRODUCTS[name]
    )
    shapes = {"x": (rows, k), "w": (k, columns), "t": (columns, k)}
    in_f32 = {"b": (columns,), "c": (rows, columns)}
    args = [
        _random(*in_f32[o]) if o in in_f32 else _random(*shapes[o], dtype=dtype)
        for o in operands
    ]
    expected = reference(*(x.double() for x in args))
    _check(_kernel(*blocks, static=True)(function)(*args), expected, error)


def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Helion's attention.py."""
    heads, rows, dim = q.shape
    out = torch.empty_like(q)
    scale = dim**-0.5 * 1.44269504  # 1/log(2)
    for h, i in hl.tile([heads, rows]):
        top = hl.full([h, i], float("-inf"), dtype=torch.float32)
        total = hl.full([h, i], 1.0, dtype=torch.float32)
        result = hl.zeros([h, i, dim], dtype=torch.float32)
        for j in hl.tile(v.size(1)):
            score = torch.bmm(q[h, i, :], k[h, j, :].transpose(1, 2))
            new_top = torch.maximum(top, torch.amax(score, -1) * scale)
            p = torch.exp2(score * scale - new_top[:, :, None])
            rescale = torch.exp2(top - new_top)
            total = total * rescale + torch.sum(p, -1)
            result = result * rescale[:, :, None]
            result = torch.baddbmm(result, p.to(v.dtype), v[h, j, :])
            top = new_top
        # Its start of 1 above counts exp2(-inf) = 0 times.
        out[h, i, :] = (result / total[:, :, None]).to(out.dtype)
    return out


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("dtype", "rows", "keys", "dim", "blocks"),
    [
        (torch.bfloat16, 17, 49, 32, [1, 32, 32]),
        (torch.float32, 19, 35, 16, [1, 16, 16]),
    ],
    ids=["bf16", "f32"],
)
def test_attention(
    dtype: torch.dtype, rows: int, keys: int, dim: int, blocks: list[int]
) -> None:
    q = _random(2, rows, dim, dtype=dtype)
    k, v = (_random(2, keys, dim, dtype=dtype) for _ in range(2))
    expected = F.scaled_dot_product_attention(q.double(), k.double(), v.double())
    error = F32_ERROR if dtype == torch.float32 else BF16_ERROR
    _check(_kernel(*blocks, static=True)(attention)(q, k, v), expected, error)


@_kernel(8, 8, 8, static=True)
def pooled_embeddings(
    table: Tensor, index: Tensor, values: Tensor, offsets: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    bags, width = index.shape
    total = torch.empty([bags, table.size(1)])
    largest = torch.empty([bags, table.size(1)])
    jagged = torch.empty([bags])
    # torch's embedding_bag, by sum and by maximum.
    for g in hl.grid(bags):
        pooled = hl.zeros([table.size(1)])
        for t in hl.tile(width):
            pooled = pooled + table[index[g, t], :].sum(0)
        total[g, :] = pooled
    for g in hl.grid(bags):
        top = hl.full([table.size(1)], float("-inf"))
        for t in hl.tile(width):
            top = torch.maximum(top, torch.amax(table[index[g, t], :], dim=0))
        largest[g, :] = top
    # Rows of other lengths behind each other, as in Helion's jagged_sum.py.
    for g in hl.grid(bags):
        acc = hl.zeros([])
        begin, end = offsets[g], offsets[g + 1]
        for t in hl.tile(width):
            position = begin + t.index
            acc = acc + hl.load(values, [position], extra_mask=position < end).sum()
        jagged[g] = acc
    return total, largest, jagged


def test_pooled_embeddings() -> None:
    table = -_random(50, 16).abs()  # so that a lane that is 0 wins a maximum
    index = torch.randint(0, 50, (3, 19))
    offsets = torch.tensor([0, 19, 20, 33])
    values = _random(33)
    rows = values.double().tensor_split(offsets[1:-1])
    expected = (
        F.embedding_bag(index, table.double(), mode="sum"),
        F.embedding_bag(index, table.double(), mode="max"),
        torch.stack([row.sum() for row in rows]),
    )
    _check(pooled_embeddings(table, index, values, offsets), expected)


@_kernel(4, 4)
def scans(ids: Tensor, probs: Tensor) -> tuple[Tensor, Tensor]:
    """Along whole rows."""
    matches = torch.empty(ids.shape, dtype=torch.int64)
    kept = torch.empty(probs.shape, dtype=torch.bool)
    # Positions of the tokens that aren't padding; the matches of assisted decoding.
    for r in hl.tile(ids.size(0)):
        matches[r, :] = torch.cumsum(ids[r, :] != 1, dim=1)
    # Top-p sampling: the tokens, by falling probability, before which p isn't reached.
    for r in hl.tile(probs.size(0)):
        p = probs[r, :]
        kept[r, :] = torch.cumsum(p, dim=1) - p < 0.9
    return matches, kept


@pytest.mark.parametrize("rows", [5, 4], ids=["partial", "whole"])
def test_scans(rows: int) -> None:
    ids = torch.randint(0, 4, (rows, 100))
    # Multiples of 1/1024: the sums are exact.
    probs = torch.randint(0, 20, (rows, 100)).sort(descending=True).values / 1024
    matches, kept = scans(ids, probs)
    assert torch.equal(matches, (ids != 1).cumsum(1))
    assert torch.equal(kept, probs.cumsum(1) - probs < 0.9)


@_kernel(8, 8)
def greedy_tokens(logits: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    rows = logits.size(0)
    token = torch.empty([rows], dtype=torch.int64)
    best = torch.empty([rows], dtype=logits.dtype)
    best_token = torch.empty([rows], dtype=torch.int64)
    for r in hl.tile(rows):
        token[r] = torch.argmax(logits[r, :], dim=1)
    for r in hl.tile(rows):
        value, index = torch.max(logits[r, :], dim=1)
        best[r] = value
        best_token[r] = index
    return token, best, best_token


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["f32", "bf16"])
def test_greedy_tokens(dtype: torch.dtype) -> None:
    """A row whose computation went wrong has a NaN, which torch takes for the largest."""
    logits = torch.stack([torch.randperm(100) for _ in range(19)]).to(dtype)
    logits[1, 5] = float("nan")
    token, best, best_token = greedy_tokens(logits)
    expected, index = logits.max(dim=1)
    assert torch.equal(token, logits.argmax(1))
    assert torch.equal(best_token, index)
    torch.testing.assert_close(best, expected, rtol=0, atol=0, equal_nan=True)


@_kernel(16, 16, 8, 16, 8, static=True)
def updates(
    param: Tensor,
    momentum: Tensor,
    grad: Tensor,
    current: Tensor,
    previous: Tensor,
    query: Tensor,
    cos: Tensor,
    sin: Tensor,
    cache: Tensor,
    key: Tensor,
    state: Tensor,
    newest: Tensor,
) -> None:
    """Everything is updated in place."""
    # SGD with momentum.
    for t in hl.tile(param.size(0)):
        new = momentum[t] * 0.9 + grad[t]
        momentum[t] = new
        param[t] = param[t] - new * 0.1
    # A moving average, its last value kept next to it.
    for t in hl.tile(current.size(0)):
        old = current[t]
        current[t] = old * 0.9 + grad[t]
        previous[t] = old
    # Rotary embedding, of the two halves of each query.
    for t in hl.tile(query.size(0)):
        half = cos.size(1)
        a, b = query[t, :half], query[t, half:]
        query[t, :half] = a * cos[t, :] - b * sin[t, :]
        query[t, half:] = b * cos[t, :] + a * sin[t, :]
    # A step's key written to its row of the cache.
    for t in hl.tile(key.size(0)):
        cache[3, t] = key[t]
    # The state of a convolution over time (Mamba): its columns move on by one.
    for t in hl.tile(state.size(0)):
        last = state.size(1) - 1
        moved = state[t, 1:]
        state[t, :last] = moved
        state[t, last] = newest[t]


def test_updates() -> None:
    param, momentum, grad, current, previous = (_random(100) for _ in range(5))
    query, cos, sin = _random(19, 16), _random(19, 8), _random(19, 8)
    cache, key, state, newest = (
        _random(8, 100),
        _random(100),
        _random(19, 4),
        _random(19),
    )
    args = (param, momentum, grad, current, previous, query)
    args += (cos, sin, cache, key, state, newest)
    old = [x.double() for x in args]
    updates(*args)
    a, b = old[5].chunk(2, dim=1)
    new = old[1] * 0.9 + old[2]
    _check((momentum, param), (new, old[0] - new * 0.1))
    _check((current, previous), (old[3] * 0.9 + old[2], old[3]))
    _check(query, torch.cat([a * old[6] - b * old[7], b * old[6] + a * old[7]], dim=1))
    written = old[8].clone()
    written[3] = old[9]
    assert torch.equal(cache.double(), written)
    moved = torch.cat([old[10][:, 1:], old[11][:, None]], dim=1)
    assert torch.equal(state.double(), moved)


def row_softmax(x: Tensor) -> Tensor:
    out = torch.empty_like(x)
    for r in hl.tile(x.size(0)):
        out[r, :] = torch.softmax(x[r, :].to(torch.float32), dim=1).to(x.dtype)
    return out


def row_maximum(x: Tensor) -> Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for r in hl.tile(x.size(0)):
        out[r] = torch.amax(x[r, :], dim=1)
    return out


def row_scale(x: Tensor) -> Tensor:
    """Of a dynamic quantization."""
    out = torch.empty([x.size(0)], dtype=x.dtype)
    for r in hl.tile(x.size(0)):
        out[r] = torch.amax(torch.abs(x[r, :]), dim=1)
    return out


@pytest.mark.parametrize("name", ["row_softmax", "row_maximum", "row_scale"])
def test_bf16_rows(name: str) -> None:
    """Rows of 257, the patches of a vision transformer and its class token."""
    x = _random(19, 257, dtype=torch.bfloat16)
    exact = x.double()
    expected = {
        "row_softmax": exact.softmax(1),
        "row_maximum": exact.amax(1),
        "row_scale": exact.abs().amax(1),
    }[name]
    _check(_kernel(4, static=True)(globals()[name])(x), expected, BF16_ERROR)


@_kernel(4, 4, 4, 4, 4)
def inexact_rows(
    x: Tensor, y: Tensor, labels: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Whole rows, in their own type: the norms are Helion's layer_norm.py and rms_norm.py
    without the casts to f32."""
    rows, columns = x.shape
    flat = x.view(-1)
    normalized, root, probs = (torch.empty_like(x) for _ in range(3))
    similarity = torch.empty([rows], dtype=x.dtype)
    loss = torch.empty([1])
    for r in hl.tile(rows):
        a = x[r, :]
        centred = a - a.mean(1, keepdim=True)
        variance = (centred * centred).mean(1, keepdim=True)
        normalized[r, :] = centred * torch.rsqrt(variance + 1e-5)
    for r in hl.tile(rows):
        b = x[r, :]
        root[r, :] = b * torch.rsqrt((b * b).mean(1, keepdim=True) + 1e-5)
    for r in hl.tile(rows):
        probs[r, :] = torch.softmax(x[r, :], dim=1)
    # Cosine similarity of embeddings.
    for r in hl.tile(rows):
        c, d = x[r, :], y[r, :]
        lengths = torch.sqrt((c * c).sum(1)) * torch.sqrt((d * d).sum(1))
        similarity[r] = (c * d).sum(1) / lengths
    for g in hl.grid(1):
        total = hl.zeros([])
        for t in hl.tile(rows):
            top = torch.amax(x[t, :], dim=1, keepdim=True)
            lse = top.squeeze(1) + torch.log(torch.exp(x[t, :] - top).sum(1))
            total = total + (lse - flat[t.index * columns + labels[t]]).sum()
        loss[g] = total / rows
    return normalized, root, probs, similarity, loss


@pytest.mark.parametrize("data", [torch.rand, torch.randn], ids=["uniform", "normal"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "f16"])
def test_inexact_rows(dtype: torch.dtype, data: Callable[..., Tensor]) -> None:
    """Many elements whose sums aren't exact: each output is about as good as torch's, in
    the same type and from f64."""

    def reference(x: Tensor, y: Tensor, labels: Tensor) -> tuple[Tensor, ...]:
        return (
            F.layer_norm(x, x.shape[1:]),
            F.rms_norm(x, x.shape[1:], eps=1e-5),
            x.softmax(1),
            F.cosine_similarity(x, y),
            F.cross_entropy(x, labels)[None],
        )

    for columns in (100, 1000, 4097):
        x, y = data(9, columns).to(dtype), data(9, columns).to(dtype)
        labels = torch.randint(0, columns, (9,))
        exact = reference(x.double(), y.double(), labels)
        got, in_torch = inexact_rows(x, y, labels), reference(x, y, labels)
        for i, (g, t, e) in enumerate(zip(got, in_torch, exact, strict=True)):
            error, as_torch = (
                ((v.double() - e).abs().max() / e.abs().max()).item() for v in (g, t)
            )
            unit = torch.finfo(dtype).eps / 2
            assert error <= 3 * max(as_torch, unit), (columns, i, error, as_torch)


@_kernel(16, 16, static=True)
def wide_tiles(x: Tensor, y: Tensor, samples: Tensor) -> tuple[Tensor, Tensor]:
    similarity = torch.empty([x.size(0)])
    means = torch.empty([samples.size(1)])
    # Cosine similarity of embeddings of a large model.
    for r in hl.tile(x.size(0)):
        a, b = x[r, :], y[r, :]
        lengths = torch.sqrt((a * a).sum(1)) * torch.sqrt((b * b).sum(1))
        similarity[r] = (a * b).sum(1) / lengths
    # The mean of each feature.
    for c in hl.tile(samples.size(1)):
        means[c] = samples[:, c].sum(0) / samples.size(0)
    return similarity, means


@pytest.mark.isolated
def test_wide_tiles() -> None:
    """A whole tile has 16 times 4096 elements, more than 32768, and the last is partial."""
    x, y, samples = _random(19, 4096), _random(19, 4096), _random(4096, 24) + 1
    exact = x.double(), y.double()
    expected = F.cosine_similarity(*exact), samples.double().mean(0)
    # One running sum of 4096 elements per feature: less exact than torch's pairwise one.
    _check(wide_tiles(x, y, samples), expected, 1e-5)
