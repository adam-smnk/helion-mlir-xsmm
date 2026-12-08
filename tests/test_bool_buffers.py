"""A mask with two consumers in a loop (a router's top-k steps: the mask of the
free experts selects the candidates and filters the hits, the mask of the pick
selects its logit and marks it taken) is kept in a local i1 buffer. Regression:
every access to such a buffer became one scalar load or store per element;
it is stored as bytes now and its accesses stay vectors."""

from __future__ import annotations

import re

import helion
import helion.language as hl
import pytest
import torch

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir


def top_k(
    logits: torch.Tensor, tw: torch.Tensor, tid: torch.Tensor, pos: torch.Tensor
) -> None:
    n_tok, n_exp = logits.shape
    n_exp = hl.specialize(n_exp)
    k = hl.specialize(tw.size(1))
    for tt in hl.tile(n_tok):
        row = logits[tt, :].to(torch.float32)
        idx = pos[None, :]
        key = torch.where(row != row, float("inf"), row)
        first = torch.amax(key, dim=1)
        taken = hl.zeros([tt, n_exp], dtype=torch.float32)
        norm = hl.zeros([tt], dtype=torch.float32)
        for j in hl.grid(k):
            free = taken == 0.0
            x = torch.where(free, key, float("-inf"))
            top = torch.amax(x, dim=1, keepdim=True)
            hit = (x == top) & free
            at = torch.amin(torch.where(hit, idx, n_exp), dim=1)
            pick = idx == at[:, None]
            v = torch.sum(torch.where(pick, row, 0.0), dim=1)
            tid[tt, j] = at
            w = torch.exp(v - first)
            norm = norm + w
            tw[tt, j] = w
            taken = torch.where(pick, 1.0, taken)
        for j2 in hl.grid(k):
            tw[tt, j2] = tw[tt, j2] / norm


def _case() -> tuple[object, tuple]:
    kernel = helion.kernel(
        top_k, backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[1])
    )
    torch.manual_seed(0)
    tokens, experts, k = 2048, 512, 10
    logits = torch.randn(tokens, experts).to(torch.bfloat16)
    tw = torch.empty(tokens, k)
    tid = torch.empty(tokens, k, dtype=torch.int32)
    pos = torch.arange(experts, dtype=torch.int32)
    return kernel, (logits, tw, tid, pos)


@pytest.mark.slow
@pytest.mark.isolated
def test_masks_stay_vectors_in_memory() -> None:
    kernel, args = _case()
    lowered = lower_opt_with_amx(
        generate_mlir(kernel, args),
        "top_k",
        lambda stage, _: "legalize_for_llvm" in stage,
        amx=False,
    )
    assert lowered is not None
    before, after = lowered[0], str(lowered[1])
    # Both masks reach the stage in one i1 buffer, each written whole and read
    # in 32 pieces.
    assert len(re.findall(r"memref\.alloca\(\)[^\n]*memref<512xi1>", before)) == 1
    assert before.count("vector<512xi1>, memref<512xi1>") == 2
    assert before.count("memref<512xi1>, vector<16xi1>") == 64
    assert not re.search(r"memref<[0-9x]*xi1>", after)
    assert len(re.findall(r"memref\.alloca\(\)[^\n]*memref<512xi8>", after)) == 1
    assert after.count("vector<512xi8>, memref<512xi8>") == 2
    assert after.count("memref<512xi8>, vector<16xi8>") == 64
    assert not re.search(r"memref\.(load|store)[^\n]*memref<512xi8>", after)


@pytest.mark.slow
@pytest.mark.isolated
def test_top_k_matches_torch() -> None:
    kernel, (logits, tw, tid, pos) = _case()
    kernel(logits, tw, tid, pos)
    # Ties (bf16 logits have many) go to the lowest expert id.
    values, ids = torch.sort(logits.double(), dim=1, descending=True, stable=True)
    values, ids = values[:, : tw.size(1)], ids[:, : tw.size(1)]
    assert torch.equal(tid.long(), ids)
    weights = torch.softmax(values, dim=1)
    assert ((tw.double() - weights).abs().max() / weights.abs().max()).item() < 1e-6
