"""Convolutions that keep their packed weights follow changes of the parameters."""

from __future__ import annotations

from helion_mlir_utils import conv_nd
from helion_mlir_utils import conv_transpose_nd
import pytest
import torch

from tests.weight_changes import WEIGHT_CHANGES
from tests.weight_changes import at_address
from tests.weight_changes import check_inference_mode
from tests.weight_changes import check_weight_change


@pytest.mark.parametrize("change", WEIGHT_CHANGES)
@pytest.mark.parametrize("transposed", [False, True])
def test_convolution_follows_weight_changes(transposed: bool, change: str) -> None:
    kind = torch.nn.ConvTranspose1d if transposed else torch.nn.Conv1d
    convolve = conv_transpose_nd if transposed else conv_nd
    check_weight_change(
        change,
        kind(32, 32, 3),
        torch.randn(1, 32, 34),
        lambda x, m, c: convolve(x, m.weight, m.bias, cache=c),
    )


@pytest.mark.parametrize("convolve", [conv_nd, conv_transpose_nd])
def test_convolution_follows_a_dropped_bias(convolve) -> None:
    """Another bias tensor at the address of the one that was packed."""
    x = torch.ones(1, 32, 34, dtype=torch.bfloat16)
    weight = torch.ones(32, 32, 3, dtype=torch.bfloat16)
    cache, address = None, 0
    for _ in range(10):
        bias = at_address(address, torch.empty(32, dtype=torch.bfloat16))
        out, cache = convolve(x, weight, bias, cache=cache)
        assert torch.equal(out, convolve(x, weight, bias)[0])
        address = bias.data_ptr()
        del bias


@pytest.mark.parametrize("transposed", [False, True])
def test_convolutions_and_inference_mode(transposed: bool) -> None:
    kind = torch.nn.ConvTranspose1d if transposed else torch.nn.Conv1d
    convolve = conv_transpose_nd if transposed else conv_nd
    check_inference_mode(
        lambda: kind(32, 32, 3),
        torch.randn(1, 32, 34),
        lambda x, m, c: convolve(x, m.weight, m.bias, cache=c),
    )
