"""Ways a layer's parameters change between two calls that reuse a packed weight."""

from __future__ import annotations

import warnings

import torch
from torch import nn


def _new(p: torch.Tensor) -> torch.Tensor:
    return torch.randn_like(p)


def _replace(layer: nn.Module) -> None:
    layer.weight = nn.Parameter(_new(layer.weight))
    layer.bias = nn.Parameter(_new(layer.bias))


def at_address(address: int, like: torch.Tensor) -> torch.Tensor:
    """A new tensor, at the freed ``address`` if the allocator gives it out again."""
    others = []
    for _ in range(200):
        new = _new(like)
        if new.data_ptr() == address:
            break
        others.append(new)
    return new


def _replace_twice(layer: nn.Module) -> None:
    """The second weight gets the address and the version of the packed one."""
    address = layer.weight.data_ptr()
    layer.weight = nn.Parameter(_new(layer.weight))
    layer.weight = nn.Parameter(at_address(address, layer.weight))


def _replace_data_twice(layer: nn.Module) -> None:
    address = layer.weight.data_ptr()
    layer.weight.data = _new(layer.weight)
    layer.weight.data = at_address(address, layer.weight)


def _copy(layer: nn.Module) -> None:
    for p in layer.parameters():
        p.copy_(_new(p))


def _load(layer: nn.Module, assign: bool) -> None:
    layer.load_state_dict(
        {k: _new(v) for k, v in layer.state_dict().items()}, assign=assign
    )


def _step(layer: nn.Module) -> None:
    for p in layer.parameters():
        p.grad = _new(p)
    torch.optim.SGD(layer.parameters(), lr=0.5).step()


WEIGHT_CHANGES = {
    "replace": _replace,
    "replace_twice": _replace_twice,
    "replace_data_twice": _replace_data_twice,
    "copy": _copy,
    "load": lambda layer: _load(layer, False),
    "load_assign": lambda layer: _load(layer, True),
    "optimizer": _step,
}


def check_weight_change(change: str, layer: nn.Module, x: torch.Tensor, run) -> None:
    """``run(x, layer, cache) -> (output, cache)`` follows ``change``, also when the
    allocator hands out the same addresses again; without one it keeps its cache."""
    cache = None
    with torch.no_grad():
        for _ in range(10):
            out, cache = run(x, layer, cache)
            torch.testing.assert_close(out, layer(x), atol=1e-3, rtol=1e-3)
            kept = cache
            _, cache = run(x, layer, cache)
            assert cache.key is kept.key
            WEIGHT_CHANGES[change](layer)


def check_inference_mode(make, x: torch.Tensor, run) -> None:
    """``run`` keeps the packed weights of ``make()`` in calls under inference mode,
    and packs those of a layer made or converted under it on every call."""

    def call(layer: nn.Module, cache: object) -> object:
        out, cache = run(x, layer, cache)
        torch.testing.assert_close(out, layer(x), atol=1e-3, rtol=1e-3)
        return cache

    layer = make()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*inference_mode")
        with torch.inference_mode():
            cache = call(layer, None)
            assert call(layer, cache).key is cache.key
            _copy(layer)
            cache = call(layer, cache)
        with torch.no_grad():
            assert call(layer, cache).key is cache.key

    def made() -> nn.Module:
        with torch.inference_mode():
            return make()

    def converted() -> nn.Module:
        layer = make().double()
        with torch.inference_mode():
            return layer.float()

    for untracked in (made, converted):
        layer, cache = untracked(), None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(3):
                with torch.inference_mode():
                    cache = call(layer, cache)
                    _copy(layer)
                with torch.no_grad():
                    cache = call(layer, cache)
        ours = [w for w in caught if "inference_mode" in str(w.message)]
        assert len(ours) == 1
