"""``helion_mlir_utils`` prefix sums and products over rows."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import helion
from helion.runtime.ref_mode import RefMode
from helion_mlir_utils import cumprod
from helion_mlir_utils import cumsum
from helion_mlir_utils import scan as scans
from helion_mlir_utils import supports_scan
import pytest
import torch

if TYPE_CHECKING:
    from collections.abc import Callable


def _exclusive(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((torch.zeros_like(x[..., :1]), x[..., :-1].cumsum(-1)), dim=-1)


# The helper's scan and torch's, of ``(x, mask)``.
_SCANS: dict[str, tuple[Callable[..., torch.Tensor], Callable[..., torch.Tensor]]] = {
    "sum": (lambda x, m: cumsum(x), lambda x, m: x.cumsum(-1)),
    "reverse": (
        lambda x, m: cumsum(x, reverse=True),
        lambda x, m: x.flip(-1).cumsum(-1).flip(-1),
    ),
    "exclusive": (
        lambda x, m: cumsum(x, exclusive=True),
        lambda x, m: _exclusive(x),
    ),
    "masked": (cumsum, lambda x, m: (x * m).cumsum(-1)),
    "product": (lambda x, m: cumprod(x), lambda x, m: x.cumprod(-1)),
}


@pytest.mark.parametrize("n", [1, 7, 48, 65])
@pytest.mark.parametrize("kind", list(_SCANS))
def test_scans_to_f64(kind: str, n: int) -> None:
    """One element, less than a vector, whole vectors, and a ragged end; rounded
    once, so within half a unit in the last place of the f64 scan."""
    scan, reference = _SCANS[kind]
    torch.manual_seed(0)
    x = torch.rand(3, n) * 1.5
    mask = torch.rand(3, n) > 0.5
    exact = reference(x.double(), mask)
    out = scan(x, mask)
    assert out.dtype == torch.float32
    assert ((out.double() - exact).abs() <= 1.0001 * 2.0**-24 * exact.abs()).all()


@pytest.mark.parametrize("kind", list(_SCANS))
def test_scans_spread_special_values_as_torch(kind: str) -> None:
    """Elements before an infinity or a NaN stay finite; a masked-out infinity is
    NaN, as ``inf * 0``."""
    scan, reference = _SCANS[kind]
    x = torch.ones(2, 48)
    x[0, 5] = math.inf
    x[0, 20] = -math.inf
    x[1, 33] = math.nan
    mask = torch.ones(2, 48, dtype=torch.bool)
    mask[0, 5] = False
    torch.testing.assert_close(scan(x, mask), reference(x, mask), equal_nan=True)


@pytest.mark.parametrize("view", ["transposed", "strided"])
def test_scans_of_views_that_are_not_contiguous(view: str) -> None:
    torch.manual_seed(0)
    base, flags = torch.rand(38, 38), torch.rand(38, 38) > 0.5
    x, mask = ((t.T if view == "transposed" else t[::2, 1::2]) for t in (base, flags))
    assert not x.is_contiguous()
    assert not mask.is_contiguous()
    kept = base.clone()
    exact = x.double()
    for out, expected in (
        (cumsum(x), exact.cumsum(-1)),
        (cumsum(x, mask), (exact * mask).cumsum(-1)),
        (cumsum(x.contiguous(), mask), (exact * mask).cumsum(-1)),
        (cumsum(x, exclusive=True), _exclusive(exact)),
    ):
        torch.testing.assert_close(out.double(), expected, rtol=1e-7, atol=1e-12)
    assert torch.equal(base, kept)


def test_scan_of_a_bf16_batch_accumulates_in_f64() -> None:
    torch.manual_seed(0)
    x = torch.rand(2, 2, 48).to(torch.bfloat16)
    exact = x.double().cumsum(-1)
    out = cumsum(x)
    assert out.dtype == torch.bfloat16
    assert ((out.double() - exact).abs() <= 2.0**-8 * exact).all()


@pytest.mark.parametrize("kind", list(_SCANS))
def test_scans_without_snippets(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Helion's reference mode runs the plain form of the snippets, with which its own
    code generation takes the kernels too."""
    torch.manual_seed(0)
    x = torch.rand(3, 43) * 1.5
    mask = torch.rand(3, 43) > 0.5
    scan, _ = _SCANS[kind]
    expected = scan(x, mask)
    calls = []

    def plain(kernel: helion.Kernel) -> Callable[..., torch.Tensor]:
        config = helion.Config(block_sizes=[1])

        def call(*args: object) -> torch.Tensor:
            calls.append(
                helion.kernel(kernel.fn, config=config)
                .bind(args)
                .to_triton_code(config)
            )
            return helion.kernel(kernel.fn, config=config, ref_mode=RefMode.EAGER)(
                *args
            )

        return call

    for name in ("_scan_kernel", "_exclusive_sum_kernel"):
        monkeypatch.setattr(scans, name, plain(getattr(scans, name)))
    torch.testing.assert_close(scan(x, mask), expected)
    assert len(calls) == 1


def test_scans_reject_bad_operands() -> None:
    assert not supports_scan(torch.ones(4, 8), 0)
    assert not supports_scan(torch.ones(2, 4, 8), 1)
    assert not supports_scan(torch.ones(4, 8, dtype=torch.float64), 1)
    with pytest.raises(ValueError, match="boolean"):
        cumsum(torch.ones(4, 8), torch.ones(4, 8))
    with pytest.raises(ValueError, match="either"):
        cumsum(torch.ones(4, 8), reverse=True, exclusive=True)
