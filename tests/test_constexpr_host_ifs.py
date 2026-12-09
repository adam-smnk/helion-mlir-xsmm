"""Top-level ``if``s around device code whose test is a compile-time value.

Helion types only the branch a literal test (an ``hl.constexpr``) takes, and
accepts grids in the branch it leaves untyped: the kernel then has no such
grid, and the host code keeps the taken branch's statements in place of the
``if``, metadata-only, so calls run natively. Grids in a typed branch are
Helion's ``NestedGridLoop`` error, with a literal test or a runtime one.
"""

from __future__ import annotations

import ast

import helion
from helion import exc
import helion.language as hl
import pytest
import torch

import helion_mlir_backend
from helion_mlir_backend._compiler import native
from helion_mlir_backend._compiler.mlir.host_code import build_host_function

needs_native = pytest.mark.skipif(
    native.module() is None, reason="the native extension could not be built"
)


def _cfg() -> helion.Config:
    return helion.Config(block_sizes=[])


@helion.kernel(backend="mlir", config=_cfg())
def two_phase(x: torch.Tensor, out: torch.Tensor, second: hl.constexpr) -> torch.Tensor:
    for i in hl.grid(x.size(0)):
        out[i] = x[i] * 2.0
    if second:  # (else phase 1's store is the result)
        hl.barrier()
        for i in hl.grid(x.size(0)):
            out[i] = out[i] + x[i]
    return out


@helion.kernel(backend="mlir", config=_cfg())
def phase_unless(
    x: torch.Tensor, out: torch.Tensor, skip: hl.constexpr
) -> torch.Tensor:
    for i in hl.grid(x.size(0)):
        out[i] = x[i] * 3.0
    if not skip:
        hl.barrier()
        for i in hl.grid(x.size(0)):
            out[i] = out[i] * x[i]
        res = out
    else:
        res = out
    return res


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg())
def runtime_if(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    n = x.size(0)
    for i in hl.grid(n):
        out[i] = x[i] * 2.0
    if n > 4:
        hl.barrier()
        for i in hl.grid(n):
            out[i] = out[i] + x[i]
    return out


def _run(kernel: helion.Kernel, args: tuple[object, ...]) -> object:
    return kernel.bind(args)._run


@needs_native
def test_constexpr_if_around_a_phase_runs_natively() -> None:
    """Regression: a top-level ``if <constexpr>:`` around a barrier and a
    grid (AI-bench's paged attention, its phase 2) kept every call on the
    Python run: the host code held the ``if`` and its grid."""
    flag = hl.constexpr(False)
    x = torch.randn(37)
    assert torch.equal(two_phase(x, torch.empty(37), flag), x * 2.0)
    run = _run(two_phase, (x, torch.empty(37), flag))
    assert type(run).__name__ == "KernelRun"
    before = run.native_calls
    for _ in range(3):
        x = torch.randn(37)
        out = two_phase(x, torch.empty(37), flag)
        assert torch.equal(out, x * 2.0)
        assert torch.equal(out, run.general(x, torch.empty(37), flag))
    assert run.native_calls == before + 3


@needs_native
def test_negated_constexpr_with_else_runs_natively() -> None:
    """``if not <constexpr>:`` with an ``else`` whose host statement names
    the result: the else branch's host code, natively, bit for bit."""
    flag = hl.constexpr(True)
    x = torch.randn(20)
    phase_unless(x, torch.empty(20), flag)
    run = _run(phase_unless, (x, torch.empty(20), flag))
    before = run.native_calls
    for _ in range(2):
        x = torch.randn(20)
        out = phase_unless(x, torch.empty(20), flag)
        assert torch.equal(out, x * 3.0)
        assert torch.equal(out, run.general(x, torch.empty(20), flag))
    assert run.native_calls == before + 2


def test_host_code_is_metadata_only() -> None:
    x = torch.randn(8)
    bound = two_phase.bind((x, torch.empty(8), hl.constexpr(False)))
    host = build_host_function(bound.host_function, lambda _: 1)
    assert host._helion_mlir_metadata_only, host._helion_mlir_host_refusal


@pytest.mark.parametrize(
    ("kernel", "args"),
    [
        pytest.param(
            two_phase, lambda x: (x, torch.empty(9), hl.constexpr(True)), id="constexpr"
        ),
        pytest.param(runtime_if, lambda x: (x, torch.empty(9)), id="runtime"),
    ],
)
def test_grid_in_a_typed_branch_is_helions_error(kernel, args) -> None:
    """A grid in the branch Helion types, for a literal test or a runtime
    one, stays Helion's error: nothing is folded for it."""
    with pytest.raises(exc.NestedGridLoop):
        kernel(*args(torch.randn(9)))


def _if(test: str, typed: object, body: str) -> ast.If:
    node = ast.parse(f"if {test}:\n    {body}").body[0]
    assert isinstance(node, ast.If)
    if typed is not None:
        from helion._compiler.type_info import LiteralType
        from helion._compiler.variable_origin import ArgumentOrigin

        node.test._type_info = LiteralType(ArgumentOrigin("flag"), typed)  # type: ignore[attr-defined]
    return node


@pytest.mark.parametrize(
    ("test", "typed", "body"),
    [
        pytest.param("n > 4", None, "for i in range(n): pass", id="runtime-test"),
        pytest.param("flag", True, "y = x", id="no-device-code"),
    ],
)
def test_other_ifs_are_kept(test: str, typed: object, body: str) -> None:
    """Only ifs with a literal test around device code are folded: a
    runtime test, or a literal one around host code only, stays an ``if``
    (checked by the metadata-only rules as before)."""
    from helion_mlir_backend._compiler.mlir.host_code import _fold_fixed_ifs

    node = _if(test, typed, body)
    assert _fold_fixed_ifs([node]) == [node]


@pytest.mark.parametrize("value", [True, False])
def test_literal_if_around_device_code_is_folded(value: bool) -> None:
    from helion_mlir_backend._compiler.mlir.host_code import _fold_fixed_ifs

    node = _if("flag", value, "for i in range(n): pass")
    node.orelse = [ast.parse("y = x").body[0]]
    assert _fold_fixed_ifs([node]) == (node.body if value else node.orelse)


@needs_native
def test_explain_names_no_host_refusal() -> None:
    x = torch.randn(5)
    flag = hl.constexpr(False)
    two_phase(x, torch.empty(5), flag)
    reason = str(helion_mlir_backend.explain(two_phase, x, torch.empty(5), flag))
    assert "host code" not in reason
