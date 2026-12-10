"""Kernels with runtime sizes (a token count) on the native call paths.

- A ``static_shapes=False`` kernel whose runtime sizes are plain symbols runs as a
  native ``KernelRun``: each call binds the symbols from its arguments, checks
  the arguments that share one, allocates fresh tensors of the call's sizes. Any
  other call takes the Python run, with its results and errors unchanged.
- ``prepared_call`` takes views and a result shape with one -1 for such kernels,
  and refuses (``None``) a kernel whose trace assumes more of the sizes than its
  plan checks: sizes fixed to numbers, and sizes of two tensor parameters assumed
  equal (``torch._check`` in the device code), which each prepared call checks.
- A first call that can't be planned (strides, an empty dim) leaves later calls
  to plan: one bound kernel serves every size.
- A runtime scalar that is a runtime size gets its value from the call's sizes.
"""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

import helion_mlir_backend
from helion_mlir_backend._compiler import native
from helion_mlir_backend._compiler.mlir import driver
from helion_mlir_backend._compiler.size_variants import assumed_sizes


def _cfg(*block_sizes: int) -> helion.Config:
    return helion.Config(block_sizes=list(block_sizes))


needs_native = pytest.mark.skipif(
    native.module() is None, reason="the native extension could not be built"
)


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def scale_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] * w[tn][None, :]
    return out


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def add_same_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    torch._check(y.size(0) == m)  # one symbol for both
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] + y[tm, tn]
    return out


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def gated(halves: torch.Tensor, out: torch.Tensor) -> None:
    rows, _, cols = halves.shape
    cols = hl.specialize(cols)
    hl.specialize(halves.size(1))
    for r, c in hl.tile([rows, cols]):
        out[r, c] = halves[r, 0, c] * halves[r, 1, c]


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def plain_dynamic(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm, tn in hl.tile(x.size()):
        out[tm, tn] = x[tm, tn] + 1.0
    return out


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def branch_on_rows(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    scale = 2.0 if m > 2 else 3.0  # a branch on a runtime size: a guard
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] * scale
    return out


def _run(kernel: helion.Kernel, args: tuple[object, ...]) -> object:
    return kernel.bind(args)._run


# -- the native run of runtime sizes -----------------------------------------


@needs_native
def test_runtime_rows_run_natively() -> None:
    w = torch.randn(32)
    for m in (2, 3, 7, 64, 3, 100):
        x = torch.randn(m, 32)
        assert torch.equal(scale_rows(x, w), x * w)
    run = _run(scale_rows, (x, w))
    assert type(run).__name__ == "KernelRun" and run.planned
    assert run.native_calls >= 5
    assert run.refusals == (0, 0, 0, 0, 0, 0, 0)


@needs_native
def test_native_result_matches_python_run_bit_for_bit() -> None:
    w = torch.randn(32)
    x = torch.randn(9, 32)
    scale_rows(x, w)
    run = _run(scale_rows, (x, w))
    for m in (5, 17):
        x = torch.randn(m, 32)
        assert torch.equal(run(x, w), run.general(x, w))


@needs_native
def test_host_check_of_tied_sizes_runs_natively() -> None:
    """A host ``torch._check`` that equates two parameter sizes: a native run
    that checks it per call; a call that breaks it takes the Python run, whose
    check raises."""
    x, y = torch.randn(6, 32), torch.randn(6, 32)
    assert torch.equal(add_same_rows(x, y), x + y)
    run = _run(add_same_rows, (x, y))
    assert type(run).__name__ == "KernelRun" and run.planned
    for m in (3, 9):
        x, y = torch.randn(m, 32), torch.randn(m, 32)
        assert torch.equal(run(x, y), x + y)
    assert run.native_calls == 2
    with pytest.raises(RuntimeError):
        run(torch.randn(6, 32), torch.randn(7, 32))
    # The tie's second side: ``m``, from ``x``.
    assert run.native_calls == 2 and run.last_refusal == (3, 0)
    assert run.check(torch.randn(6, 32), torch.randn(7, 32)) == (3, 0)
    with pytest.raises(Exception):  # noqa: B017 - the check's own error
        add_same_rows(torch.randn(6, 32), torch.randn(7, 32))


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def write_rows(rows: torch.Tensor, out: torch.Tensor, shift: hl.constexpr) -> None:
    """The host code of AI-bench's vLLM KV write (``vllm_attn._kv_write_qkv``):
    the token count of one tensor, ``hl.specialize`` locals, a ``hl.constexpr``
    argument and the tie checked on another tensor's size."""
    tokens = rows.size(0)
    cols = hl.specialize(rows.size(1))
    hl.specialize(out.size(1))
    torch._check(out.size(0) == tokens)
    for tm, tn in hl.tile([tokens, cols]):
        out[tm, tn] = rows[tm, tn] + shift


@needs_native
def test_host_tie_through_a_local_with_a_constexpr_runs_natively() -> None:
    for m in (5, 3, 9):
        rows, out = torch.randn(m, 32), torch.empty(m, 32)
        write_rows(rows, out, hl.constexpr(2.0))
        assert torch.equal(out, rows + 2.0)
    run = _run(write_rows, (rows, out, hl.constexpr(2.0)))
    assert type(run).__name__ == "KernelRun" and run.planned
    assert run.native_calls == 2
    rows, out = torch.randn(4, 32), torch.empty(6, 32)
    # The tie's second side: ``tokens``, from ``rows``.
    assert run.check(rows, out, hl.constexpr(2.0)) == (3, 0)
    with pytest.raises(RuntimeError):
        run(rows, out, hl.constexpr(2.0))
    assert run.native_calls == 2 and run.last_refusal == (3, 0)


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def add_at_least_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    torch._check(y.size(0) >= m)  # no equality: not checked natively
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] + y[tm, tn]
    return out


@needs_native
def test_host_check_beyond_an_equality_keeps_python_run() -> None:
    x, y = torch.randn(6, 32), torch.randn(8, 32)
    assert torch.equal(add_at_least_rows(x, y), x + y[:6])
    assert type(_run(add_at_least_rows, (x, y))).__name__ != "KernelRun"
    assert "torch._check" in str(helion_mlir_backend.explain(add_at_least_rows, x, y))


@pytest.mark.parametrize(
    ("source", "expr", "expected"),
    [
        ("m, n = x.shape", "m", ("x", 0)),
        ("m, n = x.size()", "n", ("x", 1)),
        ("m = x.size(1)", "m", ("x", 1)),
        ("m = x.shape[0]", "m", ("x", 0)),
        ("", "y.size(0)", ("y", 0)),
        ("", "y.shape[1]", ("y", 1)),
        ("m = x.size(0)\nx = y", "m", ("x", 0)),  # the argument's, read before
        ("m = x.size(0)\nm = y.size(0)", "m", None),  # assigned twice
        ("x = y\nm = x.size(0)", "m", None),  # a rebound parameter
        ("x = y", "x.size(0)", None),
        ("m = x.size(0) + 1", "m", None),
        ("m = x.size(-1)", "m", None),
        ("m = z.size(0)", "m", None),  # no parameter
    ],
)
def test_host_check_sizes_resolve_to_parameters(source, expr, expected) -> None:
    """What a host ``torch._check`` side is, for the native run's ties: a size
    of an argument as passed, else ``None`` (the check keeps the Python run)."""
    import ast

    from helion_mlir_backend._compiler.mlir.host_code import _MetadataOnly

    function = ast.parse(
        "def f(x, y):\n    pass\n"
        + "".join(f"    {line}\n" for line in source.splitlines())
    ).body[0]
    checker = _MetadataOnly(function.args, {"torch": torch})
    for stmt in function.body:
        if isinstance(stmt, ast.Assign):
            checker._note_sizes(stmt.targets, stmt.value)
    assert checker._param_size(ast.parse(expr, mode="eval").body) == expected


@needs_native
def test_empty_rows_after_a_plan() -> None:
    w = torch.randn(32)
    scale_rows(torch.randn(4, 32), w)
    x = torch.randn(0, 32)
    out = scale_rows(x, w)
    assert out.shape == (0, 32)


@needs_native
def test_strided_runtime_rows_take_python_run() -> None:
    w = torch.randn(32)
    scale_rows(torch.randn(4, 32), w)
    base = torch.randn(10, 64)
    x = base[:, :32]  # not contiguous
    assert torch.equal(scale_rows(x, w), x * w)


def _new_scale_rows() -> helion.Kernel:
    """A fresh ``scale_rows`` (no first call yet)."""

    @helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
    def scale_rows_fresh(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        n = hl.specialize(n)
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            out[tm, tn] = x[tm, tn] * w[tn][None, :]
        return out

    return scale_rows_fresh


@needs_native
@pytest.mark.parametrize(
    "first",
    [
        pytest.param(lambda: torch.randn(6, 32)[::2], id="strided"),
        pytest.param(lambda: torch.randn(32, 1).t(), id="one-row-size1-stride"),
        pytest.param(lambda: torch.randn(0, 32), id="zero-rows"),
    ],
)
def test_first_call_does_not_fix_general_path(first) -> None:
    """A first call that can't be planned (strided rows, a size-1 dim with
    another stride, no rows) leaves later calls of other sizes native: one
    bound kernel serves every size. Regression: such a first call took every
    later call to the Python run."""
    k = _new_scale_rows()
    w = torch.randn(32)
    x0 = first()
    assert torch.equal(k(x0, w), x0 * w)
    for m in (2, 5, 9):
        x = torch.randn(m, 32)
        assert torch.equal(k(x, w), x * w)
    run = _run(k, (x, w))
    assert run.planned and run.native_calls >= 2, (run.planned, run.native_calls)


@needs_native
def test_many_empty_first_calls_leave_planning_open() -> None:
    """Calls without rows can't be planned, but say nothing of later calls:
    however many come first, the next call with rows plans, and until then
    the reason names the empty tensor. Regression: each took one of a fixed
    number of retries, after which the kernel never planned and its reason
    blamed the result tensor."""
    k = _new_scale_rows()
    w = torch.randn(32)
    for _ in range(12):
        x0 = torch.randn(0, 32)
        assert k(x0, w).shape == (0, 32)
    assert "an empty tensor" in str(helion_mlir_backend.explain(k, x0, w))
    for m in (2, 5, 9):
        x = torch.randn(m, 32)
        assert torch.equal(k(x, w), x * w)
    run = _run(k, (x, w))
    assert run.planned and run.native_calls >= 2, (run.planned, run.native_calls)


@needs_native
def test_fully_dynamic_kernel_runs_natively() -> None:
    for shape in ((3, 5), (7, 40), (2, 2)):
        x = torch.randn(*shape)
        assert torch.equal(plain_dynamic(x), x + 1.0)
    assert _run(plain_dynamic, (x,)).native_calls >= 2


def test_computed_sizes_have_no_dynamic_native_call() -> None:
    """A runtime size computed from a symbol (``n // 2``) keeps the Python run's
    checks: no symbol table."""
    import sympy

    class Arg:
        def __init__(self, name: str, shape: tuple[int, ...]) -> None:
            self.name, self.shape, self.role = name, shape, "in"

    class Entry:
        args = (Arg("x", (-1, 4)), Arg("y", (-1,)))
        scalar_exprs: tuple = ()
        scalar_indices: tuple = ()

    n = sympy.Symbol("n", integer=True, positive=True)
    assert driver._runtime_size_symbols(
        Entry(), {"x": [n, sympy.Integer(4)], "y": [n]}
    ) == [
        [0, -1],
        [0],
    ]
    assert (
        driver._runtime_size_symbols(
            Entry(), {"x": [n, sympy.Integer(4)], "y": [n // 2]}
        )
        is None
    )
    # A runtime scalar that is a runtime size: its symbol; any other: none.
    Entry.args = (Arg("x", (-1, 4)), Arg("s", ()))
    Entry.args[1].role, Entry.args[1].dtype = "scalar", torch.int64
    Entry.scalar_exprs = ((n, "s"),)
    assert driver._runtime_size_symbols(
        Entry(), {"x": [n, sympy.Integer(4)], "s": []}
    ) == [
        [0, -1],
        [0],
    ]
    Entry.scalar_exprs = ((sympy.Symbol("k"), "s"),)
    assert (
        driver._runtime_size_symbols(Entry(), {"x": [n, sympy.Integer(4)], "s": []})
        is None
    )
    Entry.scalar_exprs, Entry.scalar_indices = ((n, "s"),), ("an index check",)
    assert (
        driver._runtime_size_symbols(Entry(), {"x": [n, sympy.Integer(4)], "s": []})
        is None
    )


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def half_columns(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m, n // 2], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n // 2]):
        out[tm, tn] = x[tm, tn] * 2.0
    return out


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def scale_by(x: torch.Tensor, s: float) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] * s
    return out


@needs_native
def test_no_native_reason_names_the_cause() -> None:
    """The reason a kernel with runtime sizes gets no native run names its
    cause: a computed size, or a runtime scalar that is no size. Regression:
    both gave one three-way message."""
    x = torch.randn(6, 32)
    assert torch.equal(half_columns(x), x[:, :16] * 2.0)
    assert torch.equal(scale_by(x, 1.5), x * 1.5)
    computed = str(helion_mlir_backend.explain(half_columns, x))
    scalar = str(helion_mlir_backend.explain(scale_by, x, 1.5))
    assert (
        "a size computed from symbols" in computed and "runtime scalar" not in computed
    )
    assert "runtime scalar" in scalar and "computed from symbols" not in scalar


# -- prepared calls ------------------------------------------------------------


@needs_native
def test_prepared_call_with_runtime_rows() -> None:
    w = torch.randn(32)
    x = torch.randn(4, 32)
    scale_rows(x, w)
    bound = scale_rows.bind((x, w))
    call = helion_mlir_backend.prepared_call(bound, (x, w), [0], lambda v: "fallback")
    assert call is not None
    for m in (1, 2, 9, 200):
        x = torch.randn(m, 32)
        out = call(x)
        assert not isinstance(out, str) and torch.equal(out, x * w)
    assert call(torch.randn(5, 16)) == "fallback"
    assert call(torch.randn(5, 32).to(torch.float64)) == "fallback"


@needs_native
def test_prepared_call_view_and_result_shape_with_open_dim() -> None:
    x = torch.randn(4, 32)
    halves = x.unflatten(-1, (2, -1))
    out = torch.empty(4, 16)
    gated(halves, out)  # the first call records the plan
    bound = gated.bind((halves, out))
    call = helion_mlir_backend.prepared_call(
        bound, (halves, out), [0, 1], lambda *v: "fallback", views=[(-1, 32), None]
    )
    assert call is not None
    for m in (1, 3, 33):
        x, out = torch.randn(m, 32), torch.empty(m, 16)
        assert call(x, out) is None
        torch.testing.assert_close(out, x[:, :16] * x[:, 16:], rtol=0, atol=0)
    assert call(torch.randn(3, 30), torch.empty(3, 16)) == "fallback"
    # The view's count must fit the static dims (2 x 16).
    assert call(torch.randn(3, 33), torch.empty(3, 16)) == "fallback"


@needs_native
def test_prepared_result_shape_with_open_dim() -> None:
    w = torch.randn(32)
    x = torch.randn(4, 32)
    scale_rows(x, w)
    bound = scale_rows.bind((x, w))
    call = helion_mlir_backend.prepared_call(
        bound, (x, w), [0], lambda v: "fallback", result_shape=(1, -1, 32)
    )
    for m in (1, 6):
        x = torch.randn(m, 32)
        out = call(x)
        assert out.shape == (1, m, 32) and torch.equal(out[0], x * w)


@needs_native
def test_prepared_call_refused_when_trace_assumes_sizes() -> None:
    x = torch.randn(5, 32)
    torch.testing.assert_close(branch_on_rows(x), x * 2.0)
    bound = branch_on_rows.bind((x,))
    assert helion_mlir_backend.prepared_call(bound, (x,), [0], lambda v: None) is None
    # The kernel itself still turns to a variant for the other branch.
    x = torch.randn(2, 32)
    torch.testing.assert_close(branch_on_rows(x), x * 3.0)


@needs_native
def test_prepared_call_of_a_size_one_variant_takes_only_one_row() -> None:
    """A first call of one row may fix that size: the plan then checks it."""
    w = torch.randn(32)

    @helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
    def rows_from_one(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        n = hl.specialize(n)
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            out[tm, tn] = x[tm, tn] * w[tn][None, :]
        return out

    x = torch.randn(1, 32)
    rows_from_one(x, w)  # the first call records the plan
    bound = rows_from_one.bind((x, w))
    call = helion_mlir_backend.prepared_call(bound, (x, w), [0], lambda v: "fallback")
    assert call is not None
    assert torch.equal(call(x), x * w)
    for m in (2, 5):
        xm = torch.randn(m, 32)
        out = call(xm)
        # The fallback, or the right values (not only the shape).
        assert out == "fallback" or torch.equal(out, xm * w)


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def add_tied_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        torch._check(y.size(0) == m)  # in the device code: host code stays metadata
        out[tm, tn] = x[tm, tn] + y[tm, tn]
    return out


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def rows_like(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """``like`` is no entry argument: its plan takes its first call's shape."""
    m, n = x.shape
    n = hl.specialize(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        torch._check(like.size(0) == m)
        out[tm, tn] = x[tm, tn] * 2.0
    return out


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def gated_tied(halves: torch.Tensor, out: torch.Tensor) -> None:
    rows, _, cols = halves.shape
    cols = hl.specialize(cols)
    hl.specialize(halves.size(1))
    hl.specialize(out.size(1))
    for r, c in hl.tile([rows, cols]):
        torch._check(out.size(0) == rows)
        out[r, c] = halves[r, 0, c] * halves[r, 1, c]


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def rows_twice(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        torch._check(like.size(0) == 2 * m)  # computed from a size: not checked
        out[tm, tn] = x[tm, tn] * 2.0
    return out


@needs_native
def test_prepared_call_checks_tied_sizes() -> None:
    """Sizes the trace assumes equal: the prepared call runs natively while they
    are, and takes the fallback when they aren't; the kernel itself then
    traces anew, as Helion does."""
    x, y = torch.randn(4, 32), torch.randn(4, 32)
    assert torch.equal(add_tied_rows(x, y), x + y)
    bound = add_tied_rows.bind((x, y))
    assert driver._size_ties(bound) in ([(0, 0, 1, 0)], [(1, 0, 0, 0)])
    call = helion_mlir_backend.prepared_call(
        bound, (x, y), [0, 1], lambda *v: "fallback"
    )
    assert call is not None
    before = call.native_calls
    for m in (1, 3, 33):
        x, y = torch.randn(m, 32), torch.randn(m, 32)
        out = call(x, y)
        assert not isinstance(out, str) and torch.equal(out, x + y)
    assert call.native_calls == before + 3
    assert call(torch.randn(5, 32), torch.randn(6, 32)) == "fallback"
    assert call(torch.randn(6, 32), torch.randn(5, 32)) == "fallback"
    assert call.native_calls == before + 3
    with pytest.raises(Exception):  # noqa: B017 - the trace's own error
        add_tied_rows(torch.randn(5, 32), torch.randn(6, 32))


@needs_native
def test_prepared_call_checks_ties_the_plan_does_not() -> None:
    """A tied parameter that is no entry argument keeps its first call's shape in
    the plan, while the other one takes any size: only the prepared call's own
    check refuses the mismatch."""
    x, like = torch.randn(4, 32), torch.randn(4, 3)
    assert torch.equal(rows_like(x, like), x * 2.0)
    bound = rows_like.bind((x, like))
    call = helion_mlir_backend.prepared_call(
        bound, (x, like), [0], lambda v: "fallback"
    )
    assert call is not None
    x = torch.randn(4, 32)
    assert torch.equal(call(x), x * 2.0)
    assert call(torch.randn(7, 32)) == "fallback"


@needs_native
def test_prepared_call_checks_ties_of_views() -> None:
    """A viewed parameter's tied size is its view's (from the count)."""
    x = torch.randn(4, 32)
    out = torch.empty(4, 16)
    gated_tied(x.unflatten(-1, (2, -1)), out)
    bound = gated_tied.bind((x.unflatten(-1, (2, -1)), out))
    call = helion_mlir_backend.prepared_call(
        bound,
        (x.unflatten(-1, (2, -1)), out),
        [0, 1],
        lambda *v: "fallback",
        views=[(-1, 32), None],
    )
    assert call is not None
    for m in (1, 9):
        x, out = torch.randn(m, 32), torch.empty(m, 16)
        assert call(x, out) is None
        assert torch.equal(out, x[:, :16] * x[:, 16:])
    assert call(torch.randn(3, 32), torch.empty(4, 16)) == "fallback"


@needs_native
def test_prepared_call_refused_for_computed_equality() -> None:
    """A size assumed equal to one computed from another is no tie: refused. A
    guard test: such traces were refused before ties were accepted too."""
    x, like = torch.randn(4, 32), torch.randn(8, 3)
    assert torch.equal(rows_twice(x, like), x * 2.0)
    bound = rows_twice.bind((x, like))
    assert helion_mlir_backend.prepared_call(bound, (x, like), [0], lambda v: 0) is None


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def add_row_of(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``b``'s dim 1 tied to ``x``'s rows."""
    m, n = x.shape
    n = hl.specialize(n)
    hl.specialize(b.size(0))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        torch._check(b.size(1) == m)
        out[tm, tn] = x[tm, tn] + b[0, tm][:, None]
    return out


def _prepared_add_row_of() -> object:
    x, b = torch.randn(4, 32), torch.randn(2, 4)
    assert torch.equal(add_row_of(x, b), x + b[0][:, None])
    bound = add_row_of.bind((x, b))
    call = helion_mlir_backend.prepared_call(
        bound, (x, b), [0, 1], lambda *v: "fallback"
    )
    assert call is not None
    x, b = torch.randn(5, 32), torch.randn(2, 5)
    assert torch.equal(call(x, b), x + b[0][:, None])
    return call


@needs_native
@pytest.mark.parametrize(
    "layout", [torch.strided, torch.jagged], ids=["strided", "jagged"]
)
def test_nested_tensor_in_a_tied_position_takes_fallback(layout) -> None:
    """A tensor whose sizes can't be read plainly (a nested one) in a tied
    position takes the fallback. Regression: reading its size for the tie
    raised (an irregular dim; a jagged tensor's size)."""
    call = _prepared_add_row_of()
    nested = torch.nested.nested_tensor([torch.randn(4), torch.randn(5)], layout=layout)
    assert call(torch.randn(4, 32), nested) == "fallback"


@needs_native
def test_fake_tensors_in_tied_positions_add_no_guards() -> None:
    """Fake tensors of symbolic sizes take the fallback and leave their shape
    environment as it was. Regression: reading their sizes for the ties added
    guards to the caller's ``ShapeEnv``."""
    from torch._dynamo.source import ConstantSource
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    call = _prepared_add_row_of()
    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)
    x = mode.from_tensor(
        torch.randn(5, 32), static_shapes=False, source=ConstantSource("x")
    )
    b = mode.from_tensor(
        torch.randn(2, 5), static_shapes=False, source=ConstantSource("b")
    )
    guards, replacements = len(env.guards), dict(env.replacements)
    assert call(x, b) == "fallback"
    assert len(env.guards) == guards and dict(env.replacements) == replacements


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def add_at_most_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        torch._check(m <= y.size(0))  # a check of the device code, no tie
        out[tm, tn] = x[tm, tn] + y[tm, tn]
    return out


@needs_native
def test_device_check_is_an_assumed_size() -> None:
    """A ``torch._check`` of the device code that ties no sizes is something the
    trace assumes: a call that breaks it doesn't run the compile (the kernel
    traces anew, where the check raises, as in Helion's reference mode), and
    no prepared call skips it. Regression: such calls ran the compile, and
    prepared calls ran them natively. Also guards the routing of device calls
    through Helion's ``retry_call`` that ``size_variants`` relies on: if it
    changes, such checks are silently dropped again."""
    x, y = torch.randn(4, 32), torch.randn(6, 32)
    assert torch.equal(add_at_most_rows(x, y), x + y[:4])
    bound = add_at_most_rows.bind((x, y))
    assert any("<=" in what for what, _, _ in assumed_sizes(bound).conditions())
    assert (
        helion_mlir_backend.prepared_call(bound, (x, y), [0, 1], lambda *v: 0) is None
    )
    x, y = torch.randn(6, 32), torch.randn(6, 32)
    assert torch.equal(add_at_most_rows(x, y), x + y)
    with pytest.raises(RuntimeError):
        add_at_most_rows(torch.randn(7, 32), torch.randn(3, 32))


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def add_at_most_rows_value(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        torch._check_value(m <= y.size(0))
        out[tm, tn] = x[tm, tn] + y[tm, tn]
    return out


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def add_at_most_rows_keyword(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        torch._check(cond=m <= y.size(0))
        out[tm, tn] = x[tm, tn] + y[tm, tn]
    return out


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def add_at_most_rows_with(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        torch._check_with(IndexError, m <= y.size(0), "rows")
        out[tm, tn] = x[tm, tn] + y[tm, tn]
    return out


@needs_native
@pytest.mark.parametrize(
    "kernel",
    [add_at_most_rows_value, add_at_most_rows_keyword, add_at_most_rows_with],
    ids=["check_value", "cond_keyword", "check_with"],
)
def test_device_checks_of_the_family_are_assumed_sizes(kernel) -> None:
    """The other checks of ``torch._check``'s family, and a condition passed
    as ``cond=``, count as well. Regression: only positional ``torch._check``
    was recorded, and these kernels got prepared calls."""
    x, y = torch.randn(4, 32), torch.randn(6, 32)
    assert torch.equal(kernel(x, y), x + y[:4])
    bound = kernel.bind((x, y))
    assert any("<=" in what for what, _, _ in assumed_sizes(bound).conditions())
    assert (
        helion_mlir_backend.prepared_call(bound, (x, y), [0, 1], lambda *v: 0) is None
    )
    with pytest.raises(Exception):  # noqa: B017 - the check's own error
        kernel(torch.randn(7, 32), torch.randn(3, 32))


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def double_rows_of(x: torch.Tensor, rows: int) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        torch._check(m == rows)  # a size tied to an int argument
        out[tm, tn] = x[tm, tn] * 2.0
    return out


@needs_native
def test_size_tied_to_an_int_argument_is_an_assumed_size() -> None:
    """A size tied to an int argument: a call that breaks the tie traces anew
    (and raises there), and no prepared call skips it. Regression: such calls
    ran the compile, natively from a prepared call."""
    x = torch.randn(4, 32)
    assert torch.equal(double_rows_of(x, 4), x * 2.0)
    bound = double_rows_of.bind((x, 4))
    assert helion_mlir_backend.prepared_call(bound, (x, 4), [0], lambda v: 0) is None
    x = torch.randn(6, 32)
    assert torch.equal(double_rows_of(x, 6), x * 2.0)
    with pytest.raises(RuntimeError):
        double_rows_of(torch.randn(5, 32), 4)


# -- a runtime size as a runtime scalar ---------------------------------------------


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(16))
def rows_per_worker(x: torch.Tensor, out: torch.Tensor) -> None:
    """Worker ``g`` takes its rows one by one: ``per`` is a loop bound of the
    device code, so the entry takes it as a runtime scalar (as top-k/top-p's
    kernel in AI-bench)."""
    workers, per, n = x.shape
    n = hl.specialize(n)
    for g in hl.grid(workers):
        for it in hl.tile(per, block_size=1):
            r = it.begin
            for c in hl.tile(n):
                out[g, r, c] = x[g, r, c] * 2.0


@needs_native
def test_size_scalar_runs_natively() -> None:
    shapes = ((2, 3), (1, 1), (4, 2), (3, 5), (2, 3))
    for workers, per in shapes:
        x = torch.randn(workers, per, 32)
        out = torch.empty_like(x)
        rows_per_worker(x, out)
        assert torch.equal(out, x * 2.0), (workers, per)
    roles = [arg.role for arg in _last_entry(rows_per_worker, (x, out)).args]
    assert "scalar" in roles
    assert _run(rows_per_worker, (x, out)).native_calls >= 3


def _last_entry(kernel: helion.Kernel, args: tuple[object, ...]) -> object:
    seen: list[object] = []
    original = driver.call_entry

    def spy(entry, values, sizes=None):
        seen.append(entry)
        return original(entry, values, sizes)

    driver.call_entry = spy
    try:
        native.set_native_call(False)
        kernel(*args)
    finally:
        native.set_native_call(True)
        driver.call_entry = original
    return seen[-1]
