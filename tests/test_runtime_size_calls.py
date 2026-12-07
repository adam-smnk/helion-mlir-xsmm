"""Kernels with runtime sizes (a token count) on the native call paths, dims marked
static, and grids of runtime extent with a single tile.

- A ``static_shapes=False`` kernel whose runtime sizes are plain symbols runs as a
  native ``KernelRun``: each call binds the symbols from its arguments, checks
  the arguments that share one, allocates fresh tensors of the call's sizes. Any
  other call takes the Python run, with its results and errors unchanged.
- ``prepared_call`` takes views and a result shape with one -1 for such kernels,
  and refuses (``None``) a kernel whose trace assumes more of the sizes than its
  plan checks.
- ``torch._dynamo.mark_static`` dims are static sizes of the compile.
- ``serial_single_iterations``: an ``omp.parallel`` over runtime bounds gets an
  ``if`` clause that runs a single iteration on the calling thread.
"""

from __future__ import annotations

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

import helion_mlir_backend
from helion_mlir_backend._compiler import native
from helion_mlir_backend._compiler.helion_transforms import serial_single_iterations
from helion_mlir_backend._compiler.mlir import driver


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
    assert run.refusals == (0, 0, 0, 0, 0, 0)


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
def test_host_check_of_sizes_keeps_python_run() -> None:
    """A ``torch._check`` in the host code is more than metadata: no native run,
    and the reason names the host code."""
    x, y = torch.randn(6, 32), torch.randn(6, 32)
    assert torch.equal(add_same_rows(x, y), x + y)
    assert "host code" in str(helion_mlir_backend.explain(add_same_rows, x, y))
    with pytest.raises(Exception):  # noqa: B017 - the check's own error
        add_same_rows(torch.randn(6, 32), torch.randn(7, 32))


@needs_native
def test_empty_rows_take_python_run() -> None:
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
    assert driver._runtime_size_symbols(Entry(), {"x": [n, sympy.Integer(4)], "y": [n]}) == [
        [0, -1],
        [0],
    ]
    assert driver._runtime_size_symbols(Entry(), {"x": [n, sympy.Integer(4)], "y": [n // 2]}) is None
    # A runtime scalar that is a runtime size: its symbol; any other: none.
    Entry.args = (Arg("x", (-1, 4)), Arg("s", ()))
    Entry.args[1].role, Entry.args[1].dtype = "scalar", torch.int64
    Entry.scalar_exprs = ((n, "s"),)
    assert driver._runtime_size_symbols(Entry(), {"x": [n, sympy.Integer(4)], "s": []}) == [
        [0, -1],
        [0],
    ]
    Entry.scalar_exprs = ((sympy.Symbol("k"), "s"),)
    assert driver._runtime_size_symbols(Entry(), {"x": [n, sympy.Integer(4)], "s": []}) is None
    Entry.scalar_exprs, Entry.scalar_indices = ((n, "s"),), ("an index check",)
    assert driver._runtime_size_symbols(Entry(), {"x": [n, sympy.Integer(4)], "s": []}) is None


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
        out = call(torch.randn(m, 32))
        assert isinstance(out, str) or out.shape == (m, 32)


# -- dims marked static --------------------------------------------------------


def _entry_shapes(kernel: helion.Kernel, args: tuple[object, ...]) -> list[tuple[int, ...]]:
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
    return [arg.shape for arg in seen[-1].args if arg.role != "scalar"]


def test_mark_static_makes_static_dims() -> None:
    @helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
    def plus_one(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tm, tn in hl.tile(x.size()):
            out[tm, tn] = x[tm, tn] + 1.0
        return out

    x = torch.randn(6, 48)
    torch._dynamo.mark_static(x, 1)
    assert _entry_shapes(plus_one, (x,))[0] == (-1, 48)
    # Another static size: its own compile, right.
    y = torch.randn(6, 40)
    torch._dynamo.mark_static(y, 1)
    assert torch.equal(plus_one(y), y + 1.0)
    # Unmarked: both dims runtime sizes.
    z = torch.randn(5, 24)
    assert _entry_shapes(plus_one, (z,))[0] == (-1, -1)


# -- serial_single_iterations ------------------------------------------------------


def _apply(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = serial_single_iterations()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parallel(bounds: str, clauses: str = "", extra: str = "", rank: int = 1) -> str:
    ivs = ", ".join(f"%i{d}" for d in range(rank))
    return f"""
func.func @f(%m: memref<?x8xf32>, %n: index) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %d = memref.dim %m, %c0 : memref<?x8xf32>
  omp.parallel {clauses} {{
    {extra}
    omp.wsloop {{
      omp.loop_nest ({ivs}) : index = {bounds} {{
        omp.yield
      }}
    }}
    omp.terminator
  }}
  return
}}"""


def test_runtime_bound_is_versioned() -> None:
    out = _apply(_parallel("(%c0) to (%d) step (%c1)"))
    assert "arith.cmpi sgt" in out and "scf.if" in out
    # The parallel version as it was, the serial one a scf.for over the bounds.
    then, other = out.split("} else {")
    assert out.count("omp.parallel") == 1 and "if(" not in out
    assert "omp.parallel" in then and "scf.for" in other and "omp." not in other


def test_two_dims_either_with_more_iterations() -> None:
    out = _apply(_parallel("(%c0, %c0) to (%d, %n) step (%c1, %c4)", rank=2))
    assert "scf.if" in out and "arith.ori" in out
    assert out.split("} else {")[1].count("scf.for") == 2


def test_static_bounds_left() -> None:
    out = _apply(_parallel("(%c0) to (%c8) step (%c1)"))
    assert "scf.if" not in out


def test_clauses_left() -> None:
    out = _apply(_parallel("(%c0) to (%d) step (%c1)", clauses="num_threads(%c4 : index)"))
    assert "scf.if" not in out


def test_region_with_other_ops_left() -> None:
    extra = "%x = arith.addi %c1, %c1 : index"
    out = _apply(_parallel("(%c0) to (%d) step (%c1)", extra=extra))
    assert "scf.if" not in out


def test_argument_bound_is_versioned() -> None:
    source = """
func.func @f(%n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  omp.parallel {
    omp.wsloop {
      omp.loop_nest (%i) : index = (%c0) to (%n) step (%c1) {
        omp.yield
      }
    }
    omp.terminator
  }
  return
}"""
    assert "scf.if" in _apply(source)


@pytest.mark.parametrize("m", [1, 3, 4, 5, 64])
def test_single_tile_grid_result(m: int) -> None:
    """One tile of rows (m <= 4) runs on the calling thread; more in parallel;
    both right."""
    w = torch.randn(32)
    x = torch.randn(m, 32)
    assert torch.equal(scale_rows(x, w), x * w)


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
