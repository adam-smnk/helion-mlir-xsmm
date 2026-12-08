"""``serial_single_iterations``: an ``omp.parallel`` over runtime bounds is
versioned; a single iteration runs a serial copy on the calling thread, whose small
buffers ``hoist_allocas`` takes to the function entry. Static bounds are left as
they are.
"""

from __future__ import annotations

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from helion_mlir_backend._compiler.helion_transforms import hoist_allocas
from helion_mlir_backend._compiler.helion_transforms import serial_single_iterations
from helion_mlir_backend._compiler.mlir_transforms.utils import static_bytes


def _cfg(*block_sizes: int) -> helion.Config:
    return helion.Config(block_sizes=list(block_sizes))


@helion.kernel(backend="mlir", static_shapes=False, config=_cfg(4, 16))
def scale_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    n = hl.specialize(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = x[tm, tn] * w[tn][None, :]
    return out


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
    out = _apply(
        _parallel("(%c0) to (%d) step (%c1)", clauses="num_threads(%c4 : index)")
    )
    assert "scf.if" not in out


def test_region_with_other_ops_left() -> None:
    extra = "%x = arith.addi %c1, %c1 : index"
    out = _apply(_parallel("(%c0) to (%d) step (%c1)", extra=extra))
    assert "scf.if" not in out


def test_reduction_wsloop_left() -> None:
    """A wsloop with a reduction (an operand) is not versioned."""
    source = """
omp.declare_reduction @add_f32 : f32 init {
^bb0(%arg: f32):
  %zero = arith.constant 0.0 : f32
  omp.yield (%zero : f32)
} combiner {
^bb1(%a: f32, %b: f32):
  %sum = arith.addf %a, %b : f32
  omp.yield (%sum : f32)
}
func.func @f(%n: index, %acc: !llvm.ptr) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  omp.parallel {
    omp.wsloop reduction(@add_f32 %acc -> %part : !llvm.ptr) {
      omp.loop_nest (%i) : index = (%c0) to (%n) step (%c1) {
        omp.yield
      }
    }
    omp.terminator
  }
  return
}"""
    assert "scf.if" not in _apply(source)


def test_private_wsloop_left() -> None:
    """A wsloop with a private variable (an operand) is not versioned."""
    source = """
omp.private {type = private} @x_private : f32
func.func @f(%n: index, %x: !llvm.ptr) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  omp.parallel {
    omp.wsloop private(@x_private %x -> %own : !llvm.ptr) {
      omp.loop_nest (%i) : index = (%c0) to (%n) step (%c1) {
        omp.yield
      }
    }
    omp.terminator
  }
  return
}"""
    assert "scf.if" not in _apply(source)


def test_multi_block_body_left() -> None:
    """A loop body of more than one block is not versioned (the serial copy
    moves one block's ops)."""
    source = _parallel("(%c0) to (%d) step (%c1)").replace(
        "        omp.yield", "        cf.br ^next\n      ^next:\n        omp.yield"
    )
    assert "scf.if" not in _apply(source)


_BUFFER = """
    %buffer = memref.alloca() : memref<f32>
    %value = memref.load %buffer[] : memref<f32>
    memref.store %value, %buffer[] : memref<f32>"""


def _parallel_with_buffer() -> str:
    return _parallel("(%c0) to (%d) step (%c1)").replace(
        "        omp.yield", _BUFFER + "\n        omp.yield"
    )


def _entry_and_branches(text: str) -> tuple[str, str, str]:
    """The function's code before the scf.if, the then and the else branch."""
    head, rest = text.split("scf.if", 1)
    then, other = rest.split("} else {")
    return head, then, other


def test_serial_copy_buffers_go_to_the_function_entry() -> None:
    """hoist_allocas takes the serial copy's static buffers to the function
    entry (LLVM promotes only entry-block allocas); the parallel copy's stay
    in its region. Regression: they stayed at the start of the else branch,
    and the loop state went through memory."""
    out = _apply(_parallel_with_buffer())
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(out)
        schedule = hoist_allocas()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        text = str(module)
    head, then, other = _entry_and_branches(text)
    assert head.count("memref.alloca") == 1 and "memref.alloca" not in other
    assert then.count("memref.alloca") == 1  # in the parallel copy, unchanged


def test_serial_copy_tiles_stay_in_the_branch() -> None:
    """A buffer larger than SERIAL_HOIST_MAX_BYTES (a tile) of the serial
    copy stays in its branch: hoisting tiles of exclusive branches to the
    function entry made small activations slower."""
    out = _apply(
        _parallel_with_buffer()
        .replace("memref<f32>", "memref<64xf32>")
        .replace("memref.load %buffer[]", "memref.load %buffer[%c0]")
        .replace("%buffer[] :", "%buffer[%c0] :")
    )
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(out)
        schedule = hoist_allocas()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        text = str(module)
    head, _, other = _entry_and_branches(text)
    assert "memref.alloca" not in head and other.count("memref.alloca") == 1


def test_unmarked_branch_buffers_stay_in_the_branch() -> None:
    """An scf.if that serial_single_iterations did not make keeps its
    buffers (exclusive branches' buffers must not add up)."""
    source = (
        """
func.func @f(%c: i1, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.if %c {
  } else {
    scf.for %i = %c0 to %n step %c1 {"""
        + _BUFFER
        + """
    }
  }
  return
}"""
    )
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = hoist_allocas()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        text = str(module)
    head, _, other = _entry_and_branches(text)
    assert "memref.alloca" not in head and other.count("memref.alloca") == 1
    assert other.index("memref.alloca") < other.index("scf.for")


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
    both right. The lowered kernel holds both copies: the parallel region
    and, in the else branch of the scf.if marked as the versioning one, the
    serial loop with no OpenMP op."""
    from tests.harness import lower_opt_with_amx

    from helion_mlir_backend import generate_mlir
    from helion_mlir_backend._compiler.mlir_transforms.serial_single_iterations import (
        SERIAL_VERSION,
    )

    w = torch.randn(32)
    x = torch.randn(m, 32)
    assert torch.equal(scale_rows(x, w), x * w)
    lowered = lower_opt_with_amx(
        generate_mlir(scale_rows, (x, w)),
        "scale_rows",
        lambda stage, _: "serial_single_iterations" in stage,
    )
    assert lowered is not None

    def ops(op: ir.Operation) -> list[ir.Operation]:
        found = [op]
        for region in op.regions:
            for block in region.blocks:
                for inner in block.operations:
                    found += ops(inner.operation)
        return found

    with lowered[1].context:
        marked = [
            op for op in ops(lowered[1].operation) if SERIAL_VERSION in op.attributes
        ]
        assert len(marked) == 1 and marked[0].name == "scf.if"
        then = [
            op.name
            for block in marked[0].regions[0].blocks
            for o in block.operations
            for op in ops(o.operation)
        ]
        serial = [
            op.name
            for block in marked[0].regions[1].blocks
            for o in block.operations
            for op in ops(o.operation)
        ]
    assert "omp.parallel" in then
    assert "scf.for" in serial and not any(name.startswith("omp.") for name in serial)


@pytest.mark.parametrize("m", [1, 4, 40])
def test_static_kernel_ir_unchanged_by_versioning(m: int) -> None:
    """A static_shapes=True kernel (every bound a constant) is not versioned:
    serial_single_iterations leaves its IR as it is, byte for byte, whatever
    its grid."""
    from tests.harness import lower_opt_with_amx

    from helion_mlir_backend import generate_mlir

    @helion.kernel(backend="mlir", static_shapes=True, config=_cfg(4, 16))
    def scale_rows_static(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            out[tm, tn] = x[tm, tn] * w[tn][None, :]
        return out

    x, w = torch.randn(m, 32), torch.randn(32)
    assert torch.equal(scale_rows_static(x, w), x * w)
    lowered = lower_opt_with_amx(
        generate_mlir(scale_rows_static, (x, w)),
        "scale_rows_static",
        lambda stage, _: "serial_single_iterations" in stage,
    )
    assert lowered is not None
    before, after = lowered
    assert before == str(after)


@pytest.mark.parametrize(
    ("memref_type", "size"),
    [
        ("memref<f32>", 4),
        ("memref<64xf32>", 256),
        ("memref<2xi1>", 2),
        ("memref<1xindex>", 8),
        # Vector elements, as convert-vector-to-scf allocates them.
        ("memref<vector<32x16xf32>>", 2048),
        ("memref<4xvector<16xf32>>", 256),
        ("memref<vector<4xbf16>>", 8),
    ],
)
def test_static_bytes(memref_type: str, size: int) -> None:
    with ir.Context():
        assert static_bytes(ir.MemRefType(ir.Type.parse(memref_type))) == size


@pytest.mark.parametrize(
    ("buffer", "leaves"),
    [("memref<vector<4xf32>>", True), ("memref<vector<32x16xf32>>", False)],
    ids=["register", "vector_tile"],
)
def test_serial_copy_vector_buffers_by_their_size(buffer: str, leaves: bool) -> None:
    """A buffer of vector elements counts all its elements: a vector tile of the
    serial copy stays in its branch like any tile."""
    source = _parallel_with_buffer().replace("memref<f32>", buffer)
    out = _apply(source)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(out)
        schedule = hoist_allocas()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        text = str(module)
    head, _, other = _entry_and_branches(text)
    assert ("memref.alloca" in head) == leaves
    assert ("memref.alloca" in other) != leaves
