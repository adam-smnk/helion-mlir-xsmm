"""Vector reads of a tensor moved in front of the first write into its buffer
(``read_before_write``): a value updated in place in chunks and read again for its old
values bufferizes in place, without a buffer per loop iteration."""

from __future__ import annotations

import re

from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
from mlir.passmanager import PassManager
import pytest

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import read_before_write

# A running maximum of 32 lanes updated 16 at a time in a loop, then exp(old - new):
# the second chunk's old value is read after the first chunk was written.
_LOOP = """
func.func @f(%init: tensor<32xf32>, %x: vector<16xf32>, %n: index) -> (tensor<32xf32>, vector<16xf32>) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %cst = arith.constant 0.0 : f32
  %z = arith.constant dense<0.0> : vector<16xf32>
  %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%t = %init, %acc = %z) -> (tensor<32xf32>, vector<16xf32>) {{
    %s0 = tensor.extract_slice %t[0] [16] [1] : tensor<32xf32> to tensor<16xf32>
    %o0 = vector.transfer_read %s0[%c0], %cst {{in_bounds = [true]}} : tensor<16xf32>, vector<16xf32>
    %m0 = arith.maximumf %o0, %x : vector<16xf32>
    %w0 = vector.transfer_write %m0, %s0[%c0] {{in_bounds = [true]}} : vector<16xf32>, tensor<16xf32>
    %t0 = tensor.insert_slice %w0 into %t[0] [16] [1] : tensor<16xf32> into tensor<32xf32>
    {read}
    %m1 = arith.maximumf %o1, %x : vector<16xf32>
    %w1 = vector.transfer_write %m1, %t0[{idx}] {{in_bounds = [true]}} : vector<16xf32>, tensor<32xf32>
    %d = arith.subf %o1, %m1 : vector<16xf32>
    %a = arith.addf %acc, %d : vector<16xf32>
    scf.yield %w1, %a : tensor<32xf32>, vector<16xf32>
  }}
  return %r#0, %r#1 : tensor<32xf32>, vector<16xf32>
}}
"""

_SLICE_READ = (
    "%s1 = tensor.extract_slice %t[16] [16] [1] : tensor<32xf32> to tensor<16xf32>\n"
    "    %o1 = vector.transfer_read %s1[%c0], %cst {in_bounds = [true]} : tensor<16xf32>, vector<16xf32>"
)

_BUFFERIZE = (
    "builtin.module(eliminate-empty-tensors,one-shot-bufferize{"
    "function-boundary-type-conversion=identity-layout-map bufferize-function-boundaries "
    "allow-return-allocs-from-loops},drop-equivalent-buffer-results,"
    "buffer-deallocation-pipeline)"
)


def _apply(
    source: str, rewrite: bool = True, bufferize: bool = False
) -> tuple[str, str]:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        if rewrite:
            with schedule_boilerplate() as (schedule, named_seq):
                read_before_write(
                    lh_transform.match_op(named_seq.bodyTarget, "func.func")
                )
                transform.yield_()
            schedule.body.operations[0].apply(module.operation)
            module.operation.verify()
        if bufferize:
            PassManager.parse(_BUFFERIZE).run(module.operation)
        return before, str(module)


@pytest.mark.parametrize(
    "read",
    [
        _SLICE_READ,
        "%o1 = vector.transfer_read %t[%c16], %cst {in_bounds = [true]} : tensor<32xf32>, vector<16xf32>",
    ],
    ids=["slice_read", "direct_read"],
)
def test_old_chunk_is_read_before_the_first_write(read: str) -> None:
    _, after = _apply(_LOOP.format(read=read, idx="%c16"))
    body = after[after.index("scf.for") :]
    reads = [m.start() for m in re.finditer(r"vector.transfer_read", body)]
    first_write = body.index("vector.transfer_write")
    assert len(reads) == 2
    assert all(r < first_write for r in reads)


@pytest.mark.parametrize("rewrite", [False, True], ids=["unchanged", "rewritten"])
def test_no_buffer_per_iteration_after_bufferization(rewrite: bool) -> None:
    """Without the move the update is written out of place: a buffer per iteration."""
    _, after = _apply(_LOOP.format(read=_SLICE_READ, idx="%c16"), rewrite, True)
    loop = after[after.index("scf.for") :]
    allocs = len(re.findall(r"memref\.alloc\(", loop))
    assert (allocs == 0) == rewrite


def test_read_at_an_index_computed_after_the_write_stays() -> None:
    """The read's index is computed after the first write: it can't move in front."""
    read = (
        "%k = arith.addi %c0, %c16 : index\n"
        "    %o1 = vector.transfer_read %t[%k], %cst {in_bounds = [true]} : tensor<32xf32>, vector<16xf32>"
    )
    before, after = _apply(_LOOP.format(read=read, idx="%c16"))
    assert before == after


@pytest.mark.parametrize(
    "read",
    [
        # Read from the updated value (no old value to keep).
        "%o1 = vector.transfer_read %t0[%c16], %cst {in_bounds = [true]} : tensor<32xf32>, vector<16xf32>",
        # Read in a nested region.
        (
            "%p = arith.cmpi slt, %i, %c1 : index\n"
            "    %o1 = scf.if %p -> (vector<16xf32>) {\n"
            "      %q = vector.transfer_read %t[%c16], %cst {in_bounds = [true]} : tensor<32xf32>, vector<16xf32>\n"
            "      scf.yield %q : vector<16xf32>\n"
            "    } else { scf.yield %x : vector<16xf32> }"
        ),
        # A slice that is also written into: not only read.
        (
            "%s1 = tensor.extract_slice %t[16] [16] [1] : tensor<32xf32> to tensor<16xf32>\n"
            "    %o1 = vector.transfer_read %s1[%c0], %cst {in_bounds = [true]} : tensor<16xf32>, vector<16xf32>\n"
            "    %ws = vector.transfer_write %x, %s1[%c0] {in_bounds = [true]} : vector<16xf32>, tensor<16xf32>"
        ),
    ],
    ids=["read_of_the_update", "nested_read", "slice_also_written"],
)
def test_other_reads_stay(read: str) -> None:
    before, after = _apply(_LOOP.format(read=read, idx="%c16"))
    assert before == after


def test_tensor_not_written_in_the_block_stays() -> None:
    """Reads of a tensor nothing in the block writes into keep their place."""
    source = """
func.func @f(%t: tensor<32xf32>, %u: tensor<32xf32>, %x: vector<16xf32>) -> (tensor<32xf32>, vector<16xf32>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %cst = arith.constant 0.0 : f32
  %w = vector.transfer_write %x, %u[%c0] {in_bounds = [true]} : vector<16xf32>, tensor<32xf32>
  %o = vector.transfer_read %t[%c16], %cst {in_bounds = [true]} : tensor<32xf32>, vector<16xf32>
  return %w, %o : tensor<32xf32>, vector<16xf32>
}
"""
    before, after = _apply(source)
    assert before == after
