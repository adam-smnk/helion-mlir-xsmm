"""``split_strided_copies`` on a grid of buffer types: the copies are compiled and copy
exactly the region, and only those of contiguous buffers or of elements apart are left."""

from __future__ import annotations

import ctypes
import itertools
import random
from typing import NamedTuple

from mlir import ir
from mlir.execution_engine import ExecutionEngine
from mlir.passmanager import PassManager
from mlir.runtime import get_ranked_memref_descriptor
import numpy as np
import pytest

from helion_mlir_backend._compiler.helion_transforms import split_strided_copies

_ELEMENT = "i64"
_CASES_PER_RANK = 250
_TO_LLVM = """builtin.module(func.func(convert-vector-to-scf), expand-strided-metadata,
lower-affine, convert-scf-to-cf, convert-vector-to-llvm, finalize-memref-to-llvm,
convert-ub-to-llvm, convert-arith-to-llvm, convert-cf-to-llvm, convert-func-to-llvm,
reconcile-unrealized-casts)"""


class _Side(NamedTuple):
    sizes: tuple[int, ...]
    runtime: tuple[bool, ...]
    layout: str
    offset: str

    def strides(self) -> tuple[int, ...]:
        """In elements: contiguous, but for the layout's gap."""
        strides, step = [], 2 if self.layout == "inner_gap" else 1
        for dim in reversed(range(len(self.sizes))):
            strides.append(step)
            step *= self.sizes[dim]
            gap_after = {"row_gap": len(self.sizes) - 1, "outer_gap": 1}
            if gap_after.get(self.layout) == dim or self.layout == "runtime":
                step += 3
        return tuple(reversed(strides))

    def start(self) -> int:
        return 0 if self.offset == "0" else 5

    def type(self) -> str:
        shape = "x".join(
            "?" if runtime else str(size)
            for size, runtime in zip(self.sizes, self.runtime, strict=True)
        )
        if self.layout == "none":
            return f"memref<{shape}x{_ELEMENT}>"
        strides = [str(stride) for stride in self.strides()]
        if self.layout == "runtime":
            strides[:-1] = ["?"] * (len(strides) - 1)
        offset = "" if self.offset == "0" else f", offset: {self.offset}"
        return f"memref<{shape}x{_ELEMENT}, strided<[{', '.join(strides)}]{offset}>>"

    def array(self) -> tuple[np.ndarray, np.ndarray]:
        """A buffer with room around the region, and the region."""
        strides = self.strides()
        span = sum((n - 1) * s for n, s in zip(self.sizes, strides, strict=True)) + 1
        buffer = np.full(self.start() + span + 9, -1, dtype=np.int64)
        region = np.lib.stride_tricks.as_strided(
            buffer[self.start() :], self.sizes, [8 * stride for stride in strides]
        )
        return buffer, region


def _sides(sizes: tuple[int, ...]) -> list[_Side]:
    layouts = [
        # As often as a strided layout with its offsets.
        *[("none", "0")] * 3,
        *list(
            itertools.product(
                ("dense", "row_gap", "outer_gap", "inner_gap", "runtime"),
                ("0", "5", "?"),
            )
        ),
    ]
    runtime = itertools.product((False, True), repeat=len(sizes))
    return [
        _Side(sizes, flags, *layout)
        for flags, layout in itertools.product(runtime, layouts)
    ]


def _grid(rank: int) -> list[tuple[_Side, _Side]]:
    """A sample of the pairs of sides of a rank, the same in every run."""
    rng = random.Random(rank)
    cases = []
    shapes = list(itertools.product(*[(1, 2, 3)] * (rank - 1), (1, 3, 8, 19)))
    for _ in range(_CASES_PER_RANK):
        sides = _sides(rng.choice(shapes))
        cases.append((rng.choice(sides), rng.choice(sides)))
    return list(dict.fromkeys(cases))


def _is_dense(side: _Side) -> bool:
    """Statically contiguous, by the sizes and strides in the type."""
    if side.layout == "none":
        return True
    if any(side.runtime):
        return False
    expected = 1
    strides = side.strides()
    for dim in reversed(range(len(side.sizes))):
        known = side.layout != "runtime" or dim == len(side.sizes) - 1
        if not known or strides[dim] != expected:
            return all(size == 1 for size in side.sizes[: dim + 1])
        expected *= side.sizes[dim]
    return True


def _source(index: int, sides: tuple[_Side, _Side]) -> str:
    """A copy between regions of two flat buffers."""
    lines = []
    for name, side in zip("ab", sides, strict=True):
        rank = len(side.sizes)
        unknown = ", ".join("?" * rank)
        shape = "x".join("?" * rank)
        any_type = f"memref<{shape}x{_ELEMENT}, strided<[{unknown}], offset: ?>>"
        for what, values in (("n", side.sizes), ("s", side.strides())):
            lines += [
                f"%{name}{what}{dim} = arith.constant {value} : index"
                for dim, value in enumerate(values)
            ]
        sizes, strides = (
            ", ".join(f"%{name}{what}{dim}" for dim in range(rank)) for what in "ns"
        )
        lines += [
            f"%{name}o = arith.constant {side.start()} : index",
            (
                f"%{name}v = memref.reinterpret_cast %{name} to offset: [%{name}o], "
                f"sizes: [{sizes}], strides: [{strides}] "
                f": memref<?x{_ELEMENT}> to {any_type}"
            ),
            f"%{name}t = memref.cast %{name}v : {any_type} to {side.type()}",
        ]
    a, b = sides
    body = "\n  ".join(lines)
    return f"""
func.func @f{index}(%a: memref<?x{_ELEMENT}>, %b: memref<?x{_ELEMENT}>)
    attributes {{llvm.emit_c_interface}} {{
  {body}
  memref.copy %at, %bt : {a.type()} to {b.type()}
  return
}}"""


@pytest.mark.parametrize("rank", [1, 2, 3, 4])
def test_grid(rank: int) -> None:
    cases = _grid(rank)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(
            "\n".join(itertools.starmap(_source, enumerate(cases)))
        )
        schedule = split_strided_copies()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        split = {}
        functions = list(module.body.operations)
        for (index, (a, b)), func in zip(enumerate(cases), functions, strict=True):
            gaps = any(side.strides()[-1] != 1 for side in (a, b))
            left = gaps or (_is_dense(a) and _is_dense(b))
            assert left == ("memref.copy" in str(func)), func
            if not left:
                split[index] = (a, b)
        # Not a grid of copies left alone.
        assert len(split) > len(cases) // 4
        for func in functions:
            if "memref.copy" in str(func):
                func.erase()
        PassManager.parse(_TO_LLVM).run(module.operation)
        engine = ExecutionEngine(module, opt_level=1)
        for index, (a, b) in split.items():
            (source, read), (target, _) = a.array(), b.array()
            read[...] = np.arange(read.size).reshape(read.shape)
            expected, region = b.array()
            region[...] = read
            arguments = [
                ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(buffer)))
                for buffer in (source, target)
            ]
            engine.invoke(f"f{index}", *arguments)
            assert np.array_equal(target, expected), f"{a.type()} to {b.type()}"
