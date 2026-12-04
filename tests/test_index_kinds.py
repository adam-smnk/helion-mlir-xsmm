"""Loads and stores with every kind of index in every dim: right, or refused.

In 2 and 3 dims: a tile, the grid index, a constant, a position read from a tensor, an
index tensor (``col[t]``) and a computed one (``(t.index + 1) % n``). An index that the
lowering drops is silently wrong. A load's position outside the tensor takes the nearest
element, or 0 if it's masked.

The expected values are those of Helion's reference mode, which doesn't take a position
behind a tile. The kernels are generated, up to eight accesses of one loop nest in
each."""

from __future__ import annotations

import itertools
import linecache

import helion
import helion.language as hl
from helion.runtime.ref_mode import RefMode
import pytest
import torch
from torch import Tensor

from helion_mlir_backend import generate_mlir

# The text of an index, of the dim's tile ``t``, and the positions it stands for: of the
# grid index, or of the tile's dim.
KINDS = {
    "tile": "{t}",
    "grid": "r",
    "constant": "2",
    "position": "slot",
    "tensor": "col{d}[{t}]",
    "computed": "({t}.index + 1) % n{d}",
}
WIDE = ("tile", "tensor", "computed")
INDEX_TENSORS = ("tensor", "computed")
SIZES = (6, 5, 7)
# Of a load, also ones outside of the dim.
STORED = torch.tensor([3, 0, 4, 1], dtype=torch.int32)
LOADED = torch.tensor([3, -100, 5, 12], dtype=torch.int32)
GRID = STORED.numel()

Access = tuple[str, ...]


def _loops(access: Access) -> tuple[int, ...]:
    """The dims that have a loop."""
    return tuple(dim for dim, kind in enumerate(access) if kind in WIDE)


def _is_refused(access: Access, *, store: bool) -> bool:
    if sum(kind in INDEX_TENSORS for kind in access) > 1:
        return True
    if store:
        return False
    # Helion infers another shape of the loaded tile.
    return (
        access[0] == "position"
        and access.count("position") == 2
        and bool(set(access) & set(INDEX_TENSORS))
    )


def _accesses(rank: int, *, store: bool, refused: bool = False) -> list[Access]:
    return [
        access
        for access in itertools.product(KINDS, repeat=rank)
        if _is_refused(access, store=store) == refused
    ]


def _groups(accesses: list[Access]) -> list[tuple[tuple[int, ...], list[Access]]]:
    by_loops: dict[tuple[int, ...], list[Access]] = {}
    for access in accesses:
        by_loops.setdefault(_loops(access), []).append(access)
    return [
        (loops, group[start : start + 8])
        for loops, group in by_loops.items()
        for start in range(0, len(group), 8)
    ]


def _kernel(
    loops: tuple[int, ...],
    accesses: list[Access],
    blocks: int,
    *,
    store: bool,
    static: bool,
    masked: bool = False,
    pipeline: str = "opt",
) -> helion.Kernel:
    """``out[r, *tiles] = x[*index]`` or ``out[*index] = x[*tiles]`` of each access, with
    a tensor of its own."""
    rank = len(accesses[0])
    tiles = [f"t{dim}" for dim in loops]
    arguments = ["x", "idx", *(f"col{d}" for d in range(rank)), "mask"]
    arguments += [f"out{i}" for i in range(len(accesses))]
    lines = [
        f"def kernel({', '.join(arguments)}):",
        *(f"    n{d} = col{d}.size(0)" for d in range(rank)),
        f"    for r in hl.grid({'idx' if store else 'out0'}.size(0)):",
        "        slot = idx[r]",
    ]
    indent = " " * 8
    if loops:
        sizes = ", ".join(f"n{dim}" for dim in loops)
        lines.append(
            f"{indent}for {', '.join(tiles)} in hl.tile([{sizes}]):"
            if len(loops) > 1
            else f"{indent}for {tiles[0]} in hl.tile({sizes}):"
        )
        indent += " " * 4
    source = ", ".join(tiles or ["0"])
    mask = f", extra_mask=mask[{source}]" if masked else ""
    for i, access in enumerate(accesses):
        index = ", ".join(
            KINDS[kind].format(t=f"t{d}", d=d) for d, kind in enumerate(access)
        )
        if store:
            lines.append(f"{indent}hl.store(out{i}, [{index}], x[{source}]{mask})")
        else:
            to = ", ".join(["r", *tiles])
            lines.append(f"{indent}out{i}[{to}] = hl.load(x, [{index}]{mask})")
    text = "\n".join(lines) + "\n"
    name = f"<{hash(text)}>"
    linecache.cache[name] = (len(text), None, text.splitlines(True), name)
    namespace: dict[str, object] = {"hl": hl, "__name__": __name__}
    exec(compile(text, name, "exec"), namespace)
    return helion.kernel(
        namespace["kernel"],
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[blocks] * len(loops), mlir_pipeline=pipeline),
    )


def _values(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """All different."""
    return torch.randperm(torch.Size(shape).numel()).reshape(shape).to(dtype)


def _where(
    access: Access, idx: torch.Tensor, columns: list[torch.Tensor]
) -> tuple[torch.Tensor, ...]:
    """The positions of every element, over the grid index and the loops."""
    loops = _loops(access)
    shape = [GRID, *(SIZES[dim] for dim in loops)]
    where = []
    for dim, kind in enumerate(access):
        along = torch.arange(SIZES[dim])
        positions = {
            "tile": along,
            "grid": torch.arange(GRID),
            "constant": torch.tensor(2),
            "position": idx.clamp(0, SIZES[dim] - 1),
            "tensor": columns[dim],
            "computed": (along + 1) % SIZES[dim],
        }[kind]
        axis = 1 + loops.index(dim) if kind in WIDE else 0
        view = [1] * len(shape)
        view[axis] = positions.numel()
        where.append(positions.view(view).expand(shape))
    return tuple(where)


def _inputs(
    rank: int, loops: tuple[int, ...], count: int, dtype: torch.dtype, *, store: bool
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    torch.manual_seed(0)
    inner = tuple(SIZES[dim] for dim in loops)
    whole, part = SIZES[:rank], inner or (1,)
    x = _values(part if store else whole, dtype)
    columns = [torch.randperm(size, dtype=torch.int32) for size in whole]
    mask = torch.arange(torch.Size(part).numel()).view(part) % 3 != 1
    out_shape = whole if store else (GRID, *inner)
    outs = [torch.full(out_shape, 100, dtype=dtype) for _ in range(count)]
    return [x, STORED if store else LOADED, *columns, mask], outs


def _expected(
    access: Access,
    inputs: list[torch.Tensor],
    out: torch.Tensor,
    *,
    store: bool,
    masked: bool,
) -> torch.Tensor:
    x, idx, *columns, mask = inputs
    where = _where(access, idx, columns)
    keep = mask.expand(where[0].shape) if masked else torch.ones(where[0].shape).bool()
    if not store:
        if masked and "position" in access:
            axis = [-1] + [1] * (keep.dim() - 1)
            for dim, kind in enumerate(access):
                if kind == "position":
                    keep = keep & ((idx >= 0) & (idx < SIZES[dim])).view(axis)
        return torch.where(keep, x[where], 0)
    expected = torch.full_like(out, 100)
    expected[tuple(at[keep] for at in where)] = x.expand(where[0].shape)[keep]
    return expected


_STORE = pytest.mark.parametrize("store", [False, True], ids=["load", "store"])
_MASKED = pytest.mark.parametrize("masked", [False, True], ids=["whole", "masked"])


def _differing(accesses: list[Access], *, store: bool, masked: bool = False) -> list:
    """Those with other values. In 2 dims, whole tiles and partial ones, static and
    runtime sizes; in 3, what vectorizes them is left out: that takes the time."""
    wrong = []
    for number, (loops, group) in enumerate(_groups(accesses)):
        inner = len(group[0]) > 2
        dtype = (torch.float32, torch.int32)[number % 2]
        blocks, static = (8, 4)[number % 2], inner or number % 4 < 2
        inputs, outs = _inputs(len(group[0]), loops, len(group), dtype, store=store)
        options = {"store": store, "masked": masked}
        pipeline = "scalar" if inner else "opt"
        kernel = _kernel(
            loops, group, blocks, static=static, pipeline=pipeline, **options
        )
        kernel(*inputs, *outs)
        wrong += [
            (access, blocks, static)
            for access, out in zip(group, outs, strict=True)
            if not torch.equal(out, _expected(access, inputs, out, **options))
        ]
    return wrong


@_MASKED
@_STORE
def test_two_dims(store: bool, masked: bool) -> None:
    assert not _differing(_accesses(2, store=store), store=store, masked=masked)


@_STORE
def test_three_dims(store: bool) -> None:
    """Where some position comes from a tensor."""
    accesses = [
        access
        for access in _accesses(3, store=store)
        if not set(access) <= {"tile", "grid", "constant"}
    ]
    assert not _differing(accesses, store=store)


@pytest.mark.parametrize(
    ("store", "masked"),
    [(False, False), (False, True), (True, False)],
    ids=["load", "masked-load", "store"],
)
@pytest.mark.parametrize("rank", [2, 3])
def test_expected_values_are_the_reference_modes(
    rank: int, store: bool, masked: bool
) -> None:
    """Except masked stores, whose mask would need the dims of the scalars."""
    accesses = [
        access
        for access in itertools.product(KINDS, repeat=rank)
        if not any(
            kind == "position" and set(access[:dim]) & set(WIDE)
            for dim, kind in enumerate(access)
        )
    ]
    for loops, group in _groups(accesses):
        inputs, outs = _inputs(rank, loops, len(group), torch.float32, store=store)
        config = helion.Config(block_sizes=[4] * len(loops))
        kernel = _kernel(loops, group, 4, store=store, static=True, masked=masked)
        helion.kernel(kernel.fn, config=config, ref_mode=RefMode.EAGER)(*inputs, *outs)
        for access, out in zip(group, outs, strict=True):
            expected = _expected(access, inputs, out, store=store, masked=masked)
            assert torch.equal(out, expected), access


@_STORE
def test_others_are_refused(store: bool) -> None:
    """By the backend, or by Helion."""
    for access in [
        *_accesses(2, store=store, refused=True),
        *(
            access
            for access in _accesses(3, store=store, refused=True)
            if set(access) <= {"tile", "position", "tensor"}
        ),
    ]:
        loops = _loops(access)
        inputs, outs = _inputs(len(access), loops, 1, torch.float32, store=store)
        kernel = _kernel(loops, [access], 8, store=store, static=True)
        with pytest.raises(helion.exc.BaseError):
            generate_mlir(kernel, [*inputs, *outs])


@helion.kernel(backend="mlir", static_shapes=True, config=helion.Config(block_sizes=[]))
def _pick_labels(x: Tensor, labels: Tensor) -> Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for r in hl.grid(x.size(0)):
        label = labels[r]
        out[r] = torch.where(label == -100, 0.0, x[r, label])
    return out


def test_ignored_labels() -> None:
    """The position of an ignored row is outside of the tensor, and its value isn't
    taken."""
    torch.manual_seed(0)
    x, labels = torch.randn(13, 6), torch.randint(0, 6, (13,))
    expected = x[torch.arange(13), labels]
    ignored = torch.arange(13) % 3 == 0
    labels[ignored], expected[ignored] = -100, 0
    assert torch.equal(_pick_labels(x, labels), expected)
