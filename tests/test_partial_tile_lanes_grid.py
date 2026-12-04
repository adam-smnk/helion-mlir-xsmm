"""Every kind of load in a partial last tile, with the uses that see each lane of the tile:
what a lane past the end holds must not reach a result. Helion and the backend decide apart
from each other whether such a lane is 0, and each load's lowering has to keep it so; tests
of one load, or of one use, passed with a load that didn't."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion
import pytest
import torch

from tests.harness import kernel_function

if TYPE_CHECKING:
    from pathlib import Path

BLOCK, TABLE, COLUMNS = 8, 50, 3
# The load, and the elements it stands for.
LOADS = {
    "x[t]": lambda a, g: a["x"][: a["n"]],
    "rows[g, t]": lambda a, g: a["rows"][g],
    "rows[1, t]": lambda a, g: a["rows"][1],
    "x[t.index + 1]": lambda a, g: a["x"][1:],
    "hl.load(x, [t], extra_mask=keep[t] > 0)": lambda a, g: (
        a["x"][: a["n"]] * a["keep"]
    ),
    "table[index[t]]": lambda a, g: a["table"][a["index"]],
    "table[indices[g, t]]": lambda a, g: a["table"][a["indices"][g]],
    "tables[g, index[t]]": lambda a, g: a["tables"][g, a["index"]],
}
ROW_LOADS = {
    "wide[t, :]": lambda a: a["wide"][: a["n"]],
    "tall[:, t].T": lambda a: a["wide"][: a["n"]],
    "wide[index[t], :]": lambda a: a["wide"][a["index"]],
    "tall[:, index[t]].T": lambda a: a["wide"][a["index"]],
    "wide[t.index + 1, :]": lambda a: a["wide"][1 : a["n"] + 1],
}

_LANES = """
    for g in hl.grid(2):
        total = hl.zeros([], dtype=x.dtype)
        top = hl.full([], float("-inf"), dtype=x.dtype)
        for t in hl.tile(n):
            v = {load}
            total = total + v.sum()
            top = torch.maximum(top, v.amax())
            stored[{i}, g, t] = v + 1
        totals[{i}, g] = total
        tops[{i}, g] = top
"""
_ROWS = """
    for g in hl.grid(1):
        total = hl.zeros([columns], dtype=x.dtype)
        top = hl.full([columns], float("-inf"), dtype=x.dtype)
        for t in hl.tile(n):
            v = {load}
            total = total + v.sum(0)
            top = torch.maximum(top, v.amax(0))
        row_totals[{i}, :] = total
        row_tops[{i}, :] = top
"""
_HEAD = """
import helion.language as hl
import torch

def lanes(x, rows, table, tables, wide, tall, index, indices, keep,
          totals, tops, stored, row_totals, row_tops):
    n = index.size(0)
    columns = wide.size(1)
    hl.specialize(columns)
    hl.specialize((tall.size(0), row_totals.size(1), row_tops.size(1)))
"""


def _source() -> str:
    """One nest per load, so that none sees another's values."""
    nests = [_LANES.format(load=load, i=i) for i, load in enumerate(LOADS)]
    nests += [_ROWS.format(load=load, i=i) for i, load in enumerate(ROW_LOADS)]
    return _HEAD + "\n    hl.barrier()\n".join(nests)


def _inputs(n: int) -> dict[str, torch.Tensor]:
    """Negative integers, so sums are exact and a lane that is 0 wins a maximum; what
    position 0 and the position past the end select is large."""

    def values(*shape: int) -> torch.Tensor:
        return -torch.randint(2, 90, shape).float()

    args = {
        "x": values(n + 1),
        "rows": values(2, n),
        "table": values(TABLE),
        "tables": values(2, TABLE),
        "wide": values(TABLE, COLUMNS),
        "index": torch.randint(2, TABLE - 1, (n,)),
        "indices": torch.randint(1, TABLE - 1, (2, n)),
        "keep": torch.randint(0, 2, (n,), dtype=torch.int32),
    }
    for name in ("table", "wide"):
        args[name][0] = args[name][-1] = 1000.0
    args["tables"][:, 0] = args["tables"][:, -1] = 1000.0
    args["tall"] = args["wide"].T.contiguous()
    return args


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
def test_lanes_past_the_end_do_not_count(static: bool, tmp_path: Path) -> None:
    torch.manual_seed(0)
    kernel = helion.kernel(
        kernel_function(_source(), "lanes", tmp_path),
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[BLOCK] * (len(LOADS) + len(ROW_LOADS))),
    )
    wrong = []
    # With runtime sizes one lowering has both, the last tile partial and whole.
    for n in (2 * BLOCK + 3,) if static else (2 * BLOCK + 3, 2 * BLOCK):
        args = _inputs(n)
        totals, tops = torch.zeros(2, len(LOADS), 2)
        stored = torch.zeros(len(LOADS), 2, n)
        row_totals, row_tops = torch.zeros(2, len(ROW_LOADS), COLUMNS)
        kernel(
            **args,
            totals=totals,
            tops=tops,
            stored=stored,
            row_totals=row_totals,
            row_tops=row_tops,
        )
        args["n"] = n
        for i, (load, elements) in enumerate(LOADS.items()):
            for g in range(2):
                v = elements(args, g)
                right = {
                    "sum": totals[i, g] == v.sum(),
                    "amax": tops[i, g] == v.amax(),
                    "store": torch.equal(stored[i, g], v + 1),
                }
                wrong += [(load, use, n) for use, ok in right.items() if not ok]
        for i, (load, elements) in enumerate(ROW_LOADS.items()):
            v = elements(args)
            right = {
                "sum": torch.equal(row_totals[i], v.sum(0)),
                "amax": torch.equal(row_tops[i], v.amax(0)),
            }
            wrong += [(load, use, n) for use, ok in right.items() if not ok]
    assert not wrong
