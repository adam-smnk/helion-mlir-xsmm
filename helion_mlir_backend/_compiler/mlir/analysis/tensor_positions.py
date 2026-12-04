"""Positions that device code reads from a tensor: an index (``x[idx[t]]``) or a loop's
bounds (``hl.tile(starts[r], starts[r + 1])``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import helion.language.memory_ops as memory_ops
import torch
import torch.fx

from ..support.block_ids import symbol_origin_info
from .geometry import is_loop_node
from .geometry import loop_block_ids

if TYPE_CHECKING:
    from helion._compiler.host_function import HostFunction


def is_tensor_position(index: object) -> bool:
    """An index tensor, of any rank; ``tile.index`` plus a constant is a tile."""
    return (
        isinstance(index, torch.fx.Node)
        and isinstance(index.meta.get("val"), torch.Tensor)
        and index.meta.get("tile_with_offset") is None
    )


def position_blocks(hf: HostFunction, index: object) -> set[int]:
    """The loops whose position the scalar or tile index ``index`` depends on."""
    value = index.meta.get("val") if isinstance(index, torch.fx.Node) else index
    found = set()
    if isinstance(index, torch.fx.Node):
        tile = index.meta.get("tile_with_offset")
        if tile is not None and tile.get("block_id") is not None:
            found.add(tile["block_id"])
    if isinstance(value, torch.SymInt):
        for symbol in value.node.expr.free_symbols:
            if (info := symbol_origin_info(hf, symbol)) is not None:
                found.add(info[0])
    return found


def tensor_bound_blocks(hf: HostFunction) -> frozenset[int]:
    """The loops with a bound read from a tensor, and those over a part of one."""
    loops = [
        (loop_block_ids(hf, node), list(node.args[1]), list(node.args[2]))
        for graph_info in hf.device_ir.graphs
        for node in graph_info.graph.nodes
        if is_loop_node(node)
    ]
    found: set[int] = set()
    while True:
        new = {
            block_id
            for block_ids, begins, ends in loops
            for block_id, *bounds in zip(block_ids, begins, ends, strict=True)
            if any(
                is_tensor_position(bound) or position_blocks(hf, bound) & found
                for bound in bounds
            )
        }
        if new <= found:
            return frozenset(found)
        found |= new


def stores_where_tensors_say(
    hf: HostFunction, store: torch.fx.Node, tensor_bounds: frozenset[int]
) -> bool:
    """A store whose position comes from a tensor: no grid index can own it."""
    return store.target is memory_ops.store and any(
        is_tensor_position(index) or position_blocks(hf, index) & tensor_bounds
        for index in store.args[1]
        if not isinstance(index, slice)
    )
