"""Python-defined transform ops of the Helion MLIR backend, one per module,
with snake_case wrappers to build them in schedules (see ``helion_transforms``).

The op modules are imported before the dialect is loaded: a Python-defined
dialect only registers the ops defined before it is loaded."""

from . import xegpu_layouts
from .align_operand_rows import align_operand_rows
from .broadcast_reduced_scalars import broadcast_reduced_scalars
from .carried_in_place import carried_in_place
from .carry_loop_inits import carry_loop_inits
from .check_programs_in_place import check_programs_in_place
from .clamp_loops_to_buffers import clamp_loops_to_buffers
from .contract_mul_add import contract_mul_add
from .copy_overwritten_sources import copy_overwritten_sources
from .dialect import HelionTransformDialect
from .drop_contraction_read_unit_dims import drop_contraction_read_unit_dims
from .expand_atan2 import expand_atan2
from .first_touch import OVERWRITTEN_ATTR_NAME
from .first_touch import first_touch_outputs
from .first_touch import mark_overwritten_args
from .fit_subviews_to_reads import fit_subviews_to_reads
from .fold_full_insert_slices import fold_full_insert_slices
from .fold_loop_unit_dims import fold_loop_unit_dims
from .fold_pad_unit_inserts import fold_pad_unit_inserts
from .fold_region_inserts import fold_region_inserts
from .fold_slice_unit_dims import fold_slice_unit_dims
from .fold_unit_dim_collapses import fold_unit_dim_collapses
from .fold_unit_reshape_pairs import fold_unit_reshape_pairs
from .forward_rows import forward_rows
from .hoist_allocas import hoist_allocas
from .hoist_invariant_scalars import hoist_invariant_scalars
from .insert_uncollapsed_tiles import insert_uncollapsed_tiles
from .join_branch_layouts import join_branch_layouts
from .keep_partial_copies import keep_partial_copies
from .legalize_for_llvm import legalize_for_llvm
from .legalize_host_ops import legalize_host_ops
from .loop_bounds import loop_bounds
from .lower_bf16 import lower_bf16
from .mark_operand_packs import OPERAND_PACK_ATTR_NAME
from .mark_operand_packs import mark_operand_packs
from .mark_partial_writes import mark_partial_writes
from .match_partial_amx_tiles import match_amx_rests
from .match_partial_amx_tiles import match_partial_amx_tiles
from .match_scalar_contractions import match_scalar_contractions
from .materialize_copies import materialize_copies
from .materialize_operand_pads import materialize_operand_pads
from .materialize_tile_copies import materialize_tile_copies
from .move_offsets_to_subview import move_offsets_to_subview
from .normalize_amx_contractions import normalize_amx_contractions
from .nowait_final_loops import nowait_final_loops
from .outer_transpose_tile import outer_transpose_tile
from .padded_amx_blocks import skip_padding_contractions
from .padded_amx_blocks import split_padded_contractions
from .partition_linalg import partition_linalg
from .pin_amx_off_tile_sizes import AMX_OFF_ATTR_NAME
from .pin_amx_off_tile_sizes import pin_amx_off_tile_sizes
from .pin_transposes import pin_transposes
from .prefetch_large_gemm import prefetch_large_gemm
from .rank_reduce_transfers import rank_reduce_row_transfers
from .rank_reduce_transfers import rank_reduce_transfers
from .read_before_write import read_before_write
from .reduce_periodic_arguments import reduce_periodic_arguments
from .scalarize_rank0 import scalarize_rank0
from .schedule_amx_loads import schedule_amx_loads
from .serial_single_iterations import serial_single_iterations
from .shield_effects import shield_effects
from .sink_accumulator_reads import sink_accumulator_reads
from .slice_uniform_gathers import slice_uniform_gathers
from .sink_copies_into_branches import sink_copies_into_branches
from .slice_regions import slice_regions
from .split_contraction_operands import split_contraction_operands
from .split_copies import split_copies
from .split_large_moves import split_large_moves
from .split_masked_operands import split_masked_operands
from .split_transfers import split_transfers
from .strided_copies_to_linalg import strided_copies_to_linalg
from .subset_hoist_loops import subset_hoist_loops
from .tile_sizes import tile_sizes
from .unmask_contractions import unmask_contractions
from .update_in_place import update_in_place
from .vectorize_pads import vectorize_pads
from .version_padded_operands import version_padded_operands
from .widen_misread_amx_operands import widen_misread_amx_operands
from .widen_transposes import widen_transposes
from .write_accumulator_results import write_accumulator_results
from .write_chained_accumulators import write_chained_accumulators
from .xegpu_attention_loops import copy_attention_layouts
from .xegpu_elementwise import InferXeGPUElementwiseLayoutOp
from .xegpu_elementwise import infer_xegpu_elementwise_layout
from .xegpu_elementwise import map_elementwise_grid
from .xegpu_elementwise import map_grid_columns_first
from .xegpu_reduction import infer_xegpu_reduction_tiles
from .xegpu_reduction import match_row_result_stores
from .yield_slices_in_place import yield_slices_in_place

__all__ = [
    "AMX_OFF_ATTR_NAME",
    "OPERAND_PACK_ATTR_NAME",
    "OVERWRITTEN_ATTR_NAME",
    "HelionTransformDialect",
    "InferXeGPUElementwiseLayoutOp",
    "align_operand_rows",
    "broadcast_reduced_scalars",
    "carried_in_place",
    "carry_loop_inits",
    "check_programs_in_place",
    "clamp_loops_to_buffers",
    "contract_mul_add",
    "copy_attention_layouts",
    "copy_overwritten_sources",
    "drop_contraction_read_unit_dims",
    "expand_atan2",
    "first_touch_outputs",
    "fit_subviews_to_reads",
    "fold_full_insert_slices",
    "fold_loop_unit_dims",
    "fold_pad_unit_inserts",
    "fold_region_inserts",
    "fold_slice_unit_dims",
    "fold_unit_dim_collapses",
    "fold_unit_reshape_pairs",
    "forward_rows",
    "hoist_allocas",
    "hoist_invariant_scalars",
    "infer_xegpu_elementwise_layout",
    "infer_xegpu_reduction_tiles",
    "insert_uncollapsed_tiles",
    "join_branch_layouts",
    "keep_partial_copies",
    "legalize_for_llvm",
    "legalize_host_ops",
    "loop_bounds",
    "lower_bf16",
    "map_elementwise_grid",
    "map_grid_columns_first",
    "mark_operand_packs",
    "mark_overwritten_args",
    "mark_partial_writes",
    "match_amx_rests",
    "match_partial_amx_tiles",
    "match_row_result_stores",
    "match_scalar_contractions",
    "materialize_copies",
    "materialize_operand_pads",
    "materialize_tile_copies",
    "move_offsets_to_subview",
    "normalize_amx_contractions",
    "nowait_final_loops",
    "outer_transpose_tile",
    "partition_linalg",
    "pin_amx_off_tile_sizes",
    "pin_transposes",
    "prefetch_large_gemm",
    "rank_reduce_row_transfers",
    "rank_reduce_transfers",
    "read_before_write",
    "reduce_periodic_arguments",
    "scalarize_rank0",
    "schedule_amx_loads",
    "serial_single_iterations",
    "shield_effects",
    "sink_accumulator_reads",
    "sink_copies_into_branches",
    "skip_padding_contractions",
    "slice_regions",
    "slice_uniform_gathers",
    "split_contraction_operands",
    "split_copies",
    "split_large_moves",
    "split_masked_operands",
    "split_padded_contractions",
    "split_transfers",
    "strided_copies_to_linalg",
    "subset_hoist_loops",
    "tile_sizes",
    "unmask_contractions",
    "update_in_place",
    "vectorize_pads",
    "version_padded_operands",
    "widen_misread_amx_operands",
    "widen_transposes",
    "write_accumulator_results",
    "write_chained_accumulators",
    "xegpu_layouts",
    "yield_slices_in_place",
]
