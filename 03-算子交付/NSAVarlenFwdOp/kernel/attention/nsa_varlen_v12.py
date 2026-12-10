"""NSA forward that consumes **two** selected blocks per pipeline iteration.

``nsa_varlen_v3`` spends ~474 ns (782 cycles) of cross-unit handshake per
``(task, selected block)`` pair -- 7873 of them for the ragged bfloat16 case. The bytes and
the instruction count are not the wall (five ablations in
``note-about/2026-12-10-2035-wave5-nsa-gather优化.md`` §4), so the only lever left on that
chain is to run **fewer, larger** iterations: load two selected blocks into one 64-row key
tile and pay the pipeline handshake once instead of twice (7873 -> 3936 iterations).

What changes against v3, and why:

* ``key_tile`` doubles (``2 * block_size`` = 64) while one selected block still spans
  ``block_size`` rows. Rows ``[0, block_size)`` hold the pair's even slot and
  ``[block_size, 2*block_size)`` its odd slot, so one QK gemm produces 16x64 scores, one
  64-lane softmax covers both blocks and one P@V gemm folds 64 keys into the L0C
  accumulator that v3 keeps for the whole task.
* ``valid`` stays a **single prefix**: a later block can only be partial when the earlier
  one is complete (selection is ascending), so ``valid1 > 0`` implies ``valid0 == block_size``
  and rows ``[0, valid0 + valid1)`` are exactly the valid rows -- the gap between two
  non-adjacent blocks never shows up because the second block's rows start at
  ``block_size`` by construction. The softmax mask is therefore unchanged.
* The gather has to move through UB: ``T.copy(GM -> L1)`` only accepts a zero-origin
  destination region, and the odd slot would land at row ``block_size``. Each AIV stages
  its own block into its private ``keys``/``values`` tile and one ``dual_copy`` fills the
  full 64-row L1 tile (the mechanism v3 already uses for partial blocks).
* ``probabilities`` is a 64-wide compact-NZ buffer now, so the packed store lands four
  16-element groups instead of two; the second/third/fourth groups come from rotating the
  probability register by 16 lanes with ``vselr`` (per-lane gather, ~0.2 cycle).

Gated by ``NSA_V5=0`` to opt out at import time.
"""

import functools
import os
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.layout import make_ascend_compact_nz_layout

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.nsa_common import (
    VECTOR_LANES,
    calibrated_cube_blocks,
    check_inputs,
)
from tileops.kernels.attention.call_spec import NSACall, NSAFwdInterface
from tileops.kernels.kernel_base import Kernel

# Cross-task pipelining of the per-task epilogue (L0C drain + normalise + output store).
# With the flag on, task i's epilogue is executed inside task i+1's pipelined pair loop
# (stage 1, i.e. while the AIC runs the next QK gemm and the AIV waits for its scores),
# instead of standing on the critical path between the two tasks. Flag off reproduces the
# v5 schedule exactly, which is the A/B arm.
_NV12_DEFER = os.environ.get("NSA_V12_DEFER", "1") == "1"
# The deferred path only covers the bfloat16 L0C-accumulating configuration; the float16
# ones (selected_blocks == 1 or no lcacc) keep the in-place epilogue.
_NV12_DEFER_ON = _NV12_DEFER

# ---- adversarial review probe knobs (all default to the shipped v8 behaviour) ----
# ``NSA_V12_GRID``: launch ``mult * 28`` blocks, i.e. oversubscribe the 28 AIC so the
# hardware block dispatcher can dynamically balance the ragged per-task cost
# (per-task work is uniform-random in [1, SEL] pairs, so a static stride assignment is
# 8.7-9.9% imbalanced).
_NV12_GRID = int(os.environ.get("NSA_V12_GRID", "1"))
# ``NSA_V12_TRIM``: stop the pair loop at the causal bound. Slots at or past
# ``(limit - 1) // block_size + 1`` can never pass the ``start0 < limit`` guard, so this
# only removes provably dead iterations -- bit-identical output.
_NV12_TRIM = os.environ.get("NSA_V12_TRIM", "1") == "1"
# ``NSA_V12_HALF``: timing-only ablation -- gather half a block. Results are wrong on
# purpose; it measures the gather-DMA share of the runtime.
_NV12_HALF = os.environ.get("NSA_V12_HALF", "0") == "1"
# ``NSA_V12_ABL``: timing-only ablations of the shipped v8 schedule.
#   2  = drop the per-task epilogue (L0C drain + normalise + output store)
#   10 = drop the per-pair softmax
#   12 = drop both, i.e. leave only gather + the two gemms + the pipeline flags
# Results are wrong on purpose.
#   20 = move only half the key/value tile L1->L0 (tests whether the MTE1 path is the wall)
_NV12_ABL = int(os.environ.get("NSA_V12_ABL", "0"))
_NV12_NO_EPI = _NV12_ABL in (2, 12)
_NV12_NO_SOFTMAX = _NV12_ABL in (10, 12)


__all__ = ["AscendNSAFwdVarlenV12Kernel"]

# Stage count of the per-pair block gather pipeline.
_NSA_V12_STAGES = int(os.environ.get("NSA_V5_STAGES", "3"))
# Split the consumer chain into two stages (QK gemm | softmax + PV gemm).
_NSA_V12_SPLIT = os.environ.get("NSA_V5_SPLIT", "1") == "1"
# Keep the P@V product in L0C across a task's pairs (see ``nsa_varlen_v3``).
_NSA_V12_LCACC = os.environ.get("NSA_V5_LCACC", "1") == "1"
# Frozen-reference margin for the L0C accumulator, in score units.
_LCACC_MARGIN = float(os.environ.get("NSA_V5_MARGIN", "40"))

# The four manifest call configurations this implementation serves.
_CONFIGURATIONS = (
    (4, 8192, 16, 1, 64, 1, 32, True, 0.1, "float16"),
    (2, 8192, 16, 1, 64, 4, 32, True, 0.1, "float16"),
    (2, 8190, 16, 1, 64, 4, 32, False, 0.1, "float16"),
    (2, 1024, 32, 2, 128, 8, 32, True, 0.08838834764831845, "bfloat16"),
)


def _normalize_rows_unrolled(rows: int, width: int, dtype: str):
    """``nsa_common.normalize_cast_rows`` with the independent rows unrolled."""
    if rows <= 0 or width not in (VECTOR_LANES, 2 * VECTOR_LANES):
        raise ValueError("normalization requires positive rows and a width of 64 or 128")
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("normalization output must be float16 or bfloat16")

    @T.macro
    def macro(src, denominator, dst):
        with T.SimdVF():
            mask = T.simd.pset(32, "PAT_ALL")
            zero = T.simd.vdup(T.float32(0.0), "float32", mask)
            one = T.simd.vdup(T.float32(1.0), "float32", mask)
            for row in tuple(range(rows)):
                divisor = T.simd.vld(denominator[row], dist="BRC_B32")
                positive = T.simd.vcmps(divisor, T.float32(0.0), mask, op="gt")
                safe_divisor = T.simd.vsel(divisor, one, positive)
                for chunk in range(width // VECTOR_LANES):
                    values = T.simd.vld(src[row, chunk * VECTOR_LANES])
                    # Hardware SFU divide (1-2 ulp) instead of CANN's correctly-rounded
                    # software division: the result is packed to 16-bit right after, so the
                    # extra ulps are two orders of magnitude below the storage precision.
                    # Worth 1.11x on the ragged case (0.0996 -> 0.0893 ms): this
                    # normalisation runs once per task, i.e. 73 times per core.
                    normalized = T.simd.vdiv(values, safe_divisor, mask, precision="ftz_true")
                    normalized = T.simd.vsel(normalized, zero, positive)
                    converted = T.simd.vcvt(normalized, dtype, mask, round="ROUND_R", sat=False)
                    T.simd.vsts(
                        dst[row, chunk * VECTOR_LANES],
                        converted,
                        mask,
                        dist="PK_B32",
                        extent=VECTOR_LANES,
                    )

    return macro


def _make_nsa_varlen_v12_kernel(
    batch: int,
    tokens: int,
    heads: int,
    heads_kv: int,
    dim: int,
    selected_blocks: int,
    block_size: int,
    is_causal: bool,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """Consume each selected-slot prefix once, two blocks per pipeline iteration."""
    from contextlib import nullcontext

    assert (
        batch,
        tokens,
        heads,
        heads_kv,
        dim,
        selected_blocks,
        block_size,
        is_causal,
        scale,
        dtype,
    ) in _CONFIGURATIONS, "unified NSA supports only the four manifest call configurations"
    assert num_blocks > 0, "num_blocks must be positive"
    head_tile = 16
    vector_rows = 8
    pair_blocks = 2
    # One selected block spans ``block_size`` rows; a pair spans two of them.
    block_rows = block_size
    key_tile = pair_blocks * block_rows
    softmax_tile = VECTOR_LANES
    split = _NSA_V12_SPLIT and selected_blocks > 1
    kv_versions = max(3 if split else 2, _NSA_V12_STAGES) if selected_blocks > 1 else 1
    consumer_versions = 2 if split else 1
    tasks = tokens * heads_kv
    grid = min(num_blocks * _NV12_GRID, tasks)
    steps = (tasks + grid - 1) // grid
    lcacc = _NSA_V12_LCACC and selected_blocks > 1 and dtype == "bfloat16"
    normalize = _normalize_rows_unrolled(vector_rows, dim, dtype)
    # One packed store per 16 columns of the compact-NZ probability tile.
    probability_chunks = key_tile // 16

    @T.macro
    def softmax_simd(scores, maximum, alpha, block_sum, probabilities, valid, first):
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            one = T.simd.pset(32, "PAT_VL1")
            lanes = T.simd.vci(0, "int32")
            valid_mask = T.simd.vcmps(lanes, T.cast(valid, "int32"), full, op="lt")
            negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", full)
            store_mask = T.simd.pset(32, "PAT_VL16")
            # Per-lane ``(lane + 16) % 64``: applying it rotates the register by one
            # 16-element group, so the four packed stores read groups 0..3 in turn.
            rotate = T.simd.vand(
                T.reinterpret(T.simd.vci(16, "int32"), "uint32x64"),
                T.simd.vdup(T.uint32(63), "uint32", full),
                full,
            )
            margin = T.simd.vdup(T.float32(_LCACC_MARGIN), "float32", full)
            for row in range(vector_rows):
                score = T.simd.vld(scores[row, 0])
                scaled = T.simd.vmuls(score, scale, full)
                masked = T.simd.vsel(scaled, negative_infinity, valid_mask)
                block_max = T.simd.vdupv(T.simd.vcmax(masked, full), full)
                row_max = T.simd.alloc_var("float32")
                row_max = block_max
                if selected_blocks > 1:
                    if lcacc:
                        # Frozen reference: pinned above the first pair's max and reused by
                        # every later pair, so no rescale is needed and the P@V product can
                        # accumulate in L0C.
                        if first:
                            row_max = T.simd.vadd(block_max, margin, full)
                            T.simd.vsts(maximum[row], row_max, one, dist="ONEPT_B32", extent=1)
                        else:
                            row_max = T.simd.vld(maximum[row], dist="BRC_B32")
                    else:
                        if not first:
                            previous_max = T.simd.vld(maximum[row], dist="BRC_B32")
                            row_max = T.simd.vmax(previous_max, block_max, full)
                            factor = T.simd.vexpdif(previous_max, row_max, full)
                            T.simd.vsts(alpha[row], factor, one, dist="ONEPT_B32", extent=1)
                        T.simd.vsts(maximum[row], row_max, one, dist="ONEPT_B32", extent=1)
                probability = T.simd.vexpdif(masked, row_max, full)
                total = T.simd.vcadd(probability, full)
                T.simd.vsts(block_sum[row], total, one, dist="ONEPT_B32", extent=1)
                rotated = probability
                # ``tuple(range(...))`` and not ``range(...)``: the builder turns a bare
                # ``range`` into a *device* serial loop, and a vector value cannot cross one
                # (the rotation would be computed and dropped, storing group 0 four times).
                for chunk in tuple(range(probability_chunks)):
                    converted = T.simd.vcvt(
                        rotated, dtype, full, round="ROUND_R", sat=False, part=0
                    )
                    T.simd.vsts(
                        probabilities[row, chunk * 16],
                        converted,
                        store_mask,
                        dist="PK_B32",
                        extent=16,
                    )
                    if chunk + 1 < probability_chunks:
                        rotated = T.simd.vselr(rotated, rotate)

    @T.prim_func
    def main(
        q: T.Tensor((tokens, heads, dim), dtype),
        k: T.Tensor((tokens, heads_kv, dim), dtype),
        v: T.Tensor((tokens, heads_kv, dim), dtype),
        block_indices: T.Tensor((tokens, heads_kv, selected_blocks), "int32"),
        block_counts: T.Tensor((tokens, heads_kv), "int32"),
        offsets: T.Tensor((batch + 1,), "int32"),
        token_indices: T.Tensor((tokens, 2), "int32"),
        output: T.Tensor((tokens, heads, dim), dtype),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((head_tile, dim), dtype)
            k_l1 = T.alloc_l1((key_tile, dim), dtype)
            v_l1 = T.alloc_l1((key_tile, dim), dtype)
            p_l1 = T.alloc_l1((head_tile, key_tile), dtype)
            q_l0 = T.alloc_l0a((head_tile, dim), dtype)
            k_l0 = T.alloc_l0b((key_tile, dim), dtype)
            p_l0 = T.alloc_l0a((head_tile, key_tile), dtype)
            v_l0 = T.alloc_l0b((key_tile, dim), dtype)
            scores_l0c = T.alloc_l0c((head_tile, key_tile), "float32")
            value_l0c = T.alloc_l0c((head_tile, dim), "float32")
            # One selected block per AIV; ``dual_copy`` joins the two halves in L1.
            keys = T.alloc_shared((block_rows, dim), dtype)
            values = T.alloc_shared((block_rows, dim), dtype)
            scores = T.alloc_shared((vector_rows, softmax_tile), "float32")
            probabilities = T.alloc_shared((vector_rows + 1, key_tile), dtype)
            value_tile = T.alloc_shared((vector_rows, dim), "float32")
            result = T.alloc_shared((vector_rows, dim), dtype)
            block_maximum = T.alloc_shared((vector_rows,), "float32")
            block_sum = T.alloc_shared((vector_rows,), "float32")
            T.annotate_layout(
                {
                    probabilities: make_ascend_compact_nz_layout(probabilities),
                }
            )
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: kv_versions,
                    v_l1: kv_versions,
                    p_l1: 1,
                    q_l0: 1,
                    k_l0: consumer_versions,
                    p_l0: 1,
                    v_l0: consumer_versions,
                    scores_l0c: consumer_versions,
                    value_l0c: 1,
                    keys: kv_versions,
                    values: kv_versions,
                    scores: consumer_versions,
                    probabilities: 1,
                    value_tile: 1,
                    result: 1,
                    block_maximum: 1,
                    block_sum: 1,
                }
            )
            if selected_blocks > 1:
                maximum = T.alloc_shared((vector_rows,), "float32")
                denominator = T.alloc_shared((vector_rows,), "float32")
                numerator = T.alloc_shared((vector_rows, dim), "float32")
                alpha = T.alloc_shared((vector_rows,), "float32")
                T.annotate_buffer_versions({maximum: 1, denominator: 1, numerator: 1, alpha: 1})

            # Each core maintains its own scalar from the same immutable metadata.
            # Only SPU control writes it; no VF result is shared through a scalar.
            seen_epoch = T.alloc_var("int32", init=0)
            # Set while a finished task's value accumulator has not been drained yet.
            pending = T.alloc_var("int32", init=0)
            prev_token = T.alloc_var("int32", init=0)
            prev_head = T.alloc_var("int32", init=0)
            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    token = task // heads_kv
                    kv_head = task % heads_kv
                    head_start = kv_head * head_tile
                    request = token_indices[token, 0]
                    position = token_indices[token, 1]
                    begin = offsets[request]
                    limit = position + 1 if is_causal else offsets[request + 1] - begin
                    count = block_counts[token, kv_head]
                    # A slot whose block starts at or past ``limit`` can never pass the
                    # ``start0 < limit`` guard below, and the selection is ascending, so
                    # the valid slots are a prefix: clamping the trip count here removes
                    # only dead iterations (bit-identical output).
                    valid_bound = (limit - 1) // block_size + 1
                    selected = (
                        T.min(T.min(count, selected_blocks), valid_bound)
                        if _NV12_TRIM
                        else T.min(count, selected_blocks)
                    )
                    pairs = T.ceildiv(selected, pair_blocks)
                    seen_epoch = 0
                    T.copy(q[token, head_start : head_start + head_tile, :], q_l1)
                    T.copy(q_l1, q_l0)

                    for pair in (
                        T.Pipelined(
                            pairs,
                            num_stages=kv_versions,
                            annotations={"enable_offset": True},
                        )
                        if selected_blocks > 1
                        else T.serial(pairs)
                    ):
                        first_slot = pair * pair_blocks
                        second_slot = first_slot + 1
                        if first_slot < selected:
                            block0 = block_indices[token, kv_head, first_slot]
                            start0 = T.cast(block0, "int64") * block_size
                            if block0 >= 0 and start0 < limit:
                                # The pair's odd slot, absent on an odd-length tail.
                                block1 = T.if_then_else(
                                    second_slot < selected,
                                    block_indices[
                                        token, kv_head, T.min(second_slot, selected_blocks - 1)
                                    ],
                                    -1,
                                )
                                start1 = T.cast(block1, "int64") * block_size
                                valid0 = T.min(block_rows, limit - start0)
                                valid1 = T.if_then_else(
                                    block1 >= 0,
                                    T.max(0, T.min(block_rows, limit - start1)),
                                    0,
                                )
                                # Still one prefix of valid rows: a partial later block
                                # implies every earlier block of the task is complete.
                                valid = valid0 + valid1
                                # This AIV stages block ``sid`` of the pair into its own half.
                                my_block = T.if_then_else(sid == 0, block0, block1)
                                my_start = T.cast(my_block, "int64") * block_size
                                my_valid = T.max(
                                    0, T.min(block_rows, valid - sid * block_rows)
                                )
                                if _NV12_HALF:
                                    my_valid = T.min(my_valid, block_rows // 2)
                                with T.Stage(0) if selected_blocks > 1 else nullcontext():
                                    if my_valid > 0:
                                        load_start = begin + T.cast(my_start, "int32")
                                        T.copy(
                                            k[
                                                load_start : load_start + my_valid,
                                                kv_head,
                                                :,
                                            ],
                                            keys[:my_valid, :],
                                        )
                                        T.copy(
                                            v[
                                                load_start : load_start + my_valid,
                                                kv_head,
                                                :,
                                            ],
                                            values[:my_valid, :],
                                        )
                                    # Zero every row the pair does not fill: an absent or
                                    # partial slot leaves garbage in UB, and a garbage key
                                    # row times a zero probability is still a NaN the moment
                                    # the garbage bits are a NaN (so is a garbage V row).
                                    if my_valid < block_rows:
                                        with T.SimdVF():
                                            zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                                            zero = T.reinterpret(zero_bits, dtype + "x128")
                                            mask = T.simd.pset(
                                                16, "PAT_ALL" if dim == 128 else "PAT_VL64"
                                            )
                                            for row in T.serial(my_valid, block_rows):
                                                T.simd.vsts(
                                                    keys[row, 0],
                                                    zero,
                                                    mask,
                                                    dist="NORM_B16",
                                                    extent=dim,
                                                )
                                                T.simd.vsts(
                                                    values[row, 0],
                                                    zero,
                                                    mask,
                                                    dist="NORM_B16",
                                                    extent=dim,
                                                )
                                    T.dual_copy(keys, k_l1)
                                    T.dual_copy(values, v_l1)
                                with T.Stage(1) if selected_blocks > 1 else nullcontext():
                                    if _NV12_ABL == 20:
                                        T.copy(k_l1[: block_rows, :], k_l0[: block_rows, :])
                                        T.copy(v_l1[: block_rows, :], v_l0[: block_rows, :])
                                    else:
                                        T.copy(k_l1, k_l0)
                                        T.copy(v_l1, v_l0)
                                    T.gemm(
                                        q_l0,
                                        k_l0,
                                        scores_l0c,
                                        transpose_B=True,
                                        clear_accum=True,
                                    )
                                    T.dual_copy(scores_l0c, scores[:, :key_tile])
                                with (
                                    T.Stage(2)
                                    if split
                                    else (T.Stage(1) if selected_blocks > 1 else nullcontext())
                                ):
                                    if _NV12_DEFER_ON and lcacc and selected_blocks > 1:
                                        if pending == 1 and not _NV12_NO_EPI:
                                            # Drain + normalise + store of the *previous*
                                            # task, in the window where this task's gather is
                                            # done and its scores are still on the fixpipe.
                                            T.dual_copy(value_l0c, value_tile)
                                            normalize(value_tile, denominator, result)
                                            T.dual_copy(
                                                result,
                                                output[
                                                    prev_token,
                                                    prev_head : prev_head + head_tile,
                                                    :,
                                                ],
                                            )
                                            pending = 0
                                    if selected_blocks > 1:
                                        if _NV12_NO_SOFTMAX:
                                            pass
                                        elif seen_epoch == 0:
                                            softmax_simd(
                                                scores,
                                                maximum,
                                                alpha,
                                                block_sum,
                                                probabilities,
                                                valid,
                                                True,
                                            )
                                        else:
                                            softmax_simd(
                                                scores,
                                                maximum,
                                                alpha,
                                                block_sum,
                                                probabilities,
                                                valid,
                                                False,
                                            )
                                    elif _NV12_NO_SOFTMAX:
                                        pass
                                    else:
                                        softmax_simd(
                                            scores,
                                            block_maximum,
                                            block_maximum,
                                            block_sum,
                                            probabilities,
                                            valid,
                                            True,
                                        )
                                    T.dual_copy(probabilities[:vector_rows, :], p_l1)
                                    T.copy(p_l1, p_l0)
                                    T.gemm(
                                        p_l0,
                                        v_l0,
                                        value_l0c,
                                        transpose_B=False,
                                        # ``pair`` is the *loop* index, which the software
                                        # pipeliner has already advanced past this block, so the
                                        # "is this the first pair of the task" test has to read
                                        # the scalar the consumer stage itself maintains.
                                        clear_accum=(
                                            (seen_epoch == 0) if lcacc else True
                                        ),
                                    )
                                    if not lcacc:
                                        T.dual_copy(value_l0c, value_tile)
                                    if selected_blocks > 1:
                                        if seen_epoch == 0:
                                            with T.SimdVF():
                                                full = T.simd.pset(32, "PAT_ALL")
                                                one = T.simd.pset(32, "PAT_VL1")
                                                for h in range(vector_rows):
                                                    block_total = T.simd.vld(
                                                        block_sum[h], dist="BRC_B32"
                                                    )
                                                    T.simd.vsts(
                                                        denominator[h],
                                                        block_total,
                                                        one,
                                                        dist="ONEPT_B32",
                                                        extent=1,
                                                    )
                                                    for part in range(dim // VECTOR_LANES):
                                                        value = T.simd.vld(
                                                            value_tile[h, part * VECTOR_LANES]
                                                        )
                                                        T.simd.vsts(
                                                            numerator[h, part * VECTOR_LANES],
                                                            value,
                                                            full,
                                                        )
                                        else:
                                            with T.SimdVF():
                                                full = T.simd.pset(32, "PAT_ALL")
                                                one = T.simd.pset(32, "PAT_VL1")
                                                for h in range(vector_rows):
                                                    rescale = T.simd.vld(alpha[h], dist="BRC_B32")
                                                    block_total = T.simd.vld(
                                                        block_sum[h], dist="BRC_B32"
                                                    )
                                                    total = T.simd.alloc_var("float32")
                                                    total = T.simd.vld(
                                                        denominator[h], dist="BRC_B32"
                                                    )
                                                    if lcacc:
                                                        total = T.simd.vadd(
                                                            total, block_total, full
                                                        )
                                                    else:
                                                        T.simd.vmadd(
                                                            total, rescale, block_total, full
                                                        )
                                                    T.simd.vsts(
                                                        denominator[h],
                                                        total,
                                                        one,
                                                        dist="ONEPT_B32",
                                                        extent=1,
                                                    )
                                                    if not lcacc:
                                                        for part in range(dim // VECTOR_LANES):
                                                            value = T.simd.vld(
                                                                value_tile[h, part * VECTOR_LANES]
                                                            )
                                                            accumulated = T.simd.alloc_var(
                                                                "float32"
                                                            )
                                                            accumulated = T.simd.vld(
                                                                numerator[h, part * VECTOR_LANES]
                                                            )
                                                            T.simd.vmadd(
                                                                accumulated, rescale, value, full
                                                            )
                                                            T.simd.vsts(
                                                                numerator[h, part * VECTOR_LANES],
                                                                accumulated,
                                                                full,
                                                            )
                                    seen_epoch = 1

                    if _NV12_DEFER_ON and lcacc and selected_blocks > 1:
                        if seen_epoch == 0:
                            # A task with no valid block writes zeros in place: there is no
                            # accumulator to drain, so nothing to defer.
                            with T.SimdVF():
                                zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                                zero = T.reinterpret(zero_bits, dtype + "x128")
                                mask = T.simd.pset(16, "PAT_ALL" if dim == 128 else "PAT_VL64")
                                for row in range(vector_rows):
                                    T.simd.vsts(result[row, 0], zero, mask, dist="NORM_B16", extent=dim)
                            T.dual_copy(result, output[token, head_start : head_start + head_tile, :])
                        else:
                            # Hand the finished accumulator to the next task's pipeline.
                            prev_token = token
                            prev_head = head_start
                            pending = 1
                    else:
                        if seen_epoch == 0:
                            with T.SimdVF():
                                zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                                zero = T.reinterpret(zero_bits, dtype + "x128")
                                mask = T.simd.pset(16, "PAT_ALL" if dim == 128 else "PAT_VL64")
                                for row in range(vector_rows):
                                    T.simd.vsts(result[row, 0], zero, mask, dist="NORM_B16", extent=dim)
                        elif selected_blocks == 1:
                            if lcacc:
                                T.dual_copy(value_l0c, value_tile)
                            normalize(value_tile, block_sum, result)
                        elif lcacc:
                            # One fixpipe drain per task instead of one per pair.
                            T.dual_copy(value_l0c, value_tile)
                            normalize(value_tile, denominator, result)
                        else:
                            normalize(numerator, denominator, result)
                        T.dual_copy(result, output[token, head_start : head_start + head_tile, :])

            if _NV12_DEFER_ON and lcacc and selected_blocks > 1:
                if pending == 1 and not _NV12_NO_EPI:
                    T.dual_copy(value_l0c, value_tile)
                    normalize(value_tile, denominator, result)
                    T.dual_copy(
                        result,
                        output[prev_token, prev_head : prev_head + head_tile, :],
                    )

    return main


@functools.lru_cache(maxsize=64)
def _compile_nsa_varlen_v12_kernel(
    batch: int,
    tokens: int,
    heads: int,
    heads_kv: int,
    dim: int,
    selected_blocks: int,
    block_size: int,
    is_causal: bool,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    return tilelang.compile(
        _make_nsa_varlen_v12_kernel(
            batch,
            tokens,
            heads,
            heads_kv,
            dim,
            selected_blocks,
            block_size,
            is_causal,
            scale,
            dtype,
            num_blocks,
        ),
        target="ascend",
        out_idx=-1,
    )


class AscendNSAFwdVarlenV12Kernel(Kernel, NSAFwdInterface):
    """The in-tree NSA kernel consuming two selected blocks per pipeline iteration."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None
    preferred_over = frozenset({"ascend", "ascend-v3", "ascend-v5", "ascend-v8"})

    @classmethod
    def refusal(cls, call: NSACall) -> str | None:
        configuration = (
            call.batch,
            call.c_seq_len,
            call.heads,
            call.heads_kv,
            call.dim,
            call.selected_blocks,
            call.block_size,
            call.is_causal,
            call.scale,
            Kernel.dtype_to_str(call.dtype),
        )
        if configuration not in _CONFIGURATIONS:
            return "requires one of the four declared NSAVarlenFwdOp manifest call configurations"
        return super().refusal(call)

    def __init__(self, call: NSACall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        print(
            f"[routed] {type(self).__name__} grid_mult={_NV12_GRID} trim={_NV12_TRIM} "
            f"half={_NV12_HALF} abl={_NV12_ABL}",
            flush=True,
        )
        self._compiled = _compile_nsa_varlen_v12_kernel(
            call.batch,
            call.c_seq_len,
            call.heads,
            call.heads_kv,
            call.dim,
            call.selected_blocks,
            call.block_size,
            call.is_causal,
            call.scale,
            self.dtype_str,
            calibrated_cube_blocks(),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indices: torch.Tensor,
        block_counts: torch.Tensor,
        offsets: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.call.c_seq_len
        expected = (
            ("q", q, (tokens, self.call.heads, self.call.dim), self.dtype),
            ("k", k, (tokens, self.call.heads_kv, self.call.dim), self.dtype),
            ("v", v, (tokens, self.call.heads_kv, self.call.dim), self.dtype),
            (
                "block_indices",
                block_indices,
                (tokens, self.call.heads_kv, self.call.selected_blocks),
                torch.int32,
            ),
            ("block_counts", block_counts, (tokens, self.call.heads_kv), torch.int32),
            ("offsets", offsets, (self.call.batch + 1,), torch.int32),
            ("token_indices", token_indices, (tokens, 2), torch.int32),
        )
        check_inputs(self, expected)
        return self._compiled(*(tensor.contiguous() for _, tensor, _shape, _dtype in expected))



# Imported with the in-tree image unless ``NSA_V5=0``; the registry entry claims the
# in-tree key (and v3's) through ``preferred_over``, so this image takes the dispatch.
if os.environ.get("NSA_V5", "1") != "0":
    register_kernel_type("NSAVarlenFwdOp", "ascend-v12", AscendNSAFwdVarlenV12Kernel)
