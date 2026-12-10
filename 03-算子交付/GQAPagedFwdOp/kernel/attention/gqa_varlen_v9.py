"""Ascend Grouped-Query Attention over packed variable-length requests (v5).

One mixed Cube+Vector kernel serves ``GQAVarlenFwdOp`` for 16-bit Q/K/V with
causal (bottom-right aligned) or bidirectional masking. The packed request
boundaries stay runtime inputs, so one compiled specialization serves every
packing of a head shape; the grid is persistent and walks the token tasks.

The implementation mirrors ``nsa_varlen_unified.py`` / ``nsa_compressed_varlen.py``
but tiles the query dimension by *tokens* rather than by a single token's heads.
Each task attends a run of ``token_tile`` consecutive query tokens (all sharing one
KV head) to the contiguous KV range of that run, so a small GQA group (``group ==
heads // heads_kv``) still feeds the Cube an M=16 score tile. This amortizes each
K/V tile over ``token_tile`` tokens instead of one, which is the dominant win for
long prefill sequences. The two AIVs split the M rows; an even head group is
required, and ``token_tile`` is chosen so ``token_tile * group`` lands on 16.

Cross-request runs are rare but legal: a token tile that straddles a request
boundary is served as a sequence of same-request segments, each with its own KV
loop, so every packed layout stays correct.

The per-row online-softmax and value-accumulation loops are unrolled at build
time rather than left as runtime ``T.serial`` loops: the rows are independent,
and unrolling lets the scheduler interleave their dependency chains instead of
paying the full chain latency once per row.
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
    calibrated_cube_blocks,
    normalize_cast_rows,
)
from tileops.kernels.attention.call_spec import ATTENTION_DTYPES, AttentionCall, GQAVarlenFwdInterface
from tileops.kernels.kernel_base import Kernel, vector_aligned

__all__ = ["AscendGQAVarlenFwdKernel"]

# --- v16 big-M experiment knob (read once per process, before any compile) --
# V16_TOKEN_MULT multiplies the v15 tiling's token_tile: 1 keeps M = 16,
# 4 -> M = 64 (16 tokens/tile at group 4), 8 -> M = 128. A larger M amortises
# each K/V tile over more score rows (KV DRAM bytes per score scale as 1/M)
# and lifts the Cube MAC/byte ratio, at the cost of L0C/L0A/UB footprint.
_V16_TOKEN_MULT = int(os.environ.get("V16_TOKEN_MULT", "4"))

# KV rows consumed per score tile. A score tile is held as two SIMD registers of
# 64 float32 lanes each: a wider tile halves the number of pipeline steps, and
# with it the per-step flag/DMA overhead that dominates at this size.
_KEY_TILE = 128
# Width of the vector row space (one SIMD register): the running max, rescale
# factors and per-tile row sums store one element per score row here.
_SOFTMAX_TILE = 64
# Rows of one token that share a single running max. It is only an upper bound, so
# sharing is exact; 8 keeps the folded score registers (2 per row) inside the 24-slot
# VF stack. Set to 1 to fall back to the per-row scalar round trip.
_MAX_SHARE = int(os.environ.get("CVGQA_MAX_SHARE", "8"))
# Keep the P@V product in L0C across a task's KV tiles instead of draining every tile to UB
# and rescaling+accumulating it there. Rescaling is what forces the drain, and rescaling only
# exists because the online max may rise; freezing the first tile's row max as the reference
# for the whole task (plus a margin) removes that need, so one fixpipe drain per task replaces
# one per tile and the vector side drops its whole per-tile accumulate loop. Softmax is
# invariant to which reference the exponents are measured against, so this is the same
# arithmetic up to fp rounding. Same construction as the shipped ``nsa_varlen_v3`` image.
# bfloat16 only: its probability dtype shares fp32's exponent range, so a wide margin can
# never underflow it, while float16's smallest normal (6.1e-5) only tolerates ~9.
_L0C_ACC = os.environ.get("CVGQA_L0C", "1") == "1"
# Static exponent reference for the float16 image (empty = off). A fixed offset needs no
# predicate and no running max, so the whole online-softmax chain disappears; it is only valid
# while every scaled score stays inside float16's exp range (|score| < ~11) and the weights do
# not underflow (score - ref > ~-10), which is exactly what the gate checks.
_FP16_STATIC_REF = os.environ.get("CVGQA_FP16_STATIC_REF", "")
_TWOPASS = os.environ.get("CVGQA_TWOPASS", "0") == "1"
# Tile-0 reference (v9): one QK on the first tile the task sees, then each row's *masked* max over
# that tile plus a margin is frozen for the whole task. Every later tile only exponentiates
# (vexpdif is only defined for non-positive arguments), so the online-max chain -- vlds_brc + vmax
# + 2 vsts per row, plus the online path's 2 vsel -- disappears from all T-1 remaining tiles while
# the Cube still runs one pass over K. The margin must cover the spread of a row's max between tile
# 0 and the last tile; for unit-variance q/k the Gumbel scale is ~0.32, so 8 is ~25 sigma and stays
# inside fp16's window (exp(-8) = 3.4e-4 is a normal float16).
_TILE0_REF = os.environ.get("CVGQA_TILE0_REF", "0") == "1"
_TILE0_MARGIN = float(os.environ.get("CVGQA_TILE0_MARGIN", "6"))
# Debug-only: print the accumulated denominator / per-tile block sums from the device.
_SREF_DBG = os.environ.get("CVGQA_SREF_DBG", "0") == "1"
# Re-evaluation knob: fp16 L0C accumulation is only legal when the reference is frozen
# (tile-0 pass), because a frozen reference never has to rescale the L0C accumulator.
_L0C_FP16 = os.environ.get("CVGQA_L0C_FP16", "1") == "1"
# M=128 for the fp16 lcacc path: token_mult 4 -> 8 (head_tile 64 -> 128, rows/AIV 32 -> 64).
# L0A ends up exactly full (q_l0 32 + p_l0 32 = 64 KB), so this is an experiment knob only.
_PAGED_M128 = os.environ.get("CVGQA_PAGED_M128", "1") == "1"
# Two passes over the K/V range for the float16 image: pass 0 computes each row's *exact* max,
# pass 1 builds the probabilities against that fixed reference. The reference is then never
# rescaled, so pass 1 loses the whole online-max chain and the mask select (the mask goes into
# `vexpdif`), while the second QK pass costs +1/2 of the cube work -- which stays hidden behind
# the vector side. Exact for any input (unlike a static reference), see the note's accounting.

# Timing-only ablations (`noreduce` / `noscal` / `nopack`): drop a known instruction group from
# the per-row body so its share of the wall clock can be measured directly. The results are
# WRONG by construction; only the elapsed time means anything.
_ABL = os.environ.get("CVGQA_ABL", "")
# Rows-per-AIV multiplier for the frozen-reference path (see _make_gqa_varlen_kernel).
_MULT_LCACC = int(os.environ.get("CVGQA_MULT_LCACC", "8"))
# Stage count of the K/V pipeline. 2 ships; deeper is an experiment (the earlier rounds found
# deep pipelines negative on MLA, so this is measured, not assumed).
_PIPE_STAGES = int(os.environ.get("CVGQA_STAGES", "2"))
# Must cover the largest positive score difference a later tile can have and stay small
# enough that exp(-margin) is still a normal bf16 (>= 1.2e-38, i.e. margin <= ~87).
_L0C_MARGIN = float(os.environ.get("CVGQA_L0C_MARGIN", "40"))
# The frozen reference is a *static* constant instead of the first tile's row max: it has to sit
# above every scaled score the task can produce, because the exp primitive is only defined for
# non-positive arguments (see nsa_varlen_v3). 40 covers unit-variance q/k by a wide margin and
# keeps exp(-margin) a normal bf16 (>= 1.2e-38 needs margin <= ~87).


def _make_gqa_varlen_kernel(
    batch: int,
    heads: int,
    heads_kv: int,
    dim: int,
    is_causal: bool,
    sm_scale: "float | None",
    dtype: str,
    num_blocks: int,
    has_sinks: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    frozen: bool = False,
):
    """Build the persistent token/head-group program.

    ``total_q`` and ``total_kv`` stay dynamic so one build serves every packed
    length; ``batch``, the head shapes and the mask policy are specialization
    axes the op keys the kernel on.
    """
    assert heads_kv > 0 and heads % heads_kv == 0
    assert (heads // heads_kv) % 2 == 0, "an even head group keeps the AIV split uniform"
    assert dim in (64, 128)
    assert dtype in ("float16", "bfloat16")

    group = heads // heads_kv
    wl = window_size_left
    wr = window_size_right
    has_left = wl >= 0
    has_right = wr >= 0
    # A task's row block is what a per-row dependency chain is amortised over: doubling the
    # rows per AIV (M 64 -> 128, i.e. twice as many independent rows in flight) is what
    # actually buys time here, because the per-row chain (~33 cycles, 24 VF slots) dominates
    # and an extra instruction only costs ~1.66. The float16 image regresses 3x at M=128
    # (llama-8b 3.11 -> 9.24 ms: L0A/L0B end up exactly full), so the multiplier is a property
    # of the builder's frozen-reference path.

    static_value = float(_FP16_STATIC_REF) if _FP16_STATIC_REF != "" else 0.0
    fp16_lcacc = _L0C_FP16 and dtype == "float16" and not has_sinks and (
        _TILE0_REF or frozen
    )
    lcacc = _L0C_ACC and not has_sinks and (dtype == "bfloat16" or fp16_lcacc)
    two_pass = _TWOPASS and dtype == "float16" and not has_sinks and not lcacc
    tile0_ref = (
        (_TILE0_REF or frozen)
        and dtype == "float16"
        and not has_sinks
        and not two_pass
        and (not lcacc or fp16_lcacc)
    )
    static_ref = two_pass or (
        _FP16_STATIC_REF != "" and dtype == "float16" and not has_sinks and not lcacc
    ) or tile0_ref
    # Where the frozen reference comes from: pass 0's exact row maxes, a constant, or tile 0's
    # masked row max + margin.
    ref_from_buffer = two_pass or tile0_ref
    # The M multiplier stays a property of the *bfloat16* frozen-reference path: float16 at
    # M=128 measured 3x slower on llama-8b, so that combination is not taken here.
    # The M multiplier belongs to the *bf16* lcacc path; fp16 keeps M=64 unless CVGQA_PAGED_M128
    # asks for M=128 (L0A exactly full there -- an experiment, not a default).
    token_mult = (
        _MULT_LCACC
        if (lcacc and (dtype == "bfloat16" or _PAGED_M128))
        else _V16_TOKEN_MULT
    )
    # Aggregate enough tokens so the Cube score tile's M dimension reaches 16
    # while staying inside one compiled specialization. For group in {2, 4, 8,
    # 16} this yields head_tile == 16; larger groups keep one token.
    token_tile = max(1, 16 // group) * token_mult
    head_tile = token_tile * group
    sids = 2
    vector_rows = head_tile // sids
    rows_per_token = group
    tokens_per_aiv = token_tile // sids
    key_tile = _KEY_TILE
    softmax_tile = _SOFTMAX_TILE
    # The per-row state (running max, denominator, per-tile row sums, rescale factors) is a
    # dense vector with one lane per row, so it spans ceil(vector_rows / 64) SIMD registers.
    # At M=128 (64 rows/AIV) it happened to be exactly one register; M=256 needs two.
    state_lanes = max(softmax_tile, vector_rows)
    # Rows are enumerated at build time so the row loops below are unrolled: the
    # per-row chains (mask -> max -> exp -> sum -> convert) are independent of
    # each other and only an unrolled layout lets the scheduler interleave them.
    # With a runtime ``T.serial`` row loop each chain ran to completion before
    # the next started, exposing the full softmax latency (~1.4 ms on long4k).
    rows = tuple(range(vector_rows))
    # The running max only has to be an upper bound of a row's own max: softmax is
    # invariant to the subtracted constant, so one scalar can serve up to
    # ``_MAX_SHARE`` rows of the same token. Sharing matters because a per-row
    # running max costs a scalar-store-into-UB round trip per row (``vsts_1st``,
    # 12.7 cycles each on this AIV, versus 0.3~0.6 for a normal vector op), and
    # three of those per row were ~45% of the measured per-row cycle budget.
    # ``_MAX_SHARE`` is capped so the folded score registers still fit the 24-slot
    # VF stack; a geometry with a larger group falls back to one row per max.
    # Two constraints pin the share to "one whole token, when that is exactly 8 rows":
    #  * a vector store into UB must be 32-byte aligned, so a share below 8 lanes can only
    #    be written as the per-row scalar store (a 4-lane group dies with aivec 340);
    #  * a token whose rows split over *several* share groups is measurably wrong here
    #    (group=16 / dim=128 fails: ~50% of the elements, max abs 2.66; forcing share=1
    #    makes it pass), so multi-group tokens stay on the shipped per-row path until that
    #    is debugged. group=8 (the representative case) and group=4 (paged) are unaffected.
    max_share = _MAX_SHARE if rows_per_token == _MAX_SHARE else 1
    max_bases = tuple(range(0, vector_rows, max_share))
    # The causal/window limits are per token, so this AIV's rows group by token and the
    # mask chain is built once per group (see ``softmax_simd``). Listed at build time so a
    # geometry whose group does not divide the row block stays exact.
    token_rows = tuple(
        tuple(r for r in rows if r // rows_per_token == token)
        for token in range((vector_rows + rows_per_token - 1) // rows_per_token)
    )

    def max_groups_of(token_row_block: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        """Chunk one token's rows into the groups that share a running max."""
        return tuple(
            token_row_block[i : i + max_share]
            for i in range(0, len(token_row_block), max_share)
        )

    # Groups over the whole row block: when the share is wider than a token's row count a group
    # spans two tokens, so the loop below walks groups rather than tokens.
    all_max_groups = tuple(
        tuple(rows[i : i + max_share]) for i in range(0, vector_rows, max_share)
    )

    rows_of_max = {
        base: tuple(r for r in rows if base <= r < base + max_share)
        for base in max_bases
    }
    score_scale = dim**-0.5 if sm_scale is None else sm_scale
    total_q = T.dynamic("total_q")
    total_kv = T.dynamic("total_kv")
    num_token_tiles = T.ceildiv(total_q, token_tile)
    # Per-request tiles total at least ceil(total/token_tile) and at most
    # ceil(total/token_tile) + batch; over-allocate and let extra tasks skip.
    tasks = (num_token_tiles + batch) * heads_kv
    grid = num_blocks
    steps = T.ceildiv(tasks, grid)
    normalize = normalize_cast_rows(vector_rows, dim, dtype)

    @T.macro
    def softmax_simd(
        scores,
        maximum,
        alpha,
        block_sum,
        probabilities,
        valid_base,
        left_base,
        first_token,
        seg_len,
        first,
    ):
        """Fold one score tile into the running max, rescale factor and row sums.

        ``valid_base`` is the first token's unclamped ``limit - start``; the per-row mask
        is ``min(key_tile, max(0, valid_base + token))`` for causal and independent of the
        token for bidirectional. Inactive rows (a token past ``seg_len``) reuse the last
        active token's limit so their lanes are still finite; they are never written back.

        Two things keep the per-row instruction count down, and both matter because the
        vector side is ~70% of this kernel's time:

        * **The mask is per token, not per row.** Every one of the ``group`` rows of a
          token shares that token's causal and window limits, so the ``vcmps``/``pand``
          chain is built once per token and reused by its ``group`` rows. At the shipped
          geometries (group 4 or 8) that removes 6 of every 8 rows' mask work, and it
          needs no branch: the nesting is a build-time unroll, so register pressure and
          code size are unchanged.
        * **The running max is shared by ``max_share`` rows of the token.** It only has
          to be an upper bound (softmax is invariant to the subtracted constant), so one
          row group reads, updates and writes one scalar instead of one per row. The
          per-row form paid three ``vsts_1st`` scalar-UB stores per row; the shared form
          pays two vector stores per row group and keeps the rescale factor per row by
          splatting it across the group's lanes.
        * **There is no first-tile branch.** The caller seeds the running max with
          ``-inf`` and the numerator with zeros, which makes the first tile's rescale
          factor exactly ``exp(-inf - m) == 0`` and its accumulate ``0 * 0 + value``.
          Peeling tile 0 by initialisation removes one runtime ``if`` per row group from
          the emitted body (the v2 image still carried 96 of them per 32-row step).
        """
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            one = T.simd.pset(32, "PAT_VL1")
            lanes = T.simd.vci(0, "int32")
            negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", full)
            for token, token_row_block in enumerate(token_rows):
                active_token = T.min(first_token + token, seg_len - 1)
                if is_causal:
                    row_valid = T.min(key_tile, T.max(0, valid_base + active_token))
                elif has_right:
                    row_valid = T.min(key_tile, T.max(0, valid_base + active_token))
                else:
                    row_valid = T.min(key_tile, T.max(0, valid_base))
                upper_lo = T.simd.vcmps(
                    lanes, T.cast(row_valid, "int32"), full, op="lt"
                )
                upper_hi = T.simd.vcmps(
                    lanes, T.cast(row_valid - softmax_tile, "int32"), full, op="lt"
                )
                if has_left:
                    lowered = T.min(key_tile, T.max(0, left_base + active_token))
                    lower_lo = T.simd.vcmps(
                        lanes, T.cast(lowered, "int32"), full, op="ge"
                    )
                    lower_hi = T.simd.vcmps(
                        lanes, T.cast(lowered - softmax_tile, "int32"), full, op="ge"
                    )
                    valid_lo = T.simd.pand(upper_lo, lower_lo, full)
                    valid_hi = T.simd.pand(upper_hi, lower_hi, full)
                else:
                    valid_lo = upper_lo
                    valid_hi = upper_hi
                for max_rows in max_groups_of(token_row_block):
                    folded = []
                    group_max = T.simd.vdup(-T.infinity("float32"), "float32", full)
                    masked_rows = []
                    for row in max_rows:
                        score_lo = T.simd.vld(scores[row, 0])
                        score_hi = T.simd.vld(scores[row, softmax_tile])
                        if _ABL == "noscal":
                            scaled_lo = score_lo
                            scaled_hi = score_hi
                        else:
                            scaled_lo = T.simd.vmuls(
                                score_lo, T.cast(score_scale, "float32"), full
                            )
                            scaled_hi = T.simd.vmuls(
                                score_hi, T.cast(score_scale, "float32"), full
                            )
                        if lcacc or static_ref:
                            # ``vexpdif`` takes the mask itself, so the select is redundant:
                            # masked-out lanes come out 0 either way (the frozen reference path
                            # only needs the probabilities, never the masked scores).
                            masked_lo = scaled_lo
                            masked_hi = scaled_hi
                        else:
                            masked_lo = T.simd.vsel(
                                scaled_lo, negative_infinity, valid_lo
                            )
                            masked_hi = T.simd.vsel(
                                scaled_hi, negative_infinity, valid_hi
                            )
                        if lcacc or static_ref:
                            masked_rows.append((row, masked_lo, masked_hi))
                        if not (lcacc or static_ref):
                            # The online path is the only one that folds the tile max itself;
                            # lcacc/static_ref take the reference from UB, so this is dead code
                            # there (2 vmax/row of it).
                            folded.append((row, masked_lo, masked_hi))
                            group_max = T.simd.vmax(
                                group_max, T.simd.vmax(masked_lo, masked_hi, full), full
                            )
                    base = max_rows[0]
                    row_max = T.simd.alloc_var("float32")
                    if static_ref:
                        if ref_from_buffer:
                            row_max = T.simd.vld(maximum[base], dist="BRC_B32")
                        else:
                            row_max = T.simd.vdup(
                                T.float32(static_value), "float32", full
                            )
                    elif lcacc:
                        # Frozen reference: pinned once, on the task's first tile, a margin above
                        # that tile's row max, then reused by every later tile. Softmax is
                        # invariant to the reference, and sitting *above* the max keeps every
                        # exponent argument non-positive -- which is what the exp primitive
                        # assumes -- so the L0C accumulator never has to be rescaled.
                        margin = T.simd.vdup(T.float32(_L0C_MARGIN), "float32", full)
                        if first:
                            group_max = T.simd.vdup(-T.infinity("float32"), "float32", full)
                            for _row, _lo, _hi in masked_rows:
                                group_max = T.simd.vmax(
                                    group_max, T.simd.vmax(_lo, _hi, full), full
                                )
                            block_max = T.simd.vdupv(T.simd.vcmax(group_max, full), full)
                            row_max = T.simd.vadd(block_max, margin, full)
                            if len(max_rows) == 1:
                                T.simd.vsts(
                                    maximum[base],
                                    row_max,
                                    one,
                                    dist="ONEPT_B32",
                                    extent=1,
                                )
                            else:
                                T.simd.vsts(
                                    maximum[base],
                                    row_max,
                                    full,
                                    dist="NORM_B32",
                                    extent=len(max_rows),
                                )
                        else:
                            row_max = T.simd.vld(maximum[base], dist="BRC_B32")
                    else:
                        block_max = T.simd.vdupv(T.simd.vcmax(group_max, full), full)
                        previous_max = T.simd.vld(maximum[base], dist="BRC_B32")
                        row_max = T.simd.vmax(previous_max, block_max, full)
                        factor = T.simd.vexpdif(previous_max, row_max, full)
                        if len(max_rows) == 1:
                            # One scalar store per row, as the v2 image does.
                            T.simd.vsts(
                                alpha[base], factor, one, dist="ONEPT_B32", extent=1
                            )
                            T.simd.vsts(
                                maximum[base], row_max, one, dist="ONEPT_B32", extent=1
                            )
                        else:
                            T.simd.vsts(
                                alpha[base],
                                factor,
                                full,
                                dist="NORM_B32",
                                extent=len(max_rows),
                            )
                            T.simd.vsts(
                                maximum[base],
                                row_max,
                                full,
                                dist="NORM_B32",
                                extent=len(max_rows),
                            )

                    for row, masked_lo, masked_hi in (
                        folded if not (lcacc or static_ref) else masked_rows
                    ):
                        if lcacc or static_ref:
                            probability_lo = T.simd.vexpdif(masked_lo, row_max, valid_lo)
                            probability_hi = T.simd.vexpdif(masked_hi, row_max, valid_hi)
                        else:
                            probability_lo = T.simd.vexpdif(masked_lo, row_max, full)
                            probability_hi = T.simd.vexpdif(masked_hi, row_max, full)
                        if _ABL != "noreduce":
                            total = T.simd.vcadd(
                                T.simd.vadd(probability_lo, probability_hi, full), full
                            )
                            T.simd.vsts(
                                block_sum[row],
                                total,
                                one,
                                dist="ONEPT_B32",
                                extent=1,
                            )
                        converted_lo = T.simd.vcvt(
                            probability_lo, dtype, full, round="ROUND_R", sat=False
                        )
                        if _ABL != "nopack":
                            T.simd.vsts(
                                probabilities[row, 0],
                                converted_lo,
                                full,
                                dist="PK_B32",
                                extent=softmax_tile,
                            )
                        converted_hi = T.simd.vcvt(
                            probability_hi, dtype, full, round="ROUND_R", sat=False
                        )
                        T.simd.vsts(
                            probabilities[row, softmax_tile],
                            converted_hi,
                            full,
                            dist="PK_B32",
                            extent=softmax_tile,
                        )

    @T.macro
    def max_only_simd(scores, maximum, margin_value=0.0):
        """Pass 0: fold every tile's scores into each row's running max (no probabilities).

        Ten instructions per row: load two 64-lane halves, scale both, fold them, reduce across
        lanes and keep the running max in UB. The mask is *not* applied: including out-of-window
        keys only raises the reference, which softmax invariance allows and which stays inside
        the fp16 window as long as the row's own spread does (see the note).
        """
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            one = T.simd.pset(32, "PAT_VL1")
            margin = T.simd.vdup(T.float32(margin_value), "float32", full)
            for row in rows:
                score_lo = T.simd.vld(scores[row, 0])
                score_hi = T.simd.vld(scores[row, softmax_tile])
                scaled_lo = T.simd.vmuls(
                    score_lo, T.cast(score_scale, "float32"), full
                )
                scaled_hi = T.simd.vmuls(
                    score_hi, T.cast(score_scale, "float32"), full
                )
                block_max = T.simd.vdupv(
                    T.simd.vcmax(T.simd.vmax(scaled_lo, scaled_hi, full), full), full
                )
                previous = T.simd.vld(maximum[row], dist="BRC_B32")
                T.simd.vsts(
                    maximum[row],
                    T.simd.vadd(
                        T.simd.vmax(previous, block_max, full), margin, full
                    ),
                    one,
                    dist="ONEPT_B32",
                    extent=1,
                )

    @T.macro
    def apply_sink(sink_shared, maximum, denominator, numerator):
        """Fold each head's sink logit into the finished running max and denominator.

        ``m_new = max(m, sink)``, ``denominator = denominator * exp(m - m_new) +
        exp(sink - m_new)`` and the numerator is rescaled by ``exp(m - m_new)``, so
        the sink contributes denominator-only mass. A ``-inf`` sink keeps the row
        unchanged, a ``+inf`` sink sends the denominator to infinity (output zero),
        and an empty row (all-masked, ``denominator == 0``) stays zero regardless.
        """
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            one = T.simd.pset(32, "PAT_VL1")
            zero = T.simd.vdup(T.float32(0.0), "float32", full)
            for row in rows:
                sink = T.simd.vld(sink_shared[row % group], dist="BRC_B32")
                row_max = T.simd.vld(
                    maximum[(row // max_share) * max_share], dist="BRC_B32"
                )
                new_max = T.simd.vmax(row_max, sink, full)
                rescale = T.simd.vexpdif(row_max, new_max, full)
                sink_term = T.simd.vexpdif(sink, new_max, full)
                denom = T.simd.alloc_var("float32")
                denom = T.simd.vld(denominator[row], dist="BRC_B32")
                T.simd.vmadd(denom, rescale, sink_term, full)
                T.simd.vsts(denominator[row], denom, one, dist="ONEPT_B32", extent=1)
                for part in T.serial(dim // 64):
                    num = T.simd.alloc_var("float32")
                    num = T.simd.vld(numerator[row, part * 64])
                    T.simd.vmadd(num, rescale, zero, full)
                    T.simd.vsts(numerator[row, part * 64], num, full, dist="NORM_B32", extent=64)

    @T.macro
    def ref_tile0_simd(scores, maximum, valid_base, left_base, first_token, seg_len):
        """Freeze each row's reference from the task's first visible tile.

        The mask is built exactly as in ``softmax_simd`` (per token, reused by the token's
        ``group`` rows); the only output is ``maximum[base] = tile_max + margin`` per max group.
        """
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            one = T.simd.pset(32, "PAT_VL1")
            lanes = T.simd.vci(0, "int32")
            negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", full)
            margin = T.simd.vdup(T.float32(_TILE0_MARGIN), "float32", full)
            for token, token_row_block in enumerate(token_rows):
                active_token = T.min(first_token + token, seg_len - 1)
                if is_causal or has_right:
                    row_valid = T.min(key_tile, T.max(0, valid_base + active_token))
                else:
                    row_valid = T.min(key_tile, T.max(0, valid_base))
                upper_lo = T.simd.vcmps(lanes, T.cast(row_valid, "int32"), full, op="lt")
                upper_hi = T.simd.vcmps(
                    lanes, T.cast(row_valid - softmax_tile, "int32"), full, op="lt"
                )
                if has_left:
                    lowered = T.min(key_tile, T.max(0, left_base + active_token))
                    lower_lo = T.simd.vcmps(lanes, T.cast(lowered, "int32"), full, op="ge")
                    lower_hi = T.simd.vcmps(
                        lanes, T.cast(lowered - softmax_tile, "int32"), full, op="ge"
                    )
                    valid_lo = T.simd.pand(upper_lo, lower_lo, full)
                    valid_hi = T.simd.pand(upper_hi, lower_hi, full)
                else:
                    valid_lo = upper_lo
                    valid_hi = upper_hi
                for max_rows in max_groups_of(token_row_block):
                    group_max = T.simd.vdup(-T.infinity("float32"), "float32", full)
                    for row in max_rows:
                        scaled_lo = T.simd.vmuls(
                            T.simd.vld(scores[row, 0]),
                            T.cast(score_scale, "float32"),
                            full,
                        )
                        scaled_hi = T.simd.vmuls(
                            T.simd.vld(scores[row, softmax_tile]),
                            T.cast(score_scale, "float32"),
                            full,
                        )
                        group_max = T.simd.vmax(
                            group_max,
                            T.simd.vmax(
                                T.simd.vsel(scaled_lo, negative_infinity, valid_lo),
                                T.simd.vsel(scaled_hi, negative_infinity, valid_hi),
                                full,
                            ),
                            full,
                        )
                    base = max_rows[0]
                    reference = T.simd.vadd(
                        T.simd.vdupv(T.simd.vcmax(group_max, full), full), margin, full
                    )
                    if len(max_rows) == 1:
                        T.simd.vsts(
                            maximum[base], reference, one, dist="ONEPT_B32", extent=1
                        )
                    else:
                        T.simd.vsts(
                            maximum[base],
                            reference,
                            full,
                            dist="NORM_B32",
                            extent=len(max_rows),
                        )

    @T.macro
    def attend_segment(
        Q,
        K,
        V,
        CuQ,
        CuKV,
        Sinks,
        O,
        q_l1,
        q_l0,
        k_l1,
        k_l1p,
        v_l1,
        p_l1,
        k_l0,
        p_l0,
        v_l0,
        scores_l0c,
        value_l0c,
        keys,
        values,
        scores,
        probabilities,
        value_tile,
        result,
        maximum,
        denominator,
        numerator,
        block_sum,
        alpha,
        sink_shared,
        pos,
        position,
        seg_len,
        request,
        kv_head,
        head_start,
        sid,
    ):
        """Attend a same-request run of ``seg_len`` tokens to its visible KV range.

        All ``head_tile`` M rows are exercised every step: rows beyond
        ``seg_len * group`` duplicate the last token's query and are masked off,
        so a partial tile (a token tile that ends on a request boundary) keeps
        the Cube at full width without leaking into the following request.
        """
        q_begin = CuQ[request]
        q_len = CuQ[request + 1] - q_begin
        kv_begin = CuKV[request]
        kv_len = CuKV[request + 1] - kv_begin
        offset = kv_len - q_len

        # Load the run's query rows; inactive rows duplicate the last token.
        for i in T.serial(token_tile):
            src = pos + T.min(i, seg_len - 1)
            T.copy(Q[src, head_start : head_start + group, :], q_l1[i * group : (i + 1) * group, :])
        T.copy(q_l1, q_l0)

        if has_sinks:
            T.copy(Sinks[head_start : head_start + group], sink_shared)

        if is_causal:
            union_limit = T.max(0, position + offset + seg_len)
        elif has_right:
            union_limit = T.min(kv_len, T.max(0, position + offset + seg_len + wr))
        else:
            union_limit = kv_len

        if has_left:
            first_tile = T.max(0, position + offset - wl) // key_tile
        else:
            first_tile = 0
        loop_tiles = T.max(0, T.ceildiv(union_limit, key_tile) - first_tile)

        # Tile 0 is peeled by initialisation, not by a branch: seeding the running max
        # with -inf makes its rescale factor exp(-inf - m) == 0 and the numerator starts
        # at zero, so the first tile's accumulate is `numerator * 0 + value` exactly.
        if lcacc:
            seen_epoch = T.alloc_var("int32", init=0)
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            seed_max = T.simd.vdup(-T.infinity("float32"), "float32", full)
            seed_zero = T.simd.vdup(T.float32(0.0), "float32", full)
            for chunk in T.serial(state_lanes // softmax_tile):
                T.simd.vsts(
                    maximum[chunk * softmax_tile],
                    seed_max,
                    full,
                    dist="NORM_B32",
                    extent=softmax_tile,
                )
                T.simd.vsts(
                    denominator[chunk * softmax_tile],
                    seed_zero,
                    full,
                    dist="NORM_B32",
                    extent=softmax_tile,
                )
                T.simd.vsts(
                    block_sum[chunk * softmax_tile],
                    seed_zero,
                    full,
                    dist="NORM_B32",
                    extent=softmax_tile,
                )
            if not lcacc:
                for h in T.serial(vector_rows):
                    for part in T.serial(dim // 64):
                        T.simd.vsts(
                            numerator[h, part * 64],
                            seed_zero,
                            full,
                            dist="NORM_B32",
                            extent=64,
                        )

        if two_pass or tile0_ref:
            # Pass 0 only needs K, so it takes the plain contiguous load and lets the last tile
            # over-read into the next request (finite data; it can only raise the reference).
            for tile in T.Pipelined(
                loop_tiles if two_pass else T.min(loop_tiles, 1),
                num_stages=_PIPE_STAGES,
                annotations={"enable_offset": True},
            ):
                start = (first_tile + tile) * key_tile
                k_start = T.min(
                    T.cast(kv_begin + start, "int32"),
                    T.max(0, total_kv - key_tile),
                )
                if is_causal:
                    valid_base = position + offset + 1 - start
                elif has_right:
                    valid_base = T.min(kv_len, position + offset + 1 + wr) - start
                else:
                    valid_base = kv_len - start
                if has_left:
                    left_base = position + offset - wl - start
                else:
                    left_base = 0
                with T.Stage(0):
                    T.copy(K[k_start : k_start + key_tile, kv_head, :], k_l1p)
                with T.Stage(1):
                    T.copy(k_l1p, k_l0)
                    T.gemm(
                        q_l0,
                        k_l0,
                        scores_l0c,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    T.dual_copy(scores_l0c, scores[:, :key_tile])
                    if tile0_ref:
                        ref_tile0_simd(
                            scores,
                            maximum,
                            valid_base,
                            left_base,
                            sid * tokens_per_aiv,
                            seg_len,
                        )
                    else:
                        max_only_simd(scores, maximum, 0.0)

        for tile in T.Pipelined(
            loop_tiles,
            num_stages=_PIPE_STAGES,
            annotations={"enable_offset": True},
        ):
            start = (first_tile + tile) * key_tile
            load_valid = T.min(key_tile, union_limit - start)
            if is_causal:
                valid_base = position + offset + 1 - start
            elif has_right:
                valid_base = T.min(kv_len, position + offset + 1 + wr) - start
            else:
                valid_base = kv_len - start
            if has_left:
                left_base = position + offset - wl - start
            else:
                left_base = 0
            with T.Stage(0):
                if load_valid == key_tile:
                    load_start = T.cast(kv_begin + start, "int32")
                    T.copy(
                        K[load_start : load_start + key_tile, kv_head, :],
                        k_l1,
                    )
                    T.copy(
                        V[load_start : load_start + key_tile, kv_head, :],
                        v_l1,
                    )
                else:
                    local_start = sid * (key_tile // 2)
                    local_valid = T.max(
                        0, T.min(key_tile // 2, load_valid - local_start)
                    )
                    load_start = T.cast(kv_begin + start, "int32") + local_start
                    if local_valid < key_tile // 2:
                        with T.SimdVF():
                            zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                            zero = T.reinterpret(zero_bits, dtype + "x128")
                            mask = T.simd.pset(
                                16, "PAT_ALL" if dim == 128 else "PAT_VL64"
                            )
                            for row in T.serial(local_valid, key_tile // 2):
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
                    if local_valid > 0:
                        T.copy(
                            K[load_start : load_start + local_valid, kv_head, :],
                            keys[:local_valid, :],
                        )
                        T.copy(
                            V[load_start : load_start + local_valid, kv_head, :],
                            values[:local_valid, :],
                        )
                    T.dual_copy(keys, k_l1)
                    T.dual_copy(values, v_l1)
            with T.Stage(1):
                # The Cube works one 128-key sub-tile at a time (k_l0 is 32 KB, L0B is 64 KB),
                # while one pipeline step covers ``key_tile`` rows: that is what halves the
                # number of steps, and with them the per-step DMA/flag handshakes.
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
                softmax_simd(
                    scores,
                    maximum,
                    alpha,
                    block_sum,
                    probabilities,
                    valid_base,
                    left_base,
                    sid * tokens_per_aiv,
                    seg_len,
                    seen_epoch == 0 if lcacc else False,
                )
                T.dual_copy(probabilities[:vector_rows, :], p_l1)
                T.copy(p_l1, p_l0)
                T.gemm(
                    p_l0,
                    v_l0,
                    value_l0c,
                    transpose_B=False,
                    clear_accum=(seen_epoch == 0) if lcacc else True,
                )
                if not lcacc:
                    T.dual_copy(value_l0c, value_tile)
                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    for chunk in T.serial(state_lanes // softmax_tile):
                        offset = chunk * softmax_tile
                        block_totals = T.simd.alloc_var("float32")
                        block_totals = T.simd.vld(block_sum[offset])
                        totals = T.simd.alloc_var("float32")
                        totals = T.simd.vld(denominator[offset])
                        if lcacc or static_ref:
                            totals = T.simd.vadd(totals, block_totals, full)
                        else:
                            rescales = T.simd.alloc_var("float32")
                            rescales = T.simd.vld(alpha[offset])
                            T.simd.vmadd(totals, rescales, block_totals, full)
                        T.simd.vsts(
                            denominator[offset],
                            totals,
                            full,
                            dist="NORM_B32",
                            extent=softmax_tile,
                        )
                    for base in max_bases if not lcacc else ():
                        rescale = T.simd.vld(alpha[base], dist="BRC_B32")
                        for h in rows_of_max[base]:
                            for part in T.serial(dim // 64):
                                value = T.simd.vld(value_tile[h, part * 64])
                                accumulated = T.simd.alloc_var("float32")
                                accumulated = T.simd.vld(numerator[h, part * 64])
                                if static_ref:
                                    accumulated = T.simd.vadd(accumulated, value, full)
                                else:
                                    T.simd.vmadd(accumulated, rescale, value, full)
                                T.simd.vsts(
                                    numerator[h, part * 64],
                                    accumulated,
                                    full,
                                    dist="NORM_B32",
                                    extent=64,
                                )
                if lcacc:
                    seen_epoch = 1

        if _SREF_DBG:
            T.print(denominator[0], msg="SREF-den0")
            T.print(block_sum[0], msg="SREF-bs0")
            T.print(probabilities[0, 0], msg="SREF-P00")
            T.print(probabilities[0, 1], msg="SREF-P01")
            T.print(probabilities[0, 64], msg="SREF-P064")
            T.print(value_tile[0, 0], msg="SREF-VT00")
            T.print(numerator[0, 0], msg="SREF-NUM00")
            T.print(numerator[0, 1], msg="SREF-NUM01")
            T.print(result[0, 0], msg="SREF-RES00")
        if union_limit == 0:
            with T.SimdVF():
                zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                zero = T.reinterpret(zero_bits, dtype + "x128")
                mask = T.simd.pset(
                    16, "PAT_ALL" if dim == 128 else "PAT_VL64"
                )
                for row in rows:
                    T.simd.vsts(
                        result[row, 0], zero, mask, dist="NORM_B16", extent=dim
                    )
        else:
            if lcacc:
                # One fixpipe drain for the whole task instead of one per tile.
                T.dual_copy(value_l0c, value_tile)
            if has_sinks:
                apply_sink(sink_shared, maximum, denominator, numerator)
            normalize(value_tile if lcacc else numerator, denominator, result)

        if token_tile == 1:
            T.dual_copy(result, O[pos, head_start : head_start + head_tile, :])
        else:
            for j in T.serial(tokens_per_aiv):
                t = sid * tokens_per_aiv + j
                if t < seg_len:
                    T.copy(
                        result[j * group : (j + 1) * group, :],
                        O[pos + t, head_start : head_start + group, :],
                    )

    @T.prim_func
    def main(
        Q: T.Tensor((total_q, heads, dim), dtype),
        K: T.Tensor((total_kv, heads_kv, dim), dtype),
        V: T.Tensor((total_kv, heads_kv, dim), dtype),
        CuQ: T.Tensor((batch + 1,), "int32"),
        CuKV: T.Tensor((batch + 1,), "int32"),
        Sinks: T.Tensor((heads,), "float32"),
        O: T.Tensor((total_q, heads, dim), dtype),
    ):
        _alias_value_tile = lcacc and dim == key_tile
        _alias_result = dim == key_tile
        with T.MixedKernel(grid, sids=sids) as (bx, sid):
            q_l1 = T.alloc_l1((head_tile, dim), dtype)
            k_l1 = T.alloc_l1((key_tile, dim), dtype)
            # Pass 0 of the two-pass image stages K here so it does not share the versioned
            # buffer owned by the pass-1 pipeline.
            k_l1p = T.alloc_l1((key_tile, dim), dtype)
            v_l1 = T.alloc_l1((key_tile, dim), dtype)
            p_l1 = T.alloc_l1((head_tile, key_tile), dtype)
            q_l0 = T.alloc_l0a((head_tile, dim), dtype)
            k_l0 = T.alloc_l0b((key_tile, dim), dtype)
            p_l0 = T.alloc_l0a((head_tile, key_tile), dtype)
            v_l0 = T.alloc_l0b((key_tile, dim), dtype)
            scores_l0c = T.alloc_l0c((head_tile, key_tile), "float32")
            value_l0c = T.alloc_l0c((head_tile, dim), "float32")
            keys = T.alloc_shared((key_tile // 2, dim), dtype)
            values = T.alloc_shared((key_tile // 2, dim), dtype)
            scores = T.alloc_shared((vector_rows, key_tile), "float32")
            probabilities = T.alloc_shared((vector_rows + 1, key_tile), dtype)
            # Two UB residents are not needed at full size, and at M=256 (128 rows/AIV) their
            # 96 KB is exactly what keeps the row count from doubling:
            #   * ``value_tile`` only ever receives the single fixpipe drain that the
            #     frozen-reference path does *after* the K/V loop, by which point ``scores`` is
            #     dead -- so it aliases ``scores`` when the shapes agree (dim == key_tile).
            #   * ``result`` is only written after the loop, while ``probabilities`` is only used
            #     inside it -- so ``result`` aliases ``probabilities``.
            value_tile = T.alloc_shared(
                (1, dim) if _alias_value_tile else (vector_rows, dim), "float32"
            )
            result = T.alloc_shared(
                (1, dim) if _alias_result else (vector_rows, dim), dtype
            )
            maximum = T.alloc_shared((state_lanes,), "float32")
            # The running denominator, the per-tile row sums and the rescale
            # factors live in full-width buffers so one vector op updates all
            # rows at once; only the first vector_rows lanes are meaningful.
            denominator = T.alloc_shared((state_lanes,), "float32")
            # lcacc keeps the product in L0C, so this UB numerator is only needed by the
            # online-softmax path; at M=256 it would otherwise hold 64 KB of dead space.
            numerator = T.alloc_shared(
                (vector_rows, dim) if not lcacc else (1, dim), "float32"
            )
            block_sum = T.alloc_shared((state_lanes,), "float32")
            alpha = T.alloc_shared((state_lanes,), "float32")
            sink_shared = T.alloc_shared((group,), "float32")
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: 2,
                    k_l1p: 1,
                    v_l1: 2,
                    p_l1: 1,
                    q_l0: 1,
                    k_l0: 1,
                    p_l0: 1,
                    v_l0: 1,
                    scores_l0c: 1,
                    value_l0c: 1,
                    keys: 2,
                    values: 2,
                    scores: 1,
                    probabilities: 1,
                    value_tile: 1,
                    result: 1,
                    maximum: 1,
                    denominator: 1,
                    numerator: 1,
                    block_sum: 1,
                    alpha: 1,
                    sink_shared: 1,
                }
            )

            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    tile_id = task // heads_kv
                    kv_head = task % heads_kv
                    request = T.alloc_var("int32", init=0)
                    local = T.alloc_var("int32", init=tile_id)
                    found = T.alloc_var("int32", init=0)
                    for r in T.serial(batch):
                        if found == 0:
                            rtiles = T.ceildiv(CuQ[r + 1] - CuQ[r], token_tile)
                            if local >= rtiles:
                                local = local - rtiles
                                request = request + 1
                            else:
                                found = 1
                    if found == 1 and request < batch:
                        pos = CuQ[request] + local * token_tile
                        seg_end = T.min(pos + token_tile, CuQ[request + 1])
                        seg_len = seg_end - pos
                        if seg_len > 0:
                            head_start = kv_head * group
                            attend_segment(
                                Q,
                                K,
                                V,
                                CuQ,
                                CuKV,
                                Sinks,
                                O,
                                q_l1,
                                q_l0,
                                k_l1,
                                k_l1p,
                                v_l1,
                                p_l1,
                                k_l0,
                                p_l0,
                                v_l0,
                                scores_l0c,
                                value_l0c,
                                keys,
                                values,
                                scores,
                                probabilities,
                                scores if _alias_value_tile else value_tile,
                                probabilities if _alias_result else result,
                                maximum,
                                denominator,
                                numerator,
                                block_sum,
                                alpha,
                                sink_shared,
                                pos,
                                local * token_tile,
                                seg_len,
                                request,
                                kv_head,
                                head_start,
                                sid,
                            )

    return main


@functools.lru_cache(maxsize=64)
def _compile_gqa_varlen_kernel(
    batch: int,
    heads: int,
    heads_kv: int,
    dim: int,
    is_causal: bool,
    sm_scale: "float | None",
    dtype: str,
    num_blocks: int,
    has_sinks: bool,
    window_size_left: int,
    window_size_right: int,
    frozen: bool = False,
):
    return tilelang.compile(
        _make_gqa_varlen_kernel(
            batch,
            heads,
            heads_kv,
            dim,
            is_causal,
            sm_scale,
            dtype,
            num_blocks,
            has_sinks,
            window_size_left,
            window_size_right,
            frozen,
        ),
        target="ascend",
        out_idx=-1,
    )


class AscendGQAVarlenFwdKernel(Kernel, GQAVarlenFwdInterface):
    """Ascend 950 GQA varlen attention for 16-bit Q/K/V.

    Serves causal and bidirectional packed attention over even head groups, with
    head dimension 64 or 128. FP8, sliding windows, sinks, softcap and fused
    RoPE are refused for now.
    """

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None
    # v16 lives beside the v15 in-tree implementation and claims its key, so
    # the dispatch change stays out of the protected gqa_varlen.py body.
    # CVGQA_VARLEN_IMPL=old drops the claim so an in-process / same-card A/B can still
    # reach the v16 image; nothing else changes.
    # Off by default: the module is only imported when CVGQA_VARLEN_IMPL selects it, and
    # it refuses to outrank the shipped v2 image unless it is the selected one.
    # This is the shipped image: it claims dispatch over the general "ascend" one. The set may
    # only name keys registered in the same process, and the routing module registers exactly
    # these two before importing the selected image.
    preferred_over = frozenset({"ascend", "ascend-v16"})
    # Paged prefill image: freeze each row's exponent reference from the first visible tile
    # (only takes effect for float16, no sinks, no lcacc). The varlen op keeps the shipped
    # online path because its class leaves this False.
    frozen_ref: ClassVar[bool] = False

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        if call.dtype not in ATTENTION_DTYPES:
            return f"requires float16 or bfloat16, got {call.dtype}"
        if call.heads <= 0 or call.heads_kv <= 0 or call.heads % call.heads_kv != 0:
            return "requires heads a positive multiple of heads_kv"
        if (call.heads // call.heads_kv) % 2 != 0:
            return "requires an even query-head group"
        if call.dim not in (64, 128):
            return f"requires head dim 64 or 128, got {call.dim}"
        if call.softcap != 0.0:
            return "does not serve softcap"
        return super().refusal(call)

    def __init__(self, call: AttentionCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self._compiled = _compile_gqa_varlen_kernel(
            call.batch,
            call.heads,
            call.heads_kv,
            call.dim,
            call.is_causal,
            call.sm_scale,
            self.dtype_str,
            calibrated_cube_blocks(),
            call.has_sinks,
            call.window_size_left,
            call.window_size_right,
            frozen=type(self).frozen_ref,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        q_scale: torch.Tensor = None,
        k_scale: torch.Tensor = None,
        v_scale: torch.Tensor = None,
        rope_cos: torch.Tensor = None,
        rope_sin: torch.Tensor = None,
        sinks: torch.Tensor = None,
    ) -> torch.Tensor:
        self._require_devices(q=q, k=k, v=v)
        call = self.call
        fp8 = q.dtype == torch.float8_e4m3fn
        if fp8:
            if q_scale is None or k_scale is None or v_scale is None:
                raise ValueError(
                    f"{type(self).__name__}: FP8 requires q_scale, k_scale and v_scale"
                )
            if k.dtype != q.dtype or v.dtype != q.dtype:
                raise ValueError(
                    f"{type(self).__name__}: FP8 Q/K/V must share a dtype"
                )
        elif q.dtype != self.dtype or k.dtype != self.dtype or v.dtype != self.dtype:
            raise ValueError(
                f"{type(self).__name__}: expected {self.dtype}, got q={q.dtype} k={k.dtype} v={v.dtype}"
            )
        if tuple(q.shape[1:]) != (call.heads, call.dim):
            raise ValueError(
                f"{type(self).__name__}: q is {tuple(q.shape)}; this specialization "
                f"needs [*]x{call.heads}x{call.dim}"
            )
        if tuple(k.shape[1:]) != (call.heads_kv, call.dim):
            raise ValueError(
                f"{type(self).__name__}: k is {tuple(k.shape)}; this specialization "
                f"needs [*]x{call.heads_kv}x{call.dim}"
            )
        if tuple(v.shape[1:]) != (call.heads_kv, call.dim):
            raise ValueError(
                f"{type(self).__name__}: v is {tuple(v.shape)}; this specialization "
                f"needs [*]x{call.heads_kv}x{call.dim}"
            )
        if tuple(cu_seqlens_q.shape) != (call.batch + 1,) or cu_seqlens_q.dtype != torch.int32:
            raise ValueError(
                f"{type(self).__name__}: cu_seqlens_q must be int32 ({call.batch + 1},)"
            )
        if tuple(cu_seqlens_kv.shape) != (call.batch + 1,) or cu_seqlens_kv.dtype != torch.int32:
            raise ValueError(
                f"{type(self).__name__}: cu_seqlens_kv must be int32 ({call.batch + 1},)"
            )
        if sinks is not None:
            if sinks.dtype != torch.float32 or tuple(sinks.shape) != (call.heads,):
                raise ValueError(
                    f"{type(self).__name__}: sinks must be float32 ({call.heads},), "
                    f"got {sinks.dtype} {tuple(sinks.shape)}"
                )
            self._require_devices(sinks=sinks)
        if fp8:
            q = self._dequant(q, q_scale, cu_seqlens_q, True)
            k = self._dequant(k, k_scale, cu_seqlens_kv, False)
            v = self._dequant(v, v_scale, cu_seqlens_kv, False)
        if rope_cos is not None:
            q = self._rotate_input(q, cu_seqlens_q, cu_seqlens_kv, rope_cos, rope_sin, True)
            k = self._rotate_input(k, cu_seqlens_q, cu_seqlens_kv, rope_cos, rope_sin, False)
        sinks_arg = sinks if sinks is not None else torch.zeros(
            call.heads, dtype=torch.float32, device=q.device
        )
        return self._compiled(
            vector_aligned(q),
            vector_aligned(k),
            vector_aligned(v),
            cu_seqlens_q.contiguous(),
            cu_seqlens_kv.contiguous(),
            sinks_arg.contiguous(),
        )


    def _dequant(self, tensor, scale, cu, is_query):
        """Scale FP8 Q/K/V into this kernel's 16-bit dtype, per request and KV head."""
        call = self.call
        groups = call.heads // call.heads_kv
        lengths = torch.as_tensor(
            [int(cu[i + 1].item() - cu[i].item()) for i in range(call.batch)],
            device=tensor.device,
        )
        rows = torch.repeat_interleave(
            torch.arange(call.batch, device=tensor.device), lengths
        )
        if is_query:
            weights = scale.repeat_interleave(groups, dim=1)[rows]
        else:
            weights = scale[rows]
        return (tensor.float() * weights.unsqueeze(-1)).to(self.dtype)

    def _rotate_input(self, tensor, cu_q, cu_kv, cos, sin, is_query):
        """Rotate packed q or k in place-of-copy, matching the materialized reference."""
        call = self.call
        rotary_dim = call.rotary_dim or call.dim
        half = rotary_dim // 2
        dtype = tensor.dtype
        out = tensor.clone()
        cos_f = cos.float()
        sin_f = sin.float()
        for b in range(call.batch):
            q_len = int(cu_q[b + 1].item() - cu_q[b].item())
            kv_len = int(cu_kv[b + 1].item() - cu_kv[b].item())
            start = int(cu_q[b].item()) if is_query else int(cu_kv[b].item())
            end = int(cu_q[b + 1].item()) if is_query else int(cu_kv[b + 1].item())
            if end == start:
                continue
            positions = (
                torch.arange(kv_len - q_len, kv_len, device=tensor.device)
                if is_query
                else torch.arange(kv_len, device=tensor.device)
            )
            x = out[start:end].float()
            c = cos_f[positions][:, None, :]
            s = sin_f[positions][:, None, :]
            if call.rope_layout == "interleaved":
                even = x[..., 0:rotary_dim:2].clone()
                odd = x[..., 1:rotary_dim:2].clone()
                x[..., 0:rotary_dim:2] = even * c - odd * s
                x[..., 1:rotary_dim:2] = odd * c + even * s
            else:
                first = x[..., :half].clone()
                second = x[..., half:rotary_dim].clone()
                x[..., :half] = first * c - second * s
                x[..., half:rotary_dim] = second * c + first * s
            out[start:end] = x.to(dtype)
        return out


# v9 is a *paged-only* image: it deliberately does not claim the GQAVarlen registry key,
# so importing it from gqa_paged cannot change GQAVarlenFwdOp's dispatch.
