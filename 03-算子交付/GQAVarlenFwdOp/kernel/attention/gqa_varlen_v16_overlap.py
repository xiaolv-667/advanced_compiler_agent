"""Ascend Grouped-Query Attention over packed variable-length requests.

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
    # Aggregate enough tokens so the Cube score tile's M dimension reaches 16
    # while staying inside one compiled specialization. For group in {2, 4, 8,
    # 16} this yields head_tile == 16; larger groups keep one token.
    token_tile = max(1, 16 // group) * _V16_TOKEN_MULT
    head_tile = token_tile * group
    sids = 2
    vector_rows = head_tile // sids
    rows_per_token = group
    tokens_per_aiv = token_tile // sids
    key_tile = _KEY_TILE
    softmax_tile = _SOFTMAX_TILE
    # Rows are enumerated at build time so the row loops below are unrolled: the
    # per-row chains (mask -> max -> exp -> sum -> convert) are independent of
    # each other and only an unrolled layout lets the scheduler interleave them.
    # With a runtime ``T.serial`` row loop each chain ran to completion before
    # the next started, exposing the full softmax latency (~1.4 ms on long4k).
    rows = tuple(range(vector_rows))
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

        ``valid_base`` is the first token's unclamped ``limit - start``; the
        per-row mask is ``min(key_tile, max(0, valid_base + token))`` for causal
        and independent of the token for bidirectional. Inactive rows (a token
        past ``seg_len``) reuse the last active token's limit so their lanes are
        still finite; they are never written back.
        """
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            one = T.simd.pset(32, "PAT_VL1")
            lanes = T.simd.vci(0, "int32")
            negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", full)
            for row in rows:
                active_token = T.min(first_token + (row // rows_per_token), seg_len - 1)
                if is_causal:
                    row_valid = T.min(key_tile, T.max(0, valid_base + active_token))
                elif has_right:
                    row_valid = T.min(key_tile, T.max(0, valid_base + active_token))
                else:
                    row_valid = T.min(key_tile, T.max(0, valid_base))
                # The tile spans two 64-lane registers: lanes hold keys [0, 64)
                # and [64, 128), so the high half compares against the limit
                # shifted by one register. A limit below the shift makes the
                # whole half invalid (upper) or valid (lower), as required.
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
                score_lo = T.simd.vld(scores[row, 0])
                score_hi = T.simd.vld(scores[row, softmax_tile])
                scaled_lo = T.simd.vmuls(score_lo, T.cast(score_scale, "float32"), full)
                scaled_hi = T.simd.vmuls(score_hi, T.cast(score_scale, "float32"), full)
                masked_lo = T.simd.vsel(scaled_lo, negative_infinity, valid_lo)
                masked_hi = T.simd.vsel(scaled_hi, negative_infinity, valid_hi)
                block_max = T.simd.vmax(
                    T.simd.vdupv(T.simd.vcmax(masked_lo, full), full),
                    T.simd.vdupv(T.simd.vcmax(masked_hi, full), full),
                    full,
                )
                row_max = T.simd.alloc_var("float32")
                row_max = block_max
                if not first:
                    previous_max = T.simd.vld(maximum[row], dist="BRC_B32")
                    row_max = T.simd.vmax(previous_max, block_max, full)
                    factor = T.simd.vexpdif(previous_max, row_max, full)
                    T.simd.vsts(alpha[row], factor, one, dist="ONEPT_B32", extent=1)
                T.simd.vsts(maximum[row], row_max, one, dist="ONEPT_B32", extent=1)
                probability_lo = T.simd.vexpdif(masked_lo, row_max, full)
                probability_hi = T.simd.vexpdif(masked_hi, row_max, full)
                total = T.simd.vcadd(
                    T.simd.vadd(probability_lo, probability_hi, full), full
                )
                T.simd.vsts(block_sum[row], total, one, dist="ONEPT_B32", extent=1)
                converted_lo = T.simd.vcvt(
                    probability_lo, dtype, full, round="ROUND_R", sat=False
                )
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
                row_max = T.simd.vld(maximum[row], dist="BRC_B32")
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

        for tile in T.Pipelined(
            loop_tiles,
            num_stages=2,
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
                    tile == 0,
                )
                T.dual_copy(probabilities[:vector_rows, :], p_l1)
                T.copy(p_l1, p_l0)
                T.gemm(
                    p_l0,
                    v_l0,
                    value_l0c,
                    transpose_B=False,
                    clear_accum=True,
                )
                T.dual_copy(value_l0c, value_tile)
                if tile == 0:
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        one = T.simd.pset(32, "PAT_VL1")
                        block_totals = T.simd.alloc_var("float32")
                        block_totals = T.simd.vld(block_sum[0])
                        T.simd.vsts(
                            denominator[0],
                            block_totals,
                            full,
                            dist="NORM_B32",
                            extent=softmax_tile,
                        )
                        for h in rows:
                            for part in T.serial(dim // 64):
                                value = T.simd.vld(value_tile[h, part * 64])
                                T.simd.vsts(
                                    numerator[h, part * 64],
                                    value,
                                    full,
                                    dist="NORM_B32",
                                    extent=64,
                                )
                else:
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        one = T.simd.pset(32, "PAT_VL1")
                        rescales = T.simd.alloc_var("float32")
                        rescales = T.simd.vld(alpha[0])
                        block_totals = T.simd.alloc_var("float32")
                        block_totals = T.simd.vld(block_sum[0])
                        totals = T.simd.alloc_var("float32")
                        totals = T.simd.vld(denominator[0])
                        T.simd.vmadd(totals, rescales, block_totals, full)
                        T.simd.vsts(
                            denominator[0],
                            totals,
                            full,
                            dist="NORM_B32",
                            extent=softmax_tile,
                        )
                        for h in rows:
                            rescale = T.simd.vld(alpha[h], dist="BRC_B32")
                            for part in T.serial(dim // 64):
                                value = T.simd.vld(value_tile[h, part * 64])
                                accumulated = T.simd.alloc_var("float32")
                                accumulated = T.simd.vld(
                                    numerator[h, part * 64]
                                )
                                T.simd.vmadd(accumulated, rescale, value, full)
                                T.simd.vsts(
                                    numerator[h, part * 64],
                                    accumulated,
                                    full,
                                    dist="NORM_B32",
                                    extent=64,
                                )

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
            if has_sinks:
                apply_sink(sink_shared, maximum, denominator, numerator)
            normalize(numerator, denominator, result)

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
        with T.MixedKernel(grid, sids=sids) as (bx, sid):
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
            keys = T.alloc_shared((key_tile // 2, dim), dtype)
            values = T.alloc_shared((key_tile // 2, dim), dtype)
            scores = T.alloc_shared((vector_rows, key_tile), "float32")
            probabilities = T.alloc_shared((vector_rows + 1, key_tile), dtype)
            value_tile = T.alloc_shared((vector_rows, dim), "float32")
            result = T.alloc_shared((vector_rows, dim), dtype)
            maximum = T.alloc_shared((vector_rows,), "float32")
            # The running denominator, the per-tile row sums and the rescale
            # factors live in full-width buffers so one vector op updates all
            # rows at once; only the first vector_rows lanes are meaningful.
            denominator = T.alloc_shared((softmax_tile,), "float32")
            numerator = T.alloc_shared((vector_rows, dim), "float32")
            block_sum = T.alloc_shared((softmax_tile,), "float32")
            alpha = T.alloc_shared((softmax_tile,), "float32")
            sink_shared = T.alloc_shared((group,), "float32")
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: 2,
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
    preferred_over = frozenset({"ascend"})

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


register_kernel_type("GQAVarlenFwdOp", "ascend-v16", AscendGQAVarlenFwdKernel)

# ``gqa_paged`` imports ``AscendGQAVarlenFwdKernel`` from *this* module and builds it
# directly, bypassing the registry. Importing the v2 image here registers it as
# "ascend-v2" (with ``preferred_over`` naming both "ascend" and "ascend-v16", so it also
# wins the varlen op's dispatch) and then re-exports its class under this module's name,
# so the paged op runs the same kernel every other caller gets. The "ascend-v16" key above
# still holds the class registered at import time, which keeps an in-process A/B between
# the two images possible.
import os as _os  # noqa: E402

# CVGQA_VARLEN_IMPL picks the packed-attention image this module hands out:
#   "v5" (default)         -> frozen reference + L0C accumulator (gqa_varlen_v5);
#   "v4"                   -> shared running max + peeled tile 0 (gqa_varlen_v4);
#   "v2"                   -> the 11-27 image, kept for a same-card A/B;
#   "v3"                   -> two-pass prototype;
#   "old"                  -> no import at all, so this module keeps both its registry key
#                             and the paged op. That is what an A/B measurement uses.
# Every non-"old" image is also re-exported under this module's name so ``gqa_paged``
# (which imports it directly) runs it.
# Default "v5f": varlen keeps the shipped v5 image (imported below, so the GQAVarlen
# dispatch is unchanged), while this module re-exports the v9 class with the tile-0 frozen
# reference -- which is the class `gqa_paged` imports directly for its prefill image.
# Rollback: CVGQA_VARLEN_IMPL=v5 (paged goes back to the online path, 3.12 ms).
_CVGQA_IMPL = _os.environ.get("CVGQA_VARLEN_IMPL", "v21p")
if _CVGQA_IMPL == "v6":
    from tileops.kernels.ascend.attention import gqa_varlen_v6 as _v6  # noqa: E402
    from tileops.kernels.ascend.attention.gqa_varlen_v6 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as AscendGQAVarlenFwdKernel,
    )
elif _CVGQA_IMPL == "v5f":
    from tileops.kernels.ascend.attention import gqa_varlen_v5 as _v5  # noqa: E402,F401
    from tileops.kernels.ascend.attention.gqa_varlen_v9 import (
        AscendGQAVarlenFwdKernel as _V9,
    )

    class AscendGQAVarlenFwdKernel(_V9):  # noqa: F811
        """v9 + the tile-0 frozen exponent reference; the paged op's default prefill image."""

        frozen_ref = True
        impl_tag = "v5f"

elif _CVGQA_IMPL == "v9":
    # v9 with the knob left to CVGQA_TILE0_REF (A/B arm of the frozen path on the varlen op).
    from tileops.kernels.ascend.attention import gqa_varlen_v9 as _v9  # noqa: E402
    from tileops.kernels.ascend.attention.gqa_varlen_v9 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as AscendGQAVarlenFwdKernel,
    )
elif _CVGQA_IMPL == "v20":
    # Adversarial-review copy of v5: env-gated experiment knobs (CVGQA_FASTDIV, CVGQA_ABL,
    # CVGQA_BLOCKS). Default knobs reproduce the shipped v5 image.
    from tileops.kernels.ascend.attention import gqa_varlen_v20_adv as _v20  # noqa: E402
    from tileops.kernels.ascend.attention.gqa_varlen_v20_adv import (  # noqa: E402
        AscendGQAVarlenFwdKernel as AscendGQAVarlenFwdKernel,
    )
elif _CVGQA_IMPL == "v21":
    # 3-stage Cube/Vector overlap experiment (v5 + stage split).
    from tileops.kernels.ascend.attention import gqa_varlen_v21 as _v21  # noqa: E402
    from tileops.kernels.ascend.attention.gqa_varlen_v21 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as AscendGQAVarlenFwdKernel,
    )
elif _CVGQA_IMPL == "v21p":
    # v21 (3-stage Cube/Vector overlap) for the varlen op, v9 (frozen tile-0) for paged:
    # paged is fp16 with max_share=1, its Vector side is ~2x heavier than varlen's, and the
    # 3-stage split measured +24% there (2.6165 -> 3.2568 ms). Same shape as "v5f".
    from tileops.kernels.ascend.attention import gqa_varlen_v21 as _v21  # noqa: E402,F401
    from tileops.kernels.ascend.attention.gqa_varlen_v9 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as _V9,
    )

    class AscendGQAVarlenFwdKernel(_V9):  # noqa: F811
        """v9 for every direct importer (paged); the varlen op dispatches to v21 instead."""

        frozen_ref = True
        impl_tag = "v21p"

elif _CVGQA_IMPL == "v30":
    # v30 = the paged image with v21's 3-stage split; the direct importer (paged) gets it.
    # Only worth it at CVGQA_PAGED_M128=0 (M=64), where L0A/L0C have the room to version.
    from tileops.kernels.ascend.attention import gqa_varlen_v21 as _v21  # noqa: E402,F401
    from tileops.kernels.ascend.attention import gqa_varlen_v30 as _v30  # noqa: E402,F401

    class AscendGQAVarlenFwdKernel(_v30.AscendGQAVarlenFwdKernel):  # noqa: F811
        """v30 for every direct importer (paged); the varlen op dispatches to v21 instead."""

        frozen_ref = True
        impl_tag = "v30"

elif _CVGQA_IMPL == "v25":
    # v25 = v21 + a 4th pipeline stage: the L0C->UB score drain gets a stage of its own, so
    # the softmax (one stage further back) no longer waits on it. varlen takes v25; paged
    # keeps v9, for the same reason as "v21p" (fp16 paged regresses under the split).
    from tileops.kernels.ascend.attention import gqa_varlen_v25 as _v25  # noqa: E402,F401
    from tileops.kernels.ascend.attention.gqa_varlen_v9 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as _V9,
    )

    class AscendGQAVarlenFwdKernel(_V9):  # noqa: F811
        """v9 for every direct importer (paged); the varlen op dispatches to v25 instead."""

        frozen_ref = True
        impl_tag = "v25"

elif _CVGQA_IMPL == "v23":
    # v23 = v21 + a deferred per-row denominator reduction. MEASURED REGRESSION (+8.9%),
    # kept as an env-gated record only; see gqa_varlen_v23's docstring.
    from tileops.kernels.ascend.attention import gqa_varlen_v23 as _v23  # noqa: E402,F401
    from tileops.kernels.ascend.attention.gqa_varlen_v9 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as _V9,
    )

    class AscendGQAVarlenFwdKernel(_V9):  # noqa: F811
        """v9 for every direct importer (paged); the varlen op dispatches to v23 instead."""

        frozen_ref = True
        impl_tag = "v23"

elif _CVGQA_IMPL == "v22":
    # v22 = v21 + 2-versioned `scores` (fixpipe/softmax overlap). Experiment only.
    from tileops.kernels.ascend.attention import gqa_varlen_v22 as _v22  # noqa: E402
    from tileops.kernels.ascend.attention.gqa_varlen_v22 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as AscendGQAVarlenFwdKernel,
    )
elif _CVGQA_IMPL == "v5":
    from tileops.kernels.ascend.attention import gqa_varlen_v5 as _v5  # noqa: E402
    from tileops.kernels.ascend.attention.gqa_varlen_v5 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as AscendGQAVarlenFwdKernel,
    )
elif _CVGQA_IMPL == "v4":
    from tileops.kernels.ascend.attention import gqa_varlen_v4 as _v4  # noqa: E402
    from tileops.kernels.ascend.attention.gqa_varlen_v4 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as AscendGQAVarlenFwdKernel,
    )
elif _CVGQA_IMPL == "v3":
    from tileops.kernels.ascend.attention import gqa_varlen_v3 as _v3  # noqa: E402
    from tileops.kernels.ascend.attention.gqa_varlen_v3 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as AscendGQAVarlenFwdKernel,
    )
elif _CVGQA_IMPL != "old":
    from tileops.kernels.ascend.attention import gqa_varlen_v2 as _v2  # noqa: E402
    from tileops.kernels.ascend.attention.gqa_varlen_v2 import (  # noqa: E402
        AscendGQAVarlenFwdKernel as AscendGQAVarlenFwdKernel,
    )
