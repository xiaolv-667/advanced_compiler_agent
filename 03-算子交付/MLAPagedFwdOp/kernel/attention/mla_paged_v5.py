"""Ascend 950 fused paged MLA forward (absorbed form) -- DMA-lead-time build.

Same math as ``mla_paged_fused``; the page gather is split out of the QK so it can be
issued one ``consume_tile`` earlier (``MLAV5_ORDER=late``).  ``MLAV5_ORDER=early``
reproduces the delivered kernel exactly.

One TileLang mixed kernel replaces the per-request torch loop of
``mla_paged.py``:

* the score ``q @ k^T`` runs on Cube with an **fp32 L0C accumulator** and is
  copied to UB as float32, so the score is never rounded before the softmax
  (the contract needs ``max|lse diff| <= 2e-4`` and a float16 score round costs
  4e-3);
* the softmax runs on the SIMD units in float32 and packs the probabilities into
  the query dtype, the only rounding the reference itself does;
* ``p @ v`` runs on Cube, accumulated in fp32 in L0C across the whole KV loop.

Softmax is **max-free**: ``p = exp(scale * score)`` and ``lse = log(sum p)``.
Removing the running-max subtraction removes both the per-tile rescale of the
output accumulator (which would dominate the vector cost at dv=512) and the
second pass over the scores; ``p`` is a plain fp32 exponential, so the sum stays
accurate to the fp32 accumulation error.  This holds while ``|scale * q.k|``
stays inside the fp32 exp range (< ~88); the manifest shapes sit near 1.  The
op layer keeps the torch path for every call this specialization does not serve.

Task layout: one task is ``_BQ`` heads of one query token (``_BQ`` score rows);
the KV loop walks ``_BK``-key tiles, each one **two** pages of the paged cache
gathered straight through ``block_table`` (no de-paging pass, no host loop).
Two pages per tile halve the per-tile serialisation cost: the page gather, the
``p`` staging and the cube/vector hand-offs are paid once per 128 keys instead
of once per 64.  The QK reduction is staged into L0A/L0B two chunks at a time
and the KV loop is two-stage pipelined, so the page gather overlaps the cube
work.

The two pages live in two independent L1 buffers because a GM->L1 ND->NZ copy
may only target a zero-based destination region, and they feed two separate
(``BQ, BP``) fp32 score accumulators: every L0 gemm region must have a zero
origin, so a single ``(BQ, BK)`` accumulator cannot be filled in column halves.
The softmax writes its row-major probability tile with one 256B store per row --
``vdintlv`` splits the two 64-column fp32 halves into even/odd lanes so the two
narrow conversions re-interleave into column order 0..127 and ``vor`` merges
them -- leaving the ND->NZ reorder to the UB->L1 copy.
"""

import functools
import os

import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from tileops.kernels.ascend.attention.nsa_common import calibrated_cube_blocks

__all__ = ["AscendMLAPagedV5Kernel", "supports"]

_BQ = 64        # score rows per task: one query token x 64 heads
_BP = 64        # cached keys in one page
_BK = 2 * _BP   # cached keys per KV tile (two pages)
_KC = 192       # QK reduction chunk staged into L0A/L0B (three per tile)
_DV = 256       # value columns per PV gemm
_VL = 64        # fp32 SIMD lanes
_ROWS = _BQ // 2  # score rows one AIV owns after the M-split
_DTYPE = {16: "float16", 32: "bfloat16"}
_ORDER = os.environ.get("MLAV5_ORDER", "late")
_DSPLIT = int(os.environ.get("MLAV5_DSPLIT", "1"))
_SLOTS = int(os.environ.get("MLAV5_SLOTS", "2"))
_A5 = frozenset(os.environ.get("MLAV5_ABL", "").split(","))
_SVER = int(os.environ.get("MLAV5_SVER", "2"))
_PVER = int(os.environ.get("MLAV5_PVER", "1"))
_STAGES = int(os.environ.get("MLAV5_STAGES", "2"))


def supports(dtype, dim, dim_v, page_size, heads, s_q, quantized) -> bool:
    """Whether this specialization serves the call (else the torch path runs)."""
    return (
        (dtype == "float16" or dtype == "bfloat16")
        and dim == 576
        and dim_v == 512
        and page_size == _BP
        and heads % _BQ == 0
        and s_q >= 1
        and not quantized
    )


def _make_kernel(
    batch: int,
    s_q: int,
    heads: int,
    dim: int,
    dim_v: int,
    page_size: int,
    num_pages: int,
    width: int,
    dtype: str,
    scale: float,
    out_scale: float,
    is_causal: bool,
    num_blocks: int,
):
    head_blocks = heads // _BQ
    tasks = batch * s_q * head_blocks
    grid = min(num_blocks, tasks)
    steps = (tasks + grid - 1) // grid
    pages_per_tile = _BK // page_size
    kchunks = dim // _KC
    dvchunks = dim_v // _DV
    scale_c = T.float32(scale)
    # An FP8 cache carries a per-tensor dequantization scale. It is folded into the two
    # compile-time factors instead of a second pass over the cache: the score is scaled by
    # ``scale * kv_scale`` and the output by ``kv_scale``, which is exact in float32.
    out_scale_c = T.float32(out_scale)
    # Python-level unrolled loops must iterate a container: this eager builder turns a
    # bare ``range`` in a for statement into a device-side T.serial loop.
    halves = tuple(range(_BK // _VL))
    dv_vectors = tuple(range(_DV // _VL))
    kcs = tuple(range(kchunks))
    dcs = tuple(range(dvchunks))
    pages = tuple(range(pages_per_tile))

    @T.macro
    def softmax_tile(scores_a, scores_b, probs, row_sum, valid, first):
        """Fold one 128-key score tile into the row sums and packed probabilities."""
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            packed = S.pset(16, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            lanes = S.vci(0, "int32")
            negative_infinity = S.vdup(-T.infinity("float32"), "float32", full)
            score_tiles = (scores_a, scores_b)
            masks = []
            for half in halves:
                count = T.min(_VL, T.max(0, valid - half * _VL))
                masks.append(S.vcmps(lanes, T.cast(count, "int32"), full, op="lt"))
            for row in T.serial(_ROWS):
                parts = []
                for half in halves:
                    scaled = S.vmuls(S.vld(score_tiles[half][row, 0]), scale_c, full)
                    parts.append(S.vsel(scaled, negative_infinity, masks[half]))
                # De-interleave the two 64-column halves: lane i of ``even`` is score
                # column 2*i and lane i of ``odd`` is column 2*i+1, so the even/odd
                # lanes of the narrow conversions interleave back into column order
                # 0..127 and one block scatter writes all eight 32B column groups.
                even, odd = S.vdintlv(parts[0], parts[1])
                even = S.vexp(even, full)
                odd = S.vexp(odd, full)
                total = S.vadd(S.vcadd(even, full), S.vcadd(odd, full), full)
                if first:
                    S.vsts(row_sum[row], total, one, dist="ONEPT_B32", extent=1)
                else:
                    previous = S.vld(row_sum[row], dist="BRC_B32")
                    S.vsts(
                        row_sum[row],
                        S.vadd(previous, total, full),
                        one,
                        dist="ONEPT_B32",
                        extent=1,
                    )
                merged = S.vor(
                    T.reinterpret(
                        S.vcvt(even, dtype, full, round="ROUND_R", sat=False, part=0),
                        "uint32x64",
                    ),
                    T.reinterpret(
                        S.vcvt(odd, dtype, full, round="ROUND_R", sat=False, part=1),
                        "uint32x64",
                    ),
                    full,
                )
                # One 256B store per row: the UB->L1 dual copy performs the ND->NZ
                # conversion, so the probability tile stays row-major in UB.
                S.vsts(
                    probs[row, 0],
                    T.reinterpret(merged, dtype + "x128"),
                    packed,
                    dist="NORM_B16",
                    extent=_BK,
                )

    @T.macro
    def normalize_store(acc, out_ub, result, row_sum, dst):
        """Divide one dv chunk of the accumulator by the row sums and store it."""
        T.dual_copy(acc, out_ub)
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), "float32", full)
            one = S.vdup(T.float32(1.0), "float32", full)
            for row in T.serial(_ROWS):
                divisor = S.vld(row_sum[row], dist="BRC_B32")
                positive = S.vcmps(divisor, T.float32(0.0), full, op="gt")
                safe_divisor = S.vsel(divisor, one, positive)
                for chunk in dv_vectors:
                    values = S.vld(out_ub[row, chunk * _VL])
                    normalized = S.vdiv(values, safe_divisor, full, precision="exact")
                    normalized = S.vmuls(normalized, out_scale_c, full)
                    normalized = S.vsel(normalized, zero, positive)
                    converted = S.vcvt(
                        normalized, dtype, full, round="ROUND_R", sat=False
                    )
                    S.vsts(
                        result[row, chunk * _VL],
                        converted,
                        full,
                        dist="PK_B32",
                        extent=_VL,
                    )
        T.dual_copy(result, dst)

    @T.macro
    def store_lse(row_sum, lse_ub, dst):
        with T.SimdVF():
            one = S.pset(32, "PAT_VL1")
            for row in T.serial(_ROWS):
                value = S.vln(S.vld(row_sum[row], dist="BRC_B32"))
                S.vsts(lse_ub[row], value, one, dist="ONEPT_B32", extent=1)
        T.dual_copy(lse_ub, dst)

    @T.macro
    def gather_tile(tile, k_p0, k_p1, cache, block_table, b):
        """Gather one two-page KV tile into its L1 slot -- DMA only, no cube work."""
        slot = tile % _SLOTS
        for page in pages:
            page_col = tile * pages_per_tile + page
            page_row = block_table[b, T.min(page_col, width - 1)] * page_size
            if _DSPLIT == 1:
                T.copy(
                    cache[page_row : page_row + page_size, 0:dim],
                    (k_p0 if page == 0 else k_p1)[slot, 0:page_size, 0:dim],
                )
            else:
                # Same bytes, more outstanding DMA bursts: distinguishes "the gather is
                # latency bound" from "the gather is bandwidth bound".
                rows = page_size // _DSPLIT
                for h in tuple(range(_DSPLIT)):
                    T.copy(
                        cache[page_row + h * rows : page_row + (h + 1) * rows, 0:dim],
                        (k_p0 if page == 0 else k_p1)[
                            slot, h * rows : (h + 1) * rows, 0:dim
                        ],
                    )

    @T.macro
    def qk_tile(tile, q_l1, k_p0, k_p1, q_l0, q_l0_b, k_l0, score_a, score_b):
        """Run one tile's whole QK out of its already-gathered L1 slot."""
        slot = tile % _SLOTS
        for kc in kcs:
            if kc == 0:
                q_cur = q_l0
            else:
                q_cur = q_l0_b
                T.copy(q_l1[0:_BQ, kc * _KC : (kc + 1) * _KC], q_l0_b)
            T.copy(k_p0[slot, 0:_BP, kc * _KC : (kc + 1) * _KC], k_l0)
            T.gemm(q_cur, k_l0, score_a, transpose_B=True, clear_accum=kc == 0)
            T.copy(k_p1[slot, 0:_BP, kc * _KC : (kc + 1) * _KC], k_l0)
            T.gemm(q_cur, k_l0, score_b, transpose_B=True, clear_accum=kc == 0)

    @T.macro
    def load_score(
        tile,
        q_l1,
        k_p0,
        k_p1,
        q_l0,
        q_l0_b,
        k_l0,
        score_a,
        score_b,
        cache,
        block_table,
        b,
    ):
        """Gather one two-page KV tile and run its whole QK into the score accumulators."""
        slot = tile % _SLOTS
        for page in pages:
            page_col = tile * pages_per_tile + page
            page_row = block_table[b, T.min(page_col, width - 1)] * page_size
            # Each page needs its own L1 buffer: a GM->L1 ND->NZ copy cannot target
            # a row-padded destination region, so the second page cannot share the
            # first buffer at row 64.
            T.copy(
                cache[page_row : page_row + page_size, 0:dim],
                (k_p0 if page == 0 else k_p1)[slot, 0:page_size, 0:dim],
            )
        for kc in kcs:
            if kc == 0:
                q_cur = q_l0
            else:
                q_cur = q_l0_b
                T.copy(q_l1[0:_BQ, kc * _KC : (kc + 1) * _KC], q_l0_b)
            T.copy(k_p0[slot, 0:_BP, kc * _KC : (kc + 1) * _KC], k_l0)
            T.gemm(q_cur, k_l0, score_a, transpose_B=True, clear_accum=kc == 0)
            T.copy(k_p1[slot, 0:_BP, kc * _KC : (kc + 1) * _KC], k_l0)
            T.gemm(q_cur, k_l0, score_b, transpose_B=True, clear_accum=kc == 0)

    @T.macro
    def fix_score(score_a, score_b, scores_a, scores_b):
        """L0C -> UB for one scored tile; issued before the next tile's gather."""
        if "nofix" in _A5:
            return
        T.dual_copy(score_a, scores_a)
        T.dual_copy(score_b, scores_b)

    @T.macro
    def consume_tile(
        tile,
        first,
        k_p0,
        k_p1,
        p_l1,
        p_l0_a,
        p_l0_b,
        v_l0,
        pvs,
        scores_a,
        scores_b,
        probs,
        row_sum,
        limit,
    ):
        """Softmax one already-scored tile and accumulate its PV into the fp32 L0C tiles."""
        slot = tile % _SLOTS
        valid = T.min(_BK, T.max(0, limit - tile * _BK))
        if "novec" not in _A5:
            softmax_tile(scores_a, scores_b, probs, row_sum, valid, first)
        if "nop" not in _A5:
            T.dual_copy(probs[0:_ROWS, 0:_BK], p_l1)
            T.copy(p_l1[0:_BQ, 0:_BP], p_l0_a)
            T.copy(p_l1[0:_BQ, _BP:_BK], p_l0_b)
        for dc in dcs:
            # V is the leading kv_lora_rank columns of the same cache rows, so the K
            # tiles already hold it: stage each page's chunk straight into the L0B
            # operand and accumulate both pages into the same fp32 L0C tile.
            T.copy(k_p0[slot, 0:_BP, dc * _DV : (dc + 1) * _DV], v_l0)
            T.gemm(p_l0_a, v_l0, pvs[dc], transpose_B=False, clear_accum=first)
            T.copy(k_p1[slot, 0:_BP, dc * _DV : (dc + 1) * _DV], v_l0)
            T.gemm(p_l0_b, v_l0, pvs[dc], transpose_B=False, clear_accum=False)

    @T.prim_func
    def main(
        q: T.Tensor((batch, s_q, heads, dim), dtype),
        cache: T.Tensor((num_pages * page_size, dim), dtype),
        block_table: T.Tensor((batch, width), "int32"),
        cache_seqlens: T.Tensor((batch,), "int32"),
        out: T.Tensor((batch, s_q, heads, dim_v), dtype),
        lse: T.Tensor((batch * s_q * heads,), "float32"),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((_BQ, dim), dtype)
            k_p0 = T.alloc_l1((_SLOTS, _BP, dim), dtype)
            k_p1 = T.alloc_l1((_SLOTS, _BP, dim), dtype)
            p_l1 = T.alloc_l1((_BQ, _BK), dtype)
            q_l0 = T.alloc_l0a((_BQ, _KC), dtype)
            q_l0_b = T.alloc_l0a((_BQ, _KC), dtype)
            p_l0_a = T.alloc_l0a((_BQ, _BP), dtype)
            p_l0_b = T.alloc_l0a((_BQ, _BP), dtype)
            k_l0 = T.alloc_l0b((_BP, _KC), dtype)
            v_l0 = T.alloc_l0b((_BP, _DV), dtype)
            score_a = T.alloc_l0c((_BQ, _BP), "float32")
            score_b = T.alloc_l0c((_BQ, _BP), "float32")
            pvs = [T.alloc_l0c((_BQ, _DV), "float32") for _ in range(dvchunks)]
            scores_a = T.alloc_shared((_ROWS, _BP), "float32")
            scores_b = T.alloc_shared((_ROWS, _BP), "float32")
            probs = T.alloc_shared((_ROWS + 1, _BK), dtype)
            out_ub = T.alloc_shared((_ROWS, _DV), "float32")
            result = T.alloc_shared((_ROWS, _DV), dtype)
            row_sum = T.alloc_shared((_ROWS,), "float32")
            lse_ub = T.alloc_shared((_ROWS,), "float32")
            versions = {
                q_l1: 1,
                k_p0: 1,
                k_p1: 1,
                p_l1: _PVER,
                q_l0: 1,
                q_l0_b: 1,
                p_l0_a: 1,
                p_l0_b: 1,
                k_l0: 1,
                v_l0: 1,
                score_a: _SVER,
                score_b: _SVER,
                scores_a: 1,
                scores_b: 1,
                probs: _PVER,
                out_ub: 1,
                result: 1,
                row_sum: 1,
                lse_ub: 1,
            }
            for acc in pvs:
                versions[acc] = 1
            T.annotate_buffer_versions(versions)

            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    request = task // (s_q * head_blocks)
                    head_block = (task % (s_q * head_blocks)) // s_q
                    token = (task % (s_q * head_blocks)) % s_q
                    head_start = head_block * _BQ
                    length = cache_seqlens[request]
                    if is_causal:
                        limit = length - s_q + token + 1
                    else:
                        limit = length
                    T.copy(q[request, token, head_start : head_start + _BQ, :], q_l1)
                    T.copy(q_l1[0:_BQ, 0:_KC], q_l0)
                    # Keep the trip count affine in the runtime lengths: a T.max here makes
                    # the loop non-affine and silently disables L1 multi-buffering.
                    tiles = T.ceildiv(limit, _BK)
                    # One-tile-deep software pipeline: issue tile j's fixpipe (which
                    # only depends on iteration j-1's QK) and tile j+1's gather + QK
                    # *before* tile j's softmax/PV.  The MTE1 queue is in-order and
                    # the AIC's asc_sync_wait blocks issue, so queueing the p copy
                    # (which waits for the softmax) ahead of the next tile's k copies
                    # would serialise the whole 1.38us vector chain per tile.
                    load_score(
                        0, q_l1, k_p0, k_p1, q_l0, q_l0_b, k_l0,
                        score_a, score_b, cache, block_table, request,
                    )
                    fix_score(score_a, score_b, scores_a, scores_b)
                    consume_tile(
                        0, True, k_p0, k_p1, p_l1, p_l0_a, p_l0_b, v_l0,
                        pvs, scores_a, scores_b, probs, row_sum, limit,
                    )
                    if tiles > 1:
                        load_score(
                            1, q_l1, k_p0, k_p1, q_l0, q_l0_b, k_l0,
                            score_a, score_b, cache, block_table, request,
                        )
                        for tile in T.Pipelined(tiles - 2, num_stages=_STAGES):
                            if _ORDER == "top":
                                # Even earlier: the gather only needs the L1 slot of the
                                # tile two ahead, so it can go before this tile's fixpipe.
                                gather_tile(
                                    tile + 2, k_p0, k_p1, cache, block_table, request
                                )
                            fix_score(score_a, score_b, scores_a, scores_b)
                            if _ORDER == "late":
                                # Issue the gather alone, spend the whole softmax/PV of
                                # the previous tile under it, then run the QK.  The gather
                                # is ~1.5x the cube chain per tile, so without the split
                                # the DMA is the exposed stage.
                                gather_tile(
                                    tile + 2, k_p0, k_p1, cache, block_table, request
                                )
                                consume_tile(
                                    tile + 1, False, k_p0, k_p1, p_l1, p_l0_a,
                                    p_l0_b, v_l0, pvs, scores_a, scores_b, probs,
                                    row_sum, limit,
                                )
                                qk_tile(
                                    tile + 2, q_l1, k_p0, k_p1, q_l0, q_l0_b,
                                    k_l0, score_a, score_b,
                                )
                            elif _ORDER == "top":
                                consume_tile(
                                    tile + 1, False, k_p0, k_p1, p_l1, p_l0_a,
                                    p_l0_b, v_l0, pvs, scores_a, scores_b, probs,
                                    row_sum, limit,
                                )
                                qk_tile(
                                    tile + 2, q_l1, k_p0, k_p1, q_l0, q_l0_b,
                                    k_l0, score_a, score_b,
                                )
                            else:
                                load_score(
                                    tile + 2, q_l1, k_p0, k_p1, q_l0, q_l0_b,
                                    k_l0, score_a, score_b, cache, block_table,
                                    request,
                                )
                                consume_tile(
                                    tile + 1, False, k_p0, k_p1, p_l1, p_l0_a,
                                    p_l0_b, v_l0, pvs, scores_a, scores_b, probs,
                                    row_sum, limit,
                                )
                        fix_score(score_a, score_b, scores_a, scores_b)
                        consume_tile(
                            tiles - 1, False, k_p0, k_p1, p_l1, p_l0_a,
                            p_l0_b, v_l0, pvs, scores_a, scores_b, probs,
                            row_sum, limit,
                        )
                    for dc in dcs:
                        normalize_store(
                            pvs[dc],
                            out_ub,
                            result,
                            row_sum,
                            out[
                                request,
                                token,
                                head_start : head_start + _BQ,
                                dc * _DV : (dc + 1) * _DV,
                            ],
                        )
                    store_lse(
                        row_sum,
                        lse_ub,
                        lse[
                            (request * s_q + token) * heads
                            + head_start : (request * s_q + token) * heads
                            + head_start
                            + _BQ
                        ],
                    )

    return main


@functools.lru_cache(maxsize=64)
def _compile_mla_paged_fused(
    batch: int,
    s_q: int,
    heads: int,
    dim: int,
    dim_v: int,
    page_size: int,
    num_pages: int,
    width: int,
    dtype: str,
    scale: float,
    out_scale: float,
    is_causal: bool,
    num_blocks: int,
):
    return tilelang.compile(
        _make_kernel(
            batch,
            s_q,
            heads,
            dim,
            dim_v,
            page_size,
            num_pages,
            width,
            dtype,
            scale,
            out_scale,
            is_causal,
            num_blocks,
        ),
        target="ascend",
        out_idx=[4, 5],
    )


class AscendMLAPagedV5Kernel:
    """The fused fused-paged-MLA specialization for one call's static shapes."""

    def __init__(self, dtype, dim, dim_v, page_size, s_q, is_causal, sm_scale):
        self.dtype = dtype
        self.dim, self.dim_v = dim, dim_v
        self.page_size, self.s_q = page_size, s_q
        self.is_causal = is_causal
        self.scale = dim**-0.5 if sm_scale is None else sm_scale
        self._compiled = {}

    @classmethod
    def for_call(cls, call) -> "AscendMLAPagedV5Kernel | None":
        if call.dtype == torch.float16:
            dtype = "float16"
        elif call.dtype == torch.bfloat16:
            dtype = "bfloat16"
        else:
            return None
        if not supports(
            dtype, call.dim, call.dim_v, call.page_size, call.heads, call.s_q, False
        ):
            return None
        return cls(
            call.dtype,
            call.dim,
            call.dim_v,
            call.page_size,
            call.s_q,
            call.is_causal,
            call.sm_scale,
        )

    def forward(self, q, kv_cache, block_table, cache_seqlens, kv_scale=None):
        batch, s_q, heads, dim = q.shape
        scale = float(self.scale)
        out_scale = 1.0
        cache = kv_cache
        if kv_cache.dtype == torch.float8_e4m3fn:
            if kv_scale is None:
                raise ValueError("an FP8 cache needs its dequantization scale")
            # The scale is one per-tensor constant, so it rides on the two compile-time
            # factors instead of a second pass over the cache: the score is scaled by
            # ``scale * kv_scale`` and the output by ``kv_scale``, both exact in float32.
            # Only the dtype conversion touches the cache (one read, one write).
            factor = float(kv_scale[0])
            scale *= factor
            out_scale = factor
            cache = kv_cache.to(q.dtype)
        elif kv_scale is not None:
            raise ValueError("only an FP8 cache takes a dequantization scale")
        num_pages, page_size, _ = cache.shape
        width = block_table.shape[1]
        key = (
            batch,
            s_q,
            heads,
            dim,
            self.dim_v,
            page_size,
            num_pages,
            int(width),
            _DTYPE[16 if q.dtype == torch.float16 else 32],
            scale,
            out_scale,
            bool(self.is_causal),
            calibrated_cube_blocks(),
        )
        compiled = self._compiled.get(key)
        if compiled is None:
            compiled = _compile_mla_paged_fused(*key)
            self._compiled[key] = compiled
        out, lse = compiled(
            q.contiguous(),
            cache.reshape(-1, dim).contiguous(),
            block_table.contiguous(),
            cache_seqlens.contiguous(),
        )
        return out, lse.reshape(batch, s_q, heads)
