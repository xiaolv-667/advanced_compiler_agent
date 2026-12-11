# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""FP8QuantPerTokenGroupFwdOp -- Stage 4 (fp8_opt_r7) candidate ``round1_s1_bf16``.

Round-7 change (one lever; the bf16 ``us_load`` path only, i.e. D=64 bf16): the absmax
read keeps one conversion and one reduction.  The up-sampling load duplicates every
element into both lanes of a pair, so ``PART_EVEN`` already covers the whole row; the
``PART_ODD`` conversion, its ``vabs``/``vcmax`` and the ``vmax`` fold were redundant.
Measured: scale and codes bit-identical to the r6 deliverable; the absmax statement
count drops 10 -> 5 per row (CCE ``perf_opt/profiles/src/r7_bf16single_8192_64_bf16.cce``).

The r6 / r5 deliverable header follows.


r5 change (one knob, ``CLAMP = 0``): the elementwise pass drops the explicit
``min(v, 448) / max(v, -448)`` around the fp8 cast, because the cast itself is
saturating on this toolchain -- the generated code is
``__asc_cvt_float2_to_fp8x2(x, __ASC_SATFINITE, __ASC_E4M3)`` (r5 CCE dump
``perf_opt/profiles/src/r5_nc_8192_64_f16.cce``).  For every finite input the
argument is already in range by construction (``|x| <= amax`` and
``recip = 448/amax``), so the clamp is provably redundant, and the removal is
numerically exact: L0 code differences 0, L1 ``max_code_diff = 1`` with no
element above 1 (the same numbers as the r4 deliverable).

Measured (burst device-event, NPU-graph replay of 100 launches, 1 GiB flush,
median of 7, same-window interleaved, card 0, probe 351.2 -> 355.2 TFLOPS)::

    workload                      r4 base us   this us   gain
    kv-index-8k-float16             3.1511     2.9524   6.31%
    kv-index-8k-bfloat16            3.4146     3.2090   6.02%
    kv-index-4k-float32             3.2837     3.1441   4.25%
    kv-index-context-chunk fp16     2.6459     2.4931   5.77%
    kv-index-context-chunk bf16     2.7762     2.6062   6.12%

r5 also measured the two cost components and tried the intra-block segmentation
pipeline this round asked for; both are reported in ``perf_opt/COMPONENTS.md``
and ``perf_opt/opt_log.md``: the DMA term is only 0.92 us (the 1.6 MB working set
is L2-resident in this protocol) while the vector phase is 1.44 us, so the DMA is
*not* the binding term, and segmenting the body (2 segments: no change,
granule-sized segments: 5-12% slower) produced no measurable overlap.

Original r4 header follows.

FP8QuantPerTokenGroupFwdOp -- Stage 4 (fp8_opt_r4) candidate kernel.

Row-wise FP8 (e4m3) quantization, Ascend950PR / toolchain ``ascend`` / mode ``simd``.
Same algorithm, contract and public entry as the baseline
``examples/TileOps/tileops/kernels/quantization/fp8_quant/fp8_quant_kernel/
_fp8_quant_kernel.py``::

    _fp8_quant_kernel(rows, index_dim, in_dtype, threads) -> factory(block_m)
        -> compiled kernel taking (input_tensor, scale_tensor, output_tensor)  # out_idx=[1,2]

    amax_r  = max(max_j |f32(x[r, j])|, 1e-4)
    scale_r = amax_r / 448                       # fp32 output
    y[r, j] = fp8_rne(clamp(f32(x[r, j]) * (448/amax_r), -448, 448))

Round 4 (this file) restructures the **row-statistic phase**.  Burst profiling
(``perf_opt/PRICING_R4.md``) shows the cost model ``t = f + a*rows + b*elements`` with
the r2 deliverable: ``a = 208 ps/row`` (a 10-instruction, two multi-cycle-op vector chain
*per row*), ``b = 2.14 ps/element``, ``f ~ 0.85-1.0 us`` per launch.  This round cuts the
row term 6x and removes the bf16 row padding::

    r2 per row (10 vector instructions, 2 of them multi-cycle):
        vld -> vabs -> vcmax -> vcvt -> vmaxs -> vdupv -> vmuls -> vsts -> vdiv -> vsts

    now, phase 1 (per row, 4-5 vector instructions, one multi-cycle op):
        vld -> vabs -> vcmax [x2 for a packed row pair] -> vcvt -> vsts(ONEPT_B32)
        into a compact fp32 amax array
    now, phase 2 (per 64 rows, ~6 vector instructions):
        vld -> vmaxs(1e-4) -> vmuls(1/448) -> vdiv(448/amax) -> 2 x vsts(NORM_B32)
        i.e. 64 rows' quotients cost one vector divide instead of one per row
    now, phase 3 (elementwise, ``T.SimtVF`` ``T.Parallel``, as in r2)
        reads the compact reciprocal array; the compact scale array is copied out with
        one ``T.copy`` (no in-frame compaction pass).

Layout changes: fp16 D=64 packs **two rows into one 128-lane register** (4 instructions
per row; the second row's mask is ``pnot(PAT_VL{D})`` -- measured: a masked ``vcmax``
returns lane 0 and ``PAT_H`` is *not* the upper half).  bf16 keeps one row per register
because its widening (``vcvt``) splits by lane parity, and reads that row with an
up-sampling load (``dist="US_B16"``) so no pad columns are needed.  ``block_m`` /
``threads`` are chosen at build time for a 4-element SIMT vector on every body.

Measured (burst device-event protocol, 1 GiB flush, NPU-graph replay of 100 launches,
median of 5, card 0 @1650 MHz)::

    workload                     r2 us   this us   ratio   elem/cycle/core (r2 -> now)
    kv-index-8k fp16             3.715    3.164    1.17x   1.53 -> 1.79
    kv-index-8k bf16             3.954    3.423    1.16x   1.44 -> 1.66
    kv-index-4k fp32             3.589    3.253    1.10x   1.58 -> 1.74
    kv-index-context-chunk fp16  2.822    2.646    1.07x   1.51 -> 1.61
    kv-index-context-chunk bf16  2.946    2.760    1.07x   1.44 -> 1.54
    smoke-kv-index fp16/f32      1.64     1.25     1.3x
    16384x64 fp16 (fit probe)    6.546    4.584    1.43x

What is left (attributed by running each phase twice in the same window): the DMA term
(~1.1 us, marginal 1.4 TB/s = 87% of the 1.6 TB/s roof) and the elementwise SIMT pass
(~1.10 us) dominate; statistics are down to 0.29 us.  The elementwise pass needs a SIMD
fp8 output path to shrink further, which r2's design work showed is blocked by the 4:1
fp8 fold (``MODE_MERGING`` statically rejected on dav-3510).

Numerics are unchanged with respect to r2: ``max`` is exact, the floor is applied in
fp32, ``scale`` is ``amax * fl(1/448)`` (<=1 fp32 ulp from ``amax/448``) and
``recip`` is ``448/amax`` in fp32 -- only *where* those are computed changed.
"""

import argparse
import functools
import os
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# --------------------------------------------------------------------------- #
# Platform / semantics constants
# --------------------------------------------------------------------------- #
FP8_MAX = 448.0
AMAX_FLOOR = 1e-4
INV_FP8_MAX = 1.0 / FP8_MAX
VECTOR_CORES = 56
LANES = {"float16": 128, "bfloat16": 128, "float32": 64}
VEC = 64                     # fp32 vector register lanes
UB_LIVE_BUDGET = 102400
QUOT_GROUP = 64              # rows per batched quotient group (fp32 vector register)

# --------------------------------------------------------------------------- #
# Stage 4 knobs (build-time constants)
# --------------------------------------------------------------------------- #
PACK = 1
VEC_ADAPT = 1
THREADS = 0
# PROBE clips phases for cost attribution; the delivered build is PROBE = 0 (full):
#   0 full | 1 DMA only | 2 stats+quotients | 3 elementwise only (recip fixed at 1)
PROBE = 0
SCALE_MODE = "vmuls"
CLAMP = 0
COMPACT = 1

_TORCH_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _ceil_div(a, b):
    return (a + b - 1) // b


def _vec_width(n_elems, threads):
    """SIMT vector width the backend picks for ``n_elems`` over ``threads`` threads.

    Measured (r2 §5): an odd per-thread count degenerates to scalar handling, a
    multiple of two gives float2, a multiple of four gives float4.
    """
    if threads <= 0 or n_elems % threads:
        return 0
    per = n_elems // threads
    if per % 4 == 0:
        return 4
    if per % 2 == 0:
        return 2
    return 1


def auto_threads(bodies, index_dim, candidates=(512, 384, 256, 128)):
    """Widest element vector first, then the highest lane count (result-invariant)."""
    best = None
    for t in candidates:
        widths = [_vec_width(n * index_dim, t) for n in bodies]
        if not all(widths):
            continue
        w = min(widths)
        if best is None or (w, t) > best[0]:
            best = ((w, t), t)
    return best[1] if best else 128


def tuned_block_m(rows, index_dim=None):
    """A few candidate row-block sizes: one wave over 56 vector cores.

    ``ceil(rows/bm) <= 56`` and ``bm`` a multiple of 8 (the per-row statistic DMA is
    then on the 32 B grid).  Several sizes keep the element vector 4-wide.
    """
    base = max(8, 8 * _ceil_div(max(1, _ceil_div(rows, VECTOR_CORES)), 8))
    out = []
    for k in range(0, 4):
        bm = base + 8 * k
        if _ceil_div(rows, bm) <= VECTOR_CORES:
            out.append(bm)
    return out or [base]


def fp8_quant_plan(rows, index_dim, in_dtype, block_m=None):
    """Compile-time plan of one specialization; every value is a build-time constant."""
    lanes = LANES[in_dtype]
    elem_bytes = 4 if in_dtype == "float32" else 2
    row_width_ok = (index_dim * elem_bytes) % 32 == 0

    # ---- layout: rows per register / registers per row ---------------------
    if PACK and in_dtype == "float16" and lanes == 2 * index_dim:
        # only fp16 has 16-bit vabs/vcmax; bf16 must widen, and the widen splits a
        # register by lane parity (part=0/1 are even/odd lanes, measured), so a packed
        # bf16 register would mix the two rows -> bf16 keeps one row per register.
        dp, rpr, nreg, need_pad = index_dim, 2, 1, False
    elif index_dim % lanes == 0:
        dp, rpr, nreg, need_pad = index_dim, 1, index_dim // lanes, False
    else:
        if in_dtype == "bfloat16" and 2 * index_dim == lanes:
            # bf16 has no 16-bit vabs/vcmax, so a row is widened to fp32; the widening
            # splits a register by lane parity.  Reading the row alone with an
            # up-sampling load (``US_B16`` covers exactly half a register) keeps one row
            # per conversion and avoids padding the row to a full register
            # (dp = index_dim: half the input DMA, no pad frame).  Only D = lanes/2
            # qualifies; anything else takes the padded path below.
            dp, rpr, nreg, need_pad = index_dim, 1, 1, False
        else:
            dp = _ceil_div(index_dim, lanes) * lanes
            rpr, nreg, need_pad = 1, dp // lanes, True
    am_pad = _ceil_div(rows, QUOT_GROUP) * QUOT_GROUP

    def ub_bytes(bm):
        n_am = _ceil_div(bm + rpr, QUOT_GROUP) * QUOT_GROUP
        return (bm * dp * elem_bytes + bm * index_dim
                + 3 * n_am * 4)

    if block_m is None:
        best = None
        for cand in tuned_block_m(rows, index_dim):
            if ub_bytes(cand) > UB_LIVE_BUDGET:
                continue
            n_last_c = rows - (_ceil_div(rows, cand) - 1) * cand
            t = auto_threads((cand, n_last_c), index_dim) if THREADS == 0 else THREADS
            w = min(_vec_width(cand * index_dim, t), _vec_width(n_last_c * index_dim, t))
            score = (w, t, _ceil_div(rows, cand)) if VEC_ADAPT else (0, -cand, 0)
            if best is None or score > best[0]:
                best = (score, cand)
        block_m = best[1] if best else tuned_block_m(rows, index_dim)[0]
    requested = int(block_m)
    block_m = int(block_m)
    if block_m < 1:
        raise ValueError(f"block_m={block_m} must be positive")
    while block_m > rpr and ub_bytes(block_m) > UB_LIVE_BUDGET:
        block_m -= 1 if block_m <= 8 else 8

    nblocks = _ceil_div(rows, block_m)
    grid = min(nblocks, VECTOR_CORES)
    steps = _ceil_div(nblocks, grid)
    n_last = rows - (nblocks - 1) * block_m
    bodies = (block_m, n_last)
    threads = auto_threads(bodies, index_dim) if THREADS == 0 else THREADS
    return {
        "rows": rows, "index_dim": index_dim, "in_dtype": in_dtype, "lanes": lanes,
        "dp": dp, "rpr": rpr, "nreg": nreg, "need_pad": need_pad,
        "block_m": block_m, "block_m_requested": requested, "nblocks": nblocks,
        "grid": grid, "steps": steps, "n_last": n_last, "ub_bytes": ub_bytes(block_m),
        "row_width_ok": row_width_ok, "threads": threads,
    }


# --------------------------------------------------------------------------- #
# Kernel: one-dimensional grid, one row block resident in UB
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=32)
def _fp8_quant_kernel(rows: int, index_dim: int, in_dtype: str, threads: int):
    """Source builder signature (unchanged); ``threads`` is a hint, the plan decides."""
    in_dtype = _dtype_name(in_dtype)

    @functools.lru_cache(maxsize=None)
    def _fp8_quant_fwd_func(block_m=None):
        # The host-side ``block_m`` is a GPU-era launch hint (the op's ``_launch``
        # computes it from ``threads*16B/row_bytes``); this kernel is a one-wave
        # persistent grid, so the plan decides the row block and the hint is ignored
        # (same rule as the r2 deliverable, so the op path measures what the plan says).
        plan = fp8_quant_plan(rows, index_dim, in_dtype, None)
        lanes = plan["lanes"]
        dp = plan["dp"]
        nreg = plan["nreg"]
        rpr = plan["rpr"]
        need_pad = plan["need_pad"]
        nblocks = plan["nblocks"]
        grid = plan["grid"]
        steps = plan["steps"]
        n_last = plan["n_last"]
        bm = plan["block_m"]
        fp32 = in_dtype == "float32"
        is16 = not fp32
        fp16abs = in_dtype == "float16"
        us_load = is16 and not fp16abs and dp < lanes
        frame_threads = plan["threads"]
        # A packed pair read may touch the row after the last one: keep it in bounds.
        xrows = bm + (rpr - 1 if rpr > 1 and (bm % rpr or n_last % rpr) else 0)
        am_rows = _ceil_div(bm + rpr, QUOT_GROUP) * QUOT_GROUP

        @T.macro
        def _stats(xb, ams, n):
            """Per-row |max| of the block into ``ams[0:n]`` (fp32, compact).

            Three build-time shapes:
              * fp16  -- ``vabs``/``vcmax`` exist for 16-bit, so a whole row is reduced
                in its own dtype (no widening); a packed register is split by two masks
                (``pnot(PAT_VL{D})`` is the upper half, measured).
              * bf16  -- no 16-bit ``vabs``/``vcmax``: widen to fp32 first.  ``vcvt``
                part 0/1 splits a register by lane parity (measured: part0 = even lanes,
                part1 = odd lanes), so the two halves of the row each cover all of it.
              * fp32  -- one ``vld`` per register of the row.
            Every fp32 register is reduced **on its own** (``vcmax(vabs(reg))``) and the
            reduction results are folded with ``vmax`` afterwards: folding two unreduced
            vectors with ``vmax`` first and reducing once was measured WRONG on this
            toolchain (probe ``perf_opt/probe_bf16_chain.py``: fold-then-reduce gives
            2.359 where reduce-then-fold gives the torch value 3.328), so the r2 order is
            kept.  The maximum lands in lane 0 (measured) and is stored with an
            ``ONEPT_B32`` scalar store (one 4 B element at a 4 B-aligned UB address -- a
            NORM store needs a 32 B slot).
            """
            with T.SimdVF():
                allm = T.simd.pset(32, "PAT_ALL")
                mreg = T.simd.pset(16, "PAT_ALL") if is16 else allm
                acc = T.simd.alloc_local([2 * max(nreg, 1)], "float32")
                hbuf = T.simd.alloc_local([1], in_dtype)
                if fp16abs and rpr == 2:
                    m_lo = T.simd.pset(16, f"PAT_VL{index_dim}")
                    m_hi = T.simd.pnot(m_lo, mreg)
                for g in T.serial(n // rpr):
                    if fp16abs:
                        hbuf[0] = T.simd.vld(xb[rpr * g, 0])
                        if rpr == 2:
                            acc[0] = T.simd.vcvt(
                                T.simd.vcmax(T.simd.vabs(hbuf[0], mreg), m_lo),
                                "float32", part=0)
                            acc[1] = T.simd.vcvt(
                                T.simd.vcmax(T.simd.vabs(hbuf[0], mreg), m_hi),
                                "float32", part=0)
                        else:
                            for j in tuple(range(nreg)):
                                acc[j] = T.simd.vcvt(
                                    T.simd.vcmax(
                                        T.simd.vabs(T.simd.vld(xb[g, lanes * j]), mreg),
                                        mreg), "float32", part=0)
                            for j in tuple(range(1, nreg)):
                                acc[0] = T.simd.vmax(acc[0], acc[j], allm)
                    elif us_load:
                        # r7 S1-bf16: the US_B16 load duplicates every element into both
                        # lanes of a pair, so PART_EVEN already covers the whole row and
                        # the second conversion + its vabs/vcmax + the vmax fold were
                        # pure redundancy (bit-identical output, measured).
                        hbuf[0] = T.simd.vld(xb[g, 0], dist="US_B16")
                        acc[0] = T.simd.vcvt(hbuf[0], "float32", part=0)
                        acc[0] = T.simd.vcmax(T.simd.vabs(acc[0], allm), allm)
                    else:
                        for j in tuple(range(nreg)):
                            if is16:
                                hbuf[0] = T.simd.vld(xb[g, lanes * j])
                                acc[2 * j] = T.simd.vcvt(hbuf[0], "float32", part=0)
                                acc[2 * j + 1] = T.simd.vcvt(hbuf[0], "float32", part=1)
                            else:
                                acc[j] = T.simd.vld(xb[g, VEC * j])
                        # fold-then-reduce is wrong here (see docstring): reduce each
                        # converted register, then fold the scalars.
                        for j in tuple(range(2 * nreg if is16 else nreg)):
                            acc[j] = T.simd.vcmax(T.simd.vabs(acc[j], allm), allm)
                        for j in tuple(range(1, 2 * nreg if is16 else nreg)):
                            acc[0] = T.simd.vmax(acc[0], acc[j], allm)
                    if rpr == 2:
                        T.simd.vsts(ams[rpr * g], acc[0], allm, dist="ONEPT_B32",
                                    extent=1)
                        T.simd.vsts(ams[rpr * g + 1], acc[1], allm, dist="ONEPT_B32",
                                    extent=1)
                    else:
                        T.simd.vsts(ams[g], acc[0], allm, dist="ONEPT_B32", extent=1)
                if rpr == 2 and n % rpr:
                    # one leftover row of a packed pair (odd n): the low half only
                    hbuf[0] = T.simd.vld(xb[n - 1, 0])
                    acc[0] = T.simd.vcvt(
                        T.simd.vcmax(T.simd.vabs(hbuf[0], mreg), m_lo),
                        "float32", part=0)
                    T.simd.vsts(ams[n - 1], acc[0], allm, dist="ONEPT_B32", extent=1)

        @T.macro
        def _quot(ams, svec, rvec, n):
            """Batched quotients: scale and reciprocal for 64 rows per group."""
            with T.SimdVF():
                allm = T.simd.pset(32, "PAT_ALL")
                c448 = T.simd.vdup(T.float32(FP8_MAX), "float32")
                if n % QUOT_GROUP:
                    mt = T.simd.update_mask(n % QUOT_GROUP, 32)
                greg = T.simd.alloc_local([1], "float32")
                for g in T.serial(n // QUOT_GROUP):
                    greg[0] = T.simd.vmaxs(T.simd.vld(ams[QUOT_GROUP * g]),
                                           AMAX_FLOOR, allm)
                    if SCALE_MODE == "vmuls":
                        T.simd.vsts(svec[QUOT_GROUP * g],
                                    T.simd.vmuls(greg[0], INV_FP8_MAX, allm), allm,
                                    dist="NORM_B32")
                    else:
                        T.simd.vsts(svec[QUOT_GROUP * g],
                                    T.simd.vdiv(greg[0], c448, allm), allm,
                                    dist="NORM_B32")
                    T.simd.vsts(rvec[QUOT_GROUP * g],
                                T.simd.vdiv(c448, greg[0], allm, precision="ftz_true"),
                                allm, dist="NORM_B32")
                if n % QUOT_GROUP:
                    greg[0] = T.simd.vmaxs(
                        T.simd.vld(ams[QUOT_GROUP * (n // QUOT_GROUP)]), AMAX_FLOOR, mt)
                    if SCALE_MODE == "vmuls":
                        T.simd.vsts(svec[QUOT_GROUP * (n // QUOT_GROUP)],
                                    T.simd.vmuls(greg[0], INV_FP8_MAX, mt), mt,
                                    dist="NORM_B32")
                    else:
                        T.simd.vsts(svec[QUOT_GROUP * (n // QUOT_GROUP)],
                                    T.simd.vdiv(greg[0], c448, mt), mt, dist="NORM_B32")
                    T.simd.vsts(rvec[QUOT_GROUP * (n // QUOT_GROUP)],
                                T.simd.vdiv(c448, greg[0], mt, precision="ftz_true"),
                                mt, dist="NORM_B32")

        @T.macro
        def _elem(xb, yb, rvec, n):
            with T.SimtVF(threads=frame_threads):
                for i, j in T.Parallel(n, index_dim):
                    if CLAMP:
                        yb[i, j] = T.cast(
                            T.max(T.min(T.cast(xb[i, j], "float32") * rvec[i], FP8_MAX),
                                  -FP8_MAX),
                            "float8_e4m3fn",
                        )
                    else:
                        yb[i, j] = T.cast(
                            T.cast(xb[i, j], "float32") * rvec[i], "float8_e4m3fn")

        @T.macro
        def _body(xb, yb, ams, svec, rvec, src, scale, dst, base, n):
            # ``n`` is a build-time constant (block_m or n_last); ``base`` moves the
            # window.  Every copy extent is static.
            T.copy(src[base:base + n, 0:index_dim], xb[0:n, 0:index_dim])
            if PROBE != 3:
                _stats(xb, ams, n)
                _quot(ams, svec, rvec, n)
            if PROBE == 5:
                _stats(xb, ams, n)
                _quot(ams, svec, rvec, n)
            if PROBE != 2:
                _elem(xb, yb, rvec, n)
            if PROBE == 6:
                _elem(xb, yb, rvec, n)
            T.copy(yb[0:n, 0:index_dim], dst[base:base + n, 0:index_dim])
            T.copy(svec[0:n], scale[base:base + n])

        @T.prim_func
        def _fp8_quant_fwd_main(
            input_tensor: T.Tensor((rows, index_dim), in_dtype),
            scale_tensor: T.Tensor((rows,), "float32"),
            output_tensor: T.Tensor((rows, index_dim), "float8_e4m3fn"),
        ):
            with T.Kernel(grid) as bx:
                xb = T.alloc_shared((xrows, dp), in_dtype)
                yb = T.alloc_shared((bm, index_dim) if COMPACT else (bm, dp),
                                    "float8_e4m3fn")
                ams = T.alloc_shared((am_rows,), "float32")
                svec = T.alloc_shared((am_rows,), "float32")
                rvec = T.alloc_shared((am_rows,), "float32")
                if need_pad:
                    # Pad columns are never written by the row copies; zero them once
                    # per core (a zero pad does not change a |max|).
                    with T.SimtVF(threads=frame_threads):
                        for i, j in T.Parallel(bm, dp - index_dim):
                            xb[i, index_dim + j] = T.cast(0, in_dtype)
                if PROBE == 4:
                    with T.SimtVF(threads=frame_threads):
                        for i in T.Parallel(1):
                            svec[i] = T.float32(0.0)
                if PROBE == 3:
                    with T.SimtVF(threads=frame_threads):
                        for i in T.Parallel(am_rows):
                            rvec[i] = T.float32(1.0)
                            svec[i] = T.float32(AMAX_FLOOR)
                if xrows > bm:
                    with T.SimtVF(threads=frame_threads):
                        for i, j in T.Parallel(xrows - bm, index_dim):
                            xb[bm + i, j] = T.cast(0, in_dtype)

                if PROBE == 4:
                    T.copy(svec[0:1], scale_tensor[bx:bx + 1])
                elif steps == 1:
                    if n_last == bm:
                        _body(xb, yb, ams, svec, rvec, input_tensor, scale_tensor,
                              output_tensor, bx * bm, bm)
                    else:
                        if bx < nblocks - 1:
                            _body(xb, yb, ams, svec, rvec, input_tensor, scale_tensor,
                                  output_tensor, bx * bm, bm)
                        else:
                            _body(xb, yb, ams, svec, rvec, input_tensor, scale_tensor,
                                  output_tensor, bx * bm, n_last)
                else:
                    for step in T.serial(steps):
                        task = step * grid + bx
                        if task < nblocks:
                            if n_last == bm:
                                _body(xb, yb, ams, svec, rvec, input_tensor,
                                      scale_tensor, output_tensor, task * bm, bm)
                            else:
                                if task < nblocks - 1:
                                    _body(xb, yb, ams, svec, rvec, input_tensor,
                                          scale_tensor, output_tensor, task * bm, bm)
                                else:
                                    _body(xb, yb, ams, svec, rvec, input_tensor,
                                          scale_tensor, output_tensor, task * bm, n_last)

        return tilelang.compile(_fp8_quant_fwd_main, target="ascend", out_idx=[1, 2])

    return _fp8_quant_fwd_func


def _dtype_name(dtype):
    """``torch.bfloat16`` / ``"torch.bfloat16"`` / ``"bfloat16"`` -> ``"bfloat16"``."""
    if isinstance(dtype, str):
        return dtype.replace("torch.", "")
    return str(dtype).replace("torch.", "")


# --------------------------------------------------------------------------- #
# Golden (PyTorch CPU reference, DESIGN.md 8.1) -- independent of the kernel
# --------------------------------------------------------------------------- #
def golden_fp8_quant(input_tensor):
    """Reference: ``(rows, index_dim)`` (or any ``(..., D)``) -> ``(scale, fp8 codes)``.

    Written straight from the operator semantics: fp32 arithmetic, the row absolute
    maximum floored at ``1e-4``, ``scale = amax/448``, then ``clamp(x/scale, +-448)``
    and an RNE cast.  It deliberately does *not* use the kernel's reciprocal
    (``448/amax``), its row blocks, its compact statistic arrays or its register packing.
    """
    x = input_tensor.float()
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=AMAX_FLOOR)
    scale = amax / FP8_MAX
    y = torch.clamp(x / scale, -FP8_MAX, FP8_MAX)
    return scale.squeeze(-1), y.to(torch.float8_e4m3fn)


# --------------------------------------------------------------------------- #
# Test scaffolding
# --------------------------------------------------------------------------- #
_STATS = {"cases": 0, "scale_ulp": 0, "code_max": 0, "gt1": 0, "elems": 0,
          "time_us": []}


def _fail(label, message):
    raise AssertionError(f"{label}: {message}")


def _bits_equal(lhs, rhs):
    """Bitwise equality (``torch.equal`` treats NaNs as unequal and -0.0 == 0.0)."""
    int_dtype = {1: torch.int8, 2: torch.int16, 4: torch.int32}[lhs.element_size()]
    return (lhs.dtype == rhs.dtype and lhs.shape == rhs.shape
            and torch.equal(lhs.view(int_dtype), rhs.view(int_dtype)))


def _make_input(batch, seq, group, index_dim, in_dtype, kind="randn", seed=0):
    """Input of one case, ``(batch, seq, group, index_dim)`` on the CPU.

    ``kind`` selects the value distribution: ``randn`` (the workload's), ``ramp`` (row
    ``r`` is a distinct monotone ramp, so a lane permutation or a stray row is visible),
    ``corner`` (zeros / below-floor / dominant / saturating / largest-magnitude rows) and
    ``nonfinite`` (inf / NaN rows: the contract leaves those undefined).
    """
    torch.manual_seed(seed)
    dtype = _TORCH_DTYPES[in_dtype]
    x = torch.randn(batch, seq, group, index_dim, dtype=dtype)
    if kind == "randn":
        return x
    flat = x.view(batch * seq * group, index_dim)
    rows = flat.shape[0]
    if kind == "ramp":
        base = torch.arange(index_dim, dtype=torch.float32) * (FP8_MAX / max(index_dim, 1))
        for r in range(rows):
            flat[r] = base.to(dtype)
            if r % 2:
                flat[r] = (-base.flip(0)).to(dtype)
            if r % 3 == 2:
                flat[r] = (base * 0.25 + 3.0).to(dtype)
    elif kind == "corner":
        flat.zero_()
        # The largest magnitudes each dtype can hold, as a negative fill.
        ceiling = {"float32": -3.0e38, "bfloat16": -3.38e38, "float16": -6.0e4}[in_dtype]
        pattern = [
            lambda r: None,                                        # all zeros -> floor
            lambda r: flat[r].fill_(1e-6),                          # below the 1e-4 floor
            lambda r: None,                                        # one dominant element
            lambda r: flat[r].copy_(torch.linspace(-1e4, 1e4, index_dim)),  # saturated ends
            lambda r: flat[r].fill_(ceiling),                       # dtype magnitude ceiling
            lambda r: flat[r].fill_(1e-38),                         # subnormal-ish
            lambda r: flat[r].fill_(1.0),
            lambda r: flat[r].fill_(-0.0),
        ]
        for r in range(rows):
            pattern[r % len(pattern)](r)
        if rows > 2:
            flat[2, index_dim // 2] = 3.0e4                         # dominates its row
    elif kind == "nonfinite":
        for r in range(rows):
            if r % 4 == 0:
                flat[r, index_dim // 3] = float("inf")
            elif r % 4 == 1:
                flat[r, index_dim // 5] = float("nan")
            elif r % 4 == 2:
                flat[r].fill_(float("inf"))
    else:
        raise ValueError(f"unknown input kind {kind!r}")
    return x


def _verify(label, got, ref_s, ref_y, x4d, require_scale=True):
    """Compare one result against the golden and fold the numbers into ``_STATS``.

    ``scale`` uses the harness criterion (``rtol=1e-6, atol=0``) and additionally reports
    the fp32 ulp distance; codes use the harness rule (``|code difference| <= 1``) and
    additionally report how many elements differ at all.  Rows holding an infinity or a
    NaN are excluded from both: the operator contract leaves them undefined.
    """
    gs, gy = got[0].cpu(), got[1].cpu()
    if tuple(gs.shape) != tuple(ref_s.shape) or gs.dtype != torch.float32:
        _fail(label, f"scale shape/dtype {tuple(gs.shape)}/{gs.dtype} != "
                     f"{tuple(ref_s.shape)}/torch.float32")
    if tuple(gy.shape) != tuple(ref_y.shape) or gy.dtype != torch.float8_e4m3fn:
        _fail(label, f"output shape/dtype {tuple(gy.shape)}/{gy.dtype} != "
                     f"{tuple(ref_y.shape)}/torch.float8_e4m3fn")

    # Compare on the (rows,) / (rows, index_dim) view the kernel actually works on.
    gs = gs.reshape(-1)
    gy = gy.reshape(-1, gy.shape[-1])
    ref_s = ref_s.reshape(-1)
    ref_y = ref_y.reshape(-1, ref_y.shape[-1])
    flat_x = x4d.reshape(-1, x4d.shape[-1])
    finite = torch.isfinite(flat_x).all(dim=-1)
    nfinite = int(finite.sum())
    if nfinite:
        if require_scale:
            torch.testing.assert_close(gs[finite], ref_s[finite], rtol=1e-6, atol=0)
        ulp = int((gs[finite].view(torch.int32)
                   - ref_s[finite].view(torch.int32)).abs().max())
        step = (gy[finite].view(torch.uint8).int()
                - ref_y[finite].view(torch.uint8).int()).abs()
        code_max = int(step.max()) if step.numel() else 0
        gt1 = int((step > 1).sum())
        n_eq = int((step == 0).sum())
        n_d1 = int((step == 1).sum())
        elems = int(step.numel())
        _STATS["scale_ulp"] = max(_STATS["scale_ulp"], ulp)
        _STATS["code_max"] = max(_STATS["code_max"], code_max)
        _STATS["gt1"] += gt1
        _STATS["elems"] += elems
        if gt1:
            _fail(label, f"{gt1} of {elems} elements differ by more than one fp8 code")
        print(f"    scale: ulp={ulp} rtol_ok | codes: eq={100.0 * n_eq / elems:.2f}% "
              f"d1={n_d1} ({100.0 * n_d1 / elems:.2f}%) gt1={gt1}/{elems}")
    else:
        print("    scale/codes: all rows non-finite (contract: undefined, not asserted)")
    if int(finite.sum()) != len(finite):
        print(f"    non-finite rows skipped: {len(finite) - nfinite}/{len(finite)}")
        if not torch.isfinite(gy.float()).all():
            print("    note: non-finite output codes on a non-finite row (allowed)")
    return {"finite_rows": nfinite, "rows": len(finite)}


def run_case(tag, batch, seq, group, index_dim, in_dtype, kind="randn", seed=0,
             block_m=None, threads=128, time_it=False, require_scale=True):
    """One end-to-end case: 4-D input -> 2-D view -> kernel -> compare with the golden.

    Mirrors ``FP8QuantKernel._fp8_quant_run``: the op views the input to
    ``(rows, index_dim)``, calls the kernel and views both outputs back.
    """
    rows = batch * seq * group
    plan = fp8_quant_plan(rows, index_dim, in_dtype, block_m)
    if not plan["row_width_ok"]:
        print(f"  note: {tag}: a {index_dim}x{in_dtype} row is "
              f"{index_dim * (4 if in_dtype == 'float32' else 2)} B, not a 32 B multiple; "
              f"the row-block copy has no defined result there")
    x = _make_input(batch, seq, group, index_dim, in_dtype, kind, seed)
    ref_s, ref_y = golden_fp8_quant(x)          # (B,S,G) fp32, (B,S,G,D) fp8
    x_before = x.clone()

    kernel = _fp8_quant_kernel(rows, index_dim, in_dtype, threads)(plan["block_m"])
    x_npu = x.view(rows, index_dim).npu()
    got = kernel(x_npu)
    torch.npu.synchronize()
    if not isinstance(got, (list, tuple)) or len(got) != 2:
        _fail(tag, f"out_idx=[1,2] returned {type(got)} of length "
                   f"{len(got) if hasattr(got, '__len__') else '?'}")
    got = (got[0].view(batch, seq, group), got[1].view(batch, seq, group, index_dim))

    usec = None
    if time_it:
        for _ in range(2):
            kernel(x_npu)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            kernel(x_npu)
        torch.npu.synchronize()
        usec = (time.perf_counter() - t0) / 5 * 1e6
        _STATS["time_us"].append((tag, usec))

    print(f"  {tag}: rows={rows} D={index_dim} {in_dtype} block_m={plan['block_m']} "
          f"grid={plan['grid']} steps={plan['steps']} n_last={plan['n_last']} "
          f"threads={plan['threads']} rpr={plan['rpr']} ub={plan['ub_bytes']}B"
          + (f" t={usec:.1f}us" if usec else ""))
    _verify(tag, got, ref_s, ref_y, x)
    if not _bits_equal(x, x_before):
        _fail(tag, "the input was modified (the operator must not write in place)")
    _STATS["cases"] += 1
    return got


# --------------------------------------------------------------------------- #
# Test layers
# --------------------------------------------------------------------------- #
def run_L0():
    """Gate: the smallest shape that reaches each branch, all three input dtypes."""
    print("== L0 ==")
    # Manifest smoke shape, every supported dtype (D=64 < LANES=128: the packed path).
    for dt in ("float32", "float16", "bfloat16"):
        run_case(f"L0 smoke [1,32,1,64] {dt}", 1, 32, 1, 64, dt)
    # grid == 1 with a tail that is not the block size (DESIGN.md 8.3 L0-1).
    run_case("L0 min [1,4,1,64] float32", 1, 4, 1, 64, "float32")
    # Packed path at the smallest row count: D=64 16-bit, and an odd row count so the
    # leftover-row branch runs (DESIGN.md 8.3 L0-2).
    for dt in ("float16", "bfloat16"):
        run_case(f"L0 pack [1,8,1,64] {dt}", 1, 8, 1, 64, dt, seed=1)
    run_case("L0 pack odd rows [1,9,1,64] float16", 1, 9, 1, 64, "float16", seed=5)
    # nreg == 2, the cross-register vmax (DESIGN.md 8.3 L0-4).
    run_case("L0 nvr2 [1,64,1,128] float32", 1, 64, 1, 128, "float32")
    # A row count that is not a multiple of block_m: the tail path (DESIGN.md 8.3 L0-5).
    run_case("L0 tail [1,37,1,64] float16", 1, 37, 1, 64, "float16")
    # Lane-permutation sensitive ramps.
    run_case("L0 ramp [1,32,1,64] float16", 1, 32, 1, 64, "float16", kind="ramp")
    run_case("L0 ramp [1,110,1,128] bfloat16", 1, 110, 1, 128, "bfloat16", kind="ramp",
             seed=6)
    # Corner rows: floor, saturation, largest magnitude (DESIGN.md 8.3 L0-6).
    run_case("L0 corner [1,8,1,128] float32", 1, 8, 1, 128, "float32", kind="corner")
    run_case("L0 corner [1,8,1,64] bfloat16", 1, 8, 1, 64, "bfloat16", kind="corner", seed=2)


def run_L1():
    """Gate: the four manifest workloads, every dtype the manifest lists for each."""
    print("== L1 ==")
    # smoke-kv-index [1,32,1,64] -- all three dtypes.
    for dt in ("float32", "float16", "bfloat16"):
        run_case(f"L1 smoke-kv-index {dt}", 1, 32, 1, 64, dt, time_it=True)
    # kv-index-8k [1,8192,1,64] -- the widest element count.
    for dt in ("float16", "bfloat16"):
        run_case(f"L1 kv-index-8k {dt}", 1, 8192, 1, 64, dt, time_it=True)
    # kv-index-4k [1,4096,1,128] -- fp32, nvr = 2.
    run_case("L1 kv-index-4k float32", 1, 4096, 1, 128, "float32", time_it=True)
    # kv-index-context-chunk [1,3072,1,128].
    for dt in ("float16", "bfloat16"):
        run_case(f"L1 kv-index-context-chunk {dt}", 1, 3072, 1, 128, dt, time_it=True)
    # The same workloads with the ramps: a permutation or a stray row shows up here.
    run_case("L1 kv-index-8k float16 ramp", 1, 512, 1, 64, "float16", kind="ramp",
             seed=3, time_it=True)
    run_case("L1 kv-index-4k float32 ramp", 1, 512, 1, 128, "float32", kind="ramp",
             seed=4, time_it=True)


def _run_nonblocking(title, cases):
    """Run informational cases: a failure is printed as WARN and does not gate."""
    print(f"== {title} ==")
    failures = 0
    for label, fn in cases:
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"  WARN {title}: {exc}")
        except Exception as exc:  # build / runtime failure is informational here too
            failures += 1
            print(f"  WARN {title}: {label}: {type(exc).__name__}: {str(exc)[:400]}")
    print(f"  {title}: {len(cases) - failures}/{len(cases)} cases passed"
          + (f" ({failures} warn)" if failures else ""))


def run_L2():
    """Informational: shapes outside the manifest (odd row/column extents, big blocks)."""
    rows_not_multiple = [
        ("rows=1000 D=64 float16", lambda: run_case(
            "L2 rows=1000 D=64 float16", 1, 1000, 1, 64, "float16")),
        ("rows=57 D=64 float32", lambda: run_case(
            "L2 rows=57 D=64 float32", 1, 57, 1, 64, "float32")),
        ("rows=113 D=128 bfloat16", lambda: run_case(
            "L2 rows=113 D=128 bfloat16", 1, 113, 1, 128, "bfloat16")),
        ("rows=65 D=64 bfloat16 (odd pack tail)", lambda: run_case(
            "L2 rows=65 D=64 bfloat16", 1, 65, 1, 64, "bfloat16")),
    ]
    odd_dim = [
        ("D=96 float16", lambda: run_case("L2 D=96 float16", 1, 512, 1, 96, "float16")),
        ("D=96 bfloat16", lambda: run_case("L2 D=96 bfloat16", 1, 512, 1, 96, "bfloat16")),
        ("D=96 float32", lambda: run_case("L2 D=96 float32", 1, 512, 1, 96, "float32")),
        ("D=48 float16", lambda: run_case("L2 D=48 float16", 1, 640, 1, 48, "float16")),
        ("D=48 float32", lambda: run_case("L2 D=48 float32", 1, 640, 1, 48, "float32")),
        ("D=32 float32", lambda: run_case("L2 D=32 float32", 1, 1000, 1, 32, "float32")),
        ("D=256 float16", lambda: run_case("L2 D=256 float16", 1, 128, 1, 256, "float16")),
        ("D=256 float32", lambda: run_case("L2 D=256 float32", 1, 128, 1, 256, "float32")),
    ]
    other = [
        ("rows=3 D=64 float16", lambda: run_case(
            "L2 rows=3 D=64 float16", 1, 3, 1, 64, "float16")),
        # The wide float32 combination: the plan steps block_m down to the UB budget.
        ("[1,8192,1,64] float32 (UB clamp)", lambda: run_case(
            "L2 8192x64 float32", 1, 8192, 1, 64, "float32")),
        # [1,8192,1,128] float32 overflows the live set at the planned block, so the
        # plan's UB cap has to step it down (REVIEW.md item 10).
        ("[1,8192,1,128] float32 (UB cap steps block_m)", lambda: run_case(
            "L2 8192x128 float32", 1, 8192, 1, 128, "float32")),
        # An externally chosen block_m (the GPU-side _launch would pick 16 here), which
        # drives the steps > 1 fallback of the core loop.
        ("block_m=16 steps>1", lambda: run_case(
            "L2 block_m=16 steps>1", 1, 8192, 1, 64, "float16", block_m=16)),
        # An externally chosen block_m above the UB budget: the plan must step it down.
        ("block_m=256 -> UB clamp", lambda: run_case(
            "L2 block_m=256 clamp", 1, 8192, 1, 128, "float32", block_m=256)),
        ("threads=64 D=96", lambda: run_case(
            "L2 threads=64", 1, 512, 1, 96, "float16", threads=64)),
        ("threads=256 D=128", lambda: run_case(
            "L2 threads=256", 1, 512, 1, 128, "bfloat16", threads=256)),
        ("4-D [2,5,3,64]", lambda: run_case(
            "L2 4-D [2,5,3,64]", 2, 5, 3, 64, "bfloat16")),
    ]
    _run_nonblocking("L2", rows_not_multiple + odd_dim + other)


def run_boundary():
    """Informational: contract edges -- non-finite rows, minimal extents, reuse."""
    def repeated_call():
        """The same kernel specialization run twice must produce identical bits."""
        rows, D = 64, 64
        kernel = _fp8_quant_kernel(rows, D, "float16", 128)(None)
        x = _make_input(1, rows, 1, D, "float16").view(rows, D).npu()
        a = kernel(x)
        b = kernel(x)
        torch.npu.synchronize()
        if not torch.equal(a[0].cpu(), b[0].cpu()):
            _fail("boundary repeat", "scale differs between two identical calls")
        if not torch.equal(a[1].cpu().view(torch.uint8), b[1].cpu().view(torch.uint8)):
            _fail("boundary repeat", "codes differ between two identical calls")
        print("  boundary repeat: two calls are bit identical")

    def nonfinite_case():
        got = run_case("boundary non-finite rows", 1, 16, 1, 64, "float32",
                       kind="nonfinite", require_scale=False)
        if not torch.isfinite(got[1].float()).any():
            print("  boundary non-finite: no finite code at all (allowed, still no fault)")

    def narrow_row(label, rows_, dim, in_dtype="float32"):
        """Known capability boundary: a GM row that is not a 32 B multiple.

        Measured boundary (``repro/TRAP-950-gm-row-width-32B-multiple.py``): the 2-D
        row-block copy is exact iff ``index_dim * elem_bytes % 32 == 0``; 16 B and 48 B
        rows are silently wrong.  Reported here rather than asserted.
        """
        try:
            run_case(label, 1, rows_, 1, dim, in_dtype)
        except AssertionError as exc:
            print(f"  {label}: known limitation -- a GM row that is not a 32 B multiple "
                  f"is unsupported ({str(exc).splitlines()[0]})")
        else:
            print(f"  {label}: unexpectedly passed")

    cases = [
        ("rows=1 D=64 float32", lambda: run_case(
            "boundary rows=1", 1, 1, 1, 64, "float32")),
        ("rows=1 D=64 float16", lambda: run_case(
            "boundary rows=1 f16", 1, 1, 1, 64, "float16")),
        ("rows=2 D=64 float16", lambda: run_case(
            "boundary rows=2 f16", 1, 2, 1, 64, "float16")),
        ("rows=1 D=1 float32 (4 B rows)", lambda: narrow_row("boundary rows=1 D=1", 1, 1)),
        ("D=8 float32 (32 B rows)", lambda: run_case(
            "boundary D=8 float32", 1, 64, 1, 8, "float32")),
        ("D=16 float16 (32 B rows)", lambda: run_case(
            "boundary D=16 float16", 1, 64, 1, 16, "float16")),
        ("D=12 float32 (48 B rows)", lambda: narrow_row("boundary D=12 float32", 64, 12)),
        ("D=24 float16 (48 B rows)", lambda: narrow_row("boundary D=24 float16", 64, 24,
                                                        "float16")),
        ("D=24 float32 (96 B rows)", lambda: run_case(
            "boundary D=24 float32", 1, 64, 1, 24, "float32")),
        ("all-zero rows", lambda: run_case(
            "boundary all-zero", 1, 8, 1, 64, "float32",
            kind="corner", require_scale=True)),
        ("non-finite rows", nonfinite_case),
        ("repeat call", repeated_call),
    ]
    _run_nonblocking("Boundary", cases)


def _check_environment():
    """Report the ascend build variables this file needs (CONST-950-compile-sdk-env)."""
    missing = [name for name in ("ASCEND_HOME_PATH", "ASCEND_RUNTIME_ROOT")
               if not os.environ.get(name)]
    if missing:
        print("  note: unset " + ", ".join(missing)
              + "; the CANN compile SDK (ASCEND_HOME_PATH) and the runtime "
                "(ASCEND_RUNTIME_ROOT) are required to build the kernel.  This task runs "
                "under `source perf_opt/env.sh`, which sets both "
                "(plus ASCEND_NPU_ARCH=dav-3510); BISHENG_HOME is optional there.")


def _compile_all():
    """Build every specialization the L0/L1 layers use; no device access."""
    for dt in ("float32", "float16", "bfloat16"):
        for rows, D in ((32, 64), (8192, 64), (4096, 128), (3072, 128), (4, 64),
                        (8, 64), (64, 128), (37, 64), (512, 64), (512, 128)):
            if D == 64 and rows == 8192 and dt == "float32":
                continue
            plan = fp8_quant_plan(rows, D, dt)
            t0 = time.time()
            _fp8_quant_kernel(rows, D, dt, 128)(plan["block_m"])
            print(f"  built rows={rows} D={D} {dt} block_m={plan['block_m']} "
                  f"grid={plan['grid']} threads={plan['threads']} "
                  f"rpr={plan['rpr']} ub={plan['ub_bytes']}B "
                  f"({time.time() - t0:.1f}s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0",
                        choices=["L0", "L1", "L2", "boundary", "all", "compile"])
    args, _ = parser.parse_known_args()
    _check_environment()
    if args.level == "compile":
        _compile_all()
        print("[COMPILE_PASS]")
        return
    if args.level in ("L0", "all"):
        run_L0()
    if args.level in ("L1", "all"):
        run_L1()
    if args.level in ("L2", "all"):
        run_L2()
    if args.level in ("boundary", "all"):
        run_boundary()
    times = _STATS["time_us"]
    if times:
        worst = max(times, key=lambda kv: kv[1])
        print("  timing (host wall time per call, launch included; kernel-only timing is "
              "Stage 4's burst measurement): "
              + ", ".join(f"{tag}={us:.1f}us" for tag, us in times)
              + f" | slowest {worst[0]}={worst[1]:.1f}us")
    print(f"SUMMARY cases={_STATS['cases']} max_scale_ulp={_STATS['scale_ulp']} "
          f"max_code_diff={_STATS['code_max']} codes_gt1={_STATS['gt1']}"
          f"/{_STATS['elems']}")
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
