"""Ascend dense GQA forward that also reports each query row's log-sum-exp.

The Cube path (D=128, S_kv a multiple of 128, no window or softcap) packs 128
query rows per block head-major and walks the KV sequence in 128-key tiles:
QK and PV run on the Cube engine under a one-tile Cube/Vector software
pipeline, the two AIV sub-cores run the online softmax as SIMD instructions,
and each block may run several query tiles back to back to amortise the block
dispatch.  Either way the op writes the attention output and the natural-log
log-sum-exp of every row.  Calls the Cube path cannot serve (other head sizes,
windows, softcap) fall back to the row-wise vector kernel below.
"""

from typing import ClassVar, Optional

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend._registry import register_kernel_type
from tileops._kernels.attention.call_spec import (
    AttentionCall,
    GQADenseFwdInterface,
)
from tileops._kernels.kernel_base import Kernel

__all__ = ["AscendGQADenseWithLSEKernel"]


def _make_cube_lse_kernel(
    batch: int,
    seq_len_q: int,
    seq_len_kv: int,
    heads: int,
    heads_kv: int,
    dim: int,
    dtype: str,
    scale: float,
    softcap: float,
    is_causal: bool,
):
    """Cube flash-attention prefill that also reports the natural-log LSE.

    One mixed block owns a tile of ``BM`` packed query rows for one KV group; the
    KV sequence is walked in ``BN`` tiles.  QK and PV run on the Cube engine and
    each AIV sub-core keeps ``BM/2`` rows, which is what ``dual_copy`` splits.
    """
    group = heads // heads_kv
    BM, BN, R = 128, 128, 64
    # Query rows are packed head-major: a block owns ``span`` query positions for
    # every head of its KV group, so each head's rows are one strided 2D region in
    # BSHD and a block loads Q with ``group`` transfers instead of one per query
    # position.  What a short block pays is the DMA issue rate, not the bytes.
    span = BM // group
    padded_rows = -(-(seq_len_q * group) // BM) * BM
    blocks = batch * heads_kv
    tiles = padded_rows // BM
    kv_tiles = seq_len_kv // BN
    @T.prim_func
    def main(
        q: T.Tensor((batch, seq_len_q, heads, dim), dtype),
        k: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
        v: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
    ):
        out = T.empty((batch, seq_len_q, heads, dim), dtype)
        lse = T.empty((batch, heads, seq_len_q), "float32")
        # A block dispatch costs ~1.2 us, which is 5-18% of the short shapes'
        # whole kernel, so a block runs several (b, hk, mt) tasks back to back
        # when the grid is large enough to stay above ~4 waves of 28 cores.
        tasks = blocks * tiles
        per_block = 2 if tasks % 2 == 0 and tasks >= 4 * 28 else 1
        with T.MixedKernel(tasks // per_block) as (bx, sub):
            ql = T.alloc_l1((BM, dim), dtype)
            kl = T.alloc_l1((BN, dim), dtype)
            vl = T.alloc_l1((dim, BN), dtype)
            pl = T.alloc_l1((BM, BN), dtype)
            qk = T.alloc_l0c((BM, BN), "float32")
            pv = T.alloc_l0c((BM, dim), "float32")
            # Two slots let the Cube build tile ``t+1``'s scores while the vector
            # cores still consume tile ``t``'s.  One slot carries both the QK
            # result and the PV result: the PV copy overwrites a slot's scores
            # only after that tile's softmax has read them.
            sc = T.alloc_shared((2, R, dim), "float32")
            probs = T.alloc_shared((2, R, BN), dtype)
            acc = T.alloc_shared((R, dim), "float32")
            maximum = T.alloc_shared((R,), "float32")
            denom = T.alloc_shared((R,), "float32")
            alpha = T.alloc_shared((2, R), "float32")
            outrow = T.alloc_shared((R, dim), dtype)
            for ti in T.serial(per_block):
                task = bx * per_block + ti
                bh = task // tiles
                mt = tiles - 1 - task % tiles
                b = bh // heads_kv
                hk = bh % heads_kv

                # ``group == 1`` packs whole query rows per KV head, so one strided
                # region copy serves the tile.  Otherwise one copy per head of the
                # group; a partial tail block falls back to row copies.
                if group == 1 and seq_len_q % BM == 0:
                    T.copy(q[b, mt * BM : (mt + 1) * BM, hk, :], ql)
                elif BM % group == 0:
                    if (mt + 1) * span <= seq_len_q:
                        for gh in T.serial(group):
                            T.copy(
                                q[b, mt * span : (mt + 1) * span, hk * group + gh, :],
                                ql[gh * span : (gh + 1) * span, :],
                            )
                    else:
                        for rr in T.serial(BM):
                            qi = mt * span + rr % span
                            hh = hk * group + rr // span
                            if qi < seq_len_q:
                                T.copy(q[b, qi, hh, :], ql[rr, :])
                else:
                    for rr in T.serial(BM):
                        qi = mt * span + rr % span
                        hh = hk * group + rr // span
                        if qi < seq_len_q:
                            T.copy(q[b, qi, hh, :], ql[rr, :])
                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    one = T.simd.pset(32, "PAT_VL1")
                    zero = T.simd.vdup(T.float32(0.0), "float32", full)
                    neg_big = T.simd.vdup(T.float32(-1e30), "float32", full)
                    for r in range(R):
                        for d in range(0, dim, 64):
                            T.simd.vsts(acc[r, d], zero, full, "NORM_B32")
                        T.simd.vsts(maximum[r], neg_big, one, "ONEPT_B32")
                        T.simd.vsts(denom[r], zero, one, "ONEPT_B32")

                # Every KV tile before ``count`` is visible to at least one row of
                # this block (the causal case skips the rest), so the skip is the
                # loop bound rather than a per-tile guard.  A guarded body would make
                # the analysis treat every buffer it writes as conditionally written
                # and that is what stalled the cross-core flags before.
                pos_max = (mt * BM + BM - 1) // group + seq_len_kv - seq_len_q
                count = T.min(kv_tiles, pos_max // BN + 1) if is_causal else kv_tiles

                # Software pipeline: iteration ``step`` has the Cube build tile
                # ``step``'s scores while the vector cores run tile ``step``'s softmax
                # and finish tile ``step - 1``'s accumulation.  Run back to back, the
                # Cube idles through the whole softmax and the vector cores idle
                # through both gemms.  Tile ``t`` owns slot ``t % 2``.
                for step in T.serial(count + 1):
                    if step < count:
                        T.copy(k[b, step * BN : (step + 1) * BN, hk, :], kl)
                        T.gemm(ql, kl, qk, transpose_B=True, clear_accum=True)
                        T.dual_copy(qk, sc[step % 2, :, :])
                        # Vector-unit softmax for tile ``step``: one 128-lane-wide pass
                        # over the row's logits in two 64-float vectors.  The causal
                        # mask is a prefix (keys <= pos), so it becomes a lane count,
                        # and the row max, exponentials, sum and rescale all run as
                        # SIMD instructions.  It runs in the same iteration as the
                        # value gemm of the previous tile, so the exponentials hide
                        # behind the Cube instead of extending the critical path.
                        # A tile that ends at or before the first visible key of
                        # this block needs no mask at all: skip the two vsel and the
                        # lane-count arithmetic.  ``seq_len_q % span == 0`` is what
                        # guarantees there are no rows past S_q to mask either.
                        if is_causal and seq_len_q % span == 0:
                            if mt * span + seq_len_kv - seq_len_q >= (step + 1) * BN - 1:
                                with T.SimdVF():
                                    full = T.simd.pset(32, "PAT_ALL")
                                    one = T.simd.pset(32, "PAT_VL1")
                                    neg = T.simd.vdup(T.float32(-3.402823e38), "float32", full)
                                    for r in range(R):
                                        qi = mt * span + (sub * R + r) % span
                                        pos = qi + seq_len_kv - seq_len_q
                                        # Causal keeps a prefix of the tile; a non-causal
                                        # call sees every key.  Rows past S_q stay masked.
                                        x0 = T.simd.vmuls(
                                            T.simd.vld(sc[step % 2, r, 0], "NORM"),
                                            T.float32(scale),
                                            full,
                                        )
                                        x1 = T.simd.vmuls(
                                            T.simd.vld(sc[step % 2, r, 64], "NORM"),
                                            T.float32(scale),
                                            full,
                                        )
                                        rowmax = T.simd.vdupv(
                                            T.simd.vcmax(T.simd.vmax(x0, x1, full), full), full
                                        )
                                        oldmax = T.simd.vld(maximum[r], "BRC_B32")
                                        newmax = T.simd.vmax(oldmax, rowmax, full)
                                        weight = T.simd.vexpdif(oldmax, newmax, full)
                                        e0 = T.simd.vexpdif(x0, newmax, full)
                                        e1 = T.simd.vexpdif(x1, newmax, full)
                                        rowsum = T.simd.vcadd(T.simd.vadd(e0, e1, full), full)
                                        newsum = T.simd.vadd(
                                            T.simd.vmul(T.simd.vld(denom[r], "BRC_B32"), weight, full),
                                            rowsum,
                                            full,
                                        )
                                        T.simd.vsts(maximum[r], newmax, one, "ONEPT_B32")
                                        T.simd.vsts(denom[r], newsum, one, "ONEPT_B32")
                                        T.simd.vsts(alpha[step % 2, r], weight, one, "ONEPT_B32")
                                        T.simd.vsts(
                                            probs[step % 2, r, 0],
                                            T.simd.vcvt(e0, dtype, full),
                                            full,
                                            "PK_B32",
                                        )
                                        T.simd.vsts(
                                            probs[step % 2, r, 64],
                                            T.simd.vcvt(e1, dtype, full),
                                            full,
                                            "PK_B32",
                                        )
                            else:
                                with T.SimdVF():
                                    full = T.simd.pset(32, "PAT_ALL")
                                    one = T.simd.pset(32, "PAT_VL1")
                                    neg = T.simd.vdup(T.float32(-3.402823e38), "float32", full)
                                    for r in range(R):
                                        qi = mt * span + (sub * R + r) % span
                                        pos = qi + seq_len_kv - seq_len_q
                                        # Causal keeps a prefix of the tile; a non-causal
                                        # call sees every key.  Rows past S_q stay masked.
                                        if is_causal:
                                            vis_expr = T.max(0, T.min(BN, pos - step * BN + 1))
                                        else:
                                            vis_expr = BN
                                        vis = T.if_then_else(qi < seq_len_q, vis_expr, 0)
                                        x0 = T.simd.vmuls(
                                            T.simd.vld(sc[step % 2, r, 0], "NORM"),
                                            T.float32(scale),
                                            full,
                                        )
                                        x1 = T.simd.vmuls(
                                            T.simd.vld(sc[step % 2, r, 64], "NORM"),
                                            T.float32(scale),
                                            full,
                                        )
                                        x0 = T.simd.vsel(
                                            x0, neg, T.simd.update_mask(T.max(0, T.min(64, vis)), 32)
                                        )
                                        x1 = T.simd.vsel(
                                            x1, neg, T.simd.update_mask(T.max(0, T.min(64, vis - 64)), 32)
                                        )
                                        rowmax = T.simd.vdupv(
                                            T.simd.vcmax(T.simd.vmax(x0, x1, full), full), full
                                        )
                                        oldmax = T.simd.vld(maximum[r], "BRC_B32")
                                        newmax = T.simd.vmax(oldmax, rowmax, full)
                                        weight = T.simd.vexpdif(oldmax, newmax, full)
                                        e0 = T.simd.vexpdif(x0, newmax, full)
                                        e1 = T.simd.vexpdif(x1, newmax, full)
                                        rowsum = T.simd.vcadd(T.simd.vadd(e0, e1, full), full)
                                        newsum = T.simd.vadd(
                                            T.simd.vmul(T.simd.vld(denom[r], "BRC_B32"), weight, full),
                                            rowsum,
                                            full,
                                        )
                                        T.simd.vsts(maximum[r], newmax, one, "ONEPT_B32")
                                        T.simd.vsts(denom[r], newsum, one, "ONEPT_B32")
                                        T.simd.vsts(alpha[step % 2, r], weight, one, "ONEPT_B32")
                                        T.simd.vsts(
                                            probs[step % 2, r, 0],
                                            T.simd.vcvt(e0, dtype, full),
                                            full,
                                            "PK_B32",
                                        )
                                        T.simd.vsts(
                                            probs[step % 2, r, 64],
                                            T.simd.vcvt(e1, dtype, full),
                                            full,
                                            "PK_B32",
                                        )
                        elif seq_len_q % span == 0:
                                with T.SimdVF():
                                    full = T.simd.pset(32, "PAT_ALL")
                                    one = T.simd.pset(32, "PAT_VL1")
                                    neg = T.simd.vdup(T.float32(-3.402823e38), "float32", full)
                                    for r in range(R):
                                        qi = mt * span + (sub * R + r) % span
                                        pos = qi + seq_len_kv - seq_len_q
                                        # Causal keeps a prefix of the tile; a non-causal
                                        # call sees every key.  Rows past S_q stay masked.
                                        x0 = T.simd.vmuls(
                                            T.simd.vld(sc[step % 2, r, 0], "NORM"),
                                            T.float32(scale),
                                            full,
                                        )
                                        x1 = T.simd.vmuls(
                                            T.simd.vld(sc[step % 2, r, 64], "NORM"),
                                            T.float32(scale),
                                            full,
                                        )
                                        rowmax = T.simd.vdupv(
                                            T.simd.vcmax(T.simd.vmax(x0, x1, full), full), full
                                        )
                                        oldmax = T.simd.vld(maximum[r], "BRC_B32")
                                        newmax = T.simd.vmax(oldmax, rowmax, full)
                                        weight = T.simd.vexpdif(oldmax, newmax, full)
                                        e0 = T.simd.vexpdif(x0, newmax, full)
                                        e1 = T.simd.vexpdif(x1, newmax, full)
                                        rowsum = T.simd.vcadd(T.simd.vadd(e0, e1, full), full)
                                        newsum = T.simd.vadd(
                                            T.simd.vmul(T.simd.vld(denom[r], "BRC_B32"), weight, full),
                                            rowsum,
                                            full,
                                        )
                                        T.simd.vsts(maximum[r], newmax, one, "ONEPT_B32")
                                        T.simd.vsts(denom[r], newsum, one, "ONEPT_B32")
                                        T.simd.vsts(alpha[step % 2, r], weight, one, "ONEPT_B32")
                                        T.simd.vsts(
                                            probs[step % 2, r, 0],
                                            T.simd.vcvt(e0, dtype, full),
                                            full,
                                            "PK_B32",
                                        )
                                        T.simd.vsts(
                                            probs[step % 2, r, 64],
                                            T.simd.vcvt(e1, dtype, full),
                                            full,
                                            "PK_B32",
                                        )
                        else:
                                with T.SimdVF():
                                    full = T.simd.pset(32, "PAT_ALL")
                                    one = T.simd.pset(32, "PAT_VL1")
                                    neg = T.simd.vdup(T.float32(-3.402823e38), "float32", full)
                                    for r in range(R):
                                        qi = mt * span + (sub * R + r) % span
                                        pos = qi + seq_len_kv - seq_len_q
                                        # Causal keeps a prefix of the tile; a non-causal
                                        # call sees every key.  Rows past S_q stay masked.
                                        if is_causal:
                                            vis_expr = T.max(0, T.min(BN, pos - step * BN + 1))
                                        else:
                                            vis_expr = BN
                                        vis = T.if_then_else(qi < seq_len_q, vis_expr, 0)
                                        x0 = T.simd.vmuls(
                                            T.simd.vld(sc[step % 2, r, 0], "NORM"),
                                            T.float32(scale),
                                            full,
                                        )
                                        x1 = T.simd.vmuls(
                                            T.simd.vld(sc[step % 2, r, 64], "NORM"),
                                            T.float32(scale),
                                            full,
                                        )
                                        x0 = T.simd.vsel(
                                            x0, neg, T.simd.update_mask(T.max(0, T.min(64, vis)), 32)
                                        )
                                        x1 = T.simd.vsel(
                                            x1, neg, T.simd.update_mask(T.max(0, T.min(64, vis - 64)), 32)
                                        )
                                        rowmax = T.simd.vdupv(
                                            T.simd.vcmax(T.simd.vmax(x0, x1, full), full), full
                                        )
                                        oldmax = T.simd.vld(maximum[r], "BRC_B32")
                                        newmax = T.simd.vmax(oldmax, rowmax, full)
                                        weight = T.simd.vexpdif(oldmax, newmax, full)
                                        e0 = T.simd.vexpdif(x0, newmax, full)
                                        e1 = T.simd.vexpdif(x1, newmax, full)
                                        rowsum = T.simd.vcadd(T.simd.vadd(e0, e1, full), full)
                                        newsum = T.simd.vadd(
                                            T.simd.vmul(T.simd.vld(denom[r], "BRC_B32"), weight, full),
                                            rowsum,
                                            full,
                                        )
                                        T.simd.vsts(maximum[r], newmax, one, "ONEPT_B32")
                                        T.simd.vsts(denom[r], newsum, one, "ONEPT_B32")
                                        T.simd.vsts(alpha[step % 2, r], weight, one, "ONEPT_B32")
                                        T.simd.vsts(
                                            probs[step % 2, r, 0],
                                            T.simd.vcvt(e0, dtype, full),
                                            full,
                                            "PK_B32",
                                        )
                                        T.simd.vsts(
                                            probs[step % 2, r, 64],
                                            T.simd.vcvt(e1, dtype, full),
                                            full,
                                            "PK_B32",
                                        )
                    if step > 0:
                        t = step - 1
                        s = t % 2
                        T.dual_copy(probs[s, :, :], pl)
                        T.copy(v[b, t * BN : (t + 1) * BN, hk, :], vl, transpose=True)
                        T.gemm(pl, vl, pv, transpose_B=True, clear_accum=True)
                        T.dual_copy(pv, sc[s, :, :])
                        # Rescale-and-accumulate tile ``t`` once its PV has landed;
                        # the tile's alpha was saved when its softmax ran.
                        with T.SimdVF():
                            full = T.simd.pset(32, "PAT_ALL")
                            for r in range(R):
                                weight = T.simd.vld(alpha[s, r], "BRC_B32")
                                for d in range(0, dim, 64):
                                    updated = T.simd.vadd(
                                        T.simd.vmul(T.simd.vld(acc[r, d], "NORM"), weight, full),
                                        T.simd.vld(sc[s, r, d], "NORM"),
                                        full,
                                    )
                                    T.simd.vsts(acc[r, d], updated, full, "NORM_B32")

                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    for r in range(R):
                        den = T.simd.vld(denom[r], "BRC_B32")
                        for d in range(0, dim, 64):
                            q = T.simd.vdiv(T.simd.vld(acc[r, d], "NORM"), den, full)
                            T.simd.vsts(
                                outrow[r, d], T.simd.vcvt(q, dtype, full), full, "PK_B32"
                            )
                # Same head-major packing as the Q load: one store per head of the
                # group, or row copies when the block (or the sequence) is partial.
                if group == 1 and seq_len_q % BM == 0:
                    T.copy(
                        outrow,
                        out[b, mt * BM + sub * R : mt * BM + (sub + 1) * R, hk, :],
                    )
                elif BM % group == 0 and R % span == 0 and seq_len_q % span == 0:
                    for j in T.serial(R // span):
                        gh = (sub * R) // span + j
                        T.copy(
                            outrow[j * span : (j + 1) * span, :],
                            out[b, mt * span : (mt + 1) * span, hk * group + gh, :],
                        )
                else:
                    for r in T.serial(R):
                        local = sub * R + r
                        qi = mt * span + local % span
                        hh = hk * group + local // span
                        if qi < seq_len_q:
                            T.copy(outrow[r, :], out[b, qi, hh, :])
                with T.SimtVF(threads=64):
                    for r in T.Parallel(R):
                        local = sub * R + r
                        qi = mt * span + local % span
                        hh = hk * group + local // span
                        if qi < seq_len_q:
                            lse[b, hh, qi] = T.if_then_else(
                                denom[r] > 0,
                                maximum[r] + T.log(denom[r]),
                                -T.infinity("float32"),
                            )
        return out, lse

    return tilelang.compile(
        main,
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )


def _make_gqa_lse_kernel(
    batch: int,
    seq_len_q: int,
    seq_len_kv: int,
    heads: int,
    heads_kv: int,
    dim: int,
    dtype: str,
    scale: float,
    softcap: float,
    window_size_left: int,
    window_size_right: int,
    is_causal: bool,
    num_blocks: int,
):
    """One query-head row per AI core; the KV sequence is walked in dense tiles."""
    # KV rows per tile. The shared K/V tile's row is ``dim`` elements, so 32B alignment
    # requires ``dim`` to be a multiple of 16 for a 16-bit dtype, which ``refusal`` names.
    # Measured on the llama-8b-short shape, 64- and 128-row tiles ran about 3x slower, so
    # the tile stays at the width where the row-wise dot product reads best.
    key_tile = 32
    group = heads // heads_kv
    tiles = (seq_len_kv + key_tile - 1) // key_tile
    tasks = batch * seq_len_q * heads
    grid = min(num_blocks, tasks)
    steps = (tasks + grid - 1) // grid

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq_len_q, heads, dim), dtype),
        k: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
        v: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
        out: T.Tensor((batch, seq_len_q, heads, dim), dtype),
        lse: T.Tensor((batch, heads, seq_len_q), "float32"),
    ):
        with T.Kernel(grid) as bx:
            qv = T.alloc_shared((dim,), dtype)
            kt = T.alloc_shared((key_tile, dim), dtype)
            vt = T.alloc_shared((key_tile, dim), dtype)
            acc = T.alloc_shared((dim,), "float32")
            mx = T.alloc_shared((1,), "float32")
            sm = T.alloc_shared((1,), "float32")

            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    h = task % heads
                    rest = task // heads
                    s = rest % seq_len_q
                    b = rest // seq_len_q
                    hkv = h // group
                    # Query row s sits at KV position p, bottom-right aligned with the KV
                    # sequence; the causal mask and both windows are read against it.
                    p = s + seq_len_kv - seq_len_q
                    lo = p - window_size_left if window_size_left >= 0 else 0
                    hi = p if is_causal else seq_len_kv - 1
                    if window_size_right >= 0:
                        hi = T.min(hi, p + window_size_right)

                    T.copy(q[b, s, h, :], qv)
                    with T.SimtVF(threads=64):
                        for d in T.Parallel(dim):
                            acc[d] = 0.0
                        for i in T.Parallel(1):
                            mx[i] = -T.infinity("float32")
                            sm[i] = 0.0

                    for t in T.serial(tiles):
                        for j in T.serial(key_tile):
                            # A tile past the end of the KV sequence reads the last row and
                            # is masked below, so the copy stays in bounds.
                            row = T.max(0, T.min(t * key_tile + j, seq_len_kv - 1))
                            T.copy(k[b, row, hkv, :], kt[j, :])
                            T.copy(v[b, row, hkv, :], vt[j, :])

                        with T.SimtVF(threads=64):
                            score = T.alloc_fragment((key_tile,), "float32")
                            mx_new = T.alloc_fragment((1,), "float32")
                            rescale = T.alloc_fragment((1,), "float32")
                            tsum = T.alloc_fragment((1,), "float32")
                            mred = T.alloc_reducer((1,), "float32", op="max")
                            sred = T.alloc_reducer((1,), "float32", op="sum")
                            for j in T.Parallel(key_tile):
                                score[j] = 0.0
                            for d in T.serial(dim):
                                for j in T.Parallel(key_tile):
                                    score[j] = score[j] + T.cast(qv[d], "float32") * T.cast(
                                        kt[j, d], "float32"
                                    )
                            for j in T.Parallel(key_tile):
                                kpos = t * key_tile + j
                                z = score[j] * scale
                                if softcap > 0:
                                    z = softcap * T.tanh(z / softcap)
                                score[j] = T.if_then_else(
                                    (kpos < seq_len_kv) & (kpos >= lo) & (kpos <= hi),
                                    z,
                                    -T.infinity("float32"),
                                )
                            T.reducer_init(mred)
                            for j in T.Parallel(key_tile):
                                T.reducer_update(mred[0], score[j])
                            T.finalize_reducer(mred, mx_new)
                            for i in T.Parallel(1):
                                mx_new[i] = T.max(mx_new[i], mx[i])
                                # A tile with no visible key leaves the running max at
                                # -inf; the neutral value keeps the rescale at 0 instead
                                # of exp(-inf - -inf), which is NaN and would poison the
                                # accumulator for every later tile.
                                mx_new[i] = T.if_then_else(
                                    mx_new[i] == -T.infinity("float32"), 0.0, mx_new[i]
                                )
                                rescale[i] = T.exp(mx[i] - mx_new[i])
                            for d in T.Parallel(dim):
                                acc[d] = acc[d] * rescale[0]
                            T.reducer_init(sred)
                            for j in T.Parallel(key_tile):
                                score[j] = T.exp(score[j] - mx_new[0])
                                T.reducer_update(sred[0], score[j])
                            T.finalize_reducer(sred, tsum)
                            for j in T.serial(key_tile):
                                for d in T.Parallel(dim):
                                    acc[d] = acc[d] + score[j] * T.cast(vt[j, d], "float32")
                            for i in T.Parallel(1):
                                sm[i] = sm[i] * rescale[i] + tsum[i]
                                mx[i] = mx_new[i]

                    with T.SimtVF(threads=64):
                        for d in T.Parallel(dim):
                            out[b, s, h, d] = T.cast(
                                T.if_then_else(sm[0] > 0, acc[d] / sm[0], 0.0), dtype
                            )
                        for i in T.Parallel(1):
                            # Natural log, as flash-attn returns it; a row that saw no key
                            # has an empty sum and reports -inf.
                            lse[b, h, s] = T.if_then_else(
                                sm[0] > 0,
                                mx[0] + T.log(sm[0]),
                                -T.infinity("float32"),
                            )

    return tilelang.compile(main, target="ascend")


class AscendGQADenseWithLSEKernel(Kernel, GQADenseFwdInterface):
    """Ascend dense GQA forward with log-sum-exp: one query head row per AI core."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: AttentionCall) -> Optional[str]:
        """The calls this implementation serves."""
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        if call.dim <= 0 or call.dim % 16 != 0:
            return "requires a head dimension that is a positive multiple of 16"
        if call.heads_kv <= 0 or call.heads % call.heads_kv != 0:
            return "requires H_kv > 0 and H divisible by H_kv"
        if call.batch <= 0 or call.max_seqlen_q <= 0 or call.seqlen_kv <= 0:
            return "requires positive shapes"
        if call.is_fp8:
            return "does not serve FP8"
        if call.fuse_rope:
            return "does not serve fused RoPE"
        return None

    @classmethod
    def entry_for(cls, call: AttentionCall):
        scale = call.sm_scale if call.sm_scale is not None else call.dim**-0.5
        args = (
            call.batch,
            call.max_seqlen_q,
            call.seqlen_kv,
            call.heads,
            call.heads_kv,
            call.dim,
            scale,
            call.softcap,
            call.window_size_left,
            call.window_size_right,
            call.is_causal,
        )
        device_index = call.device.index if call.device is not None else None
        return (args, call.dtype, device_index), lambda: cls(
            *args, dtype=call.dtype, device_index=device_index
        )

    def __init__(
        self,
        batch: int,
        seq_len_q: int,
        seq_len_kv: int,
        heads: int,
        heads_kv: int,
        dim: int,
        scale: float,
        softcap: float,
        window_size_left: int,
        window_size_right: int,
        is_causal: bool,
        dtype: torch.dtype = torch.bfloat16,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.batch = batch
        self.seq_len_q = seq_len_q
        self.seq_len_kv = seq_len_kv
        self.heads = heads
        self.heads_kv = heads_kv
        self.dim = dim
        self.scale = scale
        self.softcap = softcap
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.is_causal = is_causal
        self.dtype = dtype
        self._kernel = None
        # The Cube path tiles a square 128-key block and has no window or softcap
        # term; those calls keep the row-wise vector kernel.
        self._cube = (
            dim == 128
            and seq_len_kv % 128 == 0
            and not softcap
            and window_size_left < 0
            and window_size_right < 0
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_scale: Optional[torch.Tensor] = None,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if any(t is not None for t in (q_scale, k_scale, v_scale, rope_cos, rope_sin, sinks)):
            raise ValueError(
                "AscendGQADenseWithLSEKernel serves neither FP8 scales, fused RoPE nor sinks"
            )
        self._require_devices(q=q, k=k, v=v)
        if self._cube:
            if self._kernel is None:
                self._kernel = _make_cube_lse_kernel(
                    self.batch,
                    self.seq_len_q,
                    self.seq_len_kv,
                    self.heads,
                    self.heads_kv,
                    self.dim,
                    "float16" if self.dtype == torch.float16 else "bfloat16",
                    self.scale,
                    self.softcap,
                    self.is_causal,
                )
            return self._kernel(q, k, v)
        if self._kernel is None:
            # One block per query-head row, capped at the physical core count so the
            # scheduler can overlap rows; the task loop covers the remainder.
            num_blocks = min(self.batch * self.seq_len_q * self.heads, 256)
            self._kernel = _make_gqa_lse_kernel(
                self.batch,
                self.seq_len_q,
                self.seq_len_kv,
                self.heads,
                self.heads_kv,
                self.dim,
                "float16" if self.dtype == torch.float16 else "bfloat16",
                self.scale,
                self.softcap,
                self.window_size_left,
                self.window_size_right,
                self.is_causal,
                num_blocks,
            )
        out = torch.empty(
            (self.batch, self.seq_len_q, self.heads, self.dim), device=q.device, dtype=q.dtype
        )
        lse = torch.empty(
            (self.batch, self.heads, self.seq_len_q), device=q.device, dtype=torch.float32
        )
        self._kernel(q, k, v, out, lse)
        return out, lse


register_kernel_type("GQADenseWithLSEFwdOp", "ascend", AscendGQADenseWithLSEKernel)
