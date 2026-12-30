"""Ascend dense GQA forward that also reports each query row's log-sum-exp.

The Cube path (D=128, S_kv a multiple of 128, no window or softcap) packs 128
query rows per block head-major and walks the KV sequence in 128-key tiles:
QK and PV run on the Cube engine under a multistage Cube/Vector software
pipeline, the two AIV sub-cores run the online softmax as SIMD instructions,
and each block may run several query tiles back to back to amortise the block
dispatch.  The softmax keeps each block's running row maximum, rescale factor
and denominator as one 64-lane vector so the per-row bookkeeping costs a
handful of vector instructions rather than a pass over the rows, and it
scatters the probabilities straight into the compact NZ layout with ``vsstb``
so the Cube consumes them without an ND-to-NZ conversion pass.  Either way the
op writes the attention output and the natural-log log-sum-exp of every row.
Calls the Cube path cannot serve (other head sizes, windows, softcap) fall
back to the row-wise vector kernel below.
"""

from typing import ClassVar, Optional

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.attention.call_spec import (
    AttentionCall,
    GQADenseWithLSEFwdInterface,
)
from tileops.kernels.kernel_base import Kernel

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

    One mixed block owns ``BM`` packed query rows for one KV group and walks the
    KV sequence in ``BN`` tiles; each AIV sub-core keeps ``R = BM / 2`` rows.
    The first softmax pass applies the mask on diagonal tiles and collects
    one maximum per row. The second turns the de-interleaved scores into
    exponentials, sums each row and stores the probabilities straight into a
    compact NZ buffer.  ``maximum``, ``denom`` and ``alpha`` are updated once
    per tile as full 64-lane vector operations.
    """
    group = heads // heads_kv
    BM, BN, R = 128, 128, 64
    # For a square causal call each packed query tile ends on a 16-key
    # boundary. No row in this tile can see columns beyond that prefix.
    trim = is_causal and seq_len_q == seq_len_kv and group in (2, 4, 8)
    span = BM // group
    padded_rows = -(-(seq_len_q * group) // BM) * BM
    # On short, aligned calls combine two batches at the same KV head.
    # Both see the same number of tiles. Keep one state for each batch.
    chains = 2 if trim and group == 4 and seq_len_kv < 512 and batch % 2 == 0 else 1
    # Rotate ownership between waves so that one resident core does
    # not always get the longest tail. Avoid long runs of the same KV head.
    # For long MHA, let nearby cores fetch a shared K/V prefix.
    cluster = 4 if group == 1 and seq_len_kv >= 1024 and seq_len_q % (span * 4) == 0 else 1
    # MHA benefits from folding the final rescale into normalization.
    # With grouped heads an independent update overlaps better with PV.
    fold_last = group == 1
    # With an even group, two consecutive packed tiles sit in the
    # same causal KV block. Process the wider tile first, then reuse its
    # L1 K and V prefixes for the narrower tile.
    # For MHA the lower query finishes one key block earlier. Only
    # cache V across the pair so the K load can overlap the previous PV.
    pair_mha = (
        group == 1 and is_causal and seq_len_q == seq_len_kv
        and seq_len_kv >= 1024 and seq_len_kv % 256 == 0
    )
    short_pair = trim and group == 4 and seq_len_kv == 512
    adjacent = pair_mha or short_pair or (trim and group in (4, 8) and seq_len_kv >= 1024)
    if short_pair:
        rotation = 12
    elif adjacent and group == 4:
        rotation = 25
    else:
        rotation = 1 if seq_len_kv <= 512 else 5
    reuse_pv_rhs = short_pair or (adjacent and group == 8)
    gap = 2 if adjacent else 1
    pv_slots = 4 if adjacent else (3 if chains == 1 else 2)
    states = 2 if adjacent else chains
    q_shape = (2, BM, dim) if adjacent else (BM, dim)
    blocks = batch * heads_kv // chains
    tiles = padded_rows // BM
    kv_tiles = seq_len_kv // BN
    vec_dtype = f"{dtype}x128"

    # Softmax macros.  Pass 1 scales/masks the tile in place and records each
    # row's maximum; the row maximum, rescale factor and denominator vectors are
    # then updated for all R rows at once.  Pass 2 loads the rows back
    # de-interleaved (even/odd columns), so the two 64-lane exponential vectors
    # can be packed into one 128-lane dtype vector and written straight into
    # the compact NZ buffer with vsstb (stride = (R + 1) rows of C0 blocks).
    @T.macro
    def softmax_unmasked(bank, sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            dst_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot % 2, 0, 0], "w", R + 1, BN),
                dtype,
            )
            for r in range(R):
                x0 = S.vld(sc[slot % 2, r, 0], "NORM")
                x1 = S.vld(sc[slot % 2, r, 64], "NORM")
                rmax = S.vcmax(S.vmax(x0, x1, full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[bank, 0], "NORM")
            rm_v = S.vmuls(S.vld(rowmax_ub[0], "NORM"), T.float32(scale), full)
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[bank, 0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot % 3, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[bank, r], "BRC_B32")
                p0, p1 = S.vld2(sc[slot % 2, r, 0], "DINTLV_B32")
                e0 = S.vexpdif(S.vmuls(p0, T.float32(scale), full), m, full)
                e1 = S.vexpdif(S.vmuls(p1, T.float32(scale), full), m, full)
                rs = S.vcadd(S.vadd(e0, e1, full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                merged = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                dst_ptr = S.vsstb(
                    T.reinterpret(merged, vec_dtype),
                    dst_ptr,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[bank, 0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[bank, 0], l_new, full, "NORM_B32")

    @T.macro
    def softmax_masked_aligned(bank,
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot, sub, mt, step, vis_base
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            neg = S.vdup(T.float32(-3.402823e38), "float32", full)
            dst_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot % 2, 0, 0], "w", R + 1, BN),
                dtype,
            )
            idx = S.vci(T.int32(0), "int32")
            for rr in range(R // 2):
                for u in T.unroll(2):
                    r = rr * 2 + u
                    if span <= R and R % span == 0:
                        vis = vis_base + r % span
                    elif span >= R and span % R == 0:
                        vis = vis_base + sub * R + r
                    else:
                        vis = vis_base + (sub * R + r) % span
                    x0 = S.vmuls(S.vld(sc[slot % 2, r, 0], "NORM"), T.float32(scale), full)
                    x1 = S.vmuls(S.vld(sc[slot % 2, r, 64], "NORM"), T.float32(scale), full)
                    x0 = S.vsel(x0, neg, S.vcmps(idx, vis, full, op="lt"))
                    x1 = S.vsel(x1, neg, S.vcmps(idx, vis - 64, full, op="lt"))
                    S.vsts(sc[slot % 2, r, 0], x0, full, "NORM_B32")
                    S.vsts(sc[slot % 2, r, 64], x1, full, "NORM_B32")
                    rmax = S.vcmax(S.vmax(x0, x1, full), full)
                    S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[bank, 0], "NORM")
            rm_v = S.vld(rowmax_ub[0], "NORM")
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[bank, 0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot % 3, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for rr in range(R // 2):
                for u in T.unroll(2):
                    r = rr * 2 + u
                    m = S.vld(maximum[bank, r], "BRC_B32")
                    p0, p1 = S.vld2(sc[slot % 2, r, 0], "DINTLV_B32")
                    e0 = S.vexpdif(p0, m, full)
                    e1 = S.vexpdif(p1, m, full)
                    rs = S.vcadd(S.vadd(e0, e1, full), full)
                    S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                    c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                    c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                    merged = S.vor(
                        T.reinterpret(c0, "uint16x128"),
                        T.reinterpret(c1, "uint16x128"),
                        b16,
                    )
                    dst_ptr = S.vsstb(
                        T.reinterpret(merged, vec_dtype),
                        dst_ptr,
                        T.int32(((R + 1) << 16) | 1),
                        b16,
                        update=True,
                    )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[bank, 0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[bank, 0], l_new, full, "NORM_B32")

    @T.macro
    def softmax_half(bank,
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot, sub, mt, step, vis_base
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            neg = S.vdup(T.float32(-3.402823e38), "float32", full)
            dst_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot % 2, 0, 0], "w", R + 1, BN),
                dtype,
            )
            idx = S.vci(T.int32(0), "int32")
            for r in range(R):
                if span <= R and R % span == 0:
                    vis = vis_base + r % span
                elif span >= R and span % R == 0:
                    vis = vis_base + sub * R + r
                else:
                    vis = vis_base + (sub * R + r) % span
                x0 = S.vmuls(S.vld(sc[slot % 2, r, 0], "NORM"), T.float32(scale), full)
                x0 = S.vsel(x0, neg, S.vcmps(idx, vis, full, op="lt"))
                S.vsts(sc[slot % 2, r, 0], x0, full, "NORM_B32")
                rmax = S.vcmax(x0, full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[bank, 0], "NORM")
            rm_v = S.vld(rowmax_ub[0], "NORM")
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[bank, 0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot % 3, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[bank, r], "BRC_B32")
                p0 = S.vld(sc[slot % 2, r, 0], "NORM")
                e0 = S.vexpdif(p0, m, full)
                rs = S.vcadd(e0, full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                merged = S.vpack(T.reinterpret(c0, "uint32x64"), part=0)
                dst_ptr = S.vsstb(
                    T.reinterpret(merged, vec_dtype),
                    dst_ptr,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[bank, 0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[bank, 0], l_new, full, "NORM_B32")

    @T.macro
    def softmax_masked_generic(bank,
        sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, slot, sub, mt, step
    ):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            neg = S.vdup(T.float32(-3.402823e38), "float32", full)
            dst_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz[slot % 2, 0, 0], "w", R + 1, BN),
                dtype,
            )
            idx = S.vci(T.int32(0), "int32")
            for r in range(R):
                qi = mt * span + (sub * R + r) % span
                pos = qi + seq_len_kv - seq_len_q
                if is_causal:
                    vis_expr = T.max(0, T.min(BN, pos - step * BN + 1))
                else:
                    vis_expr = BN
                vis = T.if_then_else(qi < seq_len_q, vis_expr, 0)
                x0 = S.vmuls(S.vld(sc[slot % 2, r, 0], "NORM"), T.float32(scale), full)
                x1 = S.vmuls(S.vld(sc[slot % 2, r, 64], "NORM"), T.float32(scale), full)
                x0 = S.vsel(x0, neg, S.vcmps(idx, vis, full, op="lt"))
                x1 = S.vsel(x1, neg, S.vcmps(idx, vis - 64, full, op="lt"))
                S.vsts(sc[slot % 2, r, 0], x0, full, "NORM_B32")
                S.vsts(sc[slot % 2, r, 64], x1, full, "NORM_B32")
                rmax = S.vcmax(S.vmax(x0, x1, full), full)
                S.vsts(rowmax_ub[r], rmax, one, "ONEPT_B32")
            S.mem_bar("VST_VLD")
            old_m = S.vld(maximum[bank, 0], "NORM")
            rm_v = S.vld(rowmax_ub[0], "NORM")
            new_m = S.vmax(old_m, rm_v, full)
            S.vsts(maximum[bank, 0], new_m, full, "NORM_B32")
            alpha_v = S.vexpdif(old_m, new_m, full)
            S.vsts(alpha[slot % 3, 0], alpha_v, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in range(R):
                m = S.vld(maximum[bank, r], "BRC_B32")
                p0, p1 = S.vld2(sc[slot % 2, r, 0], "DINTLV_B32")
                e0 = S.vexpdif(p0, m, full)
                e1 = S.vexpdif(p1, m, full)
                rs = S.vcadd(S.vadd(e0, e1, full), full)
                S.vsts(rowsum_ub[r], rs, one, "ONEPT_B32")
                c0 = S.vcvt(e0, dtype, full, sat=False, part=0)
                c1 = S.vcvt(e1, dtype, full, sat=False, part=1)
                merged = S.vor(
                    T.reinterpret(c0, "uint16x128"),
                    T.reinterpret(c1, "uint16x128"),
                    b16,
                )
                dst_ptr = S.vsstb(
                    T.reinterpret(merged, vec_dtype),
                    dst_ptr,
                    T.int32(((R + 1) << 16) | 1),
                    b16,
                    update=True,
                )
            S.mem_bar("VST_VLD")
            l_old = S.vld(denom[bank, 0], "NORM")
            rsum = S.vld(rowsum_ub[0], "NORM")
            l_new = S.vadd(S.vmul(l_old, alpha_v, full), rsum, full)
            S.vsts(denom[bank, 0], l_new, full, "NORM_B32")

    @T.macro
    def init_state(bank, maximum, denom):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), "float32", full)
            neg_inf = S.vdup(-T.infinity("float32"), "float32", full)
            S.vsts(maximum[bank, 0], neg_inf, full, "NORM_B32")
            S.vsts(denom[bank, 0], zero, full, "NORM_B32")

    @T.macro
    def finalize_state(bank, acc, part, alpha, finish, fuse_last, maximum, denom, outrow, lse_ub):
        # The last PV in a single stream is consumed exactly once. Merge
        # its rescaling with normalization to avoid a full FP32 round trip.
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.vdup(T.float32(1.0), "float32", full)
            neg_inf = S.vdup(-T.infinity("float32"), "float32", full)
            den = S.vld(denom[bank, 0], "NORM")
            mx = S.vld(maximum[bank, 0], "NORM")
            lse_v = S.vadd(S.vln(den, full), mx, full)
            pos = S.vcmps(den, T.float32(0.0), full, op="gt")
            lse_v = S.vsel(lse_v, neg_inf, pos)
            S.vsts(lse_ub[0], lse_v, full, "NORM_B32")
            inv = S.vdiv(one, den, full)
            S.vsts(denom[bank, 0], inv, full, "NORM_B32")
            S.mem_bar("VST_VLD")
            if fuse_last:
                weights = S.vld(alpha[finish % 3, 0], "NORM")
            for r in range(R):
                if fuse_last:
                    weight = S.vselr(weights, S.vdup(r, "int32", full))
                inv_r = S.vld(denom[bank, r], "BRC_B32")
                for d in range(0, dim, 64):
                    if fuse_last:
                        updated = S.alloc_var("float32")
                        updated = S.vld(part[(finish - 1) % 3, r, d], "NORM")
                        S.vmadd(updated, weight, S.vld(part[finish % pv_slots, r, d], "NORM"), full)
                        q = S.vmul(updated, inv_r, full)
                    elif chains == 1:
                        q = S.vmul(S.vld(part[finish % pv_slots, r, d], "NORM"), inv_r, full)
                    else:
                        q = S.vmul(S.vld(acc[r, d], "NORM"), inv_r, full)
                    S.vsts(outrow[r, d], S.vcvt(q, dtype, full), full, "PK_B32")

    @T.macro
    def load_adjacent_q(q, ql, lane, b, mt, hk):
        for gh in T.serial(group):
            T.copy(q[b, mt * span : (mt + 1) * span, hk * group + gh, :],
                   ql[lane, gh * span : (gh + 1) * span, :])

    @T.macro
    def load_q(q, ql, qk_a, b, mt, hk):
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

        T.copy(ql, qk_a)

    @T.macro
    def scores(k, kl, qk_a, qk_b, qk, sc, b, mt, hk, step, dst):
        if trim:
            # L0B uses the compact N pitch of the following MAD.
            width_k = T.min(BN, (mt + 1) * span - step * BN)
            if not adjacent or dst == 0:
                T.copy(k[b, step * BN : step * BN + width_k, hk, :], kl[:width_k, :])
            T.copy(kl[:width_k, :], qk_b[:width_k, :])
            T.gemm(qk_a, qk_b[:width_k, :], qk[:, :width_k],
                   transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
            T.dual_copy(qk[:, :width_k], sc[dst, :, :width_k], unit_flag_ctrl=3)
        else:
            T.copy(k[b, step * BN : (step + 1) * BN, hk, :], kl)
            T.copy(kl, qk_b)
            T.gemm(qk_a, qk_b, qk, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
            T.dual_copy(qk, sc[dst, :, :], unit_flag_ctrl=3)

    @T.macro
    def probabilities(bank, sc, P_nz, maximum, denom, alpha, rowmax_ub, rowsum_ub, tile, sub, mt, it):
        if is_causal and seq_len_q % span == 0:
            if mt * span + seq_len_kv - seq_len_q >= (it + 1) * BN - 1:
                softmax_unmasked(bank,
                    sc, P_nz, maximum, denom, alpha,
                    rowmax_ub, rowsum_ub, tile,
                )
            elif trim and (mt + 1) * span - it * BN <= 64:
                softmax_half(bank,
                    sc, P_nz, maximum, denom, alpha,
                    rowmax_ub, rowsum_ub, tile, sub, mt, it,
                    mt * span + seq_len_kv - seq_len_q - it * BN + 1,
                )
            else:
                softmax_masked_aligned(bank,
                    sc, P_nz, maximum, denom, alpha,
                    rowmax_ub, rowsum_ub, tile, sub, mt, it,
                    mt * span + seq_len_kv - seq_len_q - it * BN + 1,
                )
        elif seq_len_q % span == 0:
            softmax_unmasked(bank,
                sc, P_nz, maximum, denom, alpha,
                rowmax_ub, rowsum_ub, tile,
            )
        else:
            softmax_masked_generic(bank,
                sc, P_nz, maximum, denom, alpha,
                rowmax_ub, rowsum_ub, tile, sub, mt, it,
            )

    @T.macro
    def apply_v(v, vl, P_nz, pl, pv_a, pv_b, pv, acc, part, b, mt, hk, t, s, first):
        T.dual_copy(P_nz[s, 0:R, :], pl)
        if trim:
            width_v = T.min(BN, (mt + 1) * span - t * BN)
            if not adjacent or s == 0:
                T.copy(v[b, t * BN : t * BN + width_v, hk, :], vl[:, :width_v], transpose=True)
            T.copy(pl[:, :width_v], pv_a[:, :width_v])
            # L0B keeps a fixed pitch for PV. The narrower query
            # reduces over a prefix of the preceding V tile.
            if not reuse_pv_rhs or s == 0:
                T.copy(vl[:, :width_v], pv_b[:, :width_v])
            T.gemm(pv_a[:, :width_v], pv_b[:, :width_v], pv,
                   transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        else:
            if not pair_mha or s == 0:
                T.copy(v[b, t * BN : (t + 1) * BN, hk, :], vl, transpose=True)
            T.copy(pl, pv_a)
            T.copy(vl, pv_b)
            T.gemm(pv_a, pv_b, pv, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        if chains == 1:
            # The first product seeds the numerator. Later products become
            # the new numerator in place after rescaling the preceding slot.
            idx = 2 * t + s if adjacent else t
            T.dual_copy(pv, part[idx % pv_slots, :, :], unit_flag_ctrl=3)
        elif first:
            T.dual_copy(pv, acc, unit_flag_ctrl=3)
        else:
            T.dual_copy(pv, part[s, :, :], unit_flag_ctrl=3)

    @T.macro
    def accumulate(acc, part, alpha, slot):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            for r in range(R):
                weight = S.vld(alpha[slot % 3, r], "BRC_B32")
                for d in range(0, dim, 64):
                    updated = S.alloc_var("float32")
                    updated = S.vld(acc[r, d], "NORM")
                    S.vmadd(
                        updated,
                        weight,
                        S.vld(part[slot % 2, r, d], "NORM"),
                        full,
                    )
                    S.vsts(acc[r, d], updated, full, "NORM_B32")

    @T.macro
    def accumulate_long(part, alpha, slot):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            weights = S.vld(alpha[slot % 3, 0], "NORM")
            for r in range(R):
                weight = S.vselr(weights, S.vdup(r, "int32", full))
                for d in range(0, dim, 64):
                    updated = S.alloc_var("float32")
                    updated = S.vld(part[(slot - gap) % pv_slots, r, d], "NORM")
                    S.vmadd(
                        updated,
                        weight,
                        S.vld(part[slot % pv_slots, r, d], "NORM"),
                        full,
                    )
                    S.vsts(part[slot % pv_slots, r, d], updated, full, "NORM_B32")

    @T.macro
    def write_result(outrow, lse_ub, out, lse, b, mt, hk, sub):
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

        if group == 1 and seq_len_q % BM == 0:
            T.copy(
                lse_ub,
                lse[b, hk, mt * BM + sub * R : mt * BM + (sub + 1) * R],
            )
        elif BM % group == 0 and R % span == 0 and seq_len_q % span == 0:
            for j in T.serial(R // span):
                gh = (sub * R) // span + j
                T.copy(
                    lse_ub[j * span : (j + 1) * span],
                    lse[b, hk * group + gh, mt * span : (mt + 1) * span],
                )
        else:
            with T.SimtVF(threads=64):
                for r in T.Parallel(R):
                    local = sub * R + r
                    qi = mt * span + local % span
                    hh = hk * group + local // span
                    if qi < seq_len_q:
                        lse[b, hh, qi] = lse_ub[r]

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq_len_q, heads, dim), dtype),
        k: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
        v: T.Tensor((batch, seq_len_kv, heads_kv, dim), dtype),
    ):
        out = T.empty((batch, seq_len_q, heads, dim), dtype)
        lse = T.empty((batch, heads, seq_len_q), "float32")
        tasks = blocks * (tiles // gap)
        grid = min(tasks, 28)
        with T.MixedKernel(grid) as (bx, sub):
            ql = T.alloc_l1(q_shape, dtype)
            kl = T.alloc_l1((BN, dim), dtype)
            vl = T.alloc_l1((dim, BN), dtype)
            pl = T.alloc_l1((BM, BN), dtype)
            qk_a = T.alloc_l0a((BM, dim), dtype)
            qk_b = T.alloc_l0b((BN, dim), dtype)
            pv_a = T.alloc_l0a((BM, BN), dtype)
            pv_b = T.alloc_l0b((dim, BN), dtype)
            qk = T.alloc_l0c((BM, BN), "float32")
            pv = T.alloc_l0c((BM, dim), "float32")
            sc = T.alloc_shared((2, R, dim), "float32")
            P_nz = T.alloc_shared((2, R + 1, BN), dtype)
            T.annotate_layout({P_nz: make_ascend_compact_nz_layout(P_nz)})
            # Single-stream PV writes t while the vector update consumes
            # t-1 and t-2. Alternating queries need t-3 as well because
            # the preceding numerator for t-1 is two products back.
            part = T.alloc_shared((pv_slots, R, dim), "float32")
            acc = T.alloc_shared((R, dim), "float32")
            maximum = T.alloc_shared((states, R), "float32")
            denom = T.alloc_shared((states, R), "float32")
            # Softmax writes alpha two iterations before its consumer.
            alpha = T.alloc_shared((3, R), "float32")
            rowmax_ub = T.alloc_shared((R,), "float32")
            rowsum_ub = T.alloc_shared((R,), "float32")
            lse_ub = T.alloc_shared((R,), "float32")
            outrow = T.alloc_shared((R, dim), dtype)
            for ti in T.serial((tasks + grid - 1) // grid):
                task = ti * grid + (bx + ti * rotation) % grid
                if task < tasks:
                    if adjacent:
                        bh = task % blocks
                        high = tiles - 1 - (task // blocks) * 2
                        length = high * 2 + 1 if pair_mha else (high // group + 1) * 2
                        b = bh // heads_kv
                        hk = bh % heads_kv
                        init_state(0, maximum, denom)
                        init_state(1, maximum, denom)
                        for step in T.serial(length + 3):
                            if step < length:
                                lane_q = step % 2
                                if step < 2:
                                    load_adjacent_q(q, ql, lane_q, b, high - lane_q, hk)
                                T.copy(ql[lane_q, :, :], qk_a)
                                scores(k, kl, qk_a, qk_b, qk, sc, b, high - lane_q, hk, T.truncdiv(step, 2), lane_q)
                            if step > 4:
                                accumulate_long(part, alpha, step - 3)
                            if step > 0 and step <= length:
                                bank = (step - 1) % 2
                                probabilities(bank, sc, P_nz, maximum, denom, alpha,
                                              rowmax_ub, rowsum_ub, step - 1, sub, high - bank, T.truncdiv(step - 1, 2))
                            if step >= 2 and step < length + 2:
                                t = step - 2
                                apply_v(v, vl, P_nz, pl, pv_a, pv_b, pv, acc, part,
                                        b, high - t % 2, hk, T.truncdiv(t, 2), t % 2, False)
                        for owner in T.serial(2):
                            # The last product belongs to the higher query
                            # for odd lengths and to the lower one otherwise.
                            finish = length - 1 - owner if pair_mha else length - 2 + owner
                            finalize_state(owner, acc, part, alpha, finish,
                                           False, maximum, denom, outrow, lse_ub)
                            write_result(outrow, lse_ub, out, lse, b, high - owner, hk, sub)
                    else:
                        bh = (task // cluster) % blocks
                        mt = tiles - 1 - task % cluster - task // (blocks * cluster) * cluster
                        if chains == 2:
                            # This path is square and causal. A valid query tile sees
                            # at least one K/V block. Expose the positive divisor even
                            # when the final wave has inactive tasks beyond the grid.
                            count = T.max(1, mt // group + 1)
                            # Carry tile parity across the batch boundary. The new
                            # batch starts with alpha=0 and its own max/denominator.
                            length = count * chains
                            for stage in T.serial(length + 3):
                                if stage >= 2 and stage < length + 2:
                                    t = (stage - 2) % count
                                    s = (stage - 2) % 2
                                    bh_v = bh + blocks * ((stage - 2) // count)
                                    apply_v(v, vl, P_nz, pl, pv_a, pv_b, pv, acc, part,
                                            bh_v // heads_kv, mt, bh_v % heads_kv, t, s, stage == 2)
                                if stage > 0 and stage <= length:
                                    bank = (stage - 1) // count
                                    it = (stage - 1) % count
                                    if it == 0:
                                        init_state(bank, maximum, denom)
                                    probabilities(bank, sc, P_nz, maximum, denom, alpha,
                                                  rowmax_ub, rowsum_ub, stage - 1, sub, mt, it)
                                if stage < length:
                                    step = stage % count
                                    bh_q = bh + blocks * (stage // count)
                                    if step == 0:
                                        load_q(q, ql, qk_a, bh_q // heads_kv, mt, bh_q % heads_kv)
                                    scores(k, kl, qk_a, qk_b, qk, sc, bh_q // heads_kv, mt,
                                           bh_q % heads_kv, step, stage % 2)
                                if stage > 3:
                                    accumulate(acc, part, alpha, stage - 3)
                                if stage >= 3 and (stage - 2) % count == 0:
                                    last = (stage - 3) // count
                                    bh_o = bh + blocks * last
                                    finalize_state(last, acc, part, alpha, 0, False,
                                                   maximum, denom, outrow, lse_ub)
                                    write_result(outrow, lse_ub, out, lse, bh_o // heads_kv,
                                                 mt, bh_o % heads_kv, sub)
                        else:
                            pos_max = (mt * BM + BM - 1) // group + seq_len_kv - seq_len_q
                            count = T.min(kv_tiles, pos_max // BN + 1) if is_causal else kv_tiles
                            b = bh // heads_kv
                            hk = bh % heads_kv
                            load_q(q, ql, qk_a, b, mt, hk)
                            init_state(0, maximum, denom)
                            # QK, softmax, PV and accumulation operate on four
                            # consecutive tiles. Alpha is read two iterations
                            # after softmax, so it needs three slots.
                            for step in T.serial(count + (2 if fold_last else 3)):
                                if step < count:
                                    scores(k, kl, qk_a, qk_b, qk, sc, b, mt, hk, step, step % 2)
                                if step > 0 and step <= count:
                                    probabilities(0, sc, P_nz, maximum, denom, alpha,
                                                  rowmax_ub, rowsum_ub, step - 1, sub, mt, step - 1)
                                if step > 3:
                                    accumulate_long(part, alpha, step - 3)
                                if step >= 2 and step < count + 2:
                                    t = step - 2
                                    apply_v(v, vl, P_nz, pl, pv_a, pv_b, pv, acc, part,
                                            b, mt, hk, t, t % 2, t == 0)
                            # A single tile has no previous numerator to rescale.
                            if not fold_last or count == 1:
                                finalize_state(0, acc, part, alpha, 0 if fold_last else count - 1, False,
                                               maximum, denom, outrow, lse_ub)
                            else:
                                finalize_state(0, acc, part, alpha, count - 1, True,
                                               maximum, denom, outrow, lse_ub)
                            write_result(outrow, lse_ub, out, lse, b, mt, hk, sub)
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


class AscendGQADenseWithLSEKernel(Kernel, GQADenseWithLSEFwdInterface):
    """Dense GQA with a packed Cube path and a general vector fallback."""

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
            # Packed query tiles must contain an integral span per head.
            and 128 % (heads // heads_kv) == 0
            # The fast max reduction scales after the max. A causal
            # query with no visible keys needs the empty-row fallback.
            and scale >= 0
            and (not is_causal or seq_len_q <= seq_len_kv)
            and not softcap
            and window_size_left < 0
            and window_size_right < 0
        )

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
