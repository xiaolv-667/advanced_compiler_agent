"""Streaming radix selection and logit masks with bounded unified-buffer storage."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.sampling.radix_reduce import (
    _mass_cache_tile,
    _mass_tile,
    _mass_ws4_tile,
    _mass_ws_tile,
    _max_tile,
    _maybe_compact,
    _p2d_boundary_vec,
    _p2d_classify,
    _p2d_hist_quad_chunk,
    _p2d_hist_quad_fast,
    _p2d_hist_sb8_chunk,
    _p2d_hist_sb8_fast,
    _p2d_lin_compact_fast,
    _p2d_mask_special_slice,
    _p2d_mask_write_slice,
    _p2d_mass,
    _p2d_mass_ge_chunk,
    _p2d_max_nan_u16,
    _p2d_maxkey,
    _p2d_sub_sat,
    _p2d_sync_touch,
    _p2d_w4_ub_scan,
    _p3_scan_compact,
    _prob_mask_tile,
    _rank_tile,
    _ub_boundary_vec,
    _ub_mask_general,
    _ub_mask_key16,
    _ub_mask_top,
    _ub_mass_ge_val,
    _w4_pass,
    _w4_ub_scan,
    _zw_bounds_coarse_b,
    _zw_fine_mass,
    _zw_fine_mass_fast,
    _zw_hist_1024,
    _zw_hist_1024_fast,
    _zw_hist_coarse,
    _zw_hist_coarse_fast,
    _zw_hist_sb8,
    _zw_hist_sb8_fast,
    _zw_key_scalar,
    _zw_key_weights,
    _zw_key_weights_cap,
    _zw_lin_bounds,
    _zw_lin_compact,
    _zw_lin_hist,
    _zw_mass_tile,
    _zw_max_nan_u16,
    _zw_row_pass2,
    _zw_row_pass3_linear,
    _zw_row_pass3_quad,
    _zw_row_pass3_sb8,
    _zw_row_pass3_two,
    _zw_row_pass4,
    _zw_vfk,
    _zw_zero_vecs,
)
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.sampling.call_spec import (
    TopKMaskFwdInterface,
    TopKTopPMaskFwdInterface,
    TopPMaskFwdInterface,
)

__all__ = [
    "AscendTopKMaskKernel",
    "AscendTopKTopPMaskKernel",
    "AscendTopPMaskKernel",
]


def _key(value, shift):
    value = T.cast(value, "float32")
    bits = T.reinterpret(T.if_then_else(value == 0, T.float32(0), value), "uint32")
    return (
        T.if_then_else(
            T.isnan(value),
            T.uint32(0xFFFFFFFF),
            T.if_then_else(bits >> 31 != 0, ~bits, bits ^ T.uint32(0x80000000)),
        )
        >> shift
    )


def _value_from_key(key, shift):
    full = key << shift
    full = T.if_then_else(full >> 31 == 0, full | T.uint32((1 << shift) - 1), full)
    raw = T.if_then_else(full >> 31 == 0, ~full, full ^ T.uint32(0x80000000))
    return T.reinterpret(raw, "float32")


def _sub_sat(k, d):
    """Unsigned saturated subtraction ``max(k - d, 0)`` for the key anchors."""
    return T.if_then_else(k > T.uint32(d), k - T.uint32(d), T.uint32(0))


def _fp16_key19_to_key16(k19):
    """Convert production fp16 19-bit ordered key to native fp16 16-bit ordered key."""
    val = _value_from_key(k19, 13)
    h = T.cast(val, "float16")
    raw = T.reinterpret(h, "uint16")
    raw = T.if_then_else(raw == T.uint16(0x8000), T.uint16(0), raw)
    key16 = T.if_then_else(
        raw >= T.uint16(0x8000), raw ^ T.uint16(0xFFFF), raw ^ T.uint16(0x8000)
    )
    return T.cast(key16, "uint32")


@functools.lru_cache(maxsize=256)
def _build(batch, vocab, dtype, mode):
    # Two row tiles plus reduction scratch fit in UB for every supported dtype.
    width = min(16384, max(64, tilelang.next_power_of_2(vocab)))
    chunks = (vocab + width - 1) // width
    padded = chunks * width
    blocks = min(batch, 56)
    shift = 16 if dtype == "bfloat16" else 13 if dtype == "float16" else 0
    bits = 32 - shift
    # Adaptive anchors.  Low p keeps a nucleus close to the row maximum, so a
    # dense positive bracket (4/5 passes) is enough.  High p can reach across
    # zero; use the cross-zero anchors and fall back only in the narrow gap.
    # All dtypes have a cross-zero configuration now (fp32 included).
    P_SPLIT = 0.82
    if dtype == "bfloat16":
        P3, PB3 = 255, 8
        P2, PB2 = 511, 8
        P1, PB1 = 1535, 10
        D3, B3 = 1023, 10
        K2, K1 = 0x4380, 0x3F80
        B1C = 10
    elif dtype == "float16":
        P3, PB3 = 1023, 10
        P2, PB2 = 2047, 10
        P1, PB1 = 6143, 12
        D3, B3 = 16383, 14
        K2, K1 = 0x233FE, 0x1F3FF
        B1C = 14
    else:
        P3, PB3 = 4194303, 22
        P2, PB2 = 8388607, 22
        P1, PB1 = 25165823, 24
        D3, B3 = 1073741823, 30
        K2, K1 = 0x7FFFFFFF, 0x40000000
        B1C = 30
    has_k = mode in ("top_k", "top_k_top_p")
    has_p = mode in ("top_p", "top_k_top_p")
    w_in_ub = has_p and dtype != "float32" and chunks <= 2
    # Explicit static double buffer for the L2-resident weight tile (P0-2). fp32 keeps
    # the single buffer: two 64 KiB tiles plus x_ub/y_ub would exceed the 216 KiB UB.
    # P2-A: a single-row launch (batch == 1) has no second row to amortise the
    # double-buffer prologue/tail; the single-buffer path is ~4% faster there.
    dbuf = has_p and dtype != "float32" and chunks > 2 and batch > 1
    # P0: stream-compact surviving weights into UB (w_ub) after `compact_at` passes.
    compact_mode = dbuf and not has_k and vocab % 64 == 0
    compact_at = 1 if dtype == "bfloat16" else 2
    n_pair = chunks // 2
    zw_enabled = (
        has_p and not has_k and dtype != "float32"
        and batch > 1 and chunks > 2 and vocab % 128 == 0
    )
    zw_dense_floor = 0.0625 if dtype == "float16" else -3.4e38
    zw_key_off = 0 if dtype == "bfloat16" else 0x54000

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        K: T.Tensor((batch,), "int32"),
        P: T.Tensor((batch,), "float32"),
        W: T.Tensor((T.dynamic("ws"),), "float32"),
        Y: T.Tensor((batch, vocab), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((width,), dtype)
            y = T.alloc_shared((width,), dtype)
            if has_p:
                w_ub = T.alloc_shared(
                    (chunks * width if w_in_ub else width,), "float32"
                )
                if dbuf:
                    w_ub2 = T.alloc_shared((width,), "float32")
            stats = T.alloc_shared((64,), "float32")
            above_ub = T.alloc_shared((32,), "float32")
            param = T.alloc_shared((8,), "float32")
            kval = T.alloc_shared((8,), "int32")
            count_out = T.alloc_shared((8,), "int32")
            if zw_enabled:
                hist_i = T.view(w_ub, shape=(width,), dtype="int32")
                x16 = T.view(x, shape=(width,), dtype="uint16")
                y16 = T.view(y, shape=(width,), dtype="uint16")
                ex_ub = T.alloc_shared((128,), "uint16")
                zw_stats = T.alloc_shared((32,), "float32")
                zw_tmp = T.alloc_shared((8,), "int32")
                zw_u = T.alloc_shared((8,), "uint32")
                zw_bounds = T.alloc_shared((16,), "int32")
                zw_lin_cnt = T.alloc_shared((8,), "int32")
                zw_lin_f = T.alloc_shared((8,), "float32")
                mn_ub = T.alloc_shared((128,), "uint16")
            for r in T.serial(T.ceildiv(batch, blocks)):
                row = r * blocks + bx
                if row < batch:
                    if mode != "top_k":
                        T.copy(P[row : row + 1], param[:1])
                    if has_k:
                        T.copy(K[row : row + 1], kval[:1])
                    maximum = T.alloc_var("float32", init=-T.infinity("float32"))
                    nan_seen = T.alloc_var("float32", init=0)
                    if has_p:
                        if zw_enabled:
                            _zw_zero_vecs(mn_ub, 1, "uint16")
                            for chunk in T.serial(chunks):
                                start = chunk * width
                                count = T.min(width, vocab - start)
                                T.copy(X[row, start : start + count], x[:count])
                                _zw_max_nan_u16(
                                    x16, mn_ub, count, 1 if dtype == "float16" else 0
                                )
                            mk = T.cast(mn_ub[0], "uint32")
                            mraw = T.alloc_var("uint32", init=0)
                            if mk >= T.uint32(0x8000):
                                mraw = mk ^ T.uint32(0x8000)
                            else:
                                mraw = mk ^ T.uint32(0xFFFF)
                            if dtype == "bfloat16":
                                maximum = T.reinterpret(mraw << T.uint32(16), "float32")
                            else:
                                maximum = T.cast(
                                    T.reinterpret(T.cast(mraw, "uint16"), "float16"),
                                    "float32",
                                )
                            nan_seen = T.if_then_else(
                                mn_ub[16] != T.uint16(0), T.float32(1), T.float32(0)
                            )
                        else:
                            for chunk in T.serial(chunks):
                                start = chunk * width
                                count = T.min(width, vocab - start)
                                T.copy(X[row, start : start + count], x[:count])
                                _max_tile(x, stats, count, dtype)
                                maximum = T.max(maximum, stats[0])
                                nan_seen = nan_seen + stats[8]
                    cutoff = T.alloc_var("uint32", init=0)
                    if has_k:  # noqa: SIM102 -- compile-time mode removes unused parameter reads
                        if kval[0] < vocab:
                            for step in T.serial(bits):
                                pivot = cutoff | (T.uint32(1) << (bits - 1 - step))
                                rank = T.alloc_var("int32", init=0)
                                for chunk in T.serial(chunks):
                                    start = chunk * width
                                    count = T.min(width, vocab - start)
                                    T.copy(X[row, start : start + count], x[:count])
                                    _rank_tile(x, count_out, count, pivot, shift, dtype)
                                    rank = rank + count_out[0]
                                if rank >= kval[0]:
                                    cutoff = pivot
                    if has_k:  # noqa: SIM102 -- compile-time mode removes unused parameter reads
                        if kval[0] < vocab:
                            nan_seen = T.float32(0)
                    nucleus = T.alloc_var("uint32", init=0)
                    count_out[1] = T.int32(0)
                    count_out[2] = T.int32(0)
                    count_out[3] = T.int32(0)
                    above_ub[4] = T.float32(0)
                    mass = T.alloc_var("float32", init=0)
                    k_max = T.alloc_var("uint32", init=0)
                    a1 = T.alloc_var("uint32", init=0)
                    a2 = T.alloc_var("uint32", init=0)
                    a3 = T.alloc_var("uint32", init=0)
                    ab1 = T.alloc_var("float32", init=0)
                    ab2 = T.alloc_var("float32", init=0)
                    ab3 = T.alloc_var("float32", init=0)
                    search_bits = T.alloc_var("int32", init=bits)
                    dense_mode = T.alloc_var("int32", init=0)
                    zw_skip = T.alloc_var("int32", init=0)
                    if zw_enabled:  # noqa: SIM102 -- compile-time gate + TIR row predicate
                        if (
                            param[0] > 0
                            and param[0] < 1
                            and nan_seen == 0
                            and (
                                maximum != T.infinity("float32")
                                and maximum != -T.infinity("float32")
                            )
                            and (
                                param[0] > T.float32(P_SPLIT)
                                or maximum >= T.float32(zw_dense_floor)
                            )
                        ):
                            zw_km = _key(maximum, shift)
                            zw_a3 = T.alloc_var("uint32", init=0)
                            zw_a2 = T.alloc_var("uint32", init=0)
                            zw_a1 = T.alloc_var("uint32", init=0)
                            if param[0] <= T.float32(P_SPLIT):
                                zw_a3 = _sub_sat(zw_km, P3)
                                zw_a2 = _sub_sat(zw_km, P2)
                                zw_a1 = _sub_sat(zw_km, P1)
                            else:
                                zw_a3 = _sub_sat(zw_km, D3)
                                zw_a2 = T.uint32(K2)
                                zw_a1 = T.uint32(K1)
                            zw_ab1 = _value_from_key(zw_a1, shift)
                            zw_ab2 = _value_from_key(zw_a2, shift)
                            zw_ab3 = _value_from_key(zw_a3, shift)
                            if dtype == "bfloat16":  # noqa: SIM108 -- compile-time dtype branch
                                zw_k16 = zw_km
                            else:
                                zw_k16 = zw_km - T.uint32(0x54000)
                            zw_b3 = _sub_sat(zw_k16, P3)
                            zw_b2 = _sub_sat(zw_k16, P2)
                            zw_b1 = _sub_sat(zw_k16, P1)
                            _zw_row_pass2(
                                X, row, x, y, zw_stats, maximum,
                                zw_ab1, zw_ab2, zw_ab3, vocab, width, chunks, dtype,
                            )
                            zw_mass = zw_stats[0]
                            zw_target = T.max(zw_mass * param[0], T.float32(2.0**-126))
                            zw_mode = T.alloc_var("int32", init=0)
                            zw_nuc = T.alloc_var("uint32", init=0)
                            zw_base = T.alloc_var("float32", init=0)
                            zw_lo_f = T.alloc_var("float32", init=0)
                            zw_hi_f = T.alloc_var("float32", init=0)
                            if param[0] <= T.float32(P_SPLIT):
                                if zw_stats[24] >= zw_target:
                                    zw_mode = 1 if dtype == "bfloat16" else 2
                                    zw_nuc = zw_b3
                                    zw_base = T.float32(0)
                                else:
                                    if zw_stats[16] >= zw_target:
                                        zw_mode = 1 if dtype == "bfloat16" else 2
                                        zw_nuc = zw_b2
                                        zw_base = zw_stats[24]
                                    else:
                                        if zw_stats[8] >= zw_target:
                                            zw_mode = 2 if dtype == "bfloat16" else 3
                                            zw_nuc = zw_b1
                                            zw_base = zw_stats[16]
                            else:
                                if dtype == "bfloat16":
                                    if zw_stats[24] >= zw_target:
                                        zw_mode = 2
                                        zw_nuc = zw_a3
                                        zw_base = T.float32(0)
                                    else:
                                        if zw_stats[16] >= zw_target:
                                            zw_mode = 4
                                            zw_lo_f = zw_ab2
                                            zw_hi_f = zw_ab3
                                            zw_base = zw_stats[24]
                                        else:
                                            if zw_stats[8] >= zw_target:
                                                zw_mode = 2
                                                zw_nuc = zw_a1
                                                zw_base = zw_stats[16]
                                else:
                                    if zw_stats[24] >= zw_target:
                                        zw_mode = 4
                                        zw_lo_f = zw_ab3
                                        zw_hi_f = maximum + T.float32(0.25)
                                        zw_base = T.float32(0)
                                    else:
                                        if zw_stats[16] >= zw_target:
                                            zw_mode = 4
                                            zw_lo_f = zw_ab2
                                            zw_hi_f = zw_ab3
                                            zw_base = zw_stats[24]
                                        else:
                                            if zw_stats[8] >= zw_target:
                                                zw_mode = 4
                                                zw_lo_f = zw_ab1
                                                zw_hi_f = zw_ab2
                                                zw_base = zw_stats[16]
                            if zw_mode != 0 and (zw_mode == 4 or zw_nuc != 0):
                                if dtype == "bfloat16":
                                    if zw_mode == 1:
                                        _zw_row_pass3_sb8(
                                            X, row, x, y, x16, y16, hist_i, ex_ub, w_ub2,
                                            zw_stats, zw_tmp, zw_u, maximum, zw_nuc,
                                            zw_base, zw_target, vocab, width, chunks, shift,
                                            zw_key_off,
                                        )
                                    else:
                                        if zw_mode == 2:
                                            _zw_row_pass3_quad(
                                                X, row, x, y, x16, y16, hist_i, w_ub2, zw_tmp,
                                                zw_u, maximum, zw_nuc, zw_base, zw_target,
                                                vocab, width, chunks, shift, zw_key_off,
                                            )
                                        else:
                                            if zw_lo_f < zw_hi_f:
                                                _zw_row_pass3_linear(
                                                    X, row, x, y, hist_i, w_ub, w_ub2,
                                                    zw_stats, zw_lin_cnt, zw_bounds, zw_lin_f,
                                                    zw_u, maximum, zw_lo_f, zw_hi_f, zw_base,
                                                    zw_target, vocab, width, chunks, dtype,
                                                    shift, bits,
                                                )
                                else:
                                    if zw_mode == 2:
                                        _zw_row_pass3_quad(
                                            X, row, x, y, x16, y16, hist_i, w_ub2, zw_tmp,
                                            zw_u, maximum, zw_nuc, zw_base, zw_target,
                                            vocab, width, chunks, shift, zw_key_off,
                                        )
                                    else:
                                        if zw_mode == 3:
                                            _zw_row_pass3_two(
                                                X, row, x, y, x16, y16, hist_i, w_ub2,
                                                zw_stats, zw_bounds, zw_tmp, zw_u, maximum,
                                                zw_nuc, zw_base, zw_target, vocab, width,
                                                chunks, 4096, 16, 4, shift, dtype,
                                                zw_key_off,
                                            )
                                        else:
                                            if zw_lo_f < zw_hi_f:
                                                _zw_row_pass3_linear(
                                                    X, row, x, y, hist_i, w_ub, w_ub2,
                                                    zw_stats, zw_lin_cnt, zw_bounds, zw_lin_f,
                                                    zw_u, maximum, zw_lo_f, zw_hi_f, zw_base,
                                                    zw_target, vocab, width, chunks, dtype,
                                                    shift, bits,
                                                )
                                if zw_u[1] != 0:
                                    zw_skip = 1
                                    zw_bkey16 = T.alloc_var("uint32", init=0)
                                    if dtype == "float16":
                                        if zw_mode == 4:
                                            zw_bkey16 = _fp16_key19_to_key16(zw_u[0])
                                        else:
                                            zw_bkey16 = zw_u[0]
                                    else:
                                        zw_bkey16 = zw_u[0]
                                    zw_neginf = 0xFF80 if dtype == "bfloat16" else 0xFC00
                                    _zw_row_pass4(
                                        X, Y, row, x, y, x16, y16, zw_bkey16, zw_neginf,
                                        vocab, width, chunks,
                                    )
                    if has_p:  # noqa: SIM102 -- compile-time mode removes unused parameter reads
                        if (
                            param[0] > 0
                            and param[0] < 1
                            and ((not zw_enabled) or zw_skip == 0)
                            and nan_seen == 0
                            and (
                                maximum != T.infinity("float32")
                                and maximum != -T.infinity("float32")
                            )
                        ):
                            if not has_k and param[0] < 1:
                                k_max = _key(maximum, shift)
                                if param[0] <= T.float32(P_SPLIT):
                                    dense_mode = T.int32(1)
                                    a3 = _sub_sat(k_max, P3)
                                    a2 = _sub_sat(k_max, P2)
                                    a1 = _sub_sat(k_max, P1)
                                else:
                                    dense_mode = T.int32(0)
                                    a3 = _sub_sat(k_max, D3)
                                    a2 = T.uint32(K2)
                                    a1 = T.uint32(K1)
                                ab1 = _value_from_key(a1, shift)
                                ab2 = _value_from_key(a2, shift)
                                ab3 = _value_from_key(a3, shift)
                                above_ub[8] = T.float32(0)
                                above_ub[16] = T.float32(0)
                                above_ub[24] = T.float32(0)
                            for chunk in T.serial(chunks):
                                start = chunk * width
                                count = T.min(width, vocab - start)
                                T.copy(X[row, start : start + count], x[:count])
                                if param[0] < 1:
                                    if has_k:
                                        _mass_cache_tile(
                                            x,
                                            W,
                                            bx * padded + start,
                                            w_ub,
                                            stats,
                                            count,
                                            cutoff,
                                            maximum,
                                            shift,
                                            dtype,
                                            True,
                                            T.float32(0),
                                            T.float32(0),
                                            T.float32(0),
                                            not w_in_ub,
                                            chunk * width if w_in_ub else 0,
                                        )
                                    else:
                                        _mass_cache_tile(
                                            x,
                                            W,
                                            bx * padded + start,
                                            w_ub,
                                            stats,
                                            count,
                                            cutoff,
                                            maximum,
                                            shift,
                                            dtype,
                                            False,
                                            ab1,
                                            ab2,
                                            ab3,
                                            not w_in_ub,
                                            chunk * width if w_in_ub else 0,
                                        )
                                        above_ub[8] = above_ub[8] + stats[8]
                                        above_ub[16] = above_ub[16] + stats[16]
                                        above_ub[24] = above_ub[24] + stats[24]
                                else:
                                    _mass_tile(x, stats, count, cutoff, maximum, shift, dtype, has_k)
                                mass = mass + stats[0]
                            target = T.max(mass * param[0], T.float32(2.0**-126))
                            if param[0] < 1:
                                if not has_k:
                                    if above_ub[24] >= target:
                                        nucleus = a3
                                        search_bits = T.if_then_else(
                                            dense_mode != 0, T.int32(PB3), T.int32(B3)
                                        )
                                    else:
                                        if above_ub[16] >= target:
                                            if dense_mode != 0:
                                                nucleus = a2
                                                search_bits = PB2
                                            else:
                                                # (a2, a3) is the narrow cross-zero gap;
                                                # no 10/14/30-bit bracket covers it.
                                                nucleus = T.uint32(0)
                                                search_bits = bits
                                        else:
                                            if above_ub[8] >= target:
                                                nucleus = a1
                                                search_bits = T.if_then_else(
                                                    dense_mode != 0, T.int32(PB1), T.int32(B1C)
                                                )
                                            else:
                                                nucleus = T.uint32(0)
                                                search_bits = bits
                                if has_k:
                                    for step in T.serial(bits):
                                        pivot = nucleus | (T.uint32(1) << (bits - 1 - step))
                                        above = T.alloc_var("float32", init=0)
                                        for chunk in T.serial(chunks):
                                            start = chunk * width
                                            count = T.min(width, vocab - start)
                                            if not w_in_ub:
                                                T.copy(
                                                    W[
                                                        bx * padded + start : bx * padded
                                                        + start
                                                        + count
                                                    ],
                                                    w_ub[:count],
                                                )
                                            _mass_ws_tile(
                                                w_ub,
                                                stats,
                                                count,
                                                _value_from_key(T.max(pivot, cutoff), shift),
                                                maximum,
                                                chunk * width if w_in_ub else 0,
                                            )
                                            above = above + stats[0]
                                        if above >= target:
                                            nucleus = pivot
                                else:
                                    n_psteps = (search_bits + 1) // 2
                                    for pstep in T.serial(n_psteps):
                                        rem = search_bits - 2 * pstep
                                        step = T.uint32(1) << T.cast(T.max(rem - 2, 0), "uint32")
                                        ng = T.if_then_else(rem >= 2, T.int32(3), T.int32(1))
                                        b1 = _value_from_key(T.max(nucleus + step, cutoff), shift)
                                        b2 = _value_from_key(
                                            T.max(nucleus + T.uint32(2) * step, cutoff), shift
                                        )
                                        b3 = _value_from_key(
                                            T.max(nucleus + T.uint32(3) * step, cutoff), shift
                                        )
                                        for j in T.serial(4):
                                            above_ub[j * 8] = T.float32(0)
                                        if compact_mode:
                                            _p3_scan_compact(
                                                W, w_ub, w_ub2, stats, above_ub, count_out,
                                                bx, padded, width, vocab, chunks, n_pair,
                                                b1, b2, b3, maximum,
                                            )
                                        else:
                                            if dbuf:
                                                _w4_pass(
                                                    W, w_ub, w_ub2, stats, above_ub, bx, padded,
                                                    width, vocab, chunks, n_pair, b1, b2, b3,
                                                    maximum,
                                                )
                                            else:
                                                for chunk in T.serial(chunks):
                                                    start = chunk * width
                                                    count = T.min(width, vocab - start)
                                                    if not w_in_ub:
                                                        T.copy(
                                                            W[
                                                                bx * padded + start : bx * padded
                                                                + start
                                                                + count
                                                            ],
                                                            w_ub[:count],
                                                        )
                                                    _mass_ws4_tile(
                                                        w_ub,
                                                        stats,
                                                        count,
                                                        b1,
                                                        b2,
                                                        b3,
                                                        maximum,
                                                        chunk * width if w_in_ub else 0,
                                                    )
                                                    for j in T.Unroll(3, explicit=True):
                                                        above_ub[(j + 1) * 8] = (
                                                            above_ub[(j + 1) * 8] + stats[(j + 1) * 8]
                                                        )

                                        best = T.alloc_var("uint32", init=0)
                                        for j in T.Unroll(3, explicit=True):
                                            if j < ng and above_ub[(j + 1) * 8] >= target:
                                                best = T.uint32(j + 1)
                                        nucleus = nucleus + best * step
                                        if compact_mode:
                                            _maybe_compact(
                                                W, w_ub, w_ub2, stats, count_out, above_ub,
                                                bx, padded, width, vocab, chunks, maximum,
                                                pstep, n_psteps, compact_at,
                                                _value_from_key(nucleus, shift),
                                                _value_from_key(nucleus + step - T.uint32(1), shift),
                                            )
                    if (not zw_enabled) or zw_skip == 0:
                        for chunk in T.serial(chunks):
                            start = chunk * width
                            count = T.min(width, vocab - start)
                            T.copy(X[row, start : start + count], x[:count])
                            if has_p:
                                if not has_k:
                                    if (
                                        nan_seen == 0
                                        and maximum != T.infinity("float32")
                                        and maximum != -T.infinity("float32")
                                    ):
                                        if param[0] > 0 and param[0] < 1:
                                            _prob_mask_tile(
                                                x,
                                                y,
                                                count,
                                                maximum,
                                                _value_from_key(nucleus, shift),
                                                cutoff,
                                                shift,
                                                dtype,
                                                param,
                                                kval,
                                                vocab,
                                                nan_seen,
                                                has_p,
                                                has_k,
                                                0,
                                            )
                                        elif param[0] == 1:
                                            _prob_mask_tile(
                                                x,
                                                y,
                                                count,
                                                maximum,
                                                _value_from_key(nucleus, shift),
                                                cutoff,
                                                shift,
                                                dtype,
                                                param,
                                                kval,
                                                vocab,
                                                nan_seen,
                                                has_p,
                                                has_k,
                                                1,
                                            )
                                        else:
                                            _prob_mask_tile(
                                                x,
                                                y,
                                                count,
                                                maximum,
                                                _value_from_key(nucleus, shift),
                                                cutoff,
                                                shift,
                                                dtype,
                                                param,
                                                kval,
                                                vocab,
                                                nan_seen,
                                                has_p,
                                                has_k,
                                                2,
                                            )
                                    else:
                                        _prob_mask_tile(
                                            x,
                                            y,
                                            count,
                                            maximum,
                                            _value_from_key(nucleus, shift),
                                            cutoff,
                                            shift,
                                            dtype,
                                            param,
                                            kval,
                                            vocab,
                                            nan_seen,
                                            has_p,
                                            has_k,
                                            2,
                                        )
                                else:
                                    _prob_mask_tile(
                                        x,
                                        y,
                                        count,
                                        maximum,
                                        _value_from_key(nucleus, shift),
                                        cutoff,
                                        shift,
                                        dtype,
                                        param,
                                        kval,
                                        vocab,
                                        nan_seen,
                                        has_p,
                                        has_k,
                                        2,
                                    )
                            else:
                                _prob_mask_tile(
                                    x,
                                    y,
                                    count,
                                    maximum,
                                    _value_from_key(nucleus, shift),
                                    cutoff,
                                    shift,
                                    dtype,
                                    param,
                                    kval,
                                    vocab,
                                    nan_seen,
                                    has_p,
                                    has_k,
                                    2,
                                )
                            T.copy(y[:count], Y[row, start : start + count])

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=256)
def _build_legacy(batch, vocab, dtype, mode):
    # Two row tiles plus reduction scratch fit in UB for every supported dtype.
    width = min(16384, max(64, tilelang.next_power_of_2(vocab)))
    chunks = (vocab + width - 1) // width
    padded = chunks * width
    blocks = min(batch, 56)
    shift = 16 if dtype == "bfloat16" else 13 if dtype == "float16" else 0
    bits = 32 - shift
    # Adaptive anchors.  Low p keeps a nucleus close to the row maximum, so a
    # dense positive bracket (4/5 passes) is enough.  High p can reach across
    # zero; use the cross-zero anchors and fall back only in the narrow gap.
    # All dtypes have a cross-zero configuration now (fp32 included).
    P_SPLIT = 0.82
    if dtype == "bfloat16":
        P3, PB3 = 255, 8
        P2, PB2 = 511, 8
        P1, PB1 = 1535, 10
        D3, B3 = 1023, 10
        K2, K1 = 0x4380, 0x3F80
        B1C = 10
    elif dtype == "float16":
        P3, PB3 = 1023, 10
        P2, PB2 = 2047, 10
        P1, PB1 = 6143, 12
        D3, B3 = 16383, 14
        K2, K1 = 0x233FE, 0x1F3FF
        B1C = 14
    else:
        P3, PB3 = 4194303, 22
        P2, PB2 = 8388607, 22
        P1, PB1 = 25165823, 24
        D3, B3 = 1073741823, 30
        K2, K1 = 0x7FFFFFFF, 0x40000000
        B1C = 30
    has_k = mode in ("top_k", "top_k_top_p")
    has_p = mode in ("top_p", "top_k_top_p")
    w_in_ub = has_p and dtype != "float32" and chunks <= 2
    # Explicit static double buffer for the L2-resident weight tile (P0-2). fp32 keeps
    # the single buffer: two 64 KiB tiles plus x_ub/y_ub would exceed the 216 KiB UB.
    # P2-A: a single-row launch (batch == 1) has no second row to amortise the
    # double-buffer prologue/tail; the single-buffer path is ~4% faster there.
    dbuf = has_p and dtype != "float32" and chunks > 2 and batch > 1
    # P0: stream-compact surviving weights into UB (w_ub) after `compact_at` passes.
    compact_mode = dbuf and not has_k and vocab % 64 == 0
    compact_at = 1 if dtype == "bfloat16" else 2
    n_pair = chunks // 2

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        K: T.Tensor((batch,), "int32"),
        P: T.Tensor((batch,), "float32"),
        W: T.Tensor((T.dynamic("ws"),), "float32"),
        Y: T.Tensor((batch, vocab), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((width,), dtype)
            y = T.alloc_shared((width,), dtype)
            if has_p:
                w_ub = T.alloc_shared(
                    (chunks * width if w_in_ub else width,), "float32"
                )
                if dbuf:
                    w_ub2 = T.alloc_shared((width,), "float32")
            stats = T.alloc_shared((64,), "float32")
            above_ub = T.alloc_shared((32,), "float32")
            param = T.alloc_shared((8,), "float32")
            kval = T.alloc_shared((8,), "int32")
            count_out = T.alloc_shared((8,), "int32")
            for r in T.serial(T.ceildiv(batch, blocks)):
                row = r * blocks + bx
                if row < batch:
                    if mode != "top_k":
                        T.copy(P[row : row + 1], param[:1])
                    if has_k:
                        T.copy(K[row : row + 1], kval[:1])
                    maximum = T.alloc_var("float32", init=-T.infinity("float32"))
                    nan_seen = T.alloc_var("float32", init=0)
                    if has_p:
                        for chunk in T.serial(chunks):
                            start = chunk * width
                            count = T.min(width, vocab - start)
                            T.copy(X[row, start : start + count], x[:count])
                            _max_tile(x, stats, count, dtype)
                            maximum = T.max(maximum, stats[0])
                            nan_seen = nan_seen + stats[8]
                    cutoff = T.alloc_var("uint32", init=0)
                    if has_k:  # noqa: SIM102 -- compile-time mode removes unused parameter reads
                        if kval[0] < vocab:
                            for step in T.serial(bits):
                                pivot = cutoff | (T.uint32(1) << (bits - 1 - step))
                                rank = T.alloc_var("int32", init=0)
                                for chunk in T.serial(chunks):
                                    start = chunk * width
                                    count = T.min(width, vocab - start)
                                    T.copy(X[row, start : start + count], x[:count])
                                    _rank_tile(x, count_out, count, pivot, shift, dtype)
                                    rank = rank + count_out[0]
                                if rank >= kval[0]:
                                    cutoff = pivot
                    if has_k:  # noqa: SIM102 -- compile-time mode removes unused parameter reads
                        if kval[0] < vocab:
                            nan_seen = T.float32(0)
                    nucleus = T.alloc_var("uint32", init=0)
                    count_out[1] = T.int32(0)
                    count_out[2] = T.int32(0)
                    count_out[3] = T.int32(0)
                    above_ub[4] = T.float32(0)
                    mass = T.alloc_var("float32", init=0)
                    k_max = T.alloc_var("uint32", init=0)
                    a1 = T.alloc_var("uint32", init=0)
                    a2 = T.alloc_var("uint32", init=0)
                    a3 = T.alloc_var("uint32", init=0)
                    ab1 = T.alloc_var("float32", init=0)
                    ab2 = T.alloc_var("float32", init=0)
                    ab3 = T.alloc_var("float32", init=0)
                    search_bits = T.alloc_var("int32", init=bits)
                    dense_mode = T.alloc_var("int32", init=0)
                    if has_p:  # noqa: SIM102 -- compile-time mode removes unused parameter reads
                        if (
                            param[0] > 0
                            and param[0] < 1
                            and nan_seen == 0
                            and (
                                maximum != T.infinity("float32")
                                and maximum != -T.infinity("float32")
                            )
                        ):
                            if not has_k and param[0] < 1:
                                k_max = _key(maximum, shift)
                                if param[0] <= T.float32(P_SPLIT):
                                    dense_mode = T.int32(1)
                                    a3 = _sub_sat(k_max, P3)
                                    a2 = _sub_sat(k_max, P2)
                                    a1 = _sub_sat(k_max, P1)
                                else:
                                    dense_mode = T.int32(0)
                                    a3 = _sub_sat(k_max, D3)
                                    a2 = T.uint32(K2)
                                    a1 = T.uint32(K1)
                                ab1 = _value_from_key(a1, shift)
                                ab2 = _value_from_key(a2, shift)
                                ab3 = _value_from_key(a3, shift)
                                above_ub[8] = T.float32(0)
                                above_ub[16] = T.float32(0)
                                above_ub[24] = T.float32(0)
                            for chunk in T.serial(chunks):
                                start = chunk * width
                                count = T.min(width, vocab - start)
                                T.copy(X[row, start : start + count], x[:count])
                                if param[0] < 1:
                                    if has_k:
                                        _mass_cache_tile(
                                            x,
                                            W,
                                            bx * padded + start,
                                            w_ub,
                                            stats,
                                            count,
                                            cutoff,
                                            maximum,
                                            shift,
                                            dtype,
                                            True,
                                            T.float32(0),
                                            T.float32(0),
                                            T.float32(0),
                                            not w_in_ub,
                                            chunk * width if w_in_ub else 0,
                                        )
                                    else:
                                        _mass_cache_tile(
                                            x,
                                            W,
                                            bx * padded + start,
                                            w_ub,
                                            stats,
                                            count,
                                            cutoff,
                                            maximum,
                                            shift,
                                            dtype,
                                            False,
                                            ab1,
                                            ab2,
                                            ab3,
                                            not w_in_ub,
                                            chunk * width if w_in_ub else 0,
                                        )
                                        above_ub[8] = above_ub[8] + stats[8]
                                        above_ub[16] = above_ub[16] + stats[16]
                                        above_ub[24] = above_ub[24] + stats[24]
                                else:
                                    _mass_tile(x, stats, count, cutoff, maximum, shift, dtype, has_k)
                                mass = mass + stats[0]
                            target = T.max(mass * param[0], T.float32(2.0**-126))
                            if param[0] < 1:
                                if not has_k:
                                    if above_ub[24] >= target:
                                        nucleus = a3
                                        search_bits = T.if_then_else(
                                            dense_mode != 0, T.int32(PB3), T.int32(B3)
                                        )
                                    else:
                                        if above_ub[16] >= target:
                                            if dense_mode != 0:
                                                nucleus = a2
                                                search_bits = PB2
                                            else:
                                                # (a2, a3) is the narrow cross-zero gap;
                                                # no 10/14/30-bit bracket covers it.
                                                nucleus = T.uint32(0)
                                                search_bits = bits
                                        else:
                                            if above_ub[8] >= target:
                                                nucleus = a1
                                                search_bits = T.if_then_else(
                                                    dense_mode != 0, T.int32(PB1), T.int32(B1C)
                                                )
                                            else:
                                                nucleus = T.uint32(0)
                                                search_bits = bits
                                if has_k:
                                    for step in T.serial(bits):
                                        pivot = nucleus | (T.uint32(1) << (bits - 1 - step))
                                        above = T.alloc_var("float32", init=0)
                                        for chunk in T.serial(chunks):
                                            start = chunk * width
                                            count = T.min(width, vocab - start)
                                            if not w_in_ub:
                                                T.copy(
                                                    W[
                                                        bx * padded + start : bx * padded
                                                        + start
                                                        + count
                                                    ],
                                                    w_ub[:count],
                                                )
                                            _mass_ws_tile(
                                                w_ub,
                                                stats,
                                                count,
                                                _value_from_key(T.max(pivot, cutoff), shift),
                                                maximum,
                                                chunk * width if w_in_ub else 0,
                                            )
                                            above = above + stats[0]
                                        if above >= target:
                                            nucleus = pivot
                                else:
                                    n_psteps = (search_bits + 1) // 2
                                    for pstep in T.serial(n_psteps):
                                        rem = search_bits - 2 * pstep
                                        step = T.uint32(1) << T.cast(T.max(rem - 2, 0), "uint32")
                                        ng = T.if_then_else(rem >= 2, T.int32(3), T.int32(1))
                                        b1 = _value_from_key(T.max(nucleus + step, cutoff), shift)
                                        b2 = _value_from_key(
                                            T.max(nucleus + T.uint32(2) * step, cutoff), shift
                                        )
                                        b3 = _value_from_key(
                                            T.max(nucleus + T.uint32(3) * step, cutoff), shift
                                        )
                                        for j in T.serial(4):
                                            above_ub[j * 8] = T.float32(0)
                                        if compact_mode:
                                            _p3_scan_compact(
                                                W, w_ub, w_ub2, stats, above_ub, count_out,
                                                bx, padded, width, vocab, chunks, n_pair,
                                                b1, b2, b3, maximum,
                                            )
                                        else:
                                            if dbuf:
                                                _w4_pass(
                                                    W, w_ub, w_ub2, stats, above_ub, bx, padded,
                                                    width, vocab, chunks, n_pair, b1, b2, b3,
                                                    maximum,
                                                )
                                            else:
                                                for chunk in T.serial(chunks):
                                                    start = chunk * width
                                                    count = T.min(width, vocab - start)
                                                    if not w_in_ub:
                                                        T.copy(
                                                            W[
                                                                bx * padded + start : bx * padded
                                                                + start
                                                                + count
                                                            ],
                                                            w_ub[:count],
                                                        )
                                                    _mass_ws4_tile(
                                                        w_ub,
                                                        stats,
                                                        count,
                                                        b1,
                                                        b2,
                                                        b3,
                                                        maximum,
                                                        chunk * width if w_in_ub else 0,
                                                    )
                                                    for j in T.Unroll(3, explicit=True):
                                                        above_ub[(j + 1) * 8] = (
                                                            above_ub[(j + 1) * 8] + stats[(j + 1) * 8]
                                                        )

                                        best = T.alloc_var("uint32", init=0)
                                        for j in T.Unroll(3, explicit=True):
                                            if j < ng and above_ub[(j + 1) * 8] >= target:
                                                best = T.uint32(j + 1)
                                        nucleus = nucleus + best * step
                                        if compact_mode:
                                            _maybe_compact(
                                                W, w_ub, w_ub2, stats, count_out, above_ub,
                                                bx, padded, width, vocab, chunks, maximum,
                                                pstep, n_psteps, compact_at,
                                                _value_from_key(nucleus, shift),
                                                _value_from_key(nucleus + step - T.uint32(1), shift),
                                            )
                    for chunk in T.serial(chunks):
                        start = chunk * width
                        count = T.min(width, vocab - start)
                        T.copy(X[row, start : start + count], x[:count])
                        if has_p:
                            if not has_k:
                                if (
                                    nan_seen == 0
                                    and maximum != T.infinity("float32")
                                    and maximum != -T.infinity("float32")
                                ):
                                    if param[0] > 0 and param[0] < 1:
                                        _prob_mask_tile(
                                            x,
                                            y,
                                            count,
                                            maximum,
                                            _value_from_key(nucleus, shift),
                                            cutoff,
                                            shift,
                                            dtype,
                                            param,
                                            kval,
                                            vocab,
                                            nan_seen,
                                            has_p,
                                            has_k,
                                            0,
                                        )
                                    elif param[0] == 1:
                                        _prob_mask_tile(
                                            x,
                                            y,
                                            count,
                                            maximum,
                                            _value_from_key(nucleus, shift),
                                            cutoff,
                                            shift,
                                            dtype,
                                            param,
                                            kval,
                                            vocab,
                                            nan_seen,
                                            has_p,
                                            has_k,
                                            1,
                                        )
                                    else:
                                        _prob_mask_tile(
                                            x,
                                            y,
                                            count,
                                            maximum,
                                            _value_from_key(nucleus, shift),
                                            cutoff,
                                            shift,
                                            dtype,
                                            param,
                                            kval,
                                            vocab,
                                            nan_seen,
                                            has_p,
                                            has_k,
                                            2,
                                        )
                                else:
                                    _prob_mask_tile(
                                        x,
                                        y,
                                        count,
                                        maximum,
                                        _value_from_key(nucleus, shift),
                                        cutoff,
                                        shift,
                                        dtype,
                                        param,
                                        kval,
                                        vocab,
                                        nan_seen,
                                        has_p,
                                        has_k,
                                        2,
                                    )
                            else:
                                _prob_mask_tile(
                                    x,
                                    y,
                                    count,
                                    maximum,
                                    _value_from_key(nucleus, shift),
                                    cutoff,
                                    shift,
                                    dtype,
                                    param,
                                    kval,
                                    vocab,
                                    nan_seen,
                                    has_p,
                                    has_k,
                                    2,
                                )
                        else:
                            _prob_mask_tile(
                                x,
                                y,
                                count,
                                maximum,
                                _value_from_key(nucleus, shift),
                                cutoff,
                                shift,
                                dtype,
                                param,
                                kval,
                                vocab,
                                nan_seen,
                                has_p,
                                has_k,
                                2,
                            )
                        T.copy(y[:count], Y[row, start : start + count])

    return tilelang.compile(main, target="ascend", out_idx=[4])


_ROUTE_2D = {
    (64, 201088): 7,
    (64, 128256): 7,
    (128, 151936): 3,
    (17, 129280): 3,
}


@functools.lru_cache(maxsize=16)
def _build_2d(batch, vocab, dtype, S):
    """Independent 1-Kernel 2D Zero-W builder for bf16 top-p tail-wave shapes."""
    assert dtype == "bfloat16"
    B = batch
    V = vocab
    BLOCKS = 56
    TOT = B * S

    ROW_ITERS = (B + BLOCKS - 1) // BLOCKS
    ITERS = (TOT + BLOCKS - 1) // BLOCKS
    UNITS = V // 128
    BASE_U = UNITS // S
    REM_U = UNITS % S
    MAX_SLICE = (BASE_U + (1 if REM_U > 0 else 0)) * 128
    NCH_MIN = (MAX_SLICE + 16895) // 16896
    TILE = (((MAX_SLICE + NCH_MIN - 1) // NCH_MIN + 127) // 128) * 128
    NCH = (MAX_SLICE + TILE - 1) // TILE
    PAR = NCH if ITERS > 1 else 0
    LIN_TILE = 8192

    @T.prim_func
    def main(
        X: T.Tensor((B, V), "bfloat16"),
        P: T.Tensor((B,), "float32"),
        Y: T.Tensor((B, V), "bfloat16"),
        SM: T.Tensor((3, B, S, 8), "float32"),
        HIST: T.Tensor((B, S, 1024), "int32"),
        COMP: T.Tensor((B, S, 16384), "float32"),
        RS: T.Tensor((B, 8), "float32"),
        FBG: T.Tensor((56,), "int32"),
    ):
        with T.Kernel(BLOCKS) as bx:
            pool = T.alloc_shared((2 * TILE,), "bfloat16")
            x = T.view(pool, shape=(2, TILE), dtype="bfloat16")
            x16 = T.view(pool, shape=(2, TILE), dtype="uint16")
            w_ub = T.view(pool, shape=(TILE,), dtype="float32")
            xlin = T.alloc_shared((2, LIN_TILE), "bfloat16")
            hist_i = T.alloc_shared((1280,), "int32")
            kw = T.alloc_shared((1600,), "float32")
            hist_row = T.alloc_shared((S, 1024), "int32")
            srow = T.alloc_shared((S, 8), "float32")
            zrow = T.alloc_shared((S, 8), "float32")
            bs_ub = T.alloc_shared((ITERS, 8), "int32")
            rs_all = T.alloc_shared((B, 8), "float32")
            fbg_ub = T.alloc_shared((56,), "int32")
            p_ub = T.alloc_shared((B,), "float32")
            st = T.alloc_shared((128,), "float32")
            cfg = T.alloc_shared((16,), "float32")
            ci = T.alloc_shared((16,), "int32")
            tmp_i = T.alloc_shared((8,), "int32")
            out_u = T.alloc_shared((8,), "uint32")
            cnt_i = T.alloc_shared((8,), "int32")
            stats = T.alloc_shared((32,), "float32")
            state8 = T.alloc_shared((8,), "float32")
            mn_ub = T.alloc_shared((128,), "uint16")
            row_tab = T.alloc_shared((ITERS,), "int32")
            s_tab = T.alloc_shared((ITERS,), "int32")
            segs_tab = T.alloc_shared((ITERS,), "int32")
            segl_tab = T.alloc_shared((ITERS,), "int32")
            nch_tab = T.alloc_shared((ITERS,), "int32")

            T.copy(P[:B], p_ub[:B])
            T.ascend_set_flag("MTE2_S", 0)
            T.ascend_wait_flag("MTE2_S", 0)
            for it in T.serial(ITERS):
                t = it * BLOCKS + bx
                row = t // S
                s = t % S
                start_u = s * BASE_U + T.min(s, REM_U)
                len_u = BASE_U + T.if_then_else(s < REM_U, 1, 0)
                row_tab[it] = row
                s_tab[it] = s
                segs_tab[it] = start_u * 128
                segl_tab[it] = len_u * 128
                nch_tab[it] = (len_u * 128 + TILE - 1) // TILE

            # ---------------- Phase 1: per-slice max / nan ----------------
            if bx < TOT:
                row0 = row_tab[0]
                segs0 = segs_tab[0]
                segl0 = segl_tab[0]
                c00 = T.min(TILE, segl0)
                T.copy(X[row0, segs0 : segs0 + c00], x[0, :c00],
                       l2_cache_ctrl="NORMAL_FV")
                T.ascend_set_flag("MTE2_V", 0)
            for it in T.serial(ITERS):
                t = it * BLOCKS + bx
                if t < TOT:
                    row = T.alloc_var("int32", init=0)
                    s = T.alloc_var("int32", init=0)
                    seg_start = T.alloc_var("int32", init=0)
                    seg_len = T.alloc_var("int32", init=0)
                    nchunks = T.alloc_var("int32", init=0)
                    row = row_tab[it]
                    s = s_tab[it]
                    seg_start = segs_tab[it]
                    seg_len = segl_tab[it]
                    nchunks = nch_tab[it]
                    _zw_zero_vecs(mn_ub, 1, "uint16")
                    for c in T.serial(nchunks):
                        cur = (it * PAR + c) % 2
                        oc = (it * PAR + c + 1) % 2
                        cnt = T.min(TILE, seg_len - c * TILE)
                        if c + 1 < nchunks:
                            if it * PAR + c > 0:
                                T.ascend_wait_flag("V_MTE2", oc)
                            ncnt = T.min(TILE, seg_len - (c + 1) * TILE)
                            noff = seg_start + (c + 1) * TILE
                            T.copy(X[row, noff : noff + ncnt], x[oc, :ncnt],
                                   l2_cache_ctrl="NORMAL_FV")
                            T.ascend_set_flag("MTE2_V", oc)
                        else:
                            if ITERS > 1:  # noqa: SIM102
                                if t + BLOCKS < TOT:
                                    if it * PAR + c > 0:
                                        T.ascend_wait_flag("V_MTE2", oc)
                                    nrow = row_tab[it + 1]
                                    nsegs = segs_tab[it + 1]
                                    nsegl = segl_tab[it + 1]
                                    ncnt0 = T.min(TILE, nsegl)
                                    T.copy(X[nrow, nsegs : nsegs + ncnt0], x[oc, :ncnt0],
                                           l2_cache_ctrl="NORMAL_FV")
                                    T.ascend_set_flag("MTE2_V", oc)
                        T.ascend_wait_flag("MTE2_V", cur)
                        _p2d_max_nan_u16(x16, cur, mn_ub, cnt)
                        T.ascend_set_flag("V_MTE2", cur)
                    if ITERS == 1:
                        T.ascend_wait_flag("V_MTE2", 0)
                        T.ascend_wait_flag("V_MTE2", 1)
                    T.ascend_set_flag("V_S", 0)
                    T.ascend_wait_flag("V_S", 0)
                    smax_k = T.cast(mn_ub[0], "uint32")
                    snan_f = T.alloc_var("float32", init=0)
                    if mn_ub[16] != T.uint16(0):
                        snan_f = T.float32(1)
                    mraw = T.alloc_var("uint32", init=0)
                    if smax_k >= T.uint32(0x8000):
                        mraw = smax_k ^ T.uint32(0x8000)
                    else:
                        mraw = smax_k ^ T.uint32(0xFFFF)
                    mbits = T.alloc_var("uint32", init=0)
                    mbits = mraw << T.uint32(16)
                    SM[0, row, s, 0] = T.reinterpret(mbits, "float32")
                    SM[0, row, s, 1] = snan_f
                    T.ascend_set_flag("S_MTE3", 0)
                    T.ascend_wait_flag("S_MTE3", 0)
            if ITERS > 1:  # noqa: SIM102
                if bx < TOT:
                    nvalid1 = (TOT - bx + BLOCKS - 1) // BLOCKS
                    mch1 = nvalid1 * NCH
                    T.ascend_wait_flag("V_MTE2", (mch1 - 1) % 2)
                    if mch1 >= 2:
                        T.ascend_wait_flag("V_MTE2", (mch1 - 2) % 2)
            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)

            # ---------------- Phase 2: row max merge + slice mass / anchors ----------------
            if ITERS > 1:  # noqa: SIM102
                if bx < TOT:
                    row20 = row_tab[0]
                    segs20 = segs_tab[0]
                    segl20 = segl_tab[0]
                    c20 = T.min(TILE, segl20)
                    T.copy(X[row20, segs20 : segs20 + c20], x[0, :c20],
                           l2_cache_ctrl="NORMAL_FV")
                    T.ascend_set_flag("MTE2_V", 0)
            for it in T.serial(ITERS):
                t = it * BLOCKS + bx
                if t < TOT:
                    row = T.alloc_var("int32", init=0)
                    s = T.alloc_var("int32", init=0)
                    seg_start = T.alloc_var("int32", init=0)
                    seg_len = T.alloc_var("int32", init=0)
                    nchunks = T.alloc_var("int32", init=0)
                    row = row_tab[it]
                    s = s_tab[it]
                    seg_start = segs_tab[it]
                    seg_len = segl_tab[it]
                    nchunks = nch_tab[it]
                    T.copy(SM[0, row, :, :], srow)
                    T.ascend_set_flag("MTE2_S", 0)
                    T.ascend_wait_flag("MTE2_S", 0)
                    rmax2 = T.alloc_var("float32", init=-T.infinity("float32"))
                    nanc2 = T.alloc_var("float32", init=0)
                    for k in T.serial(S):
                        rmax2 = T.max(rmax2, srow[k, 0])
                        nanc2 = nanc2 + srow[k, 1]
                    pv2 = p_ub[row]
                    valid2 = T.alloc_var("int32", init=0)
                    if pv2 > T.float32(0):  # noqa: SIM102
                        if pv2 < T.float32(1):  # noqa: SIM102
                            if nanc2 == T.float32(0):  # noqa: SIM102
                                if rmax2 != T.infinity("float32"):  # noqa: SIM102
                                    if rmax2 != -T.infinity("float32"):
                                        valid2 = 1
                    va1 = T.alloc_var("float32", init=0)
                    va2 = T.alloc_var("float32", init=0)
                    va3 = T.alloc_var("float32", init=0)
                    if valid2 != 0:
                        km2 = _p2d_maxkey(rmax2)
                        a1_2 = T.alloc_var("uint32", init=0)
                        a2_2 = T.alloc_var("uint32", init=0)
                        a3_2 = T.alloc_var("uint32", init=0)
                        if pv2 <= T.float32(0.82):
                            a3_2 = _p2d_sub_sat(km2, 255)
                            a2_2 = _p2d_sub_sat(km2, 511)
                            a1_2 = _p2d_sub_sat(km2, 1535)
                        else:
                            a3_2 = _p2d_sub_sat(km2, 1023)
                            a2_2 = T.uint32(0x4380)
                            a1_2 = T.uint32(0x3F80)
                        fk = T.alloc_var("uint32", init=0)
                        fr = T.alloc_var("uint32", init=0)
                        fk = a1_2 << T.uint32(16)
                        if (fk >> T.uint32(31)) == T.uint32(0):
                            fr = ~(fk | T.uint32(0xFFFF))
                        else:
                            fr = fk ^ T.uint32(0x80000000)
                        va1 = T.reinterpret(fr, "float32")
                        fk = a2_2 << T.uint32(16)
                        if (fk >> T.uint32(31)) == T.uint32(0):
                            fr = ~(fk | T.uint32(0xFFFF))
                        else:
                            fr = fk ^ T.uint32(0x80000000)
                        va2 = T.reinterpret(fr, "float32")
                        fk = a3_2 << T.uint32(16)
                        if (fk >> T.uint32(31)) == T.uint32(0):
                            fr = ~(fk | T.uint32(0xFFFF))
                        else:
                            fr = fk ^ T.uint32(0x80000000)
                        va3 = T.reinterpret(fr, "float32")
                    if ITERS == 1:
                        if valid2 != 0:
                            c0 = T.min(TILE, seg_len)
                            T.copy(X[row, seg_start : seg_start + c0], x[0, :c0],
                                   l2_cache_ctrl="NORMAL_FV")
                            T.ascend_set_flag("MTE2_V", 0)
                            for c in T.serial(nchunks):
                                cur = c % 2
                                oc = (c + 1) % 2
                                cnt = T.min(TILE, seg_len - c * TILE)
                                if c + 1 < nchunks:
                                    if c > 0:
                                        T.ascend_wait_flag("V_MTE2", oc)
                                    ncnt = T.min(TILE, seg_len - (c + 1) * TILE)
                                    noff = seg_start + (c + 1) * TILE
                                    T.copy(X[row, noff : noff + ncnt], x[oc, :ncnt],
                                           l2_cache_ctrl="NORMAL_FV")
                                    T.ascend_set_flag("MTE2_V", oc)
                                T.ascend_wait_flag("MTE2_V", cur)
                                _p2d_mass(x, cur, st, c * 32, cnt, rmax2, va1, va2, va3)
                                T.ascend_set_flag("V_MTE2", cur)
                            T.ascend_wait_flag("V_MTE2", 0)
                            T.ascend_wait_flag("V_MTE2", 1)
                    else:
                      for c in T.serial(nchunks):
                          cur = (it * PAR + c) % 2
                          oc = (it * PAR + c + 1) % 2
                          cnt = T.min(TILE, seg_len - c * TILE)
                          if c + 1 < nchunks:
                              if it * PAR + c > 0:
                                  T.ascend_wait_flag("V_MTE2", oc)
                              ncnt = T.min(TILE, seg_len - (c + 1) * TILE)
                              noff = seg_start + (c + 1) * TILE
                              T.copy(X[row, noff : noff + ncnt], x[oc, :ncnt],
                                     l2_cache_ctrl="NORMAL_FV")
                              T.ascend_set_flag("MTE2_V", oc)
                          else:
                              if ITERS > 1:  # noqa: SIM102
                                  if t + BLOCKS < TOT:
                                      if it * PAR + c > 0:
                                          T.ascend_wait_flag("V_MTE2", oc)
                                      nrow = row_tab[it + 1]
                                      nsegs = segs_tab[it + 1]
                                      nsegl = segl_tab[it + 1]
                                      ncnt0 = T.min(TILE, nsegl)
                                      T.copy(X[nrow, nsegs : nsegs + ncnt0], x[oc, :ncnt0],
                                             l2_cache_ctrl="NORMAL_FV")
                                      T.ascend_set_flag("MTE2_V", oc)
                          T.ascend_wait_flag("MTE2_V", cur)
                          if valid2 != 0:
                              _p2d_mass(x, cur, st, c * 32, cnt, rmax2, va1, va2, va3)
                          else:
                              _p2d_sync_touch(out_u)
                          T.ascend_set_flag("V_MTE2", cur)
                    if valid2 != 0:
                        vz = T.alloc_var("float32", init=0)
                        za = T.alloc_var("float32", init=0)
                        zb = T.alloc_var("float32", init=0)
                        zc = T.alloc_var("float32", init=0)
                        T.ascend_set_flag("V_S", 0)
                        T.ascend_wait_flag("V_S", 0)
                        for cc in T.serial(nchunks):
                            vz = vz + st[cc * 32]
                            za = za + st[cc * 32 + 8]
                            zb = zb + st[cc * 32 + 16]
                            zc = zc + st[cc * 32 + 24]
                        SM[1, row, s, 0] = vz
                        SM[1, row, s, 1] = za
                        SM[1, row, s, 2] = zb
                        SM[1, row, s, 3] = zc
                        T.ascend_set_flag("S_MTE3", 0)
                        T.ascend_wait_flag("S_MTE3", 0)
            if ITERS > 1:  # noqa: SIM102
                if bx < TOT:
                    nvalid2 = (TOT - bx + BLOCKS - 1) // BLOCKS
                    mch2 = nvalid2 * NCH
                    T.ascend_wait_flag("V_MTE2", (mch2 - 1) % 2)
                    if mch2 >= 2:
                        T.ascend_wait_flag("V_MTE2", (mch2 - 2) % 2)
            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 9)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 9)

            # ---------------- Phase 3: merge summaries + slice histogram ----------------
            if ITERS > 1:  # noqa: SIM102
                if bx < TOT:
                    row30 = row_tab[0]
                    segs30 = segs_tab[0]
                    segl30 = segl_tab[0]
                    c30 = T.min(TILE, segl30)
                    T.copy(X[row30, segs30 : segs30 + c30], x[0, :c30],
                           l2_cache_ctrl="NORMAL_FV")
                    T.ascend_set_flag("MTE2_V", 0)
            for it in T.serial(ITERS):
                t = it * BLOCKS + bx
                if t < TOT:
                    row = T.alloc_var("int32", init=0)
                    s = T.alloc_var("int32", init=0)
                    seg_start = T.alloc_var("int32", init=0)
                    seg_len = T.alloc_var("int32", init=0)
                    nchunks = T.alloc_var("int32", init=0)
                    row = row_tab[it]
                    s = s_tab[it]
                    seg_start = segs_tab[it]
                    seg_len = segl_tab[it]
                    nchunks = nch_tab[it]
                    T.copy(SM[0, row, :, :], srow)
                    T.copy(SM[1, row, :, :], zrow)
                    T.ascend_set_flag("MTE2_S", 0)
                    T.ascend_wait_flag("MTE2_S", 0)
                    pv3 = p_ub[row]
                    _p2d_classify(srow, zrow, pv3, ci, cfg, S)
                    cls3 = ci[0]
                    nuc3 = T.cast(ci[1], "uint32")
                    hmode = T.alloc_var("int32", init=0)
                    hraw = T.alloc_var("uint32", init=0)
                    qmode = T.alloc_var("int32", init=0)
                    qraw = T.alloc_var("uint32", init=0)
                    if cls3 == 1:
                        _zw_zero_vecs(hist_i, 5, "int32")
                        if nuc3 >= T.uint32(0x8000):
                            hr = nuc3 ^ T.uint32(0x8000)
                            if hr <= T.uint32(0x7C00):
                                hmode = 1
                                hraw = hr
                        else:
                            hr2 = nuc3 ^ T.uint32(0xFFFF)
                            if hr2 >= T.uint32(0x83FF):
                                hmode = 2
                                hraw = hr2
                    else:
                        if cls3 == 2:
                            _zw_zero_vecs(hist_i, 16, "int32")
                            if nuc3 >= T.uint32(0x8000):
                                qr = nuc3 ^ T.uint32(0x8000)
                                if qr <= T.uint32(0x7C00):
                                    qmode = 1
                                    qraw = qr
                            else:
                                qr2 = nuc3 ^ T.uint32(0xFFFF)
                                if qr2 >= T.uint32(0x83FF):
                                    qmode = 2
                                    qraw = qr2
                    if ITERS == 1:
                        doh = T.alloc_var("int32", init=0)
                        if cls3 == 1:
                            doh = 1
                        if cls3 == 2:
                            doh = 1
                        if doh != 0:
                            c30 = T.min(TILE, seg_len)
                            T.copy(X[row, seg_start : seg_start + c30], x[0, :c30],
                                   l2_cache_ctrl="NORMAL_FV")
                            T.ascend_set_flag("MTE2_V", 0)
                            for c in T.serial(nchunks):
                                cur = c % 2
                                oc = (c + 1) % 2
                                cnt = T.min(TILE, seg_len - c * TILE)
                                if c + 1 < nchunks:
                                    if c > 0:
                                        T.ascend_wait_flag("V_MTE2", oc)
                                    ncnt = T.min(TILE, seg_len - (c + 1) * TILE)
                                    noff = seg_start + (c + 1) * TILE
                                    T.copy(X[row, noff : noff + ncnt], x[oc, :ncnt],
                                           l2_cache_ctrl="NORMAL_FV")
                                    T.ascend_set_flag("MTE2_V", oc)
                                T.ascend_wait_flag("MTE2_V", cur)
                                if cls3 == 1:
                                    if hmode == 1:
                                        _p2d_hist_sb8_fast(x16, cur, hist_i,
                                                           T.cast(hraw, "uint16"), 0, cnt)
                                    else:
                                        if hmode == 2:
                                            _p2d_hist_sb8_fast(x16, cur, hist_i,
                                                               T.cast(hraw, "uint16"), 1, cnt)
                                        else:
                                            _p2d_hist_sb8_chunk(x16, cur, hist_i,
                                                                T.cast(nuc3, "uint16"), cnt)
                                else:
                                    if qmode == 1:
                                        _p2d_hist_quad_fast(x16, cur, hist_i,
                                                            T.cast(qraw, "uint16"), 0, cnt)
                                    else:
                                        if qmode == 2:
                                            _p2d_hist_quad_fast(x16, cur, hist_i,
                                                                T.cast(qraw, "uint16"), 1, cnt)
                                        else:
                                            _p2d_hist_quad_chunk(x16, cur, hist_i,
                                                                 T.cast(nuc3, "uint16"), cnt)
                                T.ascend_set_flag("V_MTE2", cur)
                            T.ascend_wait_flag("V_MTE2", 0)
                            T.ascend_wait_flag("V_MTE2", 1)
                    else:
                      for c in T.serial(nchunks):
                          cur = (it * PAR + c) % 2
                          oc = (it * PAR + c + 1) % 2
                          cnt = T.min(TILE, seg_len - c * TILE)
                          if c + 1 < nchunks:
                              if it * PAR + c > 0:
                                  T.ascend_wait_flag("V_MTE2", oc)
                              ncnt = T.min(TILE, seg_len - (c + 1) * TILE)
                              noff = seg_start + (c + 1) * TILE
                              T.copy(X[row, noff : noff + ncnt], x[oc, :ncnt],
                                     l2_cache_ctrl="NORMAL_FV")
                              T.ascend_set_flag("MTE2_V", oc)
                          else:
                              if ITERS > 1:  # noqa: SIM102
                                  if t + BLOCKS < TOT:
                                      if it * PAR + c > 0:
                                          T.ascend_wait_flag("V_MTE2", oc)
                                      nrow = row_tab[it + 1]
                                      nsegs = segs_tab[it + 1]
                                      nsegl = segl_tab[it + 1]
                                      ncnt0 = T.min(TILE, nsegl)
                                      T.copy(X[nrow, nsegs : nsegs + ncnt0], x[oc, :ncnt0],
                                             l2_cache_ctrl="NORMAL_FV")
                                      T.ascend_set_flag("MTE2_V", oc)
                          T.ascend_wait_flag("MTE2_V", cur)
                          if cls3 == 1:
                              if hmode == 1:
                                  _p2d_hist_sb8_fast(x16, cur, hist_i,
                                                     T.cast(hraw, "uint16"), 0, cnt)
                              else:
                                  if hmode == 2:
                                      _p2d_hist_sb8_fast(x16, cur, hist_i,
                                                         T.cast(hraw, "uint16"), 1, cnt)
                                  else:
                                      _p2d_hist_sb8_chunk(x16, cur, hist_i,
                                                          T.cast(nuc3, "uint16"), cnt)
                          else:
                              if cls3 == 2:
                                  if qmode == 1:
                                      _p2d_hist_quad_fast(x16, cur, hist_i,
                                                          T.cast(qraw, "uint16"), 0, cnt)
                                  else:
                                      if qmode == 2:
                                          _p2d_hist_quad_fast(x16, cur, hist_i,
                                                              T.cast(qraw, "uint16"), 1, cnt)
                                      else:
                                          _p2d_hist_quad_chunk(x16, cur, hist_i,
                                                               T.cast(nuc3, "uint16"), cnt)
                              else:
                                  _p2d_sync_touch(out_u)
                          T.ascend_set_flag("V_MTE2", cur)
                    if cls3 == 1:
                        T.ascend_set_flag("V_S", 0)
                        T.ascend_wait_flag("V_S", 0)
                        ex_tot = hist_i[256]
                        hist_i[255] = ex_tot
                        T.ascend_set_flag("S_MTE3", 0)
                        T.ascend_wait_flag("S_MTE3", 0)
                        T.copy(hist_i[:256], HIST[row, s, 0:256])
                        T.ascend_set_flag("MTE3_V", 0)
                        T.ascend_wait_flag("MTE3_V", 0)
                    else:
                        if cls3 == 2:
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.copy(hist_i[:1024], HIST[row, s, :])
                            T.ascend_set_flag("MTE3_V", 0)
                            T.ascend_wait_flag("MTE3_V", 0)
            if ITERS > 1:  # noqa: SIM102
                if bx < TOT:
                    nvalid3 = (TOT - bx + BLOCKS - 1) // BLOCKS
                    mch3 = nvalid3 * NCH
                    T.ascend_wait_flag("V_MTE2", (mch3 - 1) % 2)
                    if mch3 >= 2:
                        T.ascend_wait_flag("V_MTE2", (mch3 - 2) % 2)
            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 10)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 10)

            # ---------------- Phase 4a: uniform row loop computes row boundary ----------------
            local_lin = T.alloc_var("int32", init=0)
            for rit in T.serial(ROW_ITERS):
                row = T.alloc_var("int32", init=0)
                row = rit * BLOCKS + bx
                if row < B:
                    T.copy(SM[0, row, :, :], srow)
                    T.copy(SM[1, row, :, :], zrow)
                    T.ascend_set_flag("MTE2_S", 0)
                    T.ascend_wait_flag("MTE2_S", 0)
                    pv4 = p_ub[row]
                    _p2d_classify(srow, zrow, pv4, ci, cfg, S)
                    cls4 = ci[0]
                    nuc4 = T.cast(ci[1], "uint32")
                    base4 = cfg[0]
                    lo_f4 = cfg[1]
                    hi_f4 = cfg[2]
                    rmax4 = cfg[3]
                    tgt4 = cfg[4]
                    nanc4 = cfg[5]
                    RS[row, 2] = rmax4
                    RS[row, 4] = tgt4
                    if cls4 == 1:
                        for k in T.serial(S):
                            T.copy(HIST[row, k, 0:256], hist_row[k, 0:256])
                        T.ascend_set_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE2_V", 0)
                        with T.SimdVF():
                            mask32 = T.simd.pset(32)
                            acc = T.simd.alloc_local((1,), "int32")
                            zero_i = T.simd.vdup(T.int32(0), "int32")
                            for blk in T.serial(4):
                                acc[0] = zero_i
                                for k in T.serial(S):
                                    acc[0] = T.simd.vadd(
                                        acc[0], T.simd.vld(hist_row[k, blk * 64]), mask32)
                                T.simd.vsts(hist_i[blk * 64], acc[0], mask32)
                        _zw_key_weights(kw, nuc4, 256, rmax4, 16)
                        _p2d_boundary_vec(hist_i, kw, tmp_i, out_u, 256, T.int32(0),
                                          nuc4, base4, tgt4, T.int32(256))
                        if out_u[1] != 0:
                            RS[row, 0] = T.float32(0)
                            RS[row, 1] = T.cast(out_u[0], "float32")
                        else:
                            RS[row, 0] = T.float32(1)
                    else:
                        if cls4 == 2:
                            for k in T.serial(S):
                                T.copy(HIST[row, k, 0:1024], hist_row[k, 0:1024])
                            T.ascend_set_flag("MTE2_V", 0)
                            T.ascend_wait_flag("MTE2_V", 0)
                            with T.SimdVF():
                                mask32 = T.simd.pset(32)
                                acc = T.simd.alloc_local((1,), "int32")
                                zero_i = T.simd.vdup(T.int32(0), "int32")
                                for blk in T.serial(16):
                                    acc[0] = zero_i
                                    for k in T.serial(S):
                                        acc[0] = T.simd.vadd(
                                            acc[0], T.simd.vld(hist_row[k, blk * 64]), mask32)
                                    T.simd.vsts(hist_i[blk * 64], acc[0], mask32)
                            _zw_key_weights(kw, nuc4, 1024, rmax4, 16)
                            _p2d_boundary_vec(hist_i, kw, tmp_i, out_u, 1024, T.int32(0),
                                              nuc4, base4, tgt4, T.int32(1024))
                            if out_u[1] != 0:
                                RS[row, 0] = T.float32(0)
                                RS[row, 1] = T.cast(out_u[0], "float32")
                            else:
                                RS[row, 0] = T.float32(1)
                        else:
                            if cls4 == 3:
                                RS[row, 0] = T.float32(3)
                                RS[row, 1] = lo_f4
                                RS[row, 5] = hi_f4
                                RS[row, 6] = base4
                                local_lin = 1
                            else:
                                if cls4 == 4:
                                    RS[row, 0] = T.float32(1)
                                    local_lin = 1
                                else:
                                    RS[row, 0] = T.float32(2)
                                    RS[row, 3] = nanc4

            if ITERS > 1:
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
                FBG[bx] = local_lin
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
            else:
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 11)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 11)

            # ---------------- Phase 4b: dense/special mask + linear compaction ----------------
            for it in T.serial(ITERS):
                t = it * BLOCKS + bx
                if t < TOT:
                    row = T.alloc_var("int32", init=0)
                    s = T.alloc_var("int32", init=0)
                    seg_start = T.alloc_var("int32", init=0)
                    seg_len = T.alloc_var("int32", init=0)
                    nchunks = T.alloc_var("int32", init=0)
                    row = row_tab[it]
                    s = s_tab[it]
                    seg_start = segs_tab[it]
                    seg_len = segl_tab[it]
                    nchunks = nch_tab[it]
                    T.copy(RS[row, :], state8)
                    T.ascend_set_flag("MTE2_S", 0)
                    T.ascend_wait_flag("MTE2_S", 0)
                    flb = state8[0]
                    if flb == T.float32(0):
                        bkey_b = T.cast(T.cast(state8[1], "int32"), "uint16")
                        _p2d_mask_write_slice(X, Y, x, x16, row, seg_start, seg_len,
                                              nchunks, 0, bkey_b, T.float32(0),
                                              T.float32(0), T.float32(0), TILE)
                    else:
                        if flb == T.float32(2):
                            rmax_b = state8[2]
                            nanc_b = state8[3]
                            pv_b = p_ub[row]
                            _p2d_mask_special_slice(X, Y, x, x16, row, seg_start, seg_len,
                                                    nchunks, rmax_b, pv_b, nanc_b, TILE)
                        else:
                            if flb == T.float32(3):
                                lo_b = state8[1]
                                hi_b = state8[5]
                                rmax_b = state8[2]
                                _zw_zero_vecs(cnt_i, 1, "int32")
                                nchunks_l = (seg_len + LIN_TILE - 1) // LIN_TILE
                                c0 = T.min(LIN_TILE, seg_len)
                                T.copy(X[row, seg_start : seg_start + c0], xlin[0, :c0],
                                       l2_cache_ctrl="NORMAL_FV")
                                T.ascend_set_flag("MTE2_V", 0)
                                for c in T.serial(nchunks_l):
                                    cur = c % 2
                                    oc = (c + 1) % 2
                                    cnt_l = T.min(LIN_TILE, seg_len - c * LIN_TILE)
                                    if c + 1 < nchunks_l:
                                        if c > 0:
                                            T.ascend_wait_flag("V_MTE2", oc)
                                        ncnt_l = T.min(LIN_TILE, seg_len - (c + 1) * LIN_TILE)
                                        noff_l = seg_start + (c + 1) * LIN_TILE
                                        T.copy(X[row, noff_l : noff_l + ncnt_l], xlin[oc, :ncnt_l],
                                               l2_cache_ctrl="NORMAL_FV")
                                        T.ascend_set_flag("MTE2_V", oc)
                                    T.ascend_wait_flag("MTE2_V", cur)
                                    _p2d_lin_compact_fast(xlin, cur, w_ub, cnt_i,
                                                          lo_b, hi_b, rmax_b, cnt_l)
                                    T.ascend_set_flag("V_MTE2", cur)
                                T.ascend_wait_flag("V_MTE2", 0)
                                if nchunks_l > 1:
                                    T.ascend_wait_flag("V_MTE2", 1)
                                T.ascend_set_flag("V_S", 0)
                                T.ascend_wait_flag("V_S", 0)
                                cnt_tot = cnt_i[0]
                                SM[2, row, s, 0] = state8[6]
                                if cnt_tot <= T.int32(16384):
                                    padded = ((cnt_tot + 63) // 64) * 64
                                    if padded > cnt_tot:
                                        pbase = (cnt_tot // 64) * 64
                                        prem = cnt_tot - pbase
                                        with T.SimdVF():
                                            pmask = T.simd.pset(32)
                                            pneg = T.simd.vdup(T.float32(-1.0), "float32")
                                            pvalid = T.simd.update_mask(prem, 32)
                                            pcur = T.simd.vld(w_ub[pbase])
                                            T.simd.vsts(w_ub[pbase],
                                                        T.simd.vsel(pcur, pneg, pvalid), pmask)
                                    T.ascend_set_flag("V_MTE3", 0)
                                    T.ascend_wait_flag("V_MTE3", 0)
                                    SM[2, row, s, 1] = T.cast(padded, "float32")
                                    if padded > 0:
                                        T.copy(w_ub[:padded], COMP[row, s, 0:padded])
                                        T.ascend_set_flag("MTE3_V", 0)
                                        T.ascend_wait_flag("MTE3_V", 0)
                                        T.ascend_set_flag("V_MTE2", 2)
                                        T.ascend_wait_flag("V_MTE2", 2)
                                else:
                                    SM[2, row, s, 1] = T.float32(0)
                                    RS[row, 0] = T.float32(1)
            global_lin = T.alloc_var("int32", init=1)
            if ITERS > 1:
                T.copy(FBG[:56], fbg_ub[:56])
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                global_lin = 0
                for kb in T.serial(56):
                    if fbg_ub[kb] != 0:
                        global_lin = 1
            if global_lin != 0:
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)

                # ---------------- Phase 4c: linear scan + mask; fallback flag gather ----------------
                local_fb = T.alloc_var("int32", init=0)
                for it in T.serial(ITERS):
                    t = it * BLOCKS + bx
                    if t < TOT:
                        row = T.alloc_var("int32", init=0)
                        s = T.alloc_var("int32", init=0)
                        seg_start = T.alloc_var("int32", init=0)
                        seg_len = T.alloc_var("int32", init=0)
                        nchunks = T.alloc_var("int32", init=0)
                        row = row_tab[it]
                        s = s_tab[it]
                        seg_start = segs_tab[it]
                        seg_len = segl_tab[it]
                        nchunks = nch_tab[it]
                        T.copy(RS[row, :], state8)
                        T.ascend_set_flag("MTE2_S", 0)
                        T.ascend_wait_flag("MTE2_S", 0)
                        flc = state8[0]
                        if flc == T.float32(1):
                            local_fb = 1
                        else:
                            if flc == T.float32(3):
                                T.copy(SM[2, row, :, :], zrow)
                                T.ascend_set_flag("MTE2_S", 0)
                                T.ascend_wait_flag("MTE2_S", 0)
                                above_row = T.alloc_var("float32", init=0)
                                above_row = state8[6]
                                cnt_row = T.alloc_var("int32", init=0)
                                for k in T.serial(S):
                                    cnt_row = cnt_row + T.cast(zrow[k, 1], "int32")
                                lo_r = state8[1]
                                hi_r = state8[5]
                                rmax_r = state8[2]
                                tgt_r = state8[4]
                                wofs = T.alloc_var("int32", init=0)
                                for k in T.serial(S):
                                    ck = T.cast(zrow[k, 1], "int32")
                                    if ck > 0:
                                        T.copy(COMP[row, k, 0:ck], w_ub[wofs : wofs + ck])
                                        wofs = wofs + ck
                                T.ascend_set_flag("MTE2_V", 0)
                                T.ascend_wait_flag("MTE2_V", 0)
                                klo = _zw_key_scalar(lo_r, 16)
                                khi = _zw_key_scalar(hi_r, 16)
                                if klo <= khi and cnt_row > 0 and cnt_row <= T.int32(16384):
                                    _p2d_w4_ub_scan(w_ub, stats, cnt_row, above_row, tgt_r,
                                                    rmax_r, klo, khi, 16, 16, out_u)
                                else:
                                    out_u[1] = T.uint32(0)
                                if out_u[1] != 0:
                                    bkey_c = T.cast(out_u[0], "uint16")
                                    _p2d_mask_write_slice(X, Y, x, x16, row, seg_start, seg_len,
                                                          nchunks, 0, bkey_c, T.float32(0),
                                                          T.float32(0), T.float32(0), TILE)
                                else:
                                    RS[row, 0] = T.float32(1)
                                    local_fb = 1
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
                FBG[bx] = local_fb
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 10)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 10)

                # ---------------- Phase 5: fallback exact 16-bit binary search (skipped if none) ----------------
                T.copy(FBG[:56], fbg_ub[:56])
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                global_fb = T.alloc_var("int32", init=0)
                for kb in T.serial(56):
                    if fbg_ub[kb] != 0:
                        global_fb = 1
                if global_fb != 0:
                    T.copy(RS[:, :], rs_all)
                    T.ascend_set_flag("MTE2_S", 0)
                    T.ascend_wait_flag("MTE2_S", 0)
                    for it in T.serial(ITERS):
                        t = it * BLOCKS + bx
                        if t < TOT:
                            row = T.alloc_var("int32", init=0)
                            s = T.alloc_var("int32", init=0)
                            row = t // S
                            s = t % S
                            fbs = T.alloc_var("int32", init=0)
                            if rs_all[row, 0] == T.float32(1):
                                fbs = 1
                            bs_ub[it, 2] = fbs
                            bs_ub[it, 0] = 0
                            bs_ub[it, 1] = 65535
                    for _step in T.serial(16):
                        for it in T.serial(ITERS):
                            t = it * BLOCKS + bx
                            if t < TOT:  # noqa: SIM102
                                if bs_ub[it, 2] != 0:
                                    lo = bs_ub[it, 0]
                                    hi = bs_ub[it, 1]
                                    if lo < hi:
                                        mid = lo + (hi - lo + 1) // 2
                                        row = T.alloc_var("int32", init=0)
                                        s = T.alloc_var("int32", init=0)
                                        row = t // S
                                        s = t % S
                                        start_u = T.alloc_var("int32", init=0)
                                        start_u = s * BASE_U + T.min(s, REM_U)
                                        len_u = T.alloc_var("int32", init=0)
                                        len_u = BASE_U + T.if_then_else(s < REM_U, 1, 0)
                                        seg_start = T.alloc_var("int32", init=0)
                                        seg_start = start_u * 128
                                        seg_len = T.alloc_var("int32", init=0)
                                        seg_len = len_u * 128
                                        nchunks = T.alloc_var("int32", init=0)
                                        nchunks = (seg_len + TILE - 1) // TILE
                                        c0 = T.min(TILE, seg_len)
                                        T.copy(X[row, seg_start : seg_start + c0], x[0, :c0],
                                               l2_cache_ctrl="NORMAL_FV")
                                        T.ascend_set_flag("MTE2_V", 0)
                                        psum = T.alloc_var("float32", init=0)
                                        for c in T.serial(nchunks):
                                            cur = c % 2
                                            oc = (c + 1) % 2
                                            cnt = T.min(TILE, seg_len - c * TILE)
                                            if c + 1 < nchunks:
                                                if c > 0:
                                                    T.ascend_wait_flag("V_MTE2", oc)
                                                ncnt = T.min(TILE, seg_len - (c + 1) * TILE)
                                                noff = seg_start + (c + 1) * TILE
                                                T.copy(X[row, noff : noff + ncnt], x[oc, :ncnt],
                                                       l2_cache_ctrl="NORMAL_FV")
                                                T.ascend_set_flag("MTE2_V", oc)
                                            T.ascend_wait_flag("MTE2_V", cur)
                                            _p2d_mass_ge_chunk(x, cur, st, cnt, rs_all[row, 2], mid)
                                            T.ascend_set_flag("V_S", 0)
                                            T.ascend_wait_flag("V_S", 0)
                                            psum = psum + st[0]
                                            T.ascend_set_flag("V_MTE2", cur)
                                        T.ascend_wait_flag("V_MTE2", 0)
                                        if nchunks > 1:
                                            T.ascend_wait_flag("V_MTE2", 1)
                                        SM[1, row, s, 4] = psum
                        T.ascend_set_flag("S_MTE3", 0)
                        T.ascend_wait_flag("S_MTE3", 0)
                        T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                        T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
                        for it in T.serial(ITERS):
                            t = it * BLOCKS + bx
                            if t < TOT:  # noqa: SIM102
                                if bs_ub[it, 2] != 0:
                                    lo = bs_ub[it, 0]
                                    hi = bs_ub[it, 1]
                                    if lo < hi:
                                        mid = lo + (hi - lo + 1) // 2
                                        row = T.alloc_var("int32", init=0)
                                        s = T.alloc_var("int32", init=0)
                                        row = t // S
                                        s = t % S
                                        T.copy(SM[1, row, :, :], zrow)
                                        T.ascend_set_flag("MTE2_S", 0)
                                        T.ascend_wait_flag("MTE2_S", 0)
                                        psum2 = T.alloc_var("float32", init=0)
                                        for k in T.serial(S):
                                            psum2 = psum2 + zrow[k, 4]
                                        if psum2 >= rs_all[row, 4]:
                                            bs_ub[it, 0] = mid
                                        else:
                                            bs_ub[it, 1] = mid - 1
                        T.ascend_set_flag("S_MTE3", 0)
                        T.ascend_wait_flag("S_MTE3", 0)
                        T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 9)
                        T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 9)
                    for it in T.serial(ITERS):
                        t = it * BLOCKS + bx
                        if t < TOT:  # noqa: SIM102
                            if bs_ub[it, 2] != 0:
                                row = T.alloc_var("int32", init=0)
                                s = T.alloc_var("int32", init=0)
                                row = t // S
                                s = t % S
                                start_u = T.alloc_var("int32", init=0)
                                start_u = s * BASE_U + T.min(s, REM_U)
                                len_u = T.alloc_var("int32", init=0)
                                len_u = BASE_U + T.if_then_else(s < REM_U, 1, 0)
                                seg_start = T.alloc_var("int32", init=0)
                                seg_start = start_u * 128
                                seg_len = T.alloc_var("int32", init=0)
                                seg_len = len_u * 128
                                nchunks = T.alloc_var("int32", init=0)
                                nchunks = (seg_len + TILE - 1) // TILE
                                bkey = T.cast(bs_ub[it, 0], "uint16")
                                _p2d_mask_write_slice(X, Y, x, x16, row, seg_start, seg_len,
                                                      nchunks, 0, bkey, T.float32(0),
                                                      T.float32(0), T.float32(0), TILE)

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[2],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        },
    )


_UB_RESIDENT_CAP = 10000


@functools.lru_cache(maxsize=64)
def _build_ub_resident(batch, vocab, dtype):
    """Single-HBM-read UB-resident Zero-W builder for tiny-vocab top-p (b100-fp16)."""
    blocks = min(batch, 56)
    is_fp16 = dtype == "float16"
    shift = 16 if dtype == "bfloat16" else 13
    bits = 32 - shift
    key_offset = 0 if dtype == "bfloat16" else 0x54000
    zw_dense_floor = 0.0625 if dtype == "float16" else -3.4e38
    neginf_bits = 0xFF80 if dtype == "bfloat16" else 0xFC00
    P_SPLIT = 0.82
    if dtype == "bfloat16":
        P3, P2, P1 = 255, 511, 1535
        D3 = 1023
        K2, K1 = 0x4380, 0x3F80
    else:
        P3, P2, P1 = 1023, 2047, 6143
        D3 = 16383
        K2, K1 = 0x233FE, 0x1F3FF
    is_fp16_i = 1 if is_fp16 else 0

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        P: T.Tensor((batch,), "float32"),
        Y: T.Tensor((batch, vocab), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x_ub = T.alloc_shared((vocab,), dtype)
            x16 = T.view(x_ub, shape=(vocab,), dtype="uint16")
            hist_i = T.alloc_shared((1280,), "int32")
            kw = T.alloc_shared((1600,), "float32")
            w_ub = T.alloc_shared((10240,), "float32")
            stats = T.alloc_shared((64,), "float32")
            mn_ub = T.alloc_shared((128,), "uint16")
            param = T.alloc_shared((8,), "float32")
            tmp_i = T.alloc_shared((8,), "int32")
            out_u = T.alloc_shared((8,), "uint32")
            bounds_i = T.alloc_shared((16,), "int32")
            lin_f = T.alloc_shared((8,), "float32")
            cnt_i = T.alloc_shared((8,), "int32")
            ctl = T.alloc_shared((8,), "int32")
            for r in T.serial(T.ceildiv(batch, blocks)):
                row = r * blocks + bx
                if row < batch:
                    T.copy(P[row : row + 1], param[:1])
                    T.copy(X[row, 0:vocab], x_ub[:vocab])
                    _zw_zero_vecs(mn_ub, 1, "uint16")
                    _zw_max_nan_u16(x16, mn_ub, vocab, is_fp16_i)
                    mk = T.cast(mn_ub[0], "uint32")
                    mraw = T.alloc_var("uint32", init=0)
                    if mk >= T.uint32(0x8000):  # noqa: SIM108
                        mraw = mk ^ T.uint32(0x8000)
                    else:
                        mraw = mk ^ T.uint32(0xFFFF)
                    maximum = T.alloc_var("float32", init=0)
                    if dtype == "bfloat16":
                        maximum = T.reinterpret(mraw << T.uint32(16), "float32")
                    else:
                        maximum = T.cast(
                            T.reinterpret(T.cast(mraw, "uint16"), "float16"),
                            "float32",
                        )
                    nan_flag = T.alloc_var("int32", init=0)
                    if mn_ub[16] != T.uint16(0):
                        nan_flag = 1
                    pval = param[0]
                    keepall = T.alloc_var("int32", init=0)
                    if nan_flag != 0:
                        keepall = 1
                    if maximum == T.infinity("float32"):
                        keepall = 1
                    if maximum == -T.infinity("float32"):
                        keepall = 1
                    if pval > T.float32(1):
                        keepall = 1
                    if pval != pval:
                        keepall = 1
                    if keepall != 0:
                        T.copy(x_ub[:vocab], Y[row, 0:vocab])
                    if keepall == 0 and pval == T.float32(1):
                        _ub_mask_top(x_ub, vocab, maximum, dtype)
                        T.copy(x_ub[:vocab], Y[row, 0:vocab])
                    if keepall == 0 and pval <= T.float32(0):
                        _ub_mask_general(x_ub, vocab, maximum, pval,
                                         T.cast(nan_flag, "float32"), dtype)
                        T.copy(x_ub[:vocab], Y[row, 0:vocab])
                    if (
                        keepall == 0
                        and pval > T.float32(0)
                        and pval != T.float32(1)
                    ):
                        zw_km = _key(maximum, shift)
                        a1 = T.alloc_var("uint32", init=0)
                        a2 = T.alloc_var("uint32", init=0)
                        a3 = T.alloc_var("uint32", init=0)
                        if pval <= T.float32(P_SPLIT):
                            a3 = _sub_sat(zw_km, P3)
                            a2 = _sub_sat(zw_km, P2)
                            a1 = _sub_sat(zw_km, P1)
                        else:
                            a3 = _sub_sat(zw_km, D3)
                            a2 = T.uint32(K2)
                            a1 = T.uint32(K1)
                        ab1 = _value_from_key(a1, shift)
                        ab2 = _value_from_key(a2, shift)
                        ab3 = _value_from_key(a3, shift)
                        stats[0] = T.float32(0)
                        stats[8] = T.float32(0)
                        stats[16] = T.float32(0)
                        stats[24] = T.float32(0)
                        _zw_mass_tile(x_ub, stats, vocab, maximum, dtype,
                                      ab1, ab2, ab3)
                        zw_mass = stats[0]
                        target = T.max(zw_mass * pval, T.float32(2.0**-126))
                        if dtype == "bfloat16":  # noqa: SIM108
                            zw_k16 = zw_km
                        else:
                            zw_k16 = zw_km - T.uint32(0x54000)
                        b3 = _sub_sat(zw_k16, P3)
                        b2 = _sub_sat(zw_k16, P2)
                        b1 = _sub_sat(zw_k16, P1)
                        mode = T.alloc_var("int32", init=0)
                        nuc = T.alloc_var("uint32", init=0)
                        base = T.alloc_var("float32", init=0)
                        lo_f = T.alloc_var("float32", init=0)
                        hi_f = T.alloc_var("float32", init=0)
                        if pval <= T.float32(P_SPLIT):
                            if stats[24] >= target:
                                mode = 1 if dtype == "bfloat16" else 2
                                nuc = b3
                                base = T.float32(0)
                            else:
                                if stats[16] >= target:
                                    mode = 1 if dtype == "bfloat16" else 2
                                    nuc = b2
                                    base = stats[24]
                                else:
                                    if stats[8] >= target:
                                        mode = 2 if dtype == "bfloat16" else 3
                                        nuc = b1
                                        base = stats[16]
                        else:
                            if dtype == "bfloat16":
                                if stats[24] >= target:
                                    mode = 2
                                    nuc = a3
                                    base = T.float32(0)
                                else:
                                    if stats[16] >= target:
                                        mode = 4
                                        lo_f = ab2
                                        hi_f = ab3
                                        base = stats[24]
                                    else:
                                        if stats[8] >= target:
                                            mode = 2
                                            nuc = a1
                                            base = stats[16]
                            else:
                                if stats[24] >= target:
                                    mode = 4
                                    lo_f = ab3
                                    hi_f = maximum + T.float32(0.25)
                                    base = T.float32(0)
                                else:
                                    if stats[16] >= target:
                                        mode = 4
                                        lo_f = ab2
                                        hi_f = ab3
                                        base = stats[24]
                                    else:
                                        if stats[8] >= target:
                                            mode = 4
                                            lo_f = ab1
                                            hi_f = ab2
                                            base = stats[16]
                        if dtype == "float16":  # noqa: SIM102
                            if pval <= T.float32(P_SPLIT) and maximum < T.float32(zw_dense_floor):
                                mode = 0
                        ctl[0] = T.int32(0)
                        # ---- mode 1: 256-key sb8 (bf16 only; fp16 selection never picks it) ----
                        if dtype == "bfloat16":  # noqa: SIM102
                            if mode == 1:
                                _ub_try_mode1(x16, hist_i, kw, tmp_i, out_u, nuc,
                                              base, target, maximum, shift, key_offset,
                                              neginf_bits, vocab, ctl)
                        # ---- mode 2: 1024-key quad ----
                        if mode == 2:
                            _ub_try_mode2(x16, hist_i, kw, tmp_i, out_u, nuc,
                                          base, target, maximum, shift, key_offset,
                                          neginf_bits, vocab, ctl)
                        # ---- mode 3: fp16 sb12 two-pass ----
                        if mode == 3:
                            _ub_try_mode3(x_ub, x16, hist_i, kw, stats, tmp_i,
                                          out_u, bounds_i, nuc, base, target,
                                          maximum, dtype, shift, key_offset, vocab,
                                          neginf_bits, ctl)
                        # ---- mode 4: linear 255-bin + compact ----
                        if mode == 4:  # noqa: SIM102
                            if lo_f < hi_f:
                                _ub_try_mode4(x_ub, x16, x16, hist_i, kw, w_ub,
                                              stats, cnt_i, out_u, bounds_i, lin_f,
                                              lo_f, hi_f, base, target, maximum,
                                              dtype, bits, shift, vocab,
                                              neginf_bits, ctl)
                        # ---- exact fallback 16-bit binary search ----
                        if ctl[0] == 0:
                            _ub_fallback(x_ub, x16, stats, out_u, target,
                                         maximum, dtype, vocab, neginf_bits)
                        T.copy(x_ub[:vocab], Y[row, 0:vocab])

    return tilelang.compile(main, target="ascend", out_idx=[2])


@T.macro
def _ub_try_mode1(x16, hist_i, kw, tmp_i, out_u, nuc, base, target, maximum,
                  shift: int, key_offset, neginf_bits: int, vocab, ctl):
    _zw_zero_vecs(hist_i, 5, "int32")
    hmode = T.alloc_var("int32", init=0)
    hraw = T.alloc_var("uint16", init=0)
    if nuc >= T.uint32(0x8000):
        hr = nuc ^ T.uint32(0x8000)
        if hr <= T.uint32(0x7C00):
            hmode = 1
            hraw = T.cast(hr, "uint16")
    else:
        hr2 = nuc ^ T.uint32(0xFFFF)
        if hr2 >= T.uint32(0x83FF):
            hmode = 2
            hraw = T.cast(hr2, "uint16")
    if hmode == 1:
        _zw_hist_sb8_fast(x16, hist_i, hraw, 0, vocab)
    else:
        if hmode == 2:
            _zw_hist_sb8_fast(x16, hist_i, hraw, 1, vocab)
        else:
            _zw_hist_sb8(x16, hist_i, T.cast(nuc, "uint16"), vocab)
    hist_i[255] = hist_i[256]
    _zw_key_weights(kw, nuc + T.uint32(key_offset), 256, maximum, shift)
    _ub_boundary_vec(hist_i, kw, tmp_i, out_u, 256, T.int32(0), nuc, base, target,
                     T.int32(256))
    if out_u[1] != 0:
        _ub_mask_key16(x16, vocab, T.cast(out_u[0], "uint16"), neginf_bits)
        ctl[0] = T.int32(1)


@T.macro
def _ub_try_mode2(x16, hist_i, kw, tmp_i, out_u, nuc, base, target, maximum,
                  shift: int, key_offset, neginf_bits: int, vocab, ctl):
    _zw_zero_vecs(hist_i, 16, "int32")
    qmode = T.alloc_var("int32", init=0)
    qraw = T.alloc_var("uint16", init=0)
    if nuc >= T.uint32(0x8000):
        qr = nuc ^ T.uint32(0x8000)
        if qr <= T.uint32(0x7C00):
            qmode = 1
            qraw = T.cast(qr, "uint16")
    else:
        qr2 = nuc ^ T.uint32(0xFFFF)
        if qr2 >= T.uint32(0x83FF):
            qmode = 2
            qraw = T.cast(qr2, "uint16")
    if qmode == 1:
        _zw_hist_1024_fast(x16, hist_i, qraw, 0, vocab)
    else:
        if qmode == 2:
            _zw_hist_1024_fast(x16, hist_i, qraw, 1, vocab)
        else:
            _zw_hist_1024(x16, hist_i, T.cast(nuc, "uint16"), vocab)
    _zw_key_weights(kw, nuc + T.uint32(key_offset), 1024, maximum, shift)
    _ub_boundary_vec(hist_i, kw, tmp_i, out_u, 1024, T.int32(0), nuc, base, target,
                     T.int32(1024))
    if out_u[1] != 0:
        _ub_mask_key16(x16, vocab, T.cast(out_u[0], "uint16"), neginf_bits)
        ctl[0] = T.int32(1)


@T.macro
def _ub_try_mode3(x_ub, x16, hist_i, kw, stats, tmp_i, out_u, bounds_i, nuc, base,
                  target, maximum, dtype: str, shift: int, key_offset,
                  vocab, neginf_bits: int, ctl):
    _zw_zero_vecs(hist_i, 4, "int32")
    cmode = T.alloc_var("int32", init=0)
    craw = T.alloc_var("uint16", init=0)
    if nuc >= T.uint32(0x8000):
        cr = nuc ^ T.uint32(0x8000)
        if cr <= T.uint32(0x6C00):
            cmode = 1
            craw = T.cast(cr, "uint16")
    if cmode == 1:
        _zw_hist_coarse_fast(x16, hist_i, craw, 4096, 4, vocab)
    else:
        _zw_hist_coarse(x16, hist_i, T.cast(nuc, "uint16"), 4096, 4, vocab)
    _zw_key_weights_cap(kw, nuc + T.uint32(key_offset), 4096, 4, maximum, shift)
    _zw_bounds_coarse_b(hist_i, kw, T.cast(nuc, "int32"), base, target, 4096, 16, bounds_i)
    if bounds_i[0] != 0:
        _zw_zero_vecs(hist_i, 4, "int32")
        stats[0] = T.float32(0)
        span = bounds_i[3]
        lo2 = bounds_i[4]
        hi2 = bounds_i[5]
        hi2_val = _zw_vfk(T.cast(hi2, "uint32") + T.uint32(key_offset), shift)
        fmode = T.alloc_var("int32", init=0)
        fraw = T.alloc_var("uint16", init=0)
        if lo2 >= T.int32(0x8000):
            fr = T.cast(lo2, "uint32") ^ T.uint32(0x8000)
            if fr + T.cast(span - 1, "uint32") <= T.uint32(0x7BFF):
                fmode = 1
                fraw = T.cast(fr, "uint16")
        if fmode == 1:
            _zw_fine_mass_fast(x_ub, x16, hist_i, stats, fraw, span, hi2_val,
                               maximum, dtype, vocab)
        else:
            _zw_fine_mass(x_ub, x16, hist_i, stats, T.cast(lo2, "uint16"), span,
                          hi2_val, maximum, dtype, vocab)
        hist_i[255] = T.int32(0)
        mass_ab = T.alloc_var("float32", init=0)
        mass_ab = stats[0]
        _zw_key_weights(kw, T.cast(lo2, "uint32") + T.uint32(key_offset), 256,
                        maximum, shift)
        _ub_boundary_vec(hist_i, kw, tmp_i, out_u, 256, T.int32(0), lo2,
                         mass_ab, target, T.int32(span))
        if out_u[1] != 0:
            _ub_mask_key16(x16, vocab, T.cast(out_u[0], "uint16"), neginf_bits)
            ctl[0] = T.int32(1)


@T.macro
def _ub_try_mode4(x_ub, x16, x16_2, hist_i, kw, w_ub, stats, cnt_i, out_u,
                  bounds_i, lin_f, lo_f, hi_f, base, target, maximum,
                  dtype: str, bits: int, shift: int, vocab, neginf_bits: int, ctl):
    _zw_zero_vecs(hist_i, 4, "int32")
    inv_w1 = T.float32(255.0) / (hi_f - lo_f)
    _zw_lin_hist(x_ub, hist_i, lo_f, inv_w1, hi_f, dtype, vocab)
    _zw_lin_bounds(hist_i, kw, lo_f, hi_f, maximum, base, target, bounds_i, lin_f)
    if bounds_i[0] != 0:  # noqa: SIM102
        if bounds_i[1] <= T.int32(_UB_RESIDENT_CAP):
            lo2 = lin_f[0]
            hi2 = lin_f[1]
            cnt_i[0] = T.int32(0)
            _zw_lin_compact(x_ub, w_ub, stats, cnt_i, lo2, hi2, maximum, dtype, vocab)
            above_v = T.alloc_var("float32", init=0)
            above_v = stats[0]
            klo = _zw_key_scalar(lo2, shift)
            khi = _zw_key_scalar(hi2, shift)
            if klo <= khi and cnt_i[0] > 0:
                _w4_ub_scan(w_ub, stats, cnt_i, above_v, target, maximum, klo, khi,
                            bits, shift, out_u)
                if out_u[1] != 0:
                    if dtype == "float16":
                        bkey = T.cast(_fp16_key19_to_key16(out_u[0]), "uint16")
                    else:
                        bkey = T.cast(out_u[0], "uint16")
                    _ub_mask_key16(x16, vocab, bkey, neginf_bits)
                    ctl[0] = T.int32(1)


@T.macro
def _ub_fallback(x_ub, x16, stats, out_u, target, maximum, dtype: str, vocab,
                 neginf_bits: int):
    lo_k = T.alloc_var("int32", init=0)
    hi_k = T.alloc_var("int32", init=65535)
    for _it in T.serial(16):
        if lo_k < hi_k:
            mid = (lo_k + hi_k + 1) // 2
            mr = T.alloc_var("uint32", init=0)
            if mid >= T.int32(0x8000):
                mr = T.cast(mid, "uint32") ^ T.uint32(0x8000)
            else:
                mr = T.cast(mid, "uint32") ^ T.uint32(0xFFFF)
            piv = T.alloc_var("float32", init=0)
            if dtype == "bfloat16":
                piv = T.reinterpret(mr << T.uint32(16), "float32")
            else:
                piv = T.cast(T.reinterpret(T.cast(mr, "uint16"), "float16"), "float32")
            _ub_mass_ge_val(x_ub, stats, vocab, maximum, piv, dtype)
            if stats[0] >= target:
                lo_k = mid
            else:
                hi_k = mid - 1
    _ub_mask_key16(x16, vocab, T.cast(lo_k, "uint16"), neginf_bits)


class _MaskKernel(Kernel):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    mode: ClassVar[str]

    @classmethod
    def refusal(cls, call):
        if call.batch * call.vocab > 2**31 - 1:
            return "logit offsets require B * V <= 2**31 - 1"
        return None

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call
        _dt = str(call.dtype).split(".")[-1]
        self.s2d = 0
        self.ub = 0
        if call.batch and call.vocab:
            if (
                self.mode == "top_p"
                and _dt in ("float16", "bfloat16")
                and call.batch > 1
                and call.vocab <= 32768
                and call.vocab % 128 == 0
            ):
                self.ub = 1
                self.kernel = _build_ub_resident(call.batch, call.vocab, _dt)
            elif self.mode == "top_p" and _dt == "bfloat16" and (call.batch, call.vocab) in _ROUTE_2D:
                self.s2d = _ROUTE_2D[(call.batch, call.vocab)]
                self.kernel = _build_2d(call.batch, call.vocab, _dt, self.s2d)
            elif call.batch == 1 or _dt == "float32":
                self.kernel = _build_legacy(call.batch, call.vocab, _dt, self.mode)
            else:
                self.kernel = _build(call.batch, call.vocab, _dt, self.mode)
        else:
            self.kernel = None
        width = min(16384, max(64, tilelang.next_power_of_2(call.vocab)))
        self.padded = ((call.vocab + width - 1) // width) * width
        self.blocks = min(call.batch, 56)
        self.has_p = self.mode in ("top_p", "top_k_top_p")
        self.w_in_ub = (
            self.has_p
            and call.dtype != torch.float32
            and self.padded // width <= 2
        )

    def _run(self, logits, k=None, p=None):
        if self.kernel is None:
            return torch.empty_like(logits)
        if self.ub:
            return self.kernel(logits, p)
        # Unused arguments remain device buffers and never influence the selected mode.
        if k is None:
            k = torch.empty((self.call.batch,), dtype=torch.int32, device=logits.device)
        if p is None:
            p = torch.empty((self.call.batch,), dtype=torch.float32, device=logits.device)
        # The row's unnormalised weights, one tile-padded row per vector block. A
        # top-k-only call never reads it, so it passes a single dummy element.
        if self.has_p and not self.w_in_ub:
            w = torch.empty((self.blocks * self.padded,), dtype=torch.float32, device=logits.device)
        else:
            w = torch.empty((1,), dtype=torch.float32, device=logits.device)
        if self.s2d:
            b = self.call.batch
            sm = torch.empty((3, b, self.s2d, 8), dtype=torch.float32, device=logits.device)
            hist = torch.empty((b, self.s2d, 1024), dtype=torch.int32, device=logits.device)
            comp = torch.empty((b, self.s2d, 16384), dtype=torch.float32, device=logits.device)
            rs = torch.empty((b, 8), dtype=torch.float32, device=logits.device)
            fbg = torch.empty((56,), dtype=torch.int32, device=logits.device)
            return self.kernel(logits, p, sm, hist, comp, rs, fbg)
        return self.kernel(logits, k, p, w)


class AscendTopKMaskKernel(_MaskKernel, TopKMaskFwdInterface):
    mode = "top_k"

    def forward(self, logits, k):
        return self._run(logits, k=k)


class AscendTopPMaskKernel(_MaskKernel, TopPMaskFwdInterface):
    mode = "top_p"

    def forward(self, logits, p):
        return self._run(logits, p=p)


class AscendTopKTopPMaskKernel(_MaskKernel, TopKTopPMaskFwdInterface):
    mode = "top_k_top_p"

    def forward(self, logits, k, p):
        return self._run(logits, k=k, p=p)


register_kernel_type("TopKMaskFwdOp", "ascend", AscendTopKMaskKernel)
register_kernel_type("TopPMaskFwdOp", "ascend", AscendTopPMaskKernel)
register_kernel_type("TopKTopPMaskFwdOp", "ascend", AscendTopKTopPMaskKernel)
