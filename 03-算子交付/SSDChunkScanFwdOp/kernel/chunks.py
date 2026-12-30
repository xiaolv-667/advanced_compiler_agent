"""Cube contractions and vector preprocessing for State-Space Dual (SSD) chunks."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.mamba.call_spec import (
    SSDChunkCouplingFwdInterface,
    SSDChunkScanFwdInterface,
    SSDChunkStateFwdInterface,
)
from tileops.backend._registry import register_kernel_type

__all__ = ["AscendSSDChunkCouplingKernel", "AscendSSDChunkScanKernel", "AscendSSDChunkStateKernel"]


@functools.lru_cache(maxsize=1)
def _vector_cores():
    """Blocks these vector kernels may occupy: one per vector core."""
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        return max(1, int(getattr(props, "vector_core_num", 0)) or 32)
    except Exception:  # CPU-only import or no torch_npu
        return 32


@functools.lru_cache(maxsize=1)
def _cube_cores():
    """Blocks a contraction may occupy: one per Cube core."""
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        return max(1, int(getattr(props, "cube_core_num", 0)) or 32)
    except Exception:  # CPU-only import or no torch_npu
        return 32


@functools.lru_cache(maxsize=128)
def _contract(
    batch, heads, groups, m, n, k, dtype, out_dtype, grouped_a=False, grouped_b=False, causal=False,
    cores=32,
):
    # A 128-row output tile keeps the Cube fed; two L0A versions of a 128x128 fp16
    # operand exactly fill the 64 KB buffer, so fp32 operands keep the 64-row tile.
    bm = 128 if dtype != "float32" else 64
    bn, bk = 64, 128
    mt, nt = (m + bm - 1) // bm, (n + bn - 1) // bn
    tiles = mt * (mt + 1) // 2 if causal else mt * nt
    blocks = min(cores, batch * tiles)
    abatch = batch // heads * groups if grouped_a else batch
    bbatch = batch // heads * groups if grouped_b else batch

    def triangle_row(index):
        # Build an integer lookup expression: Cube scalar code has no sqrt intrinsic.
        row = T.int32(0)
        for candidate in range(1, mt):
            row = T.if_then_else(index >= candidate * (candidate + 1) // 2, candidate, row)
        return row

    @T.prim_func
    def main(
        A: T.Tensor((abatch, m, k), dtype),
        B: T.Tensor((bbatch, n, k), dtype),
        Y: T.Tensor((batch, m, n), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            a = T.alloc_l1((bm, bk), dtype)
            b = T.alloc_l1((bn, bk), dtype)
            a0 = T.alloc_l0a((bm, bk), dtype)
            b0 = T.alloc_l0b((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({a: 2, b: 2, a0: 2, b0: 2})
            for step in T.serial(T.ceildiv(batch * tiles, blocks)):
                work = step * blocks + bx
                if work < batch * tiles:
                    item = work // tiles
                    ai = (
                        item // heads * groups + item % heads // (heads // groups)
                        if grouped_a
                        else item
                    )
                    bi = (
                        item // heads * groups + item % heads // (heads // groups)
                        if grouped_b
                        else item
                    )
                    if causal:
                        # Enumerate lower-triangle tiles densely so every Cube core works.
                        tile_id = work % tiles
                        tile_row = triangle_row(tile_id)
                        row = tile_row * bm
                        col = (tile_id - tile_row * (tile_row + 1) // 2) * bn
                    else:
                        row, col = work // nt % mt * bm, work % nt * bn
                    mr, nr = T.min(bm, m - row), T.min(bn, n - col)
                    for ki in T.Pipelined(T.ceildiv(k, bk), num_stages=2):
                        kr = T.min(bk, k - ki * bk)
                        T.copy(A[ai, row : row + mr, ki * bk : ki * bk + kr], a[:mr, :kr])
                        T.copy(B[bi, col : col + nr, ki * bk : ki * bk + kr], b[:nr, :kr])
                        T.copy(a[:mr, :kr], a0[:mr, :kr])
                        T.copy(b[:nr, :kr], b0[:nr, :kr])
                        T.gemm(
                            a0[:mr, :kr],
                            b0[:nr, :kr],
                            acc[:mr, :nr],
                            transpose_B=True,
                            clear_accum=ki == 0,
                        )
                    T.copy(acc[:mr, :nr], Y[item, row : row + mr, col : col + nr])

    return tilelang.compile(main, target="ascend", out_idx=[2])


@functools.lru_cache(maxsize=64)
def _intra_combine(batch, chunks, chunk, heads, groups, width, states, dtype, cores):
    """Both chunk contractions and the history add in one kernel.

    ``out = weighted @ x + exp(dA) * (C @ prev)``. Each tile keeps two accumulators
    (intra and history), adds them in UB, and writes the final ``(b, c, t, h, p)``
    layout, so neither intermediate is materialised.
    """
    q, p, n = chunk, width, states
    # `dual_copy` splits the accumulator across the block's two Vector cores, so the
    # row tile is even and divides the chunk: 32 rows per core per pass.
    bm = 64 if q <= 64 else 128
    half = bm // 2
    bn, bk = 64, 128
    mt, nt = q // bm, p // bn
    blocks = min(cores, batch * mt * nt)
    group_head = heads // groups
    items_g = batch // heads * groups

    @T.prim_func
    def main(
        W: T.Tensor((batch, q, q), dtype),
        X: T.Tensor((batch // (chunks * heads), chunks, q, heads, p), dtype),
        Cp: T.Tensor((items_g, q, n), dtype),
        Prev: T.Tensor((batch, p, n), dtype),
        A: T.Tensor((batch // (chunks * heads), heads, chunks, q), "float32"),
        Y: T.Tensor((batch // (chunks * heads), chunks, q, heads, p), "float32"),
    ):
        with T.MixedKernel(blocks) as (bx, sid):
            a = T.alloc_l1((bm, bk), dtype)
            b = T.alloc_l1((bn, bk), dtype)
            a0 = T.alloc_l0a((bm, bk), dtype)
            b0 = T.alloc_l0b((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            acc_h = T.alloc_l0c((bm, bn), "float32")
            ab = T.alloc_shared((half, bn), "float32")
            hb = T.alloc_shared((half, bn), "float32")
            ob = T.alloc_shared((half, bn), "float32")
            at = T.alloc_shared((half,), "float32")
            T.annotate_buffer_versions({a: 2, b: 2, a0: 2, b0: 2})
            for step in T.serial(T.ceildiv(batch * mt * nt, blocks)):
                work = step * blocks + bx
                if work < batch * mt * nt:
                    item = work // (mt * nt)
                    row = work // nt % mt * bm
                    col = work % nt * bn
                    h_idx = item % heads
                    c_idx = item // heads % chunks
                    b_idx = item // (heads * chunks)
                    g_idx = h_idx // group_head
                    gitem = (b_idx * chunks + c_idx) * groups + g_idx
                    # The weight tile is lower triangular: k blocks past this row block
                    # are zero, so they are skipped. The last executed block sets the
                    # unit flag the FIX transfer waits on.
                    last = T.ceildiv(row + bm, bk)
                    for ki in T.Pipelined(T.ceildiv(q, bk), num_stages=2):
                        if ki < last:
                            kr = T.min(bk, q - ki * bk)
                            T.copy(W[item, row : row + bm, ki * bk : ki * bk + kr], a[:, :kr])
                            T.copy(
                                X[b_idx, c_idx, ki * bk : ki * bk + kr, h_idx, col : col + bn],
                                b[:, :kr],
                                transpose=True,
                            )
                            T.copy(a[:, :kr], a0[:, :kr])
                            T.copy(b[:, :kr], b0[:, :kr])
                            T.gemm(
                                a0[:, :kr],
                                b0[:, :kr],
                                acc,
                                transpose_B=True,
                                clear_accum=ki == 0,
                                unit_flag_ctrl=T.Select(ki == last - 1, 3, 2),
                            )
                    # History term: the same tile's C @ prev, K = d_state. Both
                    # accumulators stay live until both FIX transfers have run, so the
                    # compiler cannot overlay them.
                    T.copy(Cp[gitem, row : row + bm, 0:n], a[:, :n])
                    T.copy(Prev[item, col : col + bn, 0:n], b[:, :n])
                    T.copy(a[:, :n], a0[:, :n])
                    T.copy(b[:, :n], b0[:, :n])
                    T.gemm(
                        a0[:, :n],
                        b0[:, :n],
                        acc_h,
                        transpose_B=True,
                        clear_accum=True,
                        unit_flag_ctrl=3,
                    )
                    T.dual_copy(acc_h, hb, unit_flag_ctrl=3)
                    T.dual_copy(acc, ab, unit_flag_ctrl=3)
                    T.copy(A[b_idx, h_idx, c_idx, row + sid * half : row + sid * half + half], at)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for r in T.serial(half):
                            scale = T.simd.vexp(
                                T.simd.vld(at[r], dist="BRC_B32"), full, precision="ftz_false"
                            )
                            hv = T.simd.vmul(T.simd.vld(hb[r, 0]), scale, full)
                            T.simd.vsts(
                                ob[r, 0], T.simd.vadd(T.simd.vld(ab[r, 0]), hv, full), full, extent=64
                            )
                        T.simd.mem_bar("VST_VLD")
                    T.copy(
                        ob,
                        Y[
                            b_idx, c_idx,
                            row + sid * half : row + sid * half + half, h_idx, col : col + bn,
                        ],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[5])


@functools.lru_cache(maxsize=64)
def _causal_mask(batch, chunk, dtype):
    total = batch * chunk * chunk
    # DMA contiguous tiles and mask/cast in UB; scalar GM reads dominated this epilogue.
    tile = min(8192, total)
    blocks = min(64, (total + tile - 1) // tile)

    @T.prim_func
    def main(X: T.Tensor((total,), "float32"), Y: T.Tensor((total,), dtype)):
        with T.Kernel(blocks) as bx:
            raw = T.alloc_shared((tile,), "float32")
            out = T.alloc_shared((tile,), dtype)
            for step in T.serial(T.ceildiv(total, blocks * tile)):
                start = (step * blocks + bx) * tile
                if start < total:
                    count = T.min(tile, total - start)
                    T.copy(X[start : start + count], raw[:count])
                    if chunk % 64 == 0:
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            zero = T.simd.vdup(T.float32(0), "float32")
                            for segment in T.serial(tile // 64):
                                first = start + segment * 64
                                columns = T.simd.vci(T.cast(first % chunk, "int32"), "int32")
                                lower = T.simd.vcmps(
                                    columns, T.cast(first // chunk % chunk, "int32"), full, op="le"
                                )
                                value = T.simd.vsel(T.simd.vld(raw[segment * 64]), zero, lower)
                                if dtype == "float32":
                                    T.simd.vsts(out[segment * 64], value, full)
                                else:
                                    narrowed = T.simd.vcvt(value, dtype, full, sat=False)
                                    T.simd.vsts(out[segment * 64], narrowed, full, dist="PK_B32")
                    else:
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(tile, coalesced_width=T.int32(1)):
                                i = start + j
                                if i < total:
                                    out[j] = T.if_then_else(
                                        i % chunk <= i // chunk % chunk,
                                        T.cast(raw[j], dtype),
                                        T.cast(0, dtype),
                                    )
                    T.copy(out[:count], Y[start : start + count])

    return tilelang.compile(main, target="ascend", out_idx=[1])


@functools.lru_cache(maxsize=64)
def _weighted_state(batch, chunks, chunk, heads, width, dtype, dt_dtype, segmented):
    total = batch * chunks * heads * width * chunk
    tile = 2048
    blocks = min(64, (total + tile - 1) // tile)

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks * chunk, heads, width), dtype),
        Dt: T.Tensor((batch, heads, chunks, chunk), dt_dtype),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Seq: T.Tensor((batch, chunks * chunk), "int32"),
        Y: T.Tensor((total,), dtype),
    ):
        with T.Kernel(blocks) as bx:
            out = T.alloc_shared((tile,), dtype)
            for step in T.serial(T.ceildiv(total, blocks * tile)):
                start = (step * blocks + bx) * tile
                if start < total:
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(tile, coalesced_width=T.int32(1)):
                            i = start + j
                            if i < total:
                                t, p = i % chunk, i // chunk % width
                                h, c = (
                                    i // (chunk * width) % heads,
                                    i // (chunk * width * heads) % chunks,
                                )
                                b = i // (chunk * width * heads * chunks)
                                weight = T.exp(
                                    T.min(A[b, h, c, chunk - 1] - A[b, h, c, t], 0)
                                ) * T.cast(Dt[b, h, c, t], "float32")
                                if segmented:
                                    last = Seq[b, c * chunk + chunk - 1]
                                    weight = T.if_then_else(
                                        last >= 0 and Seq[b, c * chunk + t] == last, weight, 0
                                    )
                                out[j] = T.cast(
                                    weight * T.cast(X[b, c * chunk + t, h, p], "float32"), dtype
                                )
                    count = T.min(tile, total - start)
                    T.copy(out[:count], Y[start : start + count])

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=64)
def _weighted_coupling(batch, chunks, chunk, heads, groups, dtype, grid_):
    """Causal ``cb * exp(dA_t - dA_s) * dt`` in SIMD: one DMA tile per (item, 64 rows).

    The scalar form recomputed every index and every exp per element. Here a tile is
    one contiguous ``(64, chunk)`` slice, the row/column decays are loaded once, and
    the elementwise work is 64-wide vector ops (``vexpdif`` fuses the subtract into
    the exponential).
    """
    q = chunk
    rows = 64
    tiles_per_item = q // rows
    total_rows = batch * chunks * heads * q
    tiles = total_rows // rows
    blocks = min(grid_, tiles)
    qpad = (q + 127) // 128 * 128 if q % 128 == 0 else (q + 63) // 64 * 64
    group_head = heads // groups
    # A 16-bit vector register holds 128 elements; widening splits it into the even and
    # the odd lanes, and `vintlv` puts them back as two contiguous 64-lane halves.
    qstep = 128 if q % 128 == 0 else 64

    @T.prim_func
    def main(
        CB: T.Tensor((batch, chunks, groups, q, q), dtype),
        A: T.Tensor((batch, heads, chunks, q), "float32"),
        Dt: T.Tensor((batch, heads, chunks, q), dtype),
        Y: T.Tensor((total_rows, q), dtype),
    ):
        with T.Kernel(blocks) as bx:
            cb_t = T.alloc_shared((rows, qpad), dtype)
            out_t = T.alloc_shared((rows, qpad), dtype)
            a_row = T.alloc_shared((q,), "float32")
            at_row = T.alloc_shared((rows,), "float32")
            dt_row = T.alloc_shared((q,), dtype)
            dt32 = T.alloc_shared((q,), "float32")
            for step in T.serial(T.ceildiv(tiles, blocks)):
                tile = step * blocks + bx
                if tile < tiles:
                    item = tile // tiles_per_item
                    t0 = tile % tiles_per_item * rows
                    h_idx = item % heads
                    c_idx = item // heads % chunks
                    b_idx = item // (heads * chunks)
                    g_idx = h_idx // group_head
                    T.copy(CB[b_idx, c_idx, g_idx, t0 : t0 + rows, 0:q], cb_t[:, :q])
                    T.copy(A[b_idx, h_idx, c_idx, 0:q], a_row)
                    T.copy(A[b_idx, h_idx, c_idx, t0 : t0 + rows], at_row)
                    T.copy(Dt[b_idx, h_idx, c_idx, 0:q], dt_row)
                    if dtype != "float32":
                        with T.SimtVF(threads=256):
                            for s in T.Parallel(q):
                                dt32[s] = T.cast(dt_row[s], "float32")
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        narrow = T.simd.pset(16)
                        zero = T.simd.vdup(T.float32(0), "float32")
                        for r in T.serial(rows):
                            at = T.simd.vld(at_row[r], dist="BRC_B32")
                            for j in T.serial(q // qstep):
                                base = j * qstep
                                if dtype == "float32":
                                    cbv = T.simd.vld(cb_t[r, base])
                                    s = T.simd.vci(base, "int32")
                                    lower = T.simd.vcmps(
                                        s, T.cast(t0 + r, "int32"), full, op="le"
                                    )
                                    decay = T.simd.vexpdif(
                                        at, T.simd.vld(a_row[base]), full
                                    )
                                    value = T.simd.vmul(
                                        T.simd.vmul(cbv, decay, full),
                                        T.simd.vld(dt32[base]),
                                        full,
                                    )
                                    value = T.simd.vsel(value, zero, lower)
                                    T.simd.vsts(out_t[r, base], value, full, extent=64)
                                else:
                                    px = T.simd.vld(cb_t[r, base])
                                    lo = T.simd.vcvt(px, "float32", narrow, part=0)
                                    hi = T.simd.vcvt(px, "float32", narrow, part=1)
                                    cb0, cb1 = T.simd.vintlv(lo, hi)
                                    s0 = T.simd.vci(base, "int32")
                                    lower0 = T.simd.vcmps(
                                        s0, T.cast(t0 + r, "int32"), full, op="le"
                                    )
                                    decay0 = T.simd.vexpdif(
                                        at, T.simd.vld(a_row[base]), full
                                    )
                                    value0 = T.simd.vmul(
                                        T.simd.vmul(cb0, decay0, full),
                                        T.simd.vld(dt32[base]),
                                        full,
                                    )
                                    value0 = T.simd.vsel(value0, zero, lower0)
                                    T.simd.vsts(
                                        out_t[r, base],
                                        T.simd.vcvt(value0, dtype, narrow, sat=False),
                                        full,
                                        dist="PK_B32",
                                        extent=64,
                                    )
                                    if qstep == 128:
                                        s1 = T.simd.vci(base + 64, "int32")
                                        lower1 = T.simd.vcmps(
                                            s1, T.cast(t0 + r, "int32"), full, op="le"
                                        )
                                        decay1 = T.simd.vexpdif(
                                            at, T.simd.vld(a_row[base + 64]), full
                                        )
                                        value1 = T.simd.vmul(
                                            T.simd.vmul(cb1, decay1, full),
                                            T.simd.vld(dt32[base + 64]),
                                            full,
                                        )
                                        value1 = T.simd.vsel(value1, zero, lower1)
                                        T.simd.vsts(
                                            out_t[r, base + 64],
                                            T.simd.vcvt(value1, dtype, narrow, sat=False),
                                            full,
                                            dist="PK_B32",
                                            extent=64,
                                        )
                        T.simd.mem_bar("VST_VLD")
                    T.copy(out_t[:, :q], Y[tile * rows : tile * rows + rows, 0:q])

    return tilelang.compile(main, target="ascend", out_idx=[3])


@functools.lru_cache(maxsize=64)
def _weighted_coupling_scalar(batch, chunks, chunk, heads, groups, dtype):
    total = batch * chunks * heads * chunk * chunk
    tile = 2048
    blocks = min(64, (total + tile - 1) // tile)

    @T.prim_func
    def main(
        CB: T.Tensor((batch, chunks, groups, chunk, chunk), dtype),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Dt: T.Tensor((batch, heads, chunks, chunk), dtype),
        Y: T.Tensor((total,), dtype),
    ):
        with T.Kernel(blocks) as bx:
            out = T.alloc_shared((tile,), dtype)
            for step in T.serial(T.ceildiv(total, blocks * tile)):
                start = (step * blocks + bx) * tile
                if start < total:
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(tile, coalesced_width=T.int32(1)):
                            i = start + j
                            if i < total:
                                s, t = i % chunk, i // chunk % chunk
                                h, c = (
                                    i // (chunk * chunk) % heads,
                                    i // (chunk * chunk * heads) % chunks,
                                )
                                b = i // (chunk * chunk * heads * chunks)
                                value = T.alloc_local((1,), "float32")
                                value[0] = T.float32(0)
                                if s <= t:
                                    value[0] = (
                                        T.cast(CB[b, c, h // (heads // groups), t, s], "float32")
                                        * T.exp(A[b, h, c, t] - A[b, h, c, s])
                                        * T.cast(Dt[b, h, c, s], "float32")
                                    )
                                out[j] = T.cast(value[0], dtype)
                    count = T.min(tile, total - start)
                    T.copy(out[:count], Y[start : start + count])

    return tilelang.compile(main, target="ascend", out_idx=[3])


@functools.lru_cache(maxsize=64)
def _combine(batch, chunks, chunk, heads, width, grid_):
    """``intra + exp(dA_t) * history`` in SIMD, one ``(heads, width)`` output tile per (b, c, t).

    The output block for a fixed ``(b, c, t)`` is contiguous across all heads, so the
    tile leaves in one DMA. The per-element decay became one ``exp`` per (tile, head).
    """
    q, p = chunk, width
    total_tiles = batch * chunks * q
    blocks = min(grid_, total_tiles)
    pieces = p // 64
    rows = batch * chunks * heads * q
    items = batch * chunks * heads

    @T.prim_func
    def main(
        History: T.Tensor((items, q, p), "float32"),
        Intra: T.Tensor((items, q, p), "float32"),
        A: T.Tensor((batch, heads, chunks, q), "float32"),
        Y: T.Tensor((rows, p), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            hist_t = T.alloc_shared((heads, p), "float32")
            intra_t = T.alloc_shared((heads, p), "float32")
            out_t = T.alloc_shared((heads, p), "float32")
            scale = T.alloc_shared((heads,), "float32")
            for step in T.serial(T.ceildiv(total_tiles, blocks)):
                tile = step * blocks + bx
                if tile < total_tiles:
                    t = tile % q
                    c_idx = tile // q % chunks
                    b_idx = tile // (q * chunks)
                    base = (b_idx * chunks + c_idx) * heads
                    # One strided DMA walks the head axis; per-head copies made the
                    # 256-byte rows the whole cost of this kernel.
                    T.copy(Intra[base : base + heads, t, 0:p], intra_t)
                    T.copy(History[base : base + heads, t, 0:p], hist_t)
                    with T.SimtVF(threads=256):
                        for h in T.Parallel(heads):
                            scale[h] = T.exp(A[b_idx, h, c_idx, t])
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for h in T.serial(heads):
                            for j in T.serial(pieces):
                                hv = T.simd.vmul(
                                    T.simd.vld(hist_t[h, j * 64]),
                                    T.simd.vld(scale[h], dist="BRC_B32"),
                                    full,
                                )
                                iv = T.simd.vld(intra_t[h, j * 64])
                                T.simd.vsts(
                                    out_t[h, j * 64],
                                    T.simd.vadd(iv, hv, full),
                                    full,
                                    extent=64,
                                )
                        T.simd.mem_bar("VST_VLD")
                    T.copy(out_t, Y[tile * heads : tile * heads + heads, 0:p])

    return tilelang.compile(main, target="ascend", out_idx=[3])


@functools.lru_cache(maxsize=64)
def _combine_scalar(batch, chunks, chunk, heads, width):
    total = batch * chunks * chunk * heads * width
    tile = 2048
    blocks = min(64, (total + tile - 1) // tile)

    @T.prim_func
    def main(
        History: T.Tensor((batch, chunks, heads, chunk, width), "float32"),
        Intra: T.Tensor((batch, chunks, heads, chunk, width), "float32"),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Y: T.Tensor((total,), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            out = T.alloc_shared((tile,), "float32")
            for step in T.serial(T.ceildiv(total, blocks * tile)):
                start = (step * blocks + bx) * tile
                if start < total:
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(tile):
                            i = start + j
                            if i < total:
                                p, h, t = (
                                    i % width,
                                    i // width % heads,
                                    i // (width * heads) % chunk,
                                )
                                c, b = (
                                    i // (width * heads * chunk) % chunks,
                                    i // (width * heads * chunk * chunks),
                                )
                                out[j] = (
                                    Intra[b, c, h, t, p]
                                    + T.exp(A[b, h, c, t]) * History[b, c, h, t, p]
                                )
                    count = T.min(tile, total - start)
                    T.copy(out[:count], Y[start : start + count])

    return tilelang.compile(main, target="ascend", out_idx=[3])


class AscendSSDChunkCouplingKernel(Kernel, SSDChunkCouplingFwdInterface):
    """Contract grouped C and B tensors and mask their strictly upper triangle."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self._shape = (
            call.batch,
            call.seq_len // call.chunk_len,
            call.chunk_len,
            call.n_groups,
            call.d_state,
        )
        b, c, q, g, n = self._shape
        dtype = self.dtype_to_str(call.dtype)
        # BF16 output rounding is sensitive to half-way sums; use the FP32 contraction
        # path of the independent reference rather than accumulating BF16 Cube products.
        self._promote = call.dtype == torch.bfloat16
        self._dot = _contract(
            b * c * g, g, g, q, q, n, "float32" if self._promote else dtype, "float32",
            causal=True, cores=_cube_cores(),
        )
        self._mask = _causal_mask(b * c * g, q, dtype)

    def forward(self, C_mat, B_mat):
        b, c, q, g, n = self._shape
        cp = C_mat.view(self._shape).permute(0, 1, 3, 2, 4).contiguous().view(b * c * g, q, n)
        bp = B_mat.view(self._shape).permute(0, 1, 3, 2, 4).contiguous().view(b * c * g, q, n)
        if self._promote:
            cp, bp = cp.float(), bp.float()
        raw = self._dot(cp, bp)
        return self._mask(raw.view(-1)).view(b, c, g, q, q)


class AscendSSDChunkStateKernel(Kernel, SSDChunkStateFwdInterface):
    """Form scaled input tiles and contract the chunk-end states on Cube cores."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self._shape = (
            call.batch,
            call.num_chunks,
            call.chunk_len,
            call.n_heads,
            call.d_head,
            call.n_groups,
            call.d_state,
        )
        b, c, q, h, p, g, n = self._shape
        dtype = self.dtype_to_str(call.dtype)
        self._weight = _weighted_state(
            b, c, q, h, p, dtype, self.dtype_to_str(call.dt_dtype), call.has_seq_idx
        )
        self._dot = _contract(
            b * c * h, h, g, p, n, q, dtype, "float32", grouped_b=True, cores=_cube_cores()
        )

    def forward(self, x, Bmat, dt, dA_cumsum, seq_idx):
        b, c, q, h, p, g, n = self._shape
        weighted = self._weight(x, dt, dA_cumsum, seq_idx).view(b * c * h, p, q)
        bp = Bmat.view(b, c, q, g, n).permute(0, 1, 3, 4, 2).contiguous().view(b * c * g, n, q)
        return self._dot(weighted, bp).view(b, c, h, p, n)


@functools.lru_cache(maxsize=64)
def _direct_scan(batch, chunks, heads, dtype, cores):
    """Produce a 256-token chunk without materializing per-head weights in GM.

    Each mixed block processes one head at a time. Two vector lanes pack
    exp(A) * C and the lower-triangular CB * exp(A_t-A_s) * dt panels into
    L1. The Cube accumulates both contributions into the same FP32 tile.
    X is staged once per head. The final FIX transfer uses the output stride.
    """
    bc = batch * chunks
    items = bc * heads
    # Small outputs benefit from L2 allocation. Stream writes for outputs
    # of at least 256 MiB to avoid evicting the shared C and CB panels.
    store_policy = "NOTALLOC_KEEP" if items * 256 * 64 * 4 >= 256 * 1024**2 else "NORMAL_FV"
    blocks = min(cores, items)

    @T.prim_func
    def scan(
        X: T.Tensor((bc, 256, heads, 64), dtype),
        CB: T.Tensor((bc, 256, 256), dtype),
        A: T.Tensor((batch, heads, chunks, 256), "float32"),
        C: T.Tensor((bc, 256, 128), dtype),
        Prev: T.Tensor((items, 64, 128), "float32"),
        Dt: T.Tensor((batch, heads, chunks, 256), dtype),
        Y: T.Tensor((bc, 256, heads, 64), "float32"),
    ):
        with T.MixedKernel(blocks) as (bx, sid):
            ca = T.alloc_l1((128, 128), dtype)
            wt = T.alloc_l1((128, 128), dtype)
            pr = T.alloc_l1((64, 128), dtype)
            xt = T.alloc_l1((256, 64), dtype)
            a0 = T.alloc_l0a((128, 128), dtype)
            b0 = T.alloc_l0b((64, 128), dtype)
            acc = T.alloc_l0c((128, 64), "float32")
            av = T.alloc_shared((256,), "float32")
            scales = T.alloc_shared((256,), "float32")
            dt = T.alloc_shared((256,), dtype)
            ps = T.alloc_shared((32, 128), "float32")
            pv = T.alloc_shared((32, 128), dtype)
            cb = T.alloc_shared((64, 128), dtype)
            w = T.alloc_shared((64, 128), dtype)
            cin = T.alloc_shared((64, 128), dtype)
            T.annotate_buffer_versions(
                {
                    ca: 2,
                    wt: 2,
                    pr: 2,
                    xt: 2,
                    a0: 2,
                    b0: 2,
                    av: 2,
                    scales: 2,
                    dt: 2,
                    ps: 2,
                    pv: 2,
                    cb: 2,
                    w: 2,
                    cin: 2,
                }
            )
            for step in T.Pipelined(T.ceildiv(items, blocks), num_stages=2):
                item = step * blocks + bx
                if item < items:
                    ch = item // heads
                    h = item % heads
                    b = ch // chunks
                    c = ch % chunks
                    T.copy(X[ch, :, h, :], xt)
                    T.copy(A[b, h, c, :], av)
                    T.copy(Dt[b, h, c, :], dt)
                    T.copy(Prev[item, sid * 32 : sid * 32 + 32, :], ps)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        narrow = T.simd.pset(16)
                        for j in T.unroll(4):
                            exp_a = T.simd.vexp(T.simd.vld(av[j * 64]), mask, precision="ftz_false")
                            T.simd.vsts(scales[j * 64], exp_a, mask, extent=64)
                        for r in T.serial(32):
                            for j in T.unroll(2):
                                raw = T.simd.vld(ps[r, j * 64])
                                packed = T.simd.vcvt(raw, dtype, narrow, sat=False)
                                T.simd.vsts(pv[r, j * 64], packed, mask, dist="PK_B32", extent=64)
                        T.simd.mem_bar("VST_VLD")
                    # Each AIV owns half of the 64 state rows. Combine both halves in L1.
                    T.dual_copy(pv, pr)
                    for m in T.unroll(2):
                        T.copy(C[ch, m * 128 + sid * 64 : m * 128 + sid * 64 + 64, :], cin)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            narrow_mask = T.simd.pset(16)
                            for r in T.serial(64):
                                scale = T.simd.vld(scales[m * 128 + sid * 64 + r], dist="BRC_B32")
                                for j in T.unroll(2):
                                    v = T.simd.vcvt(
                                        T.simd.vld(cin[r, j * 64], dist="UNPK_B16"),
                                        "float32",
                                        full,
                                        part=0,
                                    )
                                    prod = T.simd.vmul(v, scale, full)
                                    T.simd.vsts(
                                        w[r, j * 64],
                                        T.simd.vcvt(prod, dtype, narrow_mask, sat=False),
                                        full,
                                        dist="PK_B32",
                                        extent=64,
                                    )
                            T.simd.mem_bar("VST_VLD")
                        T.dual_copy(w, ca)
                        T.copy(ca, a0)
                        T.copy(pr, b0)
                        T.gemm(a0, b0, acc, transpose_B=True, clear_accum=True, unit_flag_ctrl=2)
                        # Skip panels entirely above the diagonal. For diagonal panels,
                        # masked multiplication zeroes the noncausal lanes before the cast.
                        for k in T.unroll(m + 1):
                            T.copy(
                                CB[
                                    ch,
                                    m * 128 + sid * 64 : m * 128 + sid * 64 + 64,
                                    k * 128 : k * 128 + 128,
                                ],
                                cb,
                            )
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                narrow_mask = T.simd.pset(16)
                                for j in T.unroll(2):
                                    col = k * 128 + j * 64
                                    idx = T.simd.vci(col, "int32")
                                    decay_s = T.simd.vld(av[col])
                                    step_s = T.simd.vcvt(
                                        T.simd.vld(dt[col], dist="UNPK_B16"),
                                        "float32",
                                        full,
                                        part=0,
                                    )
                                    for r in T.serial(64):
                                        row = m * 128 + sid * 64 + r
                                        decay_r = T.simd.vld(av[row], dist="BRC_B32")
                                        coeff = T.simd.vcvt(
                                            T.simd.vld(cb[r, j * 64], dist="UNPK_B16"),
                                            "float32",
                                            full,
                                            part=0,
                                        )
                                        value = T.simd.vmul(
                                            coeff, T.simd.vexpdif(decay_r, decay_s, full), full
                                        )
                                        keep = T.simd.vcmps(
                                            idx, T.cast(row, "int32"), full, op="le"
                                        )
                                        masked = T.simd.vmul(value, step_s, keep)
                                        T.simd.vsts(
                                            w[r, j * 64],
                                            T.simd.vcvt(masked, dtype, narrow_mask, sat=False),
                                            full,
                                            dist="PK_B32",
                                            extent=64,
                                        )
                                T.simd.mem_bar("VST_VLD")
                            T.dual_copy(w, wt)
                            T.copy(wt, a0)
                            T.copy(xt[k * 128 : k * 128 + 128, :], b0, transpose=True)
                            T.gemm(
                                a0,
                                b0,
                                acc,
                                transpose_B=True,
                                clear_accum=False,
                                unit_flag_ctrl=T.Select(k == m, 3, 2),
                            )
                        # Stream final rows directly from L0C, preserving the head stride.
                        T.copy(
                            acc,
                            Y[ch, m * 128 : m * 128 + 128, h, :],
                            l2_cache_ctrl=store_policy,
                            unit_flag_ctrl=3,
                        )

    return tilelang.compile(scan, target="ascend", out_idx=[6])


class AscendSSDChunkScanKernel(Kernel, SSDChunkScanFwdInterface):
    """Combine history and causal intra-chunk contractions."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self._shape = (
            call.batch,
            call.num_chunks,
            call.chunk_len,
            call.n_heads,
            call.d_head,
            call.n_groups,
            call.d_state,
        )
        b, c, q, h, p, g, n = self._shape
        self._dtype = call.dtype
        dtype = self.dtype_to_str(call.dtype)
        self._direct = None
        if (q, p, n, g) == (256, 64, 128, 1) and dtype in ("float16", "bfloat16"):
            self._direct = _direct_scan(b, c, h, dtype, _cube_cores())
            return
        grid = _vector_cores()
        # Both elementwise passes have a vector path for the 64-multiple tiles every
        # supported chunk uses; odd shapes keep the scalar reference.
        if q % 64 == 0:
            self._weight = _weighted_coupling(b, c, q, h, g, dtype, grid)
        else:
            self._weight = _weighted_coupling_scalar(b, c, q, h, g, dtype)
        self._history = _contract(
            b * c * h, h, g, q, p, n, dtype, "float32", grouped_a=True, cores=_cube_cores()
        )
        self._combine_flat = p % 64 == 0
        fused_bm = 64 if q <= 64 else 128
        self._fused = self._combine_flat and q % fused_bm == 0
        if self._fused:
            self._intra_combine = _intra_combine(
                b * c * h, c, q, h, g, p, n, dtype, _cube_cores()
            )
        else:
            self._intra = _contract(
                b * c * h, h, g, q, p, q, dtype, "float32", cores=_cube_cores()
            )
            if self._combine_flat:
                self._combine = _combine(b, c, q, h, p, grid)
            else:
                self._combine = _combine_scalar(b, c, q, h, p)

    def forward(self, x, cb, dA_cumsum, C, prev_states, dt):
        b, c, q, h, p, g, n = self._shape
        if self._direct is not None:
            return self._direct(
                x.view(b * c, q, h, p),
                cb.view(b * c, q, q),
                dA_cumsum,
                C.view(b * c, q, n),
                prev_states.view(b * c * h, p, n),
                dt,
            ).view(b, c * q, h, p)
        weighted = self._weight(cb, dA_cumsum, dt).view(b * c * h, q, q)
        cp = C.view(b, c, q, g, n).permute(0, 1, 3, 2, 4).contiguous().view(b * c * g, q, n)
        prev16 = prev_states.to(self._dtype)
        if self._fused:
            # The fused kernel reads x through its stride, so the (q, h) transpose never
            # becomes a separate tensor, and it contracts history itself.
            return self._intra_combine(
                weighted,
                x.view(b, c, q, h, p),
                cp,
                prev16.view(b * c * h, p, n),
                dA_cumsum,
            ).view(b, c * q, h, p)
        history = self._history(cp, prev16.view(b * c * h, p, n)).view(b, c, h, q, p)
        xp = x.view(b, c, q, h, p).permute(0, 1, 3, 4, 2).contiguous().view(b * c * h, p, q)
        intra = self._intra(weighted, xp).view(b, c, h, q, p)
        if self._combine_flat:
            return self._combine(
                history.view(b * c * h, q, p), intra.view(b * c * h, q, p), dA_cumsum
            ).view(b, c * q, h, p)
        return self._combine(history, intra, dA_cumsum).view(b, c * q, h, p)


register_kernel_type("SSDChunkScanFwdOp", "ascend", AscendSSDChunkScanKernel)
