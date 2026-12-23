"""Ascend FP32 tree amax with bounded row tiles and split-axis partials."""

import functools
import math
from typing import ClassVar

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.reduction._primitives import restore_reduced, rows_for_axes
from tileops.kernels.reduction.call_spec import ReduceFwdInterface

try:
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.carver.arch.driver import get_num_vector_cores
except ImportError:
    T = None

if T is not None:

    def ordered_key(value):
        value = T.cast(value, "float32")
        bits = T.reinterpret(value, "int32")
        # Signed integer ordering matches numerical float ordering. Canonical
        # NaN sorts above positive infinity, so one max also propagates NaN.
        return T.if_then_else(
            T.isnan(value),
            T.int32(2147483647),
            T.if_then_else(bits < 0, bits ^ T.int32(2147483647), bits),
        )

    def ordered_value(key):
        bits = T.if_then_else(key < 0, key ^ T.int32(2147483647), key)
        return T.reinterpret(bits, "float32")

    @T.macro
    def _long_max(x, y, width: int, dtype: str, out_dtype: str, yoff: int):
        with T.SimdVF():
            mask = T.simd.pset(16)
            bits_nf = -1024 if dtype == "float16" else -128
            ninf = T.reinterpret(T.simd.vdup(T.int16(bits_nf), "int16"), dtype + "x128")
            a = T.simd.alloc_local(1, dtype)
            b = T.simd.alloc_local(1, dtype)
            a[0] = ninf
            b[0] = ninf
            for i in range(width // 256):
                a[0] = T.simd.vmax(a[0], T.simd.vld(x[0, i * 256]), mask)
                b[0] = T.simd.vmax(b[0], T.simd.vld(x[0, i * 256 + 128]), mask)
            folded = T.simd.vmax(a[0], b[0], mask)
            signless = T.simd.vdup(T.int16(32767), "int16")
            infinity = T.int16(31744 if dtype == "float16" else 32640)
            bits = T.reinterpret(folded, "int16x128")
            neg = T.simd.vxor(bits, signless, mask)
            key = T.simd.vsel(neg, bits, T.simd.vcmps(bits, T.int16(0), mask, op="lt"))
            ab = T.simd.vand(bits, signless, mask)
            keyn = T.simd.vsel(signless, key, T.simd.vcmps(ab, infinity, mask, op="gt"))
            total = T.simd.vcmax(keyn, mask)
            flipped = T.simd.vxor(total, signless, mask)
            decoded = T.simd.vsel(
                flipped, total, T.simd.vcmps(total, T.int16(0), mask, op="lt")
            )
            value = T.reinterpret(decoded, dtype + "x128")
            if out_dtype == dtype:
                one = T.simd.pset(16, "PAT_VL1")
                T.simd.vsts(y[yoff, 0], value, one, extent=1)
            else:
                v32 = T.simd.vcvt(value, "float32", part=0)
                if out_dtype == "float32":
                    one32 = T.simd.pset(32, "PAT_VL1")
                    T.simd.vsts(y[yoff, 0], v32, one32, extent=1)
                else:
                    one = T.simd.pset(16, "PAT_VL1")
                    narrowed = T.simd.vcvt(v32, out_dtype)
                    T.simd.vsts(y[yoff, 0], narrowed, one, extent=1)

    @T.macro
    def _row_max(x, y, width: int, rows: int, dtype: str, out_dtype: str, yoff: int):
        with T.SimdVF():
            if dtype == "float32":
                mask32 = T.simd.pset(32)
                ninf32 = T.reinterpret(T.simd.vdup(T.int32(-8388608), "int32"), "float32x64")
                for r in range(rows):
                    a = T.simd.alloc_local(1, "float32")
                    b = T.simd.alloc_local(1, "float32")
                    c = T.simd.alloc_local(1, "float32")
                    d = T.simd.alloc_local(1, "float32")
                    a[0] = ninf32
                    b[0] = ninf32
                    c[0] = ninf32
                    d[0] = ninf32
                    for i in range(width // 256):
                        a[0] = T.simd.vmax(a[0], T.simd.vld(x[r, i * 256]), mask32)
                        b[0] = T.simd.vmax(b[0], T.simd.vld(x[r, i * 256 + 64]), mask32)
                        c[0] = T.simd.vmax(c[0], T.simd.vld(x[r, i * 256 + 128]), mask32)
                        d[0] = T.simd.vmax(d[0], T.simd.vld(x[r, i * 256 + 192]), mask32)
                    folded = T.simd.vmax(
                        T.simd.vmax(a[0], b[0], mask32),
                        T.simd.vmax(c[0], d[0], mask32),
                        mask32,
                    )
                    signless = T.simd.vdup(T.int32(2147483647), "int32")
                    bits = T.reinterpret(folded, "int32x64")
                    neg = T.simd.vxor(bits, signless, mask32)
                    key = T.simd.vsel(
                        neg, bits, T.simd.vcmps(bits, T.int32(0), mask32, op="lt")
                    )
                    ab = T.simd.vand(bits, signless, mask32)
                    keyn = T.simd.vsel(
                        signless, key, T.simd.vcmps(ab, T.int32(2139095040), mask32, op="gt")
                    )
                    total = T.simd.vcmax(keyn, mask32)
                    flipped = T.simd.vxor(total, signless, mask32)
                    decoded = T.simd.vsel(
                        flipped, total, T.simd.vcmps(total, T.int32(0), mask32, op="lt")
                    )
                    value = T.reinterpret(decoded, "float32x64")
                    if out_dtype == "float32":
                        one = T.simd.pset(32, "PAT_VL1")
                        T.simd.vsts(y[yoff + r, 0], value, one, extent=1)
                    else:
                        one = T.simd.pset(16, "PAT_VL1")
                        narrowed = T.simd.vcvt(value, out_dtype)
                        T.simd.vsts(y[yoff + r, 0], narrowed, one, extent=1)
            else:
                mask = T.simd.pset(16)
                bits_nf = -1024 if dtype == "float16" else -128
                ninf = T.reinterpret(T.simd.vdup(T.int16(bits_nf), "int16"), dtype + "x128")
                for r in range(rows):
                    a = T.simd.alloc_local(1, dtype)
                    b = T.simd.alloc_local(1, dtype)
                    a[0] = ninf
                    b[0] = ninf
                    for i in range(width // 256):
                        a[0] = T.simd.vmax(a[0], T.simd.vld(x[r, i * 256]), mask)
                        b[0] = T.simd.vmax(b[0], T.simd.vld(x[r, i * 256 + 128]), mask)
                    folded = T.simd.vmax(a[0], b[0], mask)
                    signless = T.simd.vdup(T.int16(32767), "int16")
                    infinity = T.int16(31744 if dtype == "float16" else 32640)
                    bits = T.reinterpret(folded, "int16x128")
                    neg = T.simd.vxor(bits, signless, mask)
                    key = T.simd.vsel(
                        neg, bits, T.simd.vcmps(bits, T.int16(0), mask, op="lt")
                    )
                    ab = T.simd.vand(bits, signless, mask)
                    keyn = T.simd.vsel(
                        signless, key, T.simd.vcmps(ab, infinity, mask, op="gt")
                    )
                    total = T.simd.vcmax(keyn, mask)
                    flipped = T.simd.vxor(total, signless, mask)
                    decoded = T.simd.vsel(
                        flipped, total, T.simd.vcmps(total, T.int16(0), mask, op="lt")
                    )
                    value = T.reinterpret(decoded, dtype + "x128")
                    if out_dtype == dtype:
                        one = T.simd.pset(16, "PAT_VL1")
                        T.simd.vsts(y[yoff + r, 0], value, one, extent=1)
                    else:
                        v32 = T.simd.vcvt(value, "float32", part=0)
                        if out_dtype == "float32":
                            one32 = T.simd.pset(32, "PAT_VL1")
                            T.simd.vsts(y[yoff + r, 0], v32, one32, extent=1)
                        else:
                            one = T.simd.pset(16, "PAT_VL1")
                            narrowed = T.simd.vcvt(v32, out_dtype)
                            T.simd.vsts(y[yoff + r, 0], narrowed, one, extent=1)

    @T.macro
    def _row_max_narrow(x, y, width: int, rows: int, dtype: str, yoff: int):
        with T.SimdVF():
            mask = T.simd.pset(16)
            bits_nf = -1024 if dtype == "float16" else -128
            ninf = T.reinterpret(T.simd.vdup(T.int16(bits_nf), "int16"), dtype + "x128")
            for r in range(rows):
                a = T.simd.alloc_local(1, dtype)
                b = T.simd.alloc_local(1, dtype)
                a[0] = ninf
                b[0] = ninf
                for i in range(width // 256):
                    a[0] = T.simd.vmax(a[0], T.simd.vld(x[r, i * 256]), mask)
                    b[0] = T.simd.vmax(b[0], T.simd.vld(x[r, i * 256 + 128]), mask)
                folded = T.simd.vmax(a[0], b[0], mask)
                signless = T.simd.vdup(T.int16(32767), "int16")
                infinity = T.int16(31744 if dtype == "float16" else 32640)
                bits = T.reinterpret(folded, "int16x128")
                neg = T.simd.vxor(bits, signless, mask)
                key = T.simd.vsel(neg, bits, T.simd.vcmps(bits, T.int16(0), mask, op="lt"))
                ab = T.simd.vand(bits, signless, mask)
                keyn = T.simd.vsel(signless, key, T.simd.vcmps(ab, infinity, mask, op="gt"))
                total = T.simd.vcmax(keyn, mask)
                flipped = T.simd.vxor(total, signless, mask)
                decoded = T.simd.vsel(
                    flipped, total, T.simd.vcmps(total, T.int16(0), mask, op="lt")
                )
                value = T.reinterpret(decoded, dtype + "x128")
                one = T.simd.pset(16, "PAT_VL1")
                T.simd.vsts(y[yoff + r, 0], value, one, extent=1)

    @functools.lru_cache(maxsize=256)
    def build(m, n, dtype, out_dtype):
        width = max(32, min(16384 if dtype == "float32" else 32768, tilelang.next_power_of_2(n)))
        chunks = (n + width - 1) // width
        pitch = min(width, (n + 15) // 16 * 16)
        rows = min(4, m)
        while rows > 1 and 2 * rows * pitch * (4 if dtype == "float32" else 2) > 192 * 1024:
            rows //= 2
        # Deeper pipelining measured faster when a third 2-buffer version still fits UB.
        stages = (
            3
            if chunks == 1 and 3 * rows * pitch * (4 if dtype == "float32" else 2) <= 192 * 1024
            else 2
        )
        native = rows == 1 and n == width and width >= 16384 and dtype != "float32"
        native_rows = n % 256 == 0 and n <= width
        groups = (m + rows - 1) // rows
        # One block per vector core: a wider grid runs a second wave. Hidden-state
        # sweep (36..56, interleaved re-runs) measured 52 blocks fastest: fp16
        # 11.78-11.86 us vs 56-block 11.90-12.00 us (bf16 11.79 vs 11.89); 50/54
        # blocks were slower (12.03-12.05 us) and mlp is flat (56.85 vs 56.75 us).
        blocks = min(get_num_vector_cores(), 52, groups * chunks)

        # Balanced per-block row ranges: a persistent linear mapping over 4-row groups
        # gives ceil(groups/blocks)*rows rows per slowest block (e.g. 10*4=40 rows for
        # m=2048/blocks=56), while every block can be given floor/ceil(m/blocks) rows
        # (36/37 rows here) with the final step carrying only the remaining 1-3 rows.
        max_block_rows = (m + blocks - 1) // blocks
        steps = (
            (max_block_rows + rows - 1) // rows
            if chunks == 1
            else (groups * chunks + blocks - 1) // blocks
        )

        @T.prim_func
        def main(X: T.Tensor((m, n), dtype), Y: T.Tensor((m, chunks), out_dtype)):
            with T.Kernel(blocks) as bx:
                x = T.alloc_shared((rows, pitch), dtype)
                if chunks == 1:
                    # Accumulate this block's outputs in UB and write them once at the end:
                    # per-step 2-8 byte stores from 56 blocks land in the same cache line and
                    # serialize coherence traffic (measured ~4 us on same-line 2-byte stores).
                    yacc = T.alloc_shared((steps * rows, 16), out_dtype)
                    T.annotate_buffer_versions({x: stages})
                    row_start = bx * m // blocks
                    row_end = (bx + 1) * m // blocks
                    for step in T.Pipelined(steps, num_stages=stages):
                        row = row_start + step * rows
                        if row < row_end:
                            valid_rows = T.min(rows, row_end - row)
                            valid_cols = T.min(width, n)
                            T.copy(
                                X[row : row + valid_rows, 0:valid_cols],
                                x[:valid_rows, :valid_cols],
                            )
                            if native_rows:
                                if dtype != "float32" and dtype == out_dtype:
                                    _row_max_narrow(x, yacc, n, rows, dtype, step * rows)
                                else:
                                    _row_max(x, yacc, n, rows, dtype, out_dtype, step * rows)
                            elif native:
                                _long_max(x, yacc, width, dtype, out_dtype, step * rows)
                            else:
                                with T.SimtVF(threads=min(256, width)):
                                    acc = T.alloc_reducer((rows,), "int32", op="max")
                                    T.reducer_init(acc)
                                    for r, i in T.Parallel(rows, width, coalesced_width=T.int32(1)):
                                        if r < valid_rows and i < valid_cols:
                                            T.reducer_update(acc[r], ordered_key(x[r, i]))
                                    result = T.alloc_fragment((rows,), "int32")
                                    T.finalize_reducer(acc, result)
                                    for r in T.Parallel(rows):
                                        yacc[step * rows + r, 0] = ordered_value(result[r])
                    count = row_end - row_start
                    if count > 0:
                        T.copy(
                            yacc[0:count, 0:1],
                            Y[row_start:row_end, 0:1],
                            l2_cache_ctrl=0,
                        )
                else:
                    y = T.alloc_shared((rows, 16), out_dtype)
                    T.annotate_buffer_versions({x: 2, y: 2})
                    for step in T.Pipelined(steps, num_stages=2):
                        work = step * blocks + bx
                        if work < groups * chunks:
                            row = (work // chunks) * rows
                            chunk = work % chunks
                            valid_rows = T.min(rows, m - row)
                            valid_cols = T.min(width, n - chunk * width)
                            T.copy(
                                X[row : row + valid_rows, chunk * width : chunk * width + valid_cols],
                                x[:valid_rows, :valid_cols],
                            )
                            if native_rows:
                                if dtype != "float32" and dtype == out_dtype:
                                    _row_max_narrow(x, y, n, rows, dtype, 0)
                                else:
                                    _row_max(x, y, n, rows, dtype, out_dtype, 0)
                            elif native:
                                _long_max(x, y, width, dtype, out_dtype, 0)
                            else:
                                with T.SimtVF(threads=min(256, width)):
                                    acc = T.alloc_reducer((rows,), "int32", op="max")
                                    T.reducer_init(acc)
                                    for r, i in T.Parallel(rows, width, coalesced_width=T.int32(1)):
                                        if r < valid_rows and i < valid_cols:
                                            T.reducer_update(acc[r], ordered_key(x[r, i]))
                                    result = T.alloc_fragment((rows,), "int32")
                                    T.finalize_reducer(acc, result)
                                    for r in T.Parallel(rows):
                                        y[r, 0] = ordered_value(result[r])
                            T.copy(
                                y[:valid_rows, :1],
                                Y[row : row + valid_rows, chunk : chunk + 1],
                                l2_cache_ctrl=0,
                            )

        return tilelang.compile(main, target="ascend", out_idx=[1]), chunks

    @functools.lru_cache(maxsize=256)
    def build_leading(m, n, dtype, out_dtype):
        cols, tile_r = 64, 128
        blocks = min(get_num_vector_cores(), (m + cols - 1) // cols)
        groups = (m + cols - 1) // cols

        @T.prim_func
        def main(X: T.Tensor((n, m), dtype), Y: T.Tensor((m,), out_dtype)):
            with T.Kernel(blocks) as bx:
                x = T.alloc_shared((tile_r, cols), dtype)
                acc = T.alloc_shared((cols,), "float32")
                y = T.alloc_shared((cols,), out_dtype)
                T.annotate_buffer_versions({x: 2})
                for group in T.serial((groups + blocks - 1) // blocks):
                    col = (group * blocks + bx) * cols
                    if col < m:
                        valid_cols = T.min(cols, m - col)
                        T.fill(acc, T.float32(float("-inf")))
                        for step in T.Pipelined((n + tile_r - 1) // tile_r, num_stages=2):
                            begin = step * tile_r
                            valid_rows = T.min(tile_r, n - begin)
                            T.copy(
                                X[begin : begin + valid_rows, col : col + valid_cols],
                                x[:valid_rows, :valid_cols],
                            )
                            with T.SimtVF(threads=256):
                                total = T.alloc_reducer((cols,), "int32", op="max")
                                T.reducer_init(total)
                                for r, c in T.Parallel(tile_r, cols, coalesced_width=T.int32(1)):
                                    if r < valid_rows and c < valid_cols:
                                        T.reducer_update(total[c], ordered_key(x[r, c]))
                                reduced = T.alloc_fragment((cols,), "int32")
                                T.finalize_reducer(total, reduced)
                                for c in T.Parallel(cols):
                                    acc[c] = T.if_then_else(
                                        T.isnan(acc[c]) or T.isnan(ordered_value(reduced[c])),
                                        T.float32(float("nan")),
                                        T.max(acc[c], ordered_value(reduced[c])),
                                    )
                        with T.SimtVF(threads=64):
                            for c in T.Parallel(cols):
                                y[c] = acc[c]
                        T.copy(y[:valid_cols], Y[col : col + valid_cols], l2_cache_ctrl=0)

        return tilelang.compile(main, target="ascend", out_idx=[1])

    @functools.lru_cache(maxsize=256)
    def build_edge(outer, m, inner, dtype, out_dtype):
        width = max(
            32, min(16384 if dtype == "float32" else 32768, tilelang.next_power_of_2(inner))
        )
        chunks = (inner + width - 1) // width
        rows = min(2, m) if width <= 8192 else 1
        groups = (m + rows - 1) // rows
        blocks = min(get_num_vector_cores(), groups)

        @T.prim_func
        def main(X: T.Tensor((outer, m, inner), dtype), Y: T.Tensor((m,), out_dtype)):
            with T.Kernel(blocks) as bx:
                x = T.alloc_shared((rows, width), dtype)
                acc = T.alloc_shared((32,), "float32")
                y = T.alloc_shared((32,), out_dtype)
                T.annotate_buffer_versions({x: 2})
                for group in T.serial((groups + blocks - 1) // blocks):
                    row = (group * blocks + bx) * rows
                    if row < m:
                        valid_rows = T.min(rows, m - row)
                        T.fill(acc, T.float32(float("-inf")))
                        for step in T.Pipelined(outer * chunks, num_stages=2):
                            a = step // chunks
                            begin = (step % chunks) * width
                            valid_cols = T.min(width, inner - begin)
                            T.copy(
                                X[a, row : row + valid_rows, begin : begin + valid_cols],
                                x[:valid_rows, :valid_cols],
                            )
                            with T.SimtVF(threads=min(256, width)):
                                total = T.alloc_reducer((rows,), "int32", op="max")
                                T.reducer_init(total)
                                for r, c in T.Parallel(rows, width, coalesced_width=T.int32(1)):
                                    if r < valid_rows and c < valid_cols:
                                        T.reducer_update(total[r], ordered_key(x[r, c]))
                                reduced = T.alloc_fragment((rows,), "int32")
                                T.finalize_reducer(total, reduced)
                                for r in T.Parallel(rows):
                                    acc[r] = T.if_then_else(
                                        T.isnan(acc[r]) or T.isnan(ordered_value(reduced[r])),
                                        T.float32(float("nan")),
                                        T.max(acc[r], ordered_value(reduced[r])),
                                    )
                        with T.SimtVF(threads=32):
                            for r in T.Parallel(rows):
                                y[r] = acc[r]
                        T.copy(y[:valid_rows], Y[row : row + valid_rows], l2_cache_ctrl=0)

        return tilelang.compile(main, target="ascend", out_idx=[1])

    @T.macro
    def _edge_max_narrow(x, y, outer: int, inner: int, dtype: str, yoff: int):
        with T.SimdVF():
            mask = T.simd.pset(16)
            bits_nf = -1024 if dtype == "float16" else -128
            ninf = T.reinterpret(T.simd.vdup(T.int16(bits_nf), "int16"), dtype + "x128")
            a = T.simd.alloc_local(1, dtype)
            b = T.simd.alloc_local(1, dtype)
            a[0] = ninf
            b[0] = ninf
            for o in range(outer):
                for i in range(inner // 256):
                    a[0] = T.simd.vmax(a[0], T.simd.vld(x[o, i * 256]), mask)
                    b[0] = T.simd.vmax(b[0], T.simd.vld(x[o, i * 256 + 128]), mask)
            folded = T.simd.vmax(a[0], b[0], mask)
            signless = T.simd.vdup(T.int16(32767), "int16")
            infinity = T.int16(31744 if dtype == "float16" else 32640)
            bits = T.reinterpret(folded, "int16x128")
            neg = T.simd.vxor(bits, signless, mask)
            key = T.simd.vsel(neg, bits, T.simd.vcmps(bits, T.int16(0), mask, op="lt"))
            ab = T.simd.vand(bits, signless, mask)
            keyn = T.simd.vsel(signless, key, T.simd.vcmps(ab, infinity, mask, op="gt"))
            total = T.simd.vcmax(keyn, mask)
            flipped = T.simd.vxor(total, signless, mask)
            decoded = T.simd.vsel(
                flipped, total, T.simd.vcmps(total, T.int16(0), mask, op="lt")
            )
            value = T.reinterpret(decoded, dtype + "x128")
            one = T.simd.pset(16, "PAT_VL1")
            T.simd.vsts(y[yoff, 0], value, one, extent=1)

    PAD = 32  # 64-byte stride for 16-bit outputs (measured faster than 32 B: 1.99 vs 2.28 us floor)

    @T.macro
    def _acc_init_narrow(acc, rows: int, dtype: str):
        with T.SimdVF():
            mask = T.simd.pset(16)
            bits_nf = -1024 if dtype == "float16" else -128
            neg = T.reinterpret(T.simd.vdup(T.int16(bits_nf), "int16"), dtype + "x128")
            for r in range(rows):
                T.simd.vsts(acc[r, 0], neg, mask)

    @T.macro
    def _slice_acc_narrow(x, xr, acc, ar, width: int, dtype: str):
        # Fold one width-element slice x[xr, :] into the 128-lane float accumulator acc[ar, :].
        with T.SimdVF():
            mask = T.simd.pset(16)
            bits_nf = -1024 if dtype == "float16" else -128
            a = T.simd.alloc_local(1, dtype)
            b = T.simd.alloc_local(1, dtype)
            a[0] = T.simd.vld(acc[ar, 0])
            b[0] = T.reinterpret(T.simd.vdup(T.int16(bits_nf), "int16"), dtype + "x128")
            for i in range(width // 256):
                a[0] = T.simd.vmax(a[0], T.simd.vld(x[xr, i * 256]), mask)
                b[0] = T.simd.vmax(b[0], T.simd.vld(x[xr, i * 256 + 128]), mask)
            T.simd.vsts(acc[ar, 0], T.simd.vmax(a[0], b[0], mask), mask)

    @T.macro
    def _acc_final_narrow(acc, y, rows: int, dtype: str, yoff: int):
        with T.SimdVF():
            mask = T.simd.pset(16)
            signless = T.simd.vdup(T.int16(32767), "int16")
            infinity = T.int16(31744 if dtype == "float16" else 32640)
            one = T.simd.pset(16, "PAT_VL1")
            for r in range(rows):
                folded = T.simd.vld(acc[r, 0])
                bits = T.reinterpret(folded, "int16x128")
                neg = T.simd.vxor(bits, signless, mask)
                key = T.simd.vsel(neg, bits, T.simd.vcmps(bits, T.int16(0), mask, op="lt"))
                ab = T.simd.vand(bits, signless, mask)
                keyn = T.simd.vsel(signless, key, T.simd.vcmps(ab, infinity, mask, op="gt"))
                total = T.simd.vcmax(keyn, mask)
                flipped = T.simd.vxor(total, signless, mask)
                decoded = T.simd.vsel(
                    flipped, total, T.simd.vcmps(total, T.int16(0), mask, op="lt")
                )
                value = T.reinterpret(decoded, dtype + "x128")
                T.simd.vsts(y[yoff + r, 0], value, one, extent=1)

    def _pick_divisor(m: int, cap: int) -> int | None:
        """Largest divisor of m <= cap (at least 16 blocks) for zero-tail row split."""
        for b in range(cap, 15, -1):
            if m % b == 0:
                return b
        return None

    @T.macro
    def _slot3_acc_narrow(x, o, acc, rows: int, width: int, dtype: str):
        # Fold x[o, r, :] for all rows into the per-row 128-lane float accumulators.
        with T.SimdVF():
            mask = T.simd.pset(16)
            bits_nf = -1024 if dtype == "float16" else -128
            for r in range(rows):
                a = T.simd.alloc_local(1, dtype)
                b = T.simd.alloc_local(1, dtype)
                a[0] = T.simd.vld(acc[r, 0])
                b[0] = T.reinterpret(T.simd.vdup(T.int16(bits_nf), "int16"), dtype + "x128")
                for i in range(width // 256):
                    a[0] = T.simd.vmax(a[0], T.simd.vld(x[o, r, i * 256]), mask)
                    b[0] = T.simd.vmax(b[0], T.simd.vld(x[o, r, i * 256 + 128]), mask)
                T.simd.vsts(acc[r, 0], T.simd.vmax(a[0], b[0], mask), mask)

    @functools.lru_cache(maxsize=256)
    def build_row_resident(m, n, dtype, out_dtype, blocks, chunk_n):
        # All per-block slices stay resident in UB: every MTE2 load is issued back to
        # back with no V->MTE2 reverse barrier, then each slot is folded in place.
        rows = m // blocks
        nchunks = n // chunk_n
        slots = rows * nchunks

        @T.prim_func
        def main(X: T.Tensor((m, n), dtype), Y: T.Tensor((m, PAD), out_dtype)):
            with T.Kernel(blocks) as bx:
                x = T.alloc_shared((slots, chunk_n), dtype)
                acc = T.alloc_shared((rows, 128), dtype)
                yacc = T.alloc_shared((rows, 16), out_dtype)
                row0 = bx * rows
                _acc_init_narrow(acc, rows, dtype)
                for k in tuple(range(slots)):
                    r = k // nchunks
                    c = k % nchunks
                    T.copy(
                        X[row0 + r, c * chunk_n : c * chunk_n + chunk_n],
                        x[k, 0:chunk_n],
                    )
                for k in tuple(range(slots)):
                    _slice_acc_narrow(x, k, acc, k // nchunks, chunk_n, dtype)
                _acc_final_narrow(acc, yacc, rows, dtype, 0)
                T.copy(yacc[0:rows, 0:1], Y[row0 : row0 + rows, 0:1])

        return tilelang.compile(main, target="ascend", out_idx=[1])

    @functools.lru_cache(maxsize=256)
    def build_edge_resident(outer, m, inner, dtype, out_dtype, blocks):
        # Balanced per-block row ranges so non-divisor block counts are supported
        # (e.g. 3d-multidim m=128 with 44/52 blocks -> 2..3 rows, max 3 rows resident).
        max_rows = (m + blocks - 1) // blocks

        @T.prim_func
        def main(X: T.Tensor((outer, m, inner), dtype), Y: T.Tensor((m, PAD), out_dtype)):
            with T.Kernel(blocks) as bx:
                x = T.alloc_shared((outer, max_rows, inner), dtype)
                acc = T.alloc_shared((max_rows, 128), dtype)
                yacc = T.alloc_shared((max_rows, 16), out_dtype)
                row_start = bx * m // blocks
                row_end = (bx + 1) * m // blocks
                count = row_end - row_start
                _acc_init_narrow(acc, max_rows, dtype)
                for o in tuple(range(outer)):
                    T.copy(X[o, row_start:row_end, 0:inner], x[o, 0:count, 0:inner])
                for o in tuple(range(outer)):
                    _slot3_acc_narrow(x, o, acc, max_rows, inner, dtype)
                _acc_final_narrow(acc, yacc, max_rows, dtype, 0)
                if count > 0:
                    T.copy(yacc[0:count, 0:1], Y[row_start:row_end, 0:1])

        return tilelang.compile(main, target="ascend", out_idx=[1])

    @functools.lru_cache(maxsize=256)
    def build_row_chunked(m, n, dtype, out_dtype, blocks, chunk_n):
        rows = m // blocks
        nchunks = n // chunk_n
        steps = rows * nchunks

        @T.prim_func
        def main(X: T.Tensor((m, n), dtype), Y: T.Tensor((m, PAD), out_dtype)):
            with T.Kernel(blocks) as bx:
                x = T.alloc_shared((1, chunk_n), dtype)
                acc = T.alloc_shared((rows, 128), dtype)
                yacc = T.alloc_shared((rows, 16), out_dtype)
                T.annotate_buffer_versions({x: 2})
                row0 = bx * rows
                _acc_init_narrow(acc, rows, dtype)
                for step in T.Pipelined(steps, num_stages=2):
                    r = step // nchunks
                    c = step % nchunks
                    T.copy(
                        X[row0 + r, c * chunk_n : c * chunk_n + chunk_n],
                        x[0, 0:chunk_n],
                    )
                    _slice_acc_narrow(x, 0, acc, r, chunk_n, dtype)
                _acc_final_narrow(acc, yacc, rows, dtype, 0)
                T.copy(yacc[0:rows, 0:1], Y[row0 : row0 + rows, 0:1])

        return tilelang.compile(main, target="ascend", out_idx=[1])

    @functools.lru_cache(maxsize=256)
    def build_edge_merged(outer, m, inner, dtype, out_dtype, blocks):
        rows = m // blocks

        @T.prim_func
        def main(X: T.Tensor((outer, m, inner), dtype), Y: T.Tensor((m, PAD), out_dtype)):
            with T.Kernel(blocks) as bx:
                x = T.alloc_shared((rows, inner), dtype)
                acc = T.alloc_shared((rows, 128), dtype)
                yacc = T.alloc_shared((rows, 16), out_dtype)
                T.annotate_buffer_versions({x: 2})
                row0 = bx * rows
                _acc_init_narrow(acc, rows, dtype)
                for o in T.Pipelined(outer, num_stages=2):
                    T.copy(X[o, row0 : row0 + rows, 0:inner], x[0:rows, 0:inner])
                    for r in range(rows):
                        _slice_acc_narrow(x, r, acc, r, inner, dtype)
                _acc_final_narrow(acc, yacc, rows, dtype, 0)
                T.copy(yacc[0:rows, 0:1], Y[row0 : row0 + rows, 0:1])

        return tilelang.compile(main, target="ascend", out_idx=[1])

    @functools.lru_cache(maxsize=256)
    def build_row_padded(m, n, dtype, out_dtype):
        width = max(32, min(32768, tilelang.next_power_of_2(n)))
        pitch = min(width, (n + 15) // 16 * 16)
        rows = min(4, m)
        while rows > 1 and 2 * rows * pitch * 2 > 192 * 1024:
            rows //= 2
        blocks = min(get_num_vector_cores(), (m + rows - 1) // rows)
        max_block_rows = (m + blocks - 1) // blocks
        steps = (max_block_rows + rows - 1) // rows

        @T.prim_func
        def main(X: T.Tensor((m, n), dtype), Y: T.Tensor((m, PAD), out_dtype)):
            with T.Kernel(blocks) as bx:
                x = T.alloc_shared((rows, pitch), dtype)
                yacc = T.alloc_shared((steps * rows, 16), out_dtype)
                T.annotate_buffer_versions({x: 2})
                row_start = bx * m // blocks
                row_end = (bx + 1) * m // blocks
                for step in T.Pipelined(steps, num_stages=2):
                    row = row_start + step * rows
                    if row < row_end:
                        valid_rows = T.min(rows, row_end - row)
                        T.copy(X[row : row + valid_rows, 0:n], x[:valid_rows, 0:n])
                        _row_max_narrow(x, yacc, n, rows, dtype, step * rows)
                count = row_end - row_start
                if count > 0:
                    T.copy(yacc[0:count, 0:1], Y[row_start:row_end, 0:1])

        return tilelang.compile(main, target="ascend", out_idx=[1])

    @functools.lru_cache(maxsize=256)
    def build_edge_padded(outer, m, inner, dtype, out_dtype):
        blocks = min(get_num_vector_cores(), m)
        max_block_rows = (m + blocks - 1) // blocks
        steps = max_block_rows

        @T.prim_func
        def main(X: T.Tensor((outer, m, inner), dtype), Y: T.Tensor((m, PAD), out_dtype)):
            with T.Kernel(blocks) as bx:
                x = T.alloc_shared((outer, inner), dtype)
                yacc = T.alloc_shared((steps, 16), out_dtype)
                T.annotate_buffer_versions({x: 2})
                row_start = bx * m // blocks
                row_end = (bx + 1) * m // blocks
                for step in T.Pipelined(steps, num_stages=2):
                    row = row_start + step
                    if row < row_end:
                        for o in T.serial(outer):
                            T.copy(X[o, row : row + 1, 0:inner], x[o : o + 1, 0:inner])
                        _edge_max_narrow(x, yacc, outer, inner, dtype, step)
                count = row_end - row_start
                if count > 0:
                    T.copy(yacc[0:count, 0:1], Y[row_start:row_end, 0:1])

        return tilelang.compile(main, target="ascend", out_idx=[1])


class AscendAmaxKernel(Kernel, ReduceFwdInterface):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__()
        self.call = call
        if call.op_kind != "amax":
            raise ValueError("Expected amax")
        if call.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError("Unsupported amax dtype")
        dtype = str(call.dtype).split(".")[-1]
        out = str(call.out_dtype or call.dtype).split(".")[-1]
        # Few outputs (m <= 128): the tuned library reduction measured faster than
        # this kernel on both small manifests (long-seq 9.7 -> 7.4 us, 3d-multidim
        # 11.2 -> 7.2 us, 2026-11-23); the larger shapes keep our kernel
        # (hidden-state 12.7 vs 13.6/14.4, i.e. ours faster).
        self._library = len(call.axes) > 0 and call.m <= 128 and call.dtype != torch.float32
        self.padded = False
        if self._library:
            kept = [i for i in range(len(call.shape)) if i not in call.axes]
            is_edge = (
                bool(kept)
                and kept[0] > 0
                and kept[-1] < len(call.shape) - 1
                and kept == list(range(kept[0], kept[-1] + 1))
            )
            if not call.keepdim and dtype != "float32":
                if (
                    is_edge
                    and call.m <= 128
                    and call.axes == tuple(i for i in range(len(call.shape)) if i not in kept)
                ):
                    outer = math.prod(call.shape[: kept[0]])
                    inner = math.prod(call.shape[kept[-1] + 1 :])
                    if inner % 256 == 0 and inner <= 32768 and outer * inner * 2 * 2 <= 192 * 1024:
                        self.padded = True
                        self.outer = outer
                        self.inner = inner
                        self.edge = True
                        self.leading = False
                        eb = _pick_divisor(call.m, get_num_vector_cores())
                        erows = call.m // eb if eb else 0
                        # Balanced row ranges let non-divisor block counts work; 3d sweep
                        # (m=128) measured 56 blocks (max 3 rows = 96 KB resident) best:
                        # 4.240/4.296 us vs blk48 4.347/4.377, blk52 4.320, blk44 4.375,
                        # blk32 4.530.
                        eb_bal = min(get_num_vector_cores(), call.m)
                        eb_rows = (call.m + eb_bal - 1) // eb_bal
                        if outer * eb_rows * inner * 2 <= 190 * 1024:
                            self.compiled = build_edge_resident(
                                outer, call.m, inner, dtype, out, eb_bal
                            )
                        elif eb and outer * erows * inner * 2 <= 190 * 1024:
                            self.compiled = build_edge_resident(outer, call.m, inner, dtype, out, eb)
                        elif (
                            eb
                            and erows * inner * 2 * 2 <= 192 * 1024
                        ):
                            self.compiled = build_edge_merged(outer, call.m, inner, dtype, out, eb)
                        else:
                            self.compiled = build_edge_padded(outer, call.m, inner, dtype, out)
                        self.finish = None
                        self.chunks = 1
                        return
                if (
                    not is_edge
                    and kept == list(range(0, len(call.shape) - len(call.axes)))
                    and call.axes == tuple(range(len(call.shape) - len(call.axes), len(call.shape)))
                    and call.n % 256 == 0
                    and call.n <= 32768
                ):
                    self.padded = True
                    self.edge = False
                    self.leading = False
                    rb = _pick_divisor(call.m, get_num_vector_cores())
                    rrows = call.m // rb if rb else 0
                    rchunk = None
                    if rb:
                        for cand in (16384, 8192, 4096, 2048, 1024, 512, 256):
                            if (
                                call.n % cand == 0
                                and 4 <= (call.n // cand) * rrows <= 32
                                and cand * 2 * 2 <= 192 * 1024
                            ):
                                rchunk = cand
                                break
                    if rb and rchunk and (rrows * (call.n // rchunk)) * rchunk * 2 <= 190 * 1024:
                        self.compiled = build_row_resident(
                            call.m, call.n, dtype, out, rb, rchunk
                        )
                    elif rb and rchunk:
                        self.compiled = build_row_chunked(
                            call.m, call.n, dtype, out, rb, rchunk
                        )
                    else:
                        self.compiled = build_row_padded(call.m, call.n, dtype, out)
                    self.finish = None
                    self.chunks = 1
                    return
            self.compiled = None
            self.finish = None
            self.chunks = 1
            self.leading = False
            self.edge = False
            return
        kept = [i for i in range(len(call.shape)) if i not in call.axes]
        self.edge = (
            bool(kept)
            and kept[0] > 0
            and kept[-1] < len(call.shape) - 1
            and kept == list(range(kept[0], kept[-1] + 1))
        )
        if self.edge:
            self.outer = math.prod(call.shape[: kept[0]])
            self.inner = math.prod(call.shape[kept[-1] + 1 :])
            self.compiled = build_edge(self.outer, call.m, self.inner, dtype, out)
            self.finish = None
            self.chunks = 1
            self.leading = False
            return
        self.leading = call.axes == tuple(range(len(call.axes))) and len(call.axes) < len(
            call.shape
        )
        if self.leading:
            self.compiled = build_leading(call.m, call.n, dtype, out)
            self.finish = None
            self.chunks = 1
            return
        cap = 16384 if call.dtype == torch.float32 else 32768
        chunks = (call.n + cap - 1) // cap
        self.padded = False
        self.compiled, self.chunks = build(call.m, call.n, dtype, "float32" if chunks > 1 else out)
        self.finish = build(call.m, self.chunks, "float32", out)[0] if self.chunks > 1 else None

    def forward(self, x):
        if tuple(x.shape) != self.call.shape or x.dtype != self.call.dtype:
            raise ValueError("Input signature changed")
        if self._library and not self.padded:
            axes = self.call.axes
            dims = axes[0] if len(axes) == 1 else axes
            result = torch.amax(x, dim=dims, keepdim=self.call.keepdim)
            return result.to(self.call.out_dtype or self.call.dtype)
        rows = (
            x.reshape(self.outer, self.call.m, self.inner)
            if self.edge
            else (
                x.reshape(self.call.n, self.call.m)
                if self.leading
                else rows_for_axes(x, self.call.axes)
            )
        )
        result = self.compiled(rows)
        if self.padded:
            result = result[:, 0]
        if self.finish is not None:
            result = self.finish(result)
        return restore_reduced(result, self.call.shape, self.call.axes, self.call.keepdim)


if T is not None:
    register_kernel_type("AmaxFwdOp", "ascend", AscendAmaxKernel)
