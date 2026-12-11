"""Ascend paged-cache gather with an optional FP8 dequantization multiply.

Every packed destination row resolves to a physical cache row through the page
table. The block first locates the request owning its first row with an O(log B)
binary search over ``cu_seq_lens``. When the whole row tile stays inside one
request it takes a page-aligned fast path: one table read and one MTE2 copy for a
single-page tile, or one copy per page actually spanned (2-4) for a multi-page
tile. Only a tile straddling a request boundary falls back to the per-row walk.

Burst tiles use a page-aligned row tile. Non-FP8 tiles are staged in an explicit
two-buffer parity pipeline (gather B overlaps store A); FP8 uses one page-aligned
buffer because its larger UB footprint makes the single-buffer form faster on the
two manifest cases. A row whose byte size is not a multiple of the 32-byte MTE
granule cannot be moved with a burst at all (the hardware raises "MTE non-atomic
instruction address is not aligned"), so that case falls back to element-wise
vector loads and stores and skips the staging buffer.
"""

import functools
from typing import ClassVar

import torch

from tileops.kernels.attention.paged_cache_gather import (
    PagedKVCacheGatherCall,
    PagedKVCacheGatherFwdInterface,
)
from tileops.kernels.kernel_base import Entry, Kernel

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    T = None

_SUPPORTED = (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
_BLOCKS = 56
_UB_BUDGET = 96 * 1024
_MAX_ROWS = 64
_MTE_GRANULE = 32


def _tile_rows(row_width: int, itemsize_in: int, itemsize_out: int) -> int:
    """Pick the largest row tile whose staging buffers stay inside one UB budget."""
    per_row = row_width * (itemsize_in + itemsize_out)
    return max(1, min(_MAX_ROWS, _UB_BUDGET // max(1, per_row)))


def _burst_ok(row_width: int, itemsize_in: int, itemsize_out: int) -> bool:
    """A scattered row can only be a burst when both sides are granule aligned."""
    return (row_width * itemsize_in) % _MTE_GRANULE == 0 and (
        row_width * itemsize_out
    ) % _MTE_GRANULE == 0



def _ub_bytes(rows, row_width, itemsize_in, itemsize_out, quantized, db):
    """Exact shared-memory bytes for one tile, including the FP8 scale word."""
    per_row = (
        row_width * (itemsize_in + itemsize_out)
        if quantized
        else row_width * itemsize_out
    )
    total = (2 if db else 1) * rows * per_row
    return total + 32 if quantized else total


def _finalize_rows(rows, row_width, itemsize_in, itemsize_out, quantized, db):
    """Clamp a candidate tile to _MAX_ROWS, the 200 KiB guard and the FP8 64-lane rule."""
    rows = max(1, min(_MAX_ROWS, rows))
    while rows > 1 and _ub_bytes(rows, row_width, itemsize_in, itemsize_out, quantized, db) > 200 * 1024:
        rows -= 1
    if quantized:
        while rows > 1 and (rows * row_width) % 64 != 0:
            rows -= 1
    assert _ub_bytes(rows, row_width, itemsize_in, itemsize_out, quantized, db) <= 200 * 1024, (
        "paged gather tile exceeds the 200 KiB UB guard"
    )
    return rows


def _select_tile(page_size, row_width, itemsize_in, itemsize_out, quantized, burst):
    """Pick a page-aligned row tile and whether to use explicit double buffering."""
    if not burst:
        return _tile_rows(row_width, itemsize_in, itemsize_out), False
    per_row = (
        row_width * (itemsize_in + itemsize_out)
        if quantized
        else row_width * itemsize_out
    )
    if quantized:
        # F-SB64 style: page-aligned single buffer if it fits the 200 KiB guard.
        max_sb = (96 * 1024 - 32) // max(1, per_row)
        if max_sb >= 1:
            rows = min(_MAX_ROWS, max_sb)
            return _finalize_rows(rows, row_width, itemsize_in, itemsize_out, True, False), False
        # F-DB32 style fallback: largest divisor of page_size inside the DB budget.
        max_db = (200 * 1024) // max(1, 2 * per_row)
        if max_db >= page_size:
            rows = (max_db // page_size) * page_size
        elif max_db >= 1:
            rows = max(
                d for d in range(1, page_size + 1) if page_size % d == 0 and d <= max_db
            )
        else:
            rows = 1
        return _finalize_rows(rows, row_width, itemsize_in, itemsize_out, True, True), True
    # Non-FP8: prefer 2*PS if its DB fits 128 KiB, else 1*PS, else the largest
    # page multiple inside the 200 KiB DB guard.  All choices are page aligned.
    for cand in (2 * page_size, page_size):
        if cand <= _MAX_ROWS and 2 * cand * per_row <= 128 * 1024:
            return _finalize_rows(cand, row_width, itemsize_in, itemsize_out, False, True), True
    max_db = (200 * 1024) // max(1, 2 * per_row)
    if max_db >= page_size:
        rows = (max_db // page_size) * page_size
    elif max_db >= 1:
        rows = max(
            d for d in range(1, page_size + 1) if page_size % d == 0 and d <= max_db
        )
    else:
        rows = 1
    return _finalize_rows(rows, row_width, itemsize_in, itemsize_out, False, True), True



@functools.lru_cache(maxsize=64)
def _build(page_size, row_width, dtype, out_dtype, has_starts, rows, blocks, burst, db=False):
    total = T.dynamic("total")
    batch = T.dynamic("batch")
    table_width = T.dynamic("table_width")
    num_pages = T.dynamic("num_pages")
    quantized = dtype.startswith("float8")
    cache_rows = num_pages * page_size
    lanes = rows * row_width
    simd_dequant = quantized and burst and lanes % 64 == 0
    max_pages = (rows + page_size - 1) // page_size + 1

    @T.prim_func
    def main(
        Dst: T.Tensor((total, row_width), out_dtype),
        Cache: T.Tensor((cache_rows, row_width), dtype),
        Table: T.Tensor((batch, table_width), "int32"),
        Cu: T.Tensor((batch + 1,), "int32"),
        Starts: T.Tensor((batch,) if has_starts else (1,), "int32"),
        Scale: T.Tensor((1,), "float32") if quantized else T.Tensor((1,), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            if db:
                if quantized:
                    src_a = T.alloc_shared((rows, row_width), dtype)
                    src_b = T.alloc_shared((rows, row_width), dtype)
                    dst_a = T.alloc_shared((rows, row_width), out_dtype)
                    dst_b = T.alloc_shared((rows, row_width), out_dtype)
                else:
                    src_a = T.alloc_shared((rows, row_width), dtype)
                    src_b = T.alloc_shared((rows, row_width), dtype)
                    dst_a = src_a
                    dst_b = src_b
                scale_ub = T.alloc_shared((1,), "float32")
                if quantized:
                    scale_ub[0] = Scale[0]
                seq_a = T.alloc_local((1,), "int32")
                seq_b = T.alloc_local((1,), "int32")
                lo = T.alloc_local((1,), "int32")
                hi = T.alloc_local((1,), "int32")
                for k in T.serial(T.ceildiv(T.ceildiv(total, rows), blocks * 2)):
                    first_a = ((2 * k) * blocks + bx) * rows
                    first_b = ((2 * k + 1) * blocks + bx) * rows
                    count_a = T.min(rows, T.max(total - first_a, 0))
                    count_b = T.min(rows, T.max(total - first_b, 0))
                    if first_a < total:
                        T.assume(first_a >= 0 and first_a + count_a <= total)
                        lo[0] = 0
                        hi[0] = batch
                        while lo[0] + 1 < hi[0]:
                            mid = (lo[0] + hi[0]) // 2
                            if Cu[mid] <= first_a:
                                lo[0] = mid
                            else:
                                hi[0] = mid
                        seq_a[0] = lo[0]
                        T.assume(seq_a[0] >= 0 and seq_a[0] < batch)
                        req_end_a = Cu[seq_a[0] + 1]
                        if first_a + count_a <= req_end_a:
                            pos0_a = first_a - Cu[seq_a[0]]
                            if has_starts:
                                pos0_a = pos0_a + Starts[seq_a[0]]
                            off0_a = pos0_a % page_size
                            pg0_a = pos0_a // page_size
                            T.assume(pg0_a >= 0 and pg0_a < table_width)
                            if off0_a + count_a <= page_size:
                                slot0_a = Table[seq_a[0], pg0_a] * page_size + off0_a
                                T.assume(slot0_a >= 0 and slot0_a < cache_rows)
                                T.copy(Cache[slot0_a : slot0_a + count_a, :], src_a[:count_a, :])
                            elif (
                                off0_a == 0
                                and count_a == rows
                                and T.bool(rows == 2 * page_size)
                            ):
                                slot0_a = Table[seq_a[0], pg0_a] * page_size
                                slot1_a = Table[seq_a[0], pg0_a + 1] * page_size
                                T.assume(pg0_a + 1 < table_width)
                                T.assume(slot1_a >= 0 and slot1_a + page_size <= cache_rows)
                                T.copy(Cache[slot0_a : slot0_a + page_size, :], src_a[0:page_size, :])
                                T.copy(
                                    Cache[slot1_a : slot1_a + page_size, :],
                                    src_a[page_size : 2 * page_size, :],
                                )
                            else:
                                done_a = T.alloc_local((1,), "int32")
                                pg_a = T.alloc_local((1,), "int32")
                                cur_off_a = T.alloc_local((1,), "int32")
                                done_a[0] = 0
                                pg_a[0] = pg0_a
                                cur_off_a[0] = off0_a
                                for _p in T.serial(max_pages):
                                    if done_a[0] < count_a:
                                        run_a = T.min(page_size - cur_off_a[0], count_a - done_a[0])
                                        slot_a = Table[seq_a[0], pg_a[0]] * page_size + cur_off_a[0]
                                        T.assume(slot_a >= 0 and slot_a < cache_rows)
                                        T.copy(Cache[slot_a : slot_a + run_a, :], src_a[done_a[0] : done_a[0] + run_a, :])
                                        done_a[0] = done_a[0] + run_a
                                        pg_a[0] = pg_a[0] + 1
                                        cur_off_a[0] = 0
                        else:
                            for r in T.serial(count_a):
                                row = first_a + r
                                if r > 0 and Cu[seq_a[0] + 1] <= row:
                                    lo[0] = 0
                                    hi[0] = batch
                                    while lo[0] + 1 < hi[0]:
                                        mid = (lo[0] + hi[0]) // 2
                                        if Cu[mid] <= row:
                                            lo[0] = mid
                                        else:
                                            hi[0] = mid
                                    seq_a[0] = lo[0]
                                T.assume(seq_a[0] >= 0 and seq_a[0] < batch)
                                position = row - Cu[seq_a[0]]
                                if has_starts:
                                    position = position + Starts[seq_a[0]]
                                slot = Table[seq_a[0], position // page_size] * page_size + position % page_size
                                T.assume(slot >= 0 and slot < cache_rows)
                                new_request = row == Cu[seq_a[0]]
                                if r == 0 or new_request or position % page_size == 0:
                                    run = T.min(page_size - position % page_size, T.min(count_a - r, Cu[seq_a[0] + 1] - row))
                                    T.copy(Cache[slot : slot + run, :], src_a[r : r + run, :])
                    if first_b < total:
                        T.assume(first_b >= 0 and first_b + count_b <= total)
                        lo[0] = 0
                        hi[0] = batch
                        while lo[0] + 1 < hi[0]:
                            mid = (lo[0] + hi[0]) // 2
                            if Cu[mid] <= first_b:
                                lo[0] = mid
                            else:
                                hi[0] = mid
                        seq_b[0] = lo[0]
                        T.assume(seq_b[0] >= 0 and seq_b[0] < batch)
                        req_end_b = Cu[seq_b[0] + 1]
                        if first_b + count_b <= req_end_b:
                            pos0_b = first_b - Cu[seq_b[0]]
                            if has_starts:
                                pos0_b = pos0_b + Starts[seq_b[0]]
                            off0_b = pos0_b % page_size
                            pg0_b = pos0_b // page_size
                            T.assume(pg0_b >= 0 and pg0_b < table_width)
                            if off0_b + count_b <= page_size:
                                slot0_b = Table[seq_b[0], pg0_b] * page_size + off0_b
                                T.assume(slot0_b >= 0 and slot0_b < cache_rows)
                                T.copy(Cache[slot0_b : slot0_b + count_b, :], src_b[:count_b, :])
                            elif (
                                off0_b == 0
                                and count_b == rows
                                and T.bool(rows == 2 * page_size)
                            ):
                                slot0_b = Table[seq_b[0], pg0_b] * page_size
                                slot1_b = Table[seq_b[0], pg0_b + 1] * page_size
                                T.assume(pg0_b + 1 < table_width)
                                T.assume(slot1_b >= 0 and slot1_b + page_size <= cache_rows)
                                T.copy(Cache[slot0_b : slot0_b + page_size, :], src_b[0:page_size, :])
                                T.copy(
                                    Cache[slot1_b : slot1_b + page_size, :],
                                    src_b[page_size : 2 * page_size, :],
                                )
                            else:
                                done_b = T.alloc_local((1,), "int32")
                                pg_b = T.alloc_local((1,), "int32")
                                cur_off_b = T.alloc_local((1,), "int32")
                                done_b[0] = 0
                                pg_b[0] = pg0_b
                                cur_off_b[0] = off0_b
                                for _p in T.serial(max_pages):
                                    if done_b[0] < count_b:
                                        run_b = T.min(page_size - cur_off_b[0], count_b - done_b[0])
                                        slot_b = Table[seq_b[0], pg_b[0]] * page_size + cur_off_b[0]
                                        T.assume(slot_b >= 0 and slot_b < cache_rows)
                                        T.copy(Cache[slot_b : slot_b + run_b, :], src_b[done_b[0] : done_b[0] + run_b, :])
                                        done_b[0] = done_b[0] + run_b
                                        pg_b[0] = pg_b[0] + 1
                                        cur_off_b[0] = 0
                        else:
                            for r in T.serial(count_b):
                                row = first_b + r
                                if r > 0 and Cu[seq_b[0] + 1] <= row:
                                    lo[0] = 0
                                    hi[0] = batch
                                    while lo[0] + 1 < hi[0]:
                                        mid = (lo[0] + hi[0]) // 2
                                        if Cu[mid] <= row:
                                            lo[0] = mid
                                        else:
                                            hi[0] = mid
                                    seq_b[0] = lo[0]
                                T.assume(seq_b[0] >= 0 and seq_b[0] < batch)
                                position = row - Cu[seq_b[0]]
                                if has_starts:
                                    position = position + Starts[seq_b[0]]
                                slot = Table[seq_b[0], position // page_size] * page_size + position % page_size
                                T.assume(slot >= 0 and slot < cache_rows)
                                new_request = row == Cu[seq_b[0]]
                                if r == 0 or new_request or position % page_size == 0:
                                    run = T.min(page_size - position % page_size, T.min(count_b - r, Cu[seq_b[0] + 1] - row))
                                    T.copy(Cache[slot : slot + run, :], src_b[r : r + run, :])
                    if first_a < total:
                        if quantized:
                            if simd_dequant:
                                with T.SimdVF():
                                    mask32 = T.simd.pset(32)
                                    mask16 = T.simd.pset(16)
                                    scale_v = T.simd.vld(scale_ub[0], dist="BRC_B32")
                                    for i in range(lanes // 64):
                                        off = i * 64
                                        r_at = off // row_width
                                        c_at = off % row_width
                                        packed = T.simd.vld(src_a[r_at, c_at], dist="UNPK4_B8")
                                        v = T.simd.vmul(T.simd.vcvt(packed, "float32", part=0), scale_v, mask32)
                                        T.simd.vsts(dst_a[r_at, c_at], T.simd.vcvt(v, out_dtype, part=0, sat=False), mask16, dist="PK_B32")
                            else:
                                with T.SimtVF(threads=min(256, row_width)):
                                    for r, c in T.Parallel(rows, row_width):
                                        dst_a[r, c] = T.cast(T.cast(src_a[r, c], "float32") * scale_ub[0], out_dtype)
                        T.copy(dst_a[:count_a, :], Dst[first_a : first_a + count_a, :])
                    if first_b < total:
                        if quantized:
                            if simd_dequant:
                                with T.SimdVF():
                                    mask32 = T.simd.pset(32)
                                    mask16 = T.simd.pset(16)
                                    scale_v = T.simd.vld(scale_ub[0], dist="BRC_B32")
                                    for i in range(lanes // 64):
                                        off = i * 64
                                        r_at = off // row_width
                                        c_at = off % row_width
                                        packed = T.simd.vld(src_b[r_at, c_at], dist="UNPK4_B8")
                                        v = T.simd.vmul(T.simd.vcvt(packed, "float32", part=0), scale_v, mask32)
                                        T.simd.vsts(dst_b[r_at, c_at], T.simd.vcvt(v, out_dtype, part=0, sat=False), mask16, dist="PK_B32")
                            else:
                                with T.SimtVF(threads=min(256, row_width)):
                                    for r, c in T.Parallel(rows, row_width):
                                        dst_b[r, c] = T.cast(T.cast(src_b[r, c], "float32") * scale_ub[0], out_dtype)
                        T.copy(dst_b[:count_b, :], Dst[first_b : first_b + count_b, :])
            else:
                if burst:
                    src = T.alloc_shared((rows, row_width), dtype)
                    dst = T.alloc_shared((rows, row_width), out_dtype) if quantized else src
                else:
                    slots = T.alloc_shared((rows,), "int32")
                scale_ub = T.alloc_shared((1,), "float32")
                sequence = T.alloc_local((1,), "int32")
                lo = T.alloc_local((1,), "int32")
                hi = T.alloc_local((1,), "int32")
                if quantized:
                    scale_ub[0] = Scale[0]
                for step in T.serial(T.ceildiv(T.ceildiv(total, rows), blocks)):
                    work = step * blocks + bx
                    first = work * rows
                    if first < total:
                        count = T.min(rows, total - first)
                        T.assume(first >= 0 and first + count <= total)
                        if burst:
                            # O(log B) locate the request owning `first`
                            lo[0] = 0
                            hi[0] = batch
                            while lo[0] + 1 < hi[0]:
                                mid = (lo[0] + hi[0]) // 2
                                if Cu[mid] <= first:
                                    lo[0] = mid
                                else:
                                    hi[0] = mid
                            sequence[0] = lo[0]
                            T.assume(sequence[0] >= 0 and sequence[0] < batch)
                            req_end = Cu[sequence[0] + 1]
                            if first + count <= req_end:
                                # single-request tile: page-aligned fast path
                                pos0 = first - Cu[sequence[0]]
                                if has_starts:
                                    pos0 = pos0 + Starts[sequence[0]]
                                off0 = pos0 % page_size
                                pg0 = pos0 // page_size
                                T.assume(pg0 >= 0 and pg0 < table_width)
                                if off0 + count <= page_size:
                                    # fast A: one page, one table read, one copy
                                    slot0 = Table[sequence[0], pg0] * page_size + off0
                                    T.assume(slot0 >= 0 and slot0 < cache_rows)
                                    T.copy(Cache[slot0 : slot0 + count, :], src[:count, :])
                                else:
                                    # fast B: only the pages the tile actually spans
                                    done = T.alloc_local((1,), "int32")
                                    pg = T.alloc_local((1,), "int32")
                                    cur_off = T.alloc_local((1,), "int32")
                                    done[0] = 0
                                    pg[0] = pg0
                                    cur_off[0] = off0
                                    for _p in T.serial(max_pages):
                                        if done[0] < count:
                                            run = T.min(page_size - cur_off[0], count - done[0])
                                            slot = (
                                                Table[sequence[0], pg[0]] * page_size
                                                + cur_off[0]
                                            )
                                            T.assume(slot >= 0 and slot < cache_rows)
                                            T.copy(
                                                Cache[slot : slot + run, :],
                                                src[done[0] : done[0] + run, :],
                                            )
                                            done[0] = done[0] + run
                                            pg[0] = pg[0] + 1
                                            cur_off[0] = 0
                            else:
                                # cross-request tile: original per-row fallback
                                for r in T.serial(count):
                                    row = first + r
                                    if r > 0 and Cu[sequence[0] + 1] <= row:
                                        lo[0] = 0
                                        hi[0] = batch
                                        while lo[0] + 1 < hi[0]:
                                            mid = (lo[0] + hi[0]) // 2
                                            if Cu[mid] <= row:
                                                lo[0] = mid
                                            else:
                                                hi[0] = mid
                                        sequence[0] = lo[0]
                                    T.assume(sequence[0] >= 0 and sequence[0] < batch)
                                    position = row - Cu[sequence[0]]
                                    if has_starts:
                                        position = position + Starts[sequence[0]]
                                    slot = (
                                        Table[sequence[0], position // page_size] * page_size
                                        + position % page_size
                                    )
                                    T.assume(slot >= 0 and slot < cache_rows)
                                    new_request = row == Cu[sequence[0]]
                                    if r == 0 or new_request or position % page_size == 0:
                                        run = T.min(
                                            page_size - position % page_size,
                                            T.min(count - r, Cu[sequence[0] + 1] - row),
                                        )
                                        T.copy(Cache[slot : slot + run, :], src[r : r + run, :])
                            if quantized:
                                if simd_dequant:
                                    with T.SimdVF():
                                        mask32 = T.simd.pset(32)
                                        mask16 = T.simd.pset(16)
                                        scale_v = T.simd.vld(scale_ub[0], dist="BRC_B32")
                                        for i in range(lanes // 64):
                                            off = i * 64
                                            r_at = off // row_width
                                            c_at = off % row_width
                                            packed = T.simd.vld(src[r_at, c_at], dist="UNPK4_B8")
                                            v = T.simd.vmul(
                                                T.simd.vcvt(packed, "float32", part=0),
                                                scale_v,
                                                mask32,
                                            )
                                            T.simd.vsts(
                                                dst[r_at, c_at],
                                                T.simd.vcvt(v, out_dtype, part=0, sat=False),
                                                mask16,
                                                dist="PK_B32",
                                            )
                                else:
                                    with T.SimtVF(threads=min(256, row_width)):
                                        for r, c in T.Parallel(rows, row_width):
                                            dst[r, c] = T.cast(
                                                T.cast(src[r, c], "float32") * scale_ub[0],
                                                out_dtype,
                                            )
                            T.copy(dst[:count, :], Dst[first : first + count, :])
                        else:
                            sequence[0] = 0
                            for r in T.serial(count):
                                row = first + r
                                if r == 0:
                                    for s in T.serial(batch):
                                        if Cu[s + 1] <= row:
                                            sequence[0] = s + 1
                                else:
                                    if Cu[sequence[0] + 1] <= row:
                                        for s in T.serial(batch):
                                            if Cu[s + 1] <= row:
                                                sequence[0] = s + 1
                                T.assume(sequence[0] >= 0 and sequence[0] < batch)
                                position = row - Cu[sequence[0]]
                                if has_starts:
                                    position = position + Starts[sequence[0]]
                                slots[r] = (
                                    Table[sequence[0], position // page_size] * page_size
                                    + position % page_size
                                )
                            with T.SimtVF(threads=min(256, max(1, lanes))):
                                for j in T.Parallel(lanes, coalesced_width=T.int32(1)):
                                    lane = j // row_width
                                    if lane < count:
                                        if quantized:
                                            Dst[first + lane, j % row_width] = T.cast(
                                                T.cast(Cache[slots[lane], j % row_width], "float32")
                                                * scale_ub[0],
                                                out_dtype,
                                            )
                                        else:
                                            Dst[first + lane, j % row_width] = Cache[
                                                slots[lane], j % row_width
                                            ]

    return tilelang.compile(main, target="ascend", out_idx=[])


class AscendPagedKVCacheGatherKernel(Kernel, PagedKVCacheGatherFwdInterface):
    """Page-aligned burst gather with an O(log B) request lookup and an unaligned fallback."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def entry_for(cls, call: PagedKVCacheGatherCall) -> Entry:
        return call, lambda: cls(call)

    @classmethod
    def refusal(cls, call: PagedKVCacheGatherCall):
        if call.dtype not in _SUPPORTED:
            return "paged gather requires float16, bfloat16 or float8_e4m3fn cache"
        if call.dtype != torch.float8_e4m3fn and call.out_dtype not in (None, call.dtype):
            return "a non-FP8 cache gathers in its own dtype"
        if call.dtype == torch.float8_e4m3fn and call.out_dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            return "an FP8 cache requires a float16 or bfloat16 destination"
        if call.page_size <= 0 or call.row_width <= 0:
            return "paged gather requires positive page size and row width"
        if call.batch < 0 or call.table_width <= 0 or call.num_pages <= 0:
            return "paged gather requires a positive page table"
        return super().refusal(call)

    def __init__(self, call: PagedKVCacheGatherCall):
        """Specialize the page layout, dtypes, alignment path and staged row tile."""
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self.out_dtype = call.out_dtype if call.out_dtype is not None else call.dtype
        self.row_width = call.row_width
        self.quantized = call.dtype == torch.float8_e4m3fn
        self.has_starts = call.has_starts
        itemsize_in = 1 if self.quantized else call.dtype.itemsize
        itemsize_out = self.out_dtype.itemsize
        burst = _burst_ok(call.row_width, itemsize_in, itemsize_out)
        rows, db = _select_tile(
            call.page_size, call.row_width, itemsize_in, itemsize_out,
            self.quantized, burst,
        )
        self._run = _build(
            call.page_size,
            call.row_width,
            self.dtype_to_str(call.dtype),
            self.dtype_to_str(self.out_dtype),
            call.has_starts,
            rows,
            _BLOCKS,
            burst,
            db,
        )

    def forward(self, dst, cache, block_table, cu_seq_lens, seq_starts=None, scale=None) -> None:
        """Gather each request's logical cache range into its packed destination rows."""
        c = self.call
        if dst.dtype != self.out_dtype or dst.shape[1:] != cache.shape[2:]:
            raise ValueError("dst does not match the gather specialization")
        if cache.dtype != c.dtype:
            raise ValueError("cache does not match the gather specialization")
        flat_dst = dst.view(dst.shape[0], self.row_width)
        flat_cache = cache.view(cache.shape[0] * cache.shape[1], self.row_width)
        # Absent optional inputs reuse metadata tensors as unread placeholders, so the
        # compiled program keeps one signature for every specialization.
        starts = seq_starts if self.has_starts else cu_seq_lens[:1]
        if self.quantized:
            if scale is None:
                raise ValueError("an FP8 cache requires a scale")
            scale_arg = scale.view(1)
        else:
            if scale is not None:
                raise ValueError("scale is only valid for an FP8 cache")
            scale_arg = cu_seq_lens[:1]
        self._run(flat_dst, flat_cache, block_table, cu_seq_lens, starts, scale_arg)


if T is not None:
    from tileops.backend import register_kernel_type

    register_kernel_type("PagedKVCacheGatherFwdOp", "ascend", AscendPagedKVCacheGatherKernel)
