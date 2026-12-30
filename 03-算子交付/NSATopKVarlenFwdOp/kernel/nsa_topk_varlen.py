"""Ascend Native Sparse Attention (NSA) compressed-block selection."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.ascend.attention.nsa_common import (
    calibrated_cube_blocks,
    check_inputs,
    vector_aligned,
)
from tileops._kernels.attention.call_spec import NSACall, NSATopKFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type

__all__ = ["AscendNSATopKVarlenKernel"]

# The five manifest call configurations this implementation serves, in both dtypes.
# ``refusal`` reads the same table.
_CONFIGURATIONS = (
    (8, 8192, 32, 2, 128, 256, 16, 32, 1.0),
    (4, 4096, 32, 2, 128, 128, 16, 32, 1.0),
    (3, 5153, 32, 2, 128, 163, 16, 32, 0.08838834764831845),
    (1, 16384, 32, 2, 128, 256, 32, 64, 0.08838834764831845),
    (4, 8192, 64, 2, 64, 256, 8, 32, 0.125),
)


def _make_nsa_topk_varlen_kernel(
    batch: int,
    tokens: int,
    heads: int,
    heads_kv: int,
    dim: int,
    chunk_num: int,
    selected_blocks: int,
    block_size: int,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """Tile request-local queries and interleave independent top-k reductions."""
    assert (
        batch,
        tokens,
        heads,
        heads_kv,
        dim,
        chunk_num,
        selected_blocks,
        block_size,
        scale,
    ) in _CONFIGURATIONS, "Ascend NSA TopK supports the five declared workload configurations"
    assert dtype in ("float16", "bfloat16")
    assert num_blocks > 0
    group = heads // heads_kv
    chunk_pad = max(64, 1 << (chunk_num - 1).bit_length())
    # Each vector core ranks several tokens for a single KV head. All
    # queries in a tile share a visible window since span divides block_size.
    # Only the last query in a block can add a term to the LSE.
    aligned = tokens == chunk_num * block_size
    # A strip reuses one key tile. The two score buffers must fit in UB.
    pipeline = aligned and scale != 1.0
    depth = 8 if pipeline else 1
    slots = 2 if pipeline else 1
    rows = 128 // (group * slots)
    tile = 2 * rows
    span = tile * depth
    max_n = min(chunk_pad, 32768 // (tile * group))
    assert block_size % span == 0
    tile_bound = tokens // span if aligned else (tokens + batch * (span - 1)) // span
    longest_first = pipeline
    if longest_first:
        assert (tile_bound & (tile_bound - 1)) == 0
    tasks = tile_bound * heads_kv
    grid = tasks if pipeline else min(num_blocks, tasks)
    steps = (tasks + grid - 1) // grid

    @T.macro
    def compare_swap(values, indices, u, left, right, mask):
        # Adjacent strict comparisons preserve ascending block id on ties.
        swap = T.simd.vcmp(values[u, left], values[u, right], mask, op="lt")
        tail = T.simd.vsel(values[u, left], values[u, right], swap)
        tail_id = T.simd.vsel(indices[u, left], indices[u, right], swap)
        values[u, left] = T.simd.vsel(values[u, right], values[u, left], swap)
        indices[u, left] = T.simd.vsel(indices[u, right], indices[u, left], swap)
        values[u, right] = tail
        indices[u, right] = tail_id

    def make_compute(width):
        @T.macro
        def prepare(q, sid, token, end, kv_head, queries, packed_q, q_l1):
            start = token + sid * rows
            valid = rows if aligned else T.max(0, T.min(rows, end - start))
            if scale == 1.0 and aligned:
                # Each token supplies a dense group of query heads.
                for rr in T.serial(tile):
                    T.copy(
                        q[token + rr, kv_head * group : (kv_head + 1) * group, :],
                        q_l1[rr * group : (rr + 1) * group, :],
                    )
            else:
                if valid < rows:
                    with T.SimdVF():
                        zero = T.reinterpret(T.simd.vdup(T.uint32(0), "uint32"), dtype + "x128")
                        mask = T.simd.pset(16, "PAT_ALL" if dim == 128 else "PAT_VL64")
                        for g in T.serial(valid * group, rows * group):
                            T.simd.vsts(queries[g, 0], zero, mask, dist="NORM_B16", extent=dim)
                if valid > 0:
                    flat_q = T.view(q, shape=(tokens, heads_kv, group * dim), dtype=dtype)
                    flat_queries = T.view(queries, shape=(rows, group * dim), dtype=dtype)
                    T.copy(
                        flat_q[start : start + valid, kv_head, :],
                        flat_queries[:valid, :],
                    )
                # Round scaled Q once and scatter 32-byte blocks directly in
                # the NZ layout used by L1. One padding row separates panels.
                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    lower_mask = T.simd.pset(16, "PAT_VL64")
                    all_half = T.simd.pset(16, "PAT_ALL")
                    stride = T.uint32(((rows * group + 1) << 16) | 1)
                    for stripe in T.unroll(dim // 64, explicit=True):
                        dst = T.simd.make_ubuf_ptr(packed_q[0, stripe * 64], dtype)
                        for row in T.serial(rows * group):
                            raw = T.simd.vld(queries[row, stripe * 64], dist="UNPK_B16")
                            if scale == 0.125 and dtype == "float16":
                                # Exact binary scale; the packed data occupies even lanes.
                                converted = T.simd.vmuls(raw, T.cast(scale, dtype), all_half)
                            else:
                                wide = T.simd.vcvt(raw, "float32", full, part=0)
                                scaled = T.simd.vmuls(wide, T.cast(scale, "float32"), full)
                                converted = T.simd.vcvt(scaled, dtype, full, round="ROUND_R", sat=False, part=0)
                            words = T.simd.vpack(T.reinterpret(converted, "uint32x64"), part=0)
                            packed = T.reinterpret(words, dtype + "x128")
                            dst = T.simd.vsstb(packed, dst, stride, lower_mask, update=True)
                T.dual_copy(packed_q[:rows * group, :], q_l1)

        @T.macro
        def initialize(selected, position):
            current = position // block_size
            with T.SimdVF():
                full = T.simd.pset(32, "PAT_ALL")
                lanes = T.simd.vci(0, "int32")
                selected_mask = T.simd.vcmps(lanes, selected_blocks, full, op="lt")
                missing = T.simd.vdup(T.int32(-1), "int32", full)
                recent_ids = T.simd.vadds(lanes, T.cast(current - 2, "int32"), full)
                initial = T.simd.vsel(recent_ids, missing, T.simd.vcmps(lanes, 3, full, op="lt"))
                initial = T.simd.vsel(lanes, initial, T.simd.vcmps(lanes, 0, full, op="eq"))
                for r in T.serial(rows):
                    T.simd.vsts(selected[r, 0], initial, selected_mask, extent=selected_blocks)

        @T.macro
        def finish(scores, slot, importance, selected, block_indices, sid, token, end, position, kv_head, request_chunks):
            current = position // block_size
            candidates = T.min(current + 1, request_chunks)
            # Fuse normalization and the group reduction. The LSE stays
            # in registers and each score tile is loaded just once.
            with T.SimdVF():
                full = T.simd.pset(32, "PAT_ALL")
                negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", full)
                for r in T.serial(rows):
                    closed = T.min((position + sid * rows + r + 1) // block_size, request_chunks)
                    parts = width // 64
                    acc = T.simd.alloc_local(parts, "float32")
                    for p in T.unroll(parts):
                        acc[p] = T.simd.vdup(T.float32(0.0), "float32", full)
                    last_ids = T.simd.vci(width - 64, "int32")
                    last_keep = T.simd.vcmps(last_ids, T.cast(closed, "int32"), full, op="lt")
                    for g in T.serial(group):
                        if parts == 1:
                            # Mask the two reductions at their source. Invalid lanes never contribute.
                            x0 = T.simd.vld(scores[slot, r * group + g, 0])
                            mx = T.simd.vdupv(T.simd.vcmax(x0, last_keep), full)
                            ex = T.simd.vexpdif(x0, mx, last_keep)
                            denom = T.simd.vdupv(T.simd.vcadd(ex, full), full)
                            lse0 = T.simd.vadd(mx, T.simd.vln(denom, full), full)
                            acc[0] = T.simd.vadd(acc[0], T.simd.vexpdif(x0, lse0, last_keep), full)
                        else:
                            x = T.simd.alloc_local(parts, "float32")
                            for p in T.unroll(parts):
                                # Full panels precede the last visible block.
                                raw_score = T.simd.vld(scores[slot, r * group + g, p * 64])
                                if p == parts - 1:
                                    x[p] = T.simd.vsel(raw_score, negative_infinity, last_keep)
                                else:
                                    x[p] = raw_score
                            m = T.simd.alloc_var("float32")
                            m = x[0]
                            for p in T.unroll(1, parts):
                                m = T.simd.vmax(m, x[p], full)
                            maximum = T.simd.vdupv(T.simd.vcmax(m, full), full)
                            total = T.simd.alloc_var("float32")
                            total = T.simd.vexpdif(x[0], maximum, full)
                            for p in T.unroll(1, parts):
                                weight = T.simd.vexpdif(x[p], maximum, full)
                                total = T.simd.vadd(total, weight, full)
                            total = T.simd.vcadd(total, full)
                            lse = T.simd.vadd(maximum, T.simd.vln(T.simd.vdupv(total, full), full), full)
                            for p in T.unroll(parts):
                                acc[p] = T.simd.vadd(acc[p], T.simd.vexpdif(x[p], lse, full), full)
                    # Blocks 0, current-1 and current were written directly.
                    for p in T.unroll(parts):
                        ids = T.simd.vci(p * 64, "int32")
                        positive = T.simd.vcmps(ids, T.int32(0), full, op="gt")
                        eligible = T.simd.vcmps(ids, T.cast(current - 1, "int32"), positive, op="lt")
                        T.simd.vsts(
                            importance[r, p * 64], T.simd.vsel(acc[p], negative_infinity, eligible), full
                        )

            # First three ranks are fixed. The remaining candidates stay
            # in registers during reduction, including stable tie resolution.
            with T.SimdVF():
                mask = T.simd.pset(32, "PAT_ALL")
                one = T.simd.pset(32, "PAT_VL1")
                negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", mask)
                sentinel = T.simd.vdup(T.int32(width), "int32", mask)
                parts = width // 64
                # Distinct rows have independent reduction chains. Interleave
                # them across the same rank before proceeding to the next rank.
                streams = min(rows, 4)
                for rb in T.serial(rows // streams):
                    if parts > 1:
                        values = T.simd.alloc_local((streams, parts), "float32")
                        indices = T.simd.alloc_local((streams, parts), "int32")
                        for u in T.unroll(streams):
                            for p in T.unroll(parts):
                                values[u, p] = T.simd.vld(importance[rb * streams + u, p * 64])
                                indices[u, p] = T.simd.vci(p * 64, "int32")
                            # Give each lane consecutive ids to order ties by lane.
                            if parts == 2:
                                f0, f1 = T.simd.vdintlv(values[u, 0], values[u, 1])
                                values[u, 0] = f0
                                values[u, 1] = f1
                            if parts == 4:
                                fa, fb = T.simd.vdintlv(values[u, 0], values[u, 1])
                                fc, fd = T.simd.vdintlv(values[u, 2], values[u, 3])
                                fx, fz = T.simd.vdintlv(fa, fc)
                                fy, fw = T.simd.vdintlv(fb, fd)
                                values[u, 0] = fx
                                values[u, 1] = fy
                                values[u, 2] = fz
                                values[u, 3] = fw
                            if parts == 2:
                                i0, i1 = T.simd.vdintlv(indices[u, 0], indices[u, 1])
                                indices[u, 0] = i0
                                indices[u, 1] = i1
                            if parts == 4:
                                ia, ib = T.simd.vdintlv(indices[u, 0], indices[u, 1])
                                ic, id = T.simd.vdintlv(indices[u, 2], indices[u, 3])
                                ix, iz = T.simd.vdintlv(ia, ic)
                                iy, iw = T.simd.vdintlv(ib, id)
                                indices[u, 0] = ix
                                indices[u, 1] = iy
                                indices[u, 2] = iz
                                indices[u, 3] = iw
                            # Equal scores never swap across adjacent positions.
                            compare_swap(values, indices, u, 0, 1, mask)
                            if parts == 4:
                                compare_swap(values, indices, u, 2, 3, mask)
                            if parts >= 3:
                                compare_swap(values, indices, u, 1, 2, mask)
                                compare_swap(values, indices, u, 0, 1, mask)
                            if parts == 4:
                                compare_swap(values, indices, u, 2, 3, mask)
                                compare_swap(values, indices, u, 1, 2, mask)
                        for rank in T.serial(3, T.min(selected_blocks, candidates)):
                            for u in T.unroll(streams):
                                top = T.simd.vdupv(T.simd.vcmax(values[u, 0], mask), mask)
                                tied = T.simd.vcmp(values[u, 0], top, mask, op="eq")
                                if parts == 3:
                                    choice = T.simd.vcmin(T.simd.vsel(indices[u, 0], sentinel, tied), mask)
                                else:
                                    choice = T.simd.vsqz(indices[u, 0], tied)
                                T.simd.vsts(
                                    selected[rb * streams + u, rank], choice, one,
                                    dist="ONEPT_B32", extent=1,
                                )
                                pop = T.simd.vcmp(indices[u, 0], T.simd.vdupv(choice, mask), mask, op="eq")
                                for p in T.unroll(parts - 1):
                                    values[u, p] = T.simd.vsel(values[u, p + 1], values[u, p], pop)
                                    indices[u, p] = T.simd.vsel(indices[u, p + 1], indices[u, p], pop)
                                values[u, parts - 1] = T.simd.vsel(negative_infinity, values[u, parts - 1], pop)
                    else:
                        # With one panel the first matching lane wins every tie.
                        single = T.simd.alloc_local(streams, "float32")
                        for u in T.unroll(streams):
                            single[u] = T.simd.vld(importance[rb * streams + u, 0])
                        order = T.simd.vci(0, "int32")
                        for rank in T.serial(3, T.min(selected_blocks, candidates)):
                            for u in T.unroll(streams):
                                top = T.simd.vdupv(T.simd.vcmax(single[u], mask), mask)
                                tied = T.simd.vcmp(single[u], top, mask, op="eq")
                                idx = T.simd.vsqz(order, tied)
                                T.simd.vsts(selected[rb * streams + u, rank], idx, one, dist="ONEPT_B32", extent=1)
                                remove = T.simd.vcmp(order, T.simd.vdupv(idx, mask), mask, op="eq")
                                single[u] = T.simd.vsel(negative_infinity, single[u], remove)
            if pipeline:
                # Write complete query tiles directly with one strided MTE3 transfer.
                base = token + sid * rows
                T.copy(selected[:, :], block_indices[base : base + rows, kv_head, :])

        @T.macro
        def compute(
            q,
            k_cmp,
            block_indices,
            sid,
            token,
            end,
            position,
            kv_head,
            chunk_begin,
            request_chunks,
            reload_keys,
            q_l1,
            k_l1,
            q_l0,
            k_l0,
            scores_l0c,
            queries,
            packed_q,
            scores,
            importance,
            selected,
        ):
            if pipeline:
                count = T.min(width, request_chunks)
                T.copy(k_cmp[chunk_begin : chunk_begin + count, kv_head, :], k_l1[:count, :])
                T.copy(k_l1[:width, :], k_l0[:width, :])
                for sub in T.Pipelined(depth, num_stages=2, annotations={"enable_offset": True}):
                    with T.Stage(0):
                        prepare(q, sid, token + sub * tile, end, kv_head, queries, packed_q, q_l1)
                        T.copy(q_l1, q_l0)
                        T.gemm(q_l0, k_l0[:width, :], scores_l0c[:, :width], transpose_B=True, clear_accum=True)
                        T.dual_copy(scores_l0c[:, :width], scores[sub % 2, :, :width])
                    with T.Stage(1):
                        initialize(selected, position)
                        finish(
                            scores, sub % 2, importance, selected, block_indices,
                            sid, token + sub * tile, end, position + sub * tile, kv_head, request_chunks,
                        )
            else:
                prepare(q, sid, token, end, kv_head, queries, packed_q, q_l1)
                initialize(selected, position)
                # Incomplete key panels need no zero fill. Invalid columns
                # are masked before the maximum and never enter the sum.
                if reload_keys:
                    count = T.min(width, request_chunks)
                    T.copy(k_cmp[chunk_begin : chunk_begin + count, kv_head, :], k_l1[:count, :])
                T.copy(q_l1, q_l0)
                # Split wide N panels to stay within 128 KiB L0C.
                for panel in T.unroll((width + max_n - 1) // max_n, explicit=True):
                    offset = panel * max_n
                    cols = T.min(max_n, width - offset)
                    # L0B survives across tiles until we have to stream multiple
                    # key panels, or the cached request, head, or width changes.
                    if width > max_n or reload_keys:
                        T.copy(k_l1[offset : offset + cols, :], k_l0[:cols, :])
                    T.gemm(
                        q_l0,
                        k_l0[:cols, :],
                        scores_l0c[:, :cols],
                        transpose_B=True,
                        clear_accum=True,
                    )
                    T.dual_copy(scores_l0c[:, :cols], scores[0, :, offset : offset + cols])
                finish(
                    scores, 0, importance, selected, block_indices,
                    sid, token, end, position, kv_head, request_chunks,
                )

        return compute

    compute64 = make_compute(64)
    compute128 = make_compute(128)
    compute192 = make_compute(192)
    compute256 = make_compute(256)

    @T.prim_func
    def main(
        q: T.Tensor((tokens, heads, dim), dtype),
        k_cmp: T.Tensor((chunk_num, heads_kv, dim), dtype),
        offsets: T.Tensor((batch + 1,), "int32"),
        chunk_offsets: T.Tensor((batch + 1,), "int32"),
        token_indices: T.Tensor((tokens, 2), "int32"),
        block_indices: T.Tensor((tokens, heads_kv, selected_blocks), "int32"),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((tile * group, dim), dtype)
            k_l1 = T.alloc_l1((chunk_pad, dim), dtype)
            q_l0 = T.alloc_l0a((tile * group, dim), dtype)
            k_l0 = T.alloc_l0b((max_n, dim), dtype)
            scores_l0c = T.alloc_l0c((tile * group, max_n), "float32")
            # Each AIV stages a contiguous group of heads per query.
            # Keys bypass UB and are cached in L1 per request, head and width.
            queries = T.alloc_shared((rows * group, dim), dtype)
            packed_q = T.alloc_shared((rows * group + 1, dim), dtype)
            T.annotate_layout({packed_q: tilelang.layout.make_ascend_compact_nz_layout(packed_q)})
            scores = T.alloc_shared((slots, rows * group, chunk_pad), "float32")
            if pipeline:
                T.annotate_manual_multi_buffer(scores)
            else:
                T.annotate_buffer_versions({scores: 1})
            importance = T.alloc_shared((rows, chunk_pad), "float32")
            selected = T.alloc_shared((rows, selected_blocks), "int32")
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: 1,
                    q_l0: 1,
                    k_l0: 1,
                    scores_l0c: 1,
                    queries: 1,
                    packed_q: 1,
                    importance: 1,
                    selected: 1,
                }
            )
            cached_request = T.alloc_var("int32", init=-1)
            cached_head = T.alloc_var("int32", init=-1)
            cached_width = T.alloc_var("int32", init=0)
            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    tile_id = ((task // heads_kv) ^ (tile_bound - 1)) if longest_first else task // heads_kv
                    kv_head = task % heads_kv
                    request = T.alloc_var("int32", init=0)
                    position = T.alloc_var("int32", init=0)
                    begin = T.alloc_var("int32", init=0)
                    end = T.alloc_var("int32", init=0)
                    prefix = T.alloc_var("int32", init=0)
                    active = T.alloc_var("bool", init=False)
                    if aligned:
                        if batch == 1:
                            position = tile_id * span
                            end = tokens
                        else:
                            request = token_indices[tile_id * span, 0]
                            position = token_indices[tile_id * span, 1]
                            begin = tile_id * span - position
                            end = offsets[request + 1]
                        active = True
                    else:
                        # Pack partially filled tiles within their request.
                        # A tail must never read Q from the next request.
                        for r in T.serial(batch):
                            length = offsets[r + 1] - offsets[r]
                            tile_end = prefix + T.ceildiv(length, span)
                            if tile_id >= prefix and tile_id < tile_end:
                                request = r
                                position = span * (tile_id - prefix)
                                begin = offsets[r]
                                end = offsets[r + 1]
                                active = True
                            prefix = tile_end
                    if active:
                        token = begin + position
                        chunk_begin = begin // block_size if aligned else chunk_offsets[request]
                        request_chunks = T.ceildiv(end - begin, block_size)
                        candidates = T.min(position // block_size + 1, request_chunks)
                        if candidates <= 4:
                            # At most one block is not mandatory. With four
                            # visible blocks the priority order is 0, 2, 3, 1.
                            if not pipeline:
                                with T.SimdVF():
                                    full = T.simd.pset(32, "PAT_ALL")
                                    lanes = T.simd.vci(0, "int32")
                                    visible = T.simd.vcmps(lanes, T.cast(candidates, "int32"), full, op="lt")
                                    order = T.simd.vadds(lanes, T.int32(1), full)
                                    order = T.simd.vsel(lanes, order, T.simd.vcmps(lanes, 0, full, op="eq"))
                                    order = T.simd.vsel(
                                        T.simd.vdup(T.int32(1), "int32", full),
                                        order, T.simd.vcmps(lanes, 3, full, op="eq"),
                                    )
                                    is_four = T.simd.vcmps(
                                        T.simd.vdup(T.cast(candidates, "int32"), "int32", full),
                                        4, full, op="eq",
                                    )
                                    picked = T.simd.vsel(order, lanes, is_four)
                                    initial = T.simd.vsel(
                                        picked, T.simd.vdup(T.int32(-1), "int32", full), visible
                                    )
                                    used = T.simd.vcmps(lanes, selected_blocks, full, op="lt")
                                    for r in T.serial(rows):
                                        T.simd.vsts(selected[r, 0], initial, used, extent=selected_blocks)
                            else:
                                with T.SimtVF(threads=128):
                                    for rr, rank in T.Parallel(rows * depth, selected_blocks):
                                        if token + sid * rows * depth + rr < end:
                                            chosen = T.if_then_else(
                                                candidates == 4 and rank != 0,
                                                T.if_then_else(rank == 3, 1, rank + 1),
                                                rank,
                                            )
                                            block_indices[token + sid * rows * depth + rr, kv_head, rank] = T.if_then_else(
                                                rank < candidates, chosen, -1
                                            )
                        else:
                            width = T.ceildiv(candidates, 64) * 64
                            reload_keys = (
                                cached_request != request
                                or cached_head != kv_head
                                or cached_width != width
                            )
                            if candidates <= 64:
                                compute64(
                                    q,
                                    k_cmp,
                                    block_indices,
                                    sid,
                                    token,
                                    end,
                                    position,
                                    kv_head,
                                    chunk_begin,
                                    request_chunks,
                                    reload_keys,
                                    q_l1,
                                    k_l1,
                                    q_l0,
                                    k_l0,
                                    scores_l0c,
                                    queries,
                                    packed_q,
                                    scores,
                                    importance,
                                    selected,
                                )
                            elif candidates <= 128:
                                if chunk_pad >= 128:
                                    compute128(
                                        q,
                                        k_cmp,
                                        block_indices,
                                        sid,
                                        token,
                                        end,
                                        position,
                                        kv_head,
                                        chunk_begin,
                                        request_chunks,
                                        reload_keys,
                                        q_l1,
                                        k_l1,
                                        q_l0,
                                        k_l0,
                                        scores_l0c,
                                        queries,
                                        packed_q,
                                        scores,
                                        importance,
                                        selected,
                                    )
                            elif candidates <= 192:
                                if chunk_pad >= 256:
                                    compute192(
                                        q,
                                        k_cmp,
                                        block_indices,
                                        sid,
                                        token,
                                        end,
                                        position,
                                        kv_head,
                                        chunk_begin,
                                        request_chunks,
                                        reload_keys,
                                        q_l1,
                                        k_l1,
                                        q_l0,
                                        k_l0,
                                        scores_l0c,
                                        queries,
                                        packed_q,
                                        scores,
                                        importance,
                                        selected,
                                    )
                            else:
                                if chunk_pad >= 256:
                                    compute256(
                                        q,
                                        k_cmp,
                                        block_indices,
                                        sid,
                                        token,
                                        end,
                                        position,
                                        kv_head,
                                        chunk_begin,
                                        request_chunks,
                                        reload_keys,
                                        q_l1,
                                        k_l1,
                                        q_l0,
                                        k_l0,
                                        scores_l0c,
                                        queries,
                                        packed_q,
                                        scores,
                                        importance,
                                        selected,
                                    )
                            cached_request = request
                            cached_head = kv_head
                            cached_width = width
                        if not pipeline:
                            # A single store after every branch gives MTE3 one owner.
                            base = token + sid * rows
                            count = rows if aligned else T.max(0, T.min(rows, end - base))
                            if count > 0:
                                T.copy(selected[:count, :], block_indices[base : base + count, kv_head, :])

    return main


@functools.lru_cache(maxsize=64)
def _compile_nsa_topk_varlen_kernel(
    batch: int,
    tokens: int,
    heads: int,
    heads_kv: int,
    dim: int,
    chunk_num: int,
    selected_blocks: int,
    block_size: int,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    return tilelang.compile(
        _make_nsa_topk_varlen_kernel(
            batch,
            tokens,
            heads,
            heads_kv,
            dim,
            chunk_num,
            selected_blocks,
            block_size,
            scale,
            dtype,
            num_blocks,
        ),
        target="ascend",
        out_idx=-1,
    )


class AscendNSATopKVarlenKernel(Kernel, NSATopKFwdInterface):
    """NSA TopK for the five manifest configurations in FP16 and BF16."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: NSACall) -> str | None:
        configuration = (
            call.batch,
            call.c_seq_len,
            call.heads,
            call.heads_kv,
            call.dim,
            call.chunk_num,
            call.selected_blocks,
            call.block_size,
            call.scale,
        )
        if configuration not in _CONFIGURATIONS or call.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            return "requires one of the ten declared NSATopKVarlenFwdOp manifest calls"
        return super().refusal(call)

    def __init__(self, call: NSACall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self._compiled = _compile_nsa_topk_varlen_kernel(
            call.batch,
            call.c_seq_len,
            call.heads,
            call.heads_kv,
            call.dim,
            call.chunk_num,
            call.selected_blocks,
            call.block_size,
            call.scale,
            self.dtype_str,
            calibrated_cube_blocks(),
        )

    def forward(
        self,
        q: torch.Tensor,
        k_cmp: torch.Tensor,
        offsets: torch.Tensor,
        chunk_offsets: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> torch.Tensor:
        expected = (
            ("q", q, (self.call.c_seq_len, self.call.heads, self.call.dim), self.dtype),
            ("k_cmp", k_cmp, (self.call.chunk_num, self.call.heads_kv, self.call.dim), self.dtype),
            ("offsets", offsets, (self.call.batch + 1,), torch.int32),
            ("chunk_offsets", chunk_offsets, (self.call.batch + 1,), torch.int32),
            ("token_indices", token_indices, (self.call.c_seq_len, 2), torch.int32),
        )
        check_inputs(self, expected)
        normalized = tuple(tensor.contiguous() for _, tensor, _shape, _dtype in expected)
        return self._compiled(
            *(vector_aligned(tensor) if i < 2 else tensor for i, tensor in enumerate(normalized))
        )


register_kernel_type("NSATopKVarlenFwdOp", "ascend", AscendNSATopKVarlenKernel)
