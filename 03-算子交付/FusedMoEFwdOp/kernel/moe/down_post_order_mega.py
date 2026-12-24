"""Production hook: persistent MIX megakernel fusing MoE down + post_permute.

Only the exact ds-v3-prefill (f16/bf16) and gpt-oss-120b/20b prefill shapes
whose fused down+post was measured faster than the staged backend use this
path; every other shape falls back to the existing delegates. Requires the
patched TileLang build carrying the ScopedMix passes; when absent
``plan_down_post_mega`` returns ``None`` and the caller keeps the old path.
"""

import functools

import torch

try:
    import tilelang
    import tilelang.ascend.language as T
    import tilelang.ascend.transform as _ascend_transform
except Exception:  # pragma: no cover - tilelang unavailable
    tilelang = None
    T = None
    _ascend_transform = None

BLOCKS_AIC = 28
BLOCKS_AIV = 56

# (num_tokens, top_k, experts, hidden, ffn, dtype_name, has_bias) ->
# (G, tile_m, tile_n, tile_k, stages, ring_rows)
_CONFIGS = {
    (4096, 8, 256, 7168, 2048, "float16", False): (8, 160, 256, 256, 2, 32768),
    (4096, 8, 256, 7168, 2048, "bfloat16", False): (8, 160, 256, 256, 2, 32768),
    (4096, 4, 128, 2880, 2880, "bfloat16", True): (28, 160, 320, 192, 2, 16384),
    (1024, 4, 32, 2880, 2880, "bfloat16", True): (28, 160, 320, 192, 2, 4096),
    (4096, 8, 128, 4096, 1536, "float16", False): (14, 320, 192, 128, 4, 32768),
    (4096, 8, 128, 4096, 1536, "bfloat16", False): (14, 320, 192, 128, 4, 32768),
}

_PASS_CFG = {
    "tl.enable_auto_schedule": True,
    "tl.disable_thread_storage_sync": False,
    "tl.enable_fast_math": False,
}

_TORCH_DTYPE_NAME = {torch.float16: "float16", torch.bfloat16: "bfloat16"}
_NAME_TORCH_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def compiler_ready() -> bool:
    return _ascend_transform is not None and hasattr(_ascend_transform, "MoeRingExtract")


def _mad_k_for(tile_m: int, tile_n: int, tile_k: int) -> int:
    for mad_k in (64, 32, 16):
        if tile_k % mad_k == 0 and 2 * max(tile_m, tile_n) * mad_k <= 64 * 1024:
            return mad_k
    raise ValueError("no MAD K slice fits L0")


def _l0_versions(extent: int, mad_k: int) -> int:
    return 2 if 4 * extent * mad_k <= 64 * 1024 else 1


def plan_down_post_mega(
    num_tokens: int,
    top_k: int,
    experts: int,
    hidden: int,
    ffn: int,
    down_dtype: torch.dtype,
    has_bias: bool,
    out_dtype: torch.dtype,
):
    """Return a compiled-kernel plan key when the shape is an eligible case."""
    if not compiler_ready() or tilelang is None:
        return None
    dtype_name = _TORCH_DTYPE_NAME.get(down_dtype)
    if dtype_name is None or out_dtype is not down_dtype:
        return None
    key = (num_tokens, top_k, experts, hidden, ffn, dtype_name, bool(has_bias))
    if key not in _CONFIGS:
        return None
    return key


def make_down_post_megakernel(
    numel: int,
    experts: int,
    hidden: int,
    ffn: int,
    num_tokens: int,
    top_k: int,
    dtype: str,
    out_dtype: str,
    G: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    ring_rows: int,
    has_bias: bool,
    blocks: int = BLOCKS_AIC,
    seen_init: int = 0,
):
    assert (experts, G, blocks, tile_m, tile_n, tile_k, stages, hidden, ffn) == (
        128, 14, 28, 320, 192, 128, 4, 4096, 1536
    )
    # 240 KiB retained A, 160 KiB streaming A and 96 KiB streaming B.
    keep = 3
    stages = 2
    steps = (experts + G - 1) // G
    n_tiles = (hidden + tile_n - 1) // tile_n
    k_tiles = ffn // tile_k
    assert ffn % tile_k == 0
    mad_k = _mad_k_for(tile_m, tile_n, tile_k)
    assert tile_k % mad_k == 0
    split_m = _l0_versions(tile_m, mad_k) == 1 and tile_m % 2 == 0
    sub_m = tile_m // 2 if split_m else tile_m
    chunk = (num_tokens + BLOCKS_AIV - 1) // BLOCKS_AIV
    chunks = hidden // 64
    groups = chunks // 4
    tail = chunks % 4
    assert hidden % 64 == 0
    b_shape = (experts, hidden, ffn)

    @T.prim_func
    def megakernel(
        A: T.Tensor((numel, ffn), dtype),
        B: T.Tensor(b_shape, dtype),
        Bias: T.Tensor((experts, hidden), dtype),
        Ends: T.Tensor((experts,), "int32"),
        TopkIds: T.Tensor((num_tokens, top_k), "int32"),
        TopkW: T.Tensor((num_tokens, top_k), "float32"),
        Inv: T.Tensor((numel,), "int32"),
        ExpertOrder: T.Tensor((experts,), "int32"),
        ExpertSlot: T.Tensor((experts,), "int32"),
        Ring: T.Tensor((2, ring_rows, hidden), dtype),
        Out: T.Tensor((num_tokens, hidden), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0, "tl.moe_ring": 1})
        with T.Kernel(blocks) as bx:
            with T.Cube():
                a_keep = T.alloc_l1((tile_m, keep * tile_k), dtype)
                a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
                b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
                a_l0 = T.alloc_l0a((sub_m, mad_k), dtype)
                b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
                if split_m:
                    a_tail = T.alloc_l0a((sub_m, mad_k), dtype)
                    acc0 = T.alloc_l0c((sub_m, tile_n), "float32")
                    acc1 = T.alloc_l0c((sub_m, tile_n), "float32")
                else:
                    acc = T.alloc_l0c((tile_m, tile_n), "float32")
                T.annotate_buffer_versions(
                    {
                        a_keep: 1,
                        a_l1: stages,
                        b_l1: stages,
                        a_l0: _l0_versions(sub_m, mad_k),
                        b_l0: _l0_versions(tile_n, mad_k),
                    }
                )
                if split_m:
                    T.annotate_buffer_versions({a_tail: 1})
                expert = T.alloc_var("int32", init=0)
                group = T.alloc_var("int32", init=0)
                lanes = T.alloc_var("int32", init=0)
                lane = T.alloc_var("int32", init=0)
                for step in T.serial(steps):
                    slot = step % 2
                    T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", slot)
                    e_base = step * G
                    super_start = T.if_then_else(e_base == 0, T.int32(0), Ends[e_base - 1])
                    # 2 cores per expert in full steps, 14 in the final 2-expert step.
                    group = e_base + T.if_then_else(step == steps - 1, bx // 14, bx // 2)
                    lanes = T.if_then_else(step == steps - 1, T.int32(14), T.int32(2))
                    lane = T.if_then_else(step == steps - 1, bx % 14, bx % 2)
                    group_start = T.if_then_else(group == 0, T.int32(0), Ends[group - 1])
                    expert = ExpertOrder[group]
                    for m_tile in T.serial(T.ceildiv(Ends[group] - group_start, tile_m)):
                        T.assume(group >= 0 and group < experts)
                        T.assume(lanes > 0)
                        T.assume(lane >= 0 and lane < lanes)
                        T.assume(expert >= 0 and expert < experts)
                        row = group_start + m_tile * tile_m
                        local_row = row - super_start
                        rows = T.min(Ends[group] - row, tile_m)
                        rows0 = T.min(rows, sub_m)
                        rows1 = rows - rows0
                        T.assume(rows > 0 and rows <= tile_m)
                        T.assume(row >= 0 and row + rows <= numel)
                        T.assume(rows0 > 0 and rows0 <= sub_m)
                        T.assume(rows1 >= 0 and rows1 <= sub_m)
                        T.assume(local_row >= 0 and local_row + rows <= ring_rows)
                        T.copy(A[row : row + rows, 0 : keep * tile_k],
                               a_keep[0:rows, 0 : keep * tile_k])
                        # 14 lanes in the last step, each taking 144+144 or 160+144.
                        # Full groups retain the 10 x 192 + 128 pair schedule.
                        last = step // (steps - 1)
                        for wave in T.serial(T.ceildiv(n_tiles + 6 * last - lane, lanes)):
                            n_tile = wave * lanes + lane
                            width = tile_n - 32 * last
                            wide_tiles = 20 - 16 * last
                            trim = 64 - 48 * last
                            n_start = n_tile * width - T.max(n_tile - wide_tiles, 0) * trim
                            cols = width - trim * T.max(n_tile - wide_tiles + 1, 0) + trim * T.max(n_tile - wide_tiles, 0)
                            T.assume(n_tile >= 0 and n_tile < n_tiles + 6 * last)
                            T.assume(cols > 0 and cols <= tile_n)
                            T.assume(n_start >= 0 and n_start + cols <= hidden)
                            for ki in T.Pipelined(keep, num_stages=stages):
                                start = ki * tile_k
                                T.copy(
                                    B[expert, n_start : n_start + cols, start : start + tile_k],
                                    b_l1[0:cols, 0:tile_k],
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                                for m_slice in range(tile_k // mad_k):
                                    k_slice = m_slice * mad_k
                                    T.copy(
                                        b_l1[0:cols, k_slice : k_slice + mad_k],
                                        b_l0[0:cols, 0:mad_k],
                                    )
                                    if split_m:
                                        T.copy(
                                            a_keep[0:rows0, start + k_slice : start + k_slice + mad_k],
                                            a_l0[0:rows0, 0:mad_k],
                                        )
                                        T.gemm(
                                            a_l0[0:rows0, 0:mad_k],
                                            b_l0[0:cols, 0:mad_k],
                                            acc0[0:rows0, 0:cols],
                                            transpose_B=True,
                                            clear_accum=ki == 0 and m_slice == 0,
                                        )
                                        if rows1 > 0:
                                            T.copy(
                                                a_keep[sub_m : sub_m + rows1, start + k_slice : start + k_slice + mad_k],
                                                a_tail[0:rows1, 0:mad_k],
                                            )
                                            T.gemm(
                                                a_tail[0:rows1, 0:mad_k],
                                                b_l0[0:cols, 0:mad_k],
                                                acc1[0:rows1, 0:cols],
                                                transpose_B=True,
                                                clear_accum=ki == 0 and m_slice == 0,
                                            )
                                    else:
                                        T.copy(
                                            a_keep[0:rows, k_slice : k_slice + mad_k],
                                            a_l0[0:rows, 0:mad_k],
                                        )
                                        T.gemm(
                                            a_l0[0:rows, 0:mad_k],
                                            b_l0[0:cols, 0:mad_k],
                                            acc[0:rows, 0:cols],
                                            transpose_B=True,
                                            clear_accum=ki == 0 and m_slice == 0,
                                        )
                            for ki in T.Pipelined(k_tiles - keep, num_stages=stages):
                                start = (ki + keep) * tile_k
                                T.copy(
                                    A[row : row + rows, start : start + tile_k],
                                    a_l1[0:rows, 0:tile_k],
                                )
                                T.copy(
                                    B[expert, n_start : n_start + cols, start : start + tile_k],
                                    b_l1[0:cols, 0:tile_k],
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                                for m_slice in range(tile_k // mad_k):
                                    k_slice = m_slice * mad_k
                                    T.copy(
                                        b_l1[0:cols, k_slice : k_slice + mad_k],
                                        b_l0[0:cols, 0:mad_k],
                                    )
                                    if split_m:
                                        T.copy(
                                            a_l1[0:rows0, k_slice : k_slice + mad_k],
                                            a_l0[0:rows0, 0:mad_k],
                                        )
                                        T.gemm(
                                            a_l0[0:rows0, 0:mad_k],
                                            b_l0[0:cols, 0:mad_k],
                                            acc0[0:rows0, 0:cols],
                                            transpose_B=True,
                                            clear_accum=False,
                                        )
                                        if rows1 > 0:
                                            T.copy(
                                                a_l1[sub_m : sub_m + rows1, k_slice : k_slice + mad_k],
                                                a_tail[0:rows1, 0:mad_k],
                                            )
                                            T.gemm(
                                                a_tail[0:rows1, 0:mad_k],
                                                b_l0[0:cols, 0:mad_k],
                                                acc1[0:rows1, 0:cols],
                                                transpose_B=True,
                                                clear_accum=False,
                                            )
                                    else:
                                        T.copy(
                                            a_l1[0:rows, k_slice : k_slice + mad_k],
                                            a_l0[0:rows, 0:mad_k],
                                        )
                                        T.gemm(
                                            a_l0[0:rows, 0:mad_k],
                                            b_l0[0:cols, 0:mad_k],
                                            acc[0:rows, 0:cols],
                                            transpose_B=True,
                                            clear_accum=False,
                                        )
                            if split_m:
                                T.copy(
                                    acc0[0:rows0, 0:cols],
                                    Ring[
                                        slot,
                                        local_row : local_row + rows0,
                                        n_start : n_start + cols,
                                    ],
                                    l2_cache_ctrl="WBH_FV",
                                )
                                if rows1 > 0:
                                    T.copy(
                                        acc1[0:rows1, 0:cols],
                                        Ring[
                                            slot,
                                            local_row + sub_m : local_row + sub_m + rows1,
                                            n_start : n_start + cols,
                                        ],
                                        l2_cache_ctrl="WBH_FV",
                                    )
                            else:
                                T.copy(
                                    acc[0:rows, 0:cols],
                                    Ring[slot, local_row : local_row + rows, n_start : n_start + cols],
                                    l2_cache_ctrl="WBH_FV",
                                )
                    T.ascend_cross_core_set_flag(0, "PIPE_FIX", 4)
                    T.ascend_cross_core_wait_flag(0, "PIPE_FIX", 4)
                    T.ascend_cross_core_set_flag(2, "PIPE_FIX", 2 + slot)

            with T.Vector() as sid:
                in_row = T.alloc_shared((hidden,), dtype)
                bias_row = T.alloc_shared((hidden,), dtype)
                # 18 resident rows, plus a scratch row for the rest. Retain
                # the same 16-bit cast at each expert wave as the GM path.
                out16 = T.alloc_shared((19, hidden), out_dtype)
                acc = T.alloc_shared((hidden,), "float32")
                ids_ub = T.alloc_shared((chunk, top_k), "int32")
                w_ub = T.alloc_shared((chunk, top_k), "float32")
                inv_ub = T.alloc_shared((chunk * top_k,), "int32")
                seen = T.alloc_shared((chunk,), "int32")
                slot_ub = T.alloc_shared((experts,), "int32")
                aiv = bx * 2 + sid
                t0 = aiv * chunk
                count_tokens = T.min(chunk, T.max(num_tokens - t0, 0))
                if count_tokens > 0:
                    T.copy(
                        TopkIds[t0 : t0 + count_tokens, 0:top_k],
                        ids_ub[0:count_tokens, 0:top_k],
                    )
                    T.copy(
                        TopkW[t0 : t0 + count_tokens, 0:top_k],
                        w_ub[0:count_tokens, 0:top_k],
                    )
                    T.copy(
                        Inv[t0 * top_k : t0 * top_k + count_tokens * top_k],
                        inv_ub[0 : count_tokens * top_k],
                    )
                T.copy(ExpertSlot[0:experts], slot_ub[0:experts])
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                for si in T.serial(chunk):
                    seen[si] = T.int32(seen_init)
                T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("MTE3_S", 0)
                hit = T.alloc_var("int32", init=0)
                for step in T.serial(steps):
                    slot = step % 2
                    T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 2 + slot)
                    e_base = step * G
                    super_start = T.if_then_else(e_base == 0, T.int32(0), Ends[e_base - 1])
                    for i in T.serial(chunk):
                        if i < count_tokens:
                            hit = 0
                            for k in range(top_k):
                                eid = ids_ub[i, k]
                                slot_k = slot_ub[eid]
                                if slot_k >= e_base and slot_k < e_base + G:
                                    hit = 1
                            if hit == 1:
                                t = t0 + i
                                cache_row = T.min(i, 18)
                                T.ascend_wait_flag("MTE3_S", 0)
                                if seen[i] == 0:
                                    with T.SimdVF():
                                        full = T.simd.pset(32)
                                        z = T.simd.vdup(T.float32(0.0), "float32", full)
                                        for g in T.serial(groups):
                                            base = g * 256
                                            T.simd.vsts(acc[base], z, full)
                                            T.simd.vsts(acc[base + 64], z, full)
                                            T.simd.vsts(acc[base + 128], z, full)
                                            T.simd.vsts(acc[base + 192], z, full)
                                        if tail > 0:
                                            base_t = groups * 256
                                            for tc in range(tail):
                                                T.simd.vsts(acc[base_t + tc * 64], z, full)
                                else:
                                    if i >= 18:
                                        T.copy(Out[t, 0:hidden], out16[18, 0:hidden], l2_cache_ctrl="NOTALLOC_KEEP")
                                        T.ascend_set_flag("MTE2_V", 0)
                                        T.ascend_wait_flag("MTE2_V", 0)
                                    with T.SimdVF():
                                        full = T.simd.pset(32)
                                        for g in T.serial(groups):
                                            base = g * 256
                                            a0 = T.simd.vcvt(
                                                T.simd.vld(out16[cache_row, base], dist="UNPK_B16"),
                                                "float32", part=0,
                                            )
                                            a1 = T.simd.vcvt(
                                                T.simd.vld(out16[cache_row, base + 64], dist="UNPK_B16"),
                                                "float32", part=0,
                                            )
                                            a2 = T.simd.vcvt(
                                                T.simd.vld(out16[cache_row, base + 128], dist="UNPK_B16"),
                                                "float32", part=0,
                                            )
                                            a3 = T.simd.vcvt(
                                                T.simd.vld(out16[cache_row, base + 192], dist="UNPK_B16"),
                                                "float32", part=0,
                                            )
                                            T.simd.vsts(acc[base], a0, full)
                                            T.simd.vsts(acc[base + 64], a1, full)
                                            T.simd.vsts(acc[base + 128], a2, full)
                                            T.simd.vsts(acc[base + 192], a3, full)
                                        if tail > 0:
                                            base_t = groups * 256
                                            for tc in range(tail):
                                                at = T.simd.vcvt(
                                                    T.simd.vld(
                                                        out16[cache_row, base_t + tc * 64], dist="UNPK_B16"
                                                    ),
                                                    "float32", part=0,
                                                )
                                                T.simd.vsts(acc[base_t + tc * 64], at, full)
                                for k in range(top_k):
                                    eid = ids_ub[i, k]
                                    slot_k = slot_ub[eid]
                                    if slot_k >= e_base and slot_k < e_base + G:
                                        local = inv_ub[i * top_k + k] - super_start
                                        w = w_ub[i, k]
                                        T.ascend_wait_flag("V_MTE2", 0)
                                        T.copy(
                                            Ring[slot, local, 0:hidden],
                                            in_row,
                                            l2_cache_ctrl="NOTALLOC_KEEP",
                                        )
                                        if has_bias:
                                            T.copy(Bias[eid, 0:hidden], bias_row)
                                        T.ascend_set_flag("MTE2_V", 0)
                                        T.ascend_wait_flag("MTE2_V", 0)
                                        with T.SimdVF():
                                            full = T.simd.pset(32)
                                            wv = T.simd.vdup(w, "float32", full)
                                            areg = T.simd.alloc_local(4, "float32")
                                            for g in T.serial(groups):
                                                base = g * 256
                                                c0 = T.simd.vcvt(
                                                    T.simd.vld(in_row[base], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                c1 = T.simd.vcvt(
                                                    T.simd.vld(in_row[base + 64], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                c2 = T.simd.vcvt(
                                                    T.simd.vld(in_row[base + 128], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                c3 = T.simd.vcvt(
                                                    T.simd.vld(in_row[base + 192], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                if has_bias:
                                                    b0 = T.simd.vcvt(
                                                        T.simd.vld(bias_row[base], dist="UNPK_B16"),
                                                        "float32", part=0,
                                                    )
                                                    b1 = T.simd.vcvt(
                                                        T.simd.vld(bias_row[base + 64], dist="UNPK_B16"),
                                                        "float32", part=0,
                                                    )
                                                    b2 = T.simd.vcvt(
                                                        T.simd.vld(bias_row[base + 128], dist="UNPK_B16"),
                                                        "float32", part=0,
                                                    )
                                                    b3 = T.simd.vcvt(
                                                        T.simd.vld(bias_row[base + 192], dist="UNPK_B16"),
                                                        "float32", part=0,
                                                    )
                                                    c0 = T.simd.vadd(c0, b0, full)
                                                    c1 = T.simd.vadd(c1, b1, full)
                                                    c2 = T.simd.vadd(c2, b2, full)
                                                    c3 = T.simd.vadd(c3, b3, full)
                                                areg[0] = T.simd.vld(acc[base])
                                                areg[1] = T.simd.vld(acc[base + 64])
                                                areg[2] = T.simd.vld(acc[base + 128])
                                                areg[3] = T.simd.vld(acc[base + 192])
                                                T.simd.vmula(areg[0], c0, wv, full)
                                                T.simd.vmula(areg[1], c1, wv, full)
                                                T.simd.vmula(areg[2], c2, wv, full)
                                                T.simd.vmula(areg[3], c3, wv, full)
                                                T.simd.vsts(acc[base], areg[0], full)
                                                T.simd.vsts(acc[base + 64], areg[1], full)
                                                T.simd.vsts(acc[base + 128], areg[2], full)
                                                T.simd.vsts(acc[base + 192], areg[3], full)
                                            if tail > 0:
                                                base_t = groups * 256
                                                areg_t = T.simd.alloc_local(1, "float32")
                                                for tc in range(tail):
                                                    ct = T.simd.vcvt(
                                                        T.simd.vld(
                                                            in_row[base_t + tc * 64],
                                                            dist="UNPK_B16",
                                                        ),
                                                        "float32", part=0,
                                                    )
                                                    if has_bias:
                                                        bt = T.simd.vcvt(
                                                            T.simd.vld(
                                                                bias_row[base_t + tc * 64],
                                                                dist="UNPK_B16",
                                                            ),
                                                            "float32", part=0,
                                                        )
                                                        ct = T.simd.vadd(ct, bt, full)
                                                    areg_t[0] = T.simd.vld(acc[base_t + tc * 64])
                                                    T.simd.vmula(areg_t[0], ct, wv, full)
                                                    T.simd.vsts(
                                                        acc[base_t + tc * 64], areg_t[0], full
                                                    )
                                        T.ascend_set_flag("V_MTE2", 0)
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    for g in T.serial(groups):
                                        base = g * 256
                                        a0 = T.simd.vld(acc[base])
                                        a1 = T.simd.vld(acc[base + 64])
                                        a2 = T.simd.vld(acc[base + 128])
                                        a3 = T.simd.vld(acc[base + 192])
                                        o0 = T.simd.vcvt(a0, out_dtype, part=0)
                                        o1 = T.simd.vcvt(a1, out_dtype, part=0)
                                        o2 = T.simd.vcvt(a2, out_dtype, part=0)
                                        o3 = T.simd.vcvt(a3, out_dtype, part=0)
                                        T.simd.vsts(out16[cache_row, base], o0, full, dist="PK_B32")
                                        T.simd.vsts(out16[cache_row, base + 64], o1, full, dist="PK_B32")
                                        T.simd.vsts(out16[cache_row, base + 128], o2, full, dist="PK_B32")
                                        T.simd.vsts(out16[cache_row, base + 192], o3, full, dist="PK_B32")
                                    if tail > 0:
                                        base_t = groups * 256
                                        for tc in range(tail):
                                            at = T.simd.vld(acc[base_t + tc * 64])
                                            ot = T.simd.vcvt(at, out_dtype, part=0)
                                            T.simd.vsts(
                                                out16[cache_row, base_t + tc * 64], ot, full, dist="PK_B32"
                                            )
                                T.ascend_set_flag("V_MTE3", 0)
                                T.ascend_wait_flag("V_MTE3", 0)
                                if i >= 18:
                                    T.copy(out16[18, 0:hidden], Out[t, 0:hidden], l2_cache_ctrl="WBH_FV")
                                T.ascend_set_flag("MTE3_S", 0)
                                if seen[i] == 0:
                                    seen[i] = 1
                    T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 5)
                    T.ascend_cross_core_wait_flag(0, "PIPE_MTE3", 5)
                    if step + 2 < steps:
                        T.ascend_cross_core_set_flag(2, "PIPE_MTE3", slot)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("MTE3_S", 0)
                if count_tokens > 0:
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(out16[0:T.min(count_tokens, 18), 0:hidden],
                           Out[t0 : t0 + T.min(count_tokens, 18), 0:hidden], l2_cache_ctrl="WBH_FV")
    return megakernel


_PROGRAM_CACHE = {}
_RING_CACHE = {}
_DUMMY_BIAS_CACHE = {}


def _get_program(key):
    prog = _PROGRAM_CACHE.get(key)
    if prog is not None:
        return prog
    num_tokens, top_k, experts, hidden, ffn, dtype_name, has_bias = key
    G, tm, tn, tk, st, ring_rows = _CONFIGS[key]
    func = make_down_post_megakernel(
        num_tokens * top_k, experts, hidden, ffn, num_tokens, top_k,
        dtype=dtype_name, out_dtype=dtype_name,
        G=G, tile_m=tm, tile_n=tn, tile_k=tk, stages=st, ring_rows=ring_rows,
        has_bias=has_bias,
    )
    prog = tilelang.compile(func, target="ascend", out_idx=[], pass_configs=_PASS_CFG)
    _PROGRAM_CACHE[key] = prog
    return prog


def _get_ring(key, device):
    num_tokens, top_k, experts, hidden, ffn, dtype_name, has_bias = key
    _, _, _, _, _, ring_rows = _CONFIGS[key]
    dtype = _NAME_TORCH_DTYPE[dtype_name]
    rk = (str(device), dtype, ring_rows, hidden)
    ring = _RING_CACHE.get(rk)
    if ring is None:
        ring = torch.empty((2, ring_rows, hidden), dtype=dtype, device=device)
        _RING_CACHE[rk] = ring
    return ring


def _get_dummy_bias(key, device):
    num_tokens, top_k, experts, hidden, ffn, dtype_name, has_bias = key
    dtype = _NAME_TORCH_DTYPE[dtype_name]
    bk = (str(device), dtype, experts, hidden)
    bias = _DUMMY_BIAS_CACHE.get(bk)
    if bias is None:
        bias = torch.empty((experts, hidden), dtype=dtype, device=device)
        _DUMMY_BIAS_CACHE[bk] = bias
    return bias


def run_down_post_mega(
    key,
    activated: torch.Tensor,
    w_down: torch.Tensor,
    ends: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    inverse_indices: torch.Tensor,
    output: torch.Tensor,
    b_down: torch.Tensor | None = None,
):
    num_tokens, top_k, experts, hidden, ffn, dtype_name, has_bias = key
    dtype = _NAME_TORCH_DTYPE[dtype_name]
    device = activated.device
    if activated.shape != (num_tokens * top_k, ffn) or activated.dtype is not dtype:
        raise ValueError("activated shape/dtype does not match the mega plan")
    if w_down.shape != (experts, hidden, ffn) or w_down.dtype is not dtype:
        raise ValueError("w_down shape/dtype does not match the mega plan")
    if output.shape != (num_tokens, hidden) or output.dtype is not dtype:
        raise ValueError("output shape/dtype does not match the mega plan")
    if ends.dtype is not torch.int32 or topk_ids.dtype is not torch.int32:
        raise ValueError("ends/topk_ids must be int32")
    if topk_weights.dtype is not torch.float32 or inverse_indices.dtype is not torch.int32:
        raise ValueError("topk_weights/inverse_indices dtype mismatch")
    if (
        not activated.is_contiguous()
        or not w_down.is_contiguous()
        or not ends.is_contiguous()
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
        or not inverse_indices.is_contiguous()
        or not output.is_contiguous()
    ):
        raise ValueError("mega down+post requires contiguous tensors")
    if has_bias:
        if b_down is None or b_down.shape != (experts, hidden) or b_down.dtype is not dtype:
            raise ValueError("b_down does not match the mega plan")
        bias = b_down
    else:
        bias = _get_dummy_bias(key, device)
    prog = _get_program(key)
    ring = _get_ring(key, device)
    prog(
        activated, w_down, bias, ends,
        topk_ids, topk_weights, inverse_indices, ring, output,
    )
    return output
