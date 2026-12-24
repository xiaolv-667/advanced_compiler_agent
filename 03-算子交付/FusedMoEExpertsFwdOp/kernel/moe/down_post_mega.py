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
    (512, 8, 256, 7168, 2048, "float16", False): (256, 128, 256, 256, 2, 4096),
    (512, 8, 256, 7168, 2048, "bfloat16", False): (256, 128, 256, 256, 2, 4096),
    (512, 8, 128, 4096, 1536, "float16", False): (128, 64, 256, 256, 3, 4096),
    (512, 8, 128, 4096, 1536, "bfloat16", False): (128, 64, 256, 256, 3, 4096),
    (4096, 8, 256, 7168, 2048, "float16", False): (8, 160, 256, 256, 2, 32768),
    (4096, 8, 256, 7168, 2048, "bfloat16", False): (8, 160, 256, 256, 2, 32768),
    (4096, 4, 128, 2880, 2880, "bfloat16", True): (28, 176, 320, 192, 2, 16384),
    (1024, 4, 32, 2880, 2880, "bfloat16", True): (28, 192, 320, 192, 2, 4096),
    (4096, 8, 128, 4096, 1536, "float16", False): (14, 320, 192, 128, 4, 32768),
    (4096, 8, 128, 4096, 1536, "bfloat16", False): (14, 320, 192, 128, 4, 32768),
}
# Skewed/grouped routing (scale != 1) needs larger ring_rows and tile_m.
_SKEW_CONFIGS = {
    (4096, 8, 256, 7168, 2048, "float16", False): (8, 256, 256, 256, 2, 32768),
    (4096, 8, 256, 7168, 2048, "bfloat16", False): (8, 256, 256, 256, 2, 32768),
}
# A/B (2026-12-22): NORMAL_PREF for skewed B caused L2 thrash (ds 16.9→21.9ms);
# keep streaming NOTALLOC_KEEP for weights, cache reuse is not worthwhile here.
_SKEW_B_L2_CTRL = "NOTALLOC_KEEP"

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


def _decode_columns(dtype: str, scale: float, experts: int, hidden: int, ffn: int):
    # Qwen: 7+7+2 full column tiles. DS/Kimi: 14+14, leaving fourteen tiles
    # after the last barrier. Reduce Top-8 in its original order before casting.
    sparse = experts == 256
    band = 3584 if sparse else 1792
    steps = 2 if sparse else 3
    tm = 128 if sparse else 64
    @T.prim_func
    def decode(
        A: T.Tensor((4096, ffn), dtype),
        B: T.Tensor((experts, hidden, ffn), dtype),
        Bias: T.Tensor((experts, hidden), dtype),
        Ends: T.Tensor((experts,), "int32"),
        TopkIds: T.Tensor((512, 8), "int32"),
        TopkW: T.Tensor((512, 8), "float32"),
        Inv: T.Tensor((4096,), "int32"),
        Ring: T.Tensor((2, 4096, hidden), dtype),
        Out: T.Tensor((512, hidden), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0, "tl.moe_ring": 1})
        with T.Kernel(28) as bx:
            with T.Cube():
                a1 = T.alloc_l1((tm, 256), dtype)
                b1 = T.alloc_l1((256, 256), dtype)
                a0 = T.alloc_l0a((tm, 64), dtype)
                b0 = T.alloc_l0b((256, 64), dtype)
                acc = T.alloc_l0c((tm, 256), "float32")
                T.annotate_buffer_versions({a1: 2 if sparse else 3, b1: 2 if sparse else 3, a0: 2, b0: 2})
                if sparse:
                    rem = T.alloc_var("int32", init=bx)
                    prior = T.alloc_var("int32", init=0)
                expert = T.alloc_var("int32", init=0)
                col = T.alloc_var("int32", init=0)
                for step in T.serial(steps):
                    slot = step % 2
                    T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", slot)
                    if sparse:
                        # Each core walks the packed list of actual tiles. Empty
                        # experts consume no wave; split hot groups into M tiles.
                        nt = 14
                        for g in T.serial(256):
                            end = Ends[g]
                            tiles = T.ceildiv(end - prior, tm) * nt
                            for lane in T.serial(T.ceildiv(tiles - rem, 28)):
                                t = lane * 28 + rem
                                row = prior + (t // nt) * tm
                                rows = T.min(end - row, tm)
                                col = step * band + (t % nt) * 256
                                T.assume(col >= 0 and col + 256 <= hidden)
                                T.assume(rows > 0 and rows <= tm)
                                T.assume(row >= 0 and row + rows <= 4096)
                                for ki in T.Pipelined(8, num_stages=2):
                                    k = ki * 256
                                    T.copy(A[row:row+rows, k:k+256], a1[0:rows, :])
                                    T.copy(B[g, col:col+256, k:k+256], b1, l2_cache_ctrl="NOTALLOC_CLEAN")
                                    for sk in range(4):
                                        T.copy(a1[0:rows, sk*64:sk*64+64], a0[0:rows, :])
                                        T.copy(b1[:, sk*64:sk*64+64], b0)
                                        T.gemm(a0[0:rows, :], b0, acc[0:rows, :],
                                               transpose_B=True, clear_accum=ki == 0 and sk == 0)
                                T.copy(acc[0:rows, :], Ring[slot, row:row+rows, col:col+256],
                                       l2_cache_ctrl="WBH_FV")
                            rem = (rem + 28 - tiles % 28) % 28
                            prior = end
                    else:
                        for wave in T.serial(T.if_then_else(step < 2, T.int32(32), T.ceildiv(256 - bx, 28))):
                            tile = wave * 28 + bx
                            expert = T.if_then_else(step < 2, tile // 7, tile // 2)
                            col = T.if_then_else(step < 2, step * 1792 + (tile % 7) * 256, 3584 + (tile % 2) * 256)
                            T.assume(expert >= 0 and expert < 128)
                            T.assume(col >= 0 and col + 256 <= 4096)
                            first = T.if_then_else(expert == 0, T.int32(0), Ends[expert - 1])
                            for part in T.serial(T.ceildiv(Ends[expert] - first, 64)):
                                row = first + part * 64
                                rows = T.min(Ends[expert] - row, 64)
                                T.assume(rows > 0 and rows <= 64)
                                T.assume(row >= 0 and row + rows <= 4096)
                                for ki in T.Pipelined(6, num_stages=3):
                                    k = ki * 256
                                    T.copy(A[row:row+rows, k:k+256], a1[0:rows, :])
                                    T.copy(B[expert, col:col+256, k:k+256], b1, l2_cache_ctrl="NOTALLOC_CLEAN")
                                    for sk in range(4):
                                        T.copy(a1[0:rows, sk*64:sk*64+64], a0[0:rows, :])
                                        T.copy(b1[:, sk*64:sk*64+64], b0)
                                        T.gemm(a0[0:rows, :], b0, acc[0:rows, :],
                                               transpose_B=True, clear_accum=ki == 0 and sk == 0)
                                T.copy(acc[0:rows, :], Ring[slot, row:row+rows, col:col+256],
                                       l2_cache_ctrl="WBH_FV")
                    T.ascend_cross_core_set_flag(0, "PIPE_FIX", 4)
                    T.ascend_cross_core_wait_flag(0, "PIPE_FIX", 4)
                    T.ascend_cross_core_set_flag(2, "PIPE_FIX", 2 + slot)

            with T.Vector() as sid:
                data = T.alloc_shared((8, band), dtype)
                out = T.alloc_shared((band,), dtype)
                indices = T.alloc_shared((80,), "int32")
                weights = T.alloc_shared((10, 8), "float32")
                lo = (bx * 2 + sid) * 10
                count = T.max(0, T.min(10, 512 - lo))
                if count > 0:
                    T.copy(Inv[lo*8:(lo+count)*8], indices[0:count*8])
                    T.copy(TopkW[lo:lo+count, :], weights[0:count, :])
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("MTE3_V", 0)
                for step in T.serial(steps):
                    slot = step % 2
                    T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 2 + slot)
                    begin = step * band
                    width = T.min(band, hidden - begin)
                    for i in T.serial(count):
                        T.ascend_wait_flag("V_MTE2", 0)
                        for j in T.serial(8):
                            source = indices[i*8+j]
                            T.copy(Ring[slot, source, begin:begin+width], data[j, 0:width],
                                   l2_cache_ctrl="NOTALLOC_KEEP")
                        T.ascend_set_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE3_V", 0)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            w = T.simd.alloc_local(8, "float32")
                            for j in T.unroll(8, explicit=True):
                                w[j] = T.simd.vdup(weights[i, j], "float32", full)
                            total = T.simd.alloc_local(1, "float32")
                            for v in T.serial(width // 64):
                                c = v * 64
                                x = T.simd.vcvt(T.simd.vld(data[0, c], dist="UNPK_B16"), "float32", part=0)
                                total[0] = T.simd.vmul(x, w[0], full)
                                for j in T.unroll(7, explicit=True):
                                    y = T.simd.vcvt(T.simd.vld(data[j+1, c], dist="UNPK_B16"), "float32", part=0)
                                    T.simd.vmula(total[0], y, w[j+1], full)
                                if scale != 1.0:
                                    total[0] = T.simd.vmuls(total[0], T.float32(scale), full)
                                dst = T.simd.vcvt(total[0], dtype, part=0)
                                T.simd.vsts(out[c], dst, full, dist="PK_B32")
                        T.ascend_set_flag("V_MTE2", 0)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(out[0:width], Out[lo+i, begin:begin+width], l2_cache_ctrl="WBH_FV")
                        T.ascend_set_flag("MTE3_V", 0)
                    T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 5)
                    T.ascend_cross_core_wait_flag(0, "PIPE_MTE3", 5)
                    if step + 2 < steps:
                        T.ascend_cross_core_set_flag(2, "PIPE_MTE3", slot)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("MTE3_V", 0)
    return decode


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
    scale: float = 1.0,
    b_load_l2_ctrl: str = "NOTALLOC_KEEP",
):
    if (num_tokens, top_k, has_bias) == (512, 8, False) and (experts, hidden, ffn) in (
        (128, 4096, 1536), (256, 7168, 2048)
    ):
        return _decode_columns(dtype, scale, experts, hidden, ffn)
    steps = (experts + G - 1) // G
    # DS Experts prefill only. 280 KiB of retained A plus 208 KiB of
    # double-buffered A/B operands leave 24 KiB free in L1.
    retain = (
        not has_bias and (num_tokens, top_k, experts, hidden, ffn) == (4096, 8, 256, 7168, 2048)
        and (G, blocks, tile_m, tile_n, tile_k, stages) == (8, 28, 160, 256, 256, 2)
    )
    width = 4 if retain else 1
    keep = 7 if retain else 0
    tile_k = 128 if retain else tile_k
    n_tiles = (hidden + width * tile_n - 1) // (width * tile_n)
    k_tiles = ffn // tile_k
    assert ffn % tile_k == 0
    mad_k = _mad_k_for(tile_m, tile_n, tile_k)
    assert tile_k % mad_k == 0
    split_m = _l0_versions(tile_m, mad_k) == 1 and tile_m % 2 == 0
    sub_m = tile_m // 2 if split_m else tile_m
    # GPT prefill has nine whole 320-column tiles. Reuse each L0A slice
    # across two independent B buffers and keep the 64-column tail double buffered.
    split_n = (
        has_bias and dtype == "bfloat16" and (num_tokens, top_k, experts) in ((1024, 4, 32), (4096, 4, 128))
        and (hidden, ffn, tile_m, tile_n, tile_k) == (2880, 2880, 176 if experts == 128 else 192, 320, 192)
    )
    n0 = 256 if split_n else tile_n
    # Retain 384 columns only for 120B. 20B keeps the same expert groups.
    gpt_keep = split_n and experts == 128
    gpt_tiles = 2
    gpt120 = gpt_keep and (G, blocks, stages) == (28, 28, 2)
    gpt20 = split_n and experts == 32 and (G, blocks, stages) == (28, 28, 2)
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
        Ring: T.Tensor((2, ring_rows, hidden), dtype),
        Out: T.Tensor((num_tokens, hidden), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0, "tl.moe_ring": 1})
        with T.Kernel(blocks) as bx:
            with T.Cube():
                if retain:
                    a_keep = T.alloc_l1((tile_m, keep * tile_k), dtype)
                    T.annotate_buffer_versions({a_keep: 1})
                a_l1 = T.alloc_l1((tile_m, 3 * tile_k if gpt20 else (2 * tile_k if gpt120 else tile_k)), dtype)
                b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
                a_l0 = T.alloc_l0a((sub_m, mad_k), dtype)
                b_l0 = T.alloc_l0b((n0, mad_k), dtype)
                if split_n:
                    if gpt_keep:
                        gpt_a = T.alloc_l1((tile_m, gpt_tiles * tile_k), dtype)
                        T.annotate_buffer_versions({gpt_a: 1})
                    b_tail = T.alloc_l0b((64, mad_k), dtype)
                    acc_head = T.alloc_l0c((tile_m, n0), "float32")
                    acc_tail = T.alloc_l0c((tile_m, 64), "float32")
                    T.annotate_buffer_versions({b_tail: 2})
                elif split_m:
                    acc0 = T.alloc_l0c((sub_m, tile_n), "float32")
                    acc1 = T.alloc_l0c((sub_m, tile_n), "float32")
                else:
                    acc = T.alloc_l0c((tile_m, tile_n), "float32")
                T.annotate_buffer_versions(
                    {
                        a_l1: 1 if gpt20 or gpt120 else stages,
                        b_l1: stages,
                        a_l0: _l0_versions(sub_m, mad_k),
                        b_l0: _l0_versions(tile_n, mad_k),
                    }
                )
                total = T.alloc_var("int32", init=0)
                tile = T.alloc_var("int32", init=0)
                group = T.alloc_var("int32", init=0)
                g_base = T.alloc_var("int32", init=0)
                g_tiles = T.alloc_var("int32", init=0)
                rem = T.alloc_var("int32", init=0)
                for step in T.serial(steps):
                    slot = step % 2
                    T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", slot)
                    e_base = step * G
                    super_start = T.if_then_else(e_base == 0, T.int32(0), Ends[e_base - 1])
                    total = 0
                    for gi in range(G):
                        if e_base + gi < experts:
                            eg = e_base + gi
                            g_start = T.if_then_else(eg == 0, T.int32(0), Ends[eg - 1])
                            total = total + T.ceildiv(Ends[eg] - g_start, tile_m)
                    # Use 14 columns of work per expert in the short final group.
                    last = step // 4 if gpt120 else 0
                    step_tiles = (9 + 5 * step) if gpt20 else n_tiles + 5 * last
                    total = total * step_tiles
                    if gpt_keep:
                        tile = total * bx // blocks
                        total = total * (bx + 1) // blocks
                    else:
                        tile = bx
                    group = e_base
                    g_base = 0
                    g_tiles = T.ceildiv(Ends[e_base] - super_start, tile_m) * step_tiles
                    while tile < total:
                        while tile >= g_base + g_tiles:
                            g_base = g_base + g_tiles
                            group = group + 1
                            prev_g = T.if_then_else(group == 0, T.int32(0), Ends[group - 1])
                            g_tiles = T.ceildiv(Ends[group] - prev_g, tile_m) * step_tiles
                        rem = tile - g_base
                        m_tile = rem // step_tiles
                        n_tile = rem % step_tiles
                        group_start = T.if_then_else(group == 0, T.int32(0), Ends[group - 1])
                        row = group_start + m_tile * tile_m
                        local_row = row - super_start
                        rows = T.min(Ends[group] - row, tile_m)
                        rows0 = T.min(rows, sub_m)
                        rows1 = rows - rows0
                        if gpt_keep:
                            T.assume(group >= 0 and group < experts)
                            if has_bias:
                                # A contains every route packed in exclusive-end order.
                                T.assume(rows > 0)
                                T.assume(row >= 0)
                                T.assume(rows <= tile_m)
                                T.assume(row + rows <= numel)
                            else:
                                T.assume(rows > 0 and rows <= tile_m)
                            T.assume(rows0 > 0 and rows0 <= sub_m)
                            T.assume(rows1 >= 0 and rows1 <= sub_m)
                            T.assume(local_row >= 0 and local_row + rows <= ring_rows)
                            # Stop at either the end of this M tile or this core's range.
                            span = T.min(step_tiles - n_tile, total - tile)
                            T.assume(span > 0 and span <= step_tiles)
                            T.copy(A[row : row + rows, 0 : gpt_tiles * tile_k],
                                   gpt_a[0:rows, 0 : gpt_tiles * tile_k])
                            for j in T.serial(span):
                                # Distribute six 224- and eight 192-column tiles evenly over each expert.
                                u = n_tile + j
                                extra = (u * 3) // 7
                                col = (1 - last) * u * tile_n + last * (u * 192 + extra * 32)
                                cols = tile_n - last * (128 - ((u + 1) * 3 // 7 - extra) * 32)
                                head = T.min(cols, n0)
                                T.assume(cols >= 192 and cols <= tile_n)
                                T.assume(col >= 0 and col + cols <= hidden)
                                for ki in T.Pipelined(gpt_tiles, num_stages=stages):
                                    start = ki * tile_k
                                    T.copy(
                                        B[group, col : col + cols, start : start + tile_k],
                                        b_l1[0:cols, :], l2_cache_ctrl=b_load_l2_ctrl,
                                    )
                                    for m_slice in range(tile_k // mad_k):
                                        k_slice = m_slice * mad_k
                                        T.copy(gpt_a[0:rows, start + k_slice : start + k_slice + mad_k], a_l0[0:rows, :])
                                        T.copy(b_l1[0:head, k_slice : k_slice + mad_k], b_l0[0:head, :])
                                        T.gemm(
                                            a_l0[0:rows, :], b_l0[0:head, :], acc_head[0:rows, 0:head],
                                            transpose_B=True, clear_accum=ki == 0 and m_slice == 0,
                                        )
                                        if last == 0:
                                            T.copy(b_l1[n0:tile_n, k_slice : k_slice + mad_k], b_tail)
                                            T.gemm(
                                                a_l0[0:rows, :], b_tail, acc_tail[0:rows, :],
                                                transpose_B=True, clear_accum=ki == 0 and m_slice == 0,
                                            )
                                for ki in T.Pipelined(k_tiles - gpt_tiles, num_stages=stages):
                                    start = (ki + gpt_tiles) * tile_k
                                    if gpt120:
                                        # Twelve complete K tiles and one final 192-column tile.
                                        if ki % 2 == 0:
                                            take = T.min(2 * tile_k, ffn - start)
                                            T.assume(take > 0 and take <= 2 * tile_k)
                                            T.assume(start + take <= ffn)
                                            T.copy(A[row : row + rows, start : start + take], a_l1[0:rows, 0:take])
                                    else:
                                        T.copy(A[row : row + rows, start : start + tile_k], a_l1[0:rows, :])
                                    T.copy(
                                        B[group, col : col + cols, start : start + tile_k],
                                        b_l1[0:cols, :], l2_cache_ctrl=b_load_l2_ctrl,
                                    )
                                    for m_slice in range(tile_k // mad_k):
                                        k_slice = m_slice * mad_k
                                        pos = ki % 2 * tile_k + k_slice if gpt120 else k_slice
                                        T.copy(a_l1[0:rows, pos : pos + mad_k], a_l0[0:rows, :])
                                        T.copy(b_l1[0:head, k_slice : k_slice + mad_k], b_l0[0:head, :])
                                        T.gemm(
                                            a_l0[0:rows, :], b_l0[0:head, :], acc_head[0:rows, 0:head],
                                            transpose_B=True, clear_accum=False,
                                        )
                                        if last == 0:
                                            T.copy(b_l1[n0:tile_n, k_slice : k_slice + mad_k], b_tail)
                                            T.gemm(
                                                a_l0[0:rows, :], b_tail, acc_tail[0:rows, :],
                                                transpose_B=True, clear_accum=False,
                                            )
                                T.copy(
                                    acc_head[0:rows, 0:head],
                                    Ring[slot, local_row : local_row + rows, col : col + head],
                                    l2_cache_ctrl="WBH_FV",
                                )
                                if last == 0:
                                    T.copy(
                                        acc_tail[0:rows, :],
                                        Ring[slot, local_row : local_row + rows, col + n0 : col + tile_n],
                                        l2_cache_ctrl="WBH_FV",
                                    )
                            tile = tile + span
                        else:
                            if retain:
                                T.assume(group >= 0 and group < experts)
                                T.assume(rows > 0)
                                T.assume(rows <= tile_m)
                                T.assume(row >= 0)
                                T.assume(row + rows <= numel)
                                T.assume(local_row >= 0 and local_row + rows <= ring_rows)
                                T.copy(A[row : row + rows, 0 : keep * tile_k], a_keep[0:rows, 0 : keep * tile_k])
                                for wave in T.serial(width):
                                    n_start = (n_tile * width + wave) * tile_n
                                    T.assume(n_start >= 0 and n_start + tile_n <= hidden)
                                    for ki in T.Pipelined(keep, num_stages=stages):
                                        start = ki * tile_k
                                        T.copy(
                                            B[group, n_start : n_start + tile_n, start : start + tile_k],
                                            b_l1, l2_cache_ctrl=b_load_l2_ctrl,
                                        )
                                        for m_slice in range(tile_k // mad_k):
                                            k_slice = m_slice * mad_k
                                            T.copy(b_l1[:, k_slice : k_slice + mad_k], b_l0)
                                            T.copy(
                                                a_keep[0:rows, start + k_slice : start + k_slice + mad_k],
                                                a_l0[0:rows, :],
                                            )
                                            T.gemm(
                                                a_l0[0:rows, :], b_l0, acc[0:rows, :],
                                                transpose_B=True, clear_accum=ki == 0 and m_slice == 0,
                                            )
                                    for ki in T.Pipelined(k_tiles - keep, num_stages=stages):
                                        start = (ki + keep) * tile_k
                                        T.copy(A[row : row + rows, start : start + tile_k], a_l1[0:rows, :])
                                        T.copy(
                                            B[group, n_start : n_start + tile_n, start : start + tile_k],
                                            b_l1, l2_cache_ctrl=b_load_l2_ctrl,
                                        )
                                        for m_slice in range(tile_k // mad_k):
                                            k_slice = m_slice * mad_k
                                            T.copy(b_l1[:, k_slice : k_slice + mad_k], b_l0)
                                            T.copy(
                                                a_l1[0:rows, k_slice : k_slice + mad_k],
                                                a_l0[0:rows, :],
                                            )
                                            T.gemm(
                                                a_l0[0:rows, :], b_l0, acc[0:rows, :],
                                                transpose_B=True, clear_accum=False,
                                            )
                                    T.copy(
                                        acc[0:rows, :],
                                        Ring[slot, local_row : local_row + rows, n_start : n_start + tile_n],
                                        l2_cache_ctrl="WBH_FV",
                                    )
                            else:
                                n_start = n_tile * tile_n
                                cols = T.min(hidden - n_start, tile_n)
                                if gpt20:
                                    # Each final expert has six 224- and eight 192-column tiles.
                                    # Stagger wider tiles so the same core does not get two.
                                    u = (n_tile + (group % 4 // 2) * 6) % 14
                                    n_start = (1 - step) * n_tile * tile_n + step * (u * 192 + T.min(u, 6) * 32)
                                    cols = tile_n - step * (96 + 32 * T.min(u // 6, 1))
                                    T.assume(cols >= 192 and cols <= tile_n)
                                    head = T.min(cols, n0)
                                else:
                                    head = n0
                                T.assume(group >= 0 and group < experts)
                                if has_bias:
                                    # A contains every route packed in exclusive-end order.
                                    T.assume(rows > 0)
                                    T.assume(row >= 0)
                                    T.assume(rows <= tile_m)
                                    T.assume(row + rows <= numel)
                                else:
                                    T.assume(rows > 0 and rows <= tile_m)
                                T.assume(rows0 > 0 and rows0 <= sub_m)
                                T.assume(rows1 >= 0 and rows1 <= sub_m)
                                T.assume(local_row >= 0 and local_row + rows <= ring_rows)
                                T.assume(n_start >= 0 and n_start + cols <= hidden)
                                for ki in T.Pipelined(k_tiles, num_stages=stages):
                                    start = ki * tile_k
                                    if gpt20:
                                        # A single 576-column read feeds three B tiles.
                                        if ki % 3 == 0:
                                            T.assume(start + 3 * tile_k <= ffn)
                                            T.copy(A[row : row + rows, start : start + 3 * tile_k], a_l1[0:rows, :])
                                    else:
                                        T.copy(
                                            A[row : row + rows, start : start + tile_k],
                                            a_l1[0:rows, 0:tile_k],
                                        )
                                    T.copy(
                                        B[group, n_start : n_start + cols, start : start + tile_k],
                                        b_l1[0:cols, 0:tile_k],
                                        l2_cache_ctrl=b_load_l2_ctrl,
                                    )
                                    for m_slice in range(tile_k // mad_k):
                                        k_slice = m_slice * mad_k
                                        if split_n:
                                            pos = ki % 3 * tile_k + k_slice if gpt20 else k_slice
                                            T.copy(a_l1[0:rows, pos : pos + mad_k], a_l0[0:rows, :])
                                            T.copy(b_l1[0:head, k_slice : k_slice + mad_k], b_l0[0:head, :])
                                            T.gemm(
                                                a_l0[0:rows, :], b_l0[0:head, :], acc_head[0:rows, 0:head],
                                                transpose_B=True, clear_accum=ki == 0 and m_slice == 0,
                                            )
                                            if not gpt20 or step == 0:
                                                T.copy(b_l1[n0:tile_n, k_slice : k_slice + mad_k], b_tail)
                                                T.gemm(
                                                    a_l0[0:rows, :], b_tail, acc_tail[0:rows, :],
                                                    transpose_B=True, clear_accum=ki == 0 and m_slice == 0,
                                                )
                                        else:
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
                                                clear_accum=ki == 0 and m_slice == 0,
                                            )
                                            if rows1 > 0:
                                                T.copy(
                                                    a_l1[sub_m : sub_m + rows1, k_slice : k_slice + mad_k],
                                                    a_l0[0:rows1, 0:mad_k],
                                                )
                                                T.gemm(
                                                    a_l0[0:rows1, 0:mad_k],
                                                    b_l0[0:cols, 0:mad_k],
                                                    acc1[0:rows1, 0:cols],
                                                    transpose_B=True,
                                                    clear_accum=ki == 0 and m_slice == 0,
                                                )
                                        elif not split_n:
                                            T.copy(
                                                a_l1[0:rows, k_slice : k_slice + mad_k],
                                                a_l0[0:rows, 0:mad_k],
                                            )
                                            T.gemm(
                                                a_l0[0:rows, 0:mad_k],
                                                b_l0[0:cols, 0:mad_k],
                                                acc[0:rows, 0:cols],
                                                transpose_B=True,
                                                clear_accum=ki == 0 and m_slice == 0,
                                            )
                                if split_n:
                                    T.copy(
                                        acc_head[0:rows, 0:head],
                                        Ring[slot, local_row : local_row + rows, n_start : n_start + head],
                                        l2_cache_ctrl="WBH_FV",
                                    )
                                    if not gpt20 or step == 0:
                                        T.copy(
                                            acc_tail[0:rows, :],
                                            Ring[slot, local_row : local_row + rows, n_start + n0 : n_start + tile_n],
                                            l2_cache_ctrl="WBH_FV",
                                        )
                                elif split_m:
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
                            tile = tile + blocks
                    T.ascend_cross_core_set_flag(0, "PIPE_FIX", 4)
                    T.ascend_cross_core_wait_flag(0, "PIPE_FIX", 4)
                    T.ascend_cross_core_set_flag(2, "PIPE_FIX", 2 + slot)

            with T.Vector() as sid:
                in_row = T.alloc_shared((hidden,), dtype)
                bias_row = T.alloc_shared((hidden,), dtype)
                out16 = T.alloc_shared((hidden,), out_dtype)
                acc = T.alloc_shared((hidden,), "float32")
                ids_ub = T.alloc_shared((chunk, top_k), "int32")
                w_ub = T.alloc_shared((chunk, top_k), "float32")
                inv_ub = T.alloc_shared((chunk * top_k,), "int32")
                seen = T.alloc_shared((chunk,), "int32")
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
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                for si in T.serial(chunk):
                    seen[si] = 0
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
                                if eid >= e_base and eid < e_base + G:
                                    hit = 1
                            if hit == 1:
                                t = t0 + i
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
                                    T.copy(Out[t, 0:hidden], out16, l2_cache_ctrl="NOTALLOC_KEEP")
                                    T.ascend_set_flag("MTE2_V", 0)
                                    T.ascend_wait_flag("MTE2_V", 0)
                                    with T.SimdVF():
                                        full = T.simd.pset(32)
                                        for g in T.serial(groups):
                                            base = g * 256
                                            a0 = T.simd.vcvt(
                                                T.simd.vld(out16[base], dist="UNPK_B16"),
                                                "float32", part=0,
                                            )
                                            a1 = T.simd.vcvt(
                                                T.simd.vld(out16[base + 64], dist="UNPK_B16"),
                                                "float32", part=0,
                                            )
                                            a2 = T.simd.vcvt(
                                                T.simd.vld(out16[base + 128], dist="UNPK_B16"),
                                                "float32", part=0,
                                            )
                                            a3 = T.simd.vcvt(
                                                T.simd.vld(out16[base + 192], dist="UNPK_B16"),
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
                                                        out16[base_t + tc * 64], dist="UNPK_B16"
                                                    ),
                                                    "float32", part=0,
                                                )
                                                T.simd.vsts(acc[base_t + tc * 64], at, full)
                                for k in range(top_k):
                                    eid = ids_ub[i, k]
                                    if eid >= e_base and eid < e_base + G:
                                        local = inv_ub[i * top_k + k] - super_start
                                        w = w_ub[i, k]
                                        if scale != 1.0:
                                            w = w * T.float32(scale)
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
                                        T.simd.vsts(out16[base], o0, full, dist="PK_B32")
                                        T.simd.vsts(out16[base + 64], o1, full, dist="PK_B32")
                                        T.simd.vsts(out16[base + 128], o2, full, dist="PK_B32")
                                        T.simd.vsts(out16[base + 192], o3, full, dist="PK_B32")
                                    if tail > 0:
                                        base_t = groups * 256
                                        for tc in range(tail):
                                            at = T.simd.vld(acc[base_t + tc * 64])
                                            ot = T.simd.vcvt(at, out_dtype, part=0)
                                            T.simd.vsts(
                                                out16[base_t + tc * 64], ot, full, dist="PK_B32"
                                            )
                                T.ascend_set_flag("V_MTE3", 0)
                                T.ascend_wait_flag("V_MTE3", 0)
                                T.copy(out16, Out[t, 0:hidden], l2_cache_ctrl="WBH_FV")
                                T.ascend_set_flag("MTE3_S", 0)
                                if seen[i] == 0:
                                    seen[i] = 1
                    T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 5)
                    T.ascend_cross_core_wait_flag(0, "PIPE_MTE3", 5)
                    if step + 2 < steps:
                        T.ascend_cross_core_set_flag(2, "PIPE_MTE3", slot)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("MTE3_S", 0)
    return megakernel


_PROGRAM_CACHE = {}
_RING_CACHE = {}
_DUMMY_BIAS_CACHE = {}


def _get_program(key, scale: float = 1.0, skew: bool = False):
    pkey = (key, float(scale), bool(skew))
    prog = _PROGRAM_CACHE.get(pkey)
    if prog is not None:
        return prog
    num_tokens, top_k, experts, hidden, ffn, dtype_name, has_bias = key
    cfg = _SKEW_CONFIGS.get(key, _CONFIGS[key]) if skew else _CONFIGS[key]
    G, tm, tn, tk, st, ring_rows = cfg
    func = make_down_post_megakernel(
        num_tokens * top_k, experts, hidden, ffn, num_tokens, top_k,
        dtype=dtype_name, out_dtype=dtype_name,
        G=G, tile_m=tm, tile_n=tn, tile_k=tk, stages=st, ring_rows=ring_rows,
        has_bias=has_bias, scale=scale,
        b_load_l2_ctrl=_SKEW_B_L2_CTRL if skew else "NOTALLOC_KEEP",
    )
    prog = tilelang.compile(func, target="ascend", out_idx=[], pass_configs=_PASS_CFG)
    _PROGRAM_CACHE[pkey] = prog
    return prog


def _get_ring(key, device, skew: bool = False):
    num_tokens, top_k, experts, hidden, ffn, dtype_name, has_bias = key
    cfg = _SKEW_CONFIGS.get(key, _CONFIGS[key]) if skew else _CONFIGS[key]
    _, _, _, _, _, ring_rows = cfg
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
    scale: float = 1.0,
    skew: bool = False,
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
    prog = _get_program(key, scale=scale, skew=skew)
    ring = _get_ring(key, device, skew=skew)
    prog(
        activated, w_down, bias, ends,
        topk_ids, topk_weights, inverse_indices, ring, output,
    )
    return output
