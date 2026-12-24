"""Production hook: ds-v3-prefill pre_permute + gate_up fused MIX megakernel.

Vector (manual) gathers hidden rows into double-buffered L2 RingA from
TopkIds/Inv metadata produced by a metadata-only hist/prefix/inverse route
pass (no full xi HBM scatter), then reads Cube's raw gate/up RingG and applies
silu_and_mul. Cube (auto-scheduled) runs a plain m-grouped gate/up GEMM reading
A from RingA (L2 hot) and streaming w_gate_up from HBM.

Only the ds-v3-prefill f16/bf16 shape is eligible; other calls keep the staged
path. Requires the patched TileLang ScopedMix build.
"""

import functools

import torch

try:
    import tilelang
    import tilelang.ascend.language as T
    import tilelang.ascend.transform as _ascend_transform
except Exception:  # pragma: no cover
    tilelang = None
    T = None
    _ascend_transform = None

BLOCKS_AIC = 28
BLOCKS_AIV = 56

# (num_tokens, top_k, experts, hidden, ffn, dtype_name) -> (G, tm, tn, tk, st, ring_rows)
_CONFIGS = {
    (4096, 8, 256, 7168, 2048, "float16"): (7, 192, 256, 256, 2, 32768),
    (4096, 8, 256, 7168, 2048, "bfloat16"): (7, 192, 256, 256, 2, 32768),
    (4096, 8, 128, 4096, 1536, "float16"): (7, 320, 192, 128, 4, 32768),
    (4096, 8, 128, 4096, 1536, "bfloat16"): (7, 320, 192, 128, 4, 32768),
}
_TORCH_DTYPE_NAME = {torch.float16: "float16", torch.bfloat16: "bfloat16"}
_NAME_TORCH_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_PROGRAM_CACHE = {}
_RING_CACHE = {}
_META_CACHE = {}


def compiler_ready() -> bool:
    return _ascend_transform is not None and hasattr(_ascend_transform, "MoeRingExtract")


def _mad_k_for(tile_m: int, tile_n: int, tile_k: int) -> int:
    for mad_k in (64, 32, 16):
        if tile_k % mad_k == 0 and 2 * max(tile_m, tile_n) * mad_k <= 64 * 1024:
            return mad_k
    raise ValueError("no MAD K slice fits L0")


def _l0_versions(extent: int, mad_k: int) -> int:
    return 2 if 4 * extent * mad_k <= 64 * 1024 else 1


def plan_pre_gate_up_mega(
    num_tokens: int,
    top_k: int,
    experts: int,
    hidden: int,
    ffn: int,
    dtype: torch.dtype,
):
    if not compiler_ready() or tilelang is None:
        return None
    name = _TORCH_DTYPE_NAME.get(dtype)
    if name is None:
        return None
    key = (num_tokens, top_k, experts, hidden, ffn, name)
    return key if key in _CONFIGS else None


def make_pre_gate_up_megakernel(
    num_tokens: int,
    top_k: int,
    experts: int,
    hidden: int,
    ffn: int,
    dtype: str,
    G: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    ring_rows: int,
    blocks: int = BLOCKS_AIC,
    ring_a_load_l2_ctrl: str | None = None,
    hidden_load_l2_ctrl: str | None = None,
):
    numel = num_tokens * top_k
    n = 2 * ffn
    assert n % tile_n == 0 and hidden % tile_k == 0 and ffn % 64 == 0
    steps = (experts + G - 1) // G
    n_tiles = n // tile_n
    assert G == 7 and blocks == 28 and n_tiles % 4 == 0
    k_tiles = hidden // tile_k
    mad_k = _mad_k_for(tile_m, tile_n, tile_k)
    assert tile_k % mad_k == 0
    split_m = _l0_versions(tile_m, mad_k) == 1 and tile_m % 2 == 0
    if split_m:
        sub_m = ((tile_m // 2 + 63) // 64) * 64
        sub_m1 = tile_m - sub_m
    else:
        sub_m = tile_m
        sub_m1 = tile_m
    chunk = (num_tokens + BLOCKS_AIV - 1) // BLOCKS_AIV
    chunks = ffn // 64
    groups = chunks // 4
    tail = chunks % 4

    @T.prim_func
    def megakernel(
        Hidden: T.Tensor((num_tokens, hidden), dtype),
        W: T.Tensor((experts, n, hidden), dtype),
        Ends: T.Tensor((experts,), "int32"),
        TopkIds: T.Tensor((num_tokens, top_k), "int32"),
        Inv: T.Tensor((numel,), "int32"),
        ExpertOrder: T.Tensor((experts,), "int32"),
        ExpertSlot: T.Tensor((experts,), "int32"),
        BaseOffset: T.Tensor((1,), "int32"),
        ActiveCount: T.Tensor((1,), "int32"),
        RingA: T.Tensor((2, ring_rows, hidden), dtype),
        RingG: T.Tensor((2, ring_rows, n), dtype),
        Activated: T.Tensor((numel, ffn), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0, "tl.moe_ring": 1})
        with T.Kernel(blocks) as bx:
            with T.Cube():
                a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
                b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
                a_l0 = T.alloc_l0a((sub_m, mad_k), dtype)
                b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
                if split_m:
                    a_tail = T.alloc_l0a((sub_m1, mad_k), dtype)
                    acc0 = T.alloc_l0c((sub_m, tile_n), "float32")
                    acc1 = T.alloc_l0c((sub_m1, tile_n), "float32")
                else:
                    acc = T.alloc_l0c((tile_m, tile_n), "float32")
                T.annotate_buffer_versions(
                    {
                        a_l1: stages,
                        b_l1: stages,
                        a_l0: _l0_versions(sub_m, mad_k),
                        b_l0: _l0_versions(tile_n, mad_k),
                    }
                )
                if split_m:
                    T.annotate_buffer_versions({a_tail: 1})
                # A complete step uses 4 Cube cores per expert per wave.
                # Rotate the experts so each Core visits distinct row counts.
                expert = T.alloc_var("int32", init=0)
                group = T.alloc_var("int32", init=0)
                n_start = T.alloc_var("int32", init=0)
                cols = T.alloc_var("int32", init=0)
                for step in T.serial(T.ceildiv(ActiveCount[0], G)):
                    slot = step % 2
                    T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", slot)
                    e_base = step * G
                    super_start = T.if_then_else(e_base == 0, T.int32(0), Ends[e_base - 1])
                    count = T.min(ActiveCount[0] - e_base, G)
                    waves = T.ceildiv(count * n_tiles, blocks)
                    for wave in T.serial(waves):
                        if count == G:
                            group = e_base + (bx // 4 + 2 * wave) % G
                            n_start = (wave * 4 + bx % 4) * tile_n
                            cols = tile_n
                        else:
                            # Each tail expert owns floor/ceil(waves * blocks / count)
                            # lanes. Split N in whole 16-column units, keeping K intact.
                            tile = wave * blocks + bx
                            gi = T.truncmod(tile, count)
                            lane = T.truncdiv(tile, count)
                            lanes = T.truncdiv(waves * blocks + count - 1 - gi, count)
                            group = e_base + gi
                            n_start = T.truncdiv(lane * (n // 16), lanes) * 16
                            cols = T.truncdiv((lane + 1) * (n // 16), lanes) * 16 - n_start
                        T.assume(group >= 0 and group < experts)
                        group_start = T.if_then_else(group == 0, T.int32(0), Ends[group - 1])
                        for m_tile in T.serial(T.ceildiv(Ends[group] - group_start, tile_m)):
                            row = group_start + m_tile * tile_m
                            local_row = row - super_start
                            rows = T.min(Ends[group] - row, tile_m)
                            rows0 = T.min(rows, sub_m)
                            rows1 = rows - rows0
                            T.assume(rows > 0 and rows <= tile_m)
                            T.assume(rows0 > 0 and rows0 <= sub_m)
                            T.assume(rows1 >= 0 and rows1 <= sub_m1)
                            T.assume(local_row >= 0 and local_row + rows <= ring_rows)
                            T.assume(n_start >= 0 and n_start + cols <= n)
                            expert = ExpertOrder[group]
                            T.assume(expert >= 0)
                            T.assume(expert < experts)
                            T.assume(cols > 0 and cols <= tile_n)
                            for ki in T.Pipelined(k_tiles, num_stages=stages):
                                start = ki * tile_k
                                if ring_a_load_l2_ctrl is not None:
                                    T.copy(
                                        RingA[slot, local_row : local_row + rows, start : start + tile_k],
                                        a_l1[0:rows, 0:tile_k],
                                        l2_cache_ctrl=ring_a_load_l2_ctrl,
                                    )
                                else:
                                    T.copy(
                                        RingA[slot, local_row : local_row + rows, start : start + tile_k],
                                        a_l1[0:rows, 0:tile_k],
                                    )
                                T.copy(
                                    W[expert, n_start : n_start + cols, start : start + tile_k],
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
                                            clear_accum=ki == 0 and m_slice == 0,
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
                                                clear_accum=ki == 0 and m_slice == 0,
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
                                            clear_accum=ki == 0 and m_slice == 0,
                                        )
                            if split_m:
                                T.copy(
                                    acc0[0:rows0, 0:cols],
                                    RingG[
                                        slot,
                                        local_row : local_row + rows0,
                                        n_start : n_start + cols,
                                    ],
                                    l2_cache_ctrl="WBH_FV",
                                )
                                if rows1 > 0:
                                    T.copy(
                                        acc1[0:rows1, 0:cols],
                                        RingG[
                                            slot,
                                            local_row + sub_m : local_row + sub_m + rows1,
                                            n_start : n_start + cols,
                                        ],
                                        l2_cache_ctrl="WBH_FV",
                                    )
                            else:
                                T.copy(
                                    acc[0:rows, 0:cols],
                                    RingG[slot, local_row : local_row + rows, n_start : n_start + cols],
                                    l2_cache_ctrl="WBH_FV",
                                )
                    T.ascend_cross_core_set_flag(0, "PIPE_FIX", 8)
                    T.ascend_cross_core_wait_flag(0, "PIPE_FIX", 8)
                    T.ascend_cross_core_set_flag(2, "PIPE_FIX", 2 + slot)

            with T.Vector() as sid:
                # Keep a portion of this AIV's tokens through every expert wave.
                cached_rows = T.alloc_shared((18, hidden), dtype)
                gather_row = T.alloc_shared((hidden,), dtype)
                gateup_row = T.alloc_shared((n,), dtype)
                act_row = T.alloc_shared((ffn,), dtype)
                ids_ub = T.alloc_shared((chunk, top_k), "int32")
                inv_ub = T.alloc_shared((chunk * top_k,), "int32")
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
                        Inv[t0 * top_k : t0 * top_k + count_tokens * top_k],
                        inv_ub[0 : count_tokens * top_k],
                    )
                    T.copy(Hidden[t0 : t0 + T.min(count_tokens, 18), 0:hidden],
                           cached_rows[0:T.min(count_tokens, 18), 0:hidden])
                T.copy(ExpertSlot[0:experts], slot_ub[0:experts])
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                base_off = BaseOffset[0]
                active_n = ActiveCount[0]
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("MTE3_S", 0)
                T.ascend_set_flag("MTE3_S", 1)
                for outer in T.serial(T.ceildiv(active_n, G) + 1):
                    if outer < T.ceildiv(active_n, G):
                        step = outer
                        slot = step % 2
                        e_base = step * G
                        super_start = T.if_then_else(e_base == 0, T.int32(0), Ends[e_base - 1])
                        scan_tokens = T.if_then_else(e_base < active_n, count_tokens, T.int32(0))
                        for i in T.serial(chunk):
                            if i < scan_tokens:
                                t = t0 + i
                                for k in range(top_k):
                                    eid = ids_ub[i, k]
                                    slot_k = slot_ub[eid]
                                    if slot_k >= e_base and slot_k < e_base + G:
                                        local = inv_ub[i * top_k + k] - base_off - super_start
                                        if i < 18:
                                            T.copy(cached_rows[i, 0:hidden], RingA[slot, local, 0:hidden],
                                                   l2_cache_ctrl="WBH_FV")
                                        else:
                                            T.ascend_wait_flag("MTE3_S", 1)
                                            if hidden_load_l2_ctrl is not None:
                                                T.copy(
                                                    Hidden[t, 0:hidden],
                                                    gather_row,
                                                    l2_cache_ctrl=hidden_load_l2_ctrl,
                                                )
                                            else:
                                                T.copy(Hidden[t, 0:hidden], gather_row)
                                            T.ascend_set_flag("MTE2_MTE3", 0)
                                            T.ascend_wait_flag("MTE2_MTE3", 0)
                                            T.copy(
                                                gather_row,
                                                RingA[slot, local, 0:hidden],
                                                l2_cache_ctrl="WBH_FV",
                                            )
                                            T.ascend_set_flag("MTE3_S", 1)
                        T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 9)
                        T.ascend_cross_core_wait_flag(0, "PIPE_MTE3", 9)
                        T.ascend_cross_core_set_flag(2, "PIPE_MTE3", slot)
                    if outer >= 1:
                        t_prev = outer - 1
                        slot_g = t_prev % 2
                        T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 2 + slot_g)
                        e_base_p = t_prev * G
                        e1 = T.min(e_base_p + G, experts)
                        start_row = T.if_then_else(
                            e_base_p == 0, T.int32(0), Ends[e_base_p - 1]
                        )
                        end_row = Ends[e1 - 1]
                        row_count = end_row - start_row
                        row_count_eff = T.if_then_else(
                            e_base_p < active_n, row_count, T.int32(0)
                        )
                        for rk in T.serial(T.ceildiv(row_count_eff, BLOCKS_AIV)):
                            local = rk * BLOCKS_AIV + aiv
                            if local < row_count_eff:
                                g_row = start_row + local
                                T.ascend_wait_flag("V_MTE2", 0)
                                T.copy(
                                    RingG[slot_g, local, 0:n],
                                    gateup_row,
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                                T.ascend_set_flag("MTE2_V", 0)
                                T.ascend_wait_flag("MTE2_V", 0)
                                T.ascend_wait_flag("MTE3_S", 0)
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    one = T.simd.vdup(T.float32(1.0), "float32", full)
                                    for g in T.serial(groups):
                                        base = g * 256
                                        g0 = T.simd.vcvt(
                                            T.simd.vld(gateup_row[base], dist="UNPK_B16"),
                                            "float32", part=0,
                                        )
                                        g1 = T.simd.vcvt(
                                            T.simd.vld(gateup_row[base + 64], dist="UNPK_B16"),
                                            "float32", part=0,
                                        )
                                        g2 = T.simd.vcvt(
                                            T.simd.vld(gateup_row[base + 128], dist="UNPK_B16"),
                                            "float32", part=0,
                                        )
                                        g3 = T.simd.vcvt(
                                            T.simd.vld(gateup_row[base + 192], dist="UNPK_B16"),
                                            "float32", part=0,
                                        )
                                        u0 = T.simd.vcvt(
                                            T.simd.vld(gateup_row[ffn + base], dist="UNPK_B16"),
                                            "float32", part=0,
                                        )
                                        u1 = T.simd.vcvt(
                                            T.simd.vld(gateup_row[ffn + base + 64], dist="UNPK_B16"),
                                            "float32", part=0,
                                        )
                                        u2 = T.simd.vcvt(
                                            T.simd.vld(gateup_row[ffn + base + 128], dist="UNPK_B16"),
                                            "float32", part=0,
                                        )
                                        u3 = T.simd.vcvt(
                                            T.simd.vld(gateup_row[ffn + base + 192], dist="UNPK_B16"),
                                            "float32", part=0,
                                        )
                                        ex0 = T.simd.vexp(T.simd.vmuls(g0, T.float32(-1.0), full), full)
                                        ex1 = T.simd.vexp(T.simd.vmuls(g1, T.float32(-1.0), full), full)
                                        ex2 = T.simd.vexp(T.simd.vmuls(g2, T.float32(-1.0), full), full)
                                        ex3 = T.simd.vexp(T.simd.vmuls(g3, T.float32(-1.0), full), full)
                                        d0 = T.simd.vadds(ex0, T.float32(1.0), full)
                                        d1 = T.simd.vadds(ex1, T.float32(1.0), full)
                                        d2 = T.simd.vadds(ex2, T.float32(1.0), full)
                                        d3 = T.simd.vadds(ex3, T.float32(1.0), full)
                                        i0 = T.simd.vdiv(one, d0, full, precision="exact")
                                        i1 = T.simd.vdiv(one, d1, full, precision="exact")
                                        i2 = T.simd.vdiv(one, d2, full, precision="exact")
                                        i3 = T.simd.vdiv(one, d3, full, precision="exact")
                                        v0 = T.simd.vmul(T.simd.vmul(g0, i0, full), u0, full)
                                        v1 = T.simd.vmul(T.simd.vmul(g1, i1, full), u1, full)
                                        v2 = T.simd.vmul(T.simd.vmul(g2, i2, full), u2, full)
                                        v3 = T.simd.vmul(T.simd.vmul(g3, i3, full), u3, full)
                                        o0 = T.simd.vcvt(v0, dtype, part=0)
                                        o1 = T.simd.vcvt(v1, dtype, part=0)
                                        o2 = T.simd.vcvt(v2, dtype, part=0)
                                        o3 = T.simd.vcvt(v3, dtype, part=0)
                                        T.simd.vsts(act_row[base], o0, full, dist="PK_B32")
                                        T.simd.vsts(act_row[base + 64], o1, full, dist="PK_B32")
                                        T.simd.vsts(act_row[base + 128], o2, full, dist="PK_B32")
                                        T.simd.vsts(act_row[base + 192], o3, full, dist="PK_B32")
                                T.ascend_set_flag("V_MTE2", 0)
                                T.ascend_set_flag("V_MTE3", 0)
                                T.ascend_wait_flag("V_MTE3", 0)
                                T.copy(act_row, Activated[base_off + g_row, 0:ffn])
                                T.ascend_set_flag("MTE3_S", 0)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("MTE3_S", 0)
                T.ascend_wait_flag("MTE3_S", 1)
    return megakernel


def _make_inverse_only(num_tokens: int, top_k: int, experts: int, hidden: int):
    from tileops.kernels.ascend.moe.pre_permute import _wide_blocks

    blocks = _wide_blocks(num_tokens, hidden, top_k, experts)
    chunk_tokens = (num_tokens + blocks - 1) // blocks
    max_routes = chunk_tokens * top_k
    total_counts = blocks * experts
    routes = num_tokens * top_k

    @T.prim_func
    def inv_only(
        ids: T.Tensor((routes,), "int32"),
        inverse: T.Tensor((routes,), "int32"),
        base: T.Tensor((total_counts,), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            base_ub = T.alloc_shared((experts,), "int32")
            cnt_ub = T.alloc_shared((experts,), "int32")
            ids_ub = T.alloc_shared((max_routes,), "int32")
            inv_ub = T.alloc_shared((max_routes,), "int32")
            t0 = bx * chunk_tokens
            if t0 < num_tokens:
                n_tok = T.min(chunk_tokens, num_tokens - t0)
                n_routes = n_tok * top_k
                r0 = t0 * top_k
                T.copy(ids[r0 : r0 + n_routes], ids_ub[0:n_routes])
                T.copy(base[bx * experts : bx * experts + experts], base_ub)
                for e in T.serial(experts):
                    cnt_ub[e] = 0
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                for i in T.serial(n_routes):
                    e = ids_ub[i]
                    rank = cnt_ub[e]
                    inv_ub[i] = base_ub[e] + rank
                    cnt_ub[e] = rank + 1
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
                T.copy(inv_ub[0:n_routes], inverse[r0 : r0 + n_routes])

    return inv_only


def _get_program(key):
    prog = _PROGRAM_CACHE.get(key)
    if prog is not None:
        return prog
    num_tokens, top_k, experts, hidden, ffn, dtype_name = key
    G, tm, tn, tk, st, ring_rows = _CONFIGS[key]
    is_ds = experts == 256
    func = make_pre_gate_up_megakernel(
        num_tokens, top_k, experts, hidden, ffn, dtype_name,
        G=G, tile_m=tm, tile_n=tn, tile_k=tk, stages=st, ring_rows=ring_rows,
        ring_a_load_l2_ctrl="NOTALLOC_KEEP" if is_ds else None,
        hidden_load_l2_ctrl="NORMAL_PERS" if is_ds else None,
    )
    prog = tilelang.compile(
        func,
        target="ascend",
        out_idx=[],
        pass_configs={
            "tl.enable_auto_schedule": True,
            "tl.disable_thread_storage_sync": False,
            "tl.enable_fast_math": False,
        },
    )
    _PROGRAM_CACHE[key] = prog
    return prog


def _get_rings(key, device):
    num_tokens, top_k, experts, hidden, ffn, dtype_name = key
    _, _, _, _, _, ring_rows = _CONFIGS[key]
    dtype = _NAME_TORCH_DTYPE[dtype_name]
    rk = (str(device), dtype, ring_rows, hidden, ffn)
    rings = _RING_CACHE.get(rk)
    if rings is None:
        ring_a = torch.empty((2, ring_rows, hidden), dtype=dtype, device=device)
        ring_g = torch.empty((2, ring_rows, 2 * ffn), dtype=dtype, device=device)
        rings = (ring_a, ring_g)
        _RING_CACHE[rk] = rings
    return rings


def _get_meta(key, device):
    num_tokens, top_k, experts, hidden, ffn, dtype_name = key
    mk = (num_tokens, top_k, experts, hidden, dtype_name, str(device))
    meta = _META_CACHE.get(mk)
    if meta is not None:
        return meta
    from tileops.kernels.ascend.moe.pre_permute import (
        _wide_blocks,
        make_route_wide,
        route_pass_configs,
    )

    hist_fn, prefix_fn, _ = make_route_wide(num_tokens, hidden, top_k, experts, dtype_name)
    cfg = route_pass_configs()
    hist = tilelang.compile(hist_fn, target="ascend", out_idx=[], pass_configs=cfg)
    prefix = tilelang.compile(prefix_fn, target="ascend", out_idx=[], pass_configs=cfg)
    inverse = tilelang.compile(
        _make_inverse_only(num_tokens, top_k, experts, hidden),
        target="ascend",
        out_idx=[],
        pass_configs=cfg,
    )
    routes = num_tokens * top_k
    blocks = _wide_blocks(num_tokens, hidden, top_k, experts)
    total_counts = blocks * experts
    meta = {
        "hist": hist,
        "prefix": prefix,
        "inverse": inverse,
        "counts": torch.empty((total_counts,), dtype=torch.int32, device=device),
        "base": torch.empty((total_counts,), dtype=torch.int32, device=device),
        "offsets": torch.empty((experts,), dtype=torch.int32, device=device),
        "ends": torch.empty((experts,), dtype=torch.int32, device=device),
        "inv": torch.empty((routes,), dtype=torch.int32, device=device),
    }
    _META_CACHE[mk] = meta
    return meta


def route_metadata_mega(key, topk_ids: torch.Tensor, device):
    meta = _get_meta(key, device)
    ids = topk_ids.reshape(-1)
    meta["hist"](ids, meta["counts"])
    meta["prefix"](meta["counts"], meta["base"], meta["ends"], meta["offsets"])
    meta["inverse"](ids, meta["inv"], meta["base"])
    return meta["ends"], meta["inv"]


def run_pre_gate_up_mega(key, hidden_states, w_gate_up, ends, topk_ids, inverse):
    num_tokens, top_k, experts, hidden, ffn, dtype_name = key
    dtype = _NAME_TORCH_DTYPE[dtype_name]
    device = hidden_states.device
    numel = num_tokens * top_k
    if hidden_states.shape != (num_tokens, hidden) or hidden_states.dtype is not dtype:
        raise ValueError("hidden_states does not match the pre+gate_up mega plan")
    if w_gate_up.shape != (experts, 2 * ffn, hidden) or w_gate_up.dtype is not dtype:
        raise ValueError("w_gate_up does not match the pre+gate_up mega plan")
    if (
        ends.dtype is not torch.int32
        or topk_ids.dtype is not torch.int32
        or inverse.dtype is not torch.int32
    ):
        raise ValueError("ends/topk_ids/inverse must be int32")
    if (
        not hidden_states.is_contiguous()
        or not w_gate_up.is_contiguous()
        or not ends.is_contiguous()
        or not topk_ids.is_contiguous()
        or not inverse.is_contiguous()
    ):
        raise ValueError("pre+gate_up mega requires contiguous tensors")
    prog = _get_program(key)
    ring_a, ring_g = _get_rings(key, device)
    activated = torch.empty((numel, ffn), dtype=dtype, device=device)
    prog(hidden_states, w_gate_up, ends, topk_ids, inverse, ring_a, ring_g, activated)
    return activated
