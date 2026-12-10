"""tri4：默认 scan_fused_v2 + 「ki>ti 的 CB/Dt/a_col 死 DMA」用运行期 if 包住（不动循环结构）。"""
import functools

import tilelang
import tilelang.ascend.language as T

__all__ = ["scan_fused_tri4"]


def use_tri_skip() -> bool:
    return False


@functools.lru_cache(maxsize=16)
def scan_fused_tri4(batch, chunks, chunk, heads, groups, d_head, d_state, dtype, bm=128, bk=128,
                  l2_ctrl=None, causal_masked=False, unroll=1, abl=0, cw_simd=0,
                  cw_unroll=1, tri2=0):
    """chunk_scan 全融合：intra + history + combine 一个 kernel�����������省 536 MB fp32 往返）。

        y[t,p] = sum_s w[t,s] * x[s,p]                     # intra（w 现算，见 intra_fused_v2）
               + exp(A[t]) * sum_n C[t,n] * prev[p,n]      # history + combine

    与 ``AscendSSDChunkScanKernel`` 现在的 4 kernel（intra_fused_v2 → history GEMM → combine）
    逐位同构，但:
      * intra/history 的 fp32 结果不再落 HBM 再读回：两个 L0C 累加器直接 L0C→UB（已用
        ``work/perf/wave4_mamba2_l0c_probe.py`` 验证单 AIV 普通 kernel 可编译），在 UB 上做
        ``intra + exp(A)*history`` 后一次写 y；
      * history 的 B 操作数 prev 只在整 plane 装载一次（旧的 ``_contract`` 按 M 分块重复读）。
    省 134.2(intra 写) + 134.2(intra 读) + 134.2(history 写) + 134.2(history 读) = 536.8 MB。

    **本函数尚未接进派发**（收尾窗口没有卡验证数值）：只在 ``TILEOPS_MAMBA2_SCAN_FUSE=1`` 且
    调用方显式构造时才会��用到。要求 ``d_state == bk``（代表用例 128 = bk）。

    Args:
        batch, chunks, chunk: (1, 32, 256)
        heads, groups, d_head, d_state: (64, 1, 64, 128)
        dtype: cb/x/dt/prev 的 dtype；A(dA_cumsum) 固定 float32
        bm: t 方向 tile；bk: intra 的 k(s) 方向 tile，同时必须等于 d_state

    Returns:
        f(cb, dA_cumsum, dt_out, x, Cp, Pv) -> y (batch, chunks*chunk, heads, d_head) float32
        其中 Cp = C 按 (b,c,g) 的 (Q, N) 连续副本，Pv = prev_states 转 fp16 后的 (planes, P, N)。
    """
    assert chunk % bm == 0 and chunk % bk == 0 and d_state == bk, "scan_fused_v2 的 tile 约束"
    skip_masked = use_tri_skip() and not tri2
    planes = batch * chunks * heads
    blocks = min(56, planes)
    per_group = heads // groups
    nk = chunk // bk
    nt = chunk // bm
    TUN = tuple(range(unroll))

    @T.prim_func
    def main(
        CB: T.Tensor((batch, chunks, groups, chunk, chunk), dtype),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Dt: T.Tensor((batch, heads, chunks, chunk), dtype),
        X: T.Tensor((batch, chunks * chunk, heads, d_head), dtype),
        Cp: T.Tensor((batch * chunks * groups, chunk, d_state), dtype),
        Pv: T.Tensor((planes, d_head, d_state), dtype),
        Y: T.Tensor((batch, chunks * chunk, heads, d_head), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            w_ub = T.alloc_shared((bm, bk), dtype)
            cb_ub = T.alloc_shared((bm, bk), dtype)
            a_row = T.alloc_shared((bm,), "float32")
            a_col = T.alloc_shared((bk,), "float32")
            dt_col = T.alloc_shared((bk,), dtype)
            scale_ub = T.alloc_shared((bm,), "float32")
            x_l1 = T.alloc_l1((d_head, chunk), dtype)
            c_l1 = T.alloc_l1((bm, d_state), dtype)
            c_ub = T.alloc_shared((bm, d_state), dtype)
            cw_ub = T.alloc_shared((bm, d_state), dtype)
            p_l1 = T.alloc_l1((d_head, d_state), dtype)
            a_l1 = T.alloc_l1((bm, bk), dtype)
            a_l0 = T.alloc_l0a((bm, bk), dtype)
            b_l0 = T.alloc_l0b((d_head, bk), dtype)
            c_l0 = T.alloc_l0a((bm, d_state), dtype)
            p_l0 = T.alloc_l0b((d_head, d_state), dtype)
            acc = T.alloc_l0c((bm, d_head), "float32")
            for step in T.serial(T.ceildiv(planes, blocks)):
                plane = step * blocks + bx
                if plane < planes:
                    b = plane // (chunks * heads)
                    c = plane // heads % chunks
                    h = plane % heads
                    g = h // per_group
                    T.copy(
                        X[b, c * chunk : (c + 1) * chunk, h, :],
                        x_l1[0:d_head, 0:chunk],
                        transpose=True,
                    )
                    T.copy(Pv[plane, :, :], p_l1)
                    # 默认（skip_masked=False）保持与上一轮门禁验过的 `T.serial` 循环逐句相同；
                    # 打开 TILEOPS_MAMBA2_TRI 才在 build 期展开并跳过整块在对角线上方的 tile。
                    for ti in (range(nt) if skip_masked else T.serial(nt)):
                        t0 = ti * bm
                        T.copy(A[b, h, c, t0 : t0 + bm], a_row)
                        # ---- intra: acc[t, p] = sum_s w[t,s] * x[s,p]
                        for ki in (range(nk) if skip_masked else T.serial(nk)):
                            # 因果：整块都在对角线上方（s_min > t_max）的 tile，w 会被下方
                            # vsel 全掩成 0 ⇒ 直接不发射（代表用例 4 个 tile 变 3 个）。
                            if skip_masked and ki * bk > ti * bm + bm - 1:
                                continue
                            s0 = ki * bk
                            # tri4：被 tri2 跳掉的 tile（ki > ti）原本仍然发 CB/Dt/a_col 三条 DMA
                            # （见生成码），这里用运行期 if 把三条一起包住（不动循环结构）。
                            if ki <= ti:
                                T.copy(A[b, h, c, s0 : s0 + bk], a_col)
                                T.copy(Dt[b, h, c, s0 : s0 + bk], dt_col)
                            if abl == 5:
                                # abl=5：只搬 1/4 的 CB（字节探针，数值是垃圾，只看时间）
                                T.copy(CB[b, c, g, t0 : t0 + bm, s0 : s0 + 32], cb_ub[:, 0:32])
                            else:
                                if ki <= ti:
                                    T.copy(
                                        CB[b, c, g, t0 : t0 + bm, s0 : s0 + bk], cb_ub
                                    )
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                narrow = T.simd.pset(16)
                                zero = T.simd.vdup(T.float32(0), "float32", full)
                                ramp = T.simd.vci(0, "int32")
                                doubled = T.simd.vadd(ramp, ramp, full)
                                # 12-01 生成码实测：下面 6 条与 r 无关（只跟 ki 走），原本被放在
                                # r 循环内 ⇒ 每个 128 元素白付 6 条（22 条里的 27%）。
                                # 提到 r 循环外，用 VF 寄存器跨循环持有。
                                packed_dt = T.simd.vld(dt_col[0])
                                dt_even = T.simd.vcvt(packed_dt, "float32", part=0)
                                dt_odd = T.simd.vcvt(packed_dt, "float32", part=1)
                                lo, hi = T.simd.vdintlv(
                                    T.simd.vld(a_col[0]),
                                    T.simd.vld(a_col[0 + 64]),
                                )
                                # tri2：整块在对角线上方（s_min > t_max）的 tile，cb 上三角已为 0
                                # ⇒ w 恒 0 ⇒ 对 acc 的贡献恒 0。用**零次循环**整段跳过：既不
                                # build 期展开 ti（避开 §6.5c.6 的 aicore timeout），也不用设备
                                # if 包住向量主体（避开 §6 的 2.2x 回归）。tri2=0 时 nrow=bm。
                                nrow = bm if not tri2 else T.if_then_else(s0 > t0 + bm - 1, 0, bm)
                                for r0 in T.serial(nrow // unroll):
                                    for ru in TUN:
                                        r = r0 * unroll + ru
                                        t = t0 + r
                                        at = T.simd.vld(a_row[r], dist="BRC_B32")
                                        for i in range(0 if abl == 1 else bk // 128):
                                            base = i * 128
                                            packed_cb = T.simd.vld(cb_ub[r, base])
                                            cb_even = T.simd.vcvt(packed_cb, "float32", part=0)
                                            cb_odd = T.simd.vcvt(packed_cb, "float32", part=1)
                                            exp_even = T.simd.vexpdif(at, lo, full)
                                            exp_odd = T.simd.vexpdif(at, hi, full)
                                            if causal_masked:
                                                # cb 已被 coupling 的 `_causal_mask` 掩成 0 ⇒ 上三角
                                                # 只需把 exp(正数) 夹到 1（0*1*dt = 0，且不会出现
                                                # 0*inf=NaN），省掉 vadds×2+vcmps×2+vsel×2 共 6 条。
                                                exp_even = T.simd.vmins(exp_even, 1.0, full)
                                                exp_odd = T.simd.vmins(exp_odd, 1.0, full)
                                            value_even = T.simd.vmul(
                                                T.simd.vmul(cb_even, exp_even, full), dt_even, full
                                            )
                                            value_odd = T.simd.vmul(
                                                T.simd.vmul(cb_odd, exp_odd, full), dt_odd, full
                                            )
                                            if causal_masked:
                                                tight_even = T.simd.vcvt(
                                                    value_even, dtype, full, sat=False, part=0
                                                )
                                                tight_odd = T.simd.vcvt(
                                                    value_odd, dtype, full, sat=False, part=1
                                                )
                                            else:
                                                # 未预掩码的调用方（如独立的 SSDChunkScanFwdOp 测试）
                                                # 仍走显式掩码：0 * inf = NaN（见 intra_fused_v2）
                                                even_at = T.simd.vadds(doubled, T.int32(base), full)
                                                odd_at = T.simd.vadds(
                                                    doubled, T.int32(base + 1), full
                                                )
                                                kept_even = T.simd.vsel(
                                                    value_even,
                                                    zero,
                                                    T.simd.vcmps(even_at, t, full, op="le"),
                                                )
                                                kept_odd = T.simd.vsel(
                                                    value_odd,
                                                    zero,
                                                    T.simd.vcmps(odd_at, t, full, op="le"),
                                                )
                                                tight_even = T.simd.vcvt(
                                                    kept_even, dtype, full, sat=False, part=0
                                                )
                                                tight_odd = T.simd.vcvt(
                                                    kept_odd, dtype, full, sat=False, part=1
                                                )
                                            merged = T.simd.vor(
                                                T.reinterpret(tight_even, "uint16x128"),
                                                T.reinterpret(tight_odd, "uint16x128"),
                                                narrow,
                                            )
                                            T.simd.vsts(
                                                w_ub[r, base],
                                                T.reinterpret(merged, dtype + "x128"),
                                                narrow,
                                            )
                            if tri2:
                                # 零次循环跳过 w 之后 w_ub 里是上一个 tile 的残留 ⇒ 这一档的
                                # gemm/copy 也必须整条不发，否则 acc 被污染（实测 max diff 0.0113）。
                                if s0 <= t0 + bm - 1:
                                    T.copy(w_ub, a_l1)
                                    T.copy(a_l1, a_l0)
                                    T.copy(x_l1[0:d_head, s0 : s0 + bk], b_l0)
                                    T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=ki == 0)
                            else:
                                T.copy(w_ub, a_l1)
                                T.copy(a_l1, a_l0)
                                T.copy(x_l1[0:d_head, s0 : s0 + bk], b_l0)
                                T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=ki == 0)
                        # ---- history 累加进**同一个** L0C：把 exp(A[t]) 折进 C 操作数，
                        # 于是 y = intra + exp(A[t])*history 就是 acc 本身，
                        # 末尾一条 L0C→GM（已验证的正确路径）就够，不需要 L0C→UB。
                        #   y[t,p] = sum_s w[t,s]*x[s,p] + sum_n (exp(A[t])*C[t,n]) * prev[p,n]
                        # 多出的一次 fp16 舍入只作用在 history 项（相对 5e-4），
                        # 而 y 的容差是 atol 1e-2，余量充足。
                        if abl == 6:
                            # abl=6：只搬 1/4 的 Cp（字节探针）
                            T.copy(Cp[b * chunks * groups + c * groups + g, t0 : t0 + 32, :], c_ub[0:32, :])
                        else:
                            T.copy(Cp[b * chunks * groups + c * groups + g, t0 : t0 + bm, :], c_ub)
                        if abl == 2 or cw_simd:
                            with T.SimtVF(threads=256):
                                for r in T.Parallel(bm):
                                    scale_ub[r] = T.exp(a_row[r])
                                if abl == 2:
                                    for t, n in T.Parallel(1, d_state):
                                        cw_ub[t, n] = T.cast(
                                            scale_ub[t] * T.cast(c_ub[t, n], "float32"), dtype
                                        )
                            # 12-02 ablation：这一段（cw = fp16(exp(a_row[t]) * fp32(c_ub))）
                            # 走 SimtVF 时占 scan 532.7 µs 里的 **89 µs（17%）**；它是纯
                            # elementwise + per-row 广播，正是 passing 那副药（SimdVF 64-lane）。
                            if abl != 2 and cw_simd:
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    CWU = tuple(range(cw_unroll))
                                    for r0 in T.serial(bm // cw_unroll):
                                        for ru in CWU:
                                            r = r0 * cw_unroll + ru
                                            sc = T.simd.vld(scale_ub[r], dist="BRC_B32")
                                            for nseg in tuple(range(d_state // 64)):
                                                nc = nseg * 64
                                                cv = T.simd.vcvt(
                                                    T.simd.vld(c_ub[r, nc], dist="UNPK_B16"),
                                                    "float32",
                                                    full,
                                                    part=0,
                                                )
                                                T.simd.vsts(
                                                    cw_ub[r, nc],
                                                    T.simd.vcvt(
                                                        T.simd.vmul(sc, cv, full),
                                                        dtype,
                                                        full,
                                                        sat=False,
                                                    ),
                                                    full,
                                                    dist="PK_B32",
                                                )
                        else:
                            with T.SimtVF(threads=256):
                                for r in T.Parallel(bm):
                                    scale_ub[r] = T.exp(a_row[r])
                                for t, n in T.Parallel(bm, d_state):
                                    cw_ub[t, n] = T.cast(
                                        scale_ub[t] * T.cast(c_ub[t, n], "float32"), dtype
                                    )
                        T.copy(cw_ub, c_l1)
                        T.copy(c_l1, c_l0)
                        T.copy(p_l1, p_l0)
                        T.gemm(c_l0, p_l0, acc, transpose_B=True, clear_accum=False)
                        if abl != 4:
                            # abl=4：整条 L0C→GM epilogue 不发 —— 用来量「fixpipe 到底有没有被
                            # 暴露」（若 scan 只掉几个 µs，说明它已经藏在下一 tile 的预取里）。
                            T.copy(
                                acc,
                                Y[b, c * chunk + t0 : c * chunk + t0 + bm, h, :],
                                l2_cache_ctrl=l2_ctrl,
                            )

    return tilelang.compile(main, target="ascend", out_idx=[6])
