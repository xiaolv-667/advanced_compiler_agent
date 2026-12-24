"""Copy-on-write L2 load+store variant of ``ssd_passing_simd`` (gate ``TILEOPS_SSD_LOAD``).

Copy-on-write of ``ssd_passing_simd_l2``: the three GM->UB loads (X, A, Init) take
``l2_cache_ctrl=load_l2`` (default 0; the experiment uses 4 = NOTALLOC_KEEP so the
read-once X plane does not allocate L2 and evict the write-allocated Y).  The Y/Final
stores keep ``l2_cache_ctrl=store_l2`` (0).  Arithmetic and schedule are unchanged.

SSDStatePassingFwdOp 的整 chunk 平面 UB + SimdVF 版本（Ascend 950 / A5，dav-3510）。

2026-12-22 现状（默认链路 `chunks_v2.passing_v2`，卡 6 read-flush）：

| case | 0.0164 ms (MBU 3.19%) | 0.3275 ms (MBU 3.08%) | 0.1051 ms (MBU 43.06%) |
|---|---|---|---|

默认实现一个 work 只覆盖一个 head 的 128 列，每个 chunk 一条 256 B DMA + 两次
SimtVF（快照 `snap` + 更新），2p7b 是 128 chunk × 160 work / 64 block 的串行长链，
flat fp32 则是 8192 列的 SimtVF 更新（aiv_vec 受限）。

本实现（`TILEOPS_SSD_PASSING_V2=1` 才启用，默认 0，默认行为不变）：

1. 一个 work = (b, h, 列块 ct)，把该列块的**整个 chunk 平面**一条 2D DMA 搬进 UB
   （X: NC×ct×elem；Y: NC×ct×4），算完一条 2D DMA 写回 Y，最后写 Final。
   1.3b 的 16 条 256 B DMA + 32 次 VF 变成 1 条 2D DMA + 1 次 VF；
2. 状态更新放进**一个 SimdVF**：每 64 列一组，state 常驻向量寄存器跨 chunk 递推
   （不再是每个 chunk 一次 UB vld/vsts 往返），按 u 组并行展开拿 ILP；
3. decay 仍走 SimtVF 的标量 `T.exp` 预计算进 UB（不用 vexp，保持与现实现同源的 exp），
   递推用 `T.simd.vmadd`（与 SimtVF 被 bisheng 收成的 FMA 同为一次舍入）——
   目标是和 `passing_v2` 逐位同值，而不是只缩到测试容差内；
4. 列块 ct 取能放进 UB 的最大 64 对齐约数；grid = works（一 work 一 block）。
   2p7b 每 block 97 KB UB ⇒ 248 KB UB 里可驻 2 个 block，DMA 与另一 block 的 VF
   能重叠：blocks=56（3 work/block 串行）0.0144 ms → blocks=160 0.0117 ms。
"""

import functools
import os

import tilelang
import tilelang.ascend.language as T

__all__ = ["passing_simd", "use_ssd_passing_v2"]


def use_ssd_passing_v2() -> bool:
    """新路径开关（默认关；``TILEOPS_SSD_PASSING_V2=1`` 打开）。"""
    return os.environ.get("TILEOPS_SSD_PASSING_V2", "0") in ("1", "true", "True")


# 950PR 的 UB 物理上限 248 KB；留出对齐/临时量余量。
_UB_BUDGET = 180 * 1024
_AIV_CORES = 56


def _cols_for(chunks: int, width: int, dtype: str) -> int:
    """能放进 UB 的最大列块（64 的倍数、整除 width）；0 表示不走本路径。"""
    if width < 64 or width % 64:
        return 0
    elem = 4 if dtype == "float32" else 2
    best = 0
    ct = 64
    while ct <= width:
        if width % ct == 0:
            # xbuf + ybuf + state + init + dA + scale
            need = chunks * ct * (elem + 4) + 2 * ct * 4 + chunks * 8
            if need <= _UB_BUDGET:
                best = ct
        ct += 64
    return best


@functools.lru_cache(maxsize=64)
def passing_simd(batch, chunks, heads, width, dtype, initial, blocks=None, fast_exp=False, store_l2=0, cols=0, load_l2=0):
    """chunk 间状态递推（整平面 UB + SimdVF）。

    与 ``scans._passing`` / ``chunks_v2.passing_v2`` 同签名、同值、同布局：
    ``Y[b,c,:] = s_{c-1}``，``s_c = exp(A[b,h,c]) * s_{c-1} + X[b,c,:]``，
    ``Final[b,:] = s_{last}``；``initial`` 为真时从 ``Init`` 起算。

    Args:
        batch, chunks, heads, width: 代表用例的 (1, 16, 64, 128)。
        dtype:  X 的 dtype（float16 / bfloat16 / float32）；Y/Final 恒为 float32。
        initial: 是否有 initial_states（没有时从 0 起算，不读 Init）。
        blocks: 覆盖 grid（默认 min(works, 56)）；调试/扫参用。
    """
    auto_cols = _cols_for(chunks, width, dtype)
    if auto_cols == 0:
        return None
    if cols:
        # Experiment knob (env TILEOPS_SSD_L2_COLS, default 0 = auto): explicit column
        # tile, must divide width, be a multiple of 64 and fit the same UB budget.
        elem = 4 if dtype == "float32" else 2
        need = chunks * cols * (elem + 4) + 2 * cols * 4 + chunks * 8
        if cols > width or width % cols or cols % 64 or need > _UB_BUDGET:
            return None
    else:
        cols = auto_cols
    tiles = width // cols
    works = batch * heads * tiles
    if blocks is None:
        blocks = works
    nseg = cols // 64
    unroll = 4 if nseg % 4 == 0 else 2 if nseg % 2 == 0 else 1
    TUN = tuple(range(unroll))

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks, heads * width), dtype),
        A: T.Tensor((batch, heads, chunks), "float32"),
        Init: T.Tensor((batch, heads * width), "float32"),
        Y: T.Tensor((batch, chunks, heads * width), "float32"),
        Final: T.Tensor((batch, heads * width), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            xbuf = T.alloc_shared((chunks, cols), dtype)
            ybuf = T.alloc_shared((chunks, cols), "float32")
            state = T.alloc_shared((cols,), "float32")
            dA = T.alloc_shared((chunks,), "float32")
            scale = T.alloc_shared((chunks,), "float32")
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    b = work // (heads * tiles)
                    h = work // tiles % heads
                    base = h * width + work % tiles * cols
                    T.copy(X[b, 0:chunks, base : base + cols], xbuf, l2_cache_ctrl=load_l2)
                    T.copy(A[b, h, 0:chunks], dA, l2_cache_ctrl=load_l2)
                    if initial:
                        T.copy(Init[b, base : base + cols], state, l2_cache_ctrl=load_l2)
                    if not fast_exp:
                        # exp 走 SimtVF 的标量 expf（与旧路同源同舍入），UB 里存好供
                        # SimdVF 用 BRC_B32 广播，避免每个元素/每组重算。
                        with T.SimtVF(threads=256):
                            for c in T.Parallel(chunks):
                                scale[c] = T.exp(dA[c])
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        sv = tuple(T.simd.alloc_local(1, "float32") for _ in range(unroll))
                        for g in T.serial(nseg // unroll):
                            for t in TUN:
                                n = (g * unroll + t) * 64
                                if initial:
                                    sv[t][0] = T.simd.vld(state[n])
                                else:
                                    sv[t][0] = T.simd.vdup(T.float32(0), "float32")
                            for c in T.serial(chunks):
                                if fast_exp:
                                    # 实验分支：直接在 SimdVF 里 vexp（省一次 SimtVF 发射，
                                    # 但 exp 实现与标量 expf 可能差 ulp，默认不走）。
                                    decay = T.simd.vexp(
                                        T.simd.vld(dA[c], dist="BRC_B32")
                                    )
                                else:
                                    decay = T.simd.vld(scale[c], dist="BRC_B32")
                                for t in TUN:
                                    n = (g * unroll + t) * 64
                                    # 快照必须在推进之前：Y[c] 是进入 chunk c 的状态。
                                    T.simd.vsts(ybuf[c, n], sv[t][0], full)
                                    if dtype == "float32":
                                        xv = T.simd.vld(xbuf[c, n])
                                    else:
                                        xv = T.simd.vcvt(
                                            T.simd.vld(xbuf[c, n], dist="UNPK_B16"),
                                            "float32",
                                            part=0,
                                        )
                                    T.simd.vmadd(sv[t][0], decay, xv, full)
                            for t in TUN:
                                n = (g * unroll + t) * 64
                                T.simd.vsts(state[n], sv[t][0], full)
                    T.copy(ybuf, Y[b, 0:chunks, base : base + cols], l2_cache_ctrl=store_l2)
                    T.copy(state, Final[b, base : base + cols], l2_cache_ctrl=store_l2)

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])
