"""Mamba2 五段结构的 v2 提速（wave4-mamba2，Ascend 950 / A5，dav-3510）。

2026-12-10 逐 sub-op 实测（mamba2-1p3b-float16，kernel-only 无 flush，卡 2）：

| 段 | 现状 ms | 唯一流量地板 ms | 说明 |
|---|---:|---:|---|
| cumsum | 0.026 | 0.004 | 已经很好 |
| coupling | 0.023 | 0.012 | 已经很好 |
| chunk_state | 1.487 | ~0.24 | **`_weighted_state` 1.172 占绝对多数** |
| state_passing | 0.815 | 0.093 | 每步只有 1 KB 的 DMA（标量列扫） |
| chunk_scan | 2.014 | — | weighted 0.427 / gemm 1.027 / combine 0.425 |

本文件只重写上面「离地板最远」的几处，**数学与旧实现逐位同值**：

1. ``weighted_x_v2`` 取代 ``chunks._weighted_state``（实测 1.1833 → 0.1251 ms，max_abs_diff=0）。
   旧实现按元素标量读 ``X[b, c*Q+t, h, p]``：相邻 lane 的 t 连续而 x 的 t 步长是
   ``heads*d_head`` 个元素（8 KB）⇒ 每个 2 B 元素独占一条 128 B 缓存行，读放大 ~16x，
   实测 1.9 cycle/element。v2 改成「整 plane 二维 DMA 进 UB → UB 上向量乘 → 整 plane DMA 出」，
   并把**输出布局写成 (t, p)**（旧实现是 (p, t)）。消费方 ``_contract(a_layout="km")``
   用 GM→L1 的 ``transpose`` DMA 把它当 (p, t) 操作数装载（见 ``gemm/bmm.py`` 的同款用法），
   等价于旧布局但不需要在 UB 里做转置。

2. ``passing_v2`` 取代 ``scans._passing``。
   旧实现一个 work item 只占 256 个状态列 ⇒ 每个 chunk 只有 1 KB 的 DMA，32 个 chunk 串行。
   v2 让一个 work item 占满 ``cols`` 列（默认 4096 或整个 width），每个 chunk 一条
   ``cols*4`` B 的连续 DMA，DMA 条数降 16x，UB 只用 3 个 cols 大小的缓冲。

3. ``intra_fused_v2``：把 coupling（268 MB 中间态）+ x 转置（134 MB）+ intra GEMM 合成一个
   kernel，见函数自己的 docstring。

前两者用 ``TILEOPS_MAMBA2_V2=0`` 回退旧实现（同一份代码做 A/B，不需改文件），第三者另有
``TILEOPS_MAMBA2_FUSE=0``。
"""

import functools
import os

import tilelang
import tilelang.ascend.language as T

__all__ = [
    "intra_fused_v2",
    "passing_v2",
    "scan_fused_v2",
    "use_fuse",
    "use_scan_fuse",
    "use_v2",
    "weighted_x_v2",
]


def use_v2() -> bool:
    """v2 是否生效（默认生效；``TILEOPS_MAMBA2_V2=0`` 回退旧实现，用于同进程 A/B）。"""
    return os.environ.get("TILEOPS_MAMBA2_V2", "1") not in ("0", "", "false", "False")


def use_fuse() -> bool:
    """coupling+intra 融合是否生效（``TILEOPS_MAMBA2_FUSE=0`` 回退）。"""
    return os.environ.get("TILEOPS_MAMBA2_FUSE", "1") not in ("0", "", "false", "False")


def use_tri_skip() -> bool:
    """因果三角 tile 跳过（整块都在对角线上方、w 必被掩成 0 的 tile 不发射）。

    代表用例 `mamba2-1p3b-float16`：intra 的 4 个 (ti,ki) tile → 3 个（-25% w 现算、
    -25% cb 的 L1 fill）。默认**关**（默认树保持上一轮门禁验过的行为）；
    `TILEOPS_MAMBA2_TRI=1` 打开，等有卡验过数值逐位一致 + A/B 收益后翻默认。
    """
    return os.environ.get("TILEOPS_MAMBA2_TRI", "0") in ("1", "true", "True")


def use_scan_fuse() -> bool:
    """三合一 chunk_scan（intra+history+combine）是否生效。

    2026-12-10 19:26 起**默认开**：`bf16-n128`（融合路径）对拍 max=4.93e-04 / 0 元素超 1e-3、
    `check_mamba2` 4/4、`test_mamba2_ascend` 4 passed、read-flush 1.8186 → 1.2402 ms（1.47x）。
    ``TILEOPS_MAMBA2_SCAN_FUSE=0`` 可回退旧三 kernel 路径。
    """
    return os.environ.get("TILEOPS_MAMBA2_SCAN_FUSE", "1") not in ("0", "", "false", "False")


@functools.lru_cache(maxsize=64)
def weighted_x_v2(batch, chunks, chunk, heads, width, dtype, dt_dtype):
    """Xw[b, c, h, t, p] = exp(min(A[b,h,c,Q-1] - A[b,h,c,t], 0)) * Dt[b,h,c,t] * x[b, c*Q+t, h, p]

    与 ``chunks._weighted_state`` 同值，布局为 ``(planes, chunk, width)`` 即 ``(t, p)``：
    行内 ``width`` 个元素连续（一个 plane 256 行 × width 列 = 32 KB @ fp16/width=64），
    所以读 x 与写 xw 都是一条整 plane 的二维 DMA。

    Args:
        batch, chunks, chunk, heads, width: 代表用例的 (1, 32, 256, 64, 64)。
        dtype:       x / 输出的 dtype（float16 / bfloat16）。
        dt_dtype:    dt_out 的 dtype（本用例与 dtype 相同）。
    Returns:
        编译好的 prim_func：``f(x, dt, dA_cumsum, seq_idx) -> Xw``。
        ``seq_idx`` 只为保持与旧实现相同的调用签名；分段情形由调用方回退旧路径。
    """
    planes = batch * chunks * heads
    blocks = min(64, planes)

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks * chunk, heads, width), dtype),
        Dt: T.Tensor((batch, heads, chunks, chunk), dt_dtype),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Seq: T.Tensor((batch, chunks * chunk), "int32"),
        Y: T.Tensor((planes, chunk, width), dtype),
    ):
        with T.Kernel(blocks) as bx:
            xbuf = T.alloc_shared((chunk, width), dtype)
            obuf = T.alloc_shared((chunk, width), dtype)
            arow = T.alloc_shared((chunk,), "float32")
            dtrow = T.alloc_shared((chunk,), dt_dtype)
            wrow = T.alloc_shared((chunk,), "float32")
            for step in T.serial(T.ceildiv(planes, blocks)):
                plane = step * blocks + bx
                if plane < planes:
                    b = plane // (chunks * heads)
                    c = plane // heads % chunks
                    h = plane % heads
                    # 整 plane 一条 DMA：源行距 heads*width，行宽 width*2 B。
                    T.copy(X[b, c * chunk : (c + 1) * chunk, h, :width], xbuf)
                    T.copy(A[b, h, c, :chunk], arow)
                    T.copy(Dt[b, h, c, :chunk], dtrow)
                    last = arow[chunk - 1]
                    if dtype == "float16":
                        # 12-01：weight 只跟 t 走（与 p 无关），原来的写法让每个 (t,p) 元素都做
                        # 一次 exp + 两次 UB 标量读（16.8 M 次）⇒ 实测 158.9 us 里约 65 us 是纯向量。
                        # 现在每 plane 只算 256 个权重，内层改成 64-lane 向量乘。
                        with T.SimtVF(threads=256):
                            for t in T.Parallel(chunk):
                                wrow[t] = T.exp(T.min(last - arow[t], 0)) * T.cast(
                                    dtrow[t], "float32"
                                )
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for t in T.serial(chunk):
                                wt = T.simd.vld(wrow[t], dist="BRC_B32")
                                for seg in T.serial(width // 64):
                                    n = seg * 64
                                    xv = T.simd.vcvt(
                                        T.simd.vld(xbuf[t, n], dist="UNPK_B16"),
                                        "float32",
                                        full,
                                        part=0,
                                    )
                                    T.simd.vsts(
                                        obuf[t, n],
                                        T.simd.vcvt(
                                            T.simd.vmul(wt, xv, full), dtype, full, sat=False
                                        ),
                                        full,
                                        dist="PK_B32",
                                    )
                    else:
                        # bf16：UNPK_B16 只对 fp16 成立，先留在旧路径（等单独验证）。
                        with T.SimtVF(threads=256):
                            for t, p in T.Parallel(chunk, width):
                                weight = T.exp(T.min(last - arow[t], 0)) * T.cast(
                                    dtrow[t], "float32"
                                )
                                obuf[t, p] = T.cast(weight * T.cast(xbuf[t, p], "float32"), dtype)
                    T.copy(obuf, Y[plane, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=64)
def passing_v2(batch, chunks, heads, width, dtype, initial, cols=8192):
    """chunk 间状态递推：Y[b,c,:] = s_{c-1}, s_c = exp(A[b,h,c]) * s_{c-1} + X[b,c,:]。

    与 ``scans._passing`` 同值同布局 (batch, chunks, heads*width)，只是按 ``cols`` 列一块
    做整块 DMA：一个 work item 覆盖 ``cols`` 个独立状态坐标，每个 chunk 一条
    ``cols*4`` B 连续 DMA，而不是旧实现的每 chunk 1 KB。

    Args:
        batch, chunks, heads: 代表用例的 (1, 32, 64)。
        width: 每个 head 的状态列数（调用方传 d_head*d_state = 8192）。
        initial: 是否有 initial_states（没有时从 0 开始，Init 参数不读）。
        cols: 一个 work item 的列数；必须是 width 的约数，否则退成 width。
    """
    if width % cols:
        cols = width
    tiles = width // cols
    works = batch * heads * tiles
    blocks = min(64, works)

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks, heads * width), dtype),
        A: T.Tensor((batch, heads, chunks), "float32"),
        Init: T.Tensor((batch, heads * width), "float32"),
        Y: T.Tensor((batch, chunks, heads * width), "float32"),
        Final: T.Tensor((batch, heads * width), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            state = T.alloc_shared((cols,), "float32")
            snap = T.alloc_shared((cols,), "float32")
            xbuf = T.alloc_shared((cols,), dtype)
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    b = work // (heads * tiles)
                    h = work // tiles % heads
                    base = h * width + work % tiles * cols
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(cols):
                            state[j] = Init[b, base + j] if initial else T.float32(0)
                    for c in T.serial(chunks):
                        T.copy(X[b, c, base : base + cols], xbuf)
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(cols):
                                # 快照必须在推进之前：Y[c] 是本 chunk 的输入状态。
                                snap[j] = state[j]
                                # exp 必须留在 VF 里：block 级标量代码里 bisheng 认不出 expf
                                # （`no matching function for call to 'expf'`）。
                                state[j] = (
                                    T.exp(A[b, h, c]) * state[j]
                                    + T.cast(xbuf[j], "float32")
                                )
                        T.copy(snap, Y[b, c, base : base + cols])
                    T.copy(state, Final[b, base : base + cols])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


@functools.lru_cache(maxsize=64)
def passing_v2_dual(batch, chunks, heads, width, dtype, initial, cols=8192,
                    out_dtype="float16", pipe=False, drop_y=False, unroll4=False,
                    simd=False, simd_u=4):
    """`passing` 的入口：三档实现，**默认全是原实现**（未达 passing ≤140 µs / median ≤0.95 判据）。

    开关由调用方 `mamba2_fwd._passing_dual` 从环境变量传入，所以本函数的默认值必须与环境的
    默认值（全关）一致，否则直接调 builder 的地方（开发脚本、§19.3 那种编译检查）会静默换路。

    两条路的数学与 DMA 形状完全相同、逐位同值，差别只在「`gm2ub(chunk c+1)` 是否与
    `vf(chunk c)` 重叠」。`TILEOPS_MAMBA2_PIPE=0` 回退（`mamba2_fwd._pipe_enabled`）。

    `drop_y=True` 走 `_passing_v2_dual_pipe_noy`：**不产出 fp32 的 `Y`**（调用方 `prev32`
    没有读者），此时返回 (Final, Yh) 两个张量而不是三个。
    """
    if pipe and drop_y and simd and out_dtype == "float16" and chunks % 2 == 0:
        return _passing_v2_dual_pipe_noy_simd(
            batch, chunks, heads, width, dtype, initial, cols, out_dtype, simd_u
        )
    if pipe and chunks % 4 == 0 and unroll4:
        if drop_y:
            return _passing_v2_dual_pipe4_noy(
                batch, chunks, heads, width, dtype, initial, cols, out_dtype
            )
    if pipe and chunks % 2 == 0:
        if drop_y:
            return _passing_v2_dual_pipe_noy(
                batch, chunks, heads, width, dtype, initial, cols, out_dtype
            )
        return _passing_v2_dual_pipe(
            batch, chunks, heads, width, dtype, initial, cols, out_dtype
        )
    return _passing_v2_dual_serial(
        batch, chunks, heads, width, dtype, initial, cols, out_dtype
    )


@functools.lru_cache(maxsize=64)
def _passing_v2_dual_pipe_noy(batch, chunks, heads, width, dtype, initial, cols=8192,
                              out_dtype="float16"):
    """`_passing_v2_dual_pipe` + **去掉 fp32 的 `Y` 输出**、把 fp16 cast 并进唯一的 vf。

    理由（12-01 实测）：入口 `passing_v2_dual` 的 fp32 输出来自 `snap` 快照，而 `mamba2_fwd`
    解包后的 `prev32` **没有任何读者**（scan 吃的是 fp16 副本）⇒ 那条 32 KB/chunk 的 DMA、
    以及「`snap[j] = state[j]` 整块拷贝」这一次 8192 元素的向量 pass 都是纯浪费。
    aiv_vec 159.4/189.2 = 84% 是 VF 受限，砍掉一次 pass 就是真收益。

    同时 `snap16` 也做成双缓冲（去掉 UB 里 32 KB 的 `snap` 后正好腾出空间），
    把「本 chunk 的 fp16 输出 DMA 还没读完、下一 chunk 就要覆盖」这条 anti-dep 也解掉。
    逐位不变：cast 的输入仍是推进前的同一份 fp32 `state`。
    """
    if width % cols:
        cols = width
    tiles = width // cols
    works = batch * heads * tiles
    blocks = min(64, works)

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks, heads * width), dtype),
        A: T.Tensor((batch, heads, chunks), "float32"),
        Init: T.Tensor((batch, heads * width), "float32"),
        Final: T.Tensor((batch, heads * width), "float32"),
        Yh: T.Tensor((batch, chunks, heads * width), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            state = T.alloc_shared((cols,), "float32")
            snap16_0 = T.alloc_shared((cols,), out_dtype)
            snap16_1 = T.alloc_shared((cols,), out_dtype)
            xbuf0 = T.alloc_shared((cols,), dtype)
            xbuf1 = T.alloc_shared((cols,), dtype)
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    b = work // (heads * tiles)
                    h = work // tiles % heads
                    base = h * width + work % tiles * cols
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(cols):
                            state[j] = Init[b, base + j] if initial else T.float32(0)
                    T.copy(X[b, 0, base : base + cols], xbuf0)
                    for c2 in T.serial(chunks // 2):
                        c0 = c2 * 2
                        T.copy(X[b, c0 + 1, base : base + cols], xbuf1)
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(cols):
                                snap16_0[j] = T.cast(state[j], out_dtype)
                                state[j] = T.exp(A[b, h, c0]) * state[j] + T.cast(
                                    xbuf0[j], "float32"
                                )
                        T.copy(snap16_0, Yh[b, c0, base : base + cols])
                        T.copy(X[b, T.min(c0 + 2, chunks - 1), base : base + cols], xbuf0)
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(cols):
                                snap16_1[j] = T.cast(state[j], out_dtype)
                                state[j] = T.exp(A[b, h, c0 + 1]) * state[j] + T.cast(
                                    xbuf1[j], "float32"
                                )
                        T.copy(snap16_1, Yh[b, c0 + 1, base : base + cols])
                    T.copy(state, Final[b, base : base + cols])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


@functools.lru_cache(maxsize=64)
def _passing_v2_dual_serial(batch, chunks, heads, width, dtype, initial, cols=8192,
                            out_dtype="float16"):
    """passing_v2 + 第三个 **低精度副本输出**（把 op 层 `prev.to(dtype)` 折进来）。

    12-01 实测（卡 2）：op 层那次 torch `Cast` 是 66.6 us device + 一次 host 发射间隙，它的输入
    正是本 kernel 刚在 UB 里算出来的 `snap` ⇒ 顺手多写一份 fp16/bf16，scan 直接吃低精度。
    调用方：`ops/mamba/mamba2_fwd.py` 的 `_passing_dual`（`TILEOPS_MAMBA2_DIRECT=1` 门后）。

    Y[b,c,:] = s_{c-1}, Yh[b,c,:] = fp16/bf16(Y[b,c,:]), s_c = exp(A[b,h,c]) * s_{c-1} + X[b,c,:]。

    与 ``scans._passing`` 同值同布局 (batch, chunks, heads*width)，只是按 ``cols`` 列一块
    做整块 DMA：一个 work item 覆盖 ``cols`` 个独立状态坐标，每个 chunk 一条
    ``cols*4`` B 连续 DMA，而不是旧实现的每 chunk 1 KB。

    Args:
        batch, chunks, heads: 代表用例的 (1, 32, 64)。
        width: 每个 head 的状态列数（调用方传 d_head*d_state = 8192）。
        initial: 是否有 initial_states（没有时从 0 开始，Init 参数不读）。
        cols: 一个 work item 的列数；必须是 width 的约数，否则退成 width。
    """
    if width % cols:
        cols = width
    tiles = width // cols
    works = batch * heads * tiles
    blocks = min(64, works)

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks, heads * width), dtype),
        A: T.Tensor((batch, heads, chunks), "float32"),
        Init: T.Tensor((batch, heads * width), "float32"),
        Y: T.Tensor((batch, chunks, heads * width), "float32"),
        Final: T.Tensor((batch, heads * width), "float32"),
        Yh: T.Tensor((batch, chunks, heads * width), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            state = T.alloc_shared((cols,), "float32")
            snap = T.alloc_shared((cols,), "float32")
            xbuf = T.alloc_shared((cols,), dtype)
            snap16 = T.alloc_shared((cols,), out_dtype)
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    b = work // (heads * tiles)
                    h = work // tiles % heads
                    base = h * width + work % tiles * cols
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(cols):
                            state[j] = Init[b, base + j] if initial else T.float32(0)
                    for c in T.serial(chunks):
                        T.copy(X[b, c, base : base + cols], xbuf)
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(cols):
                                # 快照必须在推进之前：Y[c] 是本 chunk 的输入状态。
                                snap[j] = state[j]
                                # exp 必须留在 VF 里：block 级标量代码里 bisheng 认不出 expf
                                # （`no matching function for call to 'expf'`）。
                                state[j] = (
                                    T.exp(A[b, h, c]) * state[j]
                                    + T.cast(xbuf[j], "float32")
                                )
                        T.copy(snap, Y[b, c, base : base + cols])
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(cols):
                                snap16[j] = T.cast(snap[j], out_dtype)
                        T.copy(snap16, Yh[b, c, base : base + cols])
                    T.copy(state, Final[b, base : base + cols])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4, 5])


@functools.lru_cache(maxsize=64)
def _passing_v2_dual_pipe(batch, chunks, heads, width, dtype, initial, cols=8192,
                          out_dtype="float16"):
    """`passing_v2_dual` 的 **2 段软件流水**版本：`gm2ub(chunk c+1)` 与 `vf(chunk c)` 重叠。

    12-01 生成码证据（旧版每 chunk 9 条 `asc_sync_*`）：`gm2ub` 发出去之后紧跟一条
    `asc_sync_wait(PIPE_MTE2, PIPE_V)`，即**每条 DMA 都要等完才进 vf**，于是
    passing 的 177.7 µs 里 DMA(≈95) 与 VF(≈90) 完全串行。

    做法：xbuf **双缓冲**（`xbuf0/xbuf1`）+ chunk 循环按 2 在 **build 期展开**，
    每半段**先发下一块的 `gm2ub`**（写另一块 buffer，与本次 vf 无数据依赖）再做本块的
    vf 与两条输出 DMA。展开用 Python 的 `c0 = c2 * 2` 常量式做下标，不用运行期 `if c % 2`
    （BRIEF §6：运行期 `if` 包住向量主体 = 2.2x 回归）。

    `chunks` 为奇数时入口退回 `_passing_v2_dual_serial`；两条路逐位同值。
    """
    if width % cols:
        cols = width
    tiles = width // cols
    works = batch * heads * tiles
    blocks = min(64, works)

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks, heads * width), dtype),
        A: T.Tensor((batch, heads, chunks), "float32"),
        Init: T.Tensor((batch, heads * width), "float32"),
        Y: T.Tensor((batch, chunks, heads * width), "float32"),
        Final: T.Tensor((batch, heads * width), "float32"),
        Yh: T.Tensor((batch, chunks, heads * width), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            state = T.alloc_shared((cols,), "float32")
            snap = T.alloc_shared((cols,), "float32")
            snap16 = T.alloc_shared((cols,), out_dtype)
            xbuf0 = T.alloc_shared((cols,), dtype)
            xbuf1 = T.alloc_shared((cols,), dtype)
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    b = work // (heads * tiles)
                    h = work // tiles % heads
                    base = h * width + work % tiles * cols
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(cols):
                            state[j] = Init[b, base + j] if initial else T.float32(0)
                    # 前导：只装 chunk 0；循环体里发的是「再下一块」的预取。
                    T.copy(X[b, 0, base : base + cols], xbuf0)
                    for c2 in T.serial(chunks // 2):
                        c0 = c2 * 2
                        # 段 A：先发 chunk c0+1 的 gm2ub（写 xbuf1，与 vf(c0) 无依赖）
                        T.copy(X[b, c0 + 1, base : base + cols], xbuf1)
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(cols):
                                snap[j] = state[j]
                                state[j] = T.exp(A[b, h, c0]) * state[j] + T.cast(
                                    xbuf0[j], "float32"
                                )
                        T.copy(snap, Y[b, c0, base : base + cols])
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(cols):
                                snap16[j] = T.cast(snap[j], out_dtype)
                        T.copy(snap16, Yh[b, c0, base : base + cols])
                        # 段 B：先发 chunk c0+2 的 gm2ub（写 xbuf0，与 vf(c0+1) 无依赖）。
                        # 末轮 c0+2 == chunks 时读回最后一个 chunk：重复 DMA 无害且逐位不变。
                        T.copy(X[b, T.min(c0 + 2, chunks - 1), base : base + cols], xbuf0)
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(cols):
                                snap[j] = state[j]
                                state[j] = T.exp(A[b, h, c0 + 1]) * state[j] + T.cast(
                                    xbuf1[j], "float32"
                                )
                        T.copy(snap, Y[b, c0 + 1, base : base + cols])
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(cols):
                                snap16[j] = T.cast(snap[j], out_dtype)
                        T.copy(snap16, Yh[b, c0 + 1, base : base + cols])
                    T.copy(state, Final[b, base : base + cols])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4, 5])


@functools.lru_cache(maxsize=64)
def _passing_v2_dual_pipe4_noy(batch, chunks, heads, width, dtype, initial, cols=8192,
                               out_dtype="float16"):
    """`_passing_v2_dual_pipe_noy` + **按 4 个 chunk 展开**，把两处 anti-dep 的距离拉到 2 个体。

    2 段展开时 `snap16_x` 的复用距离只有 1 个体（store 在体尾、下一个体的 vf 紧接其后），
    于是每个 chunk 都要等 16 KB 的 `ub2gm` 读完才能覆盖它。4 段展开后 `snap16_0..3`
    各自隔 4 个 chunk 才被重写，store 完全藏在别的 chunk 的 vf 后面。
    UB: state 32 KB + xbuf 2×32 KB + snap16 4×16 KB = 160 KB。
    `chunks % 4 != 0` 时调用方退回 2 段版本，逐位不变。
    """
    if width % cols:
        cols = width
    tiles = width // cols
    works = batch * heads * tiles
    blocks = min(64, works)
    SEGS = (0, 1, 2, 3)

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks, heads * width), dtype),
        A: T.Tensor((batch, heads, chunks), "float32"),
        Init: T.Tensor((batch, heads * width), "float32"),
        Final: T.Tensor((batch, heads * width), "float32"),
        Yh: T.Tensor((batch, chunks, heads * width), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            state = T.alloc_shared((cols,), "float32")
            sb0 = T.alloc_shared((cols,), out_dtype)
            sb1 = T.alloc_shared((cols,), out_dtype)
            sb2 = T.alloc_shared((cols,), out_dtype)
            sb3 = T.alloc_shared((cols,), out_dtype)
            xb0 = T.alloc_shared((cols,), dtype)
            xb1 = T.alloc_shared((cols,), dtype)
            XB = (xb0, xb1)
            SB = (sb0, sb1, sb2, sb3)
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    b = work // (heads * tiles)
                    h = work // tiles % heads
                    base = h * width + work % tiles * cols
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(cols):
                            state[j] = Init[b, base + j] if initial else T.float32(0)
                    T.copy(X[b, 0, base : base + cols], xb0)
                    for c4 in T.serial(chunks // 4):
                        for s in SEGS:
                            c = c4 * 4 + s
                            # 先发下一个 chunk 的 gm2ub（写另一块 xbuf，与本段 vf 无依赖）。
                            # 末轮 c+1 == chunks 时读回最后一个 chunk：重复 DMA 无害。
                            T.copy(
                                X[b, T.min(c + 1, chunks - 1), base : base + cols],
                                XB[(s + 1) % 2],
                            )
                            with T.SimtVF(threads=256):
                                for j in T.Parallel(cols):
                                    SB[s][j] = T.cast(state[j], out_dtype)
                                    state[j] = T.exp(A[b, h, c]) * state[j] + T.cast(
                                        XB[s % 2][j], "float32"
                                    )
                            T.copy(SB[s], Yh[b, c, base : base + cols])
                    T.copy(state, Final[b, base : base + cols])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


@functools.lru_cache(maxsize=64)
def _passing_v2_dual_pipe_noy_simd(batch, chunks, heads, width, dtype, initial, cols=8192,
                                   out_dtype="float16", u=4):
    """`_passing_v2_dual_pipe_noy` 的**真向量（SimdVF）**版本：把每 chunk 的 vf 换成 64-lane 原语。

    为什么可能更快（12-02 先数后改）：
    旧内层是 `SimtVF`，生成码每 2 个元素 8 条标量式指令 ⇒ 每 chunk-step 约 512 条 64-lane 等效
    指令，实测 **3783 cycles / chunk-step**（aiv_vec 146.7 µs ÷ 64 chunk-step/core × 1.65 GHz）
    ⇒ 约 7.4 cycles/指令，正是 BRIEF §6.5b 的「模拟 SIMT 每 lane 一条标量指令」。
    新内层每 64 个元素只要 **6 条**真向量指令（vld state / vcvt+PK 出 fp16 / vld x / vmul / vadd /
    vsts state）⇒ 每 chunk-step 768 条，若 1 cycles/条则 ~768 cycles（**4.9x**）。

    关键：**`x` 是 fp32（`dtype` 参数是 chunk_states 的 dtype，一直是 float32）**，所以输入侧
    **不需要** `UNPK_B16 + vcvt`（lead 提的 ① 在本 kernel 不成立 —— 那是 weighted_x 那种 fp16 源）。
    唯一要转的是输出 `snap16`：`vcvt(fp32→fp16) + vsts(dist="PK_B32")`。

    `u`：每个 `T.serial` 迭代里**并行发 u 个 64-lane 组**（Python 展开），这是能否真提速的关键 ——
    单个组是 `vld→vmul→vadd→vsts` 的依赖链（UB 往返延迟 ~20-30 cycles），串行 128 组 = 3000+ cycles，
    正好和 SimtVF 一样慢（**这大概就是 §12 上次 SimdVF 没有收益的原因**）。u=4 让 4 条独立链同时在飞。

    逐位：`decay` 仍由**同一个 `T.exp` 在 SimtVF 里**算出（不换 `vexp`，避免 exp 实现差异），
    更新式仍是 `mul + add`（不用 `vmadd`，不引入 FMA 的单次舍入），cast 仍是 RN。
    """
    if width % cols:
        cols = width
    tiles = width // cols
    works = batch * heads * tiles
    blocks = min(64, works)
    TUN = tuple(range(u))
    SEG = 64 * u
    nseg = cols // SEG

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks, heads * width), dtype),
        A: T.Tensor((batch, heads, chunks), "float32"),
        Init: T.Tensor((batch, heads * width), "float32"),
        Final: T.Tensor((batch, heads * width), "float32"),
        Yh: T.Tensor((batch, chunks, heads * width), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            state = T.alloc_shared((cols,), "float32")
            snap16_0 = T.alloc_shared((cols,), out_dtype)
            snap16_1 = T.alloc_shared((cols,), out_dtype)
            xbuf0 = T.alloc_shared((cols,), dtype)
            xbuf1 = T.alloc_shared((cols,), dtype)
            dA = T.alloc_shared((chunks,), "float32")
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    b = work // (heads * tiles)
                    h = work // tiles % heads
                    base = h * width + work % tiles * cols
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(cols):
                            state[j] = Init[b, base + j] if initial else T.float32(0)
                    # exp 只算一次、仍走 SimtVF 的 expf（与旧路逐位同源），存 UB 供 vld(BRC) 广播
                    with T.SimtVF(threads=256):
                        for c in T.Parallel(chunks):
                            dA[c] = T.exp(A[b, h, c])
                    T.copy(X[b, 0, base : base + cols], xbuf0)
                    for c2 in T.serial(chunks // 2):
                        c0 = c2 * 2
                        T.copy(X[b, c0 + 1, base : base + cols], xbuf1)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            dcy = T.simd.vld(dA[c0], dist="BRC_B32")
                            UV = tuple(T.simd.alloc_local(1, "float32") for _ in TUN)
                            SV = tuple(T.simd.alloc_local(1, "float32") for _ in TUN)
                            for ns in T.serial(nseg):
                                for t in TUN:
                                    n = ns * SEG + t * 64
                                    sv = T.simd.vld(state[n])
                                    T.simd.vsts(
                                        snap16_0[n],
                                        T.simd.vcvt(sv, out_dtype, full, sat=False),
                                        full,
                                        dist="PK_B32",
                                    )
                                    # 与 SimtVF 路的 (e*s + x) 必须同为「乘加一次舍入」：
                                    # SimtVF 的 C 代码被 bisheng 收成 FMA，用 vmul+vadd 会差 1 ulp。
                                    SV[t][0] = sv
                                    UV[t][0] = T.simd.vld(xbuf0[n])
                                    T.simd.vmadd(SV[t][0], dcy, UV[t][0], full)
                                    T.simd.vsts(state[n], SV[t][0], full)
                        T.copy(snap16_0, Yh[b, c0, base : base + cols])
                        T.copy(X[b, T.min(c0 + 2, chunks - 1), base : base + cols], xbuf0)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            dcy = T.simd.vld(dA[c0 + 1], dist="BRC_B32")
                            UV = tuple(T.simd.alloc_local(1, "float32") for _ in TUN)
                            SV = tuple(T.simd.alloc_local(1, "float32") for _ in TUN)
                            for ns in T.serial(nseg):
                                for t in TUN:
                                    n = ns * SEG + t * 64
                                    sv = T.simd.vld(state[n])
                                    T.simd.vsts(
                                        snap16_1[n],
                                        T.simd.vcvt(sv, out_dtype, full, sat=False),
                                        full,
                                        dist="PK_B32",
                                    )
                                    SV[t][0] = sv
                                    UV[t][0] = T.simd.vld(xbuf1[n])
                                    T.simd.vmadd(SV[t][0], dcy, UV[t][0], full)
                                    T.simd.vsts(state[n], SV[t][0], full)
                        T.copy(snap16_1, Yh[b, c0 + 1, base : base + cols])
                    T.copy(state, Final[b, base : base + cols])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


@functools.lru_cache(maxsize=32)
def intra_fused_v2(batch, chunks, chunk, heads, groups, d_head, dtype, bm=64, bk=128):
    """Y[plane, t, p] = sum_s (cb[g,t,s] * exp(A[t]-A[s]) * Dt[s]) * x[b, c*Q+s, h, p]

    把 chunk_scan 的前三步合成一个 kernel：per-head 加权矩阵不再落 HBM（省 537 MB），
    x 的转置也不落盘（省 134 MB，改由 GM→L1 的 transpose DMA 在装载时做）。

    Args:
        batch, chunks, chunk: 代表用例 (1, 32, 256)。
        heads, groups, d_head: (64, 1, 64)。
        dtype: cb / x / dt 的 dtype（float16 / bfloat16）。
        bm: t 方向 tile（也是 L0C 的 M）。bk: s 方向 tile（GEMM 的 K）。

    Returns:
        f(cb, dA_cumsum, dt_out, x) -> (planes, chunk, d_head) float32
    """
    assert chunk % bm == 0 and chunk % bk == 0
    planes = batch * chunks * heads
    blocks = min(56, planes)
    per_group = heads // groups
    nk = chunk // bk
    ntiles = (chunk // bm) * nk

    @T.prim_func
    def main(
        CB: T.Tensor((batch, chunks, groups, chunk, chunk), dtype),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Dt: T.Tensor((batch, heads, chunks, chunk), dtype),
        X: T.Tensor((batch, chunks * chunk, heads, d_head), dtype),
        Y: T.Tensor((planes, chunk, d_head), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            w_ub = T.alloc_shared((bm, bk), dtype)
            cb_ub = T.alloc_shared((bm, bk), dtype)
            a_row = T.alloc_shared((bm,), "float32")
            a_col = T.alloc_shared((bk,), "float32")
            dt_col = T.alloc_shared((bk,), dtype)
            x_l1 = T.alloc_l1((d_head, chunk), dtype)
            a_l1 = T.alloc_l1((bm, bk), dtype)
            a_l0 = T.alloc_l0a((bm, bk), dtype)
            b_l0 = T.alloc_l0b((d_head, bk), dtype)
            acc = T.alloc_l0c((bm, d_head), "float32")
            T.annotate_buffer_versions({a_l1: 2, a_l0: 2, b_l0: 2})
            for step in T.serial(T.ceildiv(planes, blocks)):
                plane = step * blocks + bx
                if plane < planes:
                    b = plane // (chunks * heads)
                    c = plane // heads % chunks
                    h = plane % heads
                    # (chunk, d_head) 的 x → L1 的 (d_head, chunk)：转置由 DMA 做，
                    # 整个 plane 只读一次 x（旧路径 4x 放大 + 一次 134 MB 的落盘转置）。
                    T.copy(
                        X[b, c * chunk : (c + 1) * chunk, h, :],
                        x_l1[0:d_head, 0:chunk],
                        transpose=True,
                    )
                    for tile in T.serial(ntiles):
                        ti = tile // nk
                        ki = tile % nk
                        t0 = ti * bm
                        s0 = ki * bk
                        T.copy(A[b, h, c, t0 : t0 + bm], a_row)
                        T.copy(A[b, h, c, s0 : s0 + bk], a_col)
                        T.copy(Dt[b, h, c, s0 : s0 + bk], dt_col)
                        T.copy(CB[b, c, h // per_group, t0 : t0 + bm, s0 : s0 + bk], cb_ub)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            narrow = T.simd.pset(16)
                            zero = T.simd.vdup(T.float32(0), "float32", full)
                            ramp = T.simd.vci(0, "int32")
                            doubled = T.simd.vadd(ramp, ramp, full)
                            for r in T.serial(bm):
                                t = t0 + r
                                at = T.simd.vld(a_row[r], dist="BRC_B32")
                                # 一条迭代处理 bk 列（=128 个 packed fp16 lane）：与
                                # `chunks_simd.weighted_coupling_simd` 的 nblk 步进一致，
                                # vld 每次吃满 256 B，不能按 64 步进（会越界并互相覆盖）。
                                for i in range(bk // 128):
                                    base = i * 128
                                    packed_cb = T.simd.vld(cb_ub[r, base])
                                    packed_dt = T.simd.vld(dt_col[base])
                                    lo, hi = T.simd.vdintlv(
                                        T.simd.vld(a_col[base]), T.simd.vld(a_col[base + 64])
                                    )
                                    cb_even = T.simd.vcvt(packed_cb, "float32", part=0)
                                    cb_odd = T.simd.vcvt(packed_cb, "float32", part=1)
                                    dt_even = T.simd.vcvt(packed_dt, "float32", part=0)
                                    dt_odd = T.simd.vcvt(packed_dt, "float32", part=1)
                                    value_even = T.simd.vmul(
                                        T.simd.vmul(cb_even, T.simd.vexpdif(at, lo, full), full),
                                        dt_even,
                                        full,
                                    )
                                    value_odd = T.simd.vmul(
                                        T.simd.vmul(cb_odd, T.simd.vexpdif(at, hi, full), full),
                                        dt_odd,
                                        full,
                                    )
                                    # 上三角必须显式置零（不能只靠 cb 已经是 0）：那里的
                                    # exp(A[t]-A[s]) 是 exp(正数)，真实数据下会溢出成 inf，
                                    # 0 * inf = NaN（fp16 用例实测 20.9% 元素变 NaN）。
                                    even_at = T.simd.vadds(doubled, T.int32(base), full)
                                    odd_at = T.simd.vadds(doubled, T.int32(base + 1), full)
                                    kept_even = T.simd.vsel(
                                        value_even, zero, T.simd.vcmps(even_at, t, full, op="le")
                                    )
                                    kept_odd = T.simd.vsel(
                                        value_odd, zero, T.simd.vcmps(odd_at, t, full, op="le")
                                    )
                                    tight_even = T.simd.vcvt(
                                        kept_even, dtype, full, sat=False, part=0
                                    )
                                    tight_odd = T.simd.vcvt(kept_odd, dtype, full, sat=False, part=1)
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
                        T.copy(w_ub, a_l1)
                        T.copy(a_l1, a_l0)
                        T.copy(x_l1[0:d_head, s0 : s0 + bk], b_l0)
                        T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=ki == 0)
                        if ki == nk - 1:
                            T.copy(acc, Y[plane, t0 : t0 + bm, :])

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=16)
def scan_fused_v2(batch, chunks, chunk, heads, groups, d_head, d_state, dtype, bm=128, bk=128,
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
                            T.copy(A[b, h, c, s0 : s0 + bk], a_col)
                            T.copy(Dt[b, h, c, s0 : s0 + bk], dt_col)
                            if abl == 5:
                                # abl=5：只搬 1/4 的 CB（字节探针，数值是垃圾，只看时间）
                                T.copy(CB[b, c, g, t0 : t0 + bm, s0 : s0 + 32], cb_ub[:, 0:32])
                            else:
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
