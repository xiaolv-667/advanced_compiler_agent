"""Mamba2 波次均衡：A5 只有 28 个 AIC / 56 个 AIV，但 `_contract` 用 blocks=min(32,…)、
`weighted_x_v2` 用 blocks=min(64,…) —— 32>28、64>56 ⇒ 多出来的 block 只能排在第二波，
而每个 block 的 step 数不变（32 个 block 时 2048/32=64，28 个时 74；4 个核要做 128 步）。
本文件只把 grid 改成核数的整数倍，数学与顺序完全不变 ⇒ **逐位相同**。

实测（卡 5，`/tmp/m2ch/probe_stategemm3.py`，state gemm 单 kernel，同进程交错）：
  blocks=28 **68.0 / 69.3 µs** | blocks=32 96.2 / 121.3 µs | blocks=56 76.9 / 78.7 µs
  （2048 plane × 2 积，输出 torch.equal=True）

env：`M2BAL_CONTRACT_BLOCKS`（默认 28）、`M2BAL_WX_BLOCKS`（默认 56）。
安装方式：`import chunks_bal; chunks_bal.install()`（只在 env 门后调用，默认路径不变）。
"""
import functools
import os

import tilelang
import tilelang.ascend.language as T

_CONTRACT_BLOCKS = int(os.environ.get("M2BAL_CONTRACT_BLOCKS", "28"))
_WX_BLOCKS = int(os.environ.get("M2BAL_WX_BLOCKS", "56"))


def contract_balanced(
    batch, heads, groups, m, n, k, dtype, out_dtype, grouped_a=False, grouped_b=False, causal=False,
    a_layout="mk", b_layout="nk", bm=64, bn=64, bk=128
):
    # A 64x64 output tile fits the accumulator while retaining enough independent Cube work.
    # a_layout="km": A 在 GM 里是 (k, m)（例：chunk_state 的 weighted x 存成 (t, p)），此时用
    # GM→L1 的 transpose DMA 装载（与 gemm/bmm.py:83 同款），省掉一次 UB 内转置或一次
    # 逐元素标量散写。
    mt, nt = (m + bm - 1) // bm, (n + bn - 1) // bn
    tiles = mt * (mt + 1) // 2 if causal else mt * nt
    blocks = min(_CONTRACT_BLOCKS, batch * tiles)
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
        A: T.Tensor((abatch, k if a_layout == "km" else m, m if a_layout == "km" else k), dtype),
        B: T.Tensor(
            (bbatch, k if b_layout == "kn" else n, n if b_layout == "kn" else k), dtype
        ),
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
                        if a_layout == "km":
                            # 源 (kr, mr) → 目标 (mr, kr)：DN2NZ transpose DMA
                            T.copy(
                                A[ai, ki * bk : ki * bk + kr, row : row + mr],
                                a[:mr, :kr],
                                transpose=True,
                            )
                        else:
                            T.copy(A[ai, row : row + mr, ki * bk : ki * bk + kr], a[:mr, :kr])
                        if b_layout == "kn":
                            # 源 (kr, nr) → 目标 (nr, kr)：DN2NZ transpose DMA（与 a_layout="km" 同款）
                            T.copy(
                                B[bi, ki * bk : ki * bk + kr, col : col + nr],
                                b[:nr, :kr],
                                transpose=True,
                            )
                        else:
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


def weighted_x_balanced(batch, chunks, chunk, heads, width, dtype, dt_dtype):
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
    blocks = min(_WX_BLOCKS, planes)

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


def install(contract=True, wx=True):
    """把均衡版装进模块全局（在 op 构造之前调用）。"""
    import tileops.kernels.ascend.mamba.chunks as _ch
    import tileops.kernels.ascend.mamba.chunks_v2 as _cv2
    if contract:
        _ch._contract = contract_balanced
    if wx:
        _cv2.weighted_x_v2 = weighted_x_balanced
        _ch.weighted_x_v2 = weighted_x_balanced
