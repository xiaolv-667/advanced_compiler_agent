"""weighted_x 的第二版（env 门：``TILEOPS_MAMBA2_WX2=1`` 才装；默认文件与默认实现一字不改）。

12-16 探针（work/perf/wx_probe.py / wx_probe3.py，卡 5，ffts device，--flush read）：
  cur  = chunks_bal.weighted_x_balanced                       99.10 us
  copy = 同样 DMA 图案、完全去掉 VF/A/Dt                       95.82 us
  pipe = 全量数学 + 双缓冲预取（逐位相同）                      96.23 us
  read 微基准：X 的 128B burst × 256 行（跨步 8KB）  1143 GB/s
              X 的 256B burst（2 head 合并读）     **1468 GB/s**
  写 32KB 连续 1095 GB/s。
⇒ 缺口 ~16 us 在「单 head 的 128B 跨步读」，不在 VF（VF 暴露 ~3.3us，双缓冲只能回收 ~2.9us）。

本文件：**同一 chunk 的 2 个 head 合并成一次 DMA**（X 读 256 行 × 256B，跨步 8KB），
Y 仍是一条 64KB 连续写。数学逐元素不变（exp 仍走 SimtVF 的 expf、vcvt/vmul 同序）⇒ 逐位相同。
每 super-plane = 2 plane ⇒ 2048/2=1024 task / 56 block = 19 step（20..55 号 block 18 step），
任务槽效率 96.2%（原 98.8%），多损约 2.2us，换读侧 +28% 带宽。

env：
  TILEOPS_MAMBA2_WX2=1   启用（默认 0，不装）
  M2WX_L2ST=1            Y 的 store 走 WBH_FV(8)（默认 4=NOTALLOC）
  M2WX_BLOCKS            grid 上限（默认 56）
  M2WX_H                 每个 super-plane 合并的 head 数（默认 2；仅支持 2）
"""
import functools
import os

import tilelang
import tilelang.ascend.language as T

from tileops.kernels.ascend.mamba import chunks_bal as _bal

# 在 chunks_bal.install() 之后仍拿到未打补丁的原实现（供非常规 shape 回退）
_ORIG_WX = _bal.weighted_x_balanced


def _build(batch, chunks, chunk, heads, width, dtype, dt_dtype, hgrp, blocks_cap, l2st):
    assert hgrp == 2 and heads % 2 == 0 and dtype == "float16" and width % 64 == 0
    planes = batch * chunks * heads
    groups = planes // hgrp
    blocks = min(blocks_cap, groups)
    l2_ctrl = 8 if l2st else None

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks * chunk, heads, width), dtype),
        Dt: T.Tensor((batch, heads, chunks, chunk), dt_dtype),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Seq: T.Tensor((batch, chunks * chunk), "int32"),
        Y: T.Tensor((planes, chunk, width), dtype),
    ):
        with T.Kernel(blocks) as bx:
            xbuf = T.alloc_shared((chunk, hgrp, width), dtype)
            obuf = T.alloc_shared((hgrp, chunk, width), dtype)
            arow = T.alloc_shared((hgrp, chunk), "float32")
            dtrow = T.alloc_shared((hgrp, chunk), dt_dtype)
            wrow = T.alloc_shared((hgrp, chunk), "float32")
            for step in T.serial(T.ceildiv(groups, blocks)):
                g = step * blocks + bx
                if g < groups:
                    b = g // (chunks * (heads // hgrp))
                    c = g // (heads // hgrp) % chunks
                    h0 = g % (heads // hgrp) * hgrp
                    # 2 head 合并读：源行距 heads*width，行宽 2*width*2B。
                    T.copy(X[b, c * chunk : (c + 1) * chunk, h0 : h0 + hgrp, :width], xbuf)
                    T.copy(A[b, h0 : h0 + hgrp, c, :chunk], arow)
                    T.copy(Dt[b, h0 : h0 + hgrp, c, :chunk], dtrow)
                    last0 = arow[0, chunk - 1]
                    with T.SimtVF(threads=256):
                        for t in T.Parallel(chunk):
                            wrow[0, t] = T.exp(T.min(last0 - arow[0, t], 0)) * T.cast(
                                dtrow[0, t], "float32"
                            )
                    last1 = arow[1, chunk - 1]
                    with T.SimtVF(threads=256):
                        for t in T.Parallel(chunk):
                            wrow[1, t] = T.exp(T.min(last1 - arow[1, t], 0)) * T.cast(
                                dtrow[1, t], "float32"
                            )
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for hp in T.serial(hgrp):
                            for t in T.serial(chunk):
                                wt = T.simd.vld(wrow[hp, t], dist="BRC_B32")
                                for seg in T.serial(width // 64):
                                    n = seg * 64
                                    xv = T.simd.vcvt(
                                        T.simd.vld(xbuf[t, hp, n], dist="UNPK_B16"),
                                        "float32",
                                        full,
                                        part=0,
                                    )
                                    T.simd.vsts(
                                        obuf[hp, t, n],
                                        T.simd.vcvt(
                                            T.simd.vmul(wt, xv, full), dtype, full, sat=False
                                        ),
                                        full,
                                        dist="PK_B32",
                                    )
                    # Y 的 2 个 plane 在 (c,h,t,p) 布局下紧邻 ⇒ 一条 64KB 连续写。
                    T.copy(
                        obuf,
                        Y[g * hgrp : g * hgrp + hgrp, :, :],
                        l2_cache_ctrl=l2_ctrl,
                    )

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=32)
def _cached(batch, chunks, chunk, heads, width, dtype, dt_dtype, hgrp, blocks_cap, l2st):
    return _build(batch, chunks, chunk, heads, width, dtype, dt_dtype, hgrp, blocks_cap, l2st)


def weighted_x_balanced2(batch, chunks, chunk, heads, width, dtype, dt_dtype):
    if (
        dtype != "float16"
        or heads % 2 != 0
        or width % 64 != 0
        or chunk % 64 != 0
    ):
        return _ORIG_WX(batch, chunks, chunk, heads, width, dtype, dt_dtype)
    hgrp = min(2, int(os.environ.get("M2WX_H", "2")))
    blocks_cap = max(1, int(os.environ.get("M2WX_BLOCKS", "56")))
    l2st = os.environ.get("M2WX_L2ST", "0") in ("1", "true", "True")
    return _cached(batch, chunks, chunk, heads, width, dtype, dt_dtype, hgrp, blocks_cap, int(l2st))


def install():
    """把 2-head 版装进 chunks_bal 模块（之后 chunks_bal.install() 会把它写进 chunks/chunks_v2）。"""
    _bal.weighted_x_balanced = weighted_x_balanced2
