"""Ascend 950 (A5 / dav-3510) 单趟 TopKSelectFwdOp 选择 kernel（SimdVF）v4。

**本轮（b-topk4）：粗筛降维度（bf16 域 128-lane 压缩）已落地并接线。**

实测环境：card 0；``work/perf/peak.py`` 实测 matmul 371.6 TFLOPS、HBM **1588.2 GB/s**
（/tmp/peak-0d.json）。同结构纯 DMA 地板 = 1.525 ms（MBU 88%）。

| 形状 | v3（``cd140eda…``） | v4（本文件） | 现行 dispatch(torch.topk) |
|---|---|---|---|
| b32-s2k 65536x8192 k64 | 2.875 ms / MBU 46.5% | **2.651 ms / MBU 50.4%（min 2.631）** | 6.6 ms |
| wide64k 8192x4096 k32 | 0.374 ms | **0.359 ms（min，med 0.37~0.42 随负载）** | 2.335 ms |
| smoke 1024x1024 k32 | 0.120 ms | **0.112~0.14 ms（min 0.112）** | ~0.03 ms 内核 |

接线（``topk_select.py`` md5 ``c165f99c…``）：全窗 + G==1 + ``行数×行宽 >= 4M`` 才走本
kernel，smoke(1.05M) 仍走原 torch.topk 快路（小形状 SIMD 无优势，零回归）。

v4 相对 v3 的改动：

1. **输入按 bf16 视图 DMA**：``index_score.view(torch.bfloat16)`` 是零拷贝视图，
   GM->UB 的字节数不变（一个 fp32 = 两个 bf16 槽），所以 DMA 成本不变，UB 占用减半。
2. **粗筛阈值**：fp32 域的分组最大/二分不变（128 组，v3 同款），末尾
   ``vcvt(t0, bfloat16, ROUND_Z)`` + ``vdupv`` 得到 ``tc = trunc_bf16(T0)``。
   bf16 截断（向零）是**单调不减**函数，故 ``x >= T0 => trunc(x) >= trunc(T0) = tc``，
   粗筛**不会漏候选**（比"再降 1~2 ulp"更紧，且无需额外 op）。
3. **压实降到 b16 域 128 lane/指令**：``vld2(dist="DINTLV_B16")`` 一次读 512B
   产出 pair[1] = 每个 fp32 的高 16 位（= bf16 截断值，pair[0] 是低 16 位），
   然后 ``vcmp(b16) -> vusqz(int16) -> vadd/vsel/vselr 计数 -> vscatter(uint16)``，
   每 128 元素 10 op（v3 是每 64 元素 9 op，即每 128 元素 18 op）⇒ 压实段 ~-44%。
4. **候选精确值**：``vgather2`` 按 2i / 2i+1 分别取低/高半（16-bit 元素偏移），
   ``vintlv`` 交织回 32 位位型，``reinterpret`` 成 float32x64 —— **逐位等于原 fp32**，
   所以第 3 步的 32 位精确定值和不漏候选的不变式都保住了。
5. 流数 4->2、每流槽位 64->128（仍是 256 个候选容量），让精确阶段仍是 4 个 64-lane
   向量（成本与 v3 相同），同时把压实向量数从 128 降到 64。
6. 块数选择要求 ``nstep >= 4``（小形状不再退化成 nstep=1，smoke 因此回到正常水平）。

**已实测排除的原语/方案**（不要重复踩）：

* ``vld(dist="DS_B16")`` 在**奇数元素偏移**上会硬件越界（error 507035，非法地址），
  只能 512B 对齐用；语义与 ``vld2(DINTLV_B16)`` 的 pair[1] 相同（高 16 位）。
* bf16 域**没有**跨 lane 归约：``vcadd/vcmax/vcmin``(asc_reduce_*) 对 bfloat16 无重载，
  所以分组最大仍在 fp32 域做；``vci`` 也不支持 uint16（用 int16 + reinterpret）。
* ``vdupv`` 的 ``pos`` 参数被模板忽略（永远 POS_LOWEST），不能广播最高 lane；
  跨 lane 广播用 ``vselr``（寄存器 gather，int16 src + uint16 idx 可用）。
* 压实 10 op/128 元素里计数推进仍占 3 op（``vadd/vselr/vadd``）：``vcgadd`` 只给
  datablock 和，``vcadd`` 对 int16 输出 u32x64（64 lane）无法广播回 128 lane。

一个 work item = 一行窗口（``seq_len_kv`` 个 float32），DRAM 只读一遍：

1. **阈值 T0**：跨块分组 ``vmax``（64 个 128-元素块 -> va/vb 各 64 lane，共 128 组）->
   ``vcmin/vcmax`` 得下界/上界 -> 12 步浮点二分。不变式 ``count(分组最大值 >= T0) >= k``。
2. **粗筛阈值** ``tc = trunc_bf16(T0)``（bf16 域单调，保不漏）。
3. **压实候选下标**：2 路流，``vscatter`` 按 rank 写到 ``cnt + rank``（int16 域 128 lane）。
4. **精确第 k 大 T\\***：候选下标 -> ``vgather2`` 取回原 fp32 位型（无效 lane 盖 -inf），
   32 步二分；不变式 ``count(cand >= lo) >= k > count(cand >= hi)``。
5. **输出**：先压 ``> T*``（g < k 个），再在其后追加 ``== T*`` 补齐 k 个。

槽位容量：每路 128（共 256）。任一路计数 > 128 时 ``Info`` 报出，``forward`` 回退设备
topk（全同值行就落这条路径）。跨行残留的 cidx 都是上一行的合法下标（< n），只在
``lane < cnt`` 时被 gather，故块首清零一次即可。
"""

import functools
import os
from typing import ClassVar

import torch

import tilelang
import tilelang.ascend.language as T

from tileops.kernels.attention.topk_select import (
    TopKSelectCall,
    TopKSelectFwdInterface,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendTopKSelectSimdKernel", "supports"]

NACC = 2  # 流式累加器个数（每个 128 个候选槽）
SLOT = 128  # 每流槽位数
CH = 128  # 粗筛块宽：一个 b16x128 向量覆盖的 fp32 元素数
VEC = 64  # float32 向量 lane 数
BISECT = 12  # T0 二分步数
POS = "POS_LOWEST"
PIPE_STAGES = int(os.environ.get("TOPK_PIPE", "2"))


def _blocks_for(rows: int) -> int:
    """块数：优先让 nstep = rows/blocks >= 4，流水才有意义（smoke 形状关键）。"""
    for blocks in (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        if rows % blocks == 0 and rows // blocks >= 4:
            return blocks
    for blocks in (1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        if rows % blocks == 0:
            return blocks
    return 1


def supports(call: TopKSelectCall) -> bool:
    """全窗 + G==1 + fp32 + k<=64 + 形状整除时走本 kernel。"""
    if call.kv_group != 1 or call.dtype != torch.float32 or call.out_dtype != torch.int32:
        return False
    if call.topk <= 0 or call.topk > 64:
        return False
    n = call.seq_len_kv
    # 块宽 CH=128 个 fp32 元素（= 256 个 bf16 槽）；下标用 uint16，故 2*n 必须 < 65536
    if n % CH or n < 2 * NACC * CH or 2 * n > 65535:
        return False
    return call.batch * call.seq_len >= 1


@functools.lru_cache(maxsize=16)
def _topk_select_simd(rows: int, n: int, k: int):
    nchunk = n // CH
    blocks = _blocks_for(rows)
    nstep = rows // blocks

    @T.prim_func
    def main(
        XB: T.Tensor((rows, 2 * n), "bfloat16"),
        Out: T.Tensor((rows, k), "int32"),
        Info: T.Tensor((rows,), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            xb = T.alloc_shared((2 * n,), "bfloat16")
            cidx = T.alloc_shared((NACC * SLOT,), "uint16")
            outf = T.alloc_shared((VEC,), "int32")
            info = T.alloc_shared((1,), "int32")
            # cidx 只需在块首清零：跨行残留的都是上一行的合法下标（< n），
            # 且只在 lane < cnt 时被 gather，安全。
            with T.SimdVF():
                mz = T.simd.pset(16)
                z16 = T.simd.vdup(T.uint16(0), "uint16", mz)
                for j in T.serial(NACC):
                    T.simd.vsts(cidx[j * SLOT], z16, mz)
            for step in T.Pipelined(nstep, num_stages=PIPE_STAGES):
                T.copy(XB[step * blocks + bx, : 2 * n], xb[: 2 * n])
                with T.SimdVF():
                    full = T.simd.pset(32)
                    m16 = T.simd.pset(16)
                    one_mask = T.simd.pset(32, "PAT_VL1")
                    one16 = T.simd.pset(16, "PAT_VL1")
                    zero_f = T.simd.vdup(T.float32(0), "float32", full)
                    one_f = T.simd.vdup(T.float32(1), "float32", full)
                    half_f = T.simd.vdup(T.float32(0.5), "float32", full)
                    k_f = T.simd.vdup(T.float32(k), "float32", full)
                    ninf = T.simd.vdup(T.float32(float("-inf")), "float32", full)
                    one_i16 = T.simd.vdup(T.int16(1), "int16", m16)
                    zero_i16 = T.simd.vdup(T.int16(0), "int16", m16)
                    lane32 = T.simd.vci(0, "int32")
                    zero_i32 = T.simd.vdup(T.int32(0), "int32", full)
                    one_i32 = T.simd.vdup(T.int32(1), "int32", full)
                    ramp16 = T.simd.vci(0, "int16")
                    idx127 = T.simd.vdup(T.uint16(127), "uint16", m16)
                    acc = T.simd.alloc_local((1,), "bfloat16")
                    va = T.simd.alloc_local((1,), "float32")
                    vb = T.simd.alloc_local((1,), "float32")
                    t0 = T.simd.alloc_local((1,), "float32")
                    hi = T.simd.alloc_local((1,), "float32")
                    cum = T.simd.alloc_local((1,), "float32")
                    tst = T.simd.alloc_local((1,), "float32")
                    tc = T.simd.alloc_local((1,), "bfloat16")
                    nrun = T.simd.alloc_local((1,), "int32")
                    outv = T.simd.alloc_local((1,), "uint32")
                    eqv = T.simd.alloc_local((1,), "uint32")
                    c0 = T.simd.alloc_local((1,), "int16")
                    c1 = T.simd.alloc_local((1,), "int16")
                    cnt = T.simd.alloc_local((1,), "int16")
                    a0 = T.simd.alloc_local((1,), "uint32")
                    a1 = T.simd.alloc_local((1,), "uint32")
                    a2 = T.simd.alloc_local((1,), "uint32")
                    a3 = T.simd.alloc_local((1,), "uint32")
                    v0 = T.simd.alloc_local((1,), "float32")
                    v1 = T.simd.alloc_local((1,), "float32")
                    v2 = T.simd.alloc_local((1,), "float32")
                    v3 = T.simd.alloc_local((1,), "float32")

                    # ---- 1) T0：跨块分组 vmax + 12 步二分（不变式 count >= k）
                    #     vld2(DINTLV_B16) 读 512B(256 个 bf16 = 128 个 fp32)，
                    #     pair[0]/pair[1] 是偶数/奇数 bf16 槽；vintlv 交织回两个
                    #     float32 向量（低/高 64 个元素），位型与原 fp32 完全一致。
                    # 分组最大直接在 bf16 域做（pair[1] = 高 16 位，128 lane 一次），
                    # 再 vcvt 回 fp32 做二分（bf16 截断单调 => 不变式 count >= k 仍成立）
                    acc[0] = T.simd.vld2(xb[0], dist="DINTLV_B16")[1]
                    for i in T.serial(nchunk - 1):
                        acc[0] = T.simd.vmax(
                            acc[0],
                            T.simd.vld2(xb[(i + 1) * 2 * CH], dist="DINTLV_B16")[1],
                            m16,
                        )
                    va[0] = T.simd.vcvt(acc[0], "float32", part=0)
                    vb[0] = T.simd.vcvt(acc[0], "float32", part=1)
                    t0[0] = T.simd.vdupv(
                        T.simd.vcmin(T.simd.vmin(va[0], vb[0], full), full),
                        full,
                        POS,
                    )
                    hi[0] = T.simd.vdupv(
                        T.simd.vcmax(T.simd.vmax(va[0], vb[0], full), full),
                        full,
                        POS,
                    )
                    for _ in T.serial(BISECT):
                        mid = T.simd.vmul(
                            T.simd.vadd(t0[0], hi[0], full), half_f, full
                        )
                        tot = T.simd.vadd(
                            T.simd.vsel(
                                one_f,
                                zero_f,
                                T.simd.vcmp(va[0], mid, full, op="ge"),
                            ),
                            T.simd.vsel(
                                one_f,
                                zero_f,
                                T.simd.vcmp(vb[0], mid, full, op="ge"),
                            ),
                            full,
                        )
                        enough = T.simd.vcmp(
                            T.simd.vdupv(T.simd.vcadd(tot, full), full, POS),
                            k_f,
                            full,
                            op="ge",
                        )
                        hi[0] = T.simd.vsel(hi[0], mid, enough)
                        t0[0] = T.simd.vsel(mid, t0[0], enough)

                    # ---- 2) 粗筛阈值 tc = trunc_bf16(T0)，广播到 128 lane
                    #     bf16 截断向零且单调不减 => x >= T0 时 trunc(x) >= tc
                    tc[0] = T.simd.vdupv(
                        T.simd.vcvt(t0[0], "bfloat16", round="ROUND_Z"),
                        m16,
                        POS,
                    )

                    # ---- 3) 2 路流 128-lane 压实候选下标（int16 域）
                    c0[0] = zero_i16
                    c1[0] = zero_i16
                    # 块 0 -> 流 0
                    keep = T.simd.vcmp(
                        T.simd.vld2(xb[0], dist="DINTLV_B16")[1], tc[0], m16, op="ge"
                    )
                    rank = T.simd.vusqz(keep, "int16")
                    T.simd.vscatter(
                        T.reinterpret(ramp16, "uint16x128"),
                        cidx[0],
                        T.reinterpret(rank, "uint16x128"),
                        keep,
                    )
                    c0[0] = T.simd.vselr(
                        T.simd.vadd(
                            rank, T.simd.vsel(one_i16, zero_i16, keep), m16
                        ),
                        idx127,
                    )
                    # 块 1 -> 流 1
                    keep = T.simd.vcmp(
                        T.simd.vld2(xb[2 * CH], dist="DINTLV_B16")[1],
                        tc[0],
                        m16,
                        op="ge",
                    )
                    rank = T.simd.vusqz(keep, "int16")
                    T.simd.vscatter(
                        T.reinterpret(
                            T.simd.vadds(ramp16, T.int16(CH), m16), "uint16x128"
                        ),
                        cidx[SLOT],
                        T.reinterpret(rank, "uint16x128"),
                        keep,
                    )
                    c1[0] = T.simd.vselr(
                        T.simd.vadd(
                            rank, T.simd.vsel(one_i16, zero_i16, keep), m16
                        ),
                        idx127,
                    )
                    for i in T.unroll(nchunk // 2 - 1, unroll_factor=4):
                        # 块 2i+2 -> 流 0
                        keep = T.simd.vcmp(
                            T.simd.vld2(
                                xb[(2 * i + 2) * 2 * CH], dist="DINTLV_B16"
                            )[1],
                            tc[0],
                            m16,
                            op="ge",
                        )
                        rank = T.simd.vusqz(keep, "int16")
                        T.simd.vscatter(
                            T.reinterpret(
                                T.simd.vadds(
                                    ramp16, T.int16((2 * i + 2) * CH), m16
                                ),
                                "uint16x128",
                            ),
                            cidx[0],
                            T.reinterpret(
                                T.simd.vadd(c0[0], rank, m16), "uint16x128"
                            ),
                            keep,
                        )
                        c0[0] = T.simd.vadd(
                            c0[0],
                            T.simd.vselr(
                                T.simd.vadd(
                                    rank,
                                    T.simd.vsel(one_i16, zero_i16, keep),
                                    m16,
                                ),
                                idx127,
                            ),
                            m16,
                        )
                        # 块 2i+3 -> 流 1
                        keep = T.simd.vcmp(
                            T.simd.vld2(
                                xb[(2 * i + 3) * 2 * CH], dist="DINTLV_B16"
                            )[1],
                            tc[0],
                            m16,
                            op="ge",
                        )
                        rank = T.simd.vusqz(keep, "int16")
                        T.simd.vscatter(
                            T.reinterpret(
                                T.simd.vadds(
                                    ramp16, T.int16((2 * i + 3) * CH), m16
                                ),
                                "uint16x128",
                            ),
                            cidx[SLOT],
                            T.reinterpret(
                                T.simd.vadd(c1[0], rank, m16), "uint16x128"
                            ),
                            keep,
                        )
                        c1[0] = T.simd.vadd(
                            c1[0],
                            T.simd.vselr(
                                T.simd.vadd(
                                    rank,
                                    T.simd.vsel(one_i16, zero_i16, keep),
                                    m16,
                                ),
                                idx127,
                            ),
                            m16,
                        )

                    # ---- 4) 候选精确值：gather 低/高半 + vintlv 还原 fp32 位型
                    T.simd.mem_bar("VST_VLD")
                    iv0 = T.simd.vld(cidx[0])
                    iv1 = T.simd.vld(cidx[SLOT])
                    vm0 = T.simd.vcmp(ramp16, c0[0], m16, op="lt")
                    vm1 = T.simd.vcmp(ramp16, c1[0], m16, op="lt")
                    i2a = T.simd.vadd(iv0, iv0, m16)
                    i2b = T.simd.vadd(iv1, iv1, m16)
                    g0 = T.simd.vintlv(
                        T.simd.vgather2(
                            xb[0], T.reinterpret(i2a, "uint16x128"), vm0
                        ),
                        T.simd.vgather2(
                            xb[0],
                            T.reinterpret(
                                T.simd.vadds(i2a, T.int16(1), m16), "uint16x128"
                            ),
                            vm0,
                        ),
                    )
                    g1 = T.simd.vintlv(
                        T.simd.vgather2(
                            xb[0], T.reinterpret(i2b, "uint16x128"), vm1
                        ),
                        T.simd.vgather2(
                            xb[0],
                            T.reinterpret(
                                T.simd.vadds(i2b, T.int16(1), m16), "uint16x128"
                            ),
                            vm1,
                        ),
                    )
                    v0[0] = T.simd.vsel(
                        T.reinterpret(g0[0], "float32x64"),
                        ninf,
                        T.simd.punpack(vm0, 0),
                    )
                    v1[0] = T.simd.vsel(
                        T.reinterpret(g0[1], "float32x64"),
                        ninf,
                        T.simd.punpack(vm0, 1),
                    )
                    v2[0] = T.simd.vsel(
                        T.reinterpret(g1[0], "float32x64"),
                        ninf,
                        T.simd.punpack(vm1, 0),
                    )
                    v3[0] = T.simd.vsel(
                        T.reinterpret(g1[1], "float32x64"),
                        ninf,
                        T.simd.punpack(vm1, 1),
                    )
                    a0[0] = T.simd.vunpack(iv0, 0)
                    a1[0] = T.simd.vunpack(iv0, 1)
                    a2[0] = T.simd.vunpack(iv1, 0)
                    a3[0] = T.simd.vunpack(iv1, 1)

                    # ---- 5) 精确第 k 大 T*：候选值上二分 32 步（固定步数）
                    # 不变式：count(cand >= lo) >= k > count(cand >= hi)。
                    cum[0] = t0[0]
                    hi[0] = T.simd.vdupv(
                        T.simd.vcmax(
                            T.simd.vmax(
                                T.simd.vmax(v0[0], v1[0], full),
                                T.simd.vmax(v2[0], v3[0], full),
                                full,
                            ),
                            full,
                        ),
                        full,
                        POS,
                    )
                    for _ in T.serial(32):
                        mid = T.simd.vmul(
                            T.simd.vadd(cum[0], hi[0], full), half_f, full
                        )
                        tot = T.simd.vadd(
                            T.simd.vsel(
                                one_f,
                                zero_f,
                                T.simd.vcmp(v0[0], mid, full, op="ge"),
                            ),
                            T.simd.vsel(
                                one_f,
                                zero_f,
                                T.simd.vcmp(v1[0], mid, full, op="ge"),
                            ),
                            full,
                        )
                        tot = T.simd.vadd(
                            tot,
                            T.simd.vsel(
                                one_f,
                                zero_f,
                                T.simd.vcmp(v2[0], mid, full, op="ge"),
                            ),
                            full,
                        )
                        tot = T.simd.vadd(
                            tot,
                            T.simd.vsel(
                                one_f,
                                zero_f,
                                T.simd.vcmp(v3[0], mid, full, op="ge"),
                            ),
                            full,
                        )
                        enough = T.simd.vcmp(
                            T.simd.vdupv(T.simd.vcadd(tot, full), full, POS),
                            k_f,
                            full,
                            op="ge",
                        )
                        cum[0] = T.simd.vsel(mid, cum[0], enough)
                        hi[0] = T.simd.vsel(hi[0], mid, enough)
                    tst[0] = cum[0]

                    # ---- 6a) 严格 > T* 的候选（g < k 个）
                    outv[0] = a0[0]
                    nrun[0] = zero_i32
                    mg = T.simd.vcmp(v0[0], tst[0], full, op="gt")
                    shf = T.reinterpret(
                        T.simd.vmax(
                            T.simd.vsub(lane32, nrun[0], full), zero_i32, full
                        ),
                        "uint32x64",
                    )
                    outv[0] = T.simd.vsel(
                        outv[0],
                        T.simd.vselr(T.simd.vsqz(a0[0], mg), shf),
                        T.simd.vcmp(lane32, nrun[0], full, op="lt"),
                    )
                    nrun[0] = T.simd.vadd(
                        nrun[0],
                        T.simd.vdupv(
                            T.simd.vcadd(
                                T.simd.vsel(one_i32, zero_i32, mg), full
                            ),
                            full,
                            POS,
                        ),
                        full,
                    )
                    mg = T.simd.vcmp(v1[0], tst[0], full, op="gt")
                    shf = T.reinterpret(
                        T.simd.vmax(
                            T.simd.vsub(lane32, nrun[0], full), zero_i32, full
                        ),
                        "uint32x64",
                    )
                    outv[0] = T.simd.vsel(
                        outv[0],
                        T.simd.vselr(T.simd.vsqz(a1[0], mg), shf),
                        T.simd.vcmp(lane32, nrun[0], full, op="lt"),
                    )
                    nrun[0] = T.simd.vadd(
                        nrun[0],
                        T.simd.vdupv(
                            T.simd.vcadd(
                                T.simd.vsel(one_i32, zero_i32, mg), full
                            ),
                            full,
                            POS,
                        ),
                        full,
                    )
                    mg = T.simd.vcmp(v2[0], tst[0], full, op="gt")
                    shf = T.reinterpret(
                        T.simd.vmax(
                            T.simd.vsub(lane32, nrun[0], full), zero_i32, full
                        ),
                        "uint32x64",
                    )
                    outv[0] = T.simd.vsel(
                        outv[0],
                        T.simd.vselr(T.simd.vsqz(a2[0], mg), shf),
                        T.simd.vcmp(lane32, nrun[0], full, op="lt"),
                    )
                    nrun[0] = T.simd.vadd(
                        nrun[0],
                        T.simd.vdupv(
                            T.simd.vcadd(
                                T.simd.vsel(one_i32, zero_i32, mg), full
                            ),
                            full,
                            POS,
                        ),
                        full,
                    )
                    mg = T.simd.vcmp(v3[0], tst[0], full, op="gt")
                    shf = T.reinterpret(
                        T.simd.vmax(
                            T.simd.vsub(lane32, nrun[0], full), zero_i32, full
                        ),
                        "uint32x64",
                    )
                    outv[0] = T.simd.vsel(
                        outv[0],
                        T.simd.vselr(T.simd.vsqz(a3[0], mg), shf),
                        T.simd.vcmp(lane32, nrun[0], full, op="lt"),
                    )
                    gcnt = T.simd.vadd(
                        nrun[0],
                        T.simd.vdupv(
                            T.simd.vcadd(
                                T.simd.vsel(one_i32, zero_i32, mg), full
                            ),
                            full,
                            POS,
                        ),
                        full,
                    )

                    # ---- 6b) == T* 的候选，接到 gcnt 之后凑满 k 个
                    eqv[0] = a0[0]
                    nrun[0] = zero_i32
                    me = T.simd.vcmp(v0[0], tst[0], full, op="eq")
                    shf = T.reinterpret(
                        T.simd.vmax(
                            T.simd.vsub(lane32, nrun[0], full), zero_i32, full
                        ),
                        "uint32x64",
                    )
                    eqv[0] = T.simd.vsel(
                        eqv[0],
                        T.simd.vselr(T.simd.vsqz(a0[0], me), shf),
                        T.simd.vcmp(lane32, nrun[0], full, op="lt"),
                    )
                    nrun[0] = T.simd.vadd(
                        nrun[0],
                        T.simd.vdupv(
                            T.simd.vcadd(
                                T.simd.vsel(one_i32, zero_i32, me), full
                            ),
                            full,
                            POS,
                        ),
                        full,
                    )
                    me = T.simd.vcmp(v1[0], tst[0], full, op="eq")
                    shf = T.reinterpret(
                        T.simd.vmax(
                            T.simd.vsub(lane32, nrun[0], full), zero_i32, full
                        ),
                        "uint32x64",
                    )
                    eqv[0] = T.simd.vsel(
                        eqv[0],
                        T.simd.vselr(T.simd.vsqz(a1[0], me), shf),
                        T.simd.vcmp(lane32, nrun[0], full, op="lt"),
                    )
                    nrun[0] = T.simd.vadd(
                        nrun[0],
                        T.simd.vdupv(
                            T.simd.vcadd(
                                T.simd.vsel(one_i32, zero_i32, me), full
                            ),
                            full,
                            POS,
                        ),
                        full,
                    )
                    me = T.simd.vcmp(v2[0], tst[0], full, op="eq")
                    shf = T.reinterpret(
                        T.simd.vmax(
                            T.simd.vsub(lane32, nrun[0], full), zero_i32, full
                        ),
                        "uint32x64",
                    )
                    eqv[0] = T.simd.vsel(
                        eqv[0],
                        T.simd.vselr(T.simd.vsqz(a2[0], me), shf),
                        T.simd.vcmp(lane32, nrun[0], full, op="lt"),
                    )
                    nrun[0] = T.simd.vadd(
                        nrun[0],
                        T.simd.vdupv(
                            T.simd.vcadd(
                                T.simd.vsel(one_i32, zero_i32, me), full
                            ),
                            full,
                            POS,
                        ),
                        full,
                    )
                    me = T.simd.vcmp(v3[0], tst[0], full, op="eq")
                    shf = T.reinterpret(
                        T.simd.vmax(
                            T.simd.vsub(lane32, nrun[0], full), zero_i32, full
                        ),
                        "uint32x64",
                    )
                    eqv[0] = T.simd.vsel(
                        eqv[0],
                        T.simd.vselr(T.simd.vsqz(a3[0], me), shf),
                        T.simd.vcmp(lane32, nrun[0], full, op="lt"),
                    )
                    # 把 == T* 的候选接到 gcnt 之后
                    shf = T.reinterpret(
                        T.simd.vmax(
                            T.simd.vsub(lane32, gcnt, full), zero_i32, full
                        ),
                        "uint32x64",
                    )
                    outv[0] = T.simd.vsel(
                        outv[0],
                        T.simd.vselr(eqv[0], shf),
                        T.simd.vcmp(lane32, gcnt, full, op="lt"),
                    )
                    T.simd.vsts(outf[0], outv[0], full)
                    # Info = 2 路计数的最大值（> 128 时槽位可能溢出 -> 上层回退）
                    T.simd.vsts(
                        info[0],
                        T.simd.vcvt(
                            T.simd.vmax(c0[0], c1[0], m16), "int32", part=0
                        ),
                        one_mask,
                        dist="ONEPT_B32",
                        extent=1,
                    )
                T.copy(outf[:k], Out[step * blocks + bx, :k])
                T.copy(info[:1], Info[step * blocks + bx : step * blocks + bx + 1])

    return tilelang.compile(main, target="ascend", out_idx=[1, 2])


class _PackedInputKernel:
    """把 ``(rows, n)`` 的 fp32 视图零拷贝转成 bf16 视图后喂给编译好的 kernel。

    对外保持 ``kernel(x_fp32)`` 的调用形式（对拍脚本直接调 kernel）。
    """

    def __init__(self, kern, rows: int, n: int) -> None:
        self._kern = kern
        self._rows = rows
        self._n = n

    def __call__(self, flat: torch.Tensor):
        packed = flat.contiguous().view(self._rows, self._n).view(torch.bfloat16)
        return self._kern(packed.view(self._rows, 2 * self._n))


class AscendTopKSelectSimdKernel(Kernel, TopKSelectFwdInterface):
    """单趟 DMA + UB 内选择的全窗 top-k（Ascend 950 / dav-3510 SimdVF）。"""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None
    max_candidates: ClassVar[int] = SLOT

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if not supports(call):
            return "unsupported shape for the single-pass SIMD top-k"
        return None

    def __init__(self, call: TopKSelectCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(
            device_index=call.device.index if call.device is not None else None
        )
        self.call = call
        self.rows = call.batch * call.seq_len
        self.kernel = _PackedInputKernel(
            _topk_select_simd(self.rows, call.seq_len_kv, call.topk),
            self.rows,
            call.seq_len_kv,
        )

    def forward(
        self, index_score: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
    ) -> torch.Tensor:
        call = self.call
        rows, n, k = self.rows, call.seq_len_kv, call.topk
        flat = index_score.contiguous().view(rows, n)
        # 零拷贝 bf16 视图：一个 fp32 = 两个 bf16 槽，DMA 字节数不变
        out, info = self.kernel(flat)
        if int(info.max().item()) > self.max_candidates:
            # 槽位溢出（大量同值行）：回退设备 topk，保证语义正确
            picked = torch.topk(flat, k, dim=-1, sorted=False).indices
            return (
                picked.view(call.batch, call.seq_len, 1, k)
                .to(call.out_dtype)
                .contiguous()
            )
        return out.view(call.batch, call.seq_len, 1, k).to(call.out_dtype).contiguous()
