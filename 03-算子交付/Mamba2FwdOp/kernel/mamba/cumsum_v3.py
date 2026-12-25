"""Mamba2 chunk-local dA cumsum —— 三输出版（在 ``scans._cumsum`` 基础上加 ``Last``）。

数学、扫描顺序、dtype 都与 ``scans._cumsum`` **逐位相同**；新增的唯一东西是
``Last[b,h,c] = dA_cumsum[b,h,c,chunk-1]``（每个 chunk 的末值，fp32），
好让 composite 层不必再做 ``dA_cumsum[..., chunk-1].contiguous()``
（那次 torch 拷贝要按 1 KB 步长读 2 MB，实测 device 7.7 us）。

``tile_h`` / ``blocks`` 可以覆盖（默认与原实现完全一致），供扫参用。

平台：Ascend 950（A5 / dav-3510）。本文件由 work/perf 的 m2-trim 任务新增，不改动 scans.py。
"""

import functools
import math

import tilelang
import tilelang.ascend.language as T

__all__ = ["cumsum3"]


@functools.lru_cache(maxsize=64)
def cumsum3(batch, length, heads, chunk, dtype, bias, softplus, lower, upper,
            tile_h=None, blocks=None):
    chunks = length // chunk
    # Sixteen adjacent heads make the source gather contiguous while bounding UB storage.
    tile_h = min(16, heads) if tile_h is None else min(tile_h, heads)
    staged_inputs = heads % tile_h == 0 and heads % 8 == 0
    groups = (heads + tile_h - 1) // tile_h
    blocks = min(64, batch * chunks * groups) if blocks is None else min(blocks, batch * chunks * groups)
    stages = (chunk - 1).bit_length()

    @T.prim_func
    def main(
        X: T.Tensor((batch, length, heads), "float32"),
        A: T.Tensor((heads,), "float32"),
        Bias: T.Tensor((heads,), "float32"),
        D: T.Tensor((batch, heads, chunks, chunk), dtype),
        Y: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Last: T.Tensor((batch, heads, chunks), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            values = T.alloc_shared((tile_h, chunk), "float32")
            scratch = T.alloc_shared((tile_h, chunk), "float32")
            dt = T.alloc_shared((tile_h, chunk), dtype)
            raw = T.alloc_shared((chunk, tile_h), "float32")
            scales = T.alloc_shared((tile_h,), "float32")
            biases = T.alloc_shared((tile_h,), "float32")
            for step in T.serial(T.ceildiv(batch * chunks * groups, blocks)):
                work = step * blocks + bx
                if work < batch * chunks * groups:
                    b = work // (chunks * groups)
                    c = work // groups % chunks
                    h0 = work % groups * tile_h
                    # Stage regular head tiles once; avoid three scalar GM reads
                    # per element. Irregular head tails retain the guarded gather.
                    if staged_inputs:
                        T.copy(X[b, c * chunk : (c + 1) * chunk, h0 : h0 + tile_h], raw)
                        T.copy(A[h0 : h0 + tile_h], scales)
                        if bias:
                            T.copy(Bias[h0 : h0 + tile_h], biases)
                    with T.SimtVF(threads=256):
                        for t, h in T.Parallel(chunk, tile_h):
                            if h0 + h < heads:
                                v = raw[t, h] if staged_inputs else X[b, c * chunk + t, h0 + h]
                                if bias:
                                    v = v + (biases[h] if staged_inputs else Bias[h0 + h])
                                if softplus:
                                    v = T.if_then_else(v > 20, v, T.log(1 + T.exp(T.min(v, 20))))
                                v = T.max(v, lower)
                                if math.isfinite(upper):
                                    v = T.min(v, upper)
                                dt[h, t] = T.cast(v, dtype)
                                values[h, t] = v * (scales[h] if staged_inputs else A[h0 + h])
                    if chunk % 64 == 0:
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            index = T.simd.vci(T.int32(0), "int32")
                            zero_i = T.simd.vdup(T.int32(0), "int32")
                            zero = T.simd.vdup(T.float32(0), "float32")
                            for h in T.serial(tile_h):
                                carry = T.simd.alloc_local(1, "float32")
                                carry[0] = zero
                                for segment in T.serial(chunk // 64):
                                    prefix = T.simd.alloc_local(1, "float32")
                                    prefix[0] = T.simd.vld(values[h, segment * 64])
                                    for shift in T.unroll(6):
                                        active = T.simd.vcmps(
                                            index, T.int32(1 << shift), mask, op="ge"
                                        )
                                        earlier = T.simd.vmax(
                                            T.simd.vsub(
                                                index,
                                                T.simd.vdup(T.int32(1 << shift), "int32"),
                                                mask,
                                            ),
                                            zero_i,
                                            mask,
                                        )
                                        contribution = T.simd.vsel(
                                            T.simd.vselr(prefix[0], earlier), zero, active
                                        )
                                        prefix[0] = T.simd.vadd(prefix[0], contribution, mask)
                                    prefix[0] = T.simd.vadd(prefix[0], carry[0], mask)
                                    T.simd.vsts(values[h, segment * 64], prefix[0], mask)
                                    carry[0] = T.simd.vselr(
                                        prefix[0], T.simd.vdup(T.int32(63), "int32")
                                    )
                    else:
                        for level in T.unroll(stages):
                            with T.SimtVF(threads=256):
                                for h, t in T.Parallel(tile_h, chunk):
                                    if level % 2 == 0:
                                        scratch[h, t] = values[h, t] + T.if_then_else(
                                            t >= (1 << level),
                                            values[h, T.max(0, t - (1 << level))],
                                            0,
                                        )
                                    else:
                                        values[h, t] = scratch[h, t] + T.if_then_else(
                                            t >= (1 << level),
                                            scratch[h, T.max(0, t - (1 << level))],
                                            0,
                                        )
                    valid_heads = T.min(tile_h, heads - h0)
                    T.copy(dt[:valid_heads, :], D[b, h0 : h0 + valid_heads, c, :])
                    if chunk % 64 == 0 or stages % 2 == 0:
                        # 12-10：这 8~16 个标量 GM store 原来写成 device 侧 `T.serial` 循环，
                        # 一条一条串行吃 GM 往返延迟 ⇒ 单 kernel 实测 +4 us（31.5 vs 27.6）。
                        # 放进 SimtVF 让每个 lane 发一条，延迟重叠。
                        with T.SimtVF(threads=256):
                            for h in T.Parallel(tile_h):
                                if h0 + h < heads:
                                    Last[b, h0 + h, c] = values[h, chunk - 1]
                        T.copy(values[:valid_heads, :], Y[b, h0 : h0 + valid_heads, c, :])
                    else:
                        with T.SimtVF(threads=256):
                            for h in T.Parallel(tile_h):
                                if h0 + h < heads:
                                    Last[b, h0 + h, c] = scratch[h, chunk - 1]
                        T.copy(scratch[:valid_heads, :], Y[b, h0 : h0 + valid_heads, c, :])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4, 5])


