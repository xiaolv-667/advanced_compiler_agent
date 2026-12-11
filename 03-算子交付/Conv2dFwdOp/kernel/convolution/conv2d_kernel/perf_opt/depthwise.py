"""Depthwise 3x3 using one DMA-loaded channel tile per Vector core."""

import functools

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


@functools.lru_cache(maxsize=64)
def _depthwise_3x3(batch, channels, h, w, dtype, has_bias, vector_cores):
    pitch = (w + 32 + 15) // 16 * 16
    output_pitch = (w + 15) // 16 * 16
    cores = min(vector_cores, batch * channels)

    @T.prim_func
    def main(
        X: T.Tensor((batch, channels, h, w), dtype),
        W: T.Tensor((channels, 9), dtype),
        Bias: T.Tensor((channels,), dtype),
        Y: T.Tensor((batch, channels, h, w), dtype),
    ):
        with T.Kernel(cores) as core:
            raw = T.alloc_shared((h + 2, pitch), dtype)
            weights = T.alloc_shared((16,), dtype)
            output = T.alloc_shared((h, output_pitch), dtype)
            bias_ub = T.alloc_shared((16,), dtype)
            for step in T.serial(T.ceildiv(batch * channels, cores)):
                job = step * cores + core
                if job < batch * channels:
                    bi, ci = job // channels, job % channels
                    T.copy(X[bi, ci, :, :], raw[1 : h + 1, 16 : w + 16])
                    T.copy(W[ci, :], weights[:9])
                    with T.SimtVF(threads=256):
                        for i, j in T.Parallel(h + 2, pitch):
                            if i == 0 or i == h + 1 or j == 15 or j == w + 16:
                                raw[i, j] = T.cast(0, dtype)
                    if has_bias:
                        T.copy(Bias[ci : ci + 1], bias_ub[:1])
                    with T.SimdVF():
                        full16 = S.pset(16)
                        full32 = S.pset(32)
                        lane32 = S.vci(T.int32(0), "int32")
                        zero = S.vdup(T.float32(0), "float32", full32)
                        lane = S.vshrs(
                            T.reinterpret(S.vci(T.int16(0), "int16"), "uint16x128"),
                            T.uint16(1),
                            full16,
                        )
                        for row in T.serial(h):
                            for part in T.serial(T.ceildiv(w, 64)):
                                remaining = T.min(64, w - part * 64)
                                active16 = S.update_mask(T.cast(remaining * 2, "uint32"), 16)
                                active32 = S.update_mask(T.cast(remaining, "uint32"), 32)
                                acc = S.alloc_local((1,), "float32")
                                acc[0] = S.vdup(T.float32(0), "float32", full32)
                                for ky in T.unroll(3):
                                    for kx in T.unroll(3):
                                        offset = S.vadds(
                                            lane, T.cast(part * 64 + 15 + kx, "uint16"), full16
                                        )
                                        values = S.vcvt(
                                            S.vgather2(raw[row + ky, 0], offset, active16),
                                            "float32",
                                            active32,
                                            part=0,
                                        )
                                        weight = S.vcvt(
                                            S.vld(weights[ky * 3 + kx], "BRC_B16"),
                                            "float32",
                                            full32,
                                            part=0,
                                        )
                                        if row + ky >= 1 and row + ky <= h:
                                            x = S.vadds(
                                                lane32, T.cast(part * 64 + kx - 1, "int32"), full32
                                            )
                                            valid = S.pand(
                                                S.vcmps(x, T.int32(0), full32, "ge"),
                                                S.vcmps(x, T.int32(w), full32, "lt"),
                                                full32,
                                            )
                                            product = S.vsel(
                                                S.vmul(values, weight, active32), zero, valid
                                            )
                                            acc[0] = S.vadd(acc[0], product, active32)
                                if has_bias:
                                    acc[0] = S.vadd(
                                        acc[0],
                                        S.vcvt(
                                            S.vld(bias_ub[0], "BRC_B16"), "float32", full32, part=0
                                        ),
                                        active32,
                                    )
                                narrowed = S.vcvt(
                                    acc[0], dtype, active32, round="ROUND_R", sat=False, part=0
                                )
                                S.vsts(output[row, part * 64], narrowed, active32, "PK_B32")
                    T.copy(output[:, :w], Y[bi, ci, :, :])

    return tilelang.compile(main, target="ascend", out_idx=-1)
