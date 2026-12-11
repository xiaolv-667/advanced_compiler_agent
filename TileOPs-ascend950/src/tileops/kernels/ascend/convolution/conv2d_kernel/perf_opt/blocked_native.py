"""Multi-channel L1 staging for large dilated 2D convolutions."""

import functools
import math

import tilelang
import tilelang.ascend.language as T
from tilelang.layout import make_ascend_major_k_layout

from tileops.kernels.ascend.convolution.conv2d_kernel import csrc_include


@functools.lru_cache(maxsize=32)
def _blocked_native_contract(
    batch, ci, co, size, out, window, stride, pad, dilation, dtype, cube_cores
):
    _, h, w = size
    _, oh, ow = out
    _, kh, kw = window
    _, sh, sw = stride
    _, ph, pw = pad
    _, dh, dw = dilation
    cblock, bm = 64, 64
    bk = kh * kw * 16
    slices = cblock // 16
    group_k = slices * bk
    kt = ci // cblock
    packed = ci * kh * kw
    mt = co // bm
    plane = oh * ow
    wanted = max(1, cube_cores // (batch * mt))
    bn = min(224, ((plane + wanted * 16 - 1) // (wanted * 16)) * 16)
    nt = (plane + bn - 1) // bn
    tiles = batch * mt * nt
    cores = min(cube_cores, tiles)
    fh = ((ow - 1 + bn + ow - 1) // ow - 1) * sh + (kh - 1) * dh + 1
    align = 16 // math.gcd(w, 16)
    fh = (fh + align - 1) // align * align
    right = max(0, (ow - 1) * sw + (kw - 1) * dw + 1 - w - pw)
    assert ci % cblock == co % bm == 0
    assert 2 * (fh * w * cblock + bm * group_k) * 2 <= 512 * 1024
    assert bn * bk * 2 <= 65536 and bm * bk * 2 <= 65536
    quant = 16 if dtype == "bfloat16" else 1

    @T.prim_func
    def main(
        X: T.Tensor((batch, ci, h * w), dtype),
        W: T.Tensor((co, packed), dtype),
        UnusedBias: T.Tensor((co,), dtype),
        Y: T.Tensor((batch, co, plane), dtype),
    ):
        with T.Kernel(cores) as core:
            xl = T.alloc_l1((2, fh * w, cblock), dtype)
            wl = T.alloc_l1((2, bm, group_k), dtype)
            a = T.alloc_l0a((bn, bk), dtype)
            b = T.alloc_l0b((bm, bk), dtype)
            acc = T.alloc_l0c((bn, bm), "float32")
            T.annotate_layout(
                {xl: make_ascend_major_k_layout(xl), b: make_ascend_major_k_layout(b)}
            )
            T.annotate_buffer_versions({xl: 1, wl: 1, a: 1, b: 1, acc: 1})
            with T.Cube():
                for step in T.serial(T.ceildiv(tiles, cores)):
                    index = step * cores + core
                    if index < tiles:
                        ni = index % nt * bn
                        mi = index // nt % mt * bm
                        bi = index // (nt * mt)
                        base = ni // ow * sh - ph
                        begin = T.max(0, base)
                        count = T.max(0, T.min(h, base + fh) - begin)
                        T.ascend_set_flag("MTE1_MTE2", 0)
                        T.ascend_set_flag("MTE1_MTE2", 1)
                        T.ascend_set_flag("M_MTE1", 2)
                        for ki in T.serial(kt + 1):
                            if ki < kt:
                                slot = ki % 2
                                T.ascend_wait_flag("MTE1_MTE2", slot)
                                if count < fh:
                                    T.fill(xl[slot, :, :], T.cast(0, dtype))
                                    T.ascend_pipe_barrier("PIPE_MTE2")
                                if count > 0:
                                    T.copy(
                                        X[
                                            bi,
                                            ki * cblock : ki * cblock + cblock,
                                            begin * w : (begin + count) * w,
                                        ],
                                        xl[
                                            slot, (begin - base) * w : (begin - base + count) * w, :
                                        ],
                                        transpose=True,
                                    )
                                T.copy(
                                    W[mi : mi + bm, ki * group_k : ki * group_k + group_k],
                                    wl[slot, :, :],
                                )
                                T.ascend_set_flag("MTE2_MTE1", slot)
                            if ki > 0:
                                previous = ki - 1
                                slot = previous % 2
                                T.ascend_wait_flag("MTE2_MTE1", slot)
                                for sub in T.serial(slices):
                                    T.ascend_wait_flag("M_MTE1", 2)
                                    T.copy(wl[slot, :, sub * bk : sub * bk + bk], b)
                                    T.evaluate(
                                        T.call_extern(
                                            "void",
                                            "tileops::conv_resident_img",
                                            T.access_ptr(a, "w"),
                                            T.access_ptr(xl[slot, 0, 0], "r"),
                                            fh,
                                            w,
                                            pw,
                                            right,
                                            bk,
                                            bn,
                                            ni % ow,
                                            sub * bk,
                                            sh,
                                            sw,
                                            kh,
                                            kw,
                                            dh,
                                            dw,
                                            cblock,
                                        )
                                    )
                                    if sub == slices - 1:
                                        T.ascend_set_flag("MTE1_MTE2", slot)
                                    T.ascend_set_flag("MTE1_M", 2)
                                    T.ascend_wait_flag("MTE1_M", 2)
                                    T.gemm(
                                        a,
                                        b,
                                        acc,
                                        transpose_B=True,
                                        clear_accum=(previous == 0 and sub == 0),
                                    )
                                    T.ascend_set_flag("M_MTE1", 2)
                        T.ascend_wait_flag("MTE1_MTE2", 0)
                        T.ascend_wait_flag("MTE1_MTE2", 1)
                        T.ascend_wait_flag("M_MTE1", 2)
                        T.ascend_set_flag("M_FIX", 0)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "tileops::conv_native_store",
                                T.access_ptr(Y[bi, mi, ni], "w"),
                                T.access_ptr(acc, "r"),
                                bm,
                                T.min(bn, plane - ni),
                                plane,
                                bn,
                                quant,
                            )
                        )
                        T.ascend_set_flag("FIX_M", 0)
                        T.ascend_wait_flag("FIX_M", 0)

    return tilelang.compile(
        main, target="ascend", out_idx=-1, compile_flags=csrc_include("ascend_convolution.h")
    )
