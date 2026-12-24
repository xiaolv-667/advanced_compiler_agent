"""Single-token top-k expert MLP. Both projections use the original route order."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T


def make_gate(tile_o=256, tile_k=128, stages=3, blocks=24):
    # Like _m_grouped_program_gated, but no prefix sums or expert scan.
    tiles = 768 // tile_o
    steps = 8 * tiles // blocks
    assert 8 * tiles == blocks * steps
    dtype = "bfloat16"

    @T.prim_func
    def main(
        X: T.Tensor((1, 2048), dtype),
        B: T.Tensor((128, 1536, 2048), dtype),
        Ids: T.Tensor((1, 8), "int32"),
        Y: T.Tensor((8, 768), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a1 = T.alloc_l1((16, 2048), dtype)
            g1 = T.alloc_l1((tile_o, tile_k), dtype)
            u1 = T.alloc_l1((tile_o, tile_k), dtype)
            a0 = T.alloc_l0a((16, 32), dtype)
            g0 = T.alloc_l0b((tile_o, 32), dtype)
            u0 = T.alloc_l0b((tile_o, 32), dtype)
            ag = T.alloc_l0c((16, tile_o), "float32")
            au = T.alloc_l0c((16, tile_o), "float32")
            gv = T.alloc_shared((16, tile_o // 2), "float32")
            uv = T.alloc_shared((16, tile_o // 2), "float32")
            yv = T.alloc_shared((16, tile_o // 2), dtype)
            T.annotate_buffer_versions({a1: 1, g1: stages, u1: stages, a0: 2, g0: 2, u0: 2})
            # Both route tiles consume this same token. Keep it resident in L1.
            T.copy(X[0:1, :], a1[0:1, :])
            for step in T.serial(steps):
                idx = step * blocks + bx
                r = idx // tiles
                j = idx % tiles * tile_o
                e = Ids[0, r]
                T.assume(e >= 0 and e < 128)
                for ki in T.Pipelined(2048 // tile_k, num_stages=stages):
                    k = ki * tile_k
                    T.copy(B[e, j:j+tile_o, k:k+tile_k], g1, l2_cache_ctrl="NOTALLOC_CLEAN")
                    T.copy(B[e, 768+j:768+j+tile_o, k:k+tile_k], u1, l2_cache_ctrl="NOTALLOC_CLEAN")
                    for m in range(tile_k // 32):
                        s = m * 32
                        T.copy(a1[0:1, k+s:k+s+32], a0[0:1, :])
                        T.copy(g1[:, s:s+32], g0)
                        T.copy(u1[:, s:s+32], u0)
                        T.gemm(a0[0:1, :], g0, ag[0:1, :], transpose_B=True, clear_accum=(ki == 0 and m == 0))
                        T.gemm(a0[0:1, :], u0, au[0:1, :], transpose_B=True, clear_accum=(ki == 0 and m == 0))
                T.dual_copy(ag[0:1, :], gv[0:1, :])
                T.dual_copy(au[0:1, :], uv[0:1, :])
                with T.SimtVF(threads=tile_o // 2):
                    for i in T.Parallel(tile_o // 2):
                        g = gv[0, i]
                        yv[0, i] = T.cast(g * (T.float32(1.0) / (T.float32(1.0) + T.exp(T.float32(-1.0) * g))) * uv[0, i], dtype)
                T.dual_copy(yv[0:1, :], Y[r:r+1, j:j+tile_o])

    return main


def make_down(tile_n=96, tile_k=256, stages=6):
    # 21 Cubes own 96 columns each. The final Cube owns the last 32.
    routes = tuple(range(8))
    dtype = "bfloat16"

    @T.prim_func
    def main(
        X: T.Tensor((8, 768), dtype),
        B: T.Tensor((128, 2048, 768), dtype),
        Ids: T.Tensor((1, 8), "int32"),
        W: T.Tensor((1, 8), "float32"),
        Y: T.Tensor((1, 2048), dtype),
    ):
        with T.Kernel(22) as bx:
            # Flatten in K so every L0A transfer starts on fractal row zero.
            # One 12 KiB DMA replaces 16 small transfers inside the route loop.
            flat = T.reshape(X, (1, 8 * 768))
            a1 = T.alloc_l1((16, 8 * 768), dtype)
            b1 = T.alloc_l1((tile_n, tile_k), dtype)
            a0 = T.alloc_l0a((16, 128), dtype)
            b0 = T.alloc_l0b((tile_n, 128), dtype)
            acc = T.alloc_l0c((16, tile_n), "float32")
            x = T.alloc_shared((8, 64), "float32")
            w = T.alloc_shared((8,), "float32")
            y = T.alloc_shared((1, 64), dtype)
            T.annotate_buffer_versions({a1: 1, b1: stages, a0: 2, b0: 2})
            j = bx * tile_n
            cols = T.min(tile_n, 2048 - j)
            T.copy(W[0, :], w)
            T.copy(flat[0:1, :], a1[0:1, :])
            for r in T.serial(8):
                e = Ids[0, r]
                T.assume(e >= 0 and e < 128)
                for ki in T.Pipelined(768 // tile_k, num_stages=stages):
                    k = ki * tile_k
                    T.copy(B[e, j:j+cols, k:k+tile_k], b1[0:cols, :], l2_cache_ctrl="NOTALLOC_CLEAN")
                    for m in range(tile_k // 128):
                        s = m * 128
                        pos = r * 768 + k + s
                        T.copy(a1[0:1, pos:pos+128], a0[0:1, :])
                        T.copy(b1[0:cols, s:s+128], b0[0:cols, :])
                        T.gemm(a0[0:1, :], b0[0:cols, :], acc[0:1, 0:cols], transpose_B=True, clear_accum=(ki == 0 and m == 0))
                if bx < 21:
                    T.dual_copy(acc[0:1, :], x[r:r+1, :48])
                else:
                    T.dual_copy(acc[0:1, :32], x[r:r+1, :16])
            with T.SimdVF():
                full = T.simd.update_mask(cols // 2, 32)
                weighted = T.simd.alloc_local(1, "float32")
                for route in routes:
                    # Preserve the projected BF16 rounding before weighting.
                    packed = T.simd.vcvt(T.simd.vld(x[route, 0]), dtype, part=0)
                    xr = T.simd.vcvt(packed, "float32", part=0)
                    wr = T.simd.vdup(w[route], "float32", full)
                    if route == 0:
                        weighted[0] = T.simd.vmul(xr, wr, full)
                    else:
                        T.simd.vmula(weighted[0], xr, wr, full)
                z = T.simd.vcvt(weighted[0], dtype, part=0)
                T.simd.vsts(y[0, 0], z, full, dist="PK_B32")
            if bx < 21:
                T.dual_copy(y[:, :48], Y[0:1, j:j+tile_n])
            else:
                T.dual_copy(y[:, :16], Y[0:1, j:j+32])

    return main


@lru_cache(maxsize=1)
def _compile():
    cfg = {"tl.enable_fast_math": False}
    return (
        tilelang.compile(make_gate(), target="ascend", out_idx=-1, pass_configs=cfg),
        tilelang.compile(make_down(), target="ascend", out_idx=[], pass_configs=cfg),
    )


def run_single_token(hidden, gate_up, down, ids, weights, out):
    gate_fn, down_fn = _compile()
    activated = gate_fn(hidden, gate_up, ids)
    down_fn(activated, down, ids, weights, out)
