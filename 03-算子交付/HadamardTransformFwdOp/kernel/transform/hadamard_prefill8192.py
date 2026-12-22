"""Persistent fused Hadamard prefill kernel for n = 8192 (bf16).

H_8192 = H_64 (x) H_128: stage 1 is a Cube GEMM applying H_128 to every
128-wide chunk; stage 2 applies H_64 across the 64 chunks of each row in UB
with fp32 SIMD H_8 register butterflies (two passes per 64-column half).
The input is read once and the output written once; the factor weight is
loaded to L1/L0 once per persistent block.
"""

import tilelang
import tilelang.ascend.language as T


@T.macro
def _h8_butterfly(reg, tmp, full):
    tmp[0] = reg[0]
    reg[0] = T.simd.vadd(reg[0], reg[1], full)
    reg[1] = T.simd.vsub(tmp[0], reg[1], full)
    tmp[0] = reg[2]
    reg[2] = T.simd.vadd(reg[2], reg[3], full)
    reg[3] = T.simd.vsub(tmp[0], reg[3], full)
    tmp[0] = reg[4]
    reg[4] = T.simd.vadd(reg[4], reg[5], full)
    reg[5] = T.simd.vsub(tmp[0], reg[5], full)
    tmp[0] = reg[6]
    reg[6] = T.simd.vadd(reg[6], reg[7], full)
    reg[7] = T.simd.vsub(tmp[0], reg[7], full)
    tmp[0] = reg[0]
    reg[0] = T.simd.vadd(reg[0], reg[2], full)
    reg[2] = T.simd.vsub(tmp[0], reg[2], full)
    tmp[0] = reg[1]
    reg[1] = T.simd.vadd(reg[1], reg[3], full)
    reg[3] = T.simd.vsub(tmp[0], reg[3], full)
    tmp[0] = reg[4]
    reg[4] = T.simd.vadd(reg[4], reg[6], full)
    reg[6] = T.simd.vsub(tmp[0], reg[6], full)
    tmp[0] = reg[5]
    reg[5] = T.simd.vadd(reg[5], reg[7], full)
    reg[7] = T.simd.vsub(tmp[0], reg[7], full)
    tmp[0] = reg[0]
    reg[0] = T.simd.vadd(reg[0], reg[4], full)
    reg[4] = T.simd.vsub(tmp[0], reg[4], full)
    tmp[0] = reg[1]
    reg[1] = T.simd.vadd(reg[1], reg[5], full)
    reg[5] = T.simd.vsub(tmp[0], reg[5], full)
    tmp[0] = reg[2]
    reg[2] = T.simd.vadd(reg[2], reg[6], full)
    reg[6] = T.simd.vsub(tmp[0], reg[6], full)
    tmp[0] = reg[3]
    reg[3] = T.simd.vadd(reg[3], reg[7], full)
    reg[7] = T.simd.vsub(tmp[0], reg[7], full)


def build_prefill8192(rows: int, n: int = 8192, tile_r: int = 2, dtype: str = "bfloat16"):
    fa = 128
    chunks = n // fa
    if chunks != 64:
        raise ValueError(f"fused prefill8192 requires n=8192, got {n}")
    if rows % tile_r:
        raise ValueError(f"rows={rows} must be divisible by tile_r={tile_r}")
    block_m = tile_r * chunks
    total_tiles = rows // tile_r
    try:
        from tilelang.carver.arch.driver import get_num_cube_cores

        grid = min(total_tiles, int(get_num_cube_cores() or 28))
    except Exception:
        grid = min(total_tiles, 28)
    iters = (total_tiles + grid - 1) // grid
    half_m = block_m // 2
    rows_per_aiv = tile_r // 2

    @T.prim_func
    def main(
        X: T.Tensor((rows * chunks, fa), dtype),
        W: T.Tensor((fa, fa), dtype),
        O: T.Tensor((rows * chunks, fa), dtype),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            a_l1 = T.alloc_l1((block_m, fa), dtype)
            b_l1 = T.alloc_l1((fa, fa), dtype)
            a_l0 = T.alloc_l0a((block_m, fa), dtype)
            b_l0 = T.alloc_l0b((fa, fa), dtype)
            c_l0c = T.alloc_l0c((block_m, fa), "float32")
            c_ub = T.alloc_shared((half_m, fa), "float32")
            o_ub = T.alloc_shared((half_m, fa), dtype)
            T.annotate_buffer_versions({
                a_l1: 1, b_l1: 1, a_l0: 1, b_l0: 1, c_l0c: 1, c_ub: 1, o_ub: 1,
            })
            T.copy(W[0:fa, 0:fa], b_l1)
            T.copy(b_l1, b_l0)
            for step in T.serial(iters):
                tile = step * grid + bx
                if tile < total_tiles:
                    m0 = tile * block_m
                    T.copy(X[m0 : m0 + block_m, 0:fa], a_l1, l2_cache_ctrl="NOTALLOC_KEEP")
                    T.copy(a_l1, a_l0)
                    T.gemm(a_l0, b_l0, c_l0c, transpose_B=True, clear_accum=True)
                    T.dual_copy(c_l0c, c_ub)

                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        reg = T.simd.alloc_local(8, "float32")
                        tmp = T.simd.alloc_local(1, "float32")
                        for rr in T.serial(rows_per_aiv):
                            base = rr * chunks
                            for ch in T.serial(2):
                                col = ch * 64
                                # H_8 on low three chunk bits within each 8-chunk group.
                                for g in T.serial(8):
                                    off = base + g * 8
                                    for k in T.unroll(8):
                                        reg[k] = T.simd.vld(c_ub[off + k, col])
                                    _h8_butterfly(reg, tmp, full)
                                    for k in T.unroll(8):
                                        T.simd.vsts(c_ub[off + k, col], reg[k], full)
                                # H_8 on high three chunk bits (stride 8 chunks).
                                for t in T.serial(8):
                                    off = base + t
                                    for k in T.unroll(8):
                                        reg[k] = T.simd.vld(c_ub[off + k * 8, col])
                                    _h8_butterfly(reg, tmp, full)
                                    for k in T.unroll(8):
                                        T.simd.vsts(c_ub[off + k * 8, col], reg[k], full)
                        for r in T.serial(half_m):
                            vf0 = T.simd.vld(c_ub[r, 0])
                            vh0 = T.simd.vcvt(vf0, dtype, full, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(o_ub[r, 0], vh0, full, dist="PK_B32", extent=64)
                            vf1 = T.simd.vld(c_ub[r, 64])
                            vh1 = T.simd.vcvt(vf1, dtype, full, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(o_ub[r, 64], vh1, full, dist="PK_B32", extent=64)

                    out0 = m0 + sid * half_m
                    T.copy(o_ub, O[out0 : out0 + half_m, 0:fa], l2_cache_ctrl="WBH_FV")

    return tilelang.compile(main, target="ascend", out_idx=[])
