"""Fused fp16 prefill Hadamard kernel for the Ascend 950 vector/cube mix.

For n = 4096 with base_order = 1 the Sylvester transform is H_64 (x) H_64.
The existing fp16 path casts the whole input to float32 to preserve the 1e-3
comparison floor, then runs two float32 GEMMs through global memory.  This
kernel keeps the intermediate in the Cube accumulator and UB:

* stage 1: each mixed block takes 8 rows of 4096 = 512 rows of 64 and runs
  ``X @ (H_64 / 64)^T`` as one fp16 Cube GEMM with fp32 accumulation;
* L0C -> UB splits the 4 rows belonging to each AIV with an M-split dual copy;
* stage 2: a SIMD VF applies H_64 = H_8 (x) H_8 across the 64 rows of each
  row block in fp32.  Each H_8 is a register-blocked 3-level butterfly on
  eight 64-lane vectors, so the UB traffic drops to two rounds of 8-vector
  load/store instead of six full passes; the result casts once to fp16 before
  the contiguous output store.

The intermediate values therefore stay fp32 in UB and are never rounded to
fp16, so the 1e-3 fp16 tolerance is preserved without the global float32
intermediate plane.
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


def build_fp16_prefill(rows: int, n: int, tile_r: int = 8, dtype: str = "float16"):
    fa = fb = 64
    if n != fa * fb:
        raise ValueError(f"fused fp16 prefill requires n=4096, got {n}")
    if rows % tile_r:
        raise ValueError(f"rows={rows} must be divisible by tile_r={tile_r}")
    block_m = tile_r * fa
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
        X: T.Tensor((rows * fa, fb), dtype),
        W: T.Tensor((fb, fb), dtype),
        O: T.Tensor((rows * fa, fb), dtype),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            a_l1 = T.alloc_l1((block_m, fb), dtype)
            b_l1 = T.alloc_l1((fb, fb), dtype)
            a_l0 = T.alloc_l0a((block_m, fb), dtype)
            b_l0 = T.alloc_l0b((fb, fb), dtype)
            c_l0c = T.alloc_l0c((block_m, fb), "float32")
            c_ub = T.alloc_shared((half_m, fb), "float32")
            o_ub = T.alloc_shared((half_m, fb), dtype)
            T.annotate_buffer_versions({
                a_l1: 1, b_l1: 1, a_l0: 1, b_l0: 1, c_l0c: 1, c_ub: 1, o_ub: 1,
            })
            T.copy(W[0:fb, 0:fb], b_l1)
            T.copy(b_l1, b_l0)
            for step in T.serial(iters):
                tile = step * grid + bx
                if tile < total_tiles:
                    m0 = tile * block_m
                    T.copy(X[m0 : m0 + block_m, 0:fb], a_l1, l2_cache_ctrl="NOTALLOC_KEEP")
                    T.copy(a_l1, a_l0)
                    T.gemm(a_l0, b_l0, c_l0c, transpose_B=True, clear_accum=True)
                    T.dual_copy(c_l0c, c_ub)

                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        reg = T.simd.alloc_local(8, "float32")
                        tmp = T.simd.alloc_local(1, "float32")
                        for rr in T.serial(rows_per_aiv):
                            base = rr * fa
                            for g in T.serial(8):
                                off = base + g * 8
                                for k in T.unroll(8):
                                    reg[k] = T.simd.vld(c_ub[off + k, 0])
                                _h8_butterfly(reg, tmp, full)
                                for k in T.unroll(8):
                                    T.simd.vsts(c_ub[off + k, 0], reg[k], full)
                            for t in T.serial(8):
                                for k in T.unroll(8):
                                    reg[k] = T.simd.vld(c_ub[base + t + 8 * k, 0])
                                _h8_butterfly(reg, tmp, full)
                                for k in T.unroll(8):
                                    T.simd.vsts(c_ub[base + t + 8 * k, 0], reg[k], full)
                        for r in T.serial(half_m):
                            vf = T.simd.vld(c_ub[r, 0])
                            vh = T.simd.vcvt(vf, dtype, full, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(o_ub[r, 0], vh, full, dist="PK_B32", extent=64)

                    out0 = m0 + sid * half_m
                    T.copy(o_ub, O[out0 : out0 + half_m, 0:fb], l2_cache_ctrl="WBH_FV")

    return tilelang.compile(main, target="ascend", out_idx=[])
