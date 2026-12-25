"""L3b-128 (2026-12-20): fused causal CB + blocked layout, 128x128 tiles.

Same contract as ``chunks_coupling_blocked`` but with 128x128 causal tiles:
only 3 tiles per (b,c,g) instead of 10 (2x2 grid, lower triangle), so the
serial GM->UB->GEMM->mask->GM chain runs in 4 steps (1.3b) / 1 step (2.7b)
instead of 12 / 3.  The blocked CB layout ``CB[bcg, s//64, l, s%64]`` is
identical, so the L3b scan is unchanged.

Env gate: TILEOPS_MAMBA2_L3=1 (installed by chunks_g2w_l3b when the coupling
module is selected); M2L3B_CTILE=64 selects the 64x64-tile version.
"""
import functools
import os

import tilelang
import tilelang.ascend.language as T


def enabled() -> bool:
    return os.environ.get("TILEOPS_MAMBA2_L3", "0") in ("1", "true", "True")


@functools.lru_cache(maxsize=16)
def coupling_blocked128(batch, q, n, dtype, bm=128, blocks_max=28):
    assert q % bm == 0 and n == 128 and dtype in ("float16", "bfloat16")
    mt = q // bm
    tiles = mt * (mt + 1) // 2
    blocks = min(blocks_max, batch * tiles)
    odtype = dtype
    promote = dtype == "bfloat16"

    def triangle_row(index):
        row = T.int32(0)
        for candidate in range(1, mt):
            row = T.if_then_else(index >= candidate * (candidate + 1) // 2, candidate, row)
        return row

    @T.prim_func
    def main(
        C: T.Tensor((batch, q, n), dtype),
        B: T.Tensor((batch, q, n), dtype),
        CB: T.Tensor((batch, q // 64, q, 64), odtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            half = bm // 2  # 64 rows per AIV
            c16 = T.alloc_shared((half, n), dtype)
            b16 = T.alloc_shared((half, n), dtype)
            c32 = T.alloc_shared((half, n), "float32")
            b32 = T.alloc_shared((half, n), "float32")
            a_l1 = T.alloc_l1((bm, n), "float32" if promote else dtype)
            bb_l1 = T.alloc_l1((bm, n), "float32" if promote else dtype)
            a0 = T.alloc_l0a((bm, n), "float32" if promote else dtype)
            b0 = T.alloc_l0b((bm, n), "float32" if promote else dtype)
            acc = T.alloc_l0c((bm, bm), "float32")
            dr = T.alloc_shared((half, bm), "float32")
            out_a = T.alloc_shared((half, 64), odtype)
            out_b = T.alloc_shared((half, 64), odtype)
            for step in T.serial(T.ceildiv(batch * tiles, blocks)):
                work = step * blocks + bx
                if work < batch * tiles:
                    item = work // tiles
                    tile_id = work % tiles
                    rt = triangle_row(tile_id)
                    sb = tile_id - rt * (rt + 1) // 2
                    row = rt * bm
                    col = sb * bm
                    T.copy(C[item, row + sid * half : row + sid * half + half, 0:n], c16)
                    T.copy(B[item, col + sid * half : col + sid * half + half, 0:n], b16)
                    if promote:
                        with T.SimtVF(threads=256):
                            for i, d in T.Parallel(half, n):
                                c32[i, d] = T.cast(c16[i, d], "float32")
                                b32[i, d] = T.cast(b16[i, d], "float32")
                        T.dual_copy(c32, a_l1)
                        T.dual_copy(b32, bb_l1)
                    else:
                        T.dual_copy(c16, a_l1)
                        T.dual_copy(b16, bb_l1)
                    T.copy(a_l1, a0)
                    T.copy(bb_l1, b0)
                    T.gemm(a0, b0, acc, transpose_B=True, clear_accum=True)
                    T.dual_copy(acc, dr)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        cols = T.simd.vci(T.int32(0), "int32")
                        zero = T.simd.vdup(T.float32(0), "float32")
                        for i in T.serial(half):
                            rg = sid * half + i
                            lim0 = T.if_then_else(sb == rt, T.min(rg, 63), 63)
                            lim1 = T.if_then_else(sb == rt, T.min(rg - 64, 63), 63)
                            keep0 = T.simd.vcmps(cols, lim0, full, op="le")
                            v0 = T.simd.vsel(T.simd.vld(dr[i, 0]), zero, keep0)
                            n0 = T.simd.vcvt(v0, odtype, full, sat=False)
                            T.simd.vsts(out_a[i, 0], n0, full, dist="PK_B32")
                            keep1 = T.simd.vcmps(cols, lim1, full, op="le")
                            v1 = T.simd.vsel(T.simd.vld(dr[i, 64]), zero, keep1)
                            n1 = T.simd.vcvt(v1, odtype, full, sat=False)
                            T.simd.vsts(out_b[i, 0], n1, full, dist="PK_B32")
                    T.dual_copy(out_a, CB[item, sb * 2, row : row + bm, 0:64])
                    T.dual_copy(out_b, CB[item, sb * 2 + 1, row : row + bm, 0:64])

    return tilelang.compile(main, target="ascend", out_idx=[2])


_installed = False


def install():
    """Patch coupling forward to the 128x128-tile fused blocked kernel."""
    global _installed
    if _installed:
        return
    _installed = True
    if not enabled():
        return
    import torch

    from tileops.kernels.ascend.mamba import chunks as _ch

    cls = _ch.AscendSSDChunkCouplingKernel
    orig = cls.forward

    def forward(self, C_mat, B_mat):
        b, c, q, g, n = self._shape
        if not (
            C_mat.dtype in (torch.float16, torch.bfloat16)
            and g == 1
            and q == 256
            and n == 128
        ):
            return orig(self, C_mat, B_mat)
        dtype = "float16" if C_mat.dtype == torch.float16 else "bfloat16"
        cp = C_mat.view(self._shape).permute(0, 1, 3, 2, 4).contiguous().view(b * c * g, q, n)
        bp = B_mat.view(self._shape).permute(0, 1, 3, 2, 4).contiguous().view(b * c * g, q, n)
        out = coupling_blocked128(b * c * g, q, n, dtype)(cp, bp)
        print(
            f"[l3] routed: coupling fused blocked-CB128 dtype={dtype} bcg={b * c * g} "
            f"q={q} n={n}",
            flush=True,
        )
        return out.view(b, c, g, q, q)

    cls.forward = forward
