"""L3 (2026-12-20): fused causal CB + blocked layout (env ``TILEOPS_MAMBA2_L3``).

The default bf16 coupling promotes with two eager Cast kernels (C, B -> fp32),
then runs ``contract`` (fp32 GEMM, fp32 out) and ``_causal_mask`` (fp32 -> bf16).
The fp16 coupling runs ``contract`` (fp16 out) then ``_causal_mask`` (fp16 ->
fp32 -> fp16).  Both write the row-major ``(b,c,g,q,q)`` CB, whose diagonal
128x128 tiles have an identically zero upper-right 64x64 block, and the scan
reads CB from GM 63x.

This kernel replaces coupling (contract + mask) with **one** kernel:

* causal 64x64 tile enumeration (10 lower tiles of the 4x4 grid per (b,c,g));
* each AIV loads its 32-row half of the C / B tile; bf16 is promoted to fp32
  in-kernel (exact bf16->fp32 shift, fp32 Cube GEMM -- same bits as the eager
  cast path), fp16 stays fp16;
* the L0C accumulator drains to UB (``T.dual_copy``), the causal mask and the
  fp32 -> out-dtype cast (RN, sat=False, same ``vcvt`` as ``_causal_mask``)
  run in a SimdVF, and UB->GM writes straight into the **blocked** CB layout

      CB[bcg, s//64, l, s%64]   shape (b*c*g, q//64, q, 64)

  Only the 10 lower 64x64 tiles are ever written (80 KB per (b,c,g) instead of
  128 KB); the 6 upper tiles are never read by the scan, so the producer no
  longer writes them and the mask no longer reads/writes them.

The companion scan (``chunks_g2w_l3.py``) reads each 64x64 block as one
contiguous 8 KB DMA, skips the zero block of the two diagonal 128x128 tiles
(``sid=0``) and zero-fills it in UB instead.

Env gate: TILEOPS_MAMBA2_L3=1 ; M2L3B_ACTIVE=0 falls back to the default path.
"""
import functools
import os

import tilelang
import tilelang.ascend.language as T


def enabled() -> bool:
    return os.environ.get("TILEOPS_MAMBA2_L3", "0") in ("1", "true", "True")


@functools.lru_cache(maxsize=16)
def coupling_blocked(batch, q, n, dtype, bm=64, blocks_max=28):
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
        CB: T.Tensor((batch, q // bm, q, bm), odtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            half = bm // 2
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
            out16 = T.alloc_shared((half, bm), odtype)
            for step in T.serial(T.ceildiv(batch * tiles, blocks)):
                work = step * blocks + bx
                if work < batch * tiles:
                    item = work // tiles
                    tile_id = work % tiles
                    rt = triangle_row(tile_id)
                    sb = tile_id - rt * (rt + 1) // 2
                    row = rt * bm
                    col = sb * bm
                    # each AIV loads its 32-row half of the C and B tiles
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
                    # causal mask (same 64-lane vcvt as _causal_mask) + cast
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        cols = T.simd.vci(T.int32(0), "int32")
                        zero = T.simd.vdup(T.float32(0), "float32")
                        for i in T.serial(half):
                            lim = T.if_then_else(
                                sb == rt, sid * half + i, bm - 1
                            )
                            keep = T.simd.vcmps(cols, lim, full, op="le")
                            value = T.simd.vsel(
                                T.simd.vld(dr[i, 0]), zero, keep
                            )
                            narrowed = T.simd.vcvt(
                                value, odtype, full, sat=False
                            )
                            T.simd.vsts(out16[i, 0], narrowed, full, dist="PK_B32")
                    T.dual_copy(out16, CB[item, sb, row : row + bm, 0:bm])

    return tilelang.compile(main, target="ascend", out_idx=[2])


_installed = False


def install():
    """Patch coupling forward: fused contract+mask with blocked CB (env gated)."""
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
    active = os.environ.get("M2L3B_ACTIVE", "1") in ("1", "true", "True")

    def forward(self, C_mat, B_mat):
        b, c, q, g, n = self._shape
        if not (
            active
            and C_mat.dtype in (torch.float16, torch.bfloat16)
            and g == 1
            and q == 256
            and n == 128
        ):
            return orig(self, C_mat, B_mat)
        dtype = "float16" if C_mat.dtype == torch.float16 else "bfloat16"
        cp = C_mat.view(self._shape).permute(0, 1, 3, 2, 4).contiguous().view(b * c * g, q, n)
        bp = B_mat.view(self._shape).permute(0, 1, 3, 2, 4).contiguous().view(b * c * g, q, n)
        out = coupling_blocked(b * c * g, q, n, dtype)(cp, bp)
        print(
            f"[l3] routed: coupling fused blocked-CB dtype={dtype} bcg={b * c * g} "
            f"q={q} n={n}",
            flush=True,
        )
        # The op-level shape check still expects (b, c, g, q, q); the underlying
        # storage is the blocked (b*c*g, q//64, q, 64) layout.  The L3 scan wrapper
        # reshapes it back before calling its kernel.
        return out.view(b, c, g, q, q)

    cls.forward = forward
