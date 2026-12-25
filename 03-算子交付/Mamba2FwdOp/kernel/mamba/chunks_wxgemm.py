"""Fused weighted_x + state_gemm (env gate ``TILEOPS_MAMBA2_WXG=1``; default files untouched).

Data flow being fused
---------------------
``weighted_x`` (56 AIVs) writes ``Xw[planes, chunk, width]`` (2048 x 256 x 64 fp16 = 64 MiB)
and ``state_gemm`` (28 AICs, ``chunks_bal.contract_balanced`` with ``a_layout="km"``) reads it
back: m=width=64, n=d_state=128, k=chunk=256, exactly one 64x128 output tile per plane, k split
into two 128-wide slices.  The only consumer of Xw is that gemm -- ``scan`` reads ``cb`` from
coupling and ``prev16`` from ``passing``.  Fusing removes 2 x 67.1 MB of HBM traffic
(Xw write + Xw read); at ~1600 GB/s that is ~84 us = 13% of the 0.624 ms operator.

Shape / grid compatibility
--------------------------
* weighted_x: 56 AIVs, each plane is a 256x64 tile (32 KiB).
* state_gemm: 28 AICs, one 64x128 tile per plane, 74 planes per block.

``T.MixedKernel(28, sids=2)`` is exactly 28 AIC + 56 AIV.  Each block handles a pair of
adjacent heads (same (b, c)) per step: the two AIVs each produce half of the t rows of the
pair's 256x128 merged Xw tile (256 B burst read of both heads, as in chunks_wx2), reunite it
in L1 through ``T.dual_copy`` (M-split), and the AIC contracts the 128x256 A-tile against the
shared B tile: M = [head0 p | head1 p] = 128, K = 256 (two 128 slices), N = d_state = 128.

Numerics are elementwise-identical to chunks_wx2 (same exp/min/cast order in SimtVF, same
vcvt/vmul/vsts in SimdVF) and the GEMM keeps the same K order/slicing and accumulation as
``contract_balanced`` -> expected bit-identical; verified by the probe/dump before any A/B.

Env (all read in the installer, not in default files):
  TILEOPS_MAMBA2_WXG=1      enable the fusion (default 0 -> nothing installed)
  M2WXG_BLOCKS              AIC grid (default 28)
  M2WXG_ACTIVE=0            install but take the original two-kernel path (A/B switch)
"""
import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.kernels.ascend.mamba import chunks as _ch

_BLOCKS = int(os.environ.get("M2WXG_BLOCKS", "28"))
_VER = int(os.environ.get("M2WXG_VER", "2"))


def enabled() -> bool:
    return os.environ.get("TILEOPS_MAMBA2_WXG", "0") in ("1", "true", "True")


def _eligible(batch, chunks, chunk, heads, width, groups, d_state, dtype, dt_dtype, has_seq_idx):
    return (
        not has_seq_idx
        and dtype == "float16"
        and dt_dtype == "float16"
        and groups == 1
        and chunk == 256
        and width == 64
        and d_state == 128
        and heads % 2 == 0
    )


@functools.lru_cache(maxsize=8)
def _build(batch, chunks, chunk, heads, width, d_state, dtype, dt_dtype, blocks_cap, ver):
    hgrp = 2
    half = chunk // 2          # 128 rows of t per AIV
    bk = 128                   # gemm K slice (same as contract_balanced)
    nk = chunk // bk           # 2
    pairs_per_chunk = heads // hgrp
    total_pairs = batch * chunks * pairs_per_chunk
    planes = batch * chunks * heads
    blocks = min(blocks_cap, total_pairs)

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks * chunk, heads, width), dtype),
        Dt: T.Tensor((batch, heads, chunks, chunk), dt_dtype),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Bv: T.Tensor((batch * chunks, chunk, d_state), dtype),
        Y: T.Tensor((planes * width, d_state), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            # ---- per-AIV UB: half the t rows of a 2-head pair (32 KiB read / 32 KiB out) ----
            xbuf = T.alloc_shared((half, hgrp, width), dtype)
            obuf = T.alloc_shared((half, hgrp * width), dtype)
            arow = T.alloc_shared((hgrp, chunk), "float32")
            dtrow = T.alloc_shared((hgrp, chunk), dt_dtype)
            wrow = T.alloc_shared((hgrp, half), "float32")
            # ---- shared L1: the full (t=256, [h0 p | h1 p]=128) Xw tile, and a B k-slice ----
            xw_l1 = T.alloc_l1((chunk, hgrp * width), dtype)
            b_l1 = T.alloc_l1((bk, d_state), dtype)
            a_l0 = T.alloc_l0a((bk, hgrp * width), dtype)   # (K, M) -> transpose_A=True
            b_l0 = T.alloc_l0b((bk, d_state), dtype)        # (K, N) -> transpose_B=False
            acc = T.alloc_l0c((hgrp * width, d_state), "float32")
            if ver >= 2:
                T.annotate_buffer_versions({xw_l1: 2, b_l1: 2, a_l0: 2, b_l0: 2})

            for step in T.serial(T.ceildiv(total_pairs, blocks)):
                pair = step * blocks + bx
                if pair < total_pairs:
                    b = pair // (chunks * pairs_per_chunk)
                    c = pair // pairs_per_chunk % chunks
                    j = pair % pairs_per_chunk
                    h0 = j * hgrp
                    bc = b * chunks + c
                    plane0 = bc * heads + h0
                    t0 = sid * half

                    # same 256 B (2-head) strided X read as chunks_wx2, but only this AIV's
                    # half of t (half the rows).
                    T.copy(
                        X[b, c * chunk + t0 : c * chunk + t0 + half, h0 : h0 + hgrp, :width],
                        xbuf,
                    )
                    T.copy(A[b, h0 : h0 + hgrp, c, :chunk], arow)
                    T.copy(Dt[b, h0 : h0 + hgrp, c, :chunk], dtrow)
                    # w = exp(min(last - A[t], 0)) * Dt[t], exactly as chunks_wx2 (SimtVF expf).
                    with T.SimtVF(threads=256):
                        for hp, t in T.Parallel(hgrp, half):
                            wrow[hp, t] = T.exp(
                                T.min(arow[hp, chunk - 1] - arow[hp, t0 + t], 0)
                            ) * T.cast(dtrow[hp, t0 + t], "float32")
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for hp in T.serial(hgrp):
                            for t in T.serial(half):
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
                                        obuf[t, hp * width + n],
                                        T.simd.vcvt(
                                            T.simd.vmul(wt, xv, full), dtype, full, sat=False
                                        ),
                                        full,
                                        dist="PK_B32",
                                    )
                    # AIV0 -> L1 rows [0,128), AIV1 -> [128,256): the M-split of the
                    # logical (256,128) tile.  On-chip only (67 MB never reaches HBM).
                    T.dual_copy(obuf, xw_l1)

                    # ---- Cube: C[head*p, n] = Xw[t, head*p]^T @ B[t, n] ----
                    for ki in T.serial(nk):
                        T.copy(xw_l1[ki * bk : (ki + 1) * bk, 0:hgrp * width], a_l0)
                        T.copy(Bv[bc, ki * bk : (ki + 1) * bk, 0:d_state], b_l1)
                        T.copy(b_l1, b_l0)
                        T.gemm(
                            a_l0,
                            b_l0,
                            acc,
                            transpose_A=True,
                            transpose_B=False,
                            clear_accum=ki == 0,
                        )
                    # (2, p=64, n=128) planes are contiguous in the flat output.
                    T.copy(acc, Y[plane0 * width : plane0 * width + hgrp * width, 0:d_state])

    return tilelang.compile(main, target="ascend", out_idx=[4])


def fused(batch, chunks, chunk, heads, width, d_state, dtype, dt_dtype):
    return _build(batch, chunks, chunk, heads, width, d_state, dtype, dt_dtype, _BLOCKS, _VER)


_installed = False


def install():
    """Patch the Ascend chunk-state kernel forward with the fused path (env-gated)."""
    global _installed
    if _installed:
        return
    _installed = True
    if not enabled():
        return
    cls = _ch.AscendSSDChunkStateKernel
    orig = cls.forward
    active = os.environ.get("M2WXG_ACTIVE", "1") in ("1", "true", "True")

    def forward(self, x, Bmat, dt, dA_cumsum, seq_idx):
        b, c, q, h, p, g, n = self._shape
        if (
            active
            and getattr(self, "_v2", False)
            and x.dtype == torch.float16
            and dt.dtype == torch.float16
            and _eligible(
                b, c, q, h, p, g, n, "float16", "float16", not bool(self._v2)
            )
            and x.is_contiguous()
            and dt.is_contiguous()
            and dA_cumsum.is_contiguous()
            and Bmat.is_contiguous()
        ):
            y = fused(b, c, q, h, p, n, "float16", "float16")(
                x, dt, dA_cumsum, Bmat.view(b * c * g, q, n)
            )
            return y.view(b, c, h, p, n)
        return orig(self, x, Bmat, dt, dA_cumsum, seq_idx)

    cls.forward = forward
