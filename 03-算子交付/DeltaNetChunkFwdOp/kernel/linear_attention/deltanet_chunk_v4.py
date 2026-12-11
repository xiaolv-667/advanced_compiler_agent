"""Ascend 950 chunked ungated delta-rule forward, v4: the state walk and the readout on the Cube.

v2 measured the whole operator at 0.77% of the card's bandwidth and 0.12% of its flops: the
13.68 ms ``train-16k`` case issues **zero** Cube cycles (``aic = 0``, ``aiv = 8.344e8``), so
its cost is the vector unit's scalar-issue rate, not memory.  The same 64x64x64 products run
at 79 ns on the Cube (``work/perf/probe_wave3_cube_gemm.py``).  v4 keeps v2's preparation and
rebuilds the two phases that carry 86% of the operator out of ``T.gemm`` on a
``T.MixedKernel(grid, sids=2)`` grid -- one AIC plus its two AIVs per block, with the
cross-core flags inserted by the auto-scheduler.

The recurrence, and what is serial in it
----------------------------------------
Per chunk ``t`` with ``C = chunk_size``::

    A_inv = (I + tril(beta * k k^T, -1))^-1
    w = A_inv (beta k) ; u = A_inv (beta v)          <- v2's _prep_kernel
    v_new = u - w h_{t-1}
    o = q h_{t-1} + tril(q k^T) v_new
    h_t = h_{t-1} + k^T v_new

Only ``h`` is serial: ``q``, ``k``, ``v_new``, ``S`` and ``o`` are all chunk-independent once
``h`` is known.  v4 splits that in two:

``_walk4``
    One block per (batch, head); the only serial part, 256 chunk steps.  Per step two Cube
    products -- ``w h`` and ``k^T v_new`` -- with ``h`` living in UB fp32 between steps and
    crossing UB -> L1 -> L0B each step.  It publishes ``S`` at every chunk boundary (a
    mandatory output) and ``v_new``, so the readout does not have to re-derive it.
    Measured alone (``work/perf/probe_w4_dn_walk.py``): **0.625 ms, 2.44 us/step**.

``_o4``
    One block per chunk again, fully parallel: ``tril(q k^T)``, ``q h_{t-1}`` and
    ``tril(q k^T) v_new``, the last two accumulating into one fp32 L0C tile so only one
    fixpipe drain is paid per chunk.

Why not a prefix sum over the state updates
-------------------------------------------
The obvious "compute every chunk's state increment in parallel, then scan" does not apply:
``Delta_t = k^T v_new_t`` already depends on ``h_{t-1}`` through ``v_new``.  The scan-shaped
form is the 64x64 matrix recurrence ``h_t = (I - k^T w) h_{t-1} + k^T u``, whose combine step
is two more 64x64x64 products *and* materialises ``(I - k^T w)`` and ``k^T u`` for all 2048
chunks (+67 MB written and read, against a 168 MB mandatory budget).  Eight parallel heads
with a 256-deep chain is the cheaper shape here.

The L0C -> vector hand-off
--------------------------
A plain ``T.copy`` from an L0C tile to a same-shaped UB tile compiles and silently reads
uninitialised UB in this toolchain (11-28, ``work/perf/wave4_mamba2_l0c_probe2.py``), so
every L0C drain here is a ``T.dual_copy`` -- the hardware dual-destination path that splits
one logical tile's rows across the block's two AIVs.  Each AIV therefore owns
``rows // 2`` rows of every drained tile -- the half it sees is *its own* rows, indexed from
``sid * rows // 2`` in the full tile -- and a ``T.dual_copy`` back out (UB -> L1, UB -> GM)
reunites them.  ``probe_w4_dn_walk.py`` checks the whole chain numerically against torch:
``S`` max error 5.5e-04 and ``v_new`` 9.8e-04, i.e. the fp16 quantum of a value of order one.
"""

import functools
import os
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import (
    DeltaNetChunkCall,
    DeltaNetChunkFwdInterface,
)

__all__ = ["AscendDeltaNetChunkV4Kernel"]

# Emulated SIMT lanes on one AIV, as in v1/v2.
_THREADS = 256
# Largest dim_k / dim_v / chunk_size whose fp32 working set fits one block's UB budget.
_MAX_DIM = 64


def _check(call: DeltaNetChunkCall) -> str | None:
    """Why v4 cannot serve this call, or ``None``."""
    if call.seq_len % call.chunk_size:
        return f"requires seq_len divisible by chunk_size, got {call.seq_len}"
    for name, value in (
        ("chunk_size", call.chunk_size),
        ("dim_k", call.dim_k),
        ("dim_v", call.dim_v),
    ):
        if value > _MAX_DIM:
            return f"v4 keeps its fp32 working set in UB up to {_MAX_DIM}, got {name}={value}"
        if value % 16:
            return f"v4 needs every Cube extent to be a multiple of 16, got {name}={value}"
        if value % 2:
            return f"v4 splits every drained tile across two AIVs, got {name}={value}"
    if not call.chunk_size == call.dim_k == call.dim_v:
        return (
            "v4's Cube preparation reuses one L0 tile across the Gram, the inverse and the two "
            f"A_inv products, which needs one square tile shape, got chunk_size={call.chunk_size}, "
            f"dim_k={call.dim_k}, dim_v={call.dim_v}"
        )
    return None


@functools.lru_cache(maxsize=32)
def _prep4(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """Chunk-parallel preparation, all on the Cube: ``A_inv``, ``w`` and ``u``.

    v2's preparation measured **3.3378 ms of the operator's 4.1458 ms** (81%), and its own
    comment names the reason: every global write was an explicit lane store, 24576 of them
    per chunk.  This version publishes with DMA instead -- build the tile in a half-width UB
    buffer and ``T.dual_copy`` it out -- and moves all four contractions to ``T.gemm``.

    The inverse is the exact Neumann product ``(I+N)^-1 = (I-N)(I+N^2)(I+N^4)...`` truncated
    where ``N`` becomes nilpotent (``N^c = 0``), so ``ceil(log2(c))`` factors: one ``(I-N)``
    plus ``rounds`` squarings, ``2 * rounds + 1`` Cube products.  fp32 throughout, and unlike
    a truncated series it is not an approximation.  ``work/perf/probe_w4_dn_prep.py`` checks
    it against ``torch.linalg.inv``.
    """
    blocks = heads * num_chunks
    rounds = (c - 1).bit_length() - 1
    half = c // 2

    @T.prim_func
    def main(
        k: T.Tensor((heads * num_chunks * c, dk), dtype),
        v: T.Tensor((heads * num_chunks * c, dv), dtype),
        beta: T.Tensor((heads * num_chunks * c,), dtype),
        Aw: T.Tensor((heads * num_chunks * c, c), dtype),
        Au: T.Tensor((heads * num_chunks * c, c), dtype),
        w: T.Tensor((heads * num_chunks * c, dk), dtype),
        u: T.Tensor((heads * num_chunks * c, dv), dtype),
        w32: T.Tensor((heads * num_chunks * c, dk), "float32"),
        u32: T.Tensor((heads * num_chunks * c, dv), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            base = bx * c

            k_st = T.alloc_shared((c, dk), dtype)
            v_st = T.alloc_shared((c, dv), dtype)
            b_st = T.alloc_shared((c,), dtype)
            # Two fp32 staging tiles only.  ``f1`` carries k to L1 exactly once; ``f2`` carries
            # beta*k first and beta*v much later, i.e. after beta*k has already been staged into
            # L0A and consumed by the Gram, so the overwrite is separated from its reader by a
            # gemm.  One shared buffer would put that overwrite right next to the async MTE3
            # read of the staging tile -- the race v2's preparation comment blames for its
            # nondeterministic NaN.
            f1 = T.alloc_shared((c, c), "float32")
            f2 = T.alloc_shared((c, c), "float32")
            # UB is *per AIV* in a sids=2 mixed kernel, so these two carry this AIV's half of
            # the tile and are reunited through ``dual_copy`` on the way into L1.  A full-size
            # buffer here would have the other half left uninitialised in each AIV's copy.
            npow = T.alloc_shared((half, c), "float32")
            ainv = T.alloc_shared((half, c), "float32")
            # Every L0C drain lands here (dk == dv == c on this path), and so does the fp32
            # publish of w and u: one 8 KB buffer instead of five.
            dr = T.alloc_shared((half, c), "float32")
            a16 = T.alloc_shared((half, c), dtype)
            w16 = T.alloc_shared((half, c), dtype)
            u16 = T.alloc_shared((half, c), dtype)

            k_l1 = T.alloc_l1((c, dk), "float32")
            bk_l1 = T.alloc_l1((c, dk), "float32")
            bv_l1 = T.alloc_l1((c, dv), "float32")
            ainv_l1 = T.alloc_l1((c, c), "float32")
            n_l1 = T.alloc_l1((c, c), "float32")
            a_l0 = T.alloc_l0a((c, c), "float32")
            nt_l0 = T.alloc_l0b((c, c), "float32")
            nn_l0 = T.alloc_l0b((c, c), "float32")
            acc = T.alloc_l0c((c, c), "float32")

            T.annotate_buffer_versions(
                {k_st: 1, v_st: 1, b_st: 1, f1: 1, f2: 1, npow: 1, ainv: 1,
                 dr: 1, a16: 1, w16: 1, u16: 1,
                 k_l1: 1, bk_l1: 1, bv_l1: 1, ainv_l1: 1, n_l1: 1,
                 a_l0: 1, nt_l0: 1, nn_l0: 1, acc: 1}
            )

            T.copy(k[base : base + c, 0:dk], k_st)
            T.copy(v[base : base + c, 0:dv], v_st)
            T.copy(beta[base : base + c], b_st)

            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(c, dk):
                    f1[i, d] = T.cast(k_st[i, d], "float32")
                    f2[i, d] = T.cast(k_st[i, d], "float32") * T.cast(b_st[i], "float32")
            T.copy(f1, k_l1)
            T.copy(f2, bk_l1)
            T.copy(bk_l1, a_l0)
            T.copy(k_l1, nt_l0)

            # N = tril(beta k k^T, -1), then the first factor (I - N).
            T.gemm(a_l0, nt_l0, acc, transpose_B=True, clear_accum=True)
            T.dual_copy(acc, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    row = sid * half + i
                    nv = T.if_then_else(j < row, dr[i, j], 0.0)
                    npow[i, j] = nv
                    ainv[i, j] = T.if_then_else(row == j, 1.0, 0.0) - nv

            # beta*v, staged now that beta*k is safely in L0A and its Gram has retired.
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(c, dv):
                    f2[i, d] = T.cast(v_st[i, d], "float32") * T.cast(b_st[i], "float32")
            T.copy(f2, bv_l1)

            # (I + N)^-1 by Neumann doubling: N <- N N, R <- R + R N.  Both products are NN:
            # ``npow`` is not symmetric, so N N^T is not what the series needs.
            for _ in range(rounds):
                T.dual_copy(npow, n_l1)
                T.copy(n_l1, a_l0)
                T.copy(n_l1, nn_l0)
                T.gemm(a_l0, nn_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, dr)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half, c):
                        npow[i, j] = dr[i, j]
                T.dual_copy(ainv, ainv_l1)
                T.copy(ainv_l1, a_l0)
                T.dual_copy(npow, n_l1)
                T.copy(n_l1, nn_l0)
                T.gemm(a_l0, nn_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, dr)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half, c):
                        ainv[i, j] = ainv[i, j] + dr[i, j]

            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    a16[i, j] = T.cast(ainv[i, j], dtype)
            T.dual_copy(a16, Aw[base : base + c, 0:c])
            T.dual_copy(a16, Au[base : base + c, 0:c])

            # w = A_inv (beta k)
            T.dual_copy(ainv, ainv_l1)
            T.copy(ainv_l1, a_l0)
            T.copy(bk_l1, nn_l0)
            T.gemm(a_l0, nn_l0, acc, transpose_B=False, clear_accum=True)
            T.dual_copy(acc, dr)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    w16[i, d] = T.cast(dr[i, d], dtype)
            T.dual_copy(w16, w[base : base + c, 0:dk])
            T.dual_copy(dr, w32[base : base + c, 0:dk])

            # u = A_inv (beta v)
            T.copy(bv_l1, nn_l0)
            T.gemm(a_l0, nn_l0, acc, transpose_B=False, clear_accum=True)
            T.dual_copy(acc, dr)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dv):
                    u16[i, d] = T.cast(dr[i, d], dtype)
            T.dual_copy(u16, u[base : base + c, 0:dv])
            T.dual_copy(dr, u32[base : base + c, 0:dv])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4, 5, 6, 7, 8])


@functools.lru_cache(maxsize=32)
def _prep6(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """``_prep4`` with ``w`` and ``u`` fused into a single product: 13 -> 12 Cube products.

    Both right operands are multiplied by the same ``A_inv``, so concatenating them along N
    turns two (c,dk,64) and (c,dv,64) products into one (c, dk+dv, 64)::

        [w | u] = A_inv (64x64) @ [beta k | beta v]   (64 x 128)

    Measured product cost (``probe_w4_dn_gemm_cost.py``, card 0, 2048 blocks): a (64,64,64)
    product is 2.089 us per core and a (128,64,64) one is 3.171 us -- 1.52x, i.e. well under
    the 2.00x of two separate products, because the cost is the hand-off chain rather than the
    arithmetic.  The fused pair here is (c, dk+dv, c), a wider N with the same K.

    Difference from ``_prep4``::
      * one (c, dk+dv) fp32 tile carries ``[beta k | beta v]`` through UB -> L1 -> L0B;
      * one (c, dk+dv) fp32 L0C accumulator, drained once;
      * ``w`` and ``u`` are published from the two column halves of that single drain.

    Everything else -- the Gram, the Neumann doubling and the fp32 exactness -- is verbatim
    ``_prep4``, so ``A_inv`` is bit-identical and only ``w``/``u`` change rounding path.

    A taller-*M* fusion (stacking the doubling's two products, which share their right operand)
    would save more but is **not expressible**: ``T.dual_copy`` from a (c,c) UB tile to a
    (2c,c) L1 tile fails with ``ScalarDcacheBypass: vector-valued buffer store not implemented``,
    and there is no other way to build the stacked operand (UB -> L0 directly is rejected).
    """
    blocks = heads * num_chunks
    rounds = (c - 1).bit_length() - 1
    half = c // 2
    wide = dk + dv

    @T.prim_func
    def main(
        k: T.Tensor((blocks * c, dk), dtype),
        v: T.Tensor((blocks * c, dv), dtype),
        beta: T.Tensor((blocks * c,), dtype),
        Aw: T.Tensor((blocks * c, c), dtype),
        Au: T.Tensor((blocks * c, c), dtype),
        w: T.Tensor((blocks * c, dk), dtype),
        u: T.Tensor((blocks * c, dv), dtype),
        w32: T.Tensor((blocks * c, dk), "float32"),
        u32: T.Tensor((blocks * c, dv), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            base = bx * c

            k_st = T.alloc_shared((c, dk), dtype)
            v_st = T.alloc_shared((c, dv), dtype)
            b_st = T.alloc_shared((c,), dtype)
            f1 = T.alloc_shared((c, c), "float32")
            bur = T.alloc_shared((c, wide), "float32")
            npow = T.alloc_shared((half, c), "float32")
            ainv = T.alloc_shared((half, c), "float32")
            dr = T.alloc_shared((half, c), "float32")
            dw = T.alloc_shared((half, wide), "float32")
            a16 = T.alloc_shared((half, c), dtype)
            w16 = T.alloc_shared((half, dk), dtype)
            u16 = T.alloc_shared((half, dv), dtype)

            k_l1 = T.alloc_l1((c, dk), "float32")
            bk_l1 = T.alloc_l1((c, dk), "float32")
            ainv_l1 = T.alloc_l1((c, c), "float32")
            n_l1 = T.alloc_l1((c, c), "float32")
            bur_l1 = T.alloc_l1((c, wide), "float32")
            a_l0 = T.alloc_l0a((c, c), "float32")
            nt_l0 = T.alloc_l0b((c, c), "float32")
            nn_l0 = T.alloc_l0b((c, c), "float32")
            bu_l0 = T.alloc_l0b((c, wide), "float32")
            acc = T.alloc_l0c((c, c), "float32")
            accw = T.alloc_l0c((c, wide), "float32")

            T.annotate_buffer_versions(
                {k_st: 1, v_st: 1, b_st: 1, f1: 1, bur: 1, npow: 1, ainv: 1, dr: 1,
                 dw: 1, a16: 1, w16: 1, u16: 1, k_l1: 1, bk_l1: 1, ainv_l1: 1, n_l1: 1,
                 bur_l1: 1, a_l0: 1, nt_l0: 1, nn_l0: 1, bu_l0: 1, acc: 1, accw: 1}
            )

            T.copy(k[base : base + c, 0:dk], k_st)
            T.copy(v[base : base + c, 0:dv], v_st)
            T.copy(beta[base : base + c], b_st)

            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(c, dk):
                    f1[i, d] = T.cast(k_st[i, d], "float32")
            T.copy(f1, k_l1)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(c, dk):
                    f1[i, d] = T.cast(k_st[i, d], "float32") * T.cast(b_st[i], "float32")
                    bur[i, d] = f1[i, d]
            T.copy(f1, bk_l1)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(c, dv):
                    bur[i, dk + d] = T.cast(v_st[i, d], "float32") * T.cast(b_st[i], "float32")
            T.copy(bur, bur_l1)

            # N = tril(beta k k^T, -1), then the first factor (I - N).
            T.copy(bk_l1, a_l0)
            T.copy(k_l1, nt_l0)
            T.gemm(a_l0, nt_l0, acc, transpose_B=True, clear_accum=True)
            T.dual_copy(acc, dr)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    row = sid * half + i
                    nv = T.if_then_else(j < row, dr[i, j], 0.0)
                    npow[i, j] = nv
                    ainv[i, j] = T.if_then_else(row == j, 1.0, 0.0) - nv

            for _ in range(rounds):
                T.dual_copy(npow, n_l1)
                T.copy(n_l1, a_l0)
                T.copy(n_l1, nn_l0)
                T.gemm(a_l0, nn_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, dr)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half, c):
                        npow[i, j] = dr[i, j]
                T.dual_copy(ainv, ainv_l1)
                T.copy(ainv_l1, a_l0)
                T.dual_copy(npow, n_l1)
                T.copy(n_l1, nn_l0)
                T.gemm(a_l0, nn_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, dr)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half, c):
                        ainv[i, j] = ainv[i, j] + dr[i, j]

            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half, c):
                    a16[i, j] = T.cast(ainv[i, j], dtype)
            T.dual_copy(a16, Aw[base : base + c, 0:c])
            T.dual_copy(a16, Au[base : base + c, 0:c])

            # [w | u] = A_inv @ [beta k | beta v]  -- one product instead of two.
            T.dual_copy(ainv, ainv_l1)
            T.copy(ainv_l1, a_l0)
            T.copy(bur_l1, bu_l0)
            T.gemm(a_l0, bu_l0, accw, transpose_B=False, clear_accum=True)
            T.dual_copy(accw, dw)
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dk):
                    w16[i, d] = T.cast(dw[i, d], dtype)
            T.dual_copy(w16, w[base : base + c, 0:dk])
            T.dual_copy(dw[0:half, 0:dk], w32[base : base + c, 0:dk])
            with T.SimtVF(threads=_THREADS):
                for i, d in T.Parallel(half, dv):
                    u16[i, d] = T.cast(dw[i, dk + d], dtype)
            T.dual_copy(u16, u[base : base + c, 0:dv])
            T.dual_copy(dw[0:half, dk:wide], u32[base : base + c, 0:dv])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4, 5, 6, 7, 8])


@functools.lru_cache(maxsize=32)
def _walk4(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """The serial state walk on the Cube: two products per chunk, ``S`` and ``v_new`` out."""
    half_k = dk // 2
    half_c = c // 2
    rows = heads * num_chunks * c
    srows = heads * (num_chunks + 1) * dk

    @T.prim_func
    def main(
        k: T.Tensor((rows, dk), dtype),
        w32: T.Tensor((rows, dk), "float32"),
        u32: T.Tensor((rows, dv), "float32"),
        S: T.Tensor((srows, dv), "float32"),
        vn: T.Tensor((rows, dv), dtype),
    ):
        with T.MixedKernel(heads, sids=2) as (bx, sid):
            h_ub = T.alloc_shared((half_k, dv), "float32")
            hh_ub = T.alloc_shared((half_k, dv), "float32")
            u_ub = T.alloc_shared((half_c, dv), "float32")
            vn_ub = T.alloc_shared((half_c, dv), "float32")
            vn16_ub = T.alloc_shared((half_c, dv), dtype)

            h_l1 = T.alloc_l1((dk, dv), "float32")
            vn_l1 = T.alloc_l1((c, dv), dtype)
            w_l1 = T.alloc_l1((c, dk), "float32")
            k_l1 = T.alloc_l1((c, dk), dtype)

            w_l0 = T.alloc_l0a((c, dk), "float32")
            h_l0 = T.alloc_l0b((dk, dv), "float32")
            vn_l0 = T.alloc_l0b((c, dv), dtype)
            k_l0 = T.alloc_l0a((c, dk), dtype)
            acc = T.alloc_l0c((c, dv), "float32")
            acc2 = T.alloc_l0c((dk, dv), "float32")

            T.annotate_buffer_versions(
                {h_ub: 1, hh_ub: 1, u_ub: 2, vn_ub: 1, vn16_ub: 1,
                 h_l1: 1, vn_l1: 1, w_l1: 2, k_l1: 2,
                 w_l0: 2, h_l0: 1, vn_l0: 1, k_l0: 2, acc: 1, acc2: 1}
            )

            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half_k, dv):
                    h_ub[i, j] = 0.0
            T.dual_copy(
                h_ub, S[bx * (num_chunks + 1) * dk : bx * (num_chunks + 1) * dk + dk, 0:dv]
            )

            for chunk in T.serial(num_chunks):
                base = (bx * num_chunks + chunk) * c
                srow = (bx * (num_chunks + 1) + chunk) * dk
                T.copy(w32[base : base + c, 0:dk], w_l1)
                T.copy(w_l1, w_l0)
                T.copy(u32[base + sid * half_c : base + (sid + 1) * half_c, 0:dv], u_ub)
                T.copy(k[base : base + c, 0:dk], k_l1)
                T.copy(k_l1, k_l0)

                T.dual_copy(h_ub, h_l1)
                T.copy(h_l1, h_l0)
                T.gemm(w_l0, h_l0, acc, transpose_B=False, clear_accum=True)
                T.dual_copy(acc, vn_ub)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half_c, dv):
                        vn_ub[i, j] = u_ub[i, j] - vn_ub[i, j]
                        vn16_ub[i, j] = T.cast(vn_ub[i, j], dtype)

                T.dual_copy(vn16_ub, vn[base : base + c, 0:dv])
                T.dual_copy(vn16_ub, vn_l1)
                T.copy(vn_l1, vn_l0)
                T.gemm(k_l0, vn_l0, acc2, transpose_A=True, clear_accum=True)
                T.dual_copy(acc2, hh_ub)
                with T.SimtVF(threads=_THREADS):
                    for i, j in T.Parallel(half_k, dv):
                        h_ub[i, j] = h_ub[i, j] + hh_ub[i, j]

                T.dual_copy(h_ub, S[srow + dk : srow + 2 * dk, 0:dv])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


@functools.lru_cache(maxsize=32)
def _o4(heads: int, num_chunks: int, c: int, dk: int, dv: int, dtype: str):
    """The readout, one block per chunk: ``o = q h + tril(q k^T) v_new``, two accumulations."""
    half_c = c // 2
    total = num_chunks * c

    @T.prim_func
    def main(
        q: T.Tensor((heads, total, dk), dtype),
        k: T.Tensor((heads, total, dk), dtype),
        vn: T.Tensor((heads, total, dv), dtype),
        S: T.Tensor((heads, num_chunks + 1, dk, dv), "float32"),
        o: T.Tensor((heads, total, dv), dtype),
    ):
        with T.MixedKernel(heads * num_chunks, sids=2) as (bx, sid):
            head = bx // num_chunks
            row = (bx % num_chunks) * c

            q_st = T.alloc_shared((c, dk), dtype)
            k_st = T.alloc_shared((c, dk), dtype)
            h32 = T.alloc_shared((dk, dv), "float32")
            h16 = T.alloc_shared((dk, dv), dtype)
            sc = T.alloc_shared((half_c, c), "float32")
            sc16 = T.alloc_shared((half_c, c), dtype)
            o32 = T.alloc_shared((half_c, dv), "float32")
            o16 = T.alloc_shared((half_c, dv), dtype)

            q_l1 = T.alloc_l1((c, dk), dtype)
            k_l1 = T.alloc_l1((c, dk), dtype)
            h_l1 = T.alloc_l1((dk, dv), dtype)
            at_l1 = T.alloc_l1((c, c), dtype)
            vn_l1 = T.alloc_l1((c, dv), dtype)

            q_l0 = T.alloc_l0a((c, dk), dtype)
            k_l0 = T.alloc_l0b((c, dk), dtype)
            h_l0 = T.alloc_l0b((dk, dv), dtype)
            at_l0 = T.alloc_l0a((c, c), dtype)
            vn_l0 = T.alloc_l0b((c, dv), dtype)
            sc_l0c = T.alloc_l0c((c, c), "float32")
            ac_l0c = T.alloc_l0c((c, dv), "float32")

            T.annotate_buffer_versions(
                {q_st: 1, k_st: 1, h32: 1, h16: 1, sc: 1, sc16: 1, o32: 1, o16: 1,
                 q_l1: 1, k_l1: 1, h_l1: 1, at_l1: 1, vn_l1: 1,
                 q_l0: 1, k_l0: 1, h_l0: 1, at_l0: 1, vn_l0: 1, sc_l0c: 1, ac_l0c: 1}
            )

            T.copy(q[head, row : row + c, 0:dk], q_st)
            T.copy(k[head, row : row + c, 0:dk], k_st)
            T.copy(S[head, bx % num_chunks, 0:dk, 0:dv], h32)
            T.copy(q_st, q_l1)
            T.copy(k_st, k_l1)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(dk, dv):
                    h16[i, j] = T.cast(h32[i, j], dtype)
            T.copy(h16, h_l1)
            T.copy(vn[head, row : row + c, 0:dv], vn_l1)

            T.copy(q_l1, q_l0)
            T.copy(k_l1, k_l0)
            T.copy(h_l1, h_l0)
            T.copy(at_l1, at_l0)
            T.copy(vn_l1, vn_l0)

            # attn = tril(q k^T), inclusive diagonal.
            T.gemm(q_l0, k_l0, sc_l0c, transpose_B=True, clear_accum=True)
            T.dual_copy(sc_l0c, sc)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half_c, c):
                    gi = sid * half_c + i
                    sc16[i, j] = T.cast(T.if_then_else(j <= gi, sc[i, j], 0.0), dtype)
            T.dual_copy(sc16, at_l1)
            T.copy(at_l1, at_l0)

            # o = q h_prev + attn v_new, one fp32 L0C tile, one drain.
            T.gemm(q_l0, h_l0, ac_l0c, transpose_B=False, clear_accum=True)
            T.gemm(at_l0, vn_l0, ac_l0c, transpose_B=False, clear_accum=False)
            T.dual_copy(ac_l0c, o32)
            with T.SimtVF(threads=_THREADS):
                for i, j in T.Parallel(half_c, dv):
                    o16[i, j] = T.cast(o32[i, j], dtype)
            T.dual_copy(o16, o[head, row : row + c, 0:dv])

    return tilelang.compile(main, target="ascend", out_idx=[4])


class AscendDeltaNetChunkV4Kernel(Kernel, DeltaNetChunkFwdInterface):
    """Chunked ungated delta rule forward with the state walk and the readout on the Cube."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend", "ascend-v2"})

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        reason = _check(call)
        if reason is not None:
            return reason
        return super().refusal(call)

    def __init__(self, call: DeltaNetChunkCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self._heads = call.batch * call.heads
        self._chunks = call.seq_len // call.chunk_size
        # The Cube preparation is the default; ``TILEOPS_DELTANET_V4_PREP=v2`` swaps v2's
        # vector preparation back in, which is only there so the two can be measured
        # interleaved on one card.  It is strictly slower (3.34 ms against 1.46 ms).
        _which = os.environ.get("TILEOPS_DELTANET_V4_PREP", "prep6")
        self._prep_is_cube = _which != "v2"
        self._prep_is_fused = _which == "prep6"
        if self._prep_is_fused:
            self._prep = _prep6(
                self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v,
                self.dtype_str,
            )
        elif self._prep_is_cube:
            self._prep = _prep4(
                self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v,
                self.dtype_str,
            )
        else:
            from tileops.kernels.ascend.linear_attention.deltanet_chunk_v2 import (
                _prep_kernel,
            )

            self._prep = _prep_kernel(
                self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v,
                self.dtype_str,
            )
        self._walk = _walk4(
            self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v,
            self.dtype_str,
        )
        self._o = _o4(
            self._heads, self._chunks, call.chunk_size, call.dim_k, call.dim_v,
            self.dtype_str,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        self._require_devices(q=q, k=k, v=v, beta=beta)
        call = self.call
        flat = self._heads
        qk_shape = (flat, call.seq_len, call.dim_k)
        v_shape = (flat, call.seq_len, call.dim_v)
        k2 = k.reshape(qk_shape)
        q2 = q.reshape(qk_shape)
        v2 = v.reshape(v_shape)
        b2 = beta.reshape((flat, call.seq_len))

        if self._prep_is_cube:
            Aw, Au, w, u, w32, u32 = self._prep(
                k2.reshape(-1, call.dim_k),
                v2.reshape(-1, call.dim_v),
                b2.reshape(-1),
            )
        else:
            Aw, Au, w, u, w32, u32 = self._prep(k2, v2, b2)
        S, vn = self._walk(
            k2.reshape(-1, call.dim_k),
            w32.reshape(-1, call.dim_k),
            u32.reshape(-1, call.dim_v),
        )
        S = S.view(flat, self._chunks + 1, call.dim_k, call.dim_v)
        o = self._o(q2, k2, vn.view(flat, call.seq_len, call.dim_v), S)
        head_shape = (call.batch, call.heads)
        return (
            o.view(*head_shape, call.seq_len, call.dim_v),
            S.view(*head_shape, self._chunks + 1, call.dim_k, call.dim_v),
            Aw.view(*head_shape, call.seq_len, call.chunk_size),
            Au.view(*head_shape, call.seq_len, call.chunk_size),
            w.view(*head_shape, call.seq_len, call.dim_k),
            u.view(*head_shape, call.seq_len, call.dim_v),
        )


register_kernel_type("DeltaNetChunkFwdOp", "ascend-v4", AscendDeltaNetChunkV4Kernel)
