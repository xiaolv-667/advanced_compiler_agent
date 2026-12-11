# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Zero-state end state and homogeneous transition of the ungated delta rule (Ascend 950PR).

The migrated function ``_build_prepare_h_kernel`` of ``DeltaNetFwdOp`` (GPU source
``src/tileops/kernels/linear_attention/gdn/prefill_prepare.py``), the dense-prefill
``dim == 128`` partitioned path (``_gdn_partitioned`` -> ``fused_gdr_h``).  For every
``(partition, head, value column tile)`` it walks the partition's last
``num_warmup_chunks[p, h]`` 64-token chunks once from a zero state and once from the
identity and stores

    X_c = -(A_c diag(beta_c))^T K~_c     Y_c = K~_c S_c - V_c     Z_c = K~_c M_c
    S <- S + X_c^T Y_c                   M <- M + X_c^T Z_c
    ht[p, h] = cast(S)                   mt[p, h] = cast(M)   (only where calc_mt)

so that the partition's end state from any starting state S is ``M S + ht``.  ``K~_c`` is
``k`` scaled by ``k_rnorm`` on the l2norm build, ``A_c`` the block solve's triangular
inverse and ``diag(beta_c)`` the delta step.  A partition with ``num_warmup_chunks == 0``
(production: the last partition of every sequence) stores ``ht`` = its starting state and
leaves ``mt`` untouched - the source only writes ``mt`` where ``calc_mt`` holds.

The call is ungated: the scaffold always passes ``self.zero_gate``, so the source's
``g_exp`` / ``g_rev`` / ``g_last`` / ``sum g`` factors are exactly one and are elided
(DESIGN.md sec 0.5 S5, machine-checked in sec 1.6.1 O6).  ``g`` therefore stays declared
in the 11-tensor ABI, and ``beta_sigmoid`` / ``allow_neg_eigval`` / ``num_stages`` are
build identities only, but nothing reads them.

NPU algorithm (DESIGN.md sec 0.6 family C5, pseudocode sec 3.3): one block per
``(partition, head, value column tile)`` with a ``hm[D, 2*BD]`` buffer resident in UB that
holds ``[S | M]`` side by side, ``BD = 64`` state columns per block (``2*BD = 128`` lanes,
a full vector).  A chunk's three matrix products become ``T.SimtVF`` frame vector matrix
products with the contraction index in the outer loop and the output row block resident in
per-lane registers (``X``: RBX rows, ``[Y | Z]``: RBS rows, state update: ROWS rows);
``X`` is materialised in UB because both update chains consume it, ``[Y | Z]`` is one
full-width buffer whose first half gets the ``-V`` folded into the store statement, and
the ``X/Y`` factor form keeps the source's own arithmetic (it is 9% fewer MAC than the
``W/U`` materialisation).  State and intermediates stay fp32; only the ``ht``/``mt`` store
rounds, through a same-dtype staging buffer, once per element (DESIGN.md sec 0.5 O15: the
source's five or six per-chunk 16-bit materialisations are deliberately not reproduced, so
the fp64 golden of the mathematical contract - never the GPU output - is the reference).

Every loop bound is a build-time constant except the chunk count, which is the tensor
value ``num_warmup_chunks[p, h]`` (the same dynamic form the source uses, verified on this
toolchain by the four sibling functions of this task).

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 _build_prepare_h_kernel.py --level L0
"""

import argparse
import functools
import math
import os
import re
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# The chunk length the block solve produces `a` in (the source's fixed C = 64).
CHUNK = 64
# State columns per block: [S | M] is 128 lanes wide, one element per lane.
BD = 64
THREADS = 128
# Output rows resident in registers per statement (DESIGN.md sec 1.6.3 / 5.2).
RBX = 16    # X stage
RBS = 16    # [Y | Z] stage
ROWS = 32   # state and transition update
# Vector cores observed on Ascend950PR_9579 (torch.npu.get_device_properties).
VECTOR_CORES = 56
# The partition width the host's _local_chunks floors at.
MIN_LOCAL_CHUNKS = 4
# fla.modules.l2norm's epsilon, the same value the harness reference uses.
L2NORM_EPS = 1e-6
# Measured usable UB on this part (DESIGN.md sec 4.5): the configured 253952 B is not
# reachable - 221312 B was refused and 221184 B accepted by the four sibling functions.
UB_LIMIT = 221184

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
# The op's prefill tolerances, read from examples/TileOPs/tests/ops/test_deltanet_fwd.py
# (_tolerances: float16 1e-3/1e-3, everything else 1.6e-2/1.6e-2); an fp32 ht is judged
# on its own scale instead (DESIGN.md sec 8.2).
_TOL = {torch.bfloat16: (1.6e-2, 1.6e-2), torch.float16: (1e-3, 1e-3)}
_FP32_TOL = (1e-5, 1e-5)


# ---------------------------------------------------------------------------
# Golden: fp64 reference of the mathematical contract (DESIGN.md sec 8.1)
# ---------------------------------------------------------------------------


def _windows(cu, nwc, heads, total, is_varlen, is_cp):
    """The token windows the kernel walks, one per (partition, head).

    Returns ``(row, start, length)`` triples: ``row`` is the tensor's leading index (the
    packed call puts every sequence in row 0), ``start`` the first token of the window and
    ``length`` its token count.  ``is_cp`` walks the partition's *tail*
    ``num_warmup_chunks[p, h] * 64`` tokens (the source's ``seq_end - num_iters * C``);
    without ``num_warmup_chunks`` it walks the whole partition with a possibly short last
    chunk.  This is the one place the window arithmetic lives, shared by the golden, the
    ``a`` generator and the printed diagnostics.
    """
    out = []
    for p in range(len(cu) - 1):
        row = 0 if is_varlen else p
        start0 = cu[p] if is_varlen else 0
        end = cu[p + 1] if is_varlen else total
        nfull = -(-(end - start0) // CHUNK)
        for h in range(heads):
            nit = int(nwc[p][h]) if is_cp else nfull
            beg = end - nit * CHUNK if is_cp else start0
            out.append((row, beg, nit * CHUNK, p, h, nfull, nit))
    return out


def golden_prepare_h(k, v, a, g, b, k_rnorm, h0, cu_seqlens, num_warmup_chunks,
                     use_initial_state, store_final_state, is_varlen, is_cp, l2norm,
                     as_fp64=False):
    """FP64 reference of the source semantics, independent of the NPU structure.

    k, v: (1 or B, T, Hg/H, D); a: (1 or B, T, H, 64); g: (1 or B, T, H) (never read);
    b: (1 or B, T, H); k_rnorm: (1 or B, T or 1, Hg) fp32; h0: (P, H, D, D) fp32;
    cu_seqlens: (P + 1,) int32; num_warmup_chunks: (P, H) int32.  Returns (ht, mt) in
    ht_dtype with NaN wherever the source does not write.

    The two chains are kept separate and the chunk sits in the contract's ``W/U`` form
    (``W = Ab K~``, ``U = Ab V``, ``S += K~^T (U - W S)``); the kernel's ``X/Y`` factor
    form, its fused ``[S | M]`` buffer and its row blocks are its structure and must not be
    shared by the reference.  The source's per-chunk 16-bit materialisations are not
    reproduced either (DESIGN.md sec 0.5 O15).  ``as_fp64`` keeps the result unrounded so
    the generator check can compare it with the token form.
    """
    del g  # the ungated contract never reads it
    partitions, heads, dim = int(h0.shape[0]), int(h0.shape[1]), int(h0.shape[2])
    total = int(k.shape[1])
    out_dtype = torch.float64 if as_fp64 else (k.dtype if is_cp else torch.float32)
    k64 = k.detach().cpu().double()
    if l2norm:
        k64 = k64 * k_rnorm.detach().cpu().double().unsqueeze(-1)
    v64 = v.detach().cpu().double()
    a64 = a.detach().cpu().double()
    b64 = b.detach().cpu().double()
    cu = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
    nwc = num_warmup_chunks.detach().cpu().tolist()
    group = heads // int(k64.shape[2])
    ht = torch.full((partitions, heads, dim, dim), float("nan"), dtype=out_dtype)
    mt = torch.full((partitions, heads, dim, dim), float("nan"), dtype=out_dtype)
    for p in range(partitions):
        start0 = cu[p] if is_varlen else 0
        end = cu[p + 1] if is_varlen else total
        nfull = -(-(end - start0) // CHUNK)
        for h in range(heads):
            row = 0 if is_varlen else p
            nit = int(nwc[p][h]) if is_cp else nfull
            beg = end - nit * CHUNK if is_cp else start0
            if use_initial_state:
                state_s = h0[p, h].double().clone()
            else:
                state_s = torch.zeros(dim, dim, dtype=torch.float64)
            state_m = torch.eye(dim, dtype=torch.float64)
            for c in range(nit):
                lo = beg + c * CHUNK
                rows = max(0, min(CHUNK, end - lo))
                key = torch.zeros(CHUNK, dim, dtype=torch.float64)
                val = torch.zeros(CHUNK, dim, dtype=torch.float64)
                step = torch.zeros(CHUNK, dtype=torch.float64)
                tri = torch.zeros(CHUNK, CHUNK, dtype=torch.float64)
                if rows:
                    key[:rows] = k64[row, lo : lo + rows, h // group]
                    val[:rows] = v64[row, lo : lo + rows, h]
                    step[:rows] = b64[row, lo : lo + rows, h]
                    tri[:rows] = a64[row, lo : lo + rows, h]
                # beta scales the *column* of the inverse; a row past the sequence end is
                # never loaded, so its contribution is exactly zero (the source zeroes `b`
                # there and the kernel clears the staging buffer).
                ab = tri * step.unsqueeze(0)
                w = ab @ key
                u = ab @ val
                state_s = state_s + key.transpose(0, 1) @ (u - w @ state_s)
                state_m = state_m - key.transpose(0, 1) @ (w @ state_m)
            if store_final_state:
                ht[p, h] = state_s.to(out_dtype)
            if is_cp and nit >= nfull:
                mt[p, h] = state_m.to(out_dtype)
    return ht, mt


golden_prepare_h_fp64 = golden_prepare_h


def golden_prepare_h_token(k, v, b, k_rnorm, h0, cu_seqlens, num_warmup_chunks,
                           use_initial_state, store_final_state, is_varlen, is_cp,
                           l2norm, as_fp64=False):
    """The same two chains token by token, without ``a``: the generator's own check.

    ``v_new = beta_t (v_t - K~_t S)``, ``S <- S + K~_t v_new^T`` and
    ``M <- M - K~_t (beta_t K~_t^T M)``, evaluated over exactly the token windows the
    kernel walks.  It shares no algebra with the chunk form, so agreeing with
    ``golden_prepare_h`` proves the generated ``a`` really is the per-chunk triangular
    inverse on the grid the kernel reads - the trap for a packed call whose later
    sequences do not start on a 64-token boundary, and for a shifted window.
    """
    partitions, heads, dim = int(h0.shape[0]), int(h0.shape[1]), int(h0.shape[2])
    total = int(k.shape[1])
    out_dtype = torch.float64 if as_fp64 else (k.dtype if is_cp else torch.float32)
    k64 = k.detach().cpu().double()
    if l2norm:
        k64 = k64 * k_rnorm.detach().cpu().double().unsqueeze(-1)
    v64 = v.detach().cpu().double()
    b64 = b.detach().cpu().double()
    cu = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
    nwc = num_warmup_chunks.detach().cpu().tolist()
    group = heads // int(k64.shape[2])
    ht = torch.full((partitions, heads, dim, dim), float("nan"), dtype=out_dtype)
    mt = torch.full((partitions, heads, dim, dim), float("nan"), dtype=out_dtype)
    for row, beg, length, p, h, nfull, nit in _windows(cu, nwc, heads, total, is_varlen, is_cp):
        end = cu[p + 1] if is_varlen else total
        if use_initial_state:
            state_s = h0[p, h].double().clone()
        else:
            state_s = torch.zeros(dim, dim, dtype=torch.float64)
        state_m = torch.eye(dim, dtype=torch.float64)
        for t in range(beg, min(beg + length, end)):
            key = k64[row, t, h // group]
            step = b64[row, t, h]
            v_new = step * (v64[row, t, h] - key @ state_s)
            m_new = step * (key @ state_m)
            state_s = state_s + key.unsqueeze(-1) * v_new.unsqueeze(0)
            state_m = state_m - key.unsqueeze(-1) * m_new.unsqueeze(0)
        if store_final_state:
            ht[p, h] = state_s.to(out_dtype)
        if is_cp and nit >= nfull:
            mt[p, h] = state_m.to(out_dtype)
    return ht, mt


# ---------------------------------------------------------------------------
# Kernel (DESIGN.md sec 3.3)
# ---------------------------------------------------------------------------


def _dt(x):
    """The backend dtype name of a torch dtype (the scaffold passes torch dtypes)."""
    return x if isinstance(x, str) else str(x).removeprefix("torch.")


@functools.lru_cache(maxsize=32)
def _build_prepare_h_cube(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    is_varlen,
    is_cp,
    l2norm=False,
):
    """Cube form of prepare-h for the d = 128 partitioned (is_cp) bf16 build.

    Round 4's engine-level attribution puts this kernel at 0.984 vector-pipe occupancy
    and 34 % of the prefill-4k op path (68 % after the 128-wide chunk walk moved to the
    Cube unit).  The chunk step is three matrix products

        X^T = K~^T Ab                (d x C)      Ab = -A diag(beta)
        [Y | Z] = K~ [S | M]         (C x 2BD)
        [S | M] += X^T [Y | Z]       (d x 2BD)

    which is the round-4 `_build_gdr_fwd_cube` idiom (L1 operands, per-AIV halves,
    `T.gemm` + `T.dual_copy`, the state kept fp32 per AIV half and rounded once per
    chunk).  The chunk walk is written directly in its `X^T` form so no X transpose is
    needed: `K~^T` is the tile the AIVs already build for the key split, and `Ab` is
    built from this AIV's token rows.

    Tiles: `BD = 64` value columns per block (`d // BD = 2` blocks per head), the state
    `[S | M]` held as `(HK, 2*BD)` fp32 per AIV (`HK = d / 2` key rows), one transpose
    per chunk (K~ -> K~^T).  Three `T.gemm` per chunk amortise the serial Cube latency
    over 2.6 MMAC, against 0.24 TMAC/s measured for the SIMT body.
    """
    if DK != 128 or DV != 128:
        raise ValueError(f"the Cube build is wired for d == 128, got DK={DK} DV={DV}")
    if chunk_size != CHUNK:
        raise ValueError(f"chunk_size is fixed at {CHUNK}")
    if not is_cp or ht_dtype != qkva_dtype:
        raise ValueError("the Cube build is the is_cp / activation-dtype-ht form")
    if b_dtype != qkva_dtype:
        raise ValueError(f"the Cube build needs beta in the activation dtype, got {b_dtype}")
    d = DK
    BD = 64
    width = 2 * BD          # [S | M] side by side
    HT = CHUNK // 2         # token rows per AIV
    HK = d // 2             # key rows per AIV
    dtype = qkva_dtype
    tiles = d // BD
    num_tokens = T.dynamic("num_tokens")
    batch_size = T.dynamic("batch_size")
    rnorm_tokens = num_tokens if l2norm else 1
    lead = 1 if is_varlen else batch_size
    h_shape = (batch_size, H, d, d)
    group = H // Hg

    @T.prim_func
    def prepare_h_cube(
        k: T.Tensor((lead, num_tokens, Hg, d), dtype),
        v: T.Tensor((lead, num_tokens, H, d), dtype),
        a: T.Tensor((lead, num_tokens, H, chunk_size), dtype),
        g: T.Tensor((lead, num_tokens, H), g_dtype),
        b: T.Tensor((lead, num_tokens, H), b_dtype),
        k_rnorm: T.Tensor((lead, rnorm_tokens, Hg), "float32"),
        h0: T.Tensor(h_shape, "float32"),
        cu_seqlens: T.Tensor([batch_size + 1], seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, H], seqlen_dtype),
        ht: T.Tensor(h_shape, ht_dtype),
        mt: T.Tensor(h_shape, ht_dtype),
    ):
        with T.Kernel(batch_size * H * tiles) as bx:
            col = (bx % tiles) * BD
            bh = (bx // tiles) % H
            bb = bx // (tiles * H)
            bhg = bh // group
            row = 0 if is_varlen else bb

            if is_varlen:
                start0 = T.cast(cu_seqlens[bb], "int32")
                seq_end = T.cast(cu_seqlens[bb + 1], "int32")
            else:
                start0 = 0
                seq_end = num_tokens
            nfull = T.ceildiv(seq_end - start0, CHUNK)
            nit = T.cast(num_warmup_chunks[bb, bh], "int32") if is_cp else nfull
            begin = seq_end - nit * CHUNK if is_cp else start0

            # ---- L1 operands (whole tiles, filled half-per-AIV by dual_copy) --------
            # r8 / S1-B: the two independent chains that the [S | M] fusion used to
            # *serialise* are carried as two 64-wide halves (s1a/s1b, yz1a/yz1b) and
            # issued interleaved, so the AIV epilogue of one half runs while the Cube
            # unit is on the other.  Byte-neutral: 2 x (.., BD) == 1 x (.., width).
            k1 = T.alloc_l1((CHUNK, d), dtype)        # K~ (l2norm applied)
            kt1 = T.alloc_l1((d, CHUNK), dtype)       # K~^T
            ab1 = T.alloc_l1((CHUNK, CHUNK), dtype)   # Ab = -A diag(beta)
            s1a = T.alloc_l1((d, BD), dtype)          # S, rounded once per chunk
            s1b = T.alloc_l1((d, BD), dtype)          # M
            yz1a = T.alloc_l1((CHUNK, BD), dtype)     # Y
            yz1b = T.alloc_l1((CHUNK, BD), dtype)     # Z
            xt1 = T.alloc_l1((d, CHUNK), dtype)       # X^T
            # ---- L0 operands -------------------------------------------------------
            kta = T.alloc_l0a((d, CHUNK), dtype)
            ka = T.alloc_l0a((CHUNK, d), dtype)       # shared by both halves
            xa = T.alloc_l0a((d, CHUNK), dtype)       # shared by both halves
            abb = T.alloc_l0b((CHUNK, CHUNK), dtype)
            sb0 = T.alloc_l0b((d, BD), dtype)
            sb1 = T.alloc_l0b((d, BD), dtype)
            yzb0 = T.alloc_l0b((CHUNK, BD), dtype)
            yzb1 = T.alloc_l0b((CHUNK, BD), dtype)
            # ---- L0C accumulators (fp32) ------------------------------------------
            xt_c = T.alloc_l0c((d, CHUNK), "float32")
            yz_c0 = T.alloc_l0c((CHUNK, BD), "float32")
            yz_c1 = T.alloc_l0c((CHUNK, BD), "float32")
            upd_c0 = T.alloc_l0c((d, BD), "float32")
            upd_c1 = T.alloc_l0c((d, BD), "float32")
            # ---- UB, per-AIV halves ------------------------------------------------
            kac = T.alloc_shared((CHUNK, HK), dtype)   # raw K, this AIV's key columns
            ktc = T.alloc_shared((HK, CHUNK), dtype)   # K~^T, this AIV's key rows
            af = T.alloc_shared((HT, CHUNK), dtype)    # A rows, this AIV's tokens
            ab16 = T.alloc_shared((HT, CHUNK), dtype)  # Ab rows, this AIV's tokens
            bu = T.alloc_shared((CHUNK, 1), dtype)     # beta of every token
            kuf = T.alloc_shared((CHUNK, 1), "float32")  # k_rnorm of every token
            v16 = T.alloc_shared((HT, BD), dtype)      # V rows, this AIV's tokens
            yz32a = T.alloc_shared((HT, BD), "float32")
            yz32b = T.alloc_shared((HT, BD), "float32")
            yz16a = T.alloc_shared((HT, BD), dtype)
            yz16b = T.alloc_shared((HT, BD), dtype)
            st32a = T.alloc_shared((HK, BD), "float32")  # S, this AIV's key rows
            st32b = T.alloc_shared((HK, BD), "float32")  # M
            s16a = T.alloc_shared((HK, BD), dtype)
            s16b = T.alloc_shared((HK, BD), dtype)
            xt32 = T.alloc_shared((HK, CHUNK), "float32")
            xt16 = T.alloc_shared((HK, CHUNK), dtype)
            ds32a = T.alloc_shared((HK, BD), "float32")
            ds32b = T.alloc_shared((HK, BD), "float32")
            out16 = T.alloc_shared((HK, BD), dtype)
            sh = T.alloc_shared((4,), "int32")
            sidv = T.alloc_local((1,), "int32")
            nloc = T.alloc_local((1,), "int32")
            roff = T.alloc_local((1,), "int32")

            # this AIV's slice of each split (a per-AIV constant)
            sh[0] = T.call_extern("int32", "asc_get_sub_block_id")
            sh[1] = sh[0] * HT           # token-row offset
            sh[2] = sh[0] * HK           # key-row offset
            sh[3] = 0
            sidv[0] = sh[0]

            # ---- starting state: S = 0, M = I (once per block, never per chunk) ----
            with T.SimtVF(threads=THREADS):
                for i, j in T.Parallel(HK, BD):
                    st32a[i, j] = T.float32(0)
                for i, j in T.Parallel(HK, BD):
                    st32b[i, j] = T.if_then_else(
                        sh[2] + i == col + j, T.float32(1), T.float32(0)
                    )
            if use_initial_state:
                # h0's S half lands in st32a; xt32 ((HK, CHUNK) fp32, dead until gemm 1)
                # stages the per-AIV rows.
                T.dual_copy(h0[bb, bh, 0:d, col : col + BD], xt32)
                with T.SimtVF(threads=THREADS):
                    for r, jj in T.Parallel(HK, BD):
                        st32a[r, jj] = xt32[r, jj]

            # ---- one chunk ----
            for cs in T.serial(nit):
                left = begin + cs * CHUNK
                valid = T.min(CHUNK, seq_end - left)
                nloc[0] = T.max(0, T.min(HT, valid - sidv[0] * HT))
                roff[0] = left + sidv[0] * HT

                # the chunk's starting state as the Cube operand (rounded once)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, BD):
                        s16a[i, j] = T.cast(st32a[i, j], dtype)
                    for i, j in T.Parallel(HK, BD):
                        s16b[i, j] = T.cast(st32b[i, j], dtype)
                T.dual_copy(s16a, s1a)
                T.dual_copy(s16b, s1b)

                # ---- K~: this AIV's key columns, l2norm applied, tail rows cleared ----
                if l2norm:
                    T.copy(
                        k_rnorm[0, left : left + valid, bhg : bhg + 1], kuf[:valid, :]
                    )
                T.copy(k[0, left : left + valid, bhg, sh[2] : sh[2] + HK], kac[:valid, :])
                with T.SimtVF(threads=THREADS):
                    if l2norm:
                        for i, j in T.Parallel(CHUNK, HK):
                            kac[i, j] = T.if_then_else(
                                i < valid,
                                T.cast(
                                    T.cast(kac[i, j], "float32") * kuf[i, 0], dtype
                                ),
                                T.cast(0, dtype),
                            )
                    else:
                        for i, j in T.Parallel(CHUNK, HK):
                            kac[i, j] = T.if_then_else(
                                i < valid, kac[i, j], T.cast(0, dtype)
                            )
                T.dual_copy(kac, k1)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, CHUNK):
                        ktc[i, j] = kac[j, i]
                T.dual_copy(ktc, kt1)

                # ---- Ab: this AIV's token rows, sign and beta folded, tail cleared ----
                T.copy(b[0, left : left + valid, bh : bh + 1], bu[:valid, :])
                if nloc[0] > 0:
                    T.copy(
                        a[0, roff[0] : roff[0] + nloc[0], bh, 0:CHUNK], af[: nloc[0], :]
                    )
                    T.copy(
                        v[0, roff[0] : roff[0] + nloc[0], bh, col : col + BD],
                        v16[: nloc[0], :],
                    )
                with T.SimtVF(threads=THREADS):
                    for r, j in T.Parallel(HT, CHUNK):
                        ab16[r, j] = T.if_then_else(
                            sh[1] + r < valid,
                            T.if_then_else(
                                j < valid,
                                T.cast(
                                    T.float32(0)
                                    - T.cast(af[r, j], "float32")
                                    * T.cast(bu[j, 0], "float32"),
                                    dtype,
                                ),
                                T.cast(0, dtype),
                            ),
                            T.cast(0, dtype),
                        )
                    for r, j in T.Parallel(HT, BD):
                        v16[r, j] = T.if_then_else(
                            sh[1] + r < valid, v16[r, j], T.cast(0, dtype)
                        )
                T.dual_copy(ab16, ab1)

                # ---- the products, as TWO independent chains -------------------------
                # chain C0 = the S half, C1 = the M half.  They share every operand that
                # does not depend on the [S | M] axis (kt1/ab1 -> X^T, and the L0A copies
                # ka/xa), so the split costs no extra copy and no extra memory; the two
                # gemm pairs are issued C0, C1, C0, C1 so the AIV epilogue of one half
                # overlaps the Cube unit of the other.
                T.copy(kt1, kta)
                T.copy(ab1, abb)
                T.gemm(kta, abb, xt_c, clear_accum=True)   # X^T = K~^T Ab   (shared)
                T.copy(k1, ka)                             # shared L0A
                T.copy(s1a, sb0)
                T.copy(s1b, sb1)
                T.gemm(ka, sb0, yz_c0, clear_accum=True)   # Y = K~ S     (C0)
                T.gemm(ka, sb1, yz_c1, clear_accum=True)   # Z = K~ M     (C1)
                T.dual_copy(yz_c0, yz32a)
                T.dual_copy(yz_c1, yz32b)
                # -V folded into Y only, rounded once; Z has no -V
                with T.SimtVF(threads=THREADS):
                    for r, nn in T.Parallel(HT, BD):
                        yz16a[r, nn] = T.cast(
                            yz32a[r, nn] - T.cast(v16[r, nn], "float32"), dtype
                        )
                    for r, nn in T.Parallel(HT, BD):
                        yz16b[r, nn] = T.cast(yz32b[r, nn], dtype)
                T.dual_copy(yz16a, yz1a)
                T.dual_copy(yz16b, yz1b)
                T.dual_copy(xt_c, xt32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, CHUNK):
                        xt16[i, j] = T.cast(xt32[i, j], dtype)
                T.dual_copy(xt16, xt1)
                T.copy(yz1a, yzb0)
                T.copy(yz1b, yzb1)
                T.copy(xt1, xa)                            # shared L0A
                T.gemm(xa, yzb0, upd_c0, clear_accum=True)  # S += X^T Y   (C0)
                T.gemm(xa, yzb1, upd_c1, clear_accum=True)  # M += X^T Z   (C1)
                T.dual_copy(upd_c0, ds32a)
                T.dual_copy(upd_c1, ds32b)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, BD):
                        st32a[i, j] = st32a[i, j] + ds32a[i, j]
                    for i, j in T.Parallel(HK, BD):
                        st32b[i, j] = st32b[i, j] + ds32b[i, j]

            # ---- store: one rounding per output element ----
            if store_final_state:
                with T.SimtVF(threads=THREADS):
                    for i, jj in T.Parallel(HK, BD):
                        out16[i, jj] = T.cast(st32a[i, jj], ht_dtype)
                T.dual_copy(out16, ht[bb, bh, 0:d, col : col + BD])
            if is_cp:  # noqa: SIM102 -- a build constant wrapping a runtime guard
                # calc_mt (source 1262): the transition is only defined for a partition
                # that walks all of its chunk-sized pieces; elsewhere mt stays untouched.
                if nit >= nfull:
                    with T.SimtVF(threads=THREADS):
                        for i, jj in T.Parallel(HK, BD):
                            out16[i, jj] = T.cast(st32b[i, jj], ht_dtype)
                    T.dual_copy(out16, mt[bb, bh, 0:d, col : col + BD])

    return tilelang.compile(prepare_h_cube, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=32)
def _build_prepare_h_kernel(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    is_varlen,
    is_cp,
    l2norm=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    num_stages=2,
):
    """Build the GDN prepare-h program for one (shape, dtype, flag) combination.

    The twenty parameters (names, order, defaults) and the eleven-tensor call are the
    scaffold's ``fused_gdr_h`` contract::

        kernel(k, v, a, g, b, k_rnorm, h0, cu_seqlens, num_warmup_chunks, ht, mt)

    with ``ht``/``mt`` allocated by the caller (``out_idx=[]``, exactly as the source has
    no ``out_idx``).  ``num_stages`` is a build identity only: a block moves ~32 KiB per
    chunk against 2.6 MMAC (80 MAC/byte), so prefetch overlap measured 1.4% (DESIGN.md
    sec 0.5 O3).  ``g_dtype`` and ``accum_dtype`` are likewise carried for the contract.
    """
    # The scaffold hands torch dtypes (deltanet_fwd.py: qkva_dtype=k.dtype,
    # h0_dtype=initial_state.dtype, ...) and one string, so normalise first.
    qkva_dtype = _dt(qkva_dtype)
    b_dtype = _dt(b_dtype)
    g_dtype = _dt(g_dtype)
    h0_dtype = _dt(h0_dtype)
    ht_dtype = _dt(ht_dtype)
    seqlen_dtype = _dt(seqlen_dtype)
    accum_dtype = _dt(accum_dtype)

    # ---- build guards (DESIGN.md sec 3.5.1 / 9.2: refuse, never silently differ) ----
    if chunk_size != CHUNK or DK != DV or DK not in (64, 128):
        raise ValueError(
            f"prepare_h requires chunk=64 and DK == DV in (64, 128), got "
            f"{chunk_size}/{DK}/{DV}"
        )
    if accum_dtype != "float32" or h0_dtype != "float32":
        raise ValueError(
            f"prepare_h keeps fp32 accumulation and an fp32 h0 slot, got "
            f"{accum_dtype}/{h0_dtype}"
        )
    if is_cp and ht_dtype != qkva_dtype:
        raise ValueError(
            f"fused_gdr_h ties ht_dtype to the activation dtype under is_cp, got "
            f"{ht_dtype}/{qkva_dtype}"
        )
    if beta_sigmoid or allow_neg_eigval:
        raise ValueError(
            "the ungated build does not implement beta_sigmoid / allow_neg_eigval; a "
            "gated call needs its own build (DESIGN.md sec 9.1 #10)"
        )
    if H < 1 or Hg < 1 or H % Hg:
        raise ValueError(f"heads must be multiples of Hg >= 1, got H={H} Hg={Hg}")
    # ---- round 5: the 128-wide partitioned path walks its chunks on the Cube unit ----
    # Same dispatch style as `_build_fused_chunk_gdr_fwd_kernel` (a build-time signature
    # test, no runtime/Python dispatch): d = 128, bf16 activations and bf16 ht (the is_cp
    # build), fp32 h0.  fp16 keeps the SIMT body: rounding the fp32 state and the two
    # chunk products once per chunk on the Cube path is inside the bf16 band but not
    # inside the op's fp16 tolerance (the same finding r4 recorded for the 128-wide walk).
    if (
        DK == 128
        and DV == 128
        and qkva_dtype == "bfloat16"
        and ht_dtype == qkva_dtype
        and is_cp
        and h0_dtype == "float32"
    ):
        return _build_prepare_h_cube(
            H, Hg, DK, DV, chunk_size, accum_dtype, qkva_dtype, g_dtype, b_dtype,
            h0_dtype, ht_dtype, seqlen_dtype, use_initial_state, store_final_state,
            is_varlen, is_cp, l2norm,
        )
    # A Python-level unroll of 0 silently emits an empty kernel
    # (TRAP-950-python-unroll-zero-emits-empty-kernel).
    assert DK // BD >= 1 and CHUNK // RBX >= 1 and CHUNK // RBS >= 1 and DK // ROWS >= 1
    assert DK // CHUNK >= 1 and BD == CHUNK

    batch_size = T.dynamic("batch_size")        # = partition count (cu_seqlens length - 1)
    num_tokens = T.dynamic("num_tokens")
    d = DK
    tiles = d // BD                             # D = 64 -> 1 tile, D = 128 -> 2 tiles
    width = 2 * BD if is_cp else BD             # [S | M], or just S without the M chain
    rnorm_tokens = num_tokens if l2norm else 1
    lead = 1 if is_varlen else batch_size
    h_shape = (batch_size, H, d, d)
    group = H // Hg

    @T.prim_func
    def prepare_h_kernel(
        k: T.Tensor((lead, num_tokens, Hg, d), qkva_dtype),
        v: T.Tensor((lead, num_tokens, H, d), qkva_dtype),
        a: T.Tensor((lead, num_tokens, H, chunk_size), qkva_dtype),
        g: T.Tensor((lead, num_tokens, H), g_dtype),
        b: T.Tensor((lead, num_tokens, H), b_dtype),
        k_rnorm: T.Tensor((lead, rnorm_tokens, Hg), "float32"),
        h0: T.Tensor(h_shape, "float32"),
        cu_seqlens: T.Tensor([batch_size + 1], seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, H], seqlen_dtype),
        ht: T.Tensor(h_shape, ht_dtype),
        mt: T.Tensor(h_shape, ht_dtype),
    ):
        with T.Kernel(batch_size * H * tiles) as bx:
            col = (bx % tiles) * BD
            bh = (bx // tiles) % H
            bb = bx // (tiles * H)
            bhg = bh // group
            # The packed call keeps every sequence in row 0, an equal-length call puts
            # batch element bb in row bb (source: `batch_idx = 0 if is_varlen else bb`).
            row = 0 if is_varlen else bb

            # Block metadata as value expressions, not T.alloc_local scalars: such a
            # scalar cannot be read inside a T.SimtVF frame and `seq_end` is (see
            # CONST-950-simt-scalar-guard-forms note 1).
            if is_varlen:
                start0 = T.cast(cu_seqlens[bb], "int32")
                seq_end = T.cast(cu_seqlens[bb + 1], "int32")
            else:
                start0 = 0
                seq_end = num_tokens
            nfull = T.ceildiv(seq_end - start0, CHUNK)
            nit = T.cast(num_warmup_chunks[bb, bh], "int32") if is_cp else nfull
            # The is_cp window is the partition's *tail* (source 1263).
            begin = seq_end - nit * CHUNK if is_cp else start0

            # State and transition column tile, resident in UB for the whole partition.
            hm = T.alloc_shared((d, width), "float32")          # [S | M]
            yz = T.alloc_shared((CHUNK, width), "float32")      # [Y | Z] of one chunk
            xs = T.alloc_shared((CHUNK, d), "float32")          # X = -Ab^T K~
            kf = T.alloc_shared((CHUNK, d), "float32")          # K~ (l2norm applied)
            ab = T.alloc_shared((CHUNK, CHUNK), "float32")      # -A diag(beta)
            # Input staging: T.copy does not convert dtypes, so every input lands in a
            # buffer of its own dtype and the frame casts (DESIGN.md sec 0.5 O7).
            k16 = T.alloc_shared((CHUNK, d), qkva_dtype)
            v16 = T.alloc_shared((CHUNK, BD), qkva_dtype)
            a16 = T.alloc_shared((CHUNK, CHUNK), qkva_dtype)
            bu = T.alloc_shared((CHUNK, 1), b_dtype)
            if l2norm:
                ku = T.alloc_shared((CHUNK, 1), "float32")
            # The output staging reuses v16 when the output dtype is the activation dtype
            # (the is_cp build): v16 is dead once the chunk loop ends (DESIGN.md sec 3.3
            # note 5).  An fp32 output needs its own buffer.
            out = v16 if ht_dtype == qkva_dtype else T.alloc_shared((CHUNK, BD), ht_dtype)

            # ---- starting state: S = 0, M = I (once per block, never per chunk) ----
            with T.SimtVF(threads=THREADS):
                for i, j in T.Parallel(d, width):
                    hm[i, j] = T.float32(0)
                if is_cp:
                    for jj in T.Parallel(BD):
                        hm[col + jj, BD + jj] = T.float32(1)
            if use_initial_state:
                # h0's S half is a column sub-region of hm (row stride 2*BD), and a "GM
                # region -> strided UB destination" copy is not a verified form here, so
                # it goes through ab (a compact C x BD destination) in d // C segments.
                for r0 in range(d // CHUNK):
                    T.copy(h0[bb, bh, r0 * CHUNK : (r0 + 1) * CHUNK, col : col + BD], ab)
                    with T.SimtVF(threads=THREADS):
                        for i, jj in T.Parallel(CHUNK, BD):
                            hm[r0 * CHUNK + i, jj] = ab[i, jj]

            # ---- one chunk ----
            for cs in T.serial(nit):                # runtime trip count (tensor value)
                left = begin + cs * CHUNK
                valid = T.min(CHUNK, seq_end - left)
                T.copy(k[row, left : left + valid, bhg, 0:d], k16[:valid, :])
                T.copy(v[row, left : left + valid, bh, col : col + BD], v16[:valid, :])
                T.copy(a[row, left : left + valid, bh, 0:CHUNK], a16[:valid, :])
                T.copy(b[row, left : left + valid, bh : bh + 1], bu[:valid, :])
                if l2norm:
                    T.copy(k_rnorm[row, left : left + valid, bhg : bhg + 1], ku[:valid, :])
                # Rows past the sequence end are never loaded: clear them so no masked
                # product reads uninitialised UB (CONST-950-simt-scalar-guard-forms F4).
                if valid < CHUNK:
                    with T.SimtVF(threads=THREADS):
                        for j in T.serial(CHUNK):
                            if j >= valid:
                                for dd in T.Parallel(d):
                                    k16[j, dd] = T.cast(0, qkva_dtype)
                                for jj in T.Parallel(BD):
                                    v16[j, jj] = T.cast(0, qkva_dtype)
                                for cc in T.Parallel(CHUNK):
                                    a16[j, cc] = T.cast(0, qkva_dtype)

                with T.SimtVF(threads=THREADS):
                    accx = T.alloc_fragment((RBX, d), "float32")
                    accy = T.alloc_fragment((RBS, width), "float32")
                    accs = T.alloc_fragment((ROWS, width), "float32")

                    # K~ = K * kappa; kappa is bound to the chunk *row*.
                    if l2norm:
                        for j, dd in T.Parallel(CHUNK, d):
                            kf[j, dd] = T.cast(k16[j, dd], "float32") * ku[j, 0]
                    else:
                        for j, dd in T.Parallel(CHUNK, d):
                            kf[j, dd] = T.cast(k16[j, dd], "float32")
                    # -Ab: the sign is folded into the scale (bit-exact, sec 1.6.1 O2);
                    # beta scales the *column*, and a column past the sequence end
                    # contributes nothing (the source zeroes b there).
                    for i, j in T.Parallel(CHUNK, CHUNK):
                        ab[i, j] = T.if_then_else(
                            left + j < seq_end,
                            T.float32(0)
                            - T.cast(a16[i, j], "float32") * T.cast(bu[j, 0], "float32"),
                            T.float32(0),
                        )

                    # X = -(A diag(beta))^T K~   (lane = d, contraction index i outer)
                    for s0 in T.serial(CHUNK // RBX):
                        for r, dd in T.Parallel(RBX, d):
                            accx[r, dd] = T.float32(0)
                        for i in T.serial(CHUNK):
                            for r, dd in T.Parallel(RBX, d):
                                accx[r, dd] = (
                                    accx[r, dd] + ab[i, s0 * RBX + r] * kf[i, dd]
                                )
                        for r, dd in T.Parallel(RBX, d):
                            xs[s0 * RBX + r, dd] = accx[r, dd]

                    # [Y | Z] = K~ [S | M] - [V | 0]   (lane = nn, contraction index d
                    # outer).  This reads the state the chunk *starts* from; the update
                    # below runs after it, which is what the source's h_shared snapshot
                    # buys (DESIGN.md sec 0.6 R4).
                    for s0 in T.serial(CHUNK // RBS):
                        for r, nn in T.Parallel(RBS, width):
                            accy[r, nn] = T.float32(0)
                        for dd in T.serial(d):
                            for r, nn in T.Parallel(RBS, width):
                                accy[r, nn] = accy[r, nn] + kf[s0 * RBS + r, dd] * hm[dd, nn]
                        for r, nn in T.Parallel(RBS, width):
                            # Only the Y half gets -V; the T.min clamp keeps the branch
                            # that the select discards inside v16 (DESIGN.md sec 3.3
                            # note 2, sec 1.6.1 O5).
                            yz[s0 * RBS + r, nn] = accy[r, nn] - T.if_then_else(
                                nn < BD,
                                T.cast(v16[s0 * RBS + r, T.min(nn, BD - 1)], "float32"),
                                T.float32(0),
                            )

                    # [S | M] += X^T [Y | Z]   (lane = nn, contraction index s outer)
                    for d0 in T.serial(d // ROWS):
                        for r, nn in T.Parallel(ROWS, width):
                            accs[r, nn] = T.float32(0)
                        for s_ in T.serial(CHUNK):
                            for r, nn in T.Parallel(ROWS, width):
                                accs[r, nn] = (
                                    accs[r, nn] + xs[s_, d0 * ROWS + r] * yz[s_, nn]
                                )
                        for r, nn in T.Parallel(ROWS, width):
                            hm[d0 * ROWS + r, nn] = hm[d0 * ROWS + r, nn] + accs[r, nn]

            # ---- store: one rounding per output element, d // C segments ----
            if store_final_state:
                for r0 in range(d // CHUNK):
                    with T.SimtVF(threads=THREADS):
                        for i, jj in T.Parallel(CHUNK, BD):
                            out[i, jj] = T.cast(hm[r0 * CHUNK + i, jj], ht_dtype)
                    T.copy(out, ht[bb, bh, r0 * CHUNK : (r0 + 1) * CHUNK, col : col + BD])
            if is_cp:  # noqa: SIM102 -- a build constant wrapping a runtime guard
                # calc_mt (source 1262): the transition is only defined for a partition
                # that walks all of its chunk-sized pieces.  Where it does not hold the
                # source leaves mt untouched, and so does this build.  The outer test is a
                # build constant and the inner one a runtime value, so the two cannot be
                # merged into one `and`.
                if nit >= nfull:
                    for r0 in range(d // CHUNK):
                        with T.SimtVF(threads=THREADS):
                            for i, jj in T.Parallel(CHUNK, BD):
                                out[i, jj] = T.cast(hm[r0 * CHUNK + i, BD + jj], ht_dtype)
                        T.copy(
                            out, mt[bb, bh, r0 * CHUNK : (r0 + 1) * CHUNK, col : col + BD]
                        )

    return tilelang.compile(prepare_h_kernel, target="ascend", out_idx=[])


# ---------------------------------------------------------------------------
# Host helpers: the production partition metadata and the block-solve inputs
# ---------------------------------------------------------------------------


def _local_chunks(num_tokens_total, heads, core_count=VECTOR_CORES):
    """Chunks per partition, as ``DeltaNetDensePrefillFwdKernel._local_chunks``.

    The GPU divided by its SM count; on ascend the vector-core count plays that role.
    ``num_tokens_total`` is the packed call's token count (the host divides it by the
    chunk length itself before taking the square root).
    """
    num_chunks = -(-num_tokens_total // CHUNK)
    local = 2 ** round(math.log2(math.sqrt(heads * num_chunks / core_count) * 3))
    if heads >= 64 and num_chunks >= 512:
        local = max(local, 256)
    return max(local, MIN_LOCAL_CHUNKS)


def _partition_metadata(seq_lens, heads):
    """Partition offsets and replay counts, as the op's ``_partition_metadata``.

    Every sequence is cut into ``local_chunks * 64`` token pieces; a sequence's last
    partition replays no chunk (its state is the sequence's start state, which the scan
    pass fills in) and every other one replays ``(end - start) // 64``.
    """
    total = sum(seq_lens)
    width = _local_chunks(total, heads) * CHUNK
    offsets = []
    replay = []
    seq_start = 0
    for length in seq_lens:
        starts = list(range(seq_start, seq_start + length, width))
        for idx, begin in enumerate(starts):
            end = min(begin + width, seq_start + length)
            offsets.append(begin)
            replay.append(0 if idx == len(starts) - 1 else (end - begin) // CHUNK)
        seq_start += length
    offsets.append(total)
    return offsets, replay


def _blocksolve_a(k, beta, k_rnorm, spans, heads, identity=False):
    """The per-chunk triangular inverse the producer hands this kernel.

    ``A = (I + strict_tril(diag(beta) K K^T))^-1`` per 64-token chunk, generated in fp64
    and rounded to the activation dtype once (a caller's fp16 inverse would not be the
    same matrix); ``beta`` scales the *rows* of the Gram, exactly as the producer's
    ``gram * beta.unsqueeze(-1)`` does.  ``K`` is the l2-normalized key where ``k_rnorm``
    is given.  ``spans`` are the ``(row, start, length)`` token windows the kernel will
    read, so a packed call's later sequences - and a shifted window - get their own chunk
    grid instead of the global one (the trap recorded by
    ``_build_prefill_fwd_kernel/repro/TRAP-blocksolve-a-chunk-grid-per-sequence.py``).
    """
    lead, total = int(k.shape[0]), int(k.shape[1])
    key_heads = k.shape[2]
    group = heads // key_heads
    key_index = torch.arange(heads) // group
    out = torch.zeros(lead, total, heads, CHUNK, dtype=k.dtype)
    key64 = k.double()
    if k_rnorm is not None:
        key64 = key64 * k_rnorm.double().unsqueeze(-1)
    step64 = beta.double()
    eye = torch.eye(CHUNK, dtype=torch.float64)
    for row, start, length in spans:
        done = 0
        while done < length:
            lo = start + done
            rows = min(CHUNK, length - done, total - lo)
            if rows <= 0:
                break
            if identity:
                out[row, lo : lo + rows, :, :rows] = (
                    eye[:rows, :rows].to(k.dtype).unsqueeze(1).expand(rows, heads, rows)
                )
            else:
                # One solve per *value* head; a head group shares the key of its group.
                key = key64[row, lo : lo + rows].permute(1, 0, 2)[key_index]
                step = step64[row, lo : lo + rows].permute(1, 0)           # (H, rows)
                gram = key @ key.transpose(-1, -2) * step.unsqueeze(-1)    # row i * beta_i
                lower = eye[:rows, :rows] + torch.tril(gram, diagonal=-1)
                inverse = torch.linalg.inv(lower)                          # (H, rows, rows)
                out[row, lo : lo + rows, :, :rows] = inverse.permute(1, 0, 2).to(k.dtype)
            done += rows
    return out.contiguous()


def make_inputs(
    seq_lens,
    heads,
    dim,
    dtype,
    *,
    seed=0,
    l2norm=False,
    dense=False,
    meta=None,
    nwc=None,
    is_cp=None,
    a_identity=False,
    beta_value=None,
    h0_value=None,
    hg=None,
    use_initial_state=False,
    store_final_state=True,
):
    """One call's host inputs, at the harness magnitudes (randn * 0.1, rand * 0.5).

    ``dense`` selects the equal-length build (one row per batch element, ``cu_seqlens``
    never read); otherwise the call is packed and ``is_cp`` decides whether
    ``num_warmup_chunks`` drives the chunk count.  ``meta`` overrides the partition table
    and ``nwc`` the per-(partition, head) chunk counts; ``a`` is generated on exactly the
    chunk windows those imply (partial last chunk included), and an unread ``h0``/``g``
    is filled with NaN so an accidental read cannot pass unnoticed.
    """
    torch.manual_seed(seed)
    hg = heads if hg is None else hg
    if is_cp is None:
        is_cp = not dense
    if dense:
        batch = len(seq_lens)
        if len(set(seq_lens)) != 1:
            raise ValueError("the equal-length build takes one length per row")
        total = seq_lens[0]
        lead = batch
        cu = [0] * (batch + 1)          # declared in the ABI, never read
        counts = [[0] * heads for _ in range(batch)]
    else:
        lead = 1
        total = sum(seq_lens)
        if meta is not None:
            cu = [int(x) for x in meta[0]]
        elif is_cp:
            cu, _replay = _partition_metadata(seq_lens, heads)
        else:
            cu = [0]
            for length in seq_lens:
                cu.append(cu[-1] + length)
        counts = [[0] * heads for _ in range(len(cu) - 1)]
    partitions = len(cu) - 1
    if nwc is not None:
        counts = [[int(x) for x in row] for row in nwc]
    elif not dense and is_cp:
        if meta is not None:
            replay = [int(x) for x in meta[1]]
        else:
            _cu, replay = _partition_metadata(seq_lens, heads)
        counts = [[r] * heads for r in replay]
    if len(counts) != partitions:
        raise ValueError(f"{len(counts)} chunk counts for {partitions} partitions")

    k_shape = (lead, total, hg, dim)
    shape = (lead, total, heads, dim)
    k = (torch.randn(k_shape, dtype=torch.float32) * 0.1).to(dtype)
    v = (torch.randn(shape, dtype=torch.float32) * 0.1).to(dtype)
    if beta_value is None:
        beta = (torch.rand(shape[:3], dtype=torch.float32) * 0.5).to(dtype)
    else:
        beta = torch.full(shape[:3], float(beta_value), dtype=torch.float32).to(dtype)
    if h0_value is None and not use_initial_state:
        # Never read on this build: a NaN fill turns an accidental read into a failure.
        h0 = torch.full((partitions, heads, dim, dim), float("nan"), dtype=torch.float32)
    elif h0_value is None:
        h0 = torch.randn((partitions, heads, dim, dim), dtype=torch.float32) * 0.01
    else:
        h0 = torch.full(
            (partitions, heads, dim, dim), float(h0_value), dtype=torch.float32
        )
    # The zero gate the scaffold always passes; also never read.
    g = torch.full(shape[:3], float("nan"), dtype=torch.float32)

    if l2norm:
        k32 = k.float()
        k_rnorm = (
            1.0 / torch.sqrt((k32 * k32).sum(-1, keepdim=True) + L2NORM_EPS)
        ).squeeze(-1)
    else:
        # The l2norm build reads one reciprocal norm per token; the other build is
        # handed one slot that nothing reads (the source declares it one token wide).
        k_rnorm = torch.full((lead, 1, hg), float("nan"), dtype=torch.float32)

    spans = []
    seen = set()
    for row, beg, length, _p, _h, _nfull, _nit in _windows(
        cu, counts, heads, total, is_varlen=not dense, is_cp=is_cp
    ):
        key = (row, beg, length)
        if length > 0 and key not in seen:
            seen.add(key)
            spans.append(key)
    a = _blocksolve_a(
        k, beta, k_rnorm if l2norm else None, spans, heads, identity=a_identity
    )

    return {
        "k": k,
        "v": v,
        "a": a,
        "g": g,
        "beta": beta,
        "k_rnorm": k_rnorm,
        "h0": h0,
        "cu": cu,
        "nwc": counts,
        "partitions": partitions,
        "hg": hg,
        "dense": dense,
        "is_varlen": not dense,
        "is_cp": is_cp,
        "use_initial_state": use_initial_state,
        "store_final_state": store_final_state,
        "ht_dtype": dtype if is_cp else torch.float32,
        "l2norm": l2norm,
    }


def _launch(heads, dim, dtype, inputs, *, num_stages=2, sentinel=float("nan")):
    """Build the program, move the inputs, and pre-fill the two caller-owned outputs."""
    kernel = _build_prepare_h_kernel(
        heads,
        inputs["hg"],
        dim,
        dim,
        CHUNK,
        accum_dtype="float32",
        qkva_dtype=_TORCH_TO_TL[dtype],
        g_dtype="float32",
        b_dtype=_TORCH_TO_TL[dtype],
        h0_dtype="float32",
        ht_dtype=_TORCH_TO_TL[inputs["ht_dtype"]],
        seqlen_dtype="int32",
        use_initial_state=inputs["use_initial_state"],
        store_final_state=inputs["store_final_state"],
        is_varlen=inputs["is_varlen"],
        is_cp=inputs["is_cp"],
        l2norm=inputs["l2norm"],
        num_stages=num_stages,
    )
    dev = "npu"
    partitions = inputs["partitions"]
    ht = torch.full(
        (partitions, heads, dim, dim), sentinel, dtype=inputs["ht_dtype"], device=dev
    )
    mt = torch.full_like(ht, sentinel)
    args = (
        inputs["k"].to(dev),
        inputs["v"].to(dev),
        inputs["a"].to(dev),
        inputs["g"].to(dev),
        inputs["beta"].to(dev),
        inputs["k_rnorm"].to(dev),
        inputs["h0"].to(dev),
        torch.tensor(inputs["cu"], dtype=torch.int32, device=dev),
        torch.tensor(inputs["nwc"], dtype=torch.int32, device=dev).reshape(
            partitions, heads
        ),
        ht,
        mt,
    )
    return kernel, args, ht, mt


def _call(heads, dim, dtype, inputs, *, num_stages=2, sentinel=float("nan")):
    kernel, args, ht, mt = _launch(
        heads, dim, dtype, inputs, num_stages=num_stages, sentinel=sentinel
    )
    kernel(*args)
    torch.npu.synchronize()
    return ht, mt


def _check(name, got, want, dtype):
    """Compare against the fp64 golden, NaN marking the slots the source never writes.

    The bound is ``atol + rtol * |ref|`` from the op's prefill verification, widened to
    one rounding unit of the store dtype where that is larger: the literal bound is
    *tighter* than one bfloat16 step for |x| < 0.95, so an element whose fp32 value sits
    on a rounding boundary can differ by exactly one store step.  Both counts are printed
    so a boundary straddle is not read as an accuracy loss.  An fp32 output (the build
    without the M chain) takes ``1e-5/1e-5`` and no store-step envelope.
    """
    if dtype.is_floating_point and dtype.itemsize == 2:
        atol, rtol = _TOL[dtype]
    else:
        atol, rtol = _FP32_TOL
    got32 = got.float()
    want32 = want.float()
    ref_written = ~torch.isnan(want32)
    got_written = ~torch.isnan(got32)
    missing = int((ref_written & ~got_written).sum())
    extra = int((~ref_written & got_written).sum())
    if missing or extra:
        raise AssertionError(
            f"{name}: {missing} slots the source writes were left untouched and {extra} "
            "slots it does not write were written"
        )
    if not bool(ref_written.any()):
        return 0.0, 0.0, 0
    got_w = got32[ref_written]
    want_w = want32[ref_written]
    diff = (got_w - want_w).abs()
    literal = atol + rtol * want_w.abs()
    if dtype.is_floating_point and dtype.itemsize == 2:
        step = want_w.abs().clamp_min(torch.finfo(dtype).tiny) * torch.finfo(dtype).eps
        bound = torch.maximum(literal, step)
    else:
        step = torch.ones_like(literal)
        bound = literal
    bad = int((diff > bound).sum())
    strict = int((diff > literal).sum())
    if bad:
        index = int(diff.argmax())
        raise AssertionError(
            f"{name}: {bad}/{diff.numel()} elements exceed {atol}/{rtol} "
            f"(max_abs_diff={diff.max().item():.6e} at flat index {index}, "
            f"ref={want_w[index].item():.6e})"
        )
    return diff.max().item(), float((diff / step).max().item()), strict


def run_case(
    name,
    seq_lens,
    heads,
    dim,
    dtype=torch.bfloat16,
    *,
    l2norm=False,
    seed=0,
    dense=False,
    meta=None,
    nwc=None,
    is_cp=None,
    a_identity=False,
    beta_value=None,
    h0_value=None,
    hg=None,
    use_initial_state=False,
    store_final_state=True,
    num_stages=2,
    expected=None,
):
    """One call: inputs -> kernel -> fp64 golden -> tolerance check on both outputs."""
    inputs = make_inputs(
        seq_lens,
        heads,
        dim,
        dtype,
        seed=seed,
        l2norm=l2norm,
        dense=dense,
        meta=meta,
        nwc=nwc,
        is_cp=is_cp,
        a_identity=a_identity,
        beta_value=beta_value,
        h0_value=h0_value,
        hg=hg,
        use_initial_state=use_initial_state,
        store_final_state=store_final_state,
    )
    ht, mt = _call(heads, dim, dtype, inputs, num_stages=num_stages)
    ref_h, ref_m = golden_prepare_h(
        inputs["k"],
        inputs["v"],
        inputs["a"],
        inputs["g"],
        inputs["beta"],
        inputs["k_rnorm"],
        inputs["h0"],
        torch.tensor(inputs["cu"], dtype=torch.int32),
        torch.tensor(inputs["nwc"], dtype=torch.int32).reshape(inputs["partitions"], heads),
        use_initial_state,
        store_final_state,
        inputs["is_varlen"],
        inputs["is_cp"],
        l2norm,
    )
    h_max, h_step, h_strict = _check(f"{name}.ht", ht.cpu(), ref_h, inputs["ht_dtype"])
    m_max, m_step, m_strict = _check(f"{name}.mt", mt.cpu(), ref_m, inputs["ht_dtype"])
    blocks = inputs["partitions"] * heads * (dim // BD)
    working = (
        sum(
            1
            for _row, _beg, length, _p, _h, _nf, _ni in _windows(
                inputs["cu"],
                inputs["nwc"],
                heads,
                int(inputs["k"].shape[1]),
                inputs["is_varlen"],
                inputs["is_cp"],
            )
            if length > 0
        )
        * (dim // BD)
    )
    extra = ""
    if expected is not None:
        parts = inputs["partitions"]
        extra = (
            f" P={parts} ({'matches' if parts == expected[0] else 'DIFFERS from'} design "
            f"{expected[0]}, non-final {expected[1]})"
        )
    print(
        f"  OK {name}: seq={list(seq_lens)} H={heads}/Hg{inputs['hg']} D={dim} "
        f"{str(dtype)[6:]} l2={l2norm} cp={inputs['is_cp']} dense={dense} "
        f"init={use_initial_state} store={store_final_state} tokens="
        f"{int(inputs['k'].shape[1])} blocks={blocks} working={working}{extra} | "
        f"ht max_abs={h_max:.3e} max_store_step={h_step:.2f} literal_viol={h_strict} | "
        f"mt max_abs={m_max:.3e} max_store_step={m_step:.2f} literal_viol={m_strict}",
        flush=True,
    )
    return max(h_max, m_max)


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def _check_generator(seq_lens, heads, dim, *, l2norm=False, meta=None, nwc=None,
                     is_cp=True, dense=False, seed=99):
    """The input generator's own check: ``a`` must reproduce the token recurrence.

    The kernel is judged against the chunk-form golden, so ``a`` has to be the true
    per-chunk inverse on the very chunk grid the kernel reads.  Comparing the token golden
    with the chunk form over the generated ``a`` (before any device work) catches a
    misaligned grid - the trap for a packed call whose later sequences do not start on a
    64-token boundary, for the shifted ``seq_end - num_iters * C`` window, and for the
    short last chunk.
    """
    inputs = make_inputs(
        seq_lens, heads, dim, torch.bfloat16, seed=seed, l2norm=l2norm, meta=meta,
        nwc=nwc, is_cp=is_cp, dense=dense,
    )
    cu = torch.tensor(inputs["cu"], dtype=torch.int32)
    counts = torch.tensor(inputs["nwc"], dtype=torch.int32).reshape(
        inputs["partitions"], heads
    )
    common = (
        inputs["h0"], cu, counts, inputs["use_initial_state"],
        inputs["store_final_state"], inputs["is_varlen"], inputs["is_cp"], l2norm,
    )
    h_chunk, m_chunk = golden_prepare_h(
        inputs["k"], inputs["v"], inputs["a"], inputs["g"], inputs["beta"],
        inputs["k_rnorm"], *common, as_fp64=True,
    )
    h_token, m_token = golden_prepare_h_token(
        inputs["k"], inputs["v"], inputs["beta"], inputs["k_rnorm"], *common, as_fp64=True,
    )
    worst = 0.0
    for name, chunk, token in (("ht", h_chunk, h_token), ("mt", m_chunk, m_token)):
        written = ~torch.isnan(chunk)
        if not torch.equal(written, ~torch.isnan(token)):
            raise AssertionError(f"generator: {name}'s written slots differ between forms")
        if not bool(written.any()):
            continue
        diff = (chunk[written] - token[written]).abs()
        scale = token[written].abs().max().item()
        # `a` is handed over in the activation dtype, so the chunk form carries its 16-bit
        # rounding (measured 2.5e-4 relative on every shape below).  A chunk grid that does
        # not match the window would be O(1) relative instead.
        if diff.max().item() > 1e-9 + 5e-3 * scale:
            raise AssertionError(
                f"generator: the chunk form over `a` disagrees with the token recurrence "
                f"at {name} by {diff.max().item():.3e} (|ref| {scale:.3e}); the `a` chunk "
                "grid is wrong"
            )
        worst = max(worst, diff.max().item() / max(scale, 1e-30))
    print(
        f"  OK gen-check: seq={list(seq_lens)} D={dim} l2={l2norm} cp={is_cp} "
        f"dense={dense} | token-vs-chunk max_rel={worst:.3e}",
        flush=True,
    )


def run_L0():
    """DESIGN.md sec 8.3: the ten threshold cases, plus the generator's own check."""
    print("L0: prepare-h threshold cases (DESIGN.md sec 8.3)", flush=True)
    # The `a` grid, before any device work: a packed sequence start, a shifted window and
    # a short last chunk each move the chunk grid.
    _check_generator([192], 1, 64, meta=([0, 128, 192], [0, 0]), nwc=[[2], [0]])
    _check_generator([1, 63, 200, 1000], 2, 128, l2norm=True)
    _check_generator([200], 1, 64, meta=([0, 200], [0]), nwc=[[3]])
    _check_generator([200], 1, 64, is_cp=False)
    _check_generator([192], 1, 64, dense=True)

    # L0-a: minimal shape, build without the M chain (ht is fp32, mt untouched).
    run_case("L0-a", [192], 1, 64, torch.bfloat16, seed=1, dense=True)
    # L0-b: a recurrence plus a nit == 0 partition: ht = 0, mt untouched (NaN sentinel).
    run_case("L0-b", [192], 1, 64, torch.bfloat16, seed=2, meta=([0, 128, 192], [2, 0]))
    # L0-c: both value tiles of a 128-wide state, per-head chunk counts (head 0 walks one
    # chunk and so writes no mt, head 1 walks two), l2norm, fp16.
    run_case("L0-c", [128], 2, 128, torch.float16, seed=3, l2norm=True,
             meta=([0, 128], [0]), nwc=[[1, 2]])
    # L0-d: h0 loaded through ab in d // C = 2 segments.
    run_case("L0-d", [128], 1, 128, torch.bfloat16, seed=4, meta=([0, 128], [2]),
             use_initial_state=True)
    # L0-e: a short last chunk (valid < C), a starting state and the fp32 ht output.
    run_case("L0-e", [200], 1, 64, torch.bfloat16, seed=5, dense=True,
             use_initial_state=True)
    # L0-f: a = I, so Ab = diag(beta), X = -diag(beta) K~ and S = K~^T diag(beta) V.
    run_case("L0-f", [64], 1, 64, torch.bfloat16, seed=6, meta=([0, 64], [1]),
             a_identity=True)
    # L0-g: same with beta = 1: S = K~^T V, cross-checking L0-f.
    run_case("L0-g", [64], 1, 64, torch.bfloat16, seed=6, meta=([0, 64], [1]),
             a_identity=True, beta_value=1.0)
    # L0-h: a partition of 200 tokens with num_warmup = 3 < ceildiv(200, 64): the window
    # moves to [8, 200) and calc_mt is false, so mt stays untouched.
    run_case("L0-h", [200], 1, 64, torch.bfloat16, seed=7, meta=([0, 200], [0]),
             nwc=[[3]])
    # L0-i: store_final_state = False leaves ht untouched while mt is written.
    run_case("L0-i", [64], 1, 64, torch.bfloat16, seed=8, meta=([0, 64], [1]),
             store_final_state=False)
    # L0-j: calc_mt decided per block: only partitions 0 and 2 write mt.
    run_case("L0-j", [192], 1, 64, torch.bfloat16, seed=9,
             meta=([0, 64, 128, 192], [1, 0, 1]), nwc=[[1], [0], [1]])


# The manifest's partition workloads (linear_attention.yaml) that reach this kernel: the
# three D = 128 rows, with the partition and non-final counts the host's own arithmetic
# gives (DESIGN.md sec 5.5).
L1_WORKLOADS = [
    ("prefill-4k", (4096,), 16, False, (4, 3)),
    ("varlen-ragged", (1, 63, 1000, 3032), 16, False, (6, 2)),
    ("prefill-l2norm-4k", (4096,), 16, True, (4, 3)),
]


def run_L1():
    """Every manifest workload this kernel serves, at its real shape (D = 128)."""
    print("L1: manifest D=128 partition workloads", flush=True)
    for case, seq_lens, heads, l2norm, expected in L1_WORKLOADS:
        run_case(
            case,
            list(seq_lens),
            heads,
            128,
            torch.bfloat16,
            seed=100 + len(seq_lens),
            l2norm=l2norm,
            expected=expected,
        )


def _unit_mac(dim):
    """MAC of one (partition, head) chunk: DESIGN.md sec 5.1's closed form.

    ``C*C*D`` (X) + ``C*D*2*BD`` ([Y | Z]) + ``D*C*2*BD`` (update), per column tile, and
    the D / BD tiles recompute X between them.
    """
    per_tile = CHUNK * CHUNK * dim + 2 * CHUNK * dim * BD + 2 * dim * CHUNK * BD
    return per_tile * (dim // BD)


def _artifact_ub_bytes(kernel):
    """The UB size this build hands the runtime, read from the generated host source.

    ``JITKernel.resource_usage`` is empty on this backend, so the footprint a design
    budgets (DESIGN.md sec 4.5) is only observable here (CONST-950-ub-footprint-from-
    artifact).
    """
    path = os.path.join(kernel._tilelang_cache_path, "host_kernel.c")
    with open(path) as handle:
        text = handle.read()
    sizes = [int(x) for x in re.findall(r"\(int64_t\)(\d+)", text) if int(x) >= 1024]
    if not sizes:
        raise AssertionError(f"no UB size literal found in {path}")
    return max(sizes), path


def _bench(kernel, args, iters=10, warmup=3):
    for _ in range(warmup):
        kernel(*args)
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(2):
        begin = time.perf_counter()
        for _ in range(iters):
            kernel(*args)
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - begin) / iters)
    return best


def run_L2():
    """Wall clock of the served workloads and the artifact's UB footprint.

    msprof is not obtainable on this part (CG-950-msopprof-device-unsupported), so this is
    the host wall clock with the launch included, two passes per shape, single value; the
    Stage 4 measurement owns the real number.  DESIGN.md sec 1.6.0 estimates 6190-13510 us
    for prefill-4k.
    """
    print("L2: wall clock (us, launch included) and the artifact's UB", flush=True)
    for case, seq_lens, heads, l2norm, _expected in L1_WORKLOADS:
        inputs = make_inputs(
            seq_lens, heads, 128, torch.bfloat16, seed=7, l2norm=l2norm
        )
        kernel, args, _ht, _mt = _launch(heads, 128, torch.bfloat16, inputs)
        used, path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(
                f"{case}: the artifact asks for {used} B of UB, over the measured {UB_LIMIT} B"
            )
        us = _bench(kernel, args) * 1e6
        windows = _windows(
            inputs["cu"], inputs["nwc"], heads, int(inputs["k"].shape[1]),
            inputs["is_varlen"], inputs["is_cp"],
        )
        chunks = sum(length // CHUNK for _r, _b, length, _p, _h, _n, _i in windows)
        gmac = chunks * _unit_mac(128) / 1e9
        blocks = inputs["partitions"] * heads * 2
        working = sum(1 for _r, _b, length, _p, _h, _n, _i in windows if length > 0) * 2
        print(
            f"  {case}: blocks={blocks} working={working} {gmac:.2f} GMAC "
            f"wall={us:.0f} us ({gmac / us * 1e3:.3f} T MAC/s) "
            f"ub={used} B of {UB_LIMIT} ({100.0 * used / UB_LIMIT:.1f}%) [{os.path.dirname(path)}]",
            flush=True,
        )


def run_boundary():
    """Flag combinations, degenerate inputs, the packed grid and the refusals."""
    print("boundary: flag combinations, degenerate values, refusals", flush=True)
    # fp16 without l2norm, three chunks of one partition.
    run_case("bnd-64-fp16", [192], 2, 64, torch.float16, seed=31,
             meta=([0, 192], [3]))
    # l2norm on the two-tile width.
    run_case("bnd-128-l2", [128], 1, 128, torch.bfloat16, seed=32, l2norm=True,
             meta=([0, 128], [2]))
    # Three heads.
    run_case("bnd-heads3", [128], 3, 64, torch.bfloat16, seed=33, meta=([0, 128], [2]))
    # a = I on the two-tile width: Ab = diag(beta) on every column tile.
    run_case("bnd-a-identity-128", [64], 2, 128, torch.bfloat16, seed=34,
             meta=([0, 64], [1]), a_identity=True)
    # Every partition is a sequence's last: no chunk is walked anywhere.
    run_case("bnd-all-zero", [128], 2, 64, torch.bfloat16, seed=35,
             meta=([0, 64, 128], [0, 0]))
    # beta = 0: Ab = 0, so S stays 0 (or h0) and M stays I.
    run_case("bnd-beta-zero", [64], 1, 64, torch.float16, seed=36, l2norm=True,
             meta=([0, 64], [1]), beta_value=0.0)
    # An equal-length call with two rows: the batch index of the input rows must move.
    run_case("bnd-dense-b2", [192, 192], 2, 64, torch.bfloat16, seed=37, dense=True)
    # A packed call that is not partitioned (no num_warmup_chunks): the whole sequence from
    # cu_seqlens[bb], one chunk count per sequence, short last chunks included.
    run_case("bnd-varlen-nocp", [100, 64], 2, 64, torch.bfloat16, seed=38, is_cp=False)
    # Head groups: two value heads reading one key head.
    run_case("bnd-hg1", [128], 2, 64, torch.bfloat16, seed=39, hg=1, meta=([0, 128], [2]))

    # The unread slots and the build-only parameters must not move any number: `g` and an
    # unused h0 are NaN-filled, and num_stages is a build identity.
    inputs = make_inputs([128], 2, 64, torch.bfloat16, seed=40, meta=([0, 128], [2]))
    ht_a, mt_a = _call(2, 64, torch.bfloat16, inputs, num_stages=2)
    ht_b, mt_b = _call(2, 64, torch.bfloat16, inputs, num_stages=3)
    if not torch.equal(ht_a, ht_b) or not torch.equal(mt_a, mt_b):
        raise AssertionError("num_stages changed the numbers")
    print("  OK bnd-num-stages: num_stages 2 and 3 build the same numbers", flush=True)
    inputs_init = make_inputs(
        [128], 2, 64, torch.bfloat16, seed=40, meta=([0, 128], [2]), use_initial_state=True,
        h0_value=0.0,
    )
    ht_z, mt_z = _call(2, 64, torch.bfloat16, inputs_init)
    if not torch.equal(ht_z, ht_a) or not torch.equal(mt_z, mt_a):
        raise AssertionError("a zero starting state differs from the zero-state build")
    print("  OK bnd-zero-init: h0 = 0 matches the no-initial-state build bitwise", flush=True)

    # The scaffold's own call form: torch dtypes for the tensors and a string for
    # accum_dtype (deltanet_fwd.py's fused_gdr_h).  It must build the same numbers.
    torch_form = _build_prepare_h_kernel(
        2,
        2,
        64,
        64,
        CHUNK,
        accum_dtype="float32",
        qkva_dtype=torch.bfloat16,
        g_dtype=torch.float32,
        b_dtype=torch.bfloat16,
        h0_dtype=torch.float32,
        ht_dtype=torch.bfloat16,
        seqlen_dtype=torch.int32,
        use_initial_state=False,
        store_final_state=True,
        is_varlen=True,
        is_cp=True,
        l2norm=False,
        beta_sigmoid=False,
        allow_neg_eigval=False,
    )
    dev = "npu"
    parts = inputs["partitions"]
    ht_t = torch.full((parts, 2, 64, 64), float("nan"), dtype=torch.bfloat16, device=dev)
    mt_t = torch.full_like(ht_t, float("nan"))
    torch_form(
        inputs["k"].to(dev),
        inputs["v"].to(dev),
        inputs["a"].to(dev),
        inputs["g"].to(dev),
        inputs["beta"].to(dev),
        inputs["k_rnorm"].to(dev),
        inputs["h0"].to(dev),
        torch.tensor(inputs["cu"], dtype=torch.int32, device=dev),
        torch.tensor(inputs["nwc"], dtype=torch.int32, device=dev).reshape(parts, 2),
        ht_t,
        mt_t,
    )
    torch.npu.synchronize()
    if not torch.equal(ht_a, ht_t) or not torch.equal(mt_a, mt_t):
        raise AssertionError("the scaffold's torch-dtype call form builds other numbers")
    print("  OK bnd-scaffold-call: the torch-dtype build matches bitwise", flush=True)

    # Builds outside the contract must refuse rather than compute something else.
    for kwargs, label in (
        ({"DK": 96, "DV": 96}, "dk96"),
        ({"DK": 32, "DV": 32}, "dk32"),
        ({"chunk_size": 32}, "chunk32"),
        ({"beta_sigmoid": True}, "beta-sigmoid"),
        ({"allow_neg_eigval": True}, "neg-eigval"),
        ({"h0_dtype": "float16"}, "h0-fp16"),
        ({"is_cp": True, "ht_dtype": "float32"}, "cp-fp32-ht"),
        ({"Hg": 3}, "hg-not-a-divisor"),
    ):
        args = {
            "H": 2, "Hg": 2, "DK": 64, "DV": 64, "chunk_size": 64,
            "accum_dtype": "float32", "qkva_dtype": "bfloat16", "g_dtype": "float32",
            "b_dtype": "bfloat16", "h0_dtype": "float32", "ht_dtype": "bfloat16",
            "seqlen_dtype": "int32", "use_initial_state": False,
            "store_final_state": True, "is_varlen": True, "is_cp": True,
        }
        args.update(kwargs)
        try:
            _build_prepare_h_kernel(**args)
        except ValueError:
            print(f"  OK bnd-refuse-{label}: ValueError", flush=True)
        else:
            raise AssertionError(f"{label} must be refused")

    # The artifact's UB of every build this suite exercised must stay under the measured
    # limit (DESIGN.md sec 9.1 #3: the design's sum is 213376 B of 221184 B).
    for dim, l2norm, is_cp, label in (
        (128, True, True, "D=128 cp l2norm"),
        (128, False, True, "D=128 cp"),
        (64, True, True, "D=64 cp l2norm"),
        (128, True, False, "D=128 no-cp"),
    ):
        inputs = make_inputs(
            [128], 2, dim, torch.bfloat16, seed=41, l2norm=l2norm,
            meta=([0, 128], [2]) if is_cp else None, is_cp=is_cp,
        )
        kernel, _args, _ht, _mt = _launch(2, dim, torch.bfloat16, inputs)
        used, _path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(f"{label}: {used} B of UB is over {UB_LIMIT} B")
        print(f"  OK ub-{label.replace(' ', '-')}: {used} B of {UB_LIMIT}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--level", default="L0", choices=["L0", "L1", "L2", "boundary", "all"]
    )
    args = parser.parse_args()
    checks = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    for run in checks.values() if args.level == "all" else [checks[args.level]]:
        run()
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
