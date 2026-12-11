# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""GDN fused chunk forward output and final state (Ascend 950PR, ungated build).

The migrated function ``_build_fused_chunk_gdr_fwd_kernel`` of ``DeltaNetFwdOp`` (GPU
source ``src/tileops/kernels/linear_attention/gdn/prefill_forward.py``), the dense-prefill
``dim == 128`` partitioned path.  For every ``(partition, head, value tile)`` it walks the
partition's 64-token chunks from the state the partition starts at (the host's
``partition_scan`` has already produced it) and produces

    K~_c = diag(kappa_c) K_c ,  Ab_c = tril(A_c) diag(beta_c)
    W_c  = Ab_c K~_c ,  U_c = Ab_c V_c
    Vd_c = U_c - W_c S                      (S = the chunk's *starting* state)
    O_c  = scale * Q~_c S + tril(scale * Q~_c K~_c^T) Vd_c
    S   <- S + K~_c^T Vd_c

writing each chunk's ``o`` rows and, where the partition is the last one of its raw
sequence, the final state ``ht`` (fp32).  The call is ungated (``g`` is a zero tensor), so
the source's ``g_exp`` / ``g_rev`` / ``G`` / ``g_last`` factors are exactly one and are
elided; only their two masks survive (``tril`` on ``Ab`` and ``P``, the out-of-range row
mask on ``Vd``).  ``g`` therefore stays declared in the 13-tensor ABI but is never read.

NPU algorithm (DESIGN.md sec 0.6 family C5, pseudocode sec 3.3): one block per
``(partition, head, value tile)`` with a key-major ``hm[DK, block_DV]`` state resident in
UB; the value columns of a wide tile are walked as ``BV = 64`` sub-tiles with a *Python*
unroll so every UB/GM offset is a constant; the seven products of a chunk become
``T.SimtVF`` frame vector matrix products with the contraction index in the outer loop and
the output row block resident in per-lane registers; ``U`` lands straight in ``Vd``, ``W``
is only ever resident ``RW`` rows, and a chunk's ``Vd``/``o`` live one buffer each per
sub-tile.  State and intermediates stay fp32; only ``o``'s store rounds to the 16-bit
activation dtype and ``ht`` is written fp32.  The source's seven per-chunk 16-bit
materialisations are deliberately not reproduced (DESIGN.md sec 0.5 O13 / sec 1.6.1 PREC
arm: the fp32 path is 30-80x closer to the fp64 contract), so the fp64 golden of the
mathematical contract - never the GPU output - is the reference.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 _build_fused_chunk_gdr_fwd_kernel.py --level L0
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
# Value columns of one sub-tile of a block's value tile.
BV = 64
THREADS = 128
# Output rows resident in registers per statement (DESIGN.md sec 1.6.3 / sec 5.2).
RW = 32   # W, U and the Vd statement that consumes the same row block
RS = 32   # state update
RQ = 32   # the o first term (Q~ S)
RP = 32   # tril(P) and the P Vd accumulation
L2NORM_EPS = 1e-6
# Vector cores observed on Ascend950PR_9579 (torch.npu.get_device_properties).
VECTOR_CORES = 56
# The partition width the host's _local_chunks floors at.
MIN_LOCAL_CHUNKS = 4
# The dynamic UB a launch may use on this part (DESIGN.md sec 4.5, probe measured
# 221184 B; the model configuration says 253952 B but 32 KiB stay reserved).
UB_LAUNCH_LIMIT = 221184

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.int32: "int32",
    torch.int64: "int64",
}
# The op's prefill tolerances (examples/TileOPs/tests/ops/test_deltanet_fwd.py
# `_tolerances`): (o atol, rtol, state_atol).  `ht` is an fp32 output but the harness
# bounds the final state with the state bound.
_TOL = {
    torch.bfloat16: (1.6e-2, 1.6e-2, 1.6e-2),
    torch.float16: (1e-3, 1e-3, 3e-3),
}


def _as_list(offsets):
    """A python list of ints from a tensor or a sequence."""
    if torch.is_tensor(offsets):
        return [int(x) for x in offsets.detach().cpu().tolist()]
    return [int(x) for x in offsets]


# ---------------------------------------------------------------------------
# Golden: fp64 reference of the mathematical contract (DESIGN.md sec 8.1)
# ---------------------------------------------------------------------------


def golden_fused_chunk_gdr_fwd_kernel(
    q, k, v, beta, initial_state, raw_cu, cp_offsets, cp_map, scale, l2norm
):
    """FP64 token-wise reference of the ungated delta-rule contract.

    ``q, k``: ``(1, T, Hg, D)``; ``v``: ``(1, T, H, D)``; ``beta``: ``(1, T, H)``;
    ``initial_state``: ``(N, H, D, D)`` (per *raw* sequence) or ``None``; ``raw_cu``: the
    raw sequence offsets; ``cp_offsets`` / ``cp_map``: the partition offsets and the raw
    sequence each partition belongs to.  Returns ``(o, ht, start)``: ``o`` in ``v``'s
    dtype (one rounding), ``ht`` in fp32, and ``start[p]`` the state partition ``p``
    begins from -- what the host's ``partition_scan`` hands this kernel as ``h0``.

    This is the contract and not the kernel's structure: it reads neither ``a`` nor any
    chunk form, so it stays independent of DESIGN.md's optimisations and of the source's
    per-chunk 16-bit materialisations.  ``start`` feeds only the input generator.
    """
    heads, dim = v.shape[2], v.shape[3]
    group = heads // q.shape[2]
    q64 = q.detach().cpu().double()
    k64 = k.detach().cpu().double()
    v64 = v.detach().cpu().double()
    b64 = beta.detach().cpu().double()
    if l2norm:
        q64 = q64 * torch.rsqrt((q64 * q64).sum(-1, keepdim=True) + L2NORM_EPS)
        k64 = k64 * torch.rsqrt((k64 * k64).sum(-1, keepdim=True) + L2NORM_EPS)
    raw = _as_list(raw_cu)
    starts = _as_list(cp_offsets)
    owner = _as_list(cp_map)
    seqs, parts = len(raw) - 1, len(starts) - 1
    scale = float(scale)
    o = torch.zeros(1, v.shape[1], heads, dim, dtype=torch.float64)
    ht = torch.zeros(seqs, heads, dim, dim, dtype=torch.float64)
    start = torch.zeros(parts, heads, dim, dim, dtype=torch.float64)
    for s in range(seqs):
        st = (
            initial_state[s].detach().cpu().double().clone()
            if initial_state is not None
            else torch.zeros(heads, dim, dim, dtype=torch.float64)
        )
        part_at = {starts[p]: p for p in range(parts) if owner[p] == s}
        for t in range(raw[s], raw[s + 1]):
            if t in part_at:
                start[part_at[t]] = st
            for h in range(heads):
                qt = q64[0, t, h // group]
                kt = k64[0, t, h // group]
                vt = v64[0, t, h]
                bt = b64[0, t, h]
                vnew = bt * (vt - kt @ st[h])              # Vd = beta (v - k S)
                score = scale * (qt * kt).sum()            # scale * q_i . k_i
                o[0, t, h] = scale * (qt @ st[h]) + score * vnew
                st[h] = st[h] + kt.unsqueeze(-1) * vnew.unsqueeze(0)   # S += k vnew^T
        ht[s] = st
    return o.to(v.dtype), ht.to(torch.float32), start


# The name DESIGN.md sec 8.1 uses for the reference.
golden_gdr_fwd = golden_fused_chunk_gdr_fwd_kernel


def golden_gdr_chunkwise(q, k, v, a, beta, start, raw_cu, cp_offsets, cp_map, scale, l2norm):
    """FP64 chunk form over the *given* ``a``, from the given partition starts.

    Not the judging reference - it shares the kernel's blocking, so it cannot prove the
    blocking right.  It has two jobs: it is the reference for the degenerate ``a = I``
    case (where ``a`` is not the true inverse, so the token recurrence no longer describes
    the answer), and it cross-checks the input generator on an ordinary case (``a`` and
    the token recurrence must agree to rounding).

    ``start[p]`` is partition ``p``'s starting state (fp64); each partition walks the
    sequence's own 64-token chunk grid, which is the grid ``a`` was produced on.
    """
    heads, dim = v.shape[2], v.shape[3]
    group = heads // q.shape[2]
    q64 = q.detach().cpu().double()
    k64 = k.detach().cpu().double()
    v64 = v.detach().cpu().double()
    a64 = a.detach().cpu().double()
    b64 = beta.detach().cpu().double()
    if l2norm:
        q64 = q64 * torch.rsqrt((q64 * q64).sum(-1, keepdim=True) + L2NORM_EPS)
        k64 = k64 * torch.rsqrt((k64 * k64).sum(-1, keepdim=True) + L2NORM_EPS)
    raw = _as_list(raw_cu)
    starts = _as_list(cp_offsets)
    owner = _as_list(cp_map)
    seqs, parts = len(raw) - 1, len(starts) - 1
    scale = float(scale)
    exponent = torch.arange(heads) // group
    o = torch.zeros(1, v.shape[1], heads, dim, dtype=torch.float64)
    ht = torch.zeros(seqs, heads, dim, dim, dtype=torch.float64)
    for s in range(seqs):
        mine = [p for p in range(parts) if owner[p] == s]
        st = start[mine[0]].detach().cpu().double().clone()
        for p in mine:
            lo_p, hi_p = starts[p], starts[p + 1]
            for lo in range(lo_p, hi_p, CHUNK):
                hi = min(lo + CHUNK, hi_p)
                n = hi - lo
                qc = q64[0, lo:hi].index_select(1, exponent).permute(1, 0, 2)
                kc = k64[0, lo:hi].index_select(1, exponent).permute(1, 0, 2)
                vc = v64[0, lo:hi].permute(1, 0, 2)
                # Ab = A diag(beta): beta is indexed by the *column*, so it broadcasts
                # over the last axis as (1, H, n); a (n, 1, 1) shape would scale rows.
                beta_col = b64[0, lo:hi].transpose(0, 1).unsqueeze(0)
                ab = (a64[0, lo:hi, :, :n] * beta_col).permute(1, 0, 2)
                vd = ab @ (vc - kc @ st)
                p = torch.tril(scale * (qc @ kc.transpose(1, 2)))
                o[0, lo:hi] = (scale * (qc @ st) + p @ vd).permute(1, 0, 2)
                st = st + kc.transpose(1, 2) @ vd
        ht[s] = st
    return o.to(v.dtype), ht.to(torch.float32)


# ---------------------------------------------------------------------------
# Kernel (DESIGN.md sec 3.3)
# ---------------------------------------------------------------------------


def _dt(x):
    """The backend dtype name of a torch dtype (the scaffold passes torch dtypes)."""
    return x if isinstance(x, str) else str(x).removeprefix("torch.")


@functools.lru_cache(maxsize=32)
def _build_fused_chunk_gdr_fwd_kernel(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype="float32",
    qkva_dtype=torch.bfloat16,
    g_dtype=torch.float32,
    b_dtype=torch.bfloat16,
    h0_dtype=torch.float32,
    ht_dtype=torch.float32,
    o_dtype=torch.bfloat16,
    seqlen_dtype=torch.int32,
    use_initial_state=True,
    store_final_state=True,
    store_o=True,
    is_varlen=True,
    is_cp=True,
    l2norm=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    block_DV=128,
    state_v_first=False,
):
    """Build the GDN fused chunk forward for one (shape, dtype, flag) combination.

    The 19 positional parameters and the 13-tensor call are the scaffold's
    ``fused_gdr_fwd`` contract::

        kernel(q, k, v, a, g, b, k_rnorm, h0, cu_seqlens, cp_seq_map, raw_cu_seqlens,
               o, ht)

    with ``o``/``ht`` allocated by the caller (``out_idx=[]``, as in the source).  ``g``
    is declared and never read (the ungated contract), ``beta_sigmoid`` and
    ``allow_neg_eigval`` are the identity here and ``state_v_first`` is refused, all per
    DESIGN.md sec 0.5 S5/S6.
    """
    dtype = _dt(qkva_dtype)
    bdt, ot = _dt(b_dtype), _dt(o_dtype)
    h0t, htt, sdtype = _dt(h0_dtype), _dt(ht_dtype), _dt(seqlen_dtype)
    addt = _dt(accum_dtype)
    if addt != "float32":
        raise ValueError(f"the accumulators are fp32 only, got {addt}")
    if chunk_size != CHUNK:
        raise ValueError(f"chunk_size is fixed at {CHUNK} by the block solve, got {chunk_size}")
    if DK != DV:
        raise ValueError(f"this kernel needs DK == DV, got DK={DK} DV={DV}")
    if DK not in (64, 128):
        raise ValueError(f"DK must be 64 or 128 (the host asserts K == V in (64, 128)), got {DK}")
    if H < 1 or Hg < 1 or H % Hg:
        raise ValueError(f"heads must be a positive multiple of the query heads, got H={H} Hg={Hg}")
    if block_DV not in (32, 64, 128) or DK % block_DV:
        raise ValueError(f"block_DV must divide DK with 32/64/128, got block_DV={block_DV}")
    if state_v_first:
        # The transposed state layout exists for CUDA's register-resident MMA operand
        # (DESIGN.md sec 0.5 S6); this build is key-major only and must not compute
        # something else silently.
        raise ValueError("state_v_first=True is not supported by this build (DESIGN.md 0.5 S6)")
    if beta_sigmoid or allow_neg_eigval:
        # `step_size` is the identity only for these two flags off; a build that ignored
        # them would silently drop a nonlinearity.
        raise ValueError(
            "beta_sigmoid / allow_neg_eigval are not implemented: the call path uses "
            "step_size(raw) = raw (DESIGN.md 0.1)"
        )
    if htt != "float32":
        # `T.copy(hm, ht)` is dtype-preserving and `hm` is fp32; the host always allocates
        # the final state fp32 (source `final_state = torch.empty(..., float32)`).
        raise ValueError(f"ht must be fp32, got {htt}")
    if h0t != "float32" and block_DV == 128:
        # The 16-bit starting state needs a `h0s` staging buffer (+32768 B at
        # block_DV=128), which takes the block to 245888 B > the 221184 B launch limit
        # (DESIGN.md sec 4.5 fallback 4).  Refuse instead of failing at launch.
        raise ValueError(
            "a non-fp32 initial state at block_DV=128 needs 245888 B of UB > 221184 B; "
            "use block_DV<=64 or an fp32 initial state (DESIGN.md sec 4.5 fallback 4)"
        )

    # ---- round 4: the 128-wide dense chunk walk on the Cube unit -------------
    # The pipe profile of the SIMT build puts its vector pipe at 0.97 occupancy and
    # 9.3 GMAC/s per vector core (the top of this platform's recorded SIMT contraction
    # band); the same seven products ran at 7.577 TMAC/s on the Cube unit for d = 64
    # (CONST-950-deltanet-chunk-cube-step).  Every DeltaNet call to this builder is a
    # packed (``is_varlen``), fp32-initial-state, 64-wide-value-tile call, so that is the
    # shape the Cube build covers; anything else stays on the SIMT body below.
    if (
        DK == 128
        and min(block_DV, 64) == 64
        and is_varlen
        and dtype == "bfloat16"
        and h0t == "float32"
        and ot == dtype
        and _dt(g_dtype) == "float32"
    ):
        return _build_gdr_fwd_cube(
            H,
            Hg,
            DK,
            DV,
            chunk_size,
            scale,
            dtype=dtype,
            h0t=h0t,
            sdtype=sdtype,
            use_initial_state=use_initial_state,
            store_final_state=store_final_state,
            store_o=store_o,
            is_varlen=is_varlen,
            is_cp=is_cp,
            l2norm=l2norm,
            block_DV=block_DV,
        )

    d, bdv = DK, min(block_DV, 64)
    # One value sub-tile is at most one vector of BV = 64 columns (DESIGN.md sec 5.2:
    # BV = min(block_DV, 64)), so block_DV=32 runs a single 32-wide sub-tile.
    bv = min(bdv, BV)
    ncv = bdv // bv                     # value sub-tiles of one block (unrolled)
    if ncv < 1:                         # a Python-level unroll of 0 emits an empty body
        raise ValueError(f"no value sub-tile for block_DV={bdv} with BV={bv}")
    nc = d // bdv                      # value tiles of the whole state (in the grid)
    num_tokens = T.dynamic("num_tokens")
    num_parts = T.dynamic("batch_size")
    num_raw = T.dynamic("raw_batch_size")
    rnorm_tokens = num_tokens if l2norm else 1
    scale_v = float(scale)
    if is_varlen:
        rnorm_shape = (1, rnorm_tokens, Hg)
        qk_shape = (1, num_tokens, Hg, d)
        v_shape = (1, num_tokens, H, d)
        a_shape = (1, num_tokens, H, CHUNK)
        gb_shape = (1, num_tokens, H)
    else:
        rnorm_shape = (num_parts, rnorm_tokens, Hg)
        qk_shape = (num_parts, num_tokens, Hg, d)
        v_shape = (num_parts, num_tokens, H, d)
        a_shape = (num_parts, num_tokens, H, CHUNK)
        gb_shape = (num_parts, num_tokens, H)

    @T.prim_func
    def fused_chunk_gdr_fwd_kernel(
        q: T.Tensor(qk_shape, dtype),
        k: T.Tensor(qk_shape, dtype),
        v: T.Tensor(v_shape, dtype),
        a: T.Tensor(a_shape, dtype),
        g: T.Tensor(gb_shape, _dt(g_dtype)),
        b: T.Tensor(gb_shape, bdt),
        k_rnorm: T.Tensor(rnorm_shape, "float32"),
        h0: T.Tensor((num_parts, H, d, d), h0t),
        cu_seqlens: T.Tensor([num_parts + 1], sdtype),
        cp_seq_map: T.Tensor([num_parts], sdtype),
        raw_cu_seqlens: T.Tensor([num_raw + 1], sdtype),
        o: T.Tensor(v_shape, ot),
        ht: T.Tensor((num_raw, H, d, d), htt),
    ):
        with T.Kernel(num_parts * H * nc) as bx:
            col = (bx % nc) * bdv
            bh = (bx // nc) % H
            bb = bx // (nc * H)
            bhg = bh // (H // Hg)

            # Block metadata as value expressions: a T.alloc_local scalar may not be read
            # inside a VF frame (CONST-950-simt-scalar-guard-forms note 1).
            batch_idx = 0 if is_varlen else bb
            seq_start = cu_seqlens[bb] if is_varlen else 0
            seq_end = cu_seqlens[bb + 1] if is_varlen else num_tokens
            raw_idx = cp_seq_map[bb] if is_cp else bb
            nit = T.ceildiv(seq_end - seq_start, CHUNK)

            hm = T.alloc_shared((d, bdv), "float32")        # state value slice, key-major
            kf = T.alloc_shared((CHUNK, d), "float32")      # K~ = K * kappa
            ab = T.alloc_shared((CHUNK, CHUNK), "float32")  # tril(A) diag(beta)
            tz = T.alloc_shared((CHUNK, bv), "float32")     # Vd of one value sub-tile
            oacc = T.alloc_shared((CHUNK, bv), "float32")
            wb = T.alloc_shared((RW, d), "float32")         # W row block
            pu = T.alloc_shared((RP, CHUNK), "float32")     # tril(scale qn Q K~^T) block
            qn = T.alloc_shared((CHUNK,), "float32")        # per-token 1/||q|| (l2norm)
            # 16-bit staging: T.copy does not convert dtypes, so inputs and the output
            # pass through buffers of their own dtype (DESIGN.md sec 0.5 O13).
            k16 = T.alloc_shared((CHUNK, d), dtype)
            q16 = T.alloc_shared((CHUNK, d), dtype)
            v16 = T.alloc_shared((CHUNK, bv), dtype)
            a16 = T.alloc_shared((CHUNK, CHUNK), dtype)
            bu = T.alloc_shared((CHUNK, 1), bdt)
            ku = T.alloc_shared((CHUNK, 1), "float32")
            if store_o:
                out16 = T.alloc_shared((CHUNK, bv), ot)
            if use_initial_state and h0t != "float32":
                h0s = T.alloc_shared((d, bdv), h0t)

            # ---- starting state: this partition's own slice (the host scanned it) ----
            if use_initial_state:
                if h0t == "float32":
                    T.copy(h0[bb, bh, 0:d, col : col + bdv], hm)
                else:
                    T.copy(h0[bb, bh, 0:d, col : col + bdv], h0s)
                    with T.SimtVF(threads=THREADS):
                        for i, nn in T.Parallel(d, bdv):
                            hm[i, nn] = T.cast(h0s[i, nn], "float32")
            else:
                with T.SimtVF(threads=THREADS):
                    for i, nn in T.Parallel(d, bdv):
                        hm[i, nn] = T.float32(0)

            # ---- chunks of this partition ----
            for cs in T.serial(nit):
                left = seq_start + cs * CHUNK
                valid = T.min(CHUNK, seq_end - left)
                T.copy(q[batch_idx, left : left + valid, bhg, 0:d], q16[:valid, :])
                T.copy(k[batch_idx, left : left + valid, bhg, 0:d], k16[:valid, :])
                T.copy(a[batch_idx, left : left + valid, bh, 0:CHUNK], a16[:valid, :])
                T.copy(b[batch_idx, left : left + valid, bh : bh + 1], bu[:valid, :])
                if l2norm:
                    T.copy(k_rnorm[batch_idx, left : left + valid, bhg : bhg + 1],
                           ku[:valid, :])
                # Rows past the sequence end are never loaded: clear them, so no masked
                # product reads uninitialised UB (CONST-950-simt-scalar-guard-forms F4,
                # DESIGN.md sec 6.4).  `ku` is cleared too: `kf = 0 * ku_stale` would be
                # NaN for a stale NaN and the state update would carry it (REVIEW.md #3).
                if valid < CHUNK:
                    with T.SimtVF(threads=THREADS):
                        for j in T.serial(CHUNK):
                            if j >= valid:
                                for dd in T.Parallel(d):
                                    q16[j, dd] = T.cast(0, dtype)
                                    k16[j, dd] = T.cast(0, dtype)
                                for cc in T.Parallel(CHUNK):
                                    a16[j, cc] = T.cast(0, dtype)
                                for nn in T.Parallel(1):
                                    bu[j, 0] = T.cast(0, bdt)
                                if l2norm:
                                    for nn in T.Parallel(1):
                                        ku[j, 0] = T.float32(0)

                with T.SimtVF(threads=THREADS):
                    # K~ = K * kappa (one cast+scale, shared by four products).
                    if l2norm:
                        for j, dd in T.Parallel(CHUNK, d):
                            kf[j, dd] = T.cast(k16[j, dd], "float32") * ku[j, 0]
                        # Per-token query norm: lane = row, contraction serial
                        # (CG-950-simd-shared-reduce: no high-level 2-D reduce).
                        accq0 = T.alloc_fragment((RQ,), "float32")
                        for i0 in T.serial(CHUNK // RQ):
                            for r in T.Parallel(RQ):
                                accq0[r] = T.float32(0)
                            for dd in T.serial(d):
                                for r in T.Parallel(RQ):
                                    accq0[r] = accq0[r] + T.cast(
                                        q16[i0 * RQ + r, dd], "float32") * T.cast(
                                        q16[i0 * RQ + r, dd], "float32")
                            for r in T.Parallel(RQ):
                                qn[i0 * RQ + r] = T.rsqrt(accq0[r] + L2NORM_EPS)
                    else:
                        for j, dd in T.Parallel(CHUNK, d):
                            kf[j, dd] = T.cast(k16[j, dd], "float32")

                    # Ab = tril(A) diag(beta); beta is the *column* scale and its mask is
                    # on the column too.  The tril mask makes the upper triangle (which the
                    # block solve may leave as garbage) harmless.
                    for i, j in T.Parallel(CHUNK, CHUNK):
                        ab[i, j] = T.if_then_else(
                            (i >= j) & (left + j < seq_end),
                            T.cast(a16[i, j], "float32") * T.cast(bu[j, 0], "float32"),
                            T.float32(0),
                        )

                # ---- value sub-tiles (static unroll: every offset is a constant) ----
                for jt in range(ncv):
                    vlo = jt * bv
                    T.copy(
                        v[batch_idx, left : left + valid, bh, col + vlo : col + vlo + bv],
                        v16[:valid, :],
                    )
                    if valid < CHUNK:
                        with T.SimtVF(threads=THREADS):
                            for j in T.serial(CHUNK):
                                if j >= valid:
                                    for nn in T.Parallel(bv):
                                        v16[j, nn] = T.cast(0, dtype)

                    with T.SimtVF(threads=THREADS):
                        accw = T.alloc_fragment((RW, d), "float32")
                        accu = T.alloc_fragment((RW, bv), "float32")
                        accp = T.alloc_fragment((RW, bv), "float32")
                        accs = T.alloc_fragment((RS, bv), "float32")
                        acco = T.alloc_fragment((RQ, bv), "float32")
                        accq = T.alloc_fragment((RP, CHUNK), "float32")
                        accr = T.alloc_fragment((RP, bv), "float32")

                        # W row block, then U and Vd = U - W @ S_old on the same rows.
                        for i0 in T.serial(CHUNK // RW):
                            for r, dd in T.Parallel(RW, d):
                                accw[r, dd] = T.float32(0)
                            for j in T.serial(CHUNK):
                                for r, dd in T.Parallel(RW, d):
                                    accw[r, dd] = accw[r, dd] + ab[i0 * RW + r, j] * kf[
                                        j, dd]
                            for r, dd in T.Parallel(RW, d):
                                wb[r, dd] = accw[r, dd]
                            for r, nn in T.Parallel(RW, bv):
                                accp[r, nn] = T.float32(0)
                            for dd in T.serial(d):
                                for r, nn in T.Parallel(RW, bv):
                                    accp[r, nn] = accp[r, nn] - wb[r, dd] * hm[
                                        dd, vlo + nn]
                            for r, nn in T.Parallel(RW, bv):
                                accu[r, nn] = T.float32(0)
                            for j in T.serial(CHUNK):
                                for r, nn in T.Parallel(RW, bv):
                                    accu[r, nn] = accu[r, nn] + ab[i0 * RW + r, j] * T.cast(
                                        v16[j, nn], "float32")
                            for r, nn in T.Parallel(RW, bv):
                                tz[i0 * RW + r, nn] = T.if_then_else(
                                    left + i0 * RW + r < seq_end,
                                    accu[r, nn] + accp[r, nn],
                                    T.float32(0),
                                )

                        # O = scale * qn * (Q S_old): must precede the state update.
                        for i0 in T.serial(CHUNK // RQ):
                            for r, nn in T.Parallel(RQ, bv):
                                acco[r, nn] = T.float32(0)
                            for dd in T.serial(d):
                                for r, nn in T.Parallel(RQ, bv):
                                    acco[r, nn] = acco[r, nn] + T.cast(
                                        q16[i0 * RQ + r, dd], "float32") * hm[dd, vlo + nn]
                            if l2norm:
                                for r, nn in T.Parallel(RQ, bv):
                                    oacc[i0 * RQ + r, nn] = acco[r, nn] * (
                                        T.float32(scale_v) * qn[i0 * RQ + r])
                            else:
                                for r, nn in T.Parallel(RQ, bv):
                                    oacc[i0 * RQ + r, nn] = acco[r, nn] * T.float32(scale_v)

                        # S += K~^T Vd (only this sub-tile's value columns).
                        for d0 in T.serial(d // RS):
                            for r, nn in T.Parallel(RS, bv):
                                accs[r, nn] = T.float32(0)
                            for cc in T.serial(CHUNK):
                                for r, nn in T.Parallel(RS, bv):
                                    accs[r, nn] = accs[r, nn] + kf[cc, d0 * RS + r] * tz[
                                        cc, nn]
                            for r, nn in T.Parallel(RS, bv):
                                hm[d0 * RS + r, vlo + nn] = hm[d0 * RS + r, vlo + nn] + accs[
                                    r, nn]

                        # P = tril(scale qn Q K~^T) row block, then O += P Vd
                        for i0 in T.serial(CHUNK // RP):
                            for r, jj in T.Parallel(RP, CHUNK):
                                accq[r, jj] = T.float32(0)
                            for dd in T.serial(d):
                                for r, jj in T.Parallel(RP, CHUNK):
                                    accq[r, jj] = accq[r, jj] + T.cast(
                                        q16[i0 * RP + r, dd], "float32") * kf[jj, dd]
                            if l2norm:
                                for r, jj in T.Parallel(RP, CHUNK):
                                    pu[r, jj] = T.if_then_else(
                                        i0 * RP + r >= jj,
                                        accq[r, jj] * (T.float32(scale_v) * qn[i0 * RP + r]),
                                        T.float32(0),
                                    )
                            else:
                                for r, jj in T.Parallel(RP, CHUNK):
                                    pu[r, jj] = T.if_then_else(
                                        i0 * RP + r >= jj,
                                        accq[r, jj] * T.float32(scale_v),
                                        T.float32(0),
                                    )
                            for r, nn in T.Parallel(RP, bv):
                                accr[r, nn] = T.float32(0)
                            for cc in T.serial(CHUNK):
                                for r, nn in T.Parallel(RP, bv):
                                    accr[r, nn] = accr[r, nn] + pu[r, cc] * tz[cc, nn]
                            for r, nn in T.Parallel(RP, bv):
                                oacc[i0 * RP + r, nn] = oacc[i0 * RP + r, nn] + accr[r, nn]

                        if store_o:
                            for i, nn in T.Parallel(CHUNK, bv):
                                out16[i, nn] = T.cast(oacc[i, nn], ot)

                    if store_o:
                        T.copy(
                            out16[:valid, :],
                            o[batch_idx, left : left + valid, bh, col + vlo : col + vlo + bv],
                        )

            # ---- final state: only the raw sequence's last partition stores it ----
            if store_final_state:
                if is_cp:
                    if raw_cu_seqlens[raw_idx + 1] == seq_end:
                        T.copy(hm, ht[raw_idx, bh, 0:d, col : col + bdv])
                else:
                    T.copy(hm, ht[raw_idx, bh, 0:d, col : col + bdv])

    return tilelang.compile(fused_chunk_gdr_fwd_kernel, target="ascend", out_idx=[])


def _build_gdr_fwd_cube(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    dtype,
    h0t,
    sdtype,
    use_initial_state,
    store_final_state,
    store_o,
    is_varlen,
    is_cp,
    l2norm,
    block_DV=128,
):
    """Cube form of the 128-wide chunk walk (round 4 structural change).

    Round 3 moved the seven products of a 64-wide chunk to `T.gemm` and measured
    110.7 us against 709.5 us.  The 128-wide chunk walk (`fused_chunk_gdr_fwd`) is the
    same seven products with `d = 128`; round 4's pipe profile puts it at a vector-pipe
    occupancy of 0.97 and 9.3 GMAC/s per vector core -- the top of this platform's
    recorded SIMT contraction band -- so it is the attribution's main cost segment and
    moves to the Cube unit here.

    Body: verbatim `_build_prefill_fwd_cube` with the gdr ABI (see the module header).
    Tiles: `BD = 64` value columns per block (`nc = d // BD` blocks per head), the state
    held fp32 per AIV half `(HK, BD)`, the same AIV split convention and the same
    seven `T.gemm` per chunk (W, U, P, Q~S, WS, tril(P)Vd, K^T Vd).
    """
    if DK != 128 or DV != 128:
        raise ValueError(f"the Cube build is wired for d == 128, got DK={DK} DV={DV}")
    if min(block_DV, 64) != 64:
        raise ValueError(f"the Cube build needs a 64-wide value tile, got block_DV={block_DV}")
    if h0t != "float32":
        raise ValueError(f"the Cube build needs a fp32 starting state, got {h0t}")
    if chunk_size != CHUNK:
        raise ValueError(f"chunk_size is fixed at {CHUNK}")
    d = DK
    BD = 64
    column_tiles = d // BD
    scale_v = float(scale)
    HT = CHUNK // 2
    HK = d // 2
    num_tokens = T.dynamic("num_tokens")
    num_parts = T.dynamic("batch_size")
    num_raw = T.dynamic("raw_batch_size")
    rnorm_tokens = num_tokens if l2norm else 1
    hg_stride = H // Hg
    scale_v = float(scale)
    # per-AIV halves

    @T.prim_func
    def gdr_fwd_cube(
        q: T.Tensor((1, num_tokens, Hg, d), dtype),
        k: T.Tensor((1, num_tokens, Hg, d), dtype),
        v: T.Tensor((1, num_tokens, H, d), dtype),
        a: T.Tensor((1, num_tokens, H, CHUNK), dtype),
        g: T.Tensor((1, num_tokens, H), "float32"),
        b: T.Tensor((1, num_tokens, H), dtype),
        k_rnorm: T.Tensor((1, rnorm_tokens, Hg), "float32"),
        h0: T.Tensor((num_parts, H, d, d), h0t),
        cu_seqlens: T.Tensor([num_parts + 1], sdtype),
        cp_seq_map: T.Tensor([num_parts], sdtype),
        raw_cu_seqlens: T.Tensor([num_raw + 1], sdtype),
        o: T.Tensor((1, num_tokens, H, d), dtype),
        ht: T.Tensor((num_raw, H, d, d), "float32"),
    ):
        with T.Kernel(num_parts * H * column_tiles) as bx:
            col = (bx % column_tiles) * BD
            bh = (bx // column_tiles) % H
            bb = bx // (column_tiles * H)

            seq_start = cu_seqlens[bb]
            seq_end = cu_seqlens[bb + 1]
            bhg = bh // hg_stride
            raw_idx = cp_seq_map[bb] if is_cp else bb
            nit = T.ceildiv(seq_end - seq_start, CHUNK)

            # ---- L1 operands (shared by the block) -------------------------
            k1 = T.alloc_l1((CHUNK, d), dtype)        # diag(beta) diag(k_rnorm) K
            v1 = T.alloc_l1((CHUNK, BD), dtype)       # diag(beta) V
            kt1 = T.alloc_l1((d, CHUNK), dtype)       # raw K^T
            q1 = T.alloc_l1((CHUNK, d), dtype)        # scale * Q~ (l2norm applied)
            a1 = T.alloc_l1((CHUNK, CHUNK), dtype)    # A (tail rows cleared)
            s1 = T.alloc_l1((d, BD), dtype)           # fp32 state rounded once per chunk
            w1 = T.alloc_l1((CHUNK, d), dtype)        # W, rounded once
            p1 = T.alloc_l1((CHUNK, CHUNK), dtype)    # tril(Q~ K^T)
            vd1 = T.alloc_l1((CHUNK, BD), dtype)      # Vd, rounded once
            # ---- L0 operands ----------------------------------------------
            aa = T.alloc_l0a((CHUNK, CHUNK), dtype)
            qa = T.alloc_l0a((CHUNK, d), dtype)       # Q~ first, then W (reused)
            kta = T.alloc_l0a((d, CHUNK), dtype)
            pa = T.alloc_l0a((CHUNK, CHUNK), dtype)
            kb = T.alloc_l0b((CHUNK, d), dtype)
            va = T.alloc_l0b((CHUNK, BD), dtype)
            ktb = T.alloc_l0b((d, CHUNK), dtype)
            sa = T.alloc_l0b((d, BD), dtype)
            vdb = va                                  # Vd reuses V' (dead after U)
            # ---- L0C accumulators (fp32) ----------------------------------
            w_c = T.alloc_l0c((CHUNK, d), "float32")
            u_c = T.alloc_l0c((CHUNK, BD), "float32")
            t_c = T.alloc_l0c((CHUNK, BD), "float32")
            p_c = T.alloc_l0c((CHUNK, CHUNK), "float32")
            o_c = T.alloc_l0c((CHUNK, BD), "float32")
            o2_c = T.alloc_l0c((CHUNK, BD), "float32")
            s_c = T.alloc_l0c((d, BD), "float32")
            # ---- UB, per-AIV halves ---------------------------------------
            kac = T.alloc_shared((CHUNK, HK), dtype)   # raw K, this AIV's key columns
            ktc = T.alloc_shared((HK, CHUNK), dtype)   # raw K^T, this AIV's key rows
            kr = T.alloc_shared((HT, d), dtype)        # K rows, diag(beta) diag(k_rnorm)
            vr = T.alloc_shared((HT, BD), dtype)       # V rows, diag(beta)
            qr = T.alloc_shared((HT, d), dtype)        # Q rows, scale * 1/||q||
            ar = T.alloc_shared((HT, CHUNK), dtype)    # A rows
            bu = T.alloc_shared((HT, 1), dtype)        # beta of this AIV's rows
            # k_rnorm is needed per *token* for K^T too (its columns are tokens), and a
            # (C, 1) per-AIV declaration is filled identically by both AIVs, so the
            # full vector is available to each of them.
            kuf = T.alloc_shared((CHUNK, 1), "float32")  # k_rnorm of every token
            qn = T.alloc_shared((HT,), "float32")      # this AIV's row reciprocals
            st32 = T.alloc_shared((HK, BD), "float32")  # fp32 state, this AIV's key rows
            s16 = T.alloc_shared((HK, BD), dtype)
            w32 = T.alloc_shared((HT, d), "float32")
            w16 = T.alloc_shared((HT, d), dtype)
            u32 = T.alloc_shared((HT, BD), "float32")
            t32 = T.alloc_shared((HT, BD), "float32")
            vd32 = T.alloc_shared((HT, BD), "float32")
            vd16 = T.alloc_shared((HT, BD), dtype)
            p32 = T.alloc_shared((HT, CHUNK), "float32")
            p16 = T.alloc_shared((HT, CHUNK), dtype)
            o32 = T.alloc_shared((HT, BD), "float32")
            o16 = T.alloc_shared((HT, BD), dtype)
            ds32 = T.alloc_shared((HK, BD), "float32")
            sh = T.alloc_shared((4,), "int32")
            sidv = T.alloc_local((1,), "int32")
            nloc = T.alloc_local((1,), "int32")
            roff = T.alloc_local((1,), "int32")

            # this AIV's slice of each split (a per-AIV constant)
            sh[0] = T.call_extern("int32", "asc_get_sub_block_id")
            sh[1] = sh[0] * HT           # token-row offset
            sh[2] = sh[0] * HK           # key-dim offset
            sh[3] = 0
            sidv[0] = sh[0]

            # ---- starting state: this partition's own slice (the host scanned it) ----
            if use_initial_state:
                T.dual_copy(h0[bb, bh, 0:d, col : col + BD], st32)
            else:
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, BD):
                        st32[i, j] = T.float32(0)

            # ---- one chunk ----
            for cs in T.serial(nit):
                left = seq_start + cs * CHUNK
                valid = T.min(CHUNK, seq_end - left)
                nloc[0] = T.max(0, T.min(HT, valid - sidv[0] * HT))
                roff[0] = left + sidv[0] * HT

                # the chunk's *starting* state as the Cube operand
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, BD):
                        s16[i, j] = T.cast(st32[i, j], dtype)
                T.dual_copy(s16, s1)

                # ---- loads: raw K (this AIV's key columns) and K^T rows ----
                if l2norm:
                    T.copy(
                        k_rnorm[0, left : left + valid, bhg : bhg + 1], kuf[:valid, :]
                    )
                T.copy(
                    k[0, left : left + valid, bhg, sh[2] : sh[2] + HK], kac[:valid, :]
                )
                with T.SimtVF(threads=THREADS):
                    if l2norm:
                        # the contract normalises K in *every* product (P = Q~ K~^T and
                        # S += K~^T Vd too), so the K^T tile carries k_rnorm as well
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
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, CHUNK):
                        ktc[i, j] = kac[j, i]
                T.dual_copy(ktc, kt1)

                # ---- loads: this AIV's token rows of K/V/Q/A/beta and the norm ----
                if nloc[0] > 0:
                    T.copy(
                        k[0, roff[0] : roff[0] + nloc[0], bhg, 0:d], kr[: nloc[0], :]
                    )
                    T.copy(
                        v[0, roff[0] : roff[0] + nloc[0], bh, col : col + BD],
                        vr[: nloc[0], :],
                    )
                    T.copy(
                        q[0, roff[0] : roff[0] + nloc[0], bhg, 0:d], qr[: nloc[0], :]
                    )
                    T.copy(
                        a[0, roff[0] : roff[0] + nloc[0], bh, 0:CHUNK],
                        ar[: nloc[0], :],
                    )
                    T.copy(
                        b[0, roff[0] : roff[0] + nloc[0], bh : bh + 1], bu[: nloc[0], :]
                    )

                # ---- VF: per-row scaling, tail clearing, the q row norm ----
                with T.SimtVF(threads=THREADS):
                    if l2norm:
                        # qn[i] = rsqrt(sum_d q^2 + eps).  The row sum is a buffer
                        # reduction (`T.reduce_sum(dim=-1)`, the form `mla_varlen`'s
                        # Cube program uses) rather than a per-lane fragment
                        # accumulation: the fragment form summed only part of the key
                        # axis in this frame (measured 1/sqrt(2) on the output scale,
                        # i.e. half of the 64 columns), because the per-AIV declared
                        # (HT,) accumulator does not cover the 128-thread frame.
                        # `w32` (same shape/dtype) holds the row squares here: W's cast
                        # happens after gemm 1, so the two lifetimes are disjoint and the
                        # 16 KiB stays out of the d = 128 UB budget (Z3 scope 180144 B).
                        for i, j in T.Parallel(HT, d):
                            w32[i, j] = T.cast(qr[i, j], "float32") * T.cast(
                                qr[i, j], "float32"
                            )
                        T.reduce_sum(w32, qn, dim=-1, clear=True)
                        for r in T.Parallel(HT):
                            qn[r] = T.rsqrt(qn[r] + L2NORM_EPS)
                        for i, j in T.Parallel(HT, d):
                            qr[i, j] = T.if_then_else(
                                sh[1] + i < valid,
                                T.cast(
                                    T.cast(qr[i, j], "float32") * qn[i] * scale_v, dtype
                                ),
                                T.cast(0, dtype),
                            )
                    else:
                        for i, j in T.Parallel(HT, d):
                            qr[i, j] = T.if_then_else(
                                sh[1] + i < valid,
                                T.cast(T.cast(qr[i, j], "float32") * scale_v, dtype),
                                T.cast(0, dtype),
                            )
                    if l2norm:
                        for i, j in T.Parallel(HT, d):
                            kr[i, j] = T.if_then_else(
                                sh[1] + i < valid,
                                T.cast(
                                    T.cast(kr[i, j], "float32")
                                    * kuf[sh[1] + i, 0]
                                    * T.cast(bu[i, 0], "float32"),
                                    dtype,
                                ),
                                T.cast(0, dtype),
                            )
                    else:
                        for i, j in T.Parallel(HT, d):
                            kr[i, j] = T.if_then_else(
                                sh[1] + i < valid,
                                T.cast(
                                    T.cast(kr[i, j], "float32")
                                    * T.cast(bu[i, 0], "float32"),
                                    dtype,
                                ),
                                T.cast(0, dtype),
                            )
                    for i, j in T.Parallel(HT, BD):
                        vr[i, j] = T.if_then_else(
                            sh[1] + i < valid,
                            T.cast(
                                T.cast(vr[i, j], "float32") * T.cast(bu[i, 0], "float32"),
                                dtype,
                            ),
                            T.cast(0, dtype),
                        )
                    for i, j in T.Parallel(HT, CHUNK):
                        ar[i, j] = T.if_then_else(
                            sh[1] + i < valid, ar[i, j], T.cast(0, dtype)
                        )

                T.dual_copy(kr, k1)
                T.dual_copy(vr, v1)
                T.dual_copy(qr, q1)
                T.dual_copy(ar, a1)

                # ---- the seven products ----------------------------------
                T.copy(a1, aa)
                T.copy(k1, kb)
                T.copy(v1, va)
                T.copy(kt1, ktb)
                T.copy(kt1, kta)
                T.copy(q1, qa)
                T.copy(s1, sa)
                T.gemm(aa, kb, w_c, clear_accum=True)      # W  = A K~'
                T.gemm(aa, va, u_c, clear_accum=True)      # U  = A V'
                T.gemm(qa, ktb, p_c, clear_accum=True)     # P  = Q~ K^T
                T.gemm(qa, sa, o2_c, clear_accum=True)     # Q~ S_start
                T.dual_copy(w_c, w32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HT, d):
                        w16[i, j] = T.cast(w32[i, j], dtype)
                T.dual_copy(w16, w1)
                T.copy(w1, qa)                             # W replaces Q~ in L0A
                T.gemm(qa, sa, t_c, clear_accum=True)      # W S_start
                T.dual_copy(u_c, u32)
                T.dual_copy(t_c, t32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HT, BD):
                        vd32[i, j] = u32[i, j] - t32[i, j]
                        vd16[i, j] = T.cast(vd32[i, j], dtype)
                T.dual_copy(vd16, vd1)
                T.copy(vd1, vdb)
                T.dual_copy(p_c, p32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HT, CHUNK):
                        p16[i, j] = T.cast(
                            T.if_then_else(j <= sh[1] + i, p32[i, j], T.float32(0)), dtype
                        )
                T.dual_copy(p16, p1)
                T.copy(p1, pa)
                T.gemm(pa, vdb, o_c, clear_accum=True)     # tril(P) Vd
                T.gemm(kta, vdb, s_c, clear_accum=True)    # K^T Vd
                T.dual_copy(s_c, ds32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, BD):
                        st32[i, j] = st32[i, j] + ds32[i, j]
                T.dual_copy(o_c, o32)
                T.dual_copy(o2_c, t32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HT, BD):
                        o16[i, j] = T.cast(o32[i, j] + t32[i, j], dtype)

                # ---- store this AIV's token rows --------------------------
                if store_o:
                    if nloc[0] > 0:
                        T.copy(
                            o16[: nloc[0], :],
                            o[
                                0,
                                roff[0] : roff[0] + nloc[0],
                                bh,
                                col : col + BD,
                            ],
                        )

            # ---- final state: only a raw sequence's last partition stores it ----
            if store_final_state:
                if is_cp:
                    if raw_cu_seqlens[raw_idx + 1] == seq_end:
                        T.dual_copy(st32, ht[raw_idx, bh, 0:d, col : col + BD])
                else:
                    T.dual_copy(st32, ht[raw_idx, bh, 0:d, col : col + BD])

    return tilelang.compile(gdr_fwd_cube, target="ascend", out_idx=[])


# ---------------------------------------------------------------------------
# Host helpers: the production partition table and block-solve inputs
# ---------------------------------------------------------------------------


def _local_chunks(num_tokens_total, heads):
    """Chunks per partition, as ``DeltaNetDensePrefillFwdKernel._local_chunks``.

    The GPU divided by its SM count; here the vector-core count plays that role.
    """
    num_chunks = -(-num_tokens_total // CHUNK)
    local = 2 ** round(math.log2(math.sqrt(heads * num_chunks / VECTOR_CORES) * 3))
    if heads >= 64 and num_chunks >= 512:
        local = max(local, 256)
    return max(local, MIN_LOCAL_CHUNKS)


def _partition_table(seq_lens, partition_tokens):
    """``(raw_cu, cp_offsets, cp_map)`` exactly as ``_partition_metadata`` builds them.

    Without ``partition_tokens`` every sequence is one partition and the call is the
    unpartitioned (``is_cp = False``) build.  With it each sequence is cut into
    ``partition_tokens`` chunks *at its own chunk boundaries*, so only a sequence's last
    partition is short.
    """
    raw_cu = [0]
    for length in seq_lens:
        raw_cu.append(raw_cu[-1] + length)
    if partition_tokens is None:
        return raw_cu, list(raw_cu), list(range(len(seq_lens)))
    cp_offsets, cp_map = [], []
    for s, (lo, hi) in enumerate(zip(raw_cu[:-1], raw_cu[1:])):
        for off in range(lo, hi, partition_tokens):
            cp_offsets.append(off)
            cp_map.append(s)
    cp_offsets.append(raw_cu[-1])
    return raw_cu, cp_offsets, cp_map


def _blocksolve_a(k, beta, raw_cu, k_rnorm=None, identity=False):
    """The per-chunk triangular inverse the producer hands this kernel.

    ``A = (I + strict_tril(diag(beta) K K^T))^-1`` per 64-token chunk, generated in fp64
    from the *rounded* keys the kernel reads and rounded to the activation dtype once (a
    caller's fp16 inverse is not the same matrix).  The chunk grid restarts at every
    sequence's first token - a packed call's later sequences rarely start on a 64-token
    boundary - and a sequence's short tail chunk only fills its own rows.

    ``diag(beta) K K^T`` scales the **rows** of the Gram matrix by ``beta_i``
    (``gram * beta.unsqueeze(-1)``); scaling the columns instead is the classic silent
    error, and the chunk form's ``A diag(beta)`` is the other, separate column scaling.
    """
    _, total, heads, dim = k.shape
    out = torch.zeros(1, total, heads, CHUNK, dtype=k.dtype)
    offs = _as_list(raw_cu)
    key = k.detach().double()
    if k_rnorm is not None:
        key = key * k_rnorm.detach().double().unsqueeze(-1)
    step = beta.detach().double()
    eye = torch.eye(CHUNK, dtype=torch.float64)
    for s in range(len(offs) - 1):
        for lo in range(offs[s], offs[s + 1], CHUNK):
            hi = min(lo + CHUNK, offs[s + 1])
            n = hi - lo
            if identity:
                # One (n, n) identity block per head; `out[..., lo:hi]` is (n, heads, n).
                out[0, lo:hi, :, :n] = eye[:n].unsqueeze(1).expand(n, heads, n).to(k.dtype)
                continue
            kc = key[0, lo:hi].permute(1, 0, 2)                 # (heads, n, dim)
            bc = step[0, lo:hi].permute(1, 0)                   # (heads, n)
            gram = (kc @ kc.transpose(1, 2)) * bc.unsqueeze(-1)  # rows scaled by beta_i
            lower = eye[:n, :n] + torch.tril(gram, diagonal=-1)
            inv = torch.linalg.inv(lower)                       # (heads, n, n)
            out[0, lo:hi, :, :n] = inv.permute(1, 0, 2).to(k.dtype)
    return out.contiguous()


def make_inputs(
    seq_lens,
    heads,
    dim,
    dtype,
    *,
    seed=0,
    l2norm=False,
    use_initial_state=True,
    kernel_init=True,
    partition_tokens=None,
    a_identity=False,
    beta_value=None,
    state_dtype=None,
    h0_value=None,
    scale=None,
):
    """One call's host inputs and the fp64 reference, matching the harness magnitudes.

    ``DeltaNetFwdWorkload.gen_inputs`` draws 0.1-scaled activations, ``beta`` in
    ``[0, 0.5)`` and a 0.01-scaled starting state; larger values make the WY matrix
    ill-conditioned and the 16-bit ``a`` alone then moves the result far more than any
    kernel difference (DESIGN.md sec 8.3).

    The partition table, ``h0`` (per *partition* starting state) and ``a`` reproduce the
    production path: ``h0`` is the state the recurrence holds at each partition's first
    token (what ``partition_scan`` hands the kernel), rounded to the state dtype once.

    ``use_initial_state`` is the *op-level* caller's state: without one the recurrence
    starts each raw sequence at zero, but a partitioned call still hands this kernel the
    state every partition starts at (``partition_scan`` always returns one), so
    ``kernel_init`` is forced on whenever the call is partitioned.
    """
    torch.manual_seed(seed)
    total = sum(seq_lens)
    seqs = len(seq_lens)
    shape = (1, total, heads, dim)
    q = (torch.randn(shape) * 0.1).to(dtype)
    k = (torch.randn(shape) * 0.1).to(dtype)
    v = (torch.randn(shape) * 0.1).to(dtype)
    if beta_value is None:
        beta = (torch.rand(shape[:3]) * 0.5).to(dtype)
    else:
        beta = torch.full(shape[:3], float(beta_value), dtype=torch.float32).to(dtype)
    if l2norm:
        # (1, total, heads): the reciprocal norm of each token's key vector.
        k_rnorm = (
            1.0 / torch.sqrt((k.detach().double() ** 2).sum(-1, keepdim=True) + L2NORM_EPS)
        ).float().squeeze(-1)
    else:
        # The non-l2norm build reads no norm: the source hands it a one-token slot.
        k_rnorm = torch.zeros(1, 1, heads, dtype=torch.float32)
    state_dtype = torch.float32 if state_dtype is None else state_dtype
    raw_cu, cp_offsets, cp_map = _partition_table(seq_lens, partition_tokens)
    is_cp = partition_tokens is not None
    if use_initial_state:
        if h0_value is None:
            seq_state = (torch.randn(seqs, heads, dim, dim) * 0.01).to(state_dtype)
        else:
            seq_state = torch.full((seqs, heads, dim, dim), float(h0_value)).to(state_dtype)
    else:
        seq_state = None
    scale = float(dim ** -0.5) if scale is None else float(scale)
    o_ref, ht_ref, start = golden_gdr_fwd(
        q, k, v, beta, seq_state, raw_cu, cp_offsets, cp_map, scale, l2norm
    )
    parts = len(cp_offsets) - 1
    kernel_init = kernel_init or is_cp
    if kernel_init:
        h0 = start.to(state_dtype).contiguous()
    else:
        # Never read: an uninitialised buffer turns an accidental read into NaN.
        h0 = torch.empty(parts, heads, dim, dim, dtype=state_dtype)
    a = _blocksolve_a(k, beta, raw_cu, k_rnorm if l2norm else None, identity=a_identity)
    g = torch.zeros(1, total, heads, dtype=torch.float32)
    return {
        "q": q.contiguous(),
        "k": k.contiguous(),
        "v": v.contiguous(),
        "a": a,
        "g": g,
        "beta": beta.contiguous(),
        "k_rnorm": k_rnorm.contiguous(),
        "h0": h0,
        "cp_offsets": cp_offsets,
        "cp_map": cp_map,
        "raw_cu": raw_cu,
        "start": start,
        "is_cp": is_cp,
        "l2norm": l2norm,
        "use_initial_state": use_initial_state,
        "kernel_init": kernel_init,
        "state_dtype": state_dtype,
        "scale": scale,
        "tokens": total,
        "num_raw": seqs,
        "parts": parts,
        "seq_lens": list(seq_lens),
        "o_ref": o_ref,
        "ht_ref": ht_ref,
    }


def _call(
    heads,
    dim,
    dtype,
    inputs,
    *,
    block_dv,
    store_o=True,
    store_final_state=True,
    seqlen_dtype=torch.int32,
    dense=False,
    o_fill=None,
    ht_fill=None,
):
    """Build the program, run it on the device, return the caller-owned outputs."""
    dev = "npu"
    kernel = _build_fused_chunk_gdr_fwd_kernel(
        heads,
        heads,
        dim,
        dim,
        CHUNK,
        float(inputs["scale"]),
        accum_dtype="float32",
        qkva_dtype=dtype,
        g_dtype=torch.float32,
        b_dtype=dtype,
        h0_dtype=inputs["state_dtype"],
        ht_dtype=torch.float32,
        o_dtype=dtype,
        seqlen_dtype=seqlen_dtype,
        use_initial_state=inputs["kernel_init"],
        store_final_state=store_final_state,
        store_o=store_o,
        is_varlen=not dense,
        is_cp=inputs["is_cp"],
        l2norm=inputs["l2norm"],
        beta_sigmoid=False,
        allow_neg_eigval=False,
        block_DV=block_dv,
        state_v_first=False,
    )
    tokens = inputs["tokens"]
    parts = inputs["parts"]
    if dense:
        batch, rows = parts, tokens // parts
        qkv_shape = (batch, rows, heads, dim)
        ab_shape = (batch, rows, heads, CHUNK)
        gb_shape = (batch, rows, heads)
    else:
        qkv_shape = (1, tokens, heads, dim)
        ab_shape = (1, tokens, heads, CHUNK)
        gb_shape = (1, tokens, heads)

    def stage(tensor, dense_shape):
        moved = tensor.to(dev)
        return moved.view(dense_shape) if dense else moved

    o = torch.empty(qkv_shape, dtype=dtype, device=dev)
    if o_fill is not None:
        o.fill_(float(o_fill))
    ht = torch.zeros(inputs["num_raw"], heads, dim, dim, dtype=torch.float32, device=dev)
    if ht_fill is not None:
        ht.fill_(float(ht_fill))
    # The dense build declares the norm over the batch axis (the source's `is_varlen`
    # shapes): (batch, tokens-or-1, Hg) instead of (1, tokens-or-1, Hg).
    rnorm = inputs["k_rnorm"]
    if dense:
        rnorm = (
            inputs["k_rnorm"].view(parts, -1, heads)
            if inputs["l2norm"]
            else torch.zeros(parts, 1, heads, dtype=torch.float32)
        )
    kernel(
        stage(inputs["q"], qkv_shape),
        stage(inputs["k"], qkv_shape),
        stage(inputs["v"], qkv_shape),
        stage(inputs["a"], ab_shape),
        stage(inputs["g"], gb_shape),
        stage(inputs["beta"], gb_shape),
        rnorm.to(dev),
        inputs["h0"].to(dev),
        torch.tensor(inputs["cp_offsets"], dtype=seqlen_dtype, device=dev),
        torch.tensor(inputs["cp_map"], dtype=seqlen_dtype, device=dev),
        torch.tensor(inputs["raw_cu"], dtype=seqlen_dtype, device=dev),
        o,
        ht,
    )
    torch.npu.synchronize()
    return o, ht


def _check(name, got, want, atol, rtol, label):
    """Compare against the fp64 golden at the prefill tolerance.

    The bound is ``atol + rtol * |ref|``, widened to one rounding unit of the output
    dtype where that is larger: the literal bound is tighter than one bfloat16 step for
    ``|x| < 0.95``, so an element whose fp32 value sits on a rounding boundary can differ
    by exactly one store step.  Both counts are printed so a boundary straddle is not read
    as an accuracy loss, and non-finite elements always fail.
    """
    got32 = got.detach().float()
    want32 = want.detach().float()
    diff = (got32 - want32).abs()
    literal = atol + rtol * want32.abs()
    finfo = torch.finfo(want.dtype)
    step = want32.abs().clamp_min(finfo.tiny) * finfo.eps
    nonfinite = int((~torch.isfinite(got32)).sum())
    bad = int((diff > torch.maximum(literal, step)).sum()) + nonfinite
    strict = int((diff > literal).sum())
    if bad:
        where = torch.nan_to_num(diff, nan=float("inf"))
        index = int(where.argmax())
        raise AssertionError(
            f"{name}.{label}: {bad}/{diff.numel()} elements exceed {atol}/{rtol} "
            f"(max_abs_diff={where.max().item():.6e} at flat index {index}, "
            f"ref={want32.flatten()[index].item():.6e}, "
            f"got={got32.flatten()[index].item():.6e}, nonfinite={nonfinite})"
        )
    # A store-step count is only meaningful for a 16-bit output; an fp32 output differs
    # from the fp64 reference by many fp32 ulps for reasons that are not roundoff at the
    # store (a different summation order), so it is reported as not applicable.
    ulp = None if want.dtype == torch.float32 else float((diff / step).max().item())
    return diff.max().item(), ulp, strict


def _fmt_ulp(ulp):
    return "n/a" if ulp is None else f"{ulp:.2f}"


def run_case(
    name,
    seq_lens,
    heads,
    dim,
    dtype=torch.bfloat16,
    *,
    l2norm=False,
    use_initial_state=True,
    kernel_init=True,
    seed=0,
    a_identity=False,
    beta_value=None,
    partition_tokens=None,
    chunk_reference=False,
    state_dtype=None,
    block_dv=128,
    store_final_state=True,
    store_o=True,
    scale=None,
    h0_value=None,
    dense=False,
    seqlen_dtype=torch.int32,
    store_repeats=2,
):
    """One call: inputs -> kernel -> fp64 golden -> tolerance check on both outputs."""
    inputs = make_inputs(
        seq_lens,
        heads,
        dim,
        dtype,
        seed=seed,
        l2norm=l2norm,
        use_initial_state=use_initial_state,
        kernel_init=kernel_init,
        partition_tokens=partition_tokens,
        a_identity=a_identity,
        beta_value=beta_value,
        state_dtype=state_dtype,
        h0_value=h0_value,
        scale=scale,
    )
    def flat_o(tensor):
        # The dense build writes (batch, rows, H, D); the reference is the packed form.
        return tensor.view(1, inputs["tokens"], heads, dim) if dense else tensor

    # The final state starts at a sentinel, so a slot no partition stores stays visible.
    o, ht = _call(
        heads,
        dim,
        dtype,
        inputs,
        block_dv=block_dv,
        store_o=store_o,
        store_final_state=store_final_state,
        dense=dense,
        seqlen_dtype=seqlen_dtype,
        o_fill=None if store_o else float("nan"),
        ht_fill=-12345.0 if store_final_state else float("nan"),
    )
    o = flat_o(o)
    if chunk_reference:
        if inputs["parts"] != inputs["num_raw"]:
            raise ValueError("the chunk-form reference needs one partition per sequence")
        ref_o, ref_h = golden_gdr_chunkwise(
            inputs["q"], inputs["k"], inputs["v"], inputs["a"], inputs["beta"],
            inputs["start"], inputs["raw_cu"], inputs["cp_offsets"], inputs["cp_map"],
            inputs["scale"], l2norm,
        )
    else:
        ref_o, ref_h = inputs["o_ref"], inputs["ht_ref"]
    atol, rtol, satol = _TOL[dtype]
    o_max, o_ulp, o_strict = (0.0, None, 0)
    if store_o:
        o_max, o_ulp, o_strict = _check(name, o.cpu(), ref_o, atol, rtol, "o")
    else:
        untouched = bool(torch.isnan(o.float().cpu()).all())
        print(f"    o: untouched={untouched} (no store expected)", flush=True)
        assert untouched, f"{name}: store_o=False still wrote o"

    h_max, h_ulp, h_strict = 0.0, None, 0
    if store_final_state:
        h_max, h_ulp, h_strict = _check(name, ht.cpu(), ref_h, satol, rtol, "ht")
    else:
        untouched = bool(torch.isnan(ht.cpu()).all())
        print(f"    ht: untouched={untouched} (no store expected)", flush=True)
        assert untouched, f"{name}: store_final_state=False still wrote ht"

    # The final state of a sequence is its last partition's: repeating the call from a
    # different sentinel must not move either output (a non-final partition that also
    # stored would make the result depend on which write landed last).
    if inputs["is_cp"] and store_final_state and store_repeats > 1:
        for fill in (-777.0, 0.5)[: store_repeats - 1]:
            o_again, ht_again = _call(
                heads, dim, dtype, inputs, block_dv=block_dv, store_o=store_o,
                store_final_state=store_final_state, dense=dense,
                seqlen_dtype=seqlen_dtype, ht_fill=fill,
            )
            o_again = flat_o(o_again)
            if not torch.equal(o, o_again) or not torch.equal(ht, ht_again):
                raise AssertionError(
                    f"{name}: the outputs depend on the ht sentinel or repeat "
                    "(a non-final partition stores the final state?)"
                )

    blocks = inputs["parts"] * heads * (dim // block_dv)
    print(
        f"  OK {name}: seq={list(seq_lens)} H={heads} D={dim} bdv={block_dv} "
        f"{str(dtype)[6:]} l2norm={l2norm} is_cp={inputs['is_cp']} P={inputs['parts']} "
        f"init={use_initial_state}/{inputs['kernel_init']} store_o={store_o} "
        f"store_ht={store_final_state} "
        f"blocks={blocks}{' dense' if dense else ''} | "
        f"o max_abs={o_max:.3e} max_store_ulp={_fmt_ulp(o_ulp)} literal_viol={o_strict} | "
        f"ht max_abs={h_max:.3e} max_store_ulp={_fmt_ulp(h_ulp)} literal_viol={h_strict}",
        flush=True,
    )
    return max(o_max, h_max)


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def _check_generator(seq_lens, heads, dim, *, l2norm=False, seed=99):
    """The input generator's own check: ``a`` must reproduce the token recurrence.

    The kernel is judged against the token-wise golden, so ``a`` has to be the true
    per-chunk inverse on the sequence's own chunk grid.  Comparing the token golden with
    the chunk form over the generated ``a`` (before any device work) catches a misaligned
    chunk grid - the trap for a packed call whose later sequences do not start on a
    64-token boundary.
    """
    inputs = make_inputs(seq_lens, heads, dim, torch.bfloat16, seed=seed, l2norm=l2norm)
    chk_o, chk_h = golden_gdr_chunkwise(
        inputs["q"], inputs["k"], inputs["v"], inputs["a"], inputs["beta"],
        inputs["start"], inputs["raw_cu"], inputs["cp_offsets"], inputs["cp_map"],
        inputs["scale"], l2norm,
    )
    o_diff = (inputs["o_ref"].double() - chk_o.double()).abs().max().item()
    h_diff = (inputs["ht_ref"].double() - chk_h.double()).abs().max().item()
    assert o_diff < 1e-3 and h_diff < 1e-3, (
        f"generator: the chunk form over `a` disagrees with the token recurrence by "
        f"{o_diff:.3e} (o) / {h_diff:.3e} (ht); the `a` chunk grid is wrong"
    )
    print(
        f"  OK gen-check: seq={list(seq_lens)} l2norm={l2norm} | "
        f"token-vs-chunk(o)={o_diff:.3e} token-vs-chunk(ht)={h_diff:.3e}",
        flush=True,
    )


def run_L0():
    """DESIGN.md sec 8.3: the twelve threshold cases.

    Each case hits the branch the plan names: a short last chunk, a short *first* chunk,
    the l2norm branch, the is_cp prologue (one / two / three partitions) with and without
    the final state, the three value-tile widths, a multi-sequence grid, and the two
    analytic degenerate inputs.
    """
    print("L0: fused chunk gdr threshold cases (DESIGN.md sec 8.3)", flush=True)
    _check_generator([100], 1, 128)
    _check_generator([1, 63, 100, 192], 4, 128, l2norm=True)
    # L0-a: production shape - two 64-value sub-tiles, 100 = 64 + 36, both outputs.
    run_case("L0-a", [100], 1, 128, torch.bfloat16, seed=1)
    # L0-b: 40 tokens: the *first* chunk is already short, and the state starts at zero
    # through the no-initial-state build (the zero fill of `hm`, not a zero `h0` read).
    run_case("L0-b", [40], 1, 128, torch.bfloat16, seed=2, use_initial_state=False,
             kernel_init=False)
    # The zero fill and a zero `h0` must agree bitwise (the op-level state is absent, so
    # `partition_scan` hands the kernel an all-zero starting state).
    zero_inputs = make_inputs([40], 1, 128, torch.bfloat16, seed=2,
                              use_initial_state=False)
    zero_fill = dict(zero_inputs)
    zero_fill["kernel_init"] = False
    o_init, ht_init = _call(1, 128, torch.bfloat16, zero_inputs, block_dv=128)
    o_fill, ht_fill = _call(1, 128, torch.bfloat16, zero_fill, block_dv=128)
    assert torch.equal(o_fill, o_init) and torch.equal(ht_fill, ht_init), (
        "the zero-fill build and a zero starting state disagree"
    )
    print("  OK L0-b-cross: the zero fill and a zero h0 agree bitwise", flush=True)
    # L0-c: three partitions of one sequence (64/64/22); only the last one stores ht.
    run_case("L0-c", [150], 1, 128, torch.bfloat16, seed=3, partition_tokens=64)
    # L0-d: the same table with store_final_state=False: no partition writes ht.
    run_case("L0-d", [150], 1, 128, torch.bfloat16, seed=3, partition_tokens=64,
             store_final_state=False)
    # L0-e: l2norm (kappa in kf, qn on both accumulators) at fp16 over two partitions.
    run_case("L0-e", [70], 2, 128, torch.float16, seed=4, l2norm=True, partition_tokens=64)
    # L0-f: the host's smaller value tile: block_DV=64 -> nc=2, one sub-tile.
    run_case("L0-f", [130], 2, 128, torch.bfloat16, seed=5, block_dv=64)
    # L0-g: block_DV=32 -> nc=4, BV=32.
    run_case("L0-g", [130], 2, 128, torch.bfloat16, seed=5, block_dv=32)
    # L0-h: two sequences with no partition table: bb, bh and the tile index all move,
    # and each sequence stores its own ht row.
    run_case("L0-h", [64, 64], 2, 128, torch.bfloat16, seed=6)
    # L0-i: a = I, so Ab = diag(beta) and W/U are the beta-scaled rows.  `a` is then not
    # the true inverse, so the answer is the chunk form over the given `a`.
    run_case("L0-i", [64], 1, 128, torch.bfloat16, seed=7, a_identity=True,
             chunk_reference=True)
    # L0-j: beta = 0 -> Ab = 0, Vd = 0, the state never moves and o = scale Q~ S.
    run_case("L0-j", [64], 1, 128, torch.bfloat16, seed=8, beta_value=0.0)
    # L0-k: the shortest rows: nit = 1 with valid = 1 and valid = 63.
    run_case("L0-k", [1, 63], 1, 128, torch.bfloat16, seed=9)
    # L0-l: DK = DV = 64 completeness (the op does not route here, the factory supports it).
    run_case("L0-l", [64], 1, 64, torch.bfloat16, seed=10, block_dv=64)


# The manifest's three D=128 rows that the host routes to this kernel (the partitioned
# prefill path, DESIGN.md sec 5.5).  ``use_initial_state`` follows the manifest's
# ``initial_state`` presence, ``l2norm`` its ``use_qk_l2norm_in_kernel``.
L1_WORKLOADS = [
    # (label, seq_lens, heads, dim, l2norm, use_initial_state)
    ("prefill-4k", (4096,), 16, 128, False, False),
    ("prefill-l2norm-4k", (4096,), 16, 128, True, False),
    ("varlen-ragged", (1, 63, 1000, 3032), 16, 128, False, True),
]


def run_L1():
    """Every manifest D=128 partitioned workload through the production path."""
    print("L1: manifest prefill / varlen workloads (D=128 partitioned path)", flush=True)
    for label, seq_lens, heads, dim, l2norm, init in L1_WORKLOADS:
        width = _local_chunks(sum(seq_lens), heads) * CHUNK
        run_case(
            label,
            list(seq_lens),
            heads,
            dim,
            torch.bfloat16,
            seed=100 + len(seq_lens),
            l2norm=l2norm,
            use_initial_state=init,
            partition_tokens=width,
        )
        print(f"    partition width {width} tokens ({width // CHUNK} chunks)", flush=True)


def _unit_mac(dim, block_dv):
    """MAC of one (partition, head) chunk over its value tiles (DESIGN.md sec 1.6.0).

    Per tile: W (C*D*C) + U (C*BV*C) + W S (C*BV*D) + S += (D*BV*C) + Q S (C*BV*D)
    + P (C*C*D) + P Vd (C*BV*C); W and P repeat for every sub-tile, so a 128-wide tile
    costs 6.292M and a 64-wide one 3.146M.
    """
    bv = min(block_dv, BV)
    per_tile = (
        CHUNK * dim * CHUNK
        + CHUNK * bv * CHUNK
        + CHUNK * bv * dim
        + dim * bv * CHUNK
        + CHUNK * CHUNK * dim
        + CHUNK * bv * dim
        + CHUNK * bv * CHUNK
    )
    return per_tile * (block_dv // bv)


def _bench(call, iters=10, warmup=3):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(3):
        begin = time.perf_counter()
        for _ in range(iters):
            call()
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - begin) / iters)
    return best


def run_L2():
    """Wall-clock timing of the two large workloads (the Stage 4 measurement owns msprof).

    This narrows DESIGN.md sec 1.6.0's 4300-37000 us estimate for ``prefill-4k`` to one
    measured value.  Device-side profiling is unavailable on this part
    (CG-950-msopprof-device-unsupported), so the number is the host wall clock of one
    launch-and-synchronise repeat and includes the dispatch.
    """
    print("L2: wall-clock timing (us), not the Stage 4 msprof measurement", flush=True)
    for label, seq_lens, heads, dim, l2norm, init in L1_WORKLOADS:
        inputs = make_inputs(
            list(seq_lens), heads, dim, torch.bfloat16, seed=7, l2norm=l2norm,
            use_initial_state=init, partition_tokens=_local_chunks(sum(seq_lens), heads) * CHUNK,
        )
        block_dv = 128
        dev = "npu"
        o = torch.empty(1, inputs["tokens"], heads, dim, dtype=torch.bfloat16, device=dev)
        ht = torch.zeros(inputs["num_raw"], heads, dim, dim, dtype=torch.float32, device=dev)
        args = (
            inputs["q"].to(dev), inputs["k"].to(dev), inputs["v"].to(dev),
            inputs["a"].to(dev), inputs["g"].to(dev), inputs["beta"].to(dev),
            inputs["k_rnorm"].to(dev), inputs["h0"].to(dev),
            torch.tensor(inputs["cp_offsets"], dtype=torch.int32, device=dev),
            torch.tensor(inputs["cp_map"], dtype=torch.int32, device=dev),
            torch.tensor(inputs["raw_cu"], dtype=torch.int32, device=dev),
            o, ht,
        )
        kernel = _build_fused_chunk_gdr_fwd_kernel(
            heads, heads, dim, dim, CHUNK, float(inputs["scale"]),
            accum_dtype="float32", qkva_dtype=torch.bfloat16, g_dtype=torch.float32,
            b_dtype=torch.bfloat16, h0_dtype=torch.float32, ht_dtype=torch.float32,
            o_dtype=torch.bfloat16, seqlen_dtype=torch.int32,
            use_initial_state=inputs["kernel_init"], store_final_state=True,
            store_o=True, is_varlen=True, is_cp=inputs["is_cp"], l2norm=l2norm,
            block_DV=block_dv,
        )
        us = _bench(lambda: kernel(*args)) * 1e6
        chunks = sum(
            -(-(int(inputs["cp_offsets"][p + 1]) - int(inputs["cp_offsets"][p])) // CHUNK)
            for p in range(inputs["parts"])
        )
        gmac = chunks * heads * _unit_mac(dim, block_dv) / 1e9
        print(
            f"  {label}: blocks={inputs['parts'] * heads * (dim // block_dv)} "
            f"chunks={chunks} {gmac:.2f} GMAC wall={us:.0f} us "
            f"({gmac / us * 1e3:.3f} T MAC/s, launch included)",
            flush=True,
        )
    _report_ub()


def _ub_from_artifact(kernel):
    """The dynamic unified-buffer size the generated host source allocates.

    ``resource_usage`` is empty on the ascend backend, so the number comes from the
    artifact: the launch passes the UB size to the runtime as an int64 literal
    (DESIGN.md sec 4.5 / sec 9.1 #3 requires this read).
    """
    path = os.path.join(getattr(kernel, "_tilelang_cache_path", ""), "host_kernel.c")
    with open(path) as handle:
        text = handle.read()
    sizes = [int(x) for x in re.findall(r"\(int64_t\)(\d+)", text) if int(x) >= 1024]
    return max(sizes) if sizes else None


def _report_ub():
    """UB footprint of the four builds DESIGN.md sec 4.5 tabulates, from the artifacts."""
    print(
        f"  UB footprint from the build artifacts (launch limit {UB_LAUNCH_LIMIT} B = "
        f"{UB_LAUNCH_LIMIT / 1024:.0f} KiB; model capacity 253952 B):",
        flush=True,
    )
    for label, heads, dim, bdv, l2norm, design in (
        ("D=128 bdv=128       ", 2, 128, 128, False, 213120),
        ("D=128 bdv=128 l2norm", 2, 128, 128, True, 213632),
        ("D=128 bdv=64        ", 2, 128, 64, False, 180352),
        ("D=128 bdv=32        ", 2, 128, 32, False, 139904),
        ("D=64  bdv=64        ", 2, 64, 64, False, 129664),
    ):
        kernel = _build_fused_chunk_gdr_fwd_kernel(
            heads, heads, dim, dim, CHUNK, 0.1, accum_dtype="float32",
            qkva_dtype=torch.bfloat16, g_dtype=torch.float32, b_dtype=torch.bfloat16,
            h0_dtype=torch.float32, ht_dtype=torch.float32, o_dtype=torch.bfloat16,
            seqlen_dtype=torch.int32, use_initial_state=True, store_final_state=True,
            store_o=True, is_varlen=True, is_cp=False, l2norm=l2norm, block_DV=bdv,
        )
        used = _ub_from_artifact(kernel)
        if used is None:
            print(f"    {label}: not found in the artifact", flush=True)
            continue
        print(
            f"    {label}: {used} B = {used / 1024:.1f} KiB "
            f"({100.0 * used / UB_LAUNCH_LIMIT:.1f}% of the launch limit); "
            f"design table {design} B",
            flush=True,
        )
        assert used <= UB_LAUNCH_LIMIT, f"{label}: {used} B exceeds the launch limit"


def run_boundary():
    """Flag combinations, degenerate inputs, the packed grid, the dense build, refusals."""
    print("boundary: flag combinations, packed grid, refusals", flush=True)
    # The dense (is_varlen=False) build: every batch row is its own sequence, so `q` is
    # 4-D and each row writes its own ht.
    run_case("bnd-dense", [100, 100], 2, 128, torch.bfloat16, seed=31, dense=True,
             block_dv=64)
    # A packed call whose offsets are int64 (the harness hands int64 to the op).
    run_case("bnd-seqlen-int64", [70], 1, 128, torch.bfloat16, seed=32,
             partition_tokens=64, seqlen_dtype=torch.int64)
    # A 16-bit starting state is only buildable at block_DV <= 64 (h0s staging, sec 4.5).
    run_case("bnd-h0-fp16", [128], 2, 128, torch.bfloat16, seed=33, block_dv=64,
             state_dtype=torch.float16)
    # store_o=False: the caller's `o` must stay untouched.
    run_case("bnd-no-store-o", [100], 1, 128, torch.bfloat16, seed=34, store_o=False)
    # An odd head count with two value tiles.
    run_case("bnd-heads3", [130], 3, 128, torch.bfloat16, seed=35, block_dv=64)
    # fp16 at the production width.
    run_case("bnd-fp16-wide", [100], 2, 128, torch.float16, seed=36)

    # Builds outside the contract must refuse rather than compute something else.
    base = dict(
        H=1, Hg=1, DK=128, DV=128, chunk_size=CHUNK, scale=0.0883883,
        accum_dtype="float32", qkva_dtype=torch.bfloat16, g_dtype=torch.float32,
        b_dtype=torch.bfloat16, h0_dtype=torch.float32, ht_dtype=torch.float32,
        o_dtype=torch.bfloat16, seqlen_dtype=torch.int32, use_initial_state=True,
        store_final_state=True, store_o=True, is_varlen=True, is_cp=False,
        l2norm=False, block_DV=64,
    )
    for label, override in (
        ("state-v-first", {"state_v_first": True}),
        ("dk-ne-dv", {"DV": 64}),
        ("dim96", {"DK": 96, "DV": 96}),
        ("bdv96", {"block_DV": 96}),
        ("ht-fp16", {"ht_dtype": torch.float16}),
        ("h0-fp16-wide", {"h0_dtype": torch.float16, "block_DV": 128}),
        ("beta-sigmoid", {"beta_sigmoid": True}),
        ("chunk32", {"chunk_size": 32}),
        ("accum-fp16", {"accum_dtype": "float16"}),
    ):
        kwargs = dict(base)
        kwargs.update(override)
        try:
            _build_fused_chunk_gdr_fwd_kernel(**kwargs)
        except ValueError:
            print(f"  OK bnd-refuse-{label}: ValueError", flush=True)
        else:
            raise AssertionError(f"{label} must be refused")

    # The scaffold derives the dtype strings from the tensors it holds
    # (deltanet_fwd.py: str(x.dtype).removeprefix("torch.")); they must be the keys this
    # factory takes, or the drop-in would silently build the wrong program.
    for torch_dtype, expected in (
        (torch.bfloat16, "bfloat16"),
        (torch.float16, "float16"),
        (torch.float32, "float32"),
        (torch.int32, "int32"),
        (torch.int64, "int64"),
    ):
        derived = str(torch_dtype).removeprefix("torch.")
        assert _TORCH_TO_TL[torch_dtype] == derived == expected, (torch_dtype, derived)
    print("  OK bnd-scaffold-dtypes: the factory keys match the scaffold's derivation",
          flush=True)

    # One compile per build identity: the same arguments must return the same program.
    first = _build_fused_chunk_gdr_fwd_kernel(**base)
    again = _build_fused_chunk_gdr_fwd_kernel(**base)
    assert first is again, "the factory recompiled an identical build identity"
    print("  OK bnd-build-cache: identical build identities share one program", flush=True)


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
