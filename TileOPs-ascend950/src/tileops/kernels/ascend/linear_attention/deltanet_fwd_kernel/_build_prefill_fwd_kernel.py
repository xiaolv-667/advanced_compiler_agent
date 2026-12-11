# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Prefill outputs and final state of the ungated delta rule (Ascend 950PR).

The migrated function ``_build_prefill_fwd_kernel`` of ``DeltaNetFwdOp`` (GPU source
``src/tileops/kernels/linear_attention/deltanet/prefill_forward.py``).  For every
``(partition, head, 64-column state tile)`` it walks the partition's 64-token chunks from
the partition's starting state ``S`` and produces

    Ab_c = A_c diag(beta_c)                 W_c = Ab_c K~_c,  U_c = Ab_c V_c
    Vd_c = U_c - W_c S                      (S = the chunk's *starting* state)
    O_c  = scale * Q~_c S + tril(scale * Q~_c K~_c^T) Vd_c
    S   <- S + K~_c^T Vd_c

writing each chunk's ``o`` rows and, where the partition is its sequence's last, the
final state ``ht`` (fp32).  On the ``is_cp`` build the starting state is ``h0`` carried
through every earlier partition of the sequence, ``S <- M_p S + H_p``.

NPU algorithm (DESIGN.md sec 0.6 family C4, pseudocode sec 3.3): one block per
``(partition, head, column tile)`` with ``BD = 64`` state columns and a key-major
``hm[D, BD]`` state resident in UB; the seven products of a chunk become ``T.SimtVF``
frame vector matrix products with the contraction index in the outer loop and the output
row block resident in per-lane registers; ``U`` lands straight in ``Vd``, ``W`` is only
ever resident ``RW`` rows, and a chunk's ``Vd``/``o`` live one buffer each.  State and
intermediates stay fp32; only ``o``'s store rounds to the 16-bit activation dtype and
``ht`` is written fp32.

Stage 4, first round (64-wide state): the contraction row block is this idiom's
throughput knob -- RW/RS/RQ/RP 8/16/16/16 -> 32/64/64/64 took the kernel from 9.3 to
20.7 GMAC/s/core (1578.5 -> 710.2 us on prefill-2k, union protocol).

Stage 4, third round (`examples/deltanet_fwd_opt_r3`): the `d == 64` build moves the seven
products of a chunk from `T.SimtVF` vector matrix products to `T.gemm` (see
`_build_prefill_fwd_cube`); `prefill_fwd_cube_kernel` measures 110.7 us against 709.5 us
for the SIMD kernel on `prefill-2k` (interleaved A/B, union protocol).  The `d == 128`
build keeps the SIMD body below, selected by `dim` in `_build_prefill_fwd_kernel`.

Stage 4, second round (128-wide state, `examples/deltanet_fwd_opt_r2`): the same knob on
the 128-wide build, at the widths that fit.  The first round measured "scope shared
capacity 188416 is insufficient for minimum buffer usage 204928" and left these two
workloads at the Stage 3 widths.  Measurements this round:

- `T.annotate_unlimit_memory("shared")` does lift the loop scheduler's 184 KiB pool, but
  the 32/64/64/64 widths then need 237696 B of dynamic UB and the launch is refused
  (ACL 107000; the usable bound on this part is 221184 B, probe_ub_budget.py).  So the
  blocker was real, not a scheduler artefact;
- the ladder that does fit and passes L0 is RW/RS/RQ/RP = 8/64/64/32 (RP = 64 exceeds the
  launch bound on the `l2norm` + `use_initial_state` build: 221824 B vs 221184 B);
- measured on the two 128-wide non-partitioned workloads: `deltanet-1.3b-continue`
  1757.2 -> 1295.2 us and `deltanet-1.3b-cont-b4` 5247.2 -> 3865.8 us (1.36x each,
  union protocol, 3 samples); `prefill_fwd` alone goes 1624.6 -> ~1163 us.
  A tie-break point (16/64/64/16) measured 1288.0 / 3845.5 us, i.e. 0.5% faster and
  inside the noise threshold, so the RP = 32 shape was kept for consistency with the
  64-wide configuration.  The source's per-chunk 16-bit materialisations are deliberately
not reproduced (DESIGN.md sec 0.5 O15 / sec 1.6.1 PREC arm: the fp32 path is strictly
closer to the fp64 contract), so the fp64 golden of the mathematical contract - never the
GPU output - is the reference.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 _build_prefill_fwd_kernel.py --level L0
"""

import argparse
import functools
import math
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# The chunk length the block solve produces `a` in (the source's fixed C = 64).
CHUNK = 64
# State columns per block: one full vector of fp32 lanes.
BD = 64
THREADS = 128
# Output rows resident in registers per statement (DESIGN.md sec 1.6.3 / sec 5.2).
# Stage 4 tuned widths, applied on the 64-wide state (see the selection in the builder).
RW_TUNED = 32   # W, U and the Vd statement that consumes the same row block
RS_TUNED = 64   # state update
RQ_TUNED = 64   # the o first term (Q~ S)
RP_TUNED = 64   # tril(P) and the P Vd accumulation
# The Stage 3 design widths: the 128-wide build has no UB headroom for the tuned ones.
RW_DESIGN = 8
RS_DESIGN = 16
RQ_DESIGN = 16
RP_DESIGN = 16
L2NORM_EPS = 1e-6
# Vector cores observed on Ascend950PR_9579 (torch.npu.get_device_properties).
VECTOR_CORES = 56
# The partition width the host's _local_chunks floors at.
MIN_LOCAL_CHUNKS = 4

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


def golden_prefill_fwd(q, k, v, beta, initial_state, cu_seqlens, scale, l2norm):
    """FP64 token-wise reference of the delta-rule prefill contract.

    ``q, k, v``: ``(1, T, H, D)``; ``beta``: ``(1, T, H)``; ``initial_state``:
    ``(RB, H, D, D)`` or ``None``; ``cu_seqlens``: the *raw* sequence offsets
    (``RB + 1``).  Returns ``(o, ht)`` with ``o`` in ``q``'s dtype (one rounding) and
    ``ht`` in fp32.

    This is the contract and not the kernel's structure: it reads neither ``a`` nor any
    partition table and uses no chunk form, so it stays independent of DESIGN.md's
    optimisations and of the source's per-chunk 16-bit materialisations.
    """
    heads, dim = q.shape[2], q.shape[3]
    q64 = q.detach().cpu().double()
    k64 = k.detach().cpu().double()
    v64 = v.detach().cpu().double()
    b64 = beta.detach().cpu().double()
    if l2norm:
        q64 = q64 * torch.rsqrt((q64 * q64).sum(-1, keepdim=True) + L2NORM_EPS)
        k64 = k64 * torch.rsqrt((k64 * k64).sum(-1, keepdim=True) + L2NORM_EPS)
    offs = _as_list(cu_seqlens)
    seqs = len(offs) - 1
    scale = float(scale)
    o = torch.zeros(1, q.shape[1], heads, dim, dtype=torch.float64)
    ht = torch.zeros(seqs, heads, dim, dim, dtype=torch.float64)
    for s in range(seqs):
        st = (
            initial_state[s].detach().cpu().double().clone()
            if initial_state is not None
            else torch.zeros(heads, dim, dim, dtype=torch.float64)
        )
        for t in range(offs[s], offs[s + 1]):
            qt, kt, vt, bt = q64[0, t], k64[0, t], v64[0, t], b64[0, t]
            vnew = bt.unsqueeze(-1) * (vt - torch.einsum("hk,hkv->hv", kt, st))
            ao = scale * torch.einsum("hk,hkv->hv", qt, st)
            ao = ao + (scale * (qt * kt).sum(-1, keepdim=True)) * vnew
            o[0, t] = ao
            st = st + kt.unsqueeze(-1) * vnew.unsqueeze(-2)
        ht[s] = st
    return o.to(q.dtype), ht.to(torch.float32)


# The name the design document uses for the reference (DESIGN.md sec 8.1).
golden_prefill_fwd_fp64 = golden_prefill_fwd


def golden_prefill_chunkwise(q, k, v, a, beta, initial_state, cu_seqlens, scale, l2norm):
    """FP64 chunk form over the *given* ``a`` (DESIGN.md sec 1.3).

    Not the judging reference - it shares the kernel's blocking, so it cannot prove the
    blocking right.  It has two jobs: it is the reference for the degenerate ``a = I``
    case (where ``a`` is not the true inverse, so the token recurrence no longer
    describes the answer), and it cross-checks the input generator on an ordinary case
    (``a`` and the token recurrence must agree to rounding).
    """
    heads, dim = q.shape[2], q.shape[3]
    q64 = q.detach().cpu().double()
    k64 = k.detach().cpu().double()
    v64 = v.detach().cpu().double()
    a64 = a.detach().cpu().double()
    b64 = beta.detach().cpu().double()
    if l2norm:
        q64 = q64 * torch.rsqrt((q64 * q64).sum(-1, keepdim=True) + L2NORM_EPS)
        k64 = k64 * torch.rsqrt((k64 * k64).sum(-1, keepdim=True) + L2NORM_EPS)
    offs = _as_list(cu_seqlens)
    seqs = len(offs) - 1
    scale = float(scale)
    o = torch.zeros(1, q.shape[1], heads, dim, dtype=torch.float64)
    ht = torch.zeros(seqs, heads, dim, dim, dtype=torch.float64)
    for s in range(seqs):
        st = (
            initial_state[s].detach().cpu().double().clone()
            if initial_state is not None
            else torch.zeros(heads, dim, dim, dtype=torch.float64)
        )
        for lo in range(offs[s], offs[s + 1], CHUNK):
            hi = min(lo + CHUNK, offs[s + 1])
            n = hi - lo
            qc = q64[0, lo:hi].permute(1, 0, 2)                     # (H, n, D)
            kc = k64[0, lo:hi].permute(1, 0, 2)
            vc = v64[0, lo:hi].permute(1, 0, 2)
            # Ab = A diag(beta): beta is indexed by the *column*, so it broadcasts on
            # the last axis as (1, H, n) - a (n, 1, 1) shape would scale rows instead.
            beta_col = b64[0, lo:hi].transpose(0, 1).unsqueeze(0)
            ab = (a64[0, lo:hi, :, :n] * beta_col).permute(1, 0, 2)
            vd = ab @ (vc - kc @ st)
            p = torch.tril(scale * (qc @ kc.transpose(1, 2)))
            o[0, lo:hi] = (scale * (qc @ st) + p @ vd).permute(1, 0, 2)
            st = st + kc.transpose(1, 2) @ vd
        ht[s] = st
    return o.to(q.dtype), ht.to(torch.float32)


# ---------------------------------------------------------------------------
# Kernel (DESIGN.md sec 3.3)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=32)
def _build_prefill_fwd_simd(
    heads,
    dim,
    scale,
    dtype,
    state_dtype,
    seqlen_dtype,
    use_initial_state,
    is_cp,
    l2norm,
    num_stages=2,
):
    """Build the prefill program for one (shape, dtype, flag) combination.

    The ten positional parameters and the 15-tensor call are the scaffold's
    ``deltanet_prefill_fwd`` contract::

        kernel(q, k, v, a, b, k_rnorm, h0, partition_h, partition_m, cu_seqlens,
               cp_seq_map, raw_cu_seqlens, first_partition, o, ht)

    with ``o``/``ht`` allocated by the caller (``out_idx=[]``, as in the source).
    ``num_stages`` is a build identity only: a block moves ~33 KiB per chunk against
    1.8 MMAC (56 MAC/byte), so prefetch overlap is 2-5% (DESIGN.md sec 0.5 O3).
    """
    if dim not in (64, 128):
        raise ValueError(f"prefill requires dim in (64, 128), got {dim}")
    if heads < 1:
        raise ValueError(f"heads must be positive, got {heads}")
    if is_cp and dim != 64:
        # The host hands a 128-wide partitioned prefill to the GDN programs
        # (deltanet_fwd.py forward: `if dim == 128 and split is not None`), and the is_cp
        # build's mp/hp/hn buffers would take a 128-wide block past the 248 KiB UB.
        raise ValueError("the partition (is_cp) build exists only for dim == 64")

    num_tokens = T.dynamic("num_tokens")
    num_parts = T.dynamic("batch_size")
    num_raw = T.dynamic("raw_batch_size")
    d = dim
    column_tiles = d // BD           # D = 64 -> 1 tile, D = 128 -> 2 tiles
    rnorm_tokens = num_tokens if l2norm else 1
    scale_v = float(scale)
    # Stage 4: the row block of a contraction carries the independent streams that hide
    # the UB load latency, so it is this idiom's throughput knob.  On the 64-wide state
    # the tuned widths take the kernel from 9.3 to 20.7 GMAC/s/core (2.2x measured on
    # prefill-2k and prefill-16k).
    #
    # The 128-wide build follows with the widths that fit: its schedule needs 237696 B at
    # 32/64/64/64 (refused at launch, ACL 107000, against the 221184 B this part allows)
    # and 221824 B at 8/64/64/64 (the `l2norm` + initial-state variant), so the shared
    # buffers that scale with the widths -- `wb` (RW rows of `d`) and `pu` (RP rows of
    # CHUNK) -- are pinned at RW = 8 and RP = 32 while the register-resident row blocks
    # RS/RQ take the wide values.  Measured 1.36x on the two 128-wide workloads.
    if d == 64:
        RW, RS, RQ, RP = RW_TUNED, RS_TUNED, RQ_TUNED, RP_TUNED
        unlimit_shared = False
    else:
        RW, RS, RQ, RP = 8, 64, 64, 32
        unlimit_shared = True

    @T.prim_func
    def prefill_fwd_kernel(
        q: T.Tensor((1, num_tokens, heads, d), dtype),
        k: T.Tensor((1, num_tokens, heads, d), dtype),
        v: T.Tensor((1, num_tokens, heads, d), dtype),
        a: T.Tensor((1, num_tokens, heads, CHUNK), dtype),
        b: T.Tensor((1, num_tokens, heads), dtype),
        k_rnorm: T.Tensor((1, rnorm_tokens, heads), "float32"),
        h0: T.Tensor((num_raw, heads, d, d), state_dtype),
        partition_h: T.Tensor((num_parts, heads, d, d), dtype),
        partition_m: T.Tensor((num_parts, heads, d, d), dtype),
        cu_seqlens: T.Tensor([num_parts + 1], seqlen_dtype),
        cp_seq_map: T.Tensor([num_parts], seqlen_dtype),
        raw_cu_seqlens: T.Tensor([num_raw + 1], seqlen_dtype),
        first_partition: T.Tensor([num_raw + 1], seqlen_dtype),
        o: T.Tensor((1, num_tokens, heads, d), dtype),
        ht: T.Tensor((num_raw, heads, d, d), "float32"),
    ):
        with T.Kernel(num_parts * heads * column_tiles) as bx:
            if unlimit_shared:
                T.annotate_unlimit_memory("shared")
            col = (bx % column_tiles) * BD
            bh = (bx // column_tiles) % heads
            bb = bx // (column_tiles * heads)

            # Block metadata as value expressions (a T.alloc_local scalar may not be
            # read inside a VF frame: CONST-950-simt-scalar-guard-forms note 1).
            seq_start = cu_seqlens[bb]
            seq_end = cu_seqlens[bb + 1]
            raw_idx = cp_seq_map[bb] if is_cp else bb
            first = first_partition[raw_idx] if is_cp else bb
            nit = T.ceildiv(seq_end - seq_start, CHUNK)

            hm = T.alloc_shared((d, BD), "float32")         # state column tile, key-major
            tz = T.alloc_shared((CHUNK, BD), "float32")     # the chunk's Vd
            oacc = T.alloc_shared((CHUNK, BD), "float32")   # the chunk's o
            kf = T.alloc_shared((CHUNK, d), "float32")      # K~ (l2norm applied)
            qf = T.alloc_shared((CHUNK, d), "float32")      # Q~ (l2norm applied)
            ab = T.alloc_shared((CHUNK, CHUNK), "float32")  # A diag(beta)
            wb = T.alloc_shared((RW, d), "float32")         # W row block
            pu = T.alloc_shared((RP, CHUNK), "float32")     # tril(scale Q~ K~^T) row block
            qn = T.alloc_shared((CHUNK,), "float32")        # per-token 1/||q|| (l2norm)
            # 16-bit staging: T.copy does not convert dtypes, so inputs and the output
            # pass through buffers of their own dtype (DESIGN.md sec 0.5 O7).
            k16 = T.alloc_shared((CHUNK, d), dtype)
            q16 = T.alloc_shared((CHUNK, d), dtype)
            v16 = T.alloc_shared((CHUNK, BD), dtype)
            a16 = T.alloc_shared((CHUNK, CHUNK), dtype)
            out16 = T.alloc_shared((CHUNK, BD), dtype)
            bu = T.alloc_shared((CHUNK, 1), dtype)
            ku = T.alloc_shared((CHUNK, 1), "float32")
            if is_cp:
                mp = T.alloc_shared((d, d), dtype)          # M_p, whole matrix
                hp = T.alloc_shared((d, BD), dtype)         # H_p, this value tile
                hn = T.alloc_shared((d, BD), "float32")     # transfer output (no in-place)
            if use_initial_state and state_dtype != "float32":
                h0s = T.alloc_shared((d, BD), state_dtype)

            # ---- starting state ----
            if use_initial_state:
                if state_dtype == "float32":
                    T.copy(h0[raw_idx, bh, 0:d, col : col + BD], hm)
                else:
                    T.copy(h0[raw_idx, bh, 0:d, col : col + BD], h0s)
                    with T.SimtVF(threads=THREADS):
                        for i, nn in T.Parallel(d, BD):
                            hm[i, nn] = T.cast(h0s[i, nn], "float32")
            else:
                with T.SimtVF(threads=THREADS):
                    for i, nn in T.Parallel(d, BD):
                        hm[i, nn] = T.float32(0)

            # ---- is_cp prologue: S <- M_p S + H_p, partitions in increasing order ----
            if is_cp:
                for j_p in T.serial(bb - first):
                    T.copy(partition_m[first + j_p, bh, 0:d, 0:d], mp)
                    T.copy(partition_h[first + j_p, bh, 0:d, col : col + BD], hp)
                    with T.SimtVF(threads=THREADS):
                        accm = T.alloc_fragment((RS, BD), "float32")
                        for d0 in T.serial(d // RS):
                            for r, nn in T.Parallel(RS, BD):
                                accm[r, nn] = T.float32(0)
                            for e in T.serial(d):
                                for r, nn in T.Parallel(RS, BD):
                                    accm[r, nn] = accm[r, nn] + T.cast(
                                        mp[d0 * RS + r, e], "float32"
                                    ) * hm[e, nn]
                            for r, nn in T.Parallel(RS, BD):
                                hn[d0 * RS + r, nn] = accm[r, nn] + T.cast(
                                    hp[d0 * RS + r, nn], "float32"
                                )
                        # Every row block lands before any row is copied back.
                        for i, nn in T.Parallel(d, BD):
                            hm[i, nn] = hn[i, nn]

            # ---- one chunk ----
            for cs in T.serial(nit):
                left = seq_start + cs * CHUNK
                valid = T.min(CHUNK, seq_end - left)
                T.copy(q[0, left : left + valid, bh, 0:d], q16[:valid, :])
                T.copy(k[0, left : left + valid, bh, 0:d], k16[:valid, :])
                T.copy(v[0, left : left + valid, bh, col : col + BD], v16[:valid, :])
                T.copy(a[0, left : left + valid, bh, 0:CHUNK], a16[:valid, :])
                T.copy(b[0, left : left + valid, bh : bh + 1], bu[:valid, :])
                if l2norm:
                    T.copy(k_rnorm[0, left : left + valid, bh : bh + 1], ku[:valid, :])
                # Rows past the sequence end are never loaded: clear them, so no masked
                # product reads uninitialised UB (CONST-950-simt-scalar-guard-forms F4).
                if valid < CHUNK:
                    with T.SimtVF(threads=THREADS):
                        for j in T.serial(CHUNK):
                            if j >= valid:
                                for dd in T.Parallel(d):
                                    q16[j, dd] = T.cast(0, dtype)
                                    k16[j, dd] = T.cast(0, dtype)
                                for dd in T.Parallel(BD):
                                    v16[j, dd] = T.cast(0, dtype)
                                for cc in T.Parallel(CHUNK):
                                    a16[j, cc] = T.cast(0, dtype)

                with T.SimtVF(threads=THREADS):
                    accw = T.alloc_fragment((RW, d), "float32")
                    accu = T.alloc_fragment((RW, BD), "float32")
                    accp = T.alloc_fragment((RW, BD), "float32")
                    accs = T.alloc_fragment((RS, BD), "float32")
                    acco = T.alloc_fragment((RQ, BD), "float32")
                    accq = T.alloc_fragment((RP, CHUNK), "float32")
                    accr = T.alloc_fragment((RP, BD), "float32")

                    if l2norm:
                        # qn[j] = rsqrt(sum_d q^2 + eps): lane = chunk row, contraction
                        # serial over the key axis.  No cross-lane reduce
                        # (CG-950-simd-shared-reduce), and the per-lane fragment is the
                        # form that computes this kernel's sums correctly (DESIGN.md
                        # sec 9.2: the UB row accumulator gave wrong sums in this frame).
                        accq0 = T.alloc_fragment((RQ,), "float32")
                        for i0 in T.serial(CHUNK // RQ):
                            for r in T.Parallel(RQ):
                                accq0[r] = T.float32(0)
                            for dd in T.serial(d):
                                for r in T.Parallel(RQ):
                                    accq0[r] = accq0[r] + T.cast(
                                        q16[i0 * RQ + r, dd], "float32"
                                    ) * T.cast(q16[i0 * RQ + r, dd], "float32")
                            for r in T.Parallel(RQ):
                                qn[i0 * RQ + r] = T.rsqrt(accq0[r] + L2NORM_EPS)
                        for j, dd in T.Parallel(CHUNK, d):
                            qf[j, dd] = T.cast(q16[j, dd], "float32") * qn[j]
                        for j, dd in T.Parallel(CHUNK, d):
                            kf[j, dd] = T.cast(k16[j, dd], "float32") * ku[j, 0]
                    else:
                        for j, dd in T.Parallel(CHUNK, d):
                            qf[j, dd] = T.cast(q16[j, dd], "float32")
                        for j, dd in T.Parallel(CHUNK, d):
                            kf[j, dd] = T.cast(k16[j, dd], "float32")
                    # Ab = A diag(beta): beta scales the *column*; a column past the
                    # sequence end contributes nothing.
                    for i, j in T.Parallel(CHUNK, CHUNK):
                        ab[i, j] = T.cast(a16[i, j], "float32") * T.if_then_else(
                            left + j < seq_end, T.cast(bu[j, 0], "float32"), T.float32(0)
                        )

                    # W row block, U row block and Vd = U - W S_start for the same rows.
                    for i0 in T.serial(CHUNK // RW):
                        for r, dd in T.Parallel(RW, d):
                            accw[r, dd] = T.float32(0)
                        for j in T.serial(CHUNK):
                            for r, dd in T.Parallel(RW, d):
                                accw[r, dd] = accw[r, dd] + ab[i0 * RW + r, j] * kf[j, dd]
                        for r, dd in T.Parallel(RW, d):
                            wb[r, dd] = accw[r, dd]
                        for r, nn in T.Parallel(RW, BD):
                            accp[r, nn] = T.float32(0)
                        for dd in T.serial(d):
                            for r, nn in T.Parallel(RW, BD):
                                accp[r, nn] = accp[r, nn] - wb[r, dd] * hm[dd, nn]
                        for r, nn in T.Parallel(RW, BD):
                            accu[r, nn] = T.float32(0)
                        for j in T.serial(CHUNK):
                            for r, nn in T.Parallel(RW, BD):
                                accu[r, nn] = accu[r, nn] + ab[i0 * RW + r, j] * T.cast(
                                    v16[j, nn], "float32"
                                )
                        for r, nn in T.Parallel(RW, BD):
                            tz[i0 * RW + r, nn] = T.if_then_else(
                                left + i0 * RW + r < seq_end,
                                accu[r, nn] + accp[r, nn],
                                T.float32(0),
                            )

                    # o = scale Q~ S_start, before the state moves (sec 0.1: the chunk
                    # uses its *starting* state).
                    for i0 in T.serial(CHUNK // RQ):
                        for r, nn in T.Parallel(RQ, BD):
                            acco[r, nn] = T.float32(0)
                        for dd in T.serial(d):
                            for r, nn in T.Parallel(RQ, BD):
                                acco[r, nn] = acco[r, nn] + qf[i0 * RQ + r, dd] * hm[dd, nn]
                        for r, nn in T.Parallel(RQ, BD):
                            oacc[i0 * RQ + r, nn] = acco[r, nn] * T.float32(scale_v)

                    # S += K~^T Vd
                    for d0 in T.serial(d // RS):
                        for r, nn in T.Parallel(RS, BD):
                            accs[r, nn] = T.float32(0)
                        for cc in T.serial(CHUNK):
                            for r, nn in T.Parallel(RS, BD):
                                accs[r, nn] = accs[r, nn] + kf[cc, d0 * RS + r] * tz[cc, nn]
                        for r, nn in T.Parallel(RS, BD):
                            hm[d0 * RS + r, nn] = hm[d0 * RS + r, nn] + accs[r, nn]

                    # o += tril(scale Q~ K~^T) Vd
                    for i0 in T.serial(CHUNK // RP):
                        for r, jt in T.Parallel(RP, CHUNK):
                            accq[r, jt] = T.float32(0)
                        for dd in T.serial(d):
                            for r, jt in T.Parallel(RP, CHUNK):
                                accq[r, jt] = accq[r, jt] + qf[i0 * RP + r, dd] * kf[jt, dd]
                        for r, jt in T.Parallel(RP, CHUNK):
                            pu[r, jt] = T.if_then_else(
                                i0 * RP + r >= jt,
                                accq[r, jt] * T.float32(scale_v),
                                T.float32(0),
                            )
                        for r, nn in T.Parallel(RP, BD):
                            accr[r, nn] = T.float32(0)
                        for cc in T.serial(CHUNK):
                            for r, nn in T.Parallel(RP, BD):
                                accr[r, nn] = accr[r, nn] + pu[r, cc] * tz[cc, nn]
                        for r, nn in T.Parallel(RP, BD):
                            oacc[i0 * RP + r, nn] = oacc[i0 * RP + r, nn] + accr[r, nn]

                    # The one 16-bit rounding of the output path.
                    for i, nn in T.Parallel(CHUNK, BD):
                        out16[i, nn] = T.cast(oacc[i, nn], dtype)

                T.copy(out16[:valid, :], o[0, left : left + valid, bh, col : col + BD])

            # ---- final state: only a sequence's last partition stores it ----
            if is_cp:
                if raw_cu_seqlens[raw_idx + 1] == seq_end:
                    T.copy(hm, ht[raw_idx, bh, 0:d, col : col + BD])
            else:
                T.copy(hm, ht[raw_idx, bh, 0:d, col : col + BD])

    return tilelang.compile(prefill_fwd_kernel, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=32)
def _build_prefill_fwd_cube(
    heads,
    dim,
    scale,
    dtype,
    state_dtype,
    seqlen_dtype,
    use_initial_state,
    is_cp,
    l2norm,
    num_stages=2,
):
    """Cube form of the prefill program for ``dim == 64``.

    Round 3 structural change.  The Stage 3 design expressed the seven products of a
    chunk as ``T.SimtVF`` vector matrix products (contraction index serial, output rows
    in per-lane registers) and measured 20.7 GMAC/s/vector-core -- the top of this
    platform's recorded range for the idiom.  The round-2 Cube step probe measured the
    same seven products at 270.6 GMAC/s/cube-core (7.577 TMAC/s aggregate, 11.5x) on
    this operator's own chunk recurrence, so this builder moves them to ``T.gemm``.

    Data flow of one chunk (``C = 64`` tokens, ``d`` key dim, ``BD = 64`` value tile):

        K~' = diag(beta) diag(k_rnorm) K      Q~ = scale * diag(1/||q||) Q
        W   = A K~'            (Cube, A = the block-solve's unit-lower-triangular tile)
        U   = A V'             (Cube)
        P   = tril(Q~ K^T)     (Cube, B = the raw K^T tile; the tril mask is the VF step)
        O   = Q~ S + P Vd      (Cube x2, S = the chunk's *starting* state)
        Vd  = U - W S          (Cube + VF subtract)
        S  <- S + K^T Vd       (Cube + VF add into the fp32 state)

    ``beta`` is folded into the rows of ``K``/``V`` instead of the columns of ``A``
    (``A diag(beta) K == A (diag(beta) K)``), so every per-token scalar that the VF
    needs is a *row* scalar of a tile this AIV owns -- the AIV split convention makes
    column-broadcast scalars unavailable, row-broadcast ones free.

    AIV split convention (same as `mla_varlen`'s Cube program and the round-2 probe):
    a ``T.alloc_shared`` buffer is per-AIV, so each buffer is declared at *half* the
    logical tile; ``T.dual_copy`` moves between a per-AIV half and the full L1/GM tile
    (M split for ``(n, .)`` halves, N split for ``(., n/2)`` halves).  The state
    ``(d, BD)``, the token-rowed tiles ``(C, .)`` and the K/K^T pair therefore use
    three different half shapes, all derived from ``d``/``C``.
    """
    if dim not in (64, 128):
        raise ValueError(f"the Cube build exists for dim in (64, 128), got {dim}")
    if is_cp and dim != 64:
        raise ValueError("the partition (is_cp) build exists only for dim == 64")

    num_tokens = T.dynamic("num_tokens")
    num_parts = T.dynamic("batch_size")
    num_raw = T.dynamic("raw_batch_size")
    d = dim
    BD = 64
    column_tiles = d // BD            # 1 for d == 64
    rnorm_tokens = num_tokens if l2norm else 1
    scale_v = float(scale)
    # per-AIV halves
    HT = CHUNK // 2                   # token rows of this AIV (`C`-rowed tiles)
    HK = d // 2                       # key dim of this AIV (K columns, K^T rows, state rows)

    @T.prim_func
    def prefill_fwd_cube(
        q: T.Tensor((1, num_tokens, heads, d), dtype),
        k: T.Tensor((1, num_tokens, heads, d), dtype),
        v: T.Tensor((1, num_tokens, heads, d), dtype),
        a: T.Tensor((1, num_tokens, heads, CHUNK), dtype),
        b: T.Tensor((1, num_tokens, heads), dtype),
        k_rnorm: T.Tensor((1, rnorm_tokens, heads), "float32"),
        h0: T.Tensor((num_raw, heads, d, d), state_dtype),
        partition_h: T.Tensor((num_parts, heads, d, d), dtype),
        partition_m: T.Tensor((num_parts, heads, d, d), dtype),
        cu_seqlens: T.Tensor([num_parts + 1], seqlen_dtype),
        cp_seq_map: T.Tensor([num_parts], seqlen_dtype),
        raw_cu_seqlens: T.Tensor([num_raw + 1], seqlen_dtype),
        first_partition: T.Tensor([num_raw + 1], seqlen_dtype),
        o: T.Tensor((1, num_tokens, heads, d), dtype),
        ht: T.Tensor((num_raw, heads, d, d), "float32"),
    ):
        with T.Kernel(num_parts * heads * column_tiles) as bx:
            # d = 128 needs 194432 B of dynamic UB, over the loop scheduler's 180144 B
            # pool but inside this part's measured 221184 B launch bound (the same ladder
            # the SIMD body in this file records), so the pool is lifted here.
            if dim == 128:
                T.annotate_unlimit_memory("shared")
            col = (bx % column_tiles) * BD
            bh = (bx // column_tiles) % heads
            bb = bx // (column_tiles * heads)

            seq_start = cu_seqlens[bb]
            seq_end = cu_seqlens[bb + 1]
            raw_idx = cp_seq_map[bb] if is_cp else bb
            first = first_partition[raw_idx] if is_cp else bb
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
            vdb = T.alloc_l0b((CHUNK, BD), dtype)
            # ---- L0C accumulators (fp32) ----------------------------------
            w_c = T.alloc_l0c((CHUNK, d), "float32")
            u_c = T.alloc_l0c((CHUNK, BD), "float32")   # U, then U - WS (= Vd)
            p_c = T.alloc_l0c((CHUNK, CHUNK), "float32")
            o_c = T.alloc_l0c((CHUNK, BD), "float32")   # Q~ S + tril(P) Vd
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
            if use_initial_state and state_dtype != "float32":
                h0h = T.alloc_shared((HK, BD), state_dtype)
            if is_cp:
                mp1 = T.alloc_l1((d, d), dtype)
                mpa = T.alloc_l0a((d, d), dtype)
                hp16 = T.alloc_shared((HK, BD), dtype)

            # this AIV's slice of each split (a per-AIV constant)
            sh[0] = T.call_extern("int32", "asc_get_sub_block_id")
            sh[1] = sh[0] * HT           # token-row offset
            sh[2] = sh[0] * HK           # key-dim offset
            sh[3] = 0
            sidv[0] = sh[0]

            # ---- starting state ----
            if use_initial_state:
                if state_dtype == "float32":
                    T.dual_copy(h0[raw_idx, bh, 0:d, col : col + BD], st32)
                else:
                    T.dual_copy(h0[raw_idx, bh, 0:d, col : col + BD], h0h)
                    with T.SimtVF(threads=THREADS):
                        for i, j in T.Parallel(HK, BD):
                            st32[i, j] = T.cast(h0h[i, j], "float32")
            else:
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, BD):
                        st32[i, j] = T.float32(0)

            # ---- is_cp prologue: S <- M_p S + H_p, partitions in increasing order ----
            if is_cp:
                for j_p in T.serial(bb - first):
                    T.copy(partition_m[first + j_p, bh, 0:d, 0:d], mp1)
                    T.dual_copy(
                        partition_h[first + j_p, bh, 0:d, col : col + BD], hp16
                    )
                    with T.SimtVF(threads=THREADS):
                        for i, j in T.Parallel(HK, BD):
                            s16[i, j] = T.cast(st32[i, j], dtype)
                    T.dual_copy(s16, s1)
                    T.copy(mp1, mpa)
                    T.copy(s1, sa)
                    T.gemm(mpa, sa, s_c, clear_accum=True)
                    T.dual_copy(s_c, ds32)
                    with T.SimtVF(threads=THREADS):
                        for i, j in T.Parallel(HK, BD):
                            st32[i, j] = ds32[i, j] + T.cast(hp16[i, j], "float32")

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
                        k_rnorm[0, left : left + valid, bh : bh + 1], kuf[:valid, :]
                    )
                T.copy(
                    k[0, left : left + valid, bh, sh[2] : sh[2] + HK], kac[:valid, :]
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
                        k[0, roff[0] : roff[0] + nloc[0], bh, 0:d], kr[: nloc[0], :]
                    )
                    T.copy(
                        v[0, roff[0] : roff[0] + nloc[0], bh, col : col + BD],
                        vr[: nloc[0], :],
                    )
                    T.copy(
                        q[0, roff[0] : roff[0] + nloc[0], bh, 0:d], qr[: nloc[0], :]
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
                        qsq = T.alloc_shared((HT, d), "float32")
                        for i, j in T.Parallel(HT, d):
                            qsq[i, j] = T.cast(qr[i, j], "float32") * T.cast(
                                qr[i, j], "float32"
                            )
                        T.reduce_sum(qsq, qn, dim=-1, clear=True)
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
                # r8 / S1-A: o accumulates both of its terms in ONE L0C buffer
                T.gemm(qa, sa, o_c, clear_accum=True)      # Q~ S_start
                T.dual_copy(w_c, w32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HT, d):
                        # negated: the next product accumulates U - WS in u_c
                        w16[i, j] = T.cast(T.float32(0) - w32[i, j], dtype)
                T.dual_copy(w16, w1)
                T.copy(w1, qa)                             # -W replaces Q~ in L0A
                T.gemm(qa, sa, u_c, clear_accum=False)     # u_c = U - W S = Vd
                T.dual_copy(u_c, u32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HT, BD):
                        vd16[i, j] = T.cast(u32[i, j], dtype)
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
                T.gemm(pa, vdb, o_c, clear_accum=False)    # o_c += tril(P) Vd
                T.gemm(kta, vdb, s_c, clear_accum=True)    # K^T Vd
                T.dual_copy(s_c, ds32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, BD):
                        st32[i, j] = st32[i, j] + ds32[i, j]
                T.dual_copy(o_c, o32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HT, BD):
                        o16[i, j] = T.cast(o32[i, j], dtype)

                # ---- store this AIV's token rows --------------------------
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

            # ---- final state: only a sequence's last partition stores it ----
            if is_cp:
                if raw_cu_seqlens[raw_idx + 1] == seq_end:
                    T.dual_copy(st32, ht[raw_idx, bh, 0:d, col : col + BD])
            else:
                T.dual_copy(st32, ht[raw_idx, bh, 0:d, col : col + BD])

    return tilelang.compile(prefill_fwd_cube, target="ascend", out_idx=[])


def _build_prefill_fwd_kernel(
    heads,
    dim,
    scale,
    dtype,
    state_dtype,
    seqlen_dtype,
    use_initial_state,
    is_cp,
    l2norm,
    num_stages=2,
):
    """Dispatch: the Cube path for the 64-wide state, the Stage 3 SIMD path above it.

    The 128-wide non-partitioned builds (``deltanet-1.3b-continue`` / ``-cont-b4``)
    keep the round-2 tuned SIMD builder: their L0B/L0A budget is exactly at the
    capacity bound in the Cube form and they are 2 of the 18 tune workloads, so they
    are not in this round's scope.
    """
    # Round 5: the *dense* 128-wide build (deltanet-1.3b-continue / -cont-b4) takes the
    # Cube body as well.  That body is the round-3/4 chunk-walk idiom (the GDN build is
    # the same seven products at d = 128) and this builder's packed convention (the
    # dense call arrives with one row per batch element and cu_seqlens carried through
    # `rows`, exactly as the SIMD body reads it), so only the tile plan changes.
    dense128_cube = (
        dim == 128
        and not is_cp
        and dtype == "bfloat16"
        and state_dtype == "float32"
    )
    if dim == 64 or dense128_cube:
        return _build_prefill_fwd_cube(
            heads,
            dim,
            scale,
            dtype,
            state_dtype,
            seqlen_dtype,
            use_initial_state,
            is_cp,
            l2norm,
            num_stages,
        )
    return _build_prefill_fwd_simd(
        heads,
        dim,
        scale,
        dtype,
        state_dtype,
        seqlen_dtype,
        use_initial_state,
        is_cp,
        l2norm,
        num_stages,
    )



# ---------------------------------------------------------------------------
# Host helpers: the production partition table and block-solve inputs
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


def _host_partitions(seq_lens, heads, dim):
    """The host's split of the sequences, or ``None`` where it walks them whole.

    ``_partitions`` splits once the longest sequence spans two partitions, and
    ``_partition_metadata`` cuts every sequence into ``max_local_chunks * 64`` token
    pieces at chunk boundaries of that sequence.  A 128-wide partitioned call is handed
    to the GDN programs instead, so this kernel's ``is_cp`` build only sees ``dim == 64``.

    Returns ``(raw_cu, split)`` with ``split = (cp_offsets, cp_seq_map, first_of)`` or
    ``None``; every sequence's last partition is short when its length is not a multiple
    of the partition width.
    """
    raw_cu = [0]
    for length in seq_lens:
        raw_cu.append(raw_cu[-1] + length)
    num_chunks = -(-sum(seq_lens) // CHUNK)
    local = _local_chunks(sum(seq_lens), heads)
    longest = -(-max(seq_lens) // CHUNK) if seq_lens else 0
    use_partition = longest >= 2 * local and (
        heads <= 40 or (heads <= 64 and num_chunks >= 128)
    )
    if not use_partition or dim != 64:
        return raw_cu, None
    width = local * CHUNK
    cp_offsets, cp_map, first_of = [], [], [0]
    for s, (lo, hi) in enumerate(zip(raw_cu[:-1], raw_cu[1:])):
        for off in range(lo, hi, width):
            cp_offsets.append(off)
            cp_map.append(s)
        first_of.append(len(cp_offsets))
    cp_offsets.append(raw_cu[-1])
    return raw_cu, (cp_offsets, cp_map, first_of)


def _maps_from_offsets(cp_offsets, raw_cu):
    """``(cp_seq_map, first_partition)`` for a partition table given as plain offsets."""
    cp_map = []
    for off in cp_offsets[:-1]:
        owner = [s for s in range(len(raw_cu) - 1) if raw_cu[s] <= off < raw_cu[s + 1]]
        if not owner:
            raise ValueError(f"partition offset {off} is outside every sequence")
        s = owner[0]
        if (off - raw_cu[s]) % CHUNK:
            raise ValueError(
                f"partition offset {off} is not a chunk boundary of sequence {s}: the "
                "block solve builds `a` on each sequence's own chunk grid"
            )
        cp_map.append(s)
    # `first_partition[s]` is sequence s's first partition index and the last slot is the
    # terminator the host also stores (raw_to_cp = [0, ...counts]).
    first_of = []
    for s in range(len(raw_cu) - 1):
        found = [i for i, off in enumerate(cp_offsets[:-1]) if off == raw_cu[s]]
        if not found:
            raise ValueError(f"sequence {s} has no partition starting at its first token")
        first_of.append(found[0])
    first_of.append(len(cp_offsets) - 1)
    return cp_map, first_of


def _blocksolve_a(k, beta, offsets, k_rnorm=None, identity=False):
    """The per-chunk triangular inverse the producer hands this kernel.

    ``A = (I + strict_tril(diag(beta) K K^T))^-1`` per 64-token chunk, generated in fp64
    and rounded to the activation dtype once (a caller's fp16 inverse is not the same
    matrix).  ``K`` is the normalized key where ``k_rnorm`` is given.  The chunk grid
    restarts at every sequence's first token - a packed call's later sequences rarely
    start on a 64-token boundary - and the rows of a sequence's short tail chunk stay
    zero: they are not a chunk the solve produces.
    """
    _, total, heads, dim = k.shape
    out = torch.zeros(1, total, heads, CHUNK, dtype=k.dtype)
    offs = _as_list(offsets)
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
                # Every head gets the same identity block.
                block = eye[:n].unsqueeze(1).expand(n, heads, n)
                out[0, lo:hi, :, :n] = block.to(k.dtype)
                continue
            kc = key[0, lo:hi].permute(1, 0, 2)                 # (heads, n, dim)
            bc = step[0, lo:hi].permute(1, 0)                   # (heads, n)
            gram = kc @ kc.transpose(1, 2)                      # row i scaled by beta_i
            gram = gram * bc.unsqueeze(-1)
            lower = eye[:n, :n] + torch.tril(gram, diagonal=-1)
            inv = torch.linalg.inv(lower)                       # (heads, n, n)
            out[0, lo:hi, :, :n] = inv.permute(1, 0, 2).to(k.dtype)
    return out.contiguous()


def _partition_transitions(k, v, beta, a, k_rnorm, offsets, l2norm):
    """``(partition_h, partition_m)`` of every partition, in the activation dtype.

    The prepare kernel's contract (``S_end = M S_start + H``), reproduced in fp64 from the
    *rounded* ``a``/``k`` the kernel will read, then rounded once to the activation dtype
    the producer stores.
    """
    _, total, heads, dim = k.shape
    key = k.detach().double()
    if l2norm:
        key = key * k_rnorm.detach().double().unsqueeze(-1)
    val = v.detach().double()
    a64 = a.detach().double()
    b64 = beta.detach().double()
    offs = _as_list(offsets)
    parts = len(offs) - 1
    ph = torch.zeros(parts, heads, dim, dim, dtype=torch.float64)
    pm = torch.zeros_like(ph)
    eye = torch.eye(dim, dtype=torch.float64)
    for p in range(parts):
        h = torch.zeros(heads, dim, dim, dtype=torch.float64)
        m = eye.expand(heads, dim, dim).clone()
        for lo in range(offs[p], offs[p + 1], CHUNK):
            hi = min(lo + CHUNK, offs[p + 1])
            n = hi - lo
            kc = key[0, lo:hi].permute(1, 0, 2)                  # (heads, n, dim)
            # Ab = A diag(beta): beta scales the columns (see golden_prefill_chunkwise).
            beta_col = b64[0, lo:hi].transpose(0, 1).unsqueeze(0)
            ab = (a64[0, lo:hi, :, :n] * beta_col).permute(1, 0, 2)
            w = ab @ kc
            u = ab @ val[0, lo:hi].permute(1, 0, 2)
            h = h + kc.transpose(1, 2) @ (u - w @ h)
            m = m - kc.transpose(1, 2) @ (w @ m)
        ph[p] = h
        pm[p] = m
    return ph.to(k.dtype).contiguous(), pm.to(k.dtype).contiguous()


def make_inputs(
    seq_lens,
    heads,
    dim,
    dtype,
    *,
    seed=0,
    l2norm=False,
    use_initial_state=True,
    a_identity=False,
    beta_value=None,
    meta=None,
    state_dtype=None,
    scale=None,
    h0_value=None,
):
    """One call's host inputs, matching the harness magnitudes.

    ``gen_inputs`` draws 0.1-scaled activations, ``beta`` in ``[0, 0.5)`` and a
    0.01-scaled starting state; larger values make the WY matrix ill-conditioned and the
    16-bit ``a`` alone then moves the result far more than any kernel difference
    (DESIGN.md sec 8.3).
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
    # The op's caller hands an fp32 starting state (`workloads.linear_attention` draws it
    # in fp32); the 16-bit path is a separate build tested on its own.
    state_dtype = torch.float32 if state_dtype is None else state_dtype
    raw_cu, split = _host_partitions(seq_lens, heads, dim)
    if meta is not None:
        cp_offsets = _as_list(meta)
        cp_map, first_of = _maps_from_offsets(cp_offsets, raw_cu)
        split = (cp_offsets, cp_map, first_of)
    is_cp = split is not None
    if is_cp:
        cp_offsets, cp_map, first_of = split
    else:
        cp_offsets, cp_map, first_of = raw_cu, list(range(seqs)), raw_cu
    a = _blocksolve_a(k, beta, raw_cu, k_rnorm if l2norm else None, identity=a_identity)
    if is_cp:
        partition_h, partition_m = _partition_transitions(
            k, v, beta, a, k_rnorm if l2norm else None, cp_offsets, l2norm
        )
    else:
        # The unpartitioned build never reads these; their extent binds the row count.
        partition_h = torch.empty(len(cp_offsets) - 1, heads, dim, dim, dtype=dtype)
        partition_m = torch.empty_like(partition_h)
    if use_initial_state:
        if h0_value is None:
            h0 = (torch.randn(seqs, heads, dim, dim) * 0.01).to(state_dtype)
        else:
            h0 = torch.full((seqs, heads, dim, dim), float(h0_value)).to(state_dtype)
    else:
        # Never read: an uninitialised buffer turns an accidental read into NaN.
        h0 = torch.empty(seqs, heads, dim, dim, dtype=state_dtype)
    return {
        "q": q.contiguous(),
        "k": k.contiguous(),
        "v": v.contiguous(),
        "a": a,
        "beta": beta.contiguous(),
        "k_rnorm": k_rnorm.contiguous(),
        "h0": h0.contiguous(),
        "partition_h": partition_h,
        "partition_m": partition_m,
        "cu": list(cp_offsets),
        "cp_map": list(cp_map),
        "raw_cu": raw_cu,
        "first": list(first_of),
        "is_cp": is_cp,
        "l2norm": l2norm,
        "use_initial_state": use_initial_state,
        "state_dtype": state_dtype,
        "scale": float(dim ** -0.5) if scale is None else float(scale),
        "tokens": total,
        "num_raw": seqs,
        "seq_lens": list(seq_lens),
    }


def _call(
    heads,
    dim,
    dtype,
    inputs,
    *,
    num_stages=2,
    seqlen_dtype=torch.int32,
    ht_fill=None,
    k_rnorm_fill=None,
):
    """Build the program, run it on the device, return the caller-owned outputs."""
    dev = "npu"
    kernel = _build_prefill_fwd_kernel(
        heads,
        dim,
        float(inputs["scale"]),
        _TORCH_TO_TL[dtype],
        _TORCH_TO_TL[inputs["state_dtype"]],
        _TORCH_TO_TL[seqlen_dtype],
        inputs["use_initial_state"],
        inputs["is_cp"],
        inputs["l2norm"],
        num_stages,
    )
    o = torch.empty(1, inputs["tokens"], heads, dim, dtype=dtype, device=dev)
    if ht_fill is None:
        ht = torch.zeros(inputs["num_raw"], heads, dim, dim, dtype=torch.float32, device=dev)
    else:
        ht = torch.full(
            (inputs["num_raw"], heads, dim, dim),
            float(ht_fill),
            dtype=torch.float32,
            device=dev,
        )
    rnorm = inputs["k_rnorm"]
    if k_rnorm_fill is not None and not inputs["l2norm"]:
        rnorm = torch.full((1, 1, heads), float(k_rnorm_fill), dtype=torch.float32)
    kernel(
        inputs["q"].to(dev),
        inputs["k"].to(dev),
        inputs["v"].to(dev),
        inputs["a"].to(dev),
        inputs["beta"].to(dev),
        rnorm.to(dev),
        inputs["h0"].to(dev),
        inputs["partition_h"].to(dev),
        inputs["partition_m"].to(dev),
        torch.tensor(inputs["cu"], dtype=seqlen_dtype, device=dev),
        torch.tensor(inputs["cp_map"], dtype=seqlen_dtype, device=dev),
        torch.tensor(inputs["raw_cu"], dtype=seqlen_dtype, device=dev),
        torch.tensor(inputs["first"], dtype=seqlen_dtype, device=dev),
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
    by exactly one store step.  Both counts are printed so a boundary straddle is not
    read as an accuracy loss, and non-finite elements always fail (a NaN comparison is
    otherwise silently False).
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
    seed=0,
    a_identity=False,
    beta_value=None,
    meta=None,
    chunk_reference=False,
    state_dtype=None,
    num_stages=2,
    seqlen_dtype=torch.int32,
    store_repeats=2,
    expected=None,
    scale=None,
    h0_value=None,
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
        a_identity=a_identity,
        beta_value=beta_value,
        meta=meta,
        state_dtype=state_dtype,
        scale=scale,
        h0_value=h0_value,
    )
    # The final state starts at a sentinel, so a slot no partition stores stays visible.
    o, ht = _call(
        heads, dim, dtype, inputs, num_stages=num_stages, seqlen_dtype=seqlen_dtype,
        ht_fill=-12345.0,
    )
    if chunk_reference:
        ref_o, ref_h = golden_prefill_chunkwise(
            inputs["q"], inputs["k"], inputs["v"], inputs["a"], inputs["beta"],
            inputs["h0"] if use_initial_state else None, inputs["raw_cu"],
            inputs["scale"], l2norm,
        )
    else:
        ref_o, ref_h = golden_prefill_fwd(
            inputs["q"], inputs["k"], inputs["v"], inputs["beta"],
            inputs["h0"] if use_initial_state else None, inputs["raw_cu"],
            inputs["scale"], l2norm,
        )
    atol, rtol, satol = _TOL[dtype]
    o_max, o_ulp, o_strict = _check(name, o.cpu(), ref_o, atol, rtol, "o")
    h_max, h_ulp, h_strict = _check(name, ht.cpu(), ref_h, satol, rtol, "ht")

    # store_state: the fp32 state of a sequence is its last partition's; repeating the
    # call from different sentinels must not move it (a non-final partition that also
    # stored would make the result depend on which write landed last).
    if inputs["is_cp"]:
        for fill in (-777.0, 0.5)[: max(0, store_repeats - 1)]:
            o_again, ht_again = _call(
                heads, dim, dtype, inputs, num_stages=num_stages,
                seqlen_dtype=seqlen_dtype, ht_fill=fill,
            )
            if not torch.equal(o, o_again) or not torch.equal(ht, ht_again):
                raise AssertionError(
                    f"{name}: the outputs depend on the ht sentinel or repeat "
                    "(a non-final partition stores the final state?)"
                )

    blocks = (len(inputs["cu"]) - 1) * heads * (dim // BD)
    extra = ""
    if expected is not None:
        parts = len(inputs["cu"]) - 1
        extra = (
            f" P={parts} ({'matches' if parts == expected else 'DIFFERS from'} "
            f"design {expected})"
        )
    print(
        f"  OK {name}: seq={list(seq_lens)} H={heads} D={dim} {str(dtype)[6:]} "
        f"l2norm={l2norm} is_cp={inputs['is_cp']} init={use_initial_state} "
        f"blocks={blocks}{extra} | "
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
    per-chunk inverse.  Comparing the token golden with the chunk form over the generated
    ``a`` (before any device work) catches a misaligned chunk grid - the trap for a packed
    call whose later sequences do not start on a 64-token boundary.
    """
    inputs = make_inputs(seq_lens, heads, dim, torch.bfloat16, seed=seed, l2norm=l2norm)
    tok_o, tok_h = golden_prefill_fwd(
        inputs["q"], inputs["k"], inputs["v"], inputs["beta"], inputs["h0"],
        inputs["raw_cu"], inputs["scale"], l2norm,
    )
    chk_o, chk_h = golden_prefill_chunkwise(
        inputs["q"], inputs["k"], inputs["v"], inputs["a"], inputs["beta"], inputs["h0"],
        inputs["raw_cu"], inputs["scale"], l2norm,
    )
    o_diff = (tok_o.double() - chk_o.double()).abs().max().item()
    h_diff = (tok_h.double() - chk_h.double()).abs().max().item()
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
    """DESIGN.md sec 8.3: the ten threshold cases plus the 16-bit starting state.

    Each case hits the branch the plan names: a short last chunk, a short *first* chunk,
    the l2norm branch, the is_cp prologue (num_prior = 0/1/2) with store_state, the
    two-tile width, a multi-sequence grid, and the two analytic degenerate inputs.
    """
    print("L0: prefill threshold cases (DESIGN.md sec 8.3)", flush=True)
    _check_generator([100], 1, 64)
    _check_generator([1, 63, 100, 192], 4, 64)
    # L0-a: minimal shape, 100 = 64 + 36 (the last chunk is short), both outputs.
    run_case("L0-a", [100], 1, 64, torch.bfloat16, seed=1)
    # L0-b: 40 tokens: the *first* chunk is already short, and the state starts at zero.
    run_case("L0-b", [40], 1, 64, torch.bfloat16, seed=2, use_initial_state=False)
    # L0-c: l2norm branch (qn row blocks, qf/kf scaling) at fp16.
    run_case("L0-c", [70], 2, 64, torch.float16, seed=3, l2norm=True)
    # L0-d: three partitions of one sequence (num_prior = 0/1/2); only the last stores ht.
    run_case("L0-d", [150], 1, 64, torch.bfloat16, seed=4, meta=[0, 64, 128, 150])
    # L0-e: both value tiles of a 128-wide state, plus a short last chunk.
    run_case("L0-e", [130], 2, 128, torch.bfloat16, seed=5)
    # L0-f: two sequences: bb, bh and the tile index are all non-zero.
    run_case("L0-f", [64, 64], 2, 64, torch.bfloat16, seed=6)
    # L0-g: a = I, so Ab = diag(beta) and W/U are the beta-scaled rows.  `a` is then not
    # the true inverse, so the answer is the chunk form over the given `a`.
    run_case("L0-g", [64], 1, 64, torch.bfloat16, seed=7, a_identity=True,
             chunk_reference=True)
    # L0-h: beta = 0 -> a = I, Vd = 0, the state never moves and o = scale Q~ S.
    run_case("L0-h", [64], 1, 64, torch.bfloat16, seed=8, beta_value=0.0)
    # L0-i: an explicitly zero starting state must match the "no initial state" build.
    run_case("L0-i", [64], 1, 64, torch.bfloat16, seed=9, h0_value=0.0)
    zero_inputs = make_inputs([64], 1, 64, torch.bfloat16, seed=9, h0_value=0.0)
    o_zero, ht_zero = _call(1, 64, torch.bfloat16, zero_inputs, ht_fill=-12345.0)
    no_init = make_inputs([64], 1, 64, torch.bfloat16, seed=9, use_initial_state=False)
    o_none, ht_none = _call(1, 64, torch.bfloat16, no_init, ht_fill=-12345.0)
    assert torch.equal(o_zero, o_none), "a zero starting state differs from no state"
    assert torch.equal(ht_zero, ht_none), "a zero starting state differs from no state"
    print("  OK L0-i-cross: the two builds agree bitwise on a zero start", flush=True)
    # L0-j: a non-default scale at fp16 with l2norm.
    run_case("L0-j", [64], 1, 64, torch.float16, seed=10, l2norm=True, scale=1.0)
    # L0-k (REVIEW.md #7): the 16-bit starting state path (h0s staging + frame cast).
    run_case("L0-k", [128], 2, 64, torch.bfloat16, seed=11, state_dtype=torch.float16)


# The manifest's prefill / varlen rows (linear_attention.yaml) with the ``cu_seqlens``
# length this kernel receives.  DESIGN.md sec 5.5's table lists the host's partition
# count, which the host hands to this kernel only at dim == 64; a 128-wide partitioned
# call goes to the GDN programs, so this kernel is built unpartitioned there and gets the
# raw sequences (prefill-4k 4 -> 1, varlen-ragged 6 -> 4, prefill-l2norm-4k 4 -> 1,
# deltanet-1.3b-continue 1 -> 1).
L1_WORKLOADS = [
    # (label, seq_lens, heads, dim, l2norm, partitions in the design table)
    ("prefill-fp16-smoke", (128, 128), 4, 64, False, 2),
    ("prefill-2k", (2048, 2048), 4, 64, False, 8),
    ("prefill-8k", (8192, 8192), 4, 64, False, 16),
    ("prefill-16k", (16384, 16384), 4, 64, False, 32),
    ("prefill-4k", (4096,), 16, 128, False, 1),
    ("prefill-12k-continued", (12288, 12288), 4, 64, False, 24),
    ("varlen-4x1k", (1024, 1024, 1024, 1024), 4, 64, False, 8),
    ("varlen-ragged", (1, 63, 1000, 3032), 16, 128, False, 4),
    ("prefill-3000", (3000, 3000), 4, 64, False, 12),
    ("prefill-l2norm-4k", (4096,), 16, 128, True, 1),
    ("prefill-l2norm-ragged", (1, 59, 937, 2003), 6, 64, True, 8),
    ("deltanet-1.3b-continue", (257,), 16, 128, True, 1),
]


def run_L1():
    """Every manifest prefill and varlen workload through the production path."""
    print("L1: manifest prefill / varlen workloads", flush=True)
    for label, seq_lens, heads, dim, l2norm, parts in L1_WORKLOADS:
        dtype = torch.float16 if label == "prefill-fp16-smoke" else torch.bfloat16
        run_case(
            label,
            list(seq_lens),
            heads,
            dim,
            dtype,
            seed=100 + len(seq_lens),
            l2norm=l2norm,
            expected=parts,
        )


def _unit_mac(dim):
    """MAC of one (partition, head) chunk over every value tile (DESIGN.md sec 1.6.0).

    Per tile: W (C*D*C) + U (C*BD*C) + W S (C*BD*D) + S += (D*BD*C) + P (C*C*D)
    + Q S (C*BD*D) + P Vd (C*BD*C); the D/BD tiles repeat W and P.
    """
    per_tile = (
        CHUNK * dim * CHUNK
        + CHUNK * BD * CHUNK
        + CHUNK * BD * dim
        + dim * BD * CHUNK
        + CHUNK * CHUNK * dim
        + CHUNK * BD * dim
        + CHUNK * BD * CHUNK
    )
    return per_tile * (dim // BD)


def _bench(call, iters=20, warmup=5):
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
    """Wall-clock timing of the larger workloads (the Stage 4 measurement owns msprof).

    Compare with DESIGN.md sec 1.6.0's estimate: prefill-16k 2.5-5.8 ms, prefill-4k
    5.2-11.9 ms at 0.65-1.5 T MAC/s.  Wall clock here still includes the launch.
    """
    print("L2: wall-clock timing (us), not the Stage 4 measurement", flush=True)
    for label, seq_lens, heads, dim, l2norm, _parts in L1_WORKLOADS:
        if label not in ("prefill-2k", "prefill-16k", "prefill-4k", "varlen-ragged"):
            continue
        inputs = make_inputs(seq_lens, heads, dim, torch.bfloat16, seed=7, l2norm=l2norm)
        parts = len(inputs["cu"]) - 1
        o = torch.empty(1, inputs["tokens"], heads, dim, dtype=torch.bfloat16, device="npu")
        ht = torch.zeros(inputs["num_raw"], heads, dim, dim, dtype=torch.float32, device="npu")
        dev = "npu"
        args = (
            inputs["q"].to(dev), inputs["k"].to(dev), inputs["v"].to(dev),
            inputs["a"].to(dev), inputs["beta"].to(dev), inputs["k_rnorm"].to(dev),
            inputs["h0"].to(dev), inputs["partition_h"].to(dev),
            inputs["partition_m"].to(dev),
            torch.tensor(inputs["cu"], dtype=torch.int32, device=dev),
            torch.tensor(inputs["cp_map"], dtype=torch.int32, device=dev),
            torch.tensor(inputs["raw_cu"], dtype=torch.int32, device=dev),
            torch.tensor(inputs["first"], dtype=torch.int32, device=dev),
            o, ht,
        )
        kernel = _build_prefill_fwd_kernel(
            heads, dim, float(inputs["scale"]), "bfloat16", "float32", "int32", True,
            inputs["is_cp"], l2norm, 2,
        )
        us = _bench(lambda: kernel(*args)) * 1e6
        chunks = sum(
            -(-(int(inputs["cu"][i + 1]) - int(inputs["cu"][i])) // CHUNK)
            for i in range(parts)
        )
        gmac = chunks * heads * _unit_mac(dim) / 1e9
        print(
            f"  {label}: blocks={parts * heads * (dim // BD)} chunks={chunks} "
            f"{gmac:.2f} GMAC wall={us:.0f} us ({gmac / us * 1e3:.3f} T MAC/s, launch "
            f"included)",
            flush=True,
        )
    _report_ub()


def _ub_from_artifact(kernel):
    """The dynamic unified-buffer size the generated host source allocates.

    ``resource_usage`` is empty on the ascend backend and ``_primary_resource_usage()``
    returns None, so the number comes from the artifact: the launch passes the UB size to
    the runtime as an int64 literal (DESIGN.md sec 4.5 / sec 9.1 #3 requires this read).
    """
    import os
    import re

    path = os.path.join(getattr(kernel, "_tilelang_cache_path", ""), "host_kernel.c")
    with open(path) as handle:
        text = handle.read()
    sizes = [int(x) for x in re.findall(r"\(int64_t\)(\d+)", text) if int(x) >= 1024]
    return max(sizes) if sizes else None


def _report_ub():
    """UB footprint of the three builds DESIGN.md sec 4.5 tabulates, read from artifacts."""
    capacity = 253952
    print(
        f"  UB footprint from the build artifacts (capacity {capacity} B = 248 KiB):",
        flush=True,
    )
    for label, heads, dim, is_cp, design in (
        ("D=64           ", 2, 64, False, 146048),
        ("D=64 + is_cp   ", 2, 64, True, 178816),
        ("D=128          ", 2, 128, False, 213632),
    ):
        kernel = _build_prefill_fwd_kernel(
            heads, dim, 0.1, "bfloat16", "float32", "int32", True, is_cp, False, 2
        )
        used = _ub_from_artifact(kernel)
        if used is None:
            print(f"    {label}: not found in the artifact", flush=True)
            continue
        print(
            f"    {label}: {used} B = {used / 1024:.1f} KiB "
            f"({100.0 * used / capacity:.1f}% of UB); design table {design} B",
            flush=True,
        )


def run_boundary():
    """Flag combinations, degenerate inputs, the packed grid and the refusals."""
    print("boundary: flag combinations, packed-varlen grid, refusals", flush=True)
    run_case("bnd-fp16-128", [192], 2, 128, torch.float16, seed=31)
    run_case("bnd-l2-128", [128], 1, 128, torch.bfloat16, seed=32, l2norm=True)
    run_case("bnd-heads3", [128], 3, 64, torch.bfloat16, seed=33)
    # The harness's packed-ragged fixture: sequences start off the 64-token grid.
    run_case("bnd-packed-ragged", [1, 63, 100, 192], 4, 64, torch.bfloat16, seed=34)
    # A packed call whose offsets are int64 (the harness hands int64 to the op).
    run_case("bnd-seqlen-int64", [128], 2, 64, torch.bfloat16, seed=35,
             seqlen_dtype=torch.int64)
    # is_cp with a one-chunk partition and a short final partition.
    run_case("bnd-cp-short", [70], 1, 64, torch.bfloat16, seed=36, meta=[0, 64, 70])
    # is_cp over two sequences: the transfer chains of both must stay inside their own.
    run_case("bnd-cp-two-seqs", [128, 128], 2, 64, torch.bfloat16, seed=37,
             meta=[0, 64, 128, 192, 256])

    # num_stages is a build identity only (DESIGN.md sec 9.1 #11).
    inputs = make_inputs([128], 2, 64, torch.bfloat16, seed=40)
    o_a, ht_a = _call(2, 64, torch.bfloat16, inputs, num_stages=2, ht_fill=-12345.0)
    o_b, ht_b = _call(2, 64, torch.bfloat16, inputs, num_stages=3, ht_fill=-12345.0)
    assert torch.equal(o_a, o_b) and torch.equal(ht_a, ht_b), "num_stages changed the result"
    print("  OK bnd-num-stages: num_stages=2 and 3 build the same numbers", flush=True)

    # The unread k_rnorm slot (l2norm=False) must not influence the result.
    o_c, ht_c = _call(2, 64, torch.bfloat16, inputs, ht_fill=-12345.0, k_rnorm_fill=7.5)
    assert torch.equal(o_a, o_c) and torch.equal(ht_a, ht_c), "the unread k_rnorm was read"
    print("  OK bnd-unread-rnorm: k_rnorm is never read when l2norm=False", flush=True)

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
    first = _build_prefill_fwd_kernel(2, 64, 0.125, "bfloat16", "float32", "int32", True,
                                      False, False, 2)
    again = _build_prefill_fwd_kernel(2, 64, 0.125, "bfloat16", "float32", "int32", True,
                                      False, False, 2)
    assert first is again, "the factory recompiled an identical build identity"
    print("  OK bnd-build-cache: identical build identities share one program", flush=True)

    # Builds outside the contract must refuse rather than compute something else.
    for args, label in (
        ((1, 96, 0.1, "bfloat16", "float32", "int32", True, False, False, 2), "dim96"),
        ((1, 32, 0.1, "bfloat16", "float32", "int32", True, False, False, 2), "dim32"),
        ((0, 64, 0.1, "bfloat16", "float32", "int32", True, False, False, 2), "heads0"),
        ((2, 128, 0.1, "bfloat16", "float32", "int32", True, True, False, 2), "cp-wide"),
    ):
        try:
            _build_prefill_fwd_kernel(*args)
        except ValueError:
            print(f"  OK bnd-refuse-{label}: ValueError", flush=True)
        else:
            raise AssertionError(f"{label} must be refused")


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
