# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Chunk-local prepare of the delta-rule chunked prefill (Ascend 950PR).

The migrated function ``chunk_prepare_program`` of ``DeltaNetFwdOp`` (GPU source
``src/tileops/kernels/linear_attention/kda/chunk_programs.py:43-369``).  For every
``(chunk of 64 packed tokens, value head)`` it produces the six tensors
``chunk_scan_program`` consumes:

    qg = cast16( q * (l2norm ? kappa_q : 1) * scale )      qg = q~
    kg = cast16( k * (l2norm ? kappa_k : 1) )              kg = k~
    aqk[i, j] = cast16( (i >= j) ? sum_d q~[i, d] k~[j, d] : 0 )
    w[i, :]   = cast16( sum_j P[i, j] cast16(k~[j, :] beta_j) )     P = the caller's
    u[i, :]   = cast16( sum_j P[i, j] cast16(v[j, :]  beta_j) )       unit lower inverse
    dec[ic, ihv, :] = 1

``P`` (the ``inverse`` argument) is produced by the previous migrated function
``_prefill_blocksolve_A_bthd_tl``; it is a unit lower triangular matrix, so this kernel
only depends on its **block level** shape (the six 16 x 16 blocks above the block diagonal
are exactly 0, the diagonal is exactly 1).  Entries inside a diagonal block above its own
diagonal are read and multiplied by the producer's exact 0 - algebraically a no-op, but
``0 * NaN`` would propagate, which is the recorded implementation boundary (DESIGN.md sec
1.6.1 O4, L0-f / L0-f').

The call is ungated in production (``DeltaNetChunkPrefillFwdKernel`` passes
``gate_mode="none"`` and hands ``g`` a ``torch.empty``), so every gate factor the source
computes is the exact identity: ``qg = q~``, ``kg = k~``, ``dec = 1``, and ``g`` is never
read.  A build with any other ``gate_mode`` is refused instead of silently producing the
ungated numbers.  ``lean`` and ``threads`` stay in the signature (the source's own) and do
not change the result.

NPU algorithm (DESIGN.md sec 0.6 family C5, pseudocode sec 3.3): one block per
``(chunk, value head)`` on a flat 1-D grid, 128 lanes, no Cube and no L1/L0.  Six phases,
all in one UB-resident working set: narrow-extent loads with the tail rows zeroed, the row
norms as a vertical scan (no cross-lane reduction), one transpose copy of each of ``q~`` and
``k~``, the four 16-row-block triangular Gram, and the two triangular ``P`` contractions.
The source's six 16-bit materialisation points are kept, so the rounding path is the
source's; only the accumulation order of the three products is this backend's.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 chunk_prepare_program.py --level L0
"""

import argparse
import functools
import os
import re
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# The chunk length the chunked prefill programs are built with
# (tileops ``chunk_plan.CHUNK_SIZE``; the scaffold passes it as ``chunk_size``).
CHUNK = 64
# The reference block the source's gate and this design's Gram/WY block structure use.
BLK = 16
# One full vector: a 16 x 16 block product is 2 elements per lane, a 64 x 64 pass 32.
THREADS = 128
# fla.modules.l2norm's epsilon, the value the harness reference adds as well.
L2NORM_EPS = 1e-6
# Measured usable UB on this part (DESIGN.md sec 4.5): the configured 253952 B is not
# reachable - 221312 B was refused and 221184 B accepted by the five sibling functions.
UB_LIMIT = 221184

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.int32: "int32",
    torch.int64: "int64",
}
# The op's prefill tolerances, read from examples/TileOPs/tests/ops/test_deltanet_fwd.py
# (_tolerances: float16 1e-3/1e-3, everything else 1.6e-2/1.6e-2); the fp32 dec is judged
# on its own scale instead (DESIGN.md sec 8.2).
_TOL = {torch.bfloat16: (1.6e-2, 1.6e-2), torch.float16: (1e-3, 1e-3)}
# The six outputs, in the order out_idx = [-6, -5, -4, -3, -2, -1] returns them.
OUT_NAMES = ("w", "u", "qg", "kg", "aqk", "dec")


# ---------------------------------------------------------------------------
# Golden: fp64 reference of the mathematical contract (DESIGN.md sec 8.1)
# ---------------------------------------------------------------------------


def golden_chunk_prepare(
    q,
    k,
    v,
    beta,
    cu_seqlens,
    inverse,
    *,
    chunk_size,
    scale,
    l2norm,
    beta_sigmoid=False,
    allow_neg_eigval=False,
):
    """fp64 reference of DESIGN.md sec 0.1, never of the optimised formula.

    ``q``/``k`` are ``(1, T, heads, dim_k)``, ``v``/``beta``/``inverse`` are indexed by value
    head, ``cu_seqlens`` is ``(N+1,)``.  Returns ``(w, u, qg, kg, aqk, dec)`` with the five
    16-bit outputs already rounded to ``q.dtype`` (as float32, so the comparison sees the
    exact stored values) and ``dec`` as float32.

    Deliberately different from the kernel in three ways that are implementation choices,
    not contract (DESIGN.md sec 8.1): the products are dense matrix products instead of
    block-triangular contractions, nothing is materialised at 16 bits in between, and the
    rows past a chunk's ``nrows`` are not handled at all (the source does not write them
    either).  The chunk grid restarts at every sequence start - a global 64-aligned grid is
    the recorded trap (``TRAP-blocksolve-a-chunk-grid-per-sequence``).
    """
    C = chunk_size
    _, total, heads, dim_k = q.shape
    value_heads, dim_v = v.shape[2], v.shape[3]
    group = value_heads // heads
    lengths = [int(e - s) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])]
    num_chunks = total // C + len(lengths)
    q64, k64, v64 = q.double(), k.double(), v.double()
    b64, p64 = beta.double(), inverse.double()
    w = torch.zeros(1, total, value_heads, dim_k, dtype=torch.float64)
    u = torch.zeros(1, total, value_heads, dim_v, dtype=torch.float64)
    qg = torch.zeros(1, total, value_heads, dim_k, dtype=torch.float64)
    kg = torch.zeros(1, total, value_heads, dim_k, dtype=torch.float64)
    aqk = torch.zeros(1, total, value_heads, C, dtype=torch.float64)
    # Every block of the grid writes its own dec row, the redundant ones included.
    dec = torch.ones(num_chunks, value_heads, dim_k, dtype=torch.float64)
    idx = torch.arange(C, dtype=torch.float64)
    causal = (idx.unsqueeze(1) >= idx.unsqueeze(0)).double()
    start = 0
    for length in lengths:
        end = start + length
        for base in range(start, end, C):
            n = min(C, end - base)
            for ihv in range(value_heads):
                ih = ihv // group
                qs = q64[0, base : base + n, ih, :]
                ks = k64[0, base : base + n, ih, :]
                vs = v64[0, base : base + n, ihv, :]
                step = b64[0, base : base + n, ihv]
                if beta_sigmoid:
                    step = torch.sigmoid(step) * (2.0 if allow_neg_eigval else 1.0)
                if l2norm:
                    qs = qs * torch.rsqrt((qs * qs).sum(-1, keepdim=True) + L2NORM_EPS)
                    ks = ks * torch.rsqrt((ks * ks).sum(-1, keepdim=True) + L2NORM_EPS)
                qs = qs * scale
                attn = torch.zeros(n, C, dtype=torch.float64)
                attn[:, :n] = (qs @ ks.transpose(0, 1)) * causal[:n, :n]
                aqk[0, base : base + n, ihv, :] = attn
                qg[0, base : base + n, ihv, :] = qs
                kg[0, base : base + n, ihv, :] = ks
                # beta scales the row of b that P contracts over (source 296-301).
                b_k = torch.zeros(C, dim_k, dtype=torch.float64)
                b_v = torch.zeros(C, dim_v, dtype=torch.float64)
                b_k[:n] = ks * step.unsqueeze(1)
                b_v[:n] = vs * step.unsqueeze(1)
                p = p64[0, base : base + n, ihv, :]
                w[0, base : base + n, ihv, :] = p @ b_k
                u[0, base : base + n, ihv, :] = p @ b_v
        start = end
    f16 = lambda x: x.to(q.dtype).float()  # noqa: E731 - one rounding to the store dtype
    return f16(w), f16(u), f16(qg), f16(kg), f16(aqk), dec.float()


# ---------------------------------------------------------------------------
# Kernel (DESIGN.md sec 3.3)
# ---------------------------------------------------------------------------


def _dt(value):
    """The backend dtype name of a torch dtype / 'torch.x' / 'x' (the scaffold passes both)."""
    name = str(value).rsplit(".", 1)[-1]
    if name not in _TORCH_TO_TL.values():
        raise ValueError(f"chunk_prepare: unsupported dtype {value!r}")
    return name


def _step_fp32(raw, dtype, beta_sigmoid, allow_neg_eigval):
    """The delta step at fp32, from the 16-bit value the source stores.

    ``prefill_common.step_size`` runs the sigmoid in fp32 but returns *raw*'s dtype, so the
    products see an activation-dtype step; this build reproduces that materialisation
    (DESIGN.md sec 0.1 item 3 / sec 3.1 step 3).
    """
    if not beta_sigmoid:
        return T.cast(raw, "float32")
    scaled = T.sigmoid(T.cast(raw, "float32")) * (2.0 if allow_neg_eigval else 1.0)
    return T.cast(T.cast(scaled, dtype), "float32")


@functools.lru_cache(maxsize=64)
def chunk_prepare_program(
    heads,
    value_heads,
    dim_k,
    dim_v,
    chunk_size,
    dtype,
    scale,
    l2norm,
    total_tokens,
    num_seqs,
    threads=256,
    lean=False,
    *,
    gate_mode="channel",
    beta_sigmoid=False,
    allow_neg_eigval=False,
):
    """Build the chunk-local prepare program for one (shape, dtype, flag) combination.

    The fourteen parameters (names, order, defaults, the ``*`` separator) and the
    thirteen-tensor call

        kernel(q, k, v, g, beta, cu_seqlens, inverse, w, u, qg, kg, aqk, dec)

    are the scaffold's ``chunk_prepare_program`` contract, with the last six allocated by the
    framework (``out_idx=[-6, -5, -4, -3, -2, -1]``).  Every shape and flag is a build
    constant - the source specialises the same way and caches with ``lru_cache(64)``.
    """
    # The scaffold hands ``str(call.dtype).removeprefix("torch.")`` while a direct caller may
    # pass a torch dtype, so normalise first (lesson of ``_build_prepare_h_kernel``).
    dtype = _dt(dtype)

    # ---- build guards (DESIGN.md sec 0.5 S11 / sec 3.3 / sec 6.4: refuse, never differ) ----
    if gate_mode != "none":
        # The channel/head gate programs belong to the KDA/GDN ops this task does not migrate
        # (the production caller passes "none" as a literal, deltanet_fwd.py:482).  Refusing
        # is the point: silently computing the ungated numbers would be wrong, not lean.
        raise NotImplementedError(
            f"chunk_prepare: gate_mode={gate_mode!r} is the KDA/GDN gate program, which is "
            "outside this migration; only gate_mode='none' is implemented"
        )
    if chunk_size % BLK or chunk_size < BLK:
        raise ValueError(
            f"chunk_prepare needs chunk_size a multiple of {BLK}, got {chunk_size}"
        )
    if dim_k % 32 or dim_v % 32 or dim_k < 32 or dim_v < 32:
        # A 2-D UB row must be a multiple of 32 elements (TRAP-950-ub-row-stride-align), so a
        # narrower key/value never gets to run and is refused at build time instead.
        raise ValueError(
            f"chunk_prepare needs dim_k/dim_v multiples of 32, got {dim_k}/{dim_v}"
        )
    if dtype not in ("float16", "bfloat16"):
        raise ValueError(f"chunk_prepare keeps a 16-bit activation dtype, got {dtype}")
    if heads < 1 or value_heads < 1 or value_heads % heads:
        raise ValueError(f"value_heads ({value_heads}) must be a multiple of heads ({heads})")
    if total_tokens < 1 or num_seqs < 1:
        raise ValueError(
            f"chunk_prepare needs at least one token and one sequence, got "
            f"{total_tokens}/{num_seqs}"
        )

    BT = chunk_size
    NB = BT // BLK
    DMAX = max(dim_k, dim_v)
    group = value_heads // heads
    num_chunks = total_tokens // BT + num_seqs
    # A Python-level unroll of 0 silently emits an empty kernel
    # (TRAP-950-python-unroll-zero-emits-empty-kernel): the Gram and both WY products walk
    # one row block per unrolled step.
    assert NB >= 1
    assert num_chunks >= 1 and group >= 1
    # The trace-time tuples: a `for ... in range(...)` inside a traced body is a *runtime*
    # loop on this builder (PL-950-eager-trace-discipline 1), and the block offsets have to
    # be Python constants.
    row_blocks = tuple(range(NB))
    assert len(row_blocks) == NB and NB >= 1

    def _window(cid, cu):
        """The chunk's ``(base, end)`` as value expressions, not ``T.alloc_local`` scalars.

        ``nrows`` is read inside a ``T.SimtVF`` frame (the tail-row zeroing guard), where a
        local scalar is refused at compile time (CONST-950-simt-scalar-guard-forms note 1);
        a scalar built from ``cu_seqlens`` loads is the device-verified form instead.

        The offsets path is the source's per-sequence chunk grid: ``num_chunks`` bounds the
        most chunks the offsets can describe, the block index is clamped to the last real one
        (a redundant block repeats it and rewrites the same bytes), and each sequence's
        chunks restart at ``cu_seqlens[s]``.
        """
        lo = [T.cast(cu[s], "int32") for s in range(num_seqs)]
        hi = [T.cast(cu[s + 1], "int32") for s in range(num_seqs)]
        cnt = [T.ceildiv(hi[s] - lo[s], BT) for s in range(num_seqs)]
        total = cnt[0]
        for s in range(1, num_seqs):
            total = total + cnt[s]
        pick = T.min(cid, total - 1)
        base = T.cast(0, "int32")
        end = T.cast(0, "int32")
        pre = T.cast(0, "int32")
        for s in range(num_seqs):
            # The window is one of N cells, selected by an indicator that multiplies the
            # accumulated value exactly once.  Folding the chain as a nested
            # `if_then_else(cond, value, acc)` would repeat `acc` in both arms, i.e. a 2**N
            # expression tree (TRAP-950-value-expr-metadata-duplication: N = 6 -> 146 KB of
            # generated C).  The cells are disjoint, so the sum is exact.
            inside = T.if_then_else(
                pre <= pick,
                T.if_then_else(
                    pick < pre + cnt[s], T.cast(1, "int32"), T.cast(0, "int32")
                ),
                T.cast(0, "int32"),
            )
            base = base + inside * (lo[s] + (pick - pre) * BT)
            end = end + inside * hi[s]
            pre = pre + cnt[s]
        return base, end

    @T.prim_func
    def main(
        q: T.Tensor((1, total_tokens, heads, dim_k), dtype),
        k: T.Tensor((1, total_tokens, heads, dim_k), dtype),
        v: T.Tensor((1, total_tokens, value_heads, dim_v), dtype),
        g: T.Tensor((1, total_tokens, value_heads), "float32"),
        beta: T.Tensor((1, total_tokens, value_heads), dtype),
        cu_seqlens: T.Tensor((num_seqs + 1,), "int64"),
        inverse: T.Tensor((1, total_tokens, value_heads, BT), dtype),
        w: T.Tensor((1, total_tokens, value_heads, dim_k), dtype),
        u: T.Tensor((1, total_tokens, value_heads, dim_v), dtype),
        qg: T.Tensor((1, total_tokens, value_heads, dim_k), dtype),
        kg: T.Tensor((1, total_tokens, value_heads, dim_k), dtype),
        aqk: T.Tensor((1, total_tokens, value_heads, BT), dtype),
        dec: T.Tensor((num_chunks, value_heads, dim_k), "float32"),
    ):
        with T.Kernel(num_chunks * value_heads) as bx:
            ic = bx // value_heads
            ihv = bx % value_heads
            # A value head reads the key head it shares with its group.
            ih = ihv // group

            # The window as a value expression (the tail guard inside the VF frames below has
            # to read it) and, once, as the scalar every copy base and extent uses.  Each use
            # re-emits the whole O(num_seqs) scan, so hoisting keeps the emitted code - and
            # the per-block scalar work - bounded (TRAP-950-value-expr-metadata-duplication).
            wbase, wend = _window(ic, cu_seqlens)
            # nrows >= 1 by construction: a redundant block repeats the last real chunk
            # instead of copying zero rows (DESIGN.md sec 0.6 R8).
            wnrows = T.min(BT, T.max(wend - wbase, 1))
            base = T.alloc_local((1,), "int32")
            nrows = T.alloc_local((1,), "int32")
            base[0] = wbase
            nrows[0] = wnrows

            # ---- UB residency: the whole chunk, 113.1 KiB at D = 128 (DESIGN.md sec 4.5) ----
            qa16 = T.alloc_shared((BT, dim_k), dtype)        # q~ (load target, then in place)
            ka16 = T.alloc_shared((BT, dim_k), dtype)        # k~
            qaT = T.alloc_shared((dim_k, BT), dtype)         # q~ transpose copy (lanes = j)
            kaT = T.alloc_shared((dim_k, BT), dtype)         # k~ transpose copy
            bv16 = T.alloc_shared((BT, DMAX), dtype)         # beta*v, then beta*k~
            out16 = T.alloc_shared((BT, DMAX), dtype)        # w/u staging (same store dtype)
            P16 = T.alloc_shared((BT, BT), dtype)            # the caller's inverse rows
            aq16 = T.alloc_shared((BT, BT), dtype)           # masked intra-chunk attention
            bt_raw = T.alloc_shared((BT, 1), dtype)          # beta rows as handed in
            bs = T.alloc_shared((BT, 1), "float32")          # the step, fp32
            rs = T.alloc_shared((BT, 1), "float32")          # row sums of squares (q, then k)
            decr = T.alloc_shared((1, dim_k), "float32")     # the all-ones dec row

            # ---- load: only the rows the chunk owns (DESIGN.md sec 1.6.1 O5) ----
            # The tail rows are zeroed instead of being read with a predicate, which removes
            # both the per-element T.min and any read past the tensor (F4).
            T.copy(q[0, base[0] : base[0] + nrows[0], ih, 0:dim_k], qa16[: nrows[0], :])
            T.copy(k[0, base[0] : base[0] + nrows[0], ih, 0:dim_k], ka16[: nrows[0], :])
            T.copy(
                beta[0, base[0] : base[0] + nrows[0], ihv : ihv + 1], bt_raw[: nrows[0], :]
            )
            T.copy(
                inverse[0, base[0] : base[0] + nrows[0], ihv, 0:BT], P16[: nrows[0], :]
            )
            T.copy(v[0, base[0] : base[0] + nrows[0], ihv, 0:dim_v], bv16[: nrows[0], 0:dim_v])
            if nrows[0] < BT:
                # Every masked row must contribute exactly zero, or uninitialised UB takes
                # part in the products (CONST-950-simt-scalar-guard-forms F4): a tail row of
                # k~ reaches *stored* Gram rows through the column operand, and a tail row of
                # b reaches stored w/u rows through P's zero.  The load comes first: the
                # VF-write / MTE2-write WAR of one buffer is not in InsertSync's coverage.
                with T.SimtVF(threads=THREADS):
                    for row in T.serial(BT):
                        if row >= wnrows:
                            for dd in T.Parallel(dim_k):
                                qa16[row, dd] = T.cast(0, dtype)
                                ka16[row, dd] = T.cast(0, dtype)
                            for dd in T.Parallel(dim_v):
                                bv16[row, dd] = T.cast(0, dtype)
                            for jj in T.Parallel(BT):
                                P16[row, jj] = T.cast(0, dtype)
                            for one in T.Parallel(1):
                                bt_raw[row, 0] = T.cast(0, dtype)

            # ---- phase 1: step, row norms, normalisation + scale, the dec row ----
            with T.SimtVF(threads=THREADS):
                for dd in T.Parallel(dim_k):
                    decr[0, dd] = T.float32(1)
                for i in T.Parallel(BT):
                    bs[i, 0] = T.if_then_else(
                        i < wnrows,
                        _step_fp32(bt_raw[i, 0], dtype, beta_sigmoid, allow_neg_eigval),
                        T.float32(0),
                    )
                # The row norm as a vertical scan: the sum's terms are still the ascending d
                # sequence of the source's reduce_sum, but no fp32 square buffer and no
                # cross-lane reduction are needed (DESIGN.md sec 1.6.1 O6).  The partial sums
                # live in a per-lane fragment (mapping (BT,), the same one its own loop uses)
                # and reach UB in one plain store - a UB read-modify-write inside the serial
                # scan is not ordered against the later broadcast read (measured: rows past
                # the first four read a zero norm and came out scaled by rsqrt(1e-6) = 1000).
                rsf = T.alloc_fragment((BT,), "float32")
                for i in T.Parallel(BT):
                    rsf[i] = T.float32(0)
                for dd in T.serial(dim_k):
                    for i in T.Parallel(BT):
                        rsf[i] = (
                            rsf[i]
                            + T.cast(qa16[i, dd], "float32") * T.cast(qa16[i, dd], "float32")
                        )
                for i in T.Parallel(BT):
                    rs[i, 0] = rsf[i]
                if l2norm:
                    for i, dd in T.Parallel(BT, dim_k):
                        qa16[i, dd] = T.cast(
                            T.cast(qa16[i, dd], "float32")
                            * T.rsqrt(rs[i, 0] + L2NORM_EPS)
                            * scale,
                            dtype,
                        )
                else:
                    for i, dd in T.Parallel(BT, dim_k):
                        qa16[i, dd] = T.cast(
                            T.cast(qa16[i, dd], "float32") * scale, dtype
                        )
                for i in T.Parallel(BT):
                    rsf[i] = T.float32(0)
                for dd in T.serial(dim_k):
                    for i in T.Parallel(BT):
                        rsf[i] = (
                            rsf[i]
                            + T.cast(ka16[i, dd], "float32") * T.cast(ka16[i, dd], "float32")
                        )
                for i in T.Parallel(BT):
                    rs[i, 0] = rsf[i]
                if l2norm:
                    for i, dd in T.Parallel(BT, dim_k):
                        ka16[i, dd] = T.cast(
                            T.cast(ka16[i, dd], "float32")
                            * T.rsqrt(rs[i, 0] + L2NORM_EPS),
                            dtype,
                        )

            # ---- phase 2: the two transpose copies (both Gram operands run along the lanes) ----
            with T.SimtVF(threads=THREADS):
                for dd, i in T.Parallel(dim_k, BT):
                    qaT[dd, i] = qa16[i, dd]
                    kaT[dd, i] = ka16[i, dd]

            # ---- phase 3: the four 16-row-block triangular Gram ----
            with T.SimtVF(threads=THREADS):
                # The upper triangle of aqk is never produced by the contraction, so it is
                # cleared once here rather than masked at every store.
                for i, j in T.Parallel(BT, BT):
                    aq16[i, j] = T.cast(0, dtype)
                # One accumulator per row block, each shaped exactly like its access (the
                # device-verified form of the sibling block-solve kernel): a single
                # (BLK, BT) fragment written through 16/32/48/64-wide T.Parallel loops
                # silently loses every block but the narrowest, measured as 1 071 wrong aqk
                # entries on L0-a.
                accs = []
                for a in row_blocks:
                    accs.append(T.alloc_fragment((BLK, BLK * (a + 1)), "float32"))
                for a, accA in zip(row_blocks, accs):
                    width = BLK * (a + 1)
                    for i, j in T.Parallel(BLK, width):
                        accA[i, j] = T.float32(0)
                    for dd in T.serial(dim_k):  # contraction outermost
                        for i, j in T.Parallel(BLK, width):
                            accA[i, j] = accA[i, j] + (
                                T.cast(qaT[dd, BLK * a + i], "float32")
                                * T.cast(kaT[dd, j], "float32")
                            )
                    for i, j in T.Parallel(BLK, width):
                        aq16[BLK * a + i, j] = T.cast(
                            T.if_then_else(
                                BLK * a + i >= j, accA[i, j], T.float32(0)
                            ),
                            dtype,
                        )
            T.copy(aq16[: nrows[0], :], aqk[0, base[0] : base[0] + nrows[0], ihv, 0:BT])

            # ---- phase 4: u = P (beta v), bv16 carries the scaled v ----
            with T.SimtVF(threads=THREADS):
                for i, dd in T.Parallel(BT, dim_v):
                    bv16[i, dd] = T.cast(
                        T.cast(bv16[i, dd], "float32") * bs[i, 0], dtype
                    )
                # The accumulator is shaped exactly like its access: dim_v here, dim_k in the
                # next phase (they differ only for a contract-legal K != V call).
                accU = T.alloc_fragment((BLK, dim_v), "float32")
                for a in row_blocks:
                    width = BLK * (a + 1)
                    for i, dd in T.Parallel(BLK, dim_v):
                        accU[i, dd] = T.float32(0)
                    for j in T.serial(width):
                        # The read stops at j = 16 (a + 1) - 1, so P's *block* upper triangle
                        # never takes part (DESIGN.md sec 1.6.1 O4); entries above the
                        # diagonal inside a diagonal block are read and meet the producer's
                        # exact zero.
                        for i, dd in T.Parallel(BLK, dim_v):
                            accU[i, dd] = accU[i, dd] + (
                                T.cast(P16[BLK * a + i, j], "float32")
                                * T.cast(bv16[j, dd], "float32")
                            )
                    for i, dd in T.Parallel(BLK, dim_v):
                        out16[BLK * a + i, dd] = T.cast(accU[i, dd], dtype)
            T.copy(out16[: nrows[0], 0:dim_v], u[0, base[0] : base[0] + nrows[0], ihv, 0:dim_v])

            # ---- phase 5: w = P (beta k~), bv16's second use ----
            with T.SimtVF(threads=THREADS):
                for i, dd in T.Parallel(BT, dim_k):
                    bv16[i, dd] = T.cast(
                        T.cast(ka16[i, dd], "float32") * bs[i, 0], dtype
                    )
                accW = T.alloc_fragment((BLK, dim_k), "float32")
                for a in row_blocks:
                    width = BLK * (a + 1)
                    for i, dd in T.Parallel(BLK, dim_k):
                        accW[i, dd] = T.float32(0)
                    for j in T.serial(width):
                        for i, dd in T.Parallel(BLK, dim_k):
                            accW[i, dd] = accW[i, dd] + (
                                T.cast(P16[BLK * a + i, j], "float32")
                                * T.cast(bv16[j, dd], "float32")
                            )
                    for i, dd in T.Parallel(BLK, dim_k):
                        out16[BLK * a + i, dd] = T.cast(accW[i, dd], dtype)
            T.copy(out16[: nrows[0], 0:dim_k], w[0, base[0] : base[0] + nrows[0], ihv, 0:dim_k])

            # ---- phase 6: qg, kg, dec (the ungated identities, stored as the contract says) ----
            T.copy(qa16[: nrows[0], :], qg[0, base[0] : base[0] + nrows[0], ihv, 0:dim_k])
            T.copy(ka16[: nrows[0], :], kg[0, base[0] : base[0] + nrows[0], ihv, 0:dim_k])
            # dec is written for the block's own ic, redundant blocks included (nobody reads
            # those rows; the source writes them too).
            T.copy(decr, dec[ic, ihv : ihv + 1, 0:dim_k])

    return tilelang.compile(main, target="ascend", out_idx=[-6, -5, -4, -3, -2, -1])


# ---------------------------------------------------------------------------
# Host inputs, launch and comparison
# ---------------------------------------------------------------------------


def _splits(lengths, chunk_size):
    """The ``(base, nrows)`` of every real chunk, in per-sequence restart order."""
    out = []
    start = 0
    for length in lengths:
        end = start + length
        for base in range(start, end, chunk_size):
            out.append((base, min(chunk_size, end - base)))
        start = end
    return out


def _contract_inverse(k, beta, lengths, *, chunk_size, l2norm, beta_sigmoid,
                      allow_neg_eigval, mode):
    """The caller's ``P``: the unit lower inverse the block-solve function produces.

    It is generated *self-consistently* with this call's ``k``/``beta`` (``P = (I +
    strict_tril(diag(beta) k~ k~^T))^-1``), then forced onto the contract exactly: the
    diagonal is 1 and everything above it is 0.  ``mode`` then rewrites one region so a
    test can prove the kernel's read set:

    ``contract``               - the producer's shape (nothing above the diagonal)
    ``block_upper_nan``        - the six 16 x 16 blocks above the block diagonal set to NaN
                                 (never read: L0-f)
    ``diag_strict_upper_nan``  - inside a diagonal block, j > i set to NaN (read, and
                                 multiplied by what is a zero in production: L0-f')
    ``diag_strict_upper_junk`` - the same region filled with finite junk (still read, so the
                                 result must match the dense fp64 golden: a read-set witness)
    """
    C = chunk_size
    total, heads, dim_k = k.shape[1], k.shape[2], k.shape[3]
    value_heads = beta.shape[2]
    group = value_heads // heads
    if mode not in (
        "contract",
        "block_upper_nan",
        "diag_strict_upper_nan",
        "diag_strict_upper_junk",
    ):
        raise ValueError(f"unknown inverse mode {mode!r}")
    k64, b64 = k.double(), beta.double()
    row = torch.arange(C)[:, None]
    col = torch.arange(C)[None, :]
    # Local (per chunk) coordinates: the block-upper region is never read, the strict upper
    # of a diagonal block is read and meets an exact zero in production.
    diag_upper = (row // BLK == col // BLK) & (col > row)
    block_upper = col // BLK > row // BLK
    junk = torch.arange(1.0, 1.0 + C * C, dtype=torch.float64).reshape(C, C) % 7.0 + 1.0
    eye = torch.eye(C, dtype=torch.float64)
    nan = float("nan")
    p = torch.zeros(1, total, value_heads, C, dtype=torch.float64)
    for base, n in _splits(lengths, C):
        for ihv in range(value_heads):
            ih = ihv // group
            key = k64[0, base : base + n, ih, :]
            step = b64[0, base : base + n, ihv]
            if beta_sigmoid:
                step = torch.sigmoid(step) * (2.0 if allow_neg_eigval else 1.0)
            if l2norm:
                key = key * torch.rsqrt((key * key).sum(-1, keepdim=True) + L2NORM_EPS)
            gram = (key @ key.transpose(0, 1)) * step.unsqueeze(1)
            lower = torch.eye(n, dtype=torch.float64) + torch.tril(gram, diagonal=-1)
            block = torch.zeros(C, C, dtype=torch.float64)
            block[:n, :n] = torch.linalg.inv(lower)
            # Force the contract exactly: no rounding residue above the diagonal, diagonal 1.
            block = torch.tril(block, diagonal=-1) + eye
            if mode == "block_upper_nan":
                block = torch.where(block_upper, torch.full_like(block, nan), block)
            elif mode == "diag_strict_upper_nan":
                block = torch.where(diag_upper, torch.full_like(block, nan), block)
            elif mode == "diag_strict_upper_junk":
                block = torch.where(diag_upper, junk, block)
            p[0, base : base + n, ihv, :] = block[:n, :]
    return p


def make_inputs(
    seq_lens,
    heads,
    dim_k,
    dtype,
    *,
    value_heads=None,
    dim_v=None,
    seed=0,
    l2norm=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    beta_value=None,
    key_value=None,
    zero_v=False,
    inverse_mode="contract",
    scale=None,
    lean=False,
):
    """One call's host inputs, at the harness magnitudes (``randn * 0.1``, ``rand * 0.5``).

    The distribution is the op's own ``gen_inputs``
    (``examples/TileOPs/tileops/workloads/linear_attention.py:207-210``): the 16-bit path's
    accuracy is set by ``beta * ||k||^2``, so a different distribution would measure the
    domain rather than the kernel.

    ``g`` is NaN-filled because nothing may read it: the scaffold hands the chunk region a
    ``torch.empty`` (``deltanet_fwd.py:443-451``), so an accidental read would be a read of
    uninitialised memory.
    """
    torch.manual_seed(seed)
    vh = heads if value_heads is None else value_heads
    dv = dim_k if dim_v is None else dim_v
    scale = dim_k**-0.5 if scale is None else float(scale)
    lengths = [int(x) for x in seq_lens]
    total = sum(lengths)
    num_sequences = len(lengths)
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    q = (torch.randn((1, total, heads, dim_k), dtype=torch.float32) * 0.1).to(dtype)
    if key_value is None:
        k = (torch.randn((1, total, heads, dim_k), dtype=torch.float32) * 0.1).to(dtype)
    else:
        k = torch.full((1, total, heads, dim_k), float(key_value), dtype=torch.float32).to(dtype)
    if zero_v:
        v = torch.zeros((1, total, vh, dv), dtype=dtype)
    else:
        v = (torch.randn((1, total, vh, dv), dtype=torch.float32) * 0.1).to(dtype)
    if beta_value is None:
        beta = (torch.rand((1, total, vh), dtype=torch.float32) * 0.5).to(dtype)
    else:
        beta = torch.full((1, total, vh), float(beta_value), dtype=torch.float32).to(dtype)
    inverse = _contract_inverse(
        k,
        beta,
        lengths,
        chunk_size=CHUNK,
        l2norm=l2norm,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        mode=inverse_mode,
    ).to(dtype)
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": torch.full((1, total, vh), float("nan"), dtype=torch.float32),
        "beta": beta,
        "cu": torch.tensor(cu, dtype=torch.int64),
        "inverse": inverse,
        "heads": heads,
        "value_heads": vh,
        "dim_k": dim_k,
        "dim_v": dv,
        "dtype": dtype,
        "scale": scale,
        "l2norm": l2norm,
        "beta_sigmoid": beta_sigmoid,
        "allow_neg_eigval": allow_neg_eigval,
        "lean": lean,
        "total": total,
        "num_sequences": num_sequences,
        "lengths": lengths,
        "cu_list": cu,
    }


def num_chunks_of(inputs):
    """The grid's chunk count: the source's ``GroupTiling.tile_upper_bound``."""
    return inputs["total"] // CHUNK + inputs["num_sequences"]


def _launch(inputs, *, typed=False):
    """Build the program and move the inputs; the six outputs are framework-allocated."""
    dtype = inputs["dtype"] if typed else _TORCH_TO_TL[inputs["dtype"]]
    kernel = chunk_prepare_program(
        inputs["heads"],
        inputs["value_heads"],
        inputs["dim_k"],
        inputs["dim_v"],
        CHUNK,
        dtype,
        inputs["scale"],
        inputs["l2norm"],
        inputs["total"],
        inputs["num_sequences"],
        lean=inputs["lean"],
        gate_mode="none",
        beta_sigmoid=inputs["beta_sigmoid"],
        allow_neg_eigval=inputs["allow_neg_eigval"],
    )
    dev = "npu"
    args = (
        inputs["q"].to(dev).contiguous(),
        inputs["k"].to(dev).contiguous(),
        inputs["v"].to(dev).contiguous(),
        inputs["g"].to(dev).contiguous(),
        inputs["beta"].to(dev).contiguous(),
        inputs["cu"].to(dev).contiguous(),
        inputs["inverse"].to(dev).contiguous(),
    )
    return kernel, args


def _run(inputs, *, typed=False):
    kernel, args = _launch(inputs, typed=typed)
    outs = kernel(*args)
    torch.npu.synchronize()
    return kernel, outs


def _expect_structure(inputs, outs, tag):
    """DESIGN.md sec 8.3 L0-a0: the six-output allocation contract, before any number.

    ``out_idx=[-6, -5, -4, -3, -2, -1]`` returns the six trailing parameters in declaration
    order; the device evidence for the mechanism is a two-output kernel
    (``CONST-950-ascend-multi-out-idx``), so the count, per-slot shape and per-slot dtype are
    asserted first - that separates "wrong allocation" from "wrong arithmetic".
    """
    if not isinstance(outs, (list, tuple)):
        raise AssertionError(f"{tag}: out_idx returned {type(outs)!r}, expected a list")
    if len(outs) != 6:
        raise AssertionError(f"{tag}: out_idx returned {len(outs)} tensors, expected 6")
    total, vh, dk, dv = inputs["total"], inputs["value_heads"], inputs["dim_k"], inputs["dim_v"]
    chunks = num_chunks_of(inputs)
    want = (
        ("w", (1, total, vh, dk), inputs["dtype"]),
        ("u", (1, total, vh, dv), inputs["dtype"]),
        ("qg", (1, total, vh, dk), inputs["dtype"]),
        ("kg", (1, total, vh, dk), inputs["dtype"]),
        ("aqk", (1, total, vh, CHUNK), inputs["dtype"]),
        ("dec", (chunks, vh, dk), torch.float32),
    )
    for slot, (name, shape, dtype) in enumerate(want):
        got = outs[slot]
        if tuple(got.shape) != tuple(shape):
            raise AssertionError(
                f"{tag}: slot {slot} ({name}) has shape {tuple(got.shape)}, "
                f"DESIGN.md sec 4.2 says {tuple(shape)}"
            )
        if got.dtype != dtype:
            raise AssertionError(
                f"{tag}: slot {slot} ({name}) has dtype {got.dtype}, expected {dtype}"
            )
    return [tuple(t[1]) for t in want], [t[2] for t in want]


def _check_16bit(name, got, want, dtype):
    """Compare one 16-bit output against the fp64 golden, one store step wide where larger.

    The literal bound is ``atol + rtol * |ref|`` from the op's prefill verification; it is
    tighter than one rounding unit of a 16-bit store for ``|x| < 0.95``, so an element whose
    fp32 value sits on a rounding boundary may differ by exactly one store step.  Both counts
    are returned and printed, so a boundary straddle is not read as an accuracy loss.
    """
    atol, rtol = _TOL[dtype]
    got32 = got.float()
    want32 = want.float()
    holes = int(torch.isnan(got32).sum())
    if holes:
        raise AssertionError(f"{name}: {holes} of {got32.numel()} slots were never written")
    diff = (got32 - want32).abs()
    literal = atol + rtol * want32.abs()
    step = want32.abs().clamp_min(torch.finfo(dtype).tiny) * torch.finfo(dtype).eps
    bound = torch.maximum(literal, step)
    bad = int((diff > bound).sum())
    strict = int((diff > literal).sum())
    if bad:
        flat = int(diff.argmax())
        raise AssertionError(
            f"{name}: {bad}/{diff.numel()} elements exceed {atol}/{rtol} "
            f"(max_abs_diff={diff.max().item():.6e}, ref={want32.flatten()[flat].item():.6e})"
        )
    return diff.max().item(), float((diff / step).max().item()), strict


def _check_dec(name, got, want):
    """``dec`` is fp32 and identically 1.0 on an ungated build: judged exactly, not by tolerance."""
    got32 = got.float()
    if got.dtype != torch.float32:
        raise AssertionError(f"{name}: dec has dtype {got.dtype}, the contract says float32")
    holes = int(torch.isnan(got32).sum())
    if holes:
        raise AssertionError(f"{name}: {holes} dec slots were never written")
    if not torch.equal(got32, torch.ones_like(got32)):
        raise AssertionError(
            f"{name}: dec is not identically 1.0 (ungated: exp2(gc == 0) is exactly 1)"
        )
    if not torch.equal(got32.cpu(), want.float()):
        raise AssertionError(f"{name}: dec differs from the reference")
    return 0.0


def run_case(
    name,
    seq_lens,
    heads,
    dim_k,
    dtype=torch.bfloat16,
    *,
    dim_v=None,
    value_heads=None,
    l2norm=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    seed=0,
    beta_value=None,
    key_value=None,
    zero_v=False,
    inverse_mode="contract",
    scale=None,
    lean=False,
    expected_blocks=None,
    quiet=False,
):
    """One call: inputs -> kernel -> fp64 golden -> the six outputs, all compared."""
    inputs = make_inputs(
        seq_lens,
        heads,
        dim_k,
        dtype,
        value_heads=value_heads,
        dim_v=dim_v,
        seed=seed,
        l2norm=l2norm,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        beta_value=beta_value,
        key_value=key_value,
        zero_v=zero_v,
        inverse_mode=inverse_mode,
        scale=scale,
        lean=lean,
    )
    _kernel, outs = _run(inputs)
    shapes, dtypes = _expect_structure(inputs, outs, name)
    refs = golden_chunk_prepare(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["beta"],
        inputs["cu"],
        inputs["inverse"],
        chunk_size=CHUNK,
        scale=inputs["scale"],
        l2norm=l2norm,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
    )
    stats = []
    for slot in range(5):
        stats.append(_check_16bit(f"{name}.{OUT_NAMES[slot]}", outs[slot].cpu(), refs[slot], dtype))
    dec_max = _check_dec(f"{name}.dec", outs[slot + 1].cpu(), refs[5])
    blocks = num_chunks_of(inputs) * inputs["value_heads"]
    if expected_blocks is not None and blocks != expected_blocks:
        raise AssertionError(f"{name}: {blocks} blocks, the design plans {expected_blocks}")
    if not quiet:
        detail = " ".join(
            f"{OUT_NAMES[s]}={stats[s][0]:.2e}/{stats[s][1]:.2f}/{stats[s][2]}"
            for s in range(5)
        )
        print(
            f"  OK {name}: seq={list(seq_lens)} H={heads}/HV{inputs['value_heads']} "
            f"K={dim_k}/V{inputs['dim_v']} {str(dtype)[6:]} l2={int(l2norm)} "
            f"bsig={int(beta_sigmoid)} neg={int(allow_neg_eigval)} lean={int(lean)} "
            f"inv={inverse_mode} tokens={inputs['total']} chunks={num_chunks_of(inputs)} "
            f"blocks={blocks} | {detail} | dec={dec_max:.1f} "
            f"(max_abs/max_store_step/literal_viol)",
            flush=True,
        )
    return outs, refs


def _same_bits(tag, a, b):
    """Six outputs compared bit for bit."""
    for slot in range(6):
        if not torch.equal(a[slot], b[slot]):
            diff = (a[slot].float() - b[slot].float()).abs()
            raise AssertionError(
                f"{tag}: output {OUT_NAMES[slot]} moved "
                f"(max_abs_diff={torch.nan_to_num(diff).max().item():.3e}, "
                f"{int(torch.isnan(a[slot].float()).sum())} NaN slots)"
            )


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def run_L0():
    """DESIGN.md sec 8.3: the threshold cases L0-a0 .. L0-n, in that order."""
    print("L0: chunk-prepare threshold cases (DESIGN.md sec 8.3)", flush=True)

    # L0-a0: the allocation contract first.  Six outputs are a two-output device result
    # extrapolated, so the count, every shape and every dtype are asserted before a single
    # number is compared - which separates "wrong allocation" from "wrong arithmetic".
    inputs = make_inputs([64], 1, 64, torch.bfloat16, seed=1)
    _kernel, outs = _run(inputs)
    shapes, dtypes = _expect_structure(inputs, outs, "L0-a0")
    print(
        "  OK L0-a0: len(ret)=6, "
        + " ".join(
            f"{OUT_NAMES[s]}{tuple(shapes[s])}/{str(dtypes[s])[6:]}"
            for s in range(6)
        ),
        flush=True,
    )

    # L0-a: the minimum shape - one chunk, one value head, one 64-token sequence.
    run_case("L0-a", [64], 1, 64, torch.bfloat16, seed=1, expected_blocks=2)

    # L0-b: two value heads, fp16, one redundant block (real chunks 2, grid 3).
    run_case("L0-b", [128], 2, 64, torch.float16, seed=2, expected_blocks=6)

    # L0-c: a short last chunk (100 = 64 + 36) and a second sequence that starts at token
    # 100 - not a multiple of 64, so a global chunk grid would put the tail 36 tokens in the
    # wrong rows (TRAP-blocksolve-a-chunk-grid-per-sequence).
    run_case("L0-c", [100, 200], 2, 128, torch.bfloat16, seed=3, expected_blocks=12)

    # L0-d: the varlen-ragged layout at head 4 - a 1-token sequence, a 63-token one, 16 and
    # 48 full chunks, and two redundant blocks (the grid's upper bound is 68).
    run_case("L0-d", [1, 63, 1000, 3032], 4, 64, torch.bfloat16, seed=4, expected_blocks=272)

    # L0-e: hard gate - the build must not touch g at all.  Two runs of the same inputs, one
    # with a NaN g and one with a finite gate, must agree bit for bit.  (The scaffold hands
    # the chunk region g = torch.empty.)
    nan_inputs = make_inputs([64], 1, 64, torch.bfloat16, seed=1)
    fin_inputs = make_inputs([64], 1, 64, torch.bfloat16, seed=1)
    fin_inputs["g"] = torch.full_like(fin_inputs["g"], -0.5)
    _k1, nan_out = _run(nan_inputs)
    _k2, fin_out = _run(fin_inputs)
    _same_bits("L0-e", nan_out, fin_out)
    print("  OK L0-e: g is never read (NaN fill vs a finite gate agree bitwise)", flush=True)

    # L0-f: the triangular P contraction must not read the six 16 x 16 blocks above P's block
    # diagonal (the *block level* contract - inside a diagonal block the entries are read and
    # meet the producer's exact zero, see L0-f').
    clean = make_inputs([64], 1, 64, torch.bfloat16, seed=1)
    poison = make_inputs([64], 1, 64, torch.bfloat16, seed=1, inverse_mode="block_upper_nan")
    _k3, clean_out = _run(clean)
    _k4, poison_out = _run(poison)
    _same_bits("L0-f", clean_out, poison_out)
    print(
        "  OK L0-f: NaN in P's block upper triangle moves nothing (6 outputs bitwise equal)",
        flush=True,
    )

    # L0-f': NOT a criterion - a shape record of the known boundary.  Inside a diagonal block
    # j > i is read and multiplied by what production writes as an exact 0, so a NaN there
    # propagates through 0 * NaN into w/u.  Report only.
    diag = make_inputs(
        [64], 1, 64, torch.bfloat16, seed=1, inverse_mode="diag_strict_upper_nan"
    )
    _k5, diag_out = _run(diag)
    moved = [int(torch.isnan(diag_out[s].float()).sum()) for s in range(6)]
    print(
        "  NOTE L0-f': diagonal-block strict upper poisoned -> NaN slots "
        f"{dict(zip(OUT_NAMES, moved))} (expected in w/u; read set recorded in DESIGN 1.6.1 O4)",
        flush=True,
    )

    # L0-f'': the same region filled with finite junk instead - now the read is *observable in
    # the numbers*: the kernel reads those entries, so it must match the dense fp64 golden.
    run_case(
        "L0-f''",
        [64],
        1,
        64,
        torch.bfloat16,
        seed=1,
        inverse_mode="diag_strict_upper_junk",
        expected_blocks=2,
    )

    # L0-g: GQA - four value heads over two key heads (ih = ihv // 2).
    run_case("L0-g", [128], 2, 64, torch.bfloat16, value_heads=4, seed=5, expected_blocks=12)

    # L0-h: both sides of the normalisation branch (rsqrt vs identity, and the vertical scan).
    run_case("L0-h1", [256], 2, 64, torch.bfloat16, seed=6, expected_blocks=10)
    run_case("L0-h2", [256], 2, 64, torch.bfloat16, seed=6, l2norm=True, expected_blocks=10)

    # L0-i: the step transforms - raw logits and the doubled sigmoid.
    run_case(
        "L0-i",
        [64],
        1,
        64,
        torch.bfloat16,
        seed=7,
        beta_sigmoid=True,
        allow_neg_eigval=True,
        expected_blocks=2,
    )

    # L0-j: beta = 0 => w = u = 0 exactly (P @ 0), everything else unchanged.
    outs_j, _refs_j = run_case(
        "L0-j", [64], 1, 64, torch.bfloat16, seed=8, beta_value=0.0, expected_blocks=2
    )
    for slot in (0, 1):
        live = int(torch.count_nonzero(outs_j[slot]))
        if live:
            raise AssertionError(f"L0-j: {OUT_NAMES[slot]} has {live} non-zero entries at beta=0")
    print("  OK L0-j: beta=0 gives w = u = 0 bitwise", flush=True)

    # L0-k: k = 0 => aqk = kg = w = 0 and u still non-zero (l2norm off: k~ is exactly 0).
    outs_k, _refs_k = run_case(
        "L0-k", [64], 1, 64, torch.bfloat16, seed=9, key_value=0.0, expected_blocks=2
    )
    for slot in (0, 3, 4):
        live = int(torch.count_nonzero(outs_k[slot]))
        if live:
            raise AssertionError(f"L0-k: {OUT_NAMES[slot]} has {live} non-zero entries at k=0")
    if int(torch.count_nonzero(outs_k[1])) == 0:
        raise AssertionError("L0-k: u collapsed with k - beta*v must survive")
    print("  OK L0-k: k=0 gives aqk = kg = w = 0, u untouched", flush=True)

    # L0-l: flag compatibility - lean only moves *when* the source writes, so both builds
    # must produce the same bytes.
    lean_in = make_inputs([128], 2, 64, torch.float16, seed=2, lean=True)
    plain_in = make_inputs([128], 2, 64, torch.float16, seed=2, lean=False)
    _k6, lean_out = _run(lean_in)
    _k7, plain_out = _run(plain_in)
    _same_bits("L0-l", lean_out, plain_out)
    print("  OK L0-l: lean=True matches lean=False bitwise", flush=True)

    # L0-m: the cheapest race / empty-kernel probe - one build six times, bitwise.
    six = make_inputs([128], 2, 64, torch.float16, seed=2)
    first = None
    for run in range(6):
        _k8, got = _run(six)
        if first is None:
            first = [t.clone() for t in got]
        elif not torch.equal(first[0], got[0]) or not torch.equal(first[4], got[4]):
            raise AssertionError(f"L0-m: run {run} differs from run 0 bitwise")
    print("  OK L0-m: six consecutive runs of one build agree bitwise", flush=True)

    # L0-n: store coverage.  Every token row belongs to exactly one real chunk, so no slot
    # may stay unwritten: the check is "no NaN anywhere" plus a full match against the fp64
    # golden (a hole cannot equal the reference), and dec must be exactly ones.  The outputs
    # are framework-allocated (out_idx), so they cannot be pre-filled with NaN here.
    run_case("L0-n", [100, 200], 2, 128, torch.bfloat16, seed=3, expected_blocks=12)
    print("  OK L0-n: all six outputs fully written, dec identically 1.0", flush=True)


# The manifest's prefill / varlen rows that reach this kernel (linear_attention.yaml), with
# the batch unrolled into a packed offset list and the logical block count DESIGN.md sec 5.5
# plans for each: (name, seq_lens, value_heads, dim, l2norm, blocks).
L1_WORKLOADS = [
    ("deltanet-fwd-smoke", [128, 128], 4, 64, False, 24),
    ("prefill-2k", [2048, 2048], 4, 64, False, 264),
    ("prefill-8k", [8192, 8192], 4, 64, False, 1032),
    ("prefill-16k", [16384, 16384], 4, 64, False, 2056),
    ("prefill-4k", [4096], 16, 128, False, 1040),
    ("prefill-12k-continued", [12288, 12288], 4, 64, False, 1544),
    ("varlen-4x1k", [1024, 1024, 1024, 1024], 4, 64, False, 272),
    ("varlen-ragged", [1, 63, 1000, 3032], 16, 128, False, 1088),
    ("prefill-3000", [3000, 3000], 4, 64, False, 380),
    ("prefill-l2norm-4k", [4096], 16, 128, True, 1040),
    ("prefill-l2norm-ragged", [1, 59, 937, 2003], 6, 64, True, 300),
    ("deltanet-1.3b-continue", [257], 16, 128, True, 80),
    ("deltanet-1.3b-cont-b4", [257, 257, 257, 257], 16, 128, True, 320),
]


def run_L1(dtypes=(torch.bfloat16, torch.float16)):
    """Every manifest prefill / varlen row this kernel serves, at its real shape."""
    print("L1: manifest prefill and varlen workloads", flush=True)
    for dtype in dtypes:
        for case, seq_lens, heads, dim, l2norm, blocks in L1_WORKLOADS:
            run_case(
                f"{case}-{str(dtype)[6:]}",
                list(seq_lens),
                heads,
                dim,
                dtype,
                seed=100 + len(seq_lens),
                l2norm=l2norm,
                expected_blocks=blocks,
            )


def _unit_mac(dim, l2norm):
    """MAC of one (chunk, value head) unit: DESIGN.md sec 5.1's closed form.

    Three triangular products of ``sum_a 16 * 16 (a + 1) = 2 560`` terms, plus the two row
    norms (``2 * 64 * dim``) when the call normalises.
    """
    return 3 * 2560 * dim + (128 * dim if l2norm else 0)


def _artifact_ub_bytes(kernel):
    """The UB size this build asks the runtime for, read from the generated host source.

    ``JITKernel.resource_usage`` is empty on this backend, so the footprint DESIGN.md sec 4.5
    budgets is only observable here (CONST-950-ub-footprint-from-artifact).
    """
    path = os.path.join(kernel._tilelang_cache_path, "host_kernel.c")
    with open(path) as handle:
        text = handle.read()
    sizes = [int(x) for x in re.findall(r"\(int64_t\)(\d+)", text) if int(x) >= 1024]
    if not sizes:
        raise AssertionError(f"no UB size literal found in {path}")
    return max(sizes), path


def _bench(kernel, args, iters=10, warmup=3):
    """Host wall clock, two passes, single value (msprof is not obtainable on this part)."""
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
    """Wall clock of the served workloads and the artifact's UB footprint."""
    print("L2: wall clock (us, launch included) and the artifact's UB", flush=True)
    for case, seq_lens, heads, dim, l2norm, blocks in L1_WORKLOADS:
        if case not in ("prefill-4k", "prefill-16k", "varlen-ragged"):
            continue
        inputs = make_inputs(seq_lens, heads, dim, torch.bfloat16, seed=7, l2norm=l2norm)
        kernel, args = _launch(inputs)
        used, path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(
                f"{case}: the artifact asks for {used} B of UB, over the measured {UB_LIMIT} B"
            )
        sec = _bench(kernel, args)
        chunks = num_chunks_of(inputs)
        gmac = chunks * heads * _unit_mac(dim, l2norm) / 1e9
        print(
            f"  {case}: blocks={chunks * heads} ({blocks} planned) {gmac:.4f} GMAC "
            f"wall={sec * 1e6:.0f} us ({gmac / sec / 1e3:.3f} T MAC/s) "
            f"ub={used} B of {UB_LIMIT} ({100.0 * used / UB_LIMIT:.1f}%) "
            f"[{os.path.dirname(path)}]",
            flush=True,
        )


def _g_transfers(kernel):
    """How many GM readers the emitted kernel has for its ``g`` parameter.

    A NaN-filled ``g`` proves the *numbers* do not depend on ``g``; it cannot prove the block
    issues no transfer (a discarded read would look the same).  The generated source is the
    machine check: an ungated build must contain no ``asc_copy_gm2ub*`` whose source operand
    is ``g`` at all (the scaffold hands the chunk region a ``torch.empty``, so any such read
    is a read of uninitialised memory).
    """
    return len(re.findall(r"\(&\(g\[", kernel.get_kernel_source()))


def _store_sites(kernel):
    """How many UB -> GM copies the emitted kernel has (the six outputs are six stores)."""
    return len(re.findall(r"asc_copy_ub2gm", kernel.get_kernel_source()))


def run_boundary():
    """Flag combinations, degenerate inputs, a K != V call and the build-time refusals."""
    print("boundary: flag combinations, degenerate values, refusals", flush=True)

    # The hard gate at the level the numbers cannot see: the ungated build's emitted code has
    # no g transfer, and all six outputs have a store site.
    inputs = make_inputs([128], 2, 64, torch.bfloat16, seed=11)
    kernel, _args = _launch(inputs)
    got = _g_transfers(kernel)
    if got != 0:
        raise AssertionError(f"boundary: an ungated build emits {got} transfers of g")
    sites = _store_sites(kernel)
    if sites < 6:
        raise AssertionError(f"boundary: only {sites} UB->GM stores for six outputs")
    print(f"  OK bnd-g-transfers: 0 GM reads of g, {sites} UB->GM stores", flush=True)

    # fp16 on the narrow key, no normalisation.
    run_case("bnd-fp16", [192], 2, 64, torch.float16, seed=31)
    # l2norm on the 128-wide key (the rsqrt branch with the widest row).
    run_case("bnd-128-l2", [128], 1, 128, torch.bfloat16, seed=32, l2norm=True)
    # dim_k != dim_v is contract-legal (unused by the manifest): u takes [0:V], w takes [0:K].
    run_case(
        "bnd-k64-v128", [64], 1, 64, torch.bfloat16, dim_v=128, seed=33, expected_blocks=2
    )
    # A 96-wide key: the guard is "a multiple of 32", not "64 or 128".
    run_case("bnd-d96", [64], 1, 96, torch.bfloat16, seed=34, expected_blocks=2)
    # beta = 1 (the largest step the harness domain reaches).
    run_case("bnd-beta-one", [128], 2, 128, torch.bfloat16, seed=35, beta_value=1.0)
    # One token in the whole call: nrows = 1, so w = P[0,0] beta_0 k~[0] and aqk is one entry.
    run_case("bnd-one-token", [1], 1, 64, torch.bfloat16, seed=36, expected_blocks=1)
    # 63 tokens: a short single chunk.
    run_case("bnd-63-tokens", [63], 1, 64, torch.bfloat16, seed=37, expected_blocks=1)
    # v = 0: u = P @ 0 = 0 while everything else stands.
    outs_v, _ = run_case(
        "bnd-zero-v", [64], 1, 64, torch.bfloat16, seed=38, zero_v=True, expected_blocks=2
    )
    if int(torch.count_nonzero(outs_v[1])):
        raise AssertionError("bnd-zero-v: u is not exactly zero at v = 0")
    # Eight sequences of 128 tokens: the per-sequence window arithmetic at N = 8 with a
    # 64-aligned grid and 8 redundant blocks in the bound.
    run_case(
        "bnd-many-sequences", [128] * 8, 2, 64, torch.bfloat16, seed=39, expected_blocks=48
    )
    # A sequence count at the documented bound of the value-expression window scan (DESIGN.md
    # sec 0.6 R2: the scalar scan stays N <= 8; the manifest reaches N = 4).  A 1-token chunk
    # is covered by bnd-one-token and L0-d; a *many-sequence, tiny-total* shape (e.g. 16 x 1
    # token) is not built here - layout inference does not terminate on it inside the
    # compiler (recorded in RETROSPECTIVE.md).

    # The scaffold's own call form: a torch dtype instead of the string
    # ``str(call.dtype).removeprefix("torch.")``, plus the keyword ``lean`` it passes.  It
    # must build the same numbers.
    probe = make_inputs([128], 2, 64, torch.bfloat16, seed=41)
    _k_str, out_str = _run(probe)
    _k_typed, out_typed = _run(probe, typed=True)
    _same_bits("bnd-scaffold-call", out_str, out_typed)
    print("  OK bnd-scaffold-call: the torch-dtype build matches bitwise", flush=True)

    # Builds outside the contract must refuse rather than compute something else.
    base = dict(
        heads=2,
        value_heads=2,
        dim_k=64,
        dim_v=64,
        chunk_size=CHUNK,
        dtype="bfloat16",
        scale=0.125,
        l2norm=False,
        total_tokens=128,
        num_seqs=1,
        gate_mode="none",
    )
    for kwargs, label, error in (
        ({"gate_mode": "channel"}, "gate-channel", NotImplementedError),
        ({"gate_mode": "head"}, "gate-head", NotImplementedError),
        ({}, "gate-default-channel", NotImplementedError),
        ({"chunk_size": 24}, "chunk24", ValueError),
        ({"dim_k": 48}, "dk48", ValueError),
        ({"dim_v": 40}, "dv40", ValueError),
        ({"dtype": "float32"}, "dtype-fp32", ValueError),
        ({"value_heads": 3}, "heads-not-a-multiple", ValueError),
        ({"total_tokens": 0}, "no-tokens", ValueError),
        ({"num_seqs": 0}, "no-sequences", ValueError),
    ):
        args = dict(base)
        args.update(kwargs)
        if label == "gate-default-channel":
            # No keyword at all: the source's own default is gate_mode="channel".
            args.pop("gate_mode")
        try:
            chunk_prepare_program(**args)
        except error:
            print(f"  OK bnd-refuse-{label}: {error.__name__}", flush=True)
        else:
            raise AssertionError(f"{label} must be refused with {error.__name__}")

    # The artifact's UB of every flag combination this suite exercised must stay under the
    # measured limit (DESIGN.md sec 4.5 sums 115 840 B at D = 128, 66 432 B at D = 64).
    for dim, l2norm, label in (
        (128, True, "D=128-l2"),
        (128, False, "D=128"),
        (64, True, "D=64-l2"),
        (64, False, "D=64"),
    ):
        probe = make_inputs([128], 2, dim, torch.bfloat16, seed=42, l2norm=l2norm)
        kernel, _a = _launch(probe)
        used, _path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(f"{label}: {used} B of UB is over {UB_LIMIT} B")
        print(f"  OK ub-{label}: {used} B of {UB_LIMIT}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0", choices=["L0", "L1", "L2", "boundary", "all"])
    parser.add_argument(
        "--l1-dtype",
        default="both",
        choices=["both", "bfloat16", "float16"],
        help="which activation dtype(s) the L1 workload sweep runs",
    )
    args = parser.parse_args()
    checks = {
        "L0": run_L0,
        "L1": lambda: run_L1(
            {
                "both": (torch.bfloat16, torch.float16),
                "bfloat16": (torch.bfloat16,),
                "float16": (torch.float16,),
            }[args.l1_dtype]
        ),
        "L2": run_L2,
        "boundary": run_boundary,
    }
    for run in checks.values() if args.level == "all" else [checks[args.level]]:
        run()
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
