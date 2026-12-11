# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Sequential chunk scan of the delta-rule chunked prefill (Ascend 950PR).

The migrated function ``chunk_scan_program`` of ``DeltaNetFwdOp`` (GPU source
``src/tileops/kernels/linear_attention/kda/chunk_programs.py:372-498``).  One block
walks every 64-token chunk of one ``(sequence, value head, value-column slice)`` in
order, carrying the FP32 state:

    vn_c = u_c - W_c S_c                      # the WY vector of the chunk
    O_c  = qt_c S_c + A_c vn_c                # A = tril(qt kt^T), S is the *pre* state
    S_{c+1} = diag(dec_c) S_c + kt_c^T vn_c   # dec is exactly 1 on an ungated call

and writes ``o`` (activation dtype) per token and ``ht`` (fp32) per sequence.  The six
chunk-local tensors ``w/u/qt/kt/A/dec`` are the outputs of the direct upstream function
``chunk_prepare_program``; ``A``'s strict upper triangle is the exact 0 that upstream
writes, which lets the ``A vn`` contraction stop at the row block's last row
(DESIGN.md sec 1.6.1 O4).

NPU algorithm (DESIGN.md sec 0.6 family C4, pseudocode sec 3.3): a flat 1-D grid of
``num_seqs * HV * (V / value_tile)`` tasks, one block per task, 128 lanes, no Cube and
no L1/L0.  The state slice ``hm[K, BV]`` stays in UB as fp32 across the whole walk (the
source re-materialises a 16-bit copy per chunk; this design has zero intermediate
16-bit materialisations and rounds only at the ``o`` store).  Inside a chunk the four
products are vector matrix products with the *contraction outermost* and a 16-row block
of output rows resident in the VF frame's registers, which is what gives the block its
instruction level parallelism.  The value columns of a wide slice are processed in
column blocks of at most 64 (UB budget), and the last chunk of a sequence may be
partial: the load is a narrow-extent copy, ``vn``'s rows past the end are an exact 0 by
select, only ``kt``'s tail rows are zeroed (the only tail rows that meet a contraction),
and ``o`` is stored back with the same runtime extent.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 chunk_scan_program.py --level L0
"""

import argparse
import functools
import importlib.util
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
# One vector core's lanes (the source's ``threads=256`` stays in the signature but a
# block runs on one AIV core; DESIGN.md sec 0.5 O11).
THREADS = 128
# Rows per row block, per product.  RQ == RP keeps oacc's write and its read-modify-write
# on one lane mapping (DESIGN.md sec 1.6.3).
RW = 16   # vn = u - W S
RQ = 16   # o = qt S
RP = 16   # o += A vn
RS = 16   # S = S dec + kt^T vn
# Widest UB column block of the chunk working set (NVB = min(BV, MAXB)).
MAXB = 64
# Measured usable UB on this part (DESIGN.md sec 4.5): the configured 253952 B is not
# reachable -- 221312 B was refused and 221184 B accepted by the sibling functions.
UB_LIMIT = 221184

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.int32: "int32",
    torch.int64: "int64",
}
# The op's prefill tolerances, read from examples/TileOPs/tests/ops/test_deltanet_fwd.py
# (_tolerances: float16 -> atol/rtol 1e-3, state_atol 3e-3; everything else 1.6e-2).
_TOL = {torch.bfloat16: (1.6e-2, 1.6e-2), torch.float16: (1e-3, 1e-3)}
_STATE_ATOL = {torch.bfloat16: 1.6e-2, torch.float16: 3e-3}
# The two outputs, in the order out_idx = [-2, -1] returns them.
OUT_NAMES = ("o", "ht")


# ---------------------------------------------------------------------------
# Golden: fp64 reference of the mathematical contract (DESIGN.md sec 8.1)
# ---------------------------------------------------------------------------


def golden_chunk_scan(w, u, qg, kg, aqk, dec, h0, cu_seqlens, *, chunk=CHUNK):
    """fp64 reference of DESIGN.md sec 0.1, never of the optimised formula.

    ``w``/``qg``/``kg`` are ``(1, T, HV, K)``, ``u`` is ``(1, T, HV, V)``, ``aqk`` is
    ``(1, T, HV, C)``, ``dec`` is ``(num_chunks, HV, K)`` fp32, ``h0`` is
    ``(N, HV, K, V)`` fp32 (key-major) and ``cu_seqlens`` is ``(N+1,)`` int64.  Returns
    ``(o, ht)`` in fp64.

    Layout convention (REVIEW.md suggestion 5): ``h0``/``ht`` are **always** key-major
    ``[N, HV, K, V]`` here.  The kernel's ``state_v_first=True`` build stores them as
    ``[N, HV, V, K]``, which is a GM storage choice of that call only, so a caller with
    the transposed layout transposes before and after this function instead of the
    reference growing a second branch.

    Deliberately different from the kernel in every implementation choice that is not
    contract: no column blocks, no row blocks, no lower-triangular crop of ``A`` (the
    crop is an optimisation resting on the producer's exact zeros) and no intermediate
    16-bit rounding.  The chunk grid restarts at every sequence start
    (TRAP-blocksolve-a-chunk-grid-per-sequence), and ``dec`` is indexed by that
    per-sequence chunk offset, not by the in-sequence index.
    """
    HV, K, V = w.shape[2], w.shape[3], u.shape[3]
    total = w.shape[1]
    o = torch.zeros(1, total, HV, V, dtype=torch.float64)
    ht = h0.double().clone()
    ic = 0
    for s in range(cu_seqlens.numel() - 1):
        lo, hi = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        for base in range(lo, hi, chunk):
            n = min(chunk, hi - base)
            for h in range(HV):
                st = ht[s, h]
                wv = w[0, base : base + n, h].double()
                uv = u[0, base : base + n, h].double()
                qv = qg[0, base : base + n, h].double()
                kv = kg[0, base : base + n, h].double()
                av = aqk[0, base : base + n, h, :n].double()
                vn = uv - wv @ st
                o[0, base : base + n, h] = qv @ st + av @ vn
                # diag(dec) S scales the *key* rows: the dec datum is one value per
                # key (source: ``state_f[i, j] * dec[chunk, ihv, i]``), so it enters as a
                # column (K, 1) and broadcasts across the value axis.  With K == V the
                # wrong axis is silent whenever dec is the same for every key, which is
                # why the synthetic dec of the test cases is ramped per key.
                ht[s, h] = (
                    st * dec[ic, h].double().unsqueeze(1) + kv.transpose(0, 1) @ vn
                )
            ic += 1
    return o, ht


def ref_token_delta_rule(q, k, v, beta, cu_seqlens, *, scale, h0=None):
    """fp64 token-level ungated delta rule from the unrounded ``q,k,v,beta``.

    The chunk form above is a *contract* only if it equals this per-token recurrence, so
    this reference (deliberately written with no notion of a chunk) is the anchor: the
    generator is right when the two agree to fp64 rounding (DESIGN.md sec 8.1 / the
    Part 3 contract check of ``verify_equiv.py``).
    """
    heads, K = q.shape[2], q.shape[3]
    V = v.shape[3]
    total = q.shape[1]
    q64 = q.double().reshape(-1, heads, K)
    k64 = k.double().reshape(-1, heads, K)
    v64 = v.double().reshape(-1, heads, V)
    b64 = beta.double().reshape(-1, heads)
    o = torch.zeros(1, total, heads, V, dtype=torch.float64)
    ht = torch.zeros(cu_seqlens.numel() - 1, heads, K, V, dtype=torch.float64)
    for s in range(cu_seqlens.numel() - 1):
        lo, hi = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        cur = (
            torch.zeros(heads, K, V, dtype=torch.float64)
            if h0 is None
            else h0[s].double().clone()
        )
        for row in range(lo, hi):
            old = torch.einsum("hk,hkv->hv", k64[row], cur)
            vn = b64[row].unsqueeze(-1) * (v64[row] - old)
            inter = torch.einsum("hk,hkv->hv", q64[row] * scale, cur)
            intra = (q64[row] * scale * k64[row]).sum(-1, keepdim=True) * vn
            o[0, row] = inter + intra
            cur = cur + k64[row].unsqueeze(-1) * vn.unsqueeze(-2)
        ht[s] = cur
    return o, ht


# ---------------------------------------------------------------------------
# Kernel (DESIGN.md sec 3.3)
# ---------------------------------------------------------------------------


def _chunk_offset(iseq, cu, num_seqs):
    """The chunk offset ``dec`` was written along, as one value expression.

    ``GroupTiling.cumsum_offsets``: ``chunk0 = sum_{s < iseq} ceil((cu[s+1]-cu[s]) / CHUNK)``.
    Plain Python (not a traced body), so ``range`` unrolls at trace time and each
    sequence's tile count appears exactly once -- nesting it as ``if_then_else`` would
    repeat the accumulator in both arms and blow the expression tree up
    (TRAP-950-value-expr-metadata-duplication).
    """
    total = T.cast(0, "int32")
    for s in range(num_seqs):
        cnt = T.ceildiv(T.cast(cu[s + 1], "int32") - T.cast(cu[s], "int32"), CHUNK)
        total = total + T.if_then_else(s < iseq, cnt, 0)
    return total


def _dt(value):
    """The backend dtype name of a torch dtype / 'torch.x' / 'x' (the scaffold passes both)."""
    name = str(value).rsplit(".", 1)[-1]
    if name not in _TORCH_TO_TL.values():
        raise ValueError(f"chunk_scan: unsupported dtype {value!r}")
    if name == "float32":
        raise ValueError("chunk_scan: the activation dtype is 16-bit (o and the five inputs)")
    return name


def chunk_scan_program(
    value_heads,
    dim_k,
    dim_v,
    chunk_size,
    dtype,
    total_tokens,
    num_seqs,
    threads=256,
    value_tile=None,
    *,
    state_v_first=False,
):
    """Build the scan for one static packed shape (the source's own signature).

    ``threads`` stays in the signature (the source's 8th positional argument) but does
    not drive the lane count: one block runs on one AIV core, so the VF frame uses 128
    lanes whatever is passed.  The four build-time constants are ``value_tile`` (the
    value-column width of one block, ``None`` = the whole width), ``state_v_first`` (the
    ``h0``/``ht`` storage order) and the shape itself -- everything is specialised, and
    ``_build`` is cached exactly like the source's ``lru_cache(64)``.

    The dtype is normalised first, so the scaffold's ``str(torch.bfloat16)[6:]`` form and
    a plain ``torch.bfloat16`` hit the same cache entry instead of building twice.
    """
    return _build(
        int(value_heads),
        int(dim_k),
        int(dim_v),
        int(chunk_size),
        _dt(dtype),
        int(total_tokens),
        int(num_seqs),
        int(threads),
        None if value_tile is None else int(value_tile),
        bool(state_v_first),
    )


@functools.lru_cache(maxsize=64)
def _build(value_heads, dim_k, dim_v, chunk_size, dtype, total_tokens, num_seqs,
           threads, value_tile, state_v_first):
    HV, K, V = value_heads, dim_k, dim_v
    BT_ = chunk_size
    if BT_ != CHUNK:
        raise ValueError(f"chunk_scan: chunk_size must be {CHUNK}, got {BT_}")
    if total_tokens <= 0 or num_seqs <= 0:
        raise ValueError("chunk_scan: total_tokens and num_seqs must be positive")
    if K % RS or K % RW or BT_ % RP or BT_ % RQ:
        raise ValueError(f"chunk_scan: dim_k={K} must be a multiple of {RS}, chunk {BT_}")
    BV = V if value_tile is None else value_tile
    if BV <= 0 or V % BV:
        raise ValueError(f"chunk_scan: value_tile={BV} must divide dim_v={V}")
    NVB = min(BV, MAXB)          # the UB working set's column width
    nvb = BV // NVB              # column blocks inside one (seq, head, tile)
    if BV % NVB or NVB % 16:
        raise ValueError(f"chunk_scan: value_tile={BV} must be a multiple of 16 up to {MAXB}")
    value_tiles = V // BV
    num_chunks = total_tokens // BT_ + num_seqs   # GroupTiling.tile_upper_bound
    blocks = num_seqs * HV * value_tiles
    # Trace-time tuples: a `for ... in range(...)` inside the traced body is a *runtime*
    # loop on this builder, and every block offset / contraction bound has to be a Python
    # constant (PL-950-eager-trace-discipline).
    vb_ids = tuple(range(nvb))
    tril_ids = tuple(range(BT_ // RP))

    @T.prim_func
    def main(
        w: T.Tensor((1, total_tokens, HV, K), dtype),
        u: T.Tensor((1, total_tokens, HV, V), dtype),
        qg: T.Tensor((1, total_tokens, HV, K), dtype),
        kg: T.Tensor((1, total_tokens, HV, K), dtype),
        aqk: T.Tensor((1, total_tokens, HV, BT_), dtype),
        dec: T.Tensor((num_chunks, HV, K), "float32"),
        h0: T.Tensor(
            (num_seqs, HV, V, K) if state_v_first else (num_seqs, HV, K, V), "float32"
        ),
        cu_seqlens: T.Tensor((num_seqs + 1,), "int64"),
        o: T.Tensor((1, total_tokens, HV, V), dtype),
        ht: T.Tensor(
            (num_seqs, HV, V, K) if state_v_first else (num_seqs, HV, K, V), "float32"
        ),
    ):
        with T.Kernel(blocks) as bx:
            iv = bx % value_tiles
            ihv = (bx // value_tiles) % HV
            iseq = bx // (value_tiles * HV)
            v0 = iv * BV

            bos = T.cast(cu_seqlens[iseq], "int32")
            length = T.cast(cu_seqlens[iseq + 1], "int32") - bos
            # The per-sequence chunk offset; every block forms the whole prefix sum, the
            # same grid the prepare pass wrote ``dec`` along.
            c0 = T.alloc_local((1,), "int32")
            c0[0] = _chunk_offset(iseq, cu_seqlens, num_seqs)
            base = T.alloc_local((1,), "int32")
            nrows = T.alloc_local((1,), "int32")

            hm = T.alloc_shared((K, BV), "float32")      # state slice, key-major
            vn = T.alloc_shared((BT_, NVB), "float32")   # u - W S, per chunk / column block
            oacc = T.alloc_shared((BT_, NVB), "float32")  # o, per chunk / column block
            w16 = T.alloc_shared((BT_, K), dtype)
            qg16 = T.alloc_shared((BT_, K), dtype)
            kg16 = T.alloc_shared((BT_, K), dtype)
            a16 = T.alloc_shared((BT_, BT_), dtype)
            u16 = T.alloc_shared((BT_, NVB), dtype)
            out16 = T.alloc_shared((BT_, NVB), dtype)
            decs = T.alloc_shared((1, K), "float32")

            # ---- initial state (DESIGN.md sec 3.3 note 3) ----
            if state_v_first:
                # The block's slice of a [V, K] state is a [BV, K] region; stage one
                # column block at a time and transpose inside the VF frame.  hs is reused
                # across the loop, so the second block's MTE2 write follows the first
                # block's VF read of the same buffer: the emitted code carries the
                # matching PIPE_V -> PIPE_MTE2 event (checked in the generated source, so
                # no manual barrier - and T.sync_threads() cannot be called at block
                # scope on this backend anyway: asc_syncthreads is a simt_callee).
                hs = T.alloc_shared((NVB, K), "float32")
                for vb in vb_ids:
                    T.copy(
                        h0[iseq, ihv, v0 + vb * NVB : v0 + (vb + 1) * NVB, 0:K], hs
                    )
                    with T.SimtVF(threads=THREADS):
                        for j, nn in T.Parallel(K, NVB):
                            hm[j, vb * NVB + nn] = hs[nn, j]
            else:
                T.copy(h0[iseq, ihv, 0:K, v0 : v0 + BV], hm)

            for c in T.serial(T.ceildiv(length, BT_)):
                base[0] = bos + c * BT_
                nrows[0] = T.min(BT_, length - c * BT_)
                live = T.min(BT_, length - c * BT_)   # value expression: read in VF frames
                T.copy(w[0, base[0] : base[0] + nrows[0], ihv, 0:K], w16[: nrows[0], :])
                T.copy(qg[0, base[0] : base[0] + nrows[0], ihv, 0:K], qg16[: nrows[0], :])
                T.copy(kg[0, base[0] : base[0] + nrows[0], ihv, 0:K], kg16[: nrows[0], :])
                T.copy(aqk[0, base[0] : base[0] + nrows[0], ihv, 0:BT_], a16[: nrows[0], :])
                T.copy(dec[c0[0] + c, ihv : ihv + 1, 0:K], decs)
                for vb in vb_ids:
                    cv = v0 + vb * NVB
                    T.copy(
                        u[0, base[0] : base[0] + nrows[0], ihv, cv : cv + NVB],
                        u16[: nrows[0], :],
                    )
                    if nrows[0] < BT_:
                        # Only kt's tail rows need an explicit zero: they are the only
                        # tail rows that meet a *contraction* (they multiply vn's exact
                        # zeros in the state update, and 0 * junk can be NaN).  The other
                        # three buffers' tail rows only reach masked output rows
                        # (DESIGN.md sec 1.6.1 O6, machine-verified with the NaN arm).
                        with T.SimtVF(threads=THREADS):
                            for row in T.serial(BT_):
                                if row >= live:
                                    for jj in T.Parallel(K):
                                        kg16[row, jj] = T.cast(0, dtype)
                    with T.SimtVF(threads=THREADS):
                        accw = T.alloc_fragment((RW, NVB), "float32")
                        acco = T.alloc_fragment((RQ, NVB), "float32")
                        accp = T.alloc_fragment((RP, NVB), "float32")
                        accs = T.alloc_fragment((RS, NVB), "float32")
                        # vn = u - W S   (rows past the chunk's end are an exact zero)
                        for i0 in T.serial(BT_ // RW):
                            for r, nn in T.Parallel(RW, NVB):
                                accw[r, nn] = T.float32(0)
                            for j in T.serial(K):
                                for r, nn in T.Parallel(RW, NVB):
                                    accw[r, nn] = accw[r, nn] + (
                                        T.cast(w16[i0 * RW + r, j], "float32")
                                        * hm[j, vb * NVB + nn]
                                    )
                            for r, nn in T.Parallel(RW, NVB):
                                vn[i0 * RW + r, nn] = T.if_then_else(
                                    i0 * RW + r < live,
                                    T.cast(u16[i0 * RW + r, nn], "float32") - accw[r, nn],
                                    T.float32(0),
                                )
                        # o = qt S  -- the state is read before it is updated
                        for i0 in T.serial(BT_ // RQ):
                            for r, nn in T.Parallel(RQ, NVB):
                                acco[r, nn] = T.float32(0)
                            for j in T.serial(K):
                                for r, nn in T.Parallel(RQ, NVB):
                                    acco[r, nn] = acco[r, nn] + (
                                        T.cast(qg16[i0 * RQ + r, j], "float32")
                                        * hm[j, vb * NVB + nn]
                                    )
                            for r, nn in T.Parallel(RQ, NVB):
                                oacc[i0 * RQ + r, nn] = acco[r, nn]
                        # o += A vn: A is lower triangular, so row block i0 stops at its
                        # own last row (a compile-time bound per block)
                        for i0 in tril_ids:
                            lim = min(BT_, (i0 + 1) * RP)
                            for r, nn in T.Parallel(RP, NVB):
                                accp[r, nn] = T.float32(0)
                            for cc in T.serial(lim):
                                for r, nn in T.Parallel(RP, NVB):
                                    accp[r, nn] = accp[r, nn] + (
                                        T.cast(a16[i0 * RP + r, cc], "float32")
                                        * vn[cc, nn]
                                    )
                            for r, nn in T.Parallel(RP, NVB):
                                oacc[i0 * RP + r, nn] = oacc[i0 * RP + r, nn] + accp[r, nn]
                        # S = S dec + kt^T vn
                        for j0 in T.serial(K // RS):
                            for r, nn in T.Parallel(RS, NVB):
                                accs[r, nn] = T.float32(0)
                            for cc in T.serial(BT_):
                                for r, nn in T.Parallel(RS, NVB):
                                    accs[r, nn] = accs[r, nn] + (
                                        T.cast(kg16[cc, j0 * RS + r], "float32")
                                        * vn[cc, nn]
                                    )
                            for r, nn in T.Parallel(RS, NVB):
                                hm[j0 * RS + r, vb * NVB + nn] = (
                                    hm[j0 * RS + r, vb * NVB + nn]
                                    * decs[0, j0 * RS + r]
                                    + accs[r, nn]
                                )
                        # the only 16-bit rounding of the chunk: the o store
                        for i, nn in T.Parallel(BT_, NVB):
                            out16[i, nn] = T.cast(oacc[i, nn], dtype)
                    T.copy(
                        out16[: nrows[0], :],
                        o[0, base[0] : base[0] + nrows[0], ihv, cv : cv + NVB],
                    )

            # ---- final state ----
            if state_v_first:
                for vb in vb_ids:
                    with T.SimtVF(threads=THREADS):
                        for j, nn in T.Parallel(K, NVB):
                            hs[nn, j] = hm[j, vb * NVB + nn]
                    T.copy(hs, ht[iseq, ihv, v0 + vb * NVB : v0 + (vb + 1) * NVB, 0:K])
            else:
                T.copy(hm, ht[iseq, ihv, 0:K, v0 : v0 + BV])

    return tilelang.compile(main, target="ascend", out_idx=[-2, -1])


# ---------------------------------------------------------------------------
# Host inputs, launch and comparison
# ---------------------------------------------------------------------------

# fla.modules.l2norm's epsilon (the value the harness reference uses as well).
L2NORM_EPS = 1e-6
# The reference block of the triangular masks (the producer's store block).
BLK = 16


def _splits(lengths):
    """The ``(base, nrows)`` of every real chunk, in per-sequence restart order."""
    out = []
    start = 0
    for length in lengths:
        end = start + length
        for base in range(start, end, CHUNK):
            out.append((base, min(CHUNK, end - base)))
        start = end
    return out


def _unit_lower_inverse(lower, n):
    """``P = (I + strict_tril(G))^-1`` row by row (unit lower, fp64).

    The same matrix the block-solve function hands ``chunk_prepare_program`` as
    ``inverse``; forward substitution is used instead of ``torch.linalg.inv`` so the rows
    past a partial chunk's end are exact zeros and nothing is inverted in 16-bit.
    """
    p = torch.zeros(n, n, dtype=torch.float64)
    p[0, 0] = 1.0
    for r in range(1, n):
        p[r, :r] = -(lower[r, :r] @ p[:r, :r])
        p[r, r] = 1.0
    return p


def make_inputs(
    seq_lens,
    heads,
    dim_k,
    dtype=torch.bfloat16,
    *,
    dim_v=None,
    value_heads=None,
    seed=0,
    scale=None,
    l2norm=False,
    dec_mode="ones",
    aqk_mode="contract",
    h0_scale=0.0,
    pad_tokens=0,
    tail_junk=None,
    value_tile=None,
    state_v_first=False,
):
    """The six tensors ``chunk_prepare_program`` hands over, from a known token-level call.

    ``w = P (beta kt)``, ``u = P (beta v)``, ``qt = q * scale``, ``kt = k``,
    ``A = tril(qt kt^T)``, ``dec = 1`` -- the producer's own contract (DESIGN.md sec 0.1),
    computed in fp64 and then rounded once to the activation dtype, which is exactly the
    16-bit value the producer stores and this kernel reads.  The magnitudes are the op's
    own ``gen_inputs`` (``randn * 0.1``, ``rand * 0.5``): the 16-bit path's accuracy is
    set by ``beta * ||k||^2``, so a different distribution would measure the domain
    rather than the kernel.

    ``aqk_mode`` (the read-set witnesses of DESIGN.md sec 9.1 #8):

    ``contract``             the producer's shape -- exact 0 above the diagonal;
    ``block_upper_nan``      the 16x16 blocks above the block diagonal are NaN.  The
                             kernel's crop stops each row block at its own last row, so
                             those blocks are never read: the outputs must not move;
    ``diag_strict_upper_nan``inside a diagonal block ``j > i`` is NaN.  That region *is*
                             read (the crop is per row block, not per element) and meets
                             the producer's exact 0, so ``o`` must show the NaN and ``ht``
                             must not -- a negative control, recorded not asserted.

    ``pad_tokens`` appends tokens that belong to no sequence (``cu_seqlens[-1]`` stays at
    the live total) and fills their rows of ``w/u/qg/kg/aqk`` with ``tail_junk``.  That is
    the only place where a chunk's tail rows are free, not another sequence's data: a
    kernel that loaded a full 64-row extent would pull the junk into UB, and the state
    update's contraction would turn ``0 * NaN`` into a NaN state.
    """
    torch.manual_seed(seed)
    vh = heads if value_heads is None else value_heads
    if vh % heads:
        raise ValueError("value_heads must be a multiple of heads")
    group = vh // heads
    dv = dim_k if dim_v is None else dim_v
    scale = dim_k**-0.5 if scale is None else float(scale)
    lengths = [int(x) for x in seq_lens]
    live_total = sum(lengths)
    total = live_total + int(pad_tokens)
    nseq = len(lengths)
    num_chunks = total // CHUNK + nseq
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    q = torch.randn(1, total, heads, dim_k, dtype=torch.float64) * 0.1
    k = torch.randn(1, total, heads, dim_k, dtype=torch.float64) * 0.1
    v = torch.randn(1, total, vh, dv, dtype=torch.float64) * 0.1
    beta = torch.rand(1, total, vh, dtype=torch.float64) * 0.5
    if l2norm:
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + L2NORM_EPS)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + L2NORM_EPS)
    w = torch.zeros(1, total, vh, dim_k, dtype=torch.float64)
    u = torch.zeros(1, total, vh, dv, dtype=torch.float64)
    qg = torch.zeros(1, total, vh, dim_k, dtype=torch.float64)
    kg = torch.zeros(1, total, vh, dim_k, dtype=torch.float64)
    aqk = torch.zeros(1, total, vh, CHUNK, dtype=torch.float64)
    for base, n in _splits(lengths):
        for ihv in range(vh):
            ih = ihv // group
            ks = k[0, base : base + n, ih]
            step = beta[0, base : base + n, ihv]
            gram = (ks @ ks.transpose(0, 1)) * step.unsqueeze(1)
            p = _unit_lower_inverse(torch.tril(gram, diagonal=-1), n)
            w[0, base : base + n, ihv] = p @ (step.unsqueeze(1) * ks)
            u[0, base : base + n, ihv] = p @ (step.unsqueeze(1) * v[0, base : base + n, ihv])
            qs = q[0, base : base + n, ih] * scale
            qg[0, base : base + n, ihv] = qs
            kg[0, base : base + n, ihv] = ks
            att = torch.zeros(n, CHUNK, dtype=torch.float64)
            att[:, :n] = torch.tril(qs @ ks.transpose(0, 1))
            if aqk_mode != "contract":
                # Chunk-local coordinates: the mask is applied where the chunk grid
                # restarts, not on the global token row.
                row = torch.arange(n)[:, None]
                col = torch.arange(CHUNK)[None, :]
                if aqk_mode == "block_upper_nan":
                    hole = col // BLK > row // BLK
                elif aqk_mode == "diag_strict_upper_nan":
                    hole = (col // BLK == row // BLK) & (col > row)
                else:
                    raise ValueError(f"unknown aqk_mode {aqk_mode!r}")
                att = torch.where(hole, torch.full_like(att, float("nan")), att)
            aqk[0, base : base + n, ihv, :] = att
    # dec: one row per grid chunk, identically 1.0 on the ungated call; a tuple cycles
    # the given values so the dec path stays independently testable.
    dec = torch.ones(num_chunks, vh, dim_k, dtype=torch.float32)
    if dec_mode != "ones":
        vals = [float(x) for x in dec_mode]
        # A per-key ramp on top of the per-chunk value: with one value per chunk the
        # scaling axis is unobservable (a constant dec scales the state the same way from
        # either side), so a case that only varies dec by chunk proves nothing.
        ramp = 0.5 + torch.arange(dim_k, dtype=torch.float32) / float(dim_k)
        for ic in range(num_chunks):
            dec[ic, :, :] = vals[ic % len(vals)] * ramp.unsqueeze(0)
    if pad_tokens:
        junk = float("nan") if tail_junk is None else float(tail_junk)
        for t in (w, u, qg, kg, aqk):
            t[:, live_total:, :, :] = junk
    # The state the kernel reads is fp32; the reference reads the identical values by
    # going through the same rounding here (no fp64 state exists on the host side).
    if h0_scale:
        h0 = torch.randn(nseq, vh, dim_k, dv, dtype=torch.float64) * h0_scale
    else:
        h0 = torch.zeros(nseq, vh, dim_k, dv, dtype=torch.float64)
    return {
        "w": w.to(dtype),
        "u": u.to(dtype),
        "qg": qg.to(dtype),
        "kg": kg.to(dtype),
        "aqk": aqk.to(dtype),
        "dec": dec,
        "h0": h0.float(),
        "cu": torch.tensor(cu, dtype=torch.int64),
        "dtype": dtype,
        "heads": heads,
        "value_heads": vh,
        "dim_k": dim_k,
        "dim_v": dv,
        "scale": scale,
        "lengths": lengths,
        "total": total,
        "live_total": live_total,
        "num_seqs": nseq,
        "num_chunks": num_chunks,
        "value_tile": value_tile,
        "state_v_first": state_v_first,
        "dec_vals": "ones" if dec_mode == "ones" else tuple(dec_mode),
        "aqk_mode": aqk_mode,
        # The unrounded token-level call, kept for the contract self-check.
        "raw": {"q": q, "k": k, "v": v, "beta": beta},
    }


def make_direct_inputs(seq_lens, heads, dim, *, dtype=torch.bfloat16, seed=0, h0_scale=0.01):
    """A degeneracy the WY generator cannot reach: ``W = 0`` and ``A = I``.

    ``qt = kt = Q`` with orthonormal rows gives ``A = tril(Q Q^T) = I`` and, with
    ``W = 0``, ``vn = u`` exactly -- so ``o = Q S + u`` and ``ht = S + Q^T u`` is the whole
    kernel with no intra-chunk mixing.  It is a direct check of the ``A vn`` term at the
    one coefficient matrix the generator never produces, and of ``W S`` at ``W = 0``.
    """
    torch.manual_seed(seed)
    lengths = [int(x) for x in seq_lens]
    total = sum(lengths)
    nseq = len(lengths)
    num_chunks = total // CHUNK + nseq
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    # One orthonormal row basis per 64-row chunk (QR of a random matrix), shared by every
    # head and every chunk (the state does not care, the products are per head).
    basis = torch.linalg.qr(torch.randn(CHUNK, dim, dtype=torch.float64))[0]
    q = torch.zeros(1, total, heads, dim, dtype=torch.float64)
    u = torch.zeros(1, total, heads, dim, dtype=torch.float64)
    aqk = torch.zeros(1, total, heads, CHUNK, dtype=torch.float64)
    for base, n in _splits(lengths):
        for ih in range(heads):
            q[0, base : base + n, ih] = basis[:n]
            u[0, base : base + n, ih] = (
                torch.randn(n, dim, dtype=torch.float64) * 0.1
            )
            aqk[0, base : base + n, ih, :n] = torch.eye(n, dtype=torch.float64)
    zero = torch.zeros(1, total, heads, dim, dtype=torch.float64)
    h0 = torch.randn(nseq, heads, dim, dim, dtype=torch.float64) * h0_scale
    return {
        "w": zero.to(dtype),
        "u": u.to(dtype),
        "qg": q.to(dtype),
        "kg": q.to(dtype),
        "aqk": aqk.to(dtype),
        "dec": torch.ones(num_chunks, heads, dim, dtype=torch.float32),
        "h0": h0.float(),
        "cu": torch.tensor(cu, dtype=torch.int64),
        "dtype": dtype,
        "heads": heads,
        "value_heads": heads,
        "dim_k": dim,
        "dim_v": dim,
        "scale": 1.0,
        "lengths": lengths,
        "total": total,
        "live_total": total,
        "num_seqs": nseq,
        "num_chunks": num_chunks,
        "value_tile": None,
        "state_v_first": False,
        "dec_vals": "ones",
        "aqk_mode": "contract",
        "raw": None,
    }


def num_chunks_of(inputs):
    """The grid's chunk count: the source's ``GroupTiling.tile_upper_bound``."""
    return inputs["total"] // CHUNK + inputs["num_seqs"]


def blocks_of(inputs):
    return inputs["num_seqs"] * inputs["value_heads"] * (
        inputs["dim_v"] // (inputs["value_tile"] or inputs["dim_v"])
    )


def _launch(inputs, *, typed=False):
    """Build the program and move the inputs; the two outputs are framework-allocated."""
    dtype = inputs["dtype"] if typed else _TORCH_TO_TL[inputs["dtype"]]
    kernel = chunk_scan_program(
        inputs["value_heads"],
        inputs["dim_k"],
        inputs["dim_v"],
        CHUNK,
        dtype,
        inputs["total"],
        inputs["num_seqs"],
        value_tile=inputs["value_tile"],
        state_v_first=inputs["state_v_first"],
    )
    h0 = inputs["h0"]
    if inputs["state_v_first"]:
        # The [N, HV, V, K] storage order of that build.
        h0 = h0.transpose(-1, -2).contiguous()
    args = (
        inputs["w"].to("npu").contiguous(),
        inputs["u"].to("npu").contiguous(),
        inputs["qg"].to("npu").contiguous(),
        inputs["kg"].to("npu").contiguous(),
        inputs["aqk"].to("npu").contiguous(),
        inputs["dec"].to("npu").contiguous(),
        h0.to("npu").contiguous(),
        inputs["cu"].to("npu").contiguous(),
    )
    return kernel, args


def _run(inputs, *, typed=False):
    kernel, args = _launch(inputs, typed=typed)
    outs = kernel(*args)
    torch.npu.synchronize()
    return kernel, outs


def _expect_structure(inputs, outs, tag):
    """DESIGN.md sec 8.3: the two-output allocation contract, before any number.

    ``out_idx=[-2, -1]`` returns the two trailing parameters in declaration order
    (``o`` then ``ht``).  The count, the shapes and the dtypes are asserted first, which
    separates "wrong allocation" from "wrong arithmetic".
    """
    if not isinstance(outs, (list, tuple)):
        raise AssertionError(f"{tag}: out_idx returned {type(outs)!r}, expected a list")
    if len(outs) != 2:
        raise AssertionError(f"{tag}: out_idx returned {len(outs)} tensors, expected 2")
    total, vh, dk, dv = (
        inputs["total"], inputs["value_heads"], inputs["dim_k"], inputs["dim_v"]
    )
    nseq = inputs["num_seqs"]
    svf = inputs["state_v_first"]
    state = (nseq, vh, dv, dk) if svf else (nseq, vh, dk, dv)
    want = (
        ("o", (1, total, vh, dv), inputs["dtype"]),
        ("ht", state, torch.float32),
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
    """Compare the 16-bit ``o`` against the fp64 golden, one store step wide where larger.

    The literal bound is ``atol + rtol * |ref|`` from the op's prefill verification; it is
    tighter than one rounding unit of a 16-bit store for ``|x| < 0.95``, so an element
    whose fp32 value sits on a rounding boundary may differ by exactly one store step.
    Both counts are returned and printed, so a boundary straddle is not read as an
    accuracy loss (DESIGN.md sec 8.2 / sec 9.1 #7).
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


def _check_state(name, got, want, dtype):
    """Compare the fp32 ``ht`` with the harness state bound (no store-step envelope)."""
    atol = _STATE_ATOL[dtype]
    rtol = _TOL[dtype][1]
    got32 = got.float()
    want32 = want.float()
    holes = int(torch.isnan(got32).sum())
    if holes:
        raise AssertionError(f"{name}: {holes} of {got32.numel()} slots were never written")
    diff = (got32 - want32).abs()
    bound = atol + rtol * want32.abs()
    bad = int((diff > bound).sum())
    if bad:
        flat = int(diff.argmax())
        raise AssertionError(
            f"{name}: {bad}/{diff.numel()} ht elements exceed {atol}/{rtol} "
            f"(max_abs_diff={diff.max().item():.6e}, ref={want32.flatten()[flat].item():.6e})"
        )
    return diff.max().item(), float((diff / bound).max().item())


def _same_bits(tag, a, b, live_o=None):
    """Two results compared bit for bit (``live_o`` limits ``o`` to the stored rows)."""
    for slot in range(2):
        left, right = a[slot], b[slot]
        if slot == 0 and live_o is not None:
            # Tokens past cu_seqlens[-1] are never stored, so the framework-allocated rows
            # there hold whatever the allocator left and must not take part.
            left, right = left[:, :live_o], right[:, :live_o]
        if not torch.equal(left, right):
            diff = (left.float() - right.float()).abs()
            raise AssertionError(
                f"{tag}: output {OUT_NAMES[slot]} moved "
                f"(max_abs_diff={torch.nan_to_num(diff).max().item():.3e}, "
                f"{int(torch.isnan(left.float()).sum())} NaN slots)"
            )


def _compare(inputs, outs, ref_o, ref_h, tag):
    """Both outputs against the fp64 golden; returns the printed statistics."""
    live = inputs["live_total"]
    vh, dv = inputs["value_heads"], inputs["dim_v"]
    got_o = outs[0].cpu()
    if live < inputs["total"]:
        # Tokens past cu_seqlens[-1] belong to no sequence and are never stored, so the
        # hole check only covers the live rows (a NaN there would be a real hole).
        got_o = got_o[:, :live]
        ref_o = ref_o[:, :live]
    o_max, o_step, o_strict = _check_16bit(f"{tag}.o", got_o, ref_o, inputs["dtype"])
    ht = outs[1].cpu()
    if inputs["state_v_first"]:
        ht = ht.transpose(-1, -2).contiguous()   # back to the golden's key-major layout
    ht_max, ht_rel = _check_state(f"{tag}.ht", ht, ref_h, inputs["dtype"])
    return o_max, o_step, o_strict, ht_max, ht_rel, vh * dv


def run_case(
    name,
    seq_lens,
    heads,
    dim_k,
    dtype=torch.bfloat16,
    *,
    dim_v=None,
    value_heads=None,
    seed=0,
    scale=None,
    l2norm=False,
    dec_mode="ones",
    aqk_mode="contract",
    h0_scale=0.0,
    pad_tokens=0,
    tail_junk=None,
    value_tile=None,
    state_v_first=False,
    expected_blocks=None,
    quiet=False,
):
    """One call: inputs -> kernel -> fp64 golden -> both outputs, all compared."""
    inputs = make_inputs(
        seq_lens,
        heads,
        dim_k,
        dtype,
        dim_v=dim_v,
        value_heads=value_heads,
        seed=seed,
        scale=scale,
        l2norm=l2norm,
        dec_mode=dec_mode,
        aqk_mode=aqk_mode,
        h0_scale=h0_scale,
        pad_tokens=pad_tokens,
        tail_junk=tail_junk,
        value_tile=value_tile,
        state_v_first=state_v_first,
    )
    return _finish_case(name, inputs, expected_blocks=expected_blocks, quiet=quiet)


def _finish_case(name, inputs, *, expected_blocks=None, quiet=False):
    _kernel, outs = _run(inputs)
    _expect_structure(inputs, outs, name)
    ref_o, ref_h = golden_chunk_scan(
        inputs["w"],
        inputs["u"],
        inputs["qg"],
        inputs["kg"],
        inputs["aqk"],
        inputs["dec"],
        inputs["h0"],
        inputs["cu"],
    )
    stats = _compare(inputs, outs, ref_o, ref_h, name)
    blocks = blocks_of(inputs)
    if expected_blocks is not None and blocks != expected_blocks:
        raise AssertionError(f"{name}: {blocks} blocks, the design plans {expected_blocks}")
    if not quiet:
        print(
            f"  OK {name}: seq={list(seq_lens_of(inputs))} H={inputs['heads']}/"
            f"HV{inputs['value_heads']} K={inputs['dim_k']}/V{inputs['dim_v']} "
            f"{str(inputs['dtype'])[6:]} bv={inputs['value_tile'] or inputs['dim_v']} "
            f"svf={int(inputs['state_v_first'])} dec={inputs['dec_vals']} "
            f"aqk={inputs['aqk_mode']} tokens={inputs['total']} "
            f"blocks={blocks} | o={stats[0]:.2e}/{stats[1]:.2f}/{stats[2]} "
            f"ht={stats[3]:.2e}/{stats[4]:.3f} (max_abs/max_store_step/literal_viol)",
            flush=True,
        )
    return outs, (ref_o, ref_h), inputs


def seq_lens_of(inputs):
    return inputs["lengths"]


_CASE_FILTER = None


def _wanted(name):
    return _CASE_FILTER is None or _CASE_FILTER in name


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def _contract_selfcheck():
    """CPU only: the chunk form of the golden equals the token-level delta rule.

    The golden is a contract only if it equals the per-token recurrence, so the anchor is
    checked here too, at fp64 with nothing rounded in between (the same comparison as
    ``verify_equiv.py`` Part 3, kept in the file so the suite carries its own proof).
    """
    print("  .. contract self-check (chunk form vs token-level delta rule, fp64)", flush=True)
    worst = 0.0
    for lengths, heads, dim in (([64], 1, 64), ([130, 70], 2, 64), ([100], 1, 128)):
        inputs = make_inputs(lengths, heads, dim, torch.float64, seed=11, h0_scale=0.01)
        o_c, h_c = golden_chunk_scan(
            inputs["w"], inputs["u"], inputs["qg"], inputs["kg"], inputs["aqk"],
            inputs["dec"], inputs["h0"], inputs["cu"],
        )
        raw = inputs["raw"]
        o_t, h_t = ref_token_delta_rule(
            raw["q"], raw["k"], raw["v"], raw["beta"], inputs["cu"],
            scale=inputs["scale"], h0=inputs["h0"],
        )
        scale = max(o_t.abs().max().item(), h_t.abs().max().item(), 1e-30)
        d = max(
            (o_c - o_t).abs().max().item(), (h_c - h_t).abs().max().item()
        ) / scale
        worst = max(worst, d)
        print(f"     L={lengths} H={heads} D={dim}: relative {d:.3e}", flush=True)
    if worst > 1e-12:
        raise AssertionError(f"the chunk form is not the token rule (relative {worst:.3e})")
    print("  OK L0-contract: chunk form == token-level delta rule to fp64 rounding", flush=True)


def _case(cases):
    """Print and run the enabled cases of one layer, keeping the order given."""
    for name, fn in cases:
        if _wanted(name):
            fn()


def _exotic_junk_case():
    """Junk behind the live tokens: the narrow-extent load and kt's tail zeroing.

    A chunk's tail rows are another sequence's data everywhere except the end of the
    packed tensor, so the junk is placed in ``pad_tokens`` rows that belong to no
    sequence.  A full-extent load would pull the NaN into UB, and the state update's
    contraction (NaN kg tail row times vn's exact zero) would turn the state into NaN.
    """
    clean = make_inputs([100], 2, 64, torch.bfloat16, seed=21, pad_tokens=28, tail_junk=0.0)
    junk = make_inputs(
        [100], 2, 64, torch.bfloat16, seed=21, pad_tokens=28, tail_junk=float("nan")
    )
    _k1, out_clean = _run(clean)
    _k2, out_junk = _run(junk)
    _same_bits("L0-j", out_clean, out_junk, live_o=clean["live_total"])
    if int(torch.isnan(out_junk[1].float()).sum()):
        raise AssertionError("L0-j: NaN reached ht through the tail rows")
    print(
        "  OK L0-j: NaN in the 28 tokens past cu_seqlens[-1] moves nothing "
        "(o and ht bitwise equal to the finite-junk fill, ht has no NaN)",
        flush=True,
    )


def _aqk_block_upper_case():
    """NaN in the 16x16 blocks above A's block diagonal must not move anything."""
    clean = make_inputs([130, 70], 1, 64, torch.bfloat16, seed=22)
    poison = make_inputs(
        [130, 70], 1, 64, torch.bfloat16, seed=22, aqk_mode="block_upper_nan"
    )
    _k1, out_clean = _run(clean)
    _k2, out_poison = _run(poison)
    _same_bits("L0-j2", out_clean, out_poison)
    print(
        "  OK L0-j2: NaN in A's block upper triangle moves nothing (both outputs bitwise)",
        flush=True,
    )


def _aqk_diag_upper_note():
    """NOT a criterion: A's strict upper *inside* a diagonal block is read.

    The crop is per row block (16 rows), not per element, so those entries are read and
    multiplied by what the producer writes as an exact 0.  Poisoning them must show up in
    ``o`` (the read is observable) and must not reach ``ht`` (the state never sees A).
    This is the recorded interface dependency of DESIGN.md sec 9.1 #8.
    """
    diag = make_inputs(
        [130, 70], 1, 64, torch.bfloat16, seed=22, aqk_mode="diag_strict_upper_nan"
    )
    _k, out = _run(diag)
    o_nan = int(torch.isnan(out[0].float()).sum())
    h_nan = int(torch.isnan(out[1].float()).sum())
    if o_nan == 0 or h_nan:
        raise AssertionError(
            f"L0-j3: expected NaN in o and none in ht, got o={o_nan} ht={h_nan}"
        )
    print(
        f"  NOTE L0-j3: strict upper inside A's diagonal blocks poisoned -> {o_nan} NaN "
        f"slots in o, {h_nan} in ht (read set recorded in DESIGN.md sec 1.6.1 O4)",
        flush=True,
    )


def _prepare_module():
    """Import the direct upstream program (its kernel *and* its fp64 golden)."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(os.path.dirname(here), "chunk_prepare_program", "chunk_prepare_program.py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("chunk_prepare_program_impl", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _generator_crosscheck():
    """CPU only: this file's generator against the producer's own fp64 golden.

    Both are supposed to describe the same contract, so the check separates "the test
    data are the producer's" from "the kernel is right" (DESIGN.md sec 8.3: reuse the
    upstream golden rather than inventing a second definition of w/u/qt/kt/A).
    """
    module = _prepare_module()
    if module is None:
        print("  NOTE L0-k0: ../chunk_prepare_program is not present, cross-check skipped")
        return
    lengths = [130, 70]
    heads, dim = 2, 64
    inputs = make_inputs(lengths, heads, dim, torch.float64, seed=31, h0_scale=0.0)
    raw = inputs["raw"]
    q = raw["q"]
    k = raw["k"]
    v = raw["v"]
    beta = raw["beta"]
    inverse = module._contract_inverse(
        k, beta, lengths, chunk_size=CHUNK, l2norm=False, beta_sigmoid=False,
        allow_neg_eigval=False, mode="contract",
    ).to(torch.float64)
    want = module.golden_chunk_prepare(
        q, k, v, beta, inputs["cu"], inverse, chunk_size=CHUNK,
        scale=inputs["scale"], l2norm=False,
    )
    got = (inputs["w"], inputs["u"], inputs["qg"], inputs["kg"], inputs["aqk"], inputs["dec"])
    worst = 0.0
    for name, g, t in zip(("w", "u", "qg", "kg", "aqk", "dec"), got, want):
        d = (g.double() - t.double()).abs().max().item()
        worst = max(worst, d)
        print(f"     {name}: max_abs {d:.3e}")
    if worst > 1e-6 * max(1.0, float(inputs["aqk"].abs().max())):
        raise AssertionError(f"L0-k0: the generator is not the producer's contract ({worst:.3e})")
    print("  OK L0-k0: generator == chunk_prepare_program's fp64 golden", flush=True)


def _chain_case():
    """The producer's real 16-bit tensors feed this kernel: prepare -> scan, six times.

    L0-k of DESIGN.md sec 8.3.  The reference is this file's fp64 golden applied to the
    *producer's* outputs (a pure function of the six tensors), and the six runs must agree
    bit for bit - which is also the cheapest race probe (an empty or half-written body
    would differ between runs).
    """
    module = _prepare_module()
    if module is None:
        print("  NOTE L0-k: ../chunk_prepare_program is not present, chain skipped")
        return
    lengths = [2048, 2048]
    heads, dim = 4, 64
    probe = module.make_inputs(lengths, heads, dim, torch.bfloat16, seed=41, l2norm=False)
    prepare, _args = module._launch(probe)
    torch.npu.synchronize()
    prepared = prepare(*_args)
    torch.npu.synchronize()
    w, u, qg, kg, aqk, dec = prepared
    inputs = {
        "w": w.cpu(),
        "u": u.cpu(),
        "qg": qg.cpu(),
        "kg": kg.cpu(),
        "aqk": aqk.cpu(),
        "dec": dec.cpu(),
        "h0": torch.zeros(len(lengths), heads, dim, dim, dtype=torch.float32),
        "cu": probe["cu"],
        "dtype": torch.bfloat16,
        "heads": heads,
        "value_heads": heads,
        "dim_k": dim,
        "dim_v": dim,
        "scale": probe["scale"],
        "lengths": lengths,
        "total": sum(lengths),
        "live_total": sum(lengths),
        "num_seqs": len(lengths),
        "num_chunks": module.num_chunks_of(probe),
        "value_tile": None,
        "state_v_first": False,
        "dec_vals": "ones",
        "aqk_mode": "contract",
        "raw": None,
    }
    kernel, kernel_args = _launch(inputs)
    first = None
    for run in range(6):
        outs = kernel(*kernel_args)
        torch.npu.synchronize()
        got = [t.clone() for t in outs]
        if first is None:
            first = got
        else:
            _same_bits(f"L0-k run {run}", first, got)
    ref_o, ref_h = golden_chunk_scan(
        inputs["w"], inputs["u"], inputs["qg"], inputs["kg"], inputs["aqk"],
        inputs["dec"], inputs["h0"], inputs["cu"],
    )
    stats = _compare(inputs, first, ref_o, ref_h, "L0-k")
    print(
        f"  OK L0-k: prepare -> scan chain, 6 runs bitwise equal; o={stats[0]:.2e}/"
        f"{stats[1]:.2f}/{stats[2]} ht={stats[3]:.2e}/{stats[4]:.3f} "
        f"(max_abs/max_store_step/literal_viol)",
        flush=True,
    )


def run_L0():
    """DESIGN.md sec 8.3: the threshold cases, in that order."""
    print("L0: chunk-scan threshold cases (DESIGN.md sec 8.3)", flush=True)

    def structure():
        inputs = make_inputs([64], 1, 64, torch.bfloat16, seed=1)
        _kernel, outs = _run(inputs)
        shapes, dtypes = _expect_structure(inputs, outs, "L0-a0")
        print(
            "  OK L0-a0: len(ret)=2, "
            + " ".join(
                f"{OUT_NAMES[s]}{tuple(shapes[s])}/{str(dtypes[s])[6:]}" for s in range(2)
            ),
            flush=True,
        )

    _case(
        [
            ("L0-a0", structure),
            # The golden's own anchor, then the producer cross-check (both CPU only).
            ("L0-contract", _contract_selfcheck),
            ("L0-k0", _generator_crosscheck),
            # Minimum shape and a partial last chunk (100 = 64 + 36).
            ("L0-a", lambda: run_case("L0-a", [100], 1, 64, torch.bfloat16, seed=1,
                                      expected_blocks=1)),
            # The first and only chunk is a partial one (40 < 64).
            ("L0-b", lambda: run_case("L0-b", [40], 1, 64, torch.bfloat16, seed=2,
                                      expected_blocks=1)),
            # Two sequences, each with its own tail, fp16, non-zero initial state; the
            # second sequence starts at token 130 (not a multiple of 64).
            ("L0-c", lambda: run_case("L0-c", [130, 70], 2, 64, torch.float16, seed=3,
                                      h0_scale=0.01, expected_blocks=4)),
            # o uses the state *before* the update: two chunks and a non-zero start, so
            # swapping the two stages necessarily fails.
            ("L0-d", lambda: run_case("L0-d", [128], 1, 64, torch.bfloat16, seed=4,
                                      h0_scale=0.01, expected_blocks=1)),
            # Production configuration B: K = V = 128, two column blocks inside the tile.
            ("L0-e", lambda: run_case("L0-e", [4096], 16, 128, torch.bfloat16, seed=5,
                                      expected_blocks=16)),
            # Four value-column slices (NVB = 16): the slices must be disjoint.
            ("L0-f", lambda: run_case("L0-f", [128], 1, 64, torch.bfloat16, seed=6,
                                      value_tile=16, expected_blocks=4)),
            # Half the slice width: NVB = 32, two slices.
            ("L0-f2", lambda: run_case("L0-f2", [128, 70], 2, 64, torch.bfloat16, seed=6,
                                       value_tile=32, expected_blocks=8)),
            # The dec path: production is identically 1, the kernel must be right for any.
            ("L0-g", lambda: run_case("L0-g", [128], 1, 64, torch.bfloat16, seed=7,
                                      dec_mode=(0.5, 0.9), expected_blocks=1)),
            # ... and across two sequences, which is what catches indexing dec by the
            # in-sequence chunk index instead of the per-sequence grid offset.
            ("L0-g2", lambda: run_case("L0-g2", [130, 70], 2, 64, torch.bfloat16, seed=7,
                                       dec_mode=(0.5, 0.9, 0.75), h0_scale=0.01,
                                       expected_blocks=4)),
            # The [V, K] state storage order (the hs staging + VF transpose).
            ("L0-h", lambda: run_case("L0-h", [64], 1, 64, torch.bfloat16, seed=8,
                                      h0_scale=0.01, state_v_first=True,
                                      expected_blocks=1)),
            # Every sequence is one token: live = 1 and one chunk each.
            ("L0-i", lambda: run_case("L0-i", [1, 1, 1, 1], 2, 64, torch.bfloat16, seed=9,
                                      expected_blocks=8)),
            # Junk where the producer never wrote (tail rows / A's block upper triangle).
            ("L0-j", _exotic_junk_case),
            ("L0-j2", _aqk_block_upper_case),
            ("L0-j3", _aqk_diag_upper_note),
            # The chain onto the direct upstream program, six times.
            ("L0-k", _chain_case),
        ]
    )


# The manifest's prefill / varlen rows that reach this kernel (linear_attention.yaml), the
# batch unrolled into a packed offset list, and the logical block count DESIGN.md sec 5.5
# plans for each: (name, seq_lens, value_heads, dim, l2norm, blocks, continued).
L1_WORKLOADS = [
    ("deltanet-fwd-smoke", [128, 128], 4, 64, False, 8, False),
    ("prefill-2k", [2048, 2048], 4, 64, False, 8, False),
    ("prefill-8k", [8192, 8192], 4, 64, False, 8, False),
    ("prefill-16k", [16384, 16384], 4, 64, False, 8, False),
    ("prefill-4k", [4096], 16, 128, False, 16, False),
    ("prefill-12k-continued", [12288, 12288], 4, 64, False, 8, True),
    ("varlen-4x1k", [1024, 1024, 1024, 1024], 4, 64, False, 16, False),
    ("varlen-ragged", [1, 63, 1000, 3032], 16, 128, False, 64, False),
    ("prefill-3000", [3000, 3000], 4, 64, False, 8, False),
    ("prefill-l2norm-4k", [4096], 16, 128, True, 16, False),
    ("prefill-l2norm-ragged", [1, 59, 937, 2003], 6, 64, True, 24, False),
    ("deltanet-1.3b-continue", [257], 16, 128, True, 16, True),
    ("deltanet-1.3b-cont-b4", [257, 257, 257, 257], 16, 128, True, 64, True),
]


def run_L1(dtypes=(torch.bfloat16, torch.float16)):
    """Every manifest prefill / varlen row this kernel serves, at its real shape."""
    print("L1: manifest prefill and varlen workloads", flush=True)
    for dtype in dtypes:
        for name, seq_lens, heads, dim, l2norm, blocks, cont in L1_WORKLOADS:
            if not _wanted(name):
                continue
            run_case(
                f"{name}-{str(dtype)[6:]}",
                list(seq_lens),
                heads,
                dim,
                dtype,
                seed=100 + len(seq_lens),
                l2norm=l2norm,
                h0_scale=0.01 if cont else 0.0,
                expected_blocks=blocks,
            )


# ---------------------------------------------------------------------------
# Performance and boundary
# ---------------------------------------------------------------------------


def _unit_mac(dim_k, dim_v):
    """MAC of one (chunk, value head) unit at the full value width (DESIGN.md sec 1.6.0).

    ``W S`` and ``qt S`` are ``C*K*V`` each, ``A vn`` is ``C*C*V`` and ``kt^T vn`` is
    ``K*C*V`` -- the uncropped count the design's D-2 estimate uses (the A crop removes
    9.4 % of it at K = V = 64 and 5.4 % at K = V = 128).
    """
    return 2 * CHUNK * dim_k * dim_v + CHUNK * CHUNK * dim_v + dim_k * CHUNK * dim_v


def _artifact_ub_bytes(kernel):
    """The UB size this build asks the runtime for, read from the generated host source.

    ``JITKernel.resource_usage`` is empty on this backend, so the footprint DESIGN.md
    sec 4.5 budgets is only observable here (CONST-950-ub-footprint-from-artifact).
    """
    path = os.path.join(kernel._tilelang_cache_path, "host_kernel.c")
    with open(path) as handle:
        text = handle.read()
    sizes = [int(x) for x in re.findall(r"\(int64_t\)(\d+)", text) if int(x) >= 1024]
    if not sizes:
        raise AssertionError(f"no UB size literal found in {path}")
    return max(sizes), path


def _bench(kernel, args, iters=5, warmup=2):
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


def _ab_bench(a, b, rounds=3, iters=5, warmup=2):
    """Interleaved A/B wall clock: (best_a, best_b), alternating to cancel drift."""
    for _ in range(warmup):
        a[0](*a[1])
        b[0](*b[1])
    torch.npu.synchronize()
    best = [float("inf"), float("inf")]
    for _ in range(rounds):
        for slot, run in enumerate((a, b)):
            begin = time.perf_counter()
            for _ in range(iters):
                run[0](*run[1])
            torch.npu.synchronize()
            best[slot] = min(best[slot], (time.perf_counter() - begin) / iters)
    return best[0], best[1]


def run_L2():
    """Wall clock of the served workloads, the UB footprint and the value-slice A/B."""
    print("L2: wall clock (us, launch included), UB footprint, value-slice A/B", flush=True)
    # (workload, chunks per block, per-chunk-block us from the design probe, design total ms)
    plans = {
        "prefill-16k": (256, 79.7, 20.4),
        "prefill-4k": (64, 285.8, 18.3),
        "varlen-ragged": (48, 285.8, 13.7),
    }
    for name, seq_lens, heads, dim, l2norm, blocks, cont in L1_WORKLOADS:
        if name not in plans or not _wanted(name):
            continue
        per_block, per_chunk_us, design_ms = plans[name]
        inputs = make_inputs(
            seq_lens, heads, dim, torch.bfloat16, seed=7, l2norm=l2norm,
            h0_scale=0.01 if cont else 0.0,
        )
        kernel, args = _launch(inputs)
        used, path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(
                f"{name}: the artifact asks for {used} B of UB, over the measured {UB_LIMIT} B"
            )
        sec = _bench(kernel, args)
        units = sum(len(_splits([n])) for n in seq_lens) * inputs["value_heads"]
        mac = units * _unit_mac(dim, dim)
        print(
            f"  {name}: blocks={blocks} chunk-units={units} {mac / 1e9:.3f} GMAC "
            f"wall={sec * 1e6:.0f} us ({mac / sec / 1e12:.3f} T MAC/s) "
            f"per-chunk-block={sec / per_block * 1e6:.1f} us "
            f"(design probe {per_chunk_us} us -> {design_ms:.1f} ms vs "
            f"{sec * 1e3:.1f} ms here) "
            f"ub={used} B of {UB_LIMIT} ({100.0 * used / UB_LIMIT:.1f}%) "
            f"[{os.path.dirname(path)}]",
            flush=True,
        )

    # The value-slice decision (DESIGN.md sec 1.6.3): the plan's width against a narrow
    # occupancy slice, A/B interleaved on the same workload and the same inputs.
    if _wanted("value-slice"):
        inputs = make_inputs([2048, 2048], 4, 64, torch.bfloat16, seed=7)
        wide = _launch(inputs)
        inputs16 = make_inputs([2048, 2048], 4, 64, torch.bfloat16, seed=7, value_tile=16)
        narrow = _launch(inputs16)
        used_wide, _ = _artifact_ub_bytes(wide[0])
        used_narrow, _ = _artifact_ub_bytes(narrow[0])
        wide_per, narrow_per = _ab_bench(wide, narrow)
        print(
            f"  value-slice: BV=64 (8 blocks, ub={used_wide} B) {wide_per * 1e6:.0f} us vs "
            f"BV=16 (32 blocks, ub={used_narrow} B) {narrow_per * 1e6:.0f} us "
            f"-> {wide_per / narrow_per:.2f}x (design probe 1.45x; Stage 4 owns the call)",
            flush=True,
        )


def _kernel_source_evidence(kernel, label, expected_stores=2):
    """What the emitted code says about the layers this kernel must not use.

    A pure Vector kernel has no Cube operation, and its two outputs are the only UB->GM
    stores (one 16-bit staging copy per column block and chunk, one fp32 state copy).
    This is the machine check behind "L1/L0A/L0B/L0C = 0" (DESIGN.md sec 4.5) and behind
    the "only one 16-bit rounding site" claim.
    """
    src = kernel.get_kernel_source()
    gemm = len(re.findall(r"\b(?:asc_)?gemm", src))
    stores = len(re.findall(r"asc_copy_ub2gm", src))
    loads = len(re.findall(r"asc_copy_gm2ub", src))
    syncs = len(re.findall(r"asc_syncthreads", src))
    if gemm:
        raise AssertionError(f"{label}: the emitted kernel has {gemm} Cube operations")
    if stores < expected_stores:
        raise AssertionError(
            f"{label}: {stores} UB->GM stores, the contract has {expected_stores} outputs"
        )
    print(
        f"  OK bnd-emitted: {label} -> 0 Cube ops, {stores} UB->GM stores, "
        f"{loads} GM->UB loads, {syncs} block syncs",
        flush=True,
    )
    return stores, loads, syncs


def _direct_case():
    """``W = 0`` and ``A = I``: the one coefficient matrix the WY generator never makes."""
    inputs = make_direct_inputs([130, 70], 2, 64, seed=51)
    _finish_case("bnd-a-identity", inputs, expected_blocks=4)
    out_v = inputs["u"].abs().max().item()
    if out_v == 0.0:
        raise AssertionError("bnd-a-identity: u is zero, the case proves nothing")
    print(
        "  OK bnd-a-identity: W = 0, A = I (o = Q S + u) matches the fp64 golden",
        flush=True,
    )


def run_boundary():
    """Flag combinations, degenerate inputs, K != V and the build-time refusals."""
    print("boundary: flag combinations, degenerate values, refusals", flush=True)

    # The emitted code of a plain build: no Cube, two output stores, block syncs present
    # (the cross-thread hand-overs rely on them, DESIGN.md sec 7 / sec 9.1 #6).
    if _wanted("bnd-emitted"):
        plain = make_inputs([128], 2, 64, torch.bfloat16, seed=11)
        kernel, _args = _launch(plain)
        _kernel_source_evidence(kernel, "K=V=64")
        svf = make_inputs([128], 2, 128, torch.bfloat16, seed=11, state_v_first=True)
        kernel_svf, _a = _launch(svf)
        _kernel_source_evidence(kernel_svf, "K=V=128 state_v_first")

    # dim_k != dim_v is contract-legal (unused by the manifest): u takes [0:V], w [0:K].
    if _wanted("bnd-kv"):
        run_case("bnd-k64-v128", [130], 1, 64, torch.bfloat16, dim_v=128, seed=33,
                 expected_blocks=1, quiet=True)
        print("  OK bnd-k64-v128: dim_k != dim_v matches the fp64 golden", flush=True)
    if _wanted("bnd-kv2"):
        run_case("bnd-k128-v64", [130], 2, 128, torch.bfloat16, dim_v=64, seed=34,
                 expected_blocks=2, quiet=True)
        print("  OK bnd-k128-v64: dim_k > dim_v matches the fp64 golden", flush=True)

    # A narrow key (fp16) and a 96-wide key: the guards are multiples of 16, not 64/128.
    if _wanted("bnd-fp16"):
        run_case("bnd-fp16", [192], 2, 64, torch.float16, seed=31, expected_blocks=2)
    if _wanted("bnd-d96"):
        # A 96-wide *key* with a 64-wide value slice (dim_v = 96 would leave NVB = 64 and
        # a 96 % 64 column block, which the design refuses at build time).
        run_case("bnd-d96", [130], 1, 96, torch.bfloat16, dim_v=64, seed=34,
                 expected_blocks=1, quiet=True)
        print("  OK bnd-d96: dim_k = 96 matches the fp64 golden", flush=True)

    # state_v_first at the widest shape: 205 312 B of UB and two hs staging rounds.
    if _wanted("bnd-svf128"):
        run_case("bnd-svf128", [130], 2, 128, torch.bfloat16, seed=35, h0_scale=0.01,
                 state_v_first=True, expected_blocks=2, quiet=True)
        print("  OK bnd-svf128: [V, K] state at K = V = 128 matches the fp64 golden",
              flush=True)

    # One token, 63 tokens, 65 tokens (a one-row chunk and a one-row second chunk).
    if _wanted("bnd-short"):
        run_case("bnd-one-token", [1], 1, 64, torch.bfloat16, seed=36, expected_blocks=1)
        run_case("bnd-63-tokens", [63], 1, 64, torch.bfloat16, seed=37, expected_blocks=1)
        run_case("bnd-65-tokens", [65], 1, 64, torch.bfloat16, seed=38, expected_blocks=1)

    # Eight sequences: the per-sequence chunk offset chain at N = 8 (the manifest's top).
    if _wanted("bnd-sequences"):
        run_case("bnd-8seq", [128] * 8, 2, 64, torch.bfloat16, seed=39,
                 expected_blocks=16)

    # dec constant 0.5: the state decays instead of accumulating.
    if _wanted("bnd-dec"):
        run_case("bnd-dec-half", [256], 2, 64, torch.bfloat16, seed=40, h0_scale=0.01,
                 dec_mode=(0.5,), expected_blocks=2, quiet=True)
        print("  OK bnd-dec-half: dec = 0.5 matches the fp64 golden", flush=True)

    # A = I with W = 0 (the degenerate coefficient pair).
    if _wanted("bnd-a-identity"):
        _direct_case()

    # The scaffold's own call form: a torch dtype instead of the string, which must land
    # on the same build (dtype normalisation) and on the same numbers.
    if _wanted("bnd-scaffold"):
        probe = make_inputs([128], 2, 64, torch.bfloat16, seed=41)
        _k_str, out_str = _run(probe)
        _k_typed, out_typed = _run(probe, typed=True)
        _same_bits("bnd-scaffold-call", out_str, out_typed)
        print("  OK bnd-scaffold-call: the torch-dtype call matches bitwise", flush=True)

    # Builds outside the contract must refuse rather than compute something else.
    if _wanted("bnd-refuse"):
        base = dict(
            value_heads=2,
            dim_k=64,
            dim_v=64,
            chunk_size=CHUNK,
            dtype="bfloat16",
            total_tokens=128,
            num_seqs=1,
        )
        for kwargs, label, error in (
            ({"chunk_size": 32}, "chunk32", ValueError),
            ({"value_tile": 24}, "value-tile-24", ValueError),
            ({"value_tile": 256}, "value-tile-wide", ValueError),
            ({"dim_v": 96}, "dv96-column-block", ValueError),
            ({"dtype": "float32"}, "dtype-fp32", ValueError),
            ({"dim_k": 40}, "dk40", ValueError),
            ({"total_tokens": 0}, "no-tokens", ValueError),
            ({"num_seqs": 0}, "no-sequences", ValueError),
        ):
            args = dict(base)
            args.update(kwargs)
            try:
                chunk_scan_program(**args)
            except error:
                print(f"  OK bnd-refuse-{label}: {error.__name__}", flush=True)
            else:
                raise AssertionError(f"{label} must be refused with {error.__name__}")

    # The artifact's UB of every flag combination this suite exercised must stay under the
    # measured limit: 98 560 / 172 544 / 205 312 / 49 408 B per DESIGN.md sec 4.5.
    if _wanted("bnd-ub"):
        for seq_lens, heads, dim, kwargs, label in (
            ([128], 4, 64, {}, "K=V=64"),
            ([128], 16, 128, {}, "K=V=128"),
            ([128], 4, 64, {"state_v_first": True}, "K=V=64-svf"),
            ([128], 16, 128, {"state_v_first": True}, "K=V=128-svf"),
            ([128], 4, 64, {"value_tile": 32}, "K=V=64-bv32"),
            ([128], 4, 64, {"value_tile": 16}, "K=V=64-bv16"),
            ([128], 4, 128, {"dim_v": 64}, "K128-V64"),
        ):
            probe = make_inputs(seq_lens, heads, dim, torch.bfloat16, seed=42, **kwargs)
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
    parser.add_argument(
        "--only",
        default=None,
        help="development filter: run only the cases whose name contains this substring",
    )
    args = parser.parse_args()
    global _CASE_FILTER
    _CASE_FILTER = args.only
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
