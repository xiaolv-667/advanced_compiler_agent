# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Per-chunk triangular inverse of the delta rule (Ascend 950PR).

The migrated function ``_prefill_blocksolve_A_bthd_tl`` of ``DeltaNetFwdOp`` (GPU source
``src/tileops/kernels/linear_attention/gdn/prefill_prepare.py``, factory at 159-602).  For
every ``(chunk of 64 packed tokens, recurrent head)`` it forms

    A[0, base+i, hid, :] = (I + strict_tril(diag(beta_i) G'))^-1     G' = K K^T
                                                                     (l2norm: diag(kappa) K K^T diag(kappa))

with ``beta`` scaled onto the Gram's *rows*, ``kappa = rsqrt(||k_i||^2 + 1e-6)`` written to
``k_rnorm`` when the call normalizes, and the optional chunk-local log gate taken out of the
inverse as a diagonal similarity transform (``a = diag(e^g) a_0 diag(e^-g)``).  ``A`` is the
unit lower triangle three later passes of this op contract against, so its diagonal must be
exactly 1 and its upper triangle exactly 0.

The call is mostly ungated in production (both prefill regions pass ``use_gate=False``) and
``DeltaNetChunkPrefillFwdKernel`` hands ``g`` a ``torch.empty``: this build therefore never
issues a ``g`` transfer unless ``use_gate`` holds, and L0-e proves it with a NaN-filled ``g``
(a hard gate, not an optional case).

NPU algorithm (DESIGN.md sec 0.6 family C3, rewritten in round 6): one block per
``(chunk, head)``, 128 lanes, no Cube and no L1/L0 - the whole 64 x 64 solve lives in UB and
in frame-resident fragments.  Stages: (1) the Gram over the lower ten 16 x 16 blocks, whose
four 16-row blocks share **one** contraction loop (`d` serial iterations) unrolled 4-way at
trace time - the per-element accumulation order is the plain `d` ascending sum, so the result
is bitwise identical to the previous four-loop form; (2) ``L = strict_lower(diag(beta) G')``;
(3) a **blocked-32 inverse**: four 16 x 16 diagonal blocks inverted by a 16-step masked
rank-1 sweep in parallel, then the two intra-32 merges ``X_10 = -X_11 (L_10 X_00)`` and
``X_32 = -X_33 (L_32 X_22)`` in parallel (16 + 16 steps), then one pair of 32 x 32 x 32
products ``Y = L21 A11`` / ``X21 = -X22 Y`` (32 + 32 steps).  That is 112 dependent vector
steps against the 4 x 4-only schedule's 272 (16 + six ascending merges of 32/48/32/64/48/32)
for +6.9 % MAC.  The 16-bit materialisation points the source has (``solve_dtype = dtype``)
are kept: ``L``, the diagonal inverses, one rounding per block product (``work`` /
``work32``) and the output round to the activation dtype, while every contraction
accumulates in fp32.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 _prefill_blocksolve_A_bthd_tl.py --level L0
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

# The chunk the source's block solve is fixed at (chunk_size != 64 raises there too).
CHUNK = 64
# The block the inverse is staged in (prefill_common.INVERSE_BLOCK).
BLK = 16
# One full vector: a 16 x 16 block product is 2 elements per lane, a 64 x 64 pass 32.
THREADS = 128
# log2(e): the source folds the natural-log gate into exp2 (prefill_prepare.py 391-430).
LOG2E = 1.4426950408889634
# fla.modules.l2norm's epsilon, the value the harness reference adds as well.
L2NORM_EPS = 1e-6
# Vector cores observed on Ascend950PR_9579 (torch.npu.get_device_properties).
VECTOR_CORES = 56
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
# (_tolerances: float16 1e-3/1e-3, everything else 1.6e-2/1.6e-2); the fp32 k_rnorm is
# judged on its own scale instead (DESIGN.md sec 8.2).
_TOL = {torch.bfloat16: (1.6e-2, 1.6e-2), torch.float16: (1e-3, 1e-3)}
_FP32_TOL = (1e-5, 1e-5)


# ---------------------------------------------------------------------------
# Golden: fp64 reference of the mathematical contract (DESIGN.md sec 8.1)
# ---------------------------------------------------------------------------


def golden_blocksolve_A(
    k,
    g,
    beta,
    cu_seqlens,
    chunk_size,
    use_gate,
    l2norm,
    beta_sigmoid,
    allow_neg_eigval,
    uniform_seq_len,
):
    """fp64 reference of DESIGN.md sec 0.1, never of the optimised formula.

    ``k`` is ``(1, T, key_head, D)``, ``g`` ``(1, T, head)`` fp32 (read only where
    *use_gate*), ``beta`` ``(1, T, head)`` and ``cu_seqlens`` ``(N+1,)`` (read only where
    *uniform_seq_len* is 0).  Returns ``(A, k_rnorm)`` with ``A`` in ``k``'s dtype and
    ``k_rnorm`` fp32, ``A`` shaped ``(1, T, head, chunk_size)`` and zero outside each
    chunk's own ``nrows`` columns/rows.

    The chunk grid restarts at every sequence start - a global 64-aligned grid is the
    recorded trap (``TRAP-blocksolve-a-chunk-grid-per-sequence``).
    """
    C = chunk_size
    _, total, key_head, _dim = k.shape
    head = int(beta.shape[-1])
    group = head // key_head
    k64 = k.double()
    b64 = beta.double()
    if uniform_seq_len:
        lengths = [int(uniform_seq_len)] * (int(total) // int(uniform_seq_len))
    else:
        lengths = [int(e - s) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])]
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    A = torch.zeros(1, total, head, C, dtype=torch.float64)
    rn = torch.zeros(1, int(total) if l2norm else 1, key_head, dtype=torch.float64)
    eye = torch.eye(C, dtype=torch.float64)
    for hid in range(head):
        khid = hid // group
        for s in range(len(lengths)):
            for lo in range(starts[s], starts[s + 1], C):
                hi = min(lo + C, starts[s + 1])
                n = hi - lo
                key = k64[0, lo:hi, khid]
                step = b64[0, lo:hi, hid]
                if beta_sigmoid:
                    step = torch.sigmoid(step) * (2.0 if allow_neg_eigval else 1.0)
                if l2norm:
                    kappa = torch.rsqrt((key * key).sum(-1) + L2NORM_EPS)
                    key = key * kappa.unsqueeze(-1)
                    # One recurrent head per group writes; the value is the same matrix
                    # column either way (source 372-375).
                    if hid % group == 0:
                        rn[0, lo:hi, khid] = kappa
                gram = key @ key.transpose(0, 1) * step.unsqueeze(1)
                if use_gate:
                    gv = g[0, lo:hi, hid].double()
                    gram = gram * torch.exp2(
                        (gv.unsqueeze(1) - gv.unsqueeze(0)) * LOG2E
                    )
                lower = eye[:n, :n] + torch.tril(gram, diagonal=-1)
                A[0, lo:hi, hid, :n] = torch.linalg.inv(lower)
    return A.to(k.dtype), rn.float()


# ---------------------------------------------------------------------------
# Kernel (DESIGN.md sec 3.3)
# ---------------------------------------------------------------------------


def _dt(value):
    """The backend dtype name of a torch dtype / 'torch.x' / 'x' (the scaffold passes both)."""
    name = str(value).rsplit(".", 1)[-1]
    if name not in _TORCH_TO_TL.values():
        raise ValueError(f"blocksolve_A: unsupported dtype {value!r}")
    return name


def _step_fp32(raw, dtype, beta_sigmoid, allow_neg_eigval):
    """The delta step at fp32, from the 16-bit value the source stores.

    ``prefill_common.step_size`` runs the sigmoid in fp32 but returns *raw*'s dtype, so the
    solve sees the activation-dtype value; this build reproduces that materialisation
    (DESIGN.md sec 0.1 item 1).  ``use_gate`` never changes it.
    """
    if not beta_sigmoid:
        return T.cast(raw, "float32")
    scaled = T.sigmoid(T.cast(raw, "float32")) * (2.0 if allow_neg_eigval else 1.0)
    return T.cast(T.cast(scaled, dtype), "float32")


@functools.lru_cache(maxsize=32)
def _prefill_blocksolve_A_bthd_tl(
    total_tokens,
    num_sequences,
    head,
    key_head,
    chunk_size,
    dim_k,
    dtype,
    offsets_dtype,
    use_gate=True,
    l2norm=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    uniform_seq_len=0,
):
    """Build the block-solve program for one (shape, dtype, flag) combination.

    The thirteen parameters (names, order, defaults) and the six-tensor call

        kernel(k, g, beta, cu_seqlens, A, k_rnorm)

    are the scaffold's ``prefill_blocksolve_A_bthd`` contract, with ``A`` and ``k_rnorm``
    allocated by the caller (``out_idx=[]``, exactly as the source has no ``out_idx``).
    Every shape and flag is a build constant - the source specialises the same way and
    caches with ``lru_cache(32)``.
    """
    # The scaffold hands ``str(k.dtype).split(".")[-1]`` while a direct caller may pass a
    # torch dtype, so normalise first (lesson of ``_build_prepare_h_kernel``).
    dtype = _dt(dtype)
    offsets_dtype = _dt(offsets_dtype)

    # ---- build guards (DESIGN.md sec 3.5.1 / 9.2: refuse, never silently differ) ----
    if chunk_size != CHUNK or dim_k not in (64, 128):
        raise ValueError(
            f"blocksolve_A requires chunk=64 and dim_k in (64, 128), got {chunk_size}/{dim_k}"
        )
    if dtype not in ("float16", "bfloat16"):
        raise ValueError(f"blocksolve_A keeps a 16-bit activation dtype, got {dtype}")
    if offsets_dtype not in ("int32", "int64"):
        raise ValueError(f"blocksolve_A takes int32/int64 offsets, got {offsets_dtype}")
    if head < 1 or key_head < 1 or head % key_head:
        raise ValueError(f"head ({head}) must be a multiple of key_head ({key_head})")
    if total_tokens < 1 or num_sequences < 1:
        raise ValueError(
            f"blocksolve_A needs at least one token and one sequence, got "
            f"{total_tokens}/{num_sequences}"
        )
    if uniform_seq_len and num_sequences * uniform_seq_len != total_tokens:
        raise ValueError(
            f"uniform_seq_len ({uniform_seq_len}) over num_sequences ({num_sequences}) does "
            f"not sum to total_tokens ({total_tokens})"
        )
    # A Python-level unroll of 0 silently emits an empty kernel
    # (TRAP-950-python-unroll-zero-emits-empty-kernel): the Gram has four row blocks and the
    # merge walk has three outer steps.
    assert CHUNK // BLK >= 2 and CHUNK % BLK == 0

    group = head // key_head
    chunks_per_seq = -(-uniform_seq_len // CHUNK) if uniform_seq_len else 0
    num_chunks = (
        num_sequences * chunks_per_seq
        if uniform_seq_len
        else total_tokens // CHUNK + num_sequences
    )
    # The Gram's four row blocks and the six merge steps, as trace-time tuples: a
    # `for ... in range(...)` inside a traced body is a *runtime* loop on this builder
    # (PL-950-eager-trace-discipline 1), and the block offsets must be Python constants.
    # round 6: the 4x4 grid is merged as two intra-32 (L1) and one inter-32 (L2) step,
    # i.e. a fixed dependency graph rather than the six-step ascending walk.
    assert num_chunks >= 1 and group >= 1
    assert CHUNK // BLK == 4 and BLK * 2 == 32
    # A build without the reciprocal norm leaves the caller's one-token placeholder alone.
    rnorm_tokens = total_tokens if l2norm else 1
    d = dim_k

    def _window(cid, cu):
        """The chunk's ``(base, end)`` as value expressions, not ``T.alloc_local`` scalars.

        They are read inside a ``T.SimtVF`` frame (the tail-row guard), where a local
        scalar is refused at compile time (CONST-950-simt-scalar-guard-forms note 1); a
        scalar built from ``cu_seqlens`` loads is the device-verified form instead.

        The offsets path is the source's per-sequence chunk grid: ``num_chunks`` bounds the
        most chunks the offsets can describe, the block index is clamped to the last real
        one (a redundant block repeats it and rewrites the same bytes), and each sequence's
        chunks restart at ``cu_seqlens[s]``.
        """
        if uniform_seq_len:
            row0 = cid // chunks_per_seq * uniform_seq_len
            return row0 + cid % chunks_per_seq * CHUNK, row0 + uniform_seq_len
        lo = [T.cast(cu[s], "int32") for s in range(num_sequences)]
        hi = [T.cast(cu[s + 1], "int32") for s in range(num_sequences)]
        cnt = [T.ceildiv(hi[s] - lo[s], CHUNK) for s in range(num_sequences)]
        total = cnt[0]
        for s in range(1, num_sequences):
            total = total + cnt[s]
        pick = T.min(cid, total - 1)
        base = T.cast(0, "int32")
        end = T.cast(0, "int32")
        pre = T.cast(0, "int32")
        for s in range(num_sequences):
            # The window is one of N cells, selected by an indicator that multiplies the
            # accumulated value exactly once.  Folding the chain as a nested
            # `if_then_else(cond, value, acc)` would repeat `acc` in both arms, i.e. a
            # 2**N expression tree - measured: N = 4 compiles to 50 KB of generated C,
            # N = 6 to 146 KB and N = 8 never finishes.  The cells are disjoint, so the
            # sum is exact.
            inside = T.if_then_else(
                pre <= pick,
                T.if_then_else(pick < pre + cnt[s], T.cast(1, "int32"), T.cast(0, "int32")),
                T.cast(0, "int32"),
            )
            base = base + inside * (lo[s] + (pick - pre) * CHUNK)
            end = end + inside * hi[s]
            pre = pre + cnt[s]
        return base, end

    @T.prim_func
    def prefill_blocksolve_A_bthd_tl(
        k: T.Tensor((1, total_tokens, key_head, d), dtype),
        g: T.Tensor((1, total_tokens, head), "float32"),
        beta: T.Tensor((1, total_tokens, head), dtype),
        cu_seqlens: T.Tensor((num_sequences + 1,), offsets_dtype),
        A: T.Tensor((1, total_tokens, head, CHUNK), dtype),
        k_rnorm: T.Tensor((1, rnorm_tokens, key_head), "float32"),
    ):
        with T.Kernel(num_chunks * head) as bx:
            cid = bx // head
            hid = bx % head
            # Recurrent head hid reads the key head it shares with its group.
            khid = hid // group

            # The window as a value expression (the tail guard inside the VF frame below
            # has to read it, and a T.alloc_local scalar cannot be read there) and, once,
            # as the scalar every copy/store base and extent uses.  Each use re-emits the
            # whole O(num_sequences) scan, so hoisting keeps the emitted code - and the
            # per-block scalar work at the production partition count - bounded.
            wbase, wend = _window(cid, cu_seqlens)
            # nrows >= 1 by construction (a degenerate empty sequence set would divide by
            # zero in the grid instead).
            wnrows = T.min(CHUNK, T.max(wend - wbase, 1))
            base = T.alloc_local((1,), "int32")
            nrows = T.alloc_local((1,), "int32")
            base[0] = wbase
            nrows[0] = wnrows

            # ---- UB residency: the whole 64 x 64 solve, 84 KiB at D = 128 ----
            k16 = T.alloc_shared((CHUNK, d), dtype)             # k rows of this chunk
            kT = T.alloc_shared((d, CHUNK), "float32")          # transpose copy for the Gram
            G = T.alloc_shared((CHUNK, CHUNK), "float32")       # K K^T, lower ten blocks
            lt = T.alloc_shared((CHUNK, CHUNK), dtype)          # L = strict_lower(beta G')
            xt = T.alloc_shared((CHUNK, CHUNK), dtype)          # the inverse
            # Row width 32 keeps the 32-element UB row stride the backend requires
            # (TRAP-950-ub-row-stride-align); only the first 16 columns are used.
            work = T.alloc_shared((BLK, 2 * BLK), dtype)        # the two L1 partial products
            work32 = T.alloc_shared((2 * BLK, 2 * BLK), dtype)  # the L2 Y product
            bs = T.alloc_shared((CHUNK, 1), "float32")          # the step, fp32
            bu = T.alloc_shared((CHUNK, 1), dtype)              # beta rows as handed in
            g32 = T.alloc_shared((CHUNK, 1), "float32")         # g rows (gated builds only)
            if l2norm:
                rn = T.alloc_shared((CHUNK, 1), "float32")      # kappa

            # ---- load: the chunk's rows, then clear whatever lies past its end ----
            # Only the rows a chunk owns are transferred (DESIGN.md sec 1.6.1 O5): the tail
            # rows are zeroed instead of being read with a clamped index, which removes both
            # the per-element T.min and any read past the tensor.
            T.copy(
                k[0, base[0] : base[0] + nrows[0], khid, 0:d], k16[: nrows[0], :]
            )
            T.copy(
                beta[0, base[0] : base[0] + nrows[0], hid : hid + 1], bu[: nrows[0], :]
            )
            if use_gate:
                T.copy(
                    g[0, base[0] : base[0] + nrows[0], hid : hid + 1], g32[: nrows[0], :]
                )
            if nrows[0] < CHUNK:
                # A masked key row must contribute exactly zero, or an uninitialised UB row
                # takes part in the products (CONST-950-simt-scalar-guard-forms F4).
                with T.SimtVF(threads=THREADS):
                    for j in T.serial(CHUNK):
                        if j >= wnrows:
                            for dd in T.Parallel(d):
                                k16[j, dd] = T.cast(0, dtype)
                            for one in T.Parallel(1):
                                bu[j, 0] = T.cast(0, dtype)
                                if use_gate:
                                    g32[j, 0] = T.float32(0)

            # ---- the solve: Gram, L, the diagonal sweep, the six merges, the gate ----
            with T.SimtVF(threads=THREADS):
                # round 7: every Gram accumulator has a power-of-two shape.  The 16 x 48
                # row block of round 6 made the backend flatten the tile onto 128 lanes
                # with an integer `/ 3` and `% 24` in the *inner* address arithmetic
                # (measured: 6 div/mod per dd step, 384 per block); splitting it into a
                # 16 x 32 and a 16 x 16 block keeps the same element count and the same
                # dd-ascending accumulation order (bitwise identical) and turns the
                # addressing into masks.
                accG0 = T.alloc_fragment((BLK, BLK), "float32")
                accG1 = T.alloc_fragment((BLK, 2 * BLK), "float32")
                accG2 = T.alloc_fragment((BLK, 2 * BLK), "float32")
                accG2b = T.alloc_fragment((BLK, BLK), "float32")
                accG3 = T.alloc_fragment((BLK, 4 * BLK), "float32")
                accP = T.alloc_fragment((BLK, BLK), "float32")
                accQ = T.alloc_fragment((BLK, BLK), "float32")
                acc32 = T.alloc_fragment((2 * BLK, 2 * BLK), "float32")

                # The step, at the activation dtype then fp32 (source 288-294 + 391).
                for i in T.Parallel(CHUNK):
                    bs[i, 0] = _step_fp32(
                        bu[i, 0], dtype, beta_sigmoid, allow_neg_eigval
                    )

                # kT[d, i] = k16[i, d]: both Gram operands then run along the lanes.
                for dd, i in T.Parallel(d, CHUNK):
                    kT[dd, i] = T.cast(k16[i, dd], "float32")

                # round 7: G is written only where it is read (the ten lower 16 x 16
                # blocks, by the Gram store below) and the L pass is a guarded statement
                # instead of an if_then_else, so the upper triangle never has to be
                # cleared first.  Saves the 4096-element init pass per block.
                # The inverse starts at the identity, so its diagonal is exactly 1 and never
                # touched again (a rank-1 update only rewrites rows below the pivot).
                for i, j in T.Parallel(CHUNK, CHUNK):
                    xt[i, j] = T.if_then_else(
                        i == j, T.cast(1, dtype), T.cast(0, dtype)
                    )

                # Gram, lower ten 16 x 16 blocks: row block a covers columns < 16 (a + 1).
                # The four row blocks share one contraction loop: same per-element
                # accumulation order (dd ascending), 1/4 the serial iterations.
                for a, acc in ((0, accG0), (1, accG1), (2, accG2), (3, accG2b), (4, accG3)):
                    for i, j in T.Parallel(BLK, BLK * (1 if a in (0, 3) else (2 if a in (1, 2) else 4))):
                        acc[i, j] = T.float32(0)
                for dq in T.serial(d // 4):                   # fused + 4-way unrolled
                    for u in (0, 1, 2, 3):
                        dd = 4 * dq + u
                        for i, j in T.Parallel(BLK, BLK):
                            accG0[i, j] = accG0[i, j] + kT[dd, i] * kT[dd, j]
                        for i, j in T.Parallel(BLK, 2 * BLK):
                            accG1[i, j] = accG1[i, j] + kT[dd, BLK + i] * kT[dd, j]
                        for i, j in T.Parallel(BLK, 2 * BLK):
                            accG2[i, j] = accG2[i, j] + kT[dd, 2 * BLK + i] * kT[dd, j]
                        for i, j in T.Parallel(BLK, BLK):
                            accG2b[i, j] = accG2b[i, j] + kT[dd, 2 * BLK + i] * kT[
                                dd, 2 * BLK + j]
                        for i, j in T.Parallel(BLK, 4 * BLK):
                            accG3[i, j] = accG3[i, j] + kT[dd, 3 * BLK + i] * kT[dd, j]
                # store: row block 0 -> cols 0..15, row block 1 -> 0..31, row block 2 ->
                # cols 0..31 plus 32..47, row block 3 -> 0..63
                for i, j in T.Parallel(BLK, BLK):
                    G[i, j] = accG0[i, j]
                for i, j in T.Parallel(BLK, 2 * BLK):
                    G[BLK + i, j] = accG1[i, j]
                for i, j in T.Parallel(BLK, 2 * BLK):
                    G[2 * BLK + i, j] = accG2[i, j]
                for i, j in T.Parallel(BLK, BLK):
                    G[2 * BLK + i, 2 * BLK + j] = accG2b[i, j]
                for i, j in T.Parallel(BLK, 4 * BLK):
                    G[3 * BLK + i, j] = accG3[i, j]

                if l2norm:
                    # A row's sum of squares is already on the Gram's diagonal, so
                    # normalising the key needs no reduction and no pass over k (sec 1.6.1 O2).
                    for i in T.Parallel(CHUNK):
                        rn[i, 0] = T.rsqrt(G[i, i] + L2NORM_EPS)
                    for i, j in T.Parallel(CHUNK, CHUNK):
                        G[i, j] = T.if_then_else(
                            i // BLK >= j // BLK,
                            G[i, j] * rn[i, 0] * rn[j, 0],
                            G[i, j],
                        )

                # L = strict_lower(diag(beta) G'): beta scales the *row*, the mask keeps the
                # diagonal and the upper triangle out.
                for i, j in T.Parallel(CHUNK, CHUNK):
                    if i > j:
                        lt[i, j] = T.cast(bs[i, 0] * G[i, j], dtype)

                # ---- blocked-32 inverse of the unit lower triangle (round 6) ----------
                # 64 = 32 + 32, each 32 = 16 + 16.  With the 4x4 grid of 16-blocks
                # (indices 0..3) the dependency graph is three levels:
                #   L0  the four 16x16 diagonal blocks, 16-step masked rank-1 sweep,
                #       all four in parallel (depth 16, 4 x 16 x 16 elements per step);
                #   L1  the two intra-32 merges in parallel
                #         X_10 = -X_11 (L_10 X_00)     (top   32)
                #         X_32 = -X_33 (L_32 X_22)     (bottom 32)
                #       (depth 16 + 16, 2 x 16 x 16 elements per step);
                #   L2  the inter-32 merge, one pair of 32x32x32 products
                #         Y   = L21 X11                (Y = {(0,0),(1,0)} blocks of X21)
                #         X21 = -X22 Y
                #       (depth 32 + 32, 32 x 32 elements per step).
                # 112 dependent vector steps against the 272 of the 4x4-only schedule
                # (16 + six ascending merges of 32/48/32/64/48/32); same 16-bit
                # materialisation discipline as the source (one rounding per block
                # product: L, the diagonal inverses, ``work``/``work32``, the output).
                for r in T.serial(BLK):
                    for b in (0, 1, 2, 3):
                        for i, c in T.Parallel(BLK, BLK):
                            if i > r:
                                xt[BLK * b + i, BLK * b + c] = T.cast(
                                    T.cast(xt[BLK * b + i, BLK * b + c], "float32")
                                    - T.cast(lt[BLK * b + i, BLK * b + r], "float32")
                                    * T.cast(xt[BLK * b + r, BLK * b + c], "float32"),
                                    dtype,
                                )

                # L1: two independent 16x16x16 products (the two 32-wide halves), the
                # partial sums materialised once into the 16x32 ``work`` staging tile.
                for i, j in T.Parallel(BLK, BLK):
                    accP[i, j] = T.float32(0)
                for i, j in T.Parallel(BLK, BLK):
                    accQ[i, j] = T.float32(0)
                for kk in T.serial(BLK):
                    for i, j in T.Parallel(BLK, BLK):
                        accP[i, j] = accP[i, j] + (
                            T.cast(lt[BLK + i, kk], "float32")
                            * T.cast(xt[kk, j], "float32")
                        )
                    for i, j in T.Parallel(BLK, BLK):
                        accQ[i, j] = accQ[i, j] + (
                            T.cast(lt[3 * BLK + i, 2 * BLK + kk], "float32")
                            * T.cast(xt[2 * BLK + kk, 2 * BLK + j], "float32")
                        )
                for i, j in T.Parallel(BLK, BLK):
                    work[i, j] = T.cast(accP[i, j], dtype)
                for i, j in T.Parallel(BLK, BLK):
                    work[i, BLK + j] = T.cast(accQ[i, j], dtype)

                # L1 second product: X_10 = -X_11 work[:, 0:16], X_32 = -X_33 work[:, 16:32].
                for i, j in T.Parallel(BLK, BLK):
                    accP[i, j] = T.float32(0)
                for i, j in T.Parallel(BLK, BLK):
                    accQ[i, j] = T.float32(0)
                for kd in T.serial(BLK):
                    for i, j in T.Parallel(BLK, BLK):
                        accP[i, j] = accP[i, j] + (
                            T.cast(xt[BLK + i, BLK + kd], "float32")
                            * T.cast(work[kd, j], "float32")
                        )
                    for i, j in T.Parallel(BLK, BLK):
                        accQ[i, j] = accQ[i, j] + (
                            T.cast(xt[3 * BLK + i, 3 * BLK + kd], "float32")
                            * T.cast(work[kd, BLK + j], "float32")
                        )
                for i, j in T.Parallel(BLK, BLK):
                    xt[BLK + i, j] = T.cast(-accP[i, j], dtype)
                for i, j in T.Parallel(BLK, BLK):
                    xt[3 * BLK + i, 2 * BLK + j] = T.cast(-accQ[i, j], dtype)

                # L2: Y = L21 X11 over the full 32-wide k range (the strictly-upper zeros of
                # L21 and X11 make the single unmasked 32x32x32 product exact), one 16-bit
                # materialisation of Y, then X21 = -X22 Y.
                for i, j in T.Parallel(2 * BLK, 2 * BLK):
                    acc32[i, j] = T.float32(0)
                for kcol in T.serial(2 * BLK):
                    for i, j in T.Parallel(2 * BLK, 2 * BLK):
                        acc32[i, j] = acc32[i, j] + (
                            T.cast(lt[2 * BLK + i, kcol], "float32")
                            * T.cast(xt[kcol, j], "float32")
                        )
                for i, j in T.Parallel(2 * BLK, 2 * BLK):
                    work32[i, j] = T.cast(acc32[i, j], dtype)
                for i, j in T.Parallel(2 * BLK, 2 * BLK):
                    acc32[i, j] = T.float32(0)
                for kd in T.serial(2 * BLK):
                    for i, j in T.Parallel(2 * BLK, 2 * BLK):
                        acc32[i, j] = acc32[i, j] + (
                            T.cast(xt[2 * BLK + i, 2 * BLK + kd], "float32")
                            * T.cast(work32[kd, j], "float32")
                        )
                for i, j in T.Parallel(2 * BLK, 2 * BLK):
                    xt[2 * BLK + i, j] = T.cast(-acc32[i, j], dtype)

                if use_gate:
                    # a = diag(e^g) a_0 diag(e^-g) on the unit lower triangle only, so the
                    # zero above the diagonal can never meet an infinite factor and turn into
                    # a NaN (REVIEW.md suggestion 1); the diagonal keeps its exact 1.
                    for i, j in T.Parallel(CHUNK, CHUNK):
                        xt[i, j] = T.if_then_else(
                            i >= j,
                            T.cast(
                                T.exp2((g32[i, 0] - g32[j, 0]) * LOG2E)
                                * T.cast(xt[i, j], "float32"),
                                dtype,
                            ),
                            T.cast(0, dtype),
                        )

            # ---- store: only the rows the chunk owns, and only where the contract says ----
            T.copy(
                xt[: nrows[0], :],
                A[0, base[0] : base[0] + nrows[0], hid, 0:CHUNK],
            )
            if l2norm:
                if hid % group == 0:
                    T.copy(
                        rn[: nrows[0], :],
                        k_rnorm[0, base[0] : base[0] + nrows[0], khid : khid + 1],
                    )

    return tilelang.compile(prefill_blocksolve_A_bthd_tl, target="ascend", out_idx=[])


# ---------------------------------------------------------------------------
# Host inputs, launch and comparison
# ---------------------------------------------------------------------------


def _lengths(seq_lens, uniform_seq_len):
    """The per-sequence token counts the call describes."""
    if uniform_seq_len:
        return [int(uniform_seq_len)] * (sum(seq_lens) // int(uniform_seq_len))
    return [int(x) for x in seq_lens]


def make_inputs(
    seq_lens,
    heads,
    dim,
    dtype,
    *,
    key_head=None,
    seed=0,
    l2norm=False,
    use_gate=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    uniform_seq_len=0,
    beta_value=None,
    key_value=None,
    gate_value=None,
    cu_override=None,
    offsets_dtype=torch.int64,
):
    """One call's host inputs, at the harness magnitudes (``randn * 0.1``, ``rand * 0.5``).

    The distribution is the op's own ``gen_inputs``
    (``examples/TileOPs/tileops/workloads/linear_attention.py:207-210``): the 16-bit path's
    accuracy is set by ``beta * ||k||^2``, so a different distribution would measure the
    domain rather than the kernel.

    ``g`` is NaN-filled and ``k_rnorm`` NaN-filled whenever nothing may read or write them,
    so an accidental access cannot pass unnoticed.  ``cu_override`` feeds the
    ``uniform_seq_len`` build offsets it must never consult.
    """
    torch.manual_seed(seed)
    hg = heads if key_head is None else key_head
    lengths = _lengths(seq_lens, uniform_seq_len)
    total = sum(lengths)
    num_sequences = len(lengths)
    if cu_override is not None:
        cu = [int(x) for x in cu_override]
    else:
        cu = [0]
        for length in lengths:
            cu.append(cu[-1] + length)

    shape = (1, total, heads, dim)
    if key_value is None:
        k = (torch.randn((1, total, hg, dim), dtype=torch.float32) * 0.1).to(dtype)
    else:
        k = torch.full((1, total, hg, dim), float(key_value), dtype=torch.float32).to(dtype)
    if beta_value is None:
        beta = (torch.rand((1, total, heads), dtype=torch.float32) * 0.5).to(dtype)
    else:
        beta = torch.full((1, total, heads), float(beta_value), dtype=torch.float32).to(dtype)

    if not use_gate:
        # Never read on this build (the scaffold hands torch.empty here): a NaN fill turns
        # an accidental read into a failure.
        g = torch.full((1, total, heads), float("nan"), dtype=torch.float32)
    elif gate_value is not None:
        g = torch.full((1, total, heads), float(gate_value), dtype=torch.float32)
    else:
        # A chunk-local cumulative log gate: monotone decreasing inside every sequence, so
        # exp2(g_i - g_j) <= 1 for i > j and no factor can overflow.
        g = torch.zeros((1, total, heads), dtype=torch.float32)
        pos = 0
        for length in lengths:
            g[0, pos : pos + length] = -torch.cumsum(
                torch.rand((length, heads), dtype=torch.float32) * 0.3, dim=0
            )
            pos += length

    if l2norm:
        k32 = k.float()
        k_rnorm = (1.0 / torch.sqrt((k32 * k32).sum(-1, keepdim=True) + L2NORM_EPS)).squeeze(-1)
    else:
        # Declared in the ABI one token wide and written by nobody (source 204-205).
        k_rnorm = torch.full((1, 1, hg), float("nan"), dtype=torch.float32)

    return {
        "k": k,
        "g": g,
        "beta": beta,
        "cu": torch.tensor(cu, dtype=offsets_dtype),
        "k_rnorm": k_rnorm,
        "total": total,
        "num_sequences": num_sequences,
        "hg": hg,
        "l2norm": l2norm,
        "use_gate": use_gate,
        "beta_sigmoid": beta_sigmoid,
        "allow_neg_eigval": allow_neg_eigval,
        "uniform_seq_len": uniform_seq_len,
        "offsets_dtype": offsets_dtype,
        "lengths": lengths,
        "cu_list": cu,
    }


def num_chunks_of(inputs):
    """The grid's chunk count, as the source's ``tile_upper_bound`` / uniform arithmetic."""
    if inputs["uniform_seq_len"]:
        return inputs["num_sequences"] * (-(-inputs["uniform_seq_len"] // CHUNK))
    return inputs["total"] // CHUNK + inputs["num_sequences"]


def _launch(heads, dim, dtype, inputs, *, typed=False):
    """Build the program, move the inputs, and pre-fill the two caller-owned outputs."""
    if typed:
        kernel = _prefill_blocksolve_A_bthd_tl(
            inputs["total"],
            inputs["num_sequences"],
            heads,
            inputs["hg"],
            CHUNK,
            dim,
            dtype,
            inputs["offsets_dtype"],
            inputs["use_gate"],
            inputs["l2norm"],
            inputs["beta_sigmoid"],
            inputs["allow_neg_eigval"],
            inputs["uniform_seq_len"],
        )
    else:
        kernel = _prefill_blocksolve_A_bthd_tl(
            inputs["total"],
            inputs["num_sequences"],
            heads,
            inputs["hg"],
            CHUNK,
            dim,
            _TORCH_TO_TL[dtype],
            _TORCH_TO_TL[inputs["offsets_dtype"]],
            inputs["use_gate"],
            inputs["l2norm"],
            inputs["beta_sigmoid"],
            inputs["allow_neg_eigval"],
            inputs["uniform_seq_len"],
        )
    dev = "npu"
    # Both outputs start as NaN: a chunk the kernel forgets to store shows up as a hole
    # instead of as a plausible zero (production hands torch.empty to both).
    A = torch.full((1, inputs["total"], heads, CHUNK), float("nan"), dtype=dtype, device=dev)
    rnorm = inputs["total"] if inputs["l2norm"] else 1
    rn = torch.full(
        (1, rnorm, inputs["hg"]), float("nan"), dtype=torch.float32, device=dev
    )
    args = (
        inputs["k"].to(dev).contiguous(),
        inputs["g"].to(dev).contiguous(),
        inputs["beta"].to(dev).contiguous(),
        inputs["cu"].to(dev).contiguous(),
        A,
        rn,
    )
    return kernel, args, A, rn


def _call(heads, dim, dtype, inputs, *, typed=False):
    kernel, args, A, rn = _launch(heads, dim, dtype, inputs, typed=typed)
    kernel(*args)
    torch.npu.synchronize()
    return A, rn


def _check_A(name, got, want, dtype):
    """Compare the inverse against the fp64 golden, one store step wide where that is larger.

    The literal bound is ``atol + rtol * |ref|`` from the op's prefill verification; it is
    tighter than one rounding unit of a 16-bit store for ``|x| < 0.95``, so an element whose
    fp32 value sits on a rounding boundary may differ by exactly one store step.  Both counts
    are returned and printed, so a boundary straddle is not read as an accuracy loss.  Any NaN
    left in the output is a hole: every row of ``A`` belongs to exactly one chunk.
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


def _check_rnorm(name, got, want, l2norm):
    """``k_rnorm`` is fp32 and lossless in the kernel; without l2norm it must stay untouched."""
    if not l2norm:
        live = int((~torch.isnan(got)).sum())
        if live:
            raise AssertionError(
                f"{name}: {live} slots of the one-token placeholder were written on a build "
                "that declares no reciprocal norm"
            )
        return 0.0
    got32 = got.float()
    want32 = want.float()
    holes = int(torch.isnan(got32).sum())
    if holes:
        raise AssertionError(f"{name}: {holes} reciprocal norms were never written")
    atol, rtol = _FP32_TOL
    diff = (got32 - want32).abs()
    bad = int((diff > atol + rtol * want32.abs()).sum())
    if bad:
        raise AssertionError(
            f"{name}: {bad}/{diff.numel()} kappa slots exceed {atol}/{rtol} "
            f"(max_abs_diff={diff.max().item():.6e})"
        )
    return diff.max().item()


def run_case(
    name,
    seq_lens,
    heads,
    dim,
    dtype=torch.bfloat16,
    *,
    key_head=None,
    l2norm=False,
    use_gate=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    uniform_seq_len=0,
    seed=0,
    beta_value=None,
    key_value=None,
    gate_value=None,
    cu_override=None,
    offsets_dtype=torch.int64,
    expected_blocks=None,
):
    """One call: inputs -> kernel -> fp64 golden -> tolerance check on both outputs."""
    inputs = make_inputs(
        seq_lens,
        heads,
        dim,
        dtype,
        key_head=key_head,
        seed=seed,
        l2norm=l2norm,
        use_gate=use_gate,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        uniform_seq_len=uniform_seq_len,
        beta_value=beta_value,
        key_value=key_value,
        gate_value=gate_value,
        cu_override=cu_override,
        offsets_dtype=offsets_dtype,
    )
    got_A, got_rn = _call(heads, dim, dtype, inputs)
    ref_A, ref_rn = golden_blocksolve_A(
        inputs["k"],
        inputs["g"],
        inputs["beta"],
        inputs["cu"],
        CHUNK,
        use_gate,
        l2norm,
        beta_sigmoid,
        allow_neg_eigval,
        uniform_seq_len,
    )
    a_max, a_step, a_strict = _check_A(f"{name}.A", got_A.cpu(), ref_A, dtype)
    r_max = _check_rnorm(f"{name}.k_rnorm", got_rn.cpu(), ref_rn, l2norm)
    chunks = num_chunks_of(inputs)
    blocks = chunks * heads
    if expected_blocks is not None and blocks != expected_blocks:
        raise AssertionError(f"{name}: {blocks} blocks, the design plans {expected_blocks}")
    print(
        f"  OK {name}: seq={list(seq_lens)} H={heads}/Hg{inputs['hg']} D={dim} "
        f"{str(dtype)[6:]} gate={int(use_gate)} l2={int(l2norm)} "
        f"bsig={int(beta_sigmoid)} neg={int(allow_neg_eigval)} uni={uniform_seq_len} "
        f"tokens={inputs['total']} chunks={chunks} blocks={blocks} | "
        f"A max_abs={a_max:.3e} max_store_step={a_step:.2f} literal_viol={a_strict} | "
        f"k_rnorm max_abs={r_max:.3e}",
        flush=True,
    )
    return a_max


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def run_L0():
    """DESIGN.md sec 8.3: the threshold cases L0-a .. L0-l, in that order."""
    print("L0: block-solve threshold cases (DESIGN.md sec 8.3)", flush=True)

    # L0-a: the minimum shape - one chunk, one head, one 64-token sequence.  This is also
    # the only case that can expose a loop-carried RAW the compiler failed to sync inside
    # the 16-step sweep: the inverse is compared element by element.
    run_case("L0-a", [64], 1, 64, torch.bfloat16, seed=1, expected_blocks=2)

    # L0-b: two heads, fp16, one redundant block (real chunks 2, grid 3).
    run_case("L0-b", [128], 2, 64, torch.float16, seed=2, expected_blocks=6)

    # L0-c: a short last chunk (100 = 64 + 36) and a second sequence that starts at token
    # 100 - not a multiple of 64, so a global chunk grid would put the tail 36 tokens in
    # the wrong rows (TRAP-blocksolve-a-chunk-grid-per-sequence).
    run_case("L0-c", [100, 200], 2, 128, torch.bfloat16, seed=3, expected_blocks=12)

    # L0-d: the varlen-ragged layout at head 4 - a 1-token sequence, a 63-token one, 16 and
    # 48 full chunks, and two redundant blocks (the grid's upper bound is 68).
    run_case(
        "L0-d", [1, 63, 1000, 3032], 4, 64, torch.bfloat16, seed=4, expected_blocks=272
    )

    # L0-e: hard gate - with use_gate=False the build must not touch g at all.  Two runs of
    # the same inputs, one with a NaN g and one with a finite decreasing gate, must agree
    # bit for bit.  (DeltaNetChunkPrefillFwdKernel hands g a torch.empty.)
    inputs_nan = make_inputs([128], 2, 64, torch.bfloat16, seed=5)
    inputs_fin = make_inputs([128], 2, 64, torch.bfloat16, seed=5, gate_value=-0.5)
    a_nan, _ = _call(2, 64, torch.bfloat16, inputs_nan)
    a_fin, _ = _call(2, 64, torch.bfloat16, inputs_fin)
    if not torch.equal(a_nan, a_fin):
        raise AssertionError(
            "L0-e: a NaN g changed the output on a use_gate=False build - the g transfer or "
            "the gate epilogue is outside the build-time guard"
        )
    print(
        "  OK L0-e: use_gate=False ignores g bitwise (NaN fill vs a finite gate)",
        flush=True,
    )

    # L0-f: the narrow extent must not read the neighbouring sequence.  Sequence 2's rows
    # are NaN; sequence 1's rows of A must come out bitwise identical.
    clean = make_inputs([64, 64], 1, 64, torch.bfloat16, seed=6)
    dirty = make_inputs([64, 64], 1, 64, torch.bfloat16, seed=6)
    dirty["k"][:, 64:] = float("nan")
    dirty["beta"][:, 64:] = float("nan")
    a_clean, _ = _call(1, 64, torch.bfloat16, clean)
    a_dirty, _ = _call(1, 64, torch.bfloat16, dirty)
    if not torch.equal(a_clean[:, :64], a_dirty[:, :64]):
        raise AssertionError(
            "L0-f: sequence 2's NaN rows moved sequence 1's inverse - a chunk read past its "
            "own nrows tokens"
        )
    print("  OK L0-f: a NaN neighbour leaves sequence 1's A bitwise identical", flush=True)

    # L0-g: GQA - four recurrent heads over two key heads, and the reciprocal norms the
    # call must write.  (Which head issues the store is not observable when both compute the
    # same kappa; what is observable is that every slot is written exactly once and right.)
    run_case(
        "L0-g",
        [128],
        4,
        64,
        torch.bfloat16,
        key_head=2,
        seed=7,
        l2norm=True,
        expected_blocks=12,
    )

    # L0-h: the uniform-length fast path with offsets the build must never consult.
    run_case(
        "L0-h",
        [128, 128],
        2,
        64,
        torch.bfloat16,
        seed=8,
        uniform_seq_len=128,
        cu_override=[0, 1, 2],
        expected_blocks=8,
    )

    # L0-i: the three transform flags together - raw logits, the doubled sigmoid, and a
    # chunk-local log gate through the similarity-transform epilogue.
    run_case(
        "L0-i",
        [64],
        1,
        64,
        torch.bfloat16,
        seed=9,
        use_gate=True,
        beta_sigmoid=True,
        allow_neg_eigval=True,
        expected_blocks=2,
    )

    # L0-j / L0-k: analytic degeneracies.  beta = 0 and k = 0 both leave L = 0, so the
    # inverse is the identity to the last bit - no tolerance involved.
    for name, kwargs in (("L0-j", {"beta_value": 0.0}), ("L0-k", {"key_value": 0.0})):
        inputs = make_inputs([64], 1, 64, torch.bfloat16, seed=10, **kwargs)
        got_A, _ = _call(1, 64, torch.bfloat16, inputs)
        # Row t of A holds e_t when L is zero: the 64 rows of the inverse, in order.
        want = torch.eye(CHUNK, dtype=torch.bfloat16).reshape(1, CHUNK, 1, CHUNK)
        if not torch.equal(got_A.cpu(), want):
            raise AssertionError(f"{name}: the inverse of I + 0 is not the identity")
        print(f"  OK {name}: A is the identity bitwise", flush=True)
        del inputs

    # L0-l: the cheapest race / empty-kernel probe - the same build six times, bitwise.
    inputs = make_inputs([128], 2, 64, torch.float16, seed=2)
    first = None
    for run in range(6):
        got_A, _ = _call(2, 64, torch.float16, inputs)
        if first is None:
            first = got_A.clone()
        elif not torch.equal(first, got_A):
            raise AssertionError(f"L0-l: run {run} differs from run 0 bitwise")
    print("  OK L0-l: six consecutive runs of one build agree bitwise", flush=True)


# The manifest's prefill / varlen rows that reach this kernel
# (linear_attention.yaml), with batch unrolled into a packed offset list and the logical
# block count DESIGN.md sec 5.5 plans for each.
L1_WORKLOADS = [
    ("deltanet-fwd-smoke", [128, 128], 4, 64, False, 24),
    ("prefill-2k", [2048, 2048], 4, 64, False, 264),
    ("prefill-8k", [8192, 8192], 4, 64, False, 1032),
    ("prefill-16k", [16384, 16384], 4, 64, False, 2056),
    # The form production actually uses for a dense row: the host hands the block solve its
    # *partition* table (DeltaNetDensePrefillFwdKernel._partition_metadata), so 32
    # sequences of 1024 tokens rather than 2 of 16384 - 32 more redundant blocks.
    ("prefill-16k-partitions", [1024] * 32, 4, 64, False, 2176),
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


def run_L1():
    """Every manifest prefill / varlen row this kernel serves, at its real shape."""
    print("L1: manifest prefill and varlen workloads", flush=True)
    for case, seq_lens, heads, dim, l2norm, blocks in L1_WORKLOADS:
        run_case(
            case,
            list(seq_lens),
            heads,
            dim,
            torch.bfloat16,
            seed=100 + len(seq_lens),
            l2norm=l2norm,
            expected_blocks=blocks,
        )


def _unit_mac(dim):
    """MAC of one (chunk, head) unit: DESIGN.md sec 5.1's closed form.

    ``16 * (16 + 32 + 48 + 64) * dim`` covers the lower ten Gram blocks, ``7 680`` the four
    diagonal sweeps and ``65 536`` the sixteen 16 x 16 block products of the six merges.
    """
    return 16 * (16 + 32 + 48 + 64) * dim + 7680 + 65536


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
        if case not in ("prefill-4k", "prefill-16k", "varlen-ragged",
                        "prefill-16k-partitions"):
            continue
        inputs = make_inputs(seq_lens, heads, dim, torch.bfloat16, seed=7, l2norm=l2norm)
        kernel, args, _A, _rn = _launch(heads, dim, torch.bfloat16, inputs)
        used, path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(
                f"{case}: the artifact asks for {used} B of UB, over the measured {UB_LIMIT} B"
            )
        us = _bench(kernel, args) * 1e6
        chunks = num_chunks_of(inputs)
        gmac = chunks * heads * _unit_mac(dim) / 1e9
        print(
            f"  {case}: blocks={chunks * heads} ({blocks} planned) {gmac:.3f} GMAC "
            f"wall={us:.0f} us ({gmac / us * 1e3:.3f} T MAC/s) "
            f"ub={used} B of {UB_LIMIT} ({100.0 * used / UB_LIMIT:.1f}%) "
            f"[{os.path.dirname(path)}]",
            flush=True,
        )


def _g_transfers(kernel):
    """How many GM readers the emitted kernel has for its ``g`` parameter.

    A NaN-filled ``g`` proves the *numbers* do not depend on ``g``; it cannot prove the
    block issues no transfer (a discarded read would look the same).  The generated source
    is the machine check: an ungated build must contain no ``asc_copy_gm2ub*`` whose source
    operand is ``g`` at all (the scaffold hands the chunk region a ``torch.empty``, so any
    such read is a read of uninitialised memory).
    """
    return len(re.findall(r"\(&\(g\[", kernel.get_kernel_source()))


def run_boundary():
    """Flag combinations, degenerate inputs, both offset widths and the refusals."""
    print("boundary: flag combinations, degenerate values, refusals", flush=True)
    # The hard gate at the level the numbers cannot see: the ungated build's emitted code
    # has no g transfer, the gated one has exactly the one it needs.
    for use_gate, want in ((False, 0), (True, 1)):
        kernel = _prefill_blocksolve_A_bthd_tl(
            128, 1, 2, 2, CHUNK, 64, "bfloat16", "int64", use_gate, False, False, False, 0
        )
        got = _g_transfers(kernel)
        if got != want:
            raise AssertionError(
                f"boundary: a use_gate={use_gate} build emits {got} transfers of g, "
                f"expected {want}"
            )
        print(
            f"  OK bnd-g-transfers-{int(use_gate)}: {got} GM read(s) of g "
            f"(use_gate={use_gate})",
            flush=True,
        )
    # fp16 without l2norm, three chunks of one sequence.
    run_case("bnd-fp16", [192], 2, 64, torch.float16, seed=31)
    # l2norm on the 128-wide key.
    run_case("bnd-128-l2", [128], 1, 128, torch.bfloat16, seed=32, l2norm=True)
    # An int32 offset vector (the dense region's host tensor may be either width).
    run_case(
        "bnd-int32-offsets",
        [100, 200],
        2,
        64,
        torch.bfloat16,
        seed=33,
        offsets_dtype=torch.int32,
    )
    # A gate that is identically zero: the similarity transform is the identity, so the
    # gated build must agree with the ungated one bit for bit.
    inputs_g = make_inputs([128], 2, 64, torch.bfloat16, seed=34, use_gate=True, gate_value=0.0)
    a_gate, _ = _call(2, 64, torch.bfloat16, inputs_g)
    inputs_u = make_inputs([128], 2, 64, torch.bfloat16, seed=34, use_gate=False)
    a_ungated, _ = _call(2, 64, torch.bfloat16, inputs_u)
    if not torch.equal(a_gate, a_ungated):
        raise AssertionError("a zero gate is not the identity transform")
    print("  OK bnd-zero-gate: g = 0 matches the ungated build bitwise", flush=True)
    # A three-head call with a head group of three.
    run_case("bnd-heads3", [128], 3, 64, torch.bfloat16, seed=35, key_head=1, l2norm=True)
    # One token in the whole call: nrows = 1, A is the single row [1, 0, ...].
    run_case("bnd-one-token", [1], 1, 64, torch.bfloat16, seed=36, expected_blocks=1)
    # 63 tokens: a short single chunk.
    run_case("bnd-63-tokens", [63], 1, 64, torch.bfloat16, seed=37, expected_blocks=1)
    # Sixteen sequences of four chunks each: the offsets path's per-sequence window
    # arithmetic at N = 16, with a 64-aligned grid and 16 redundant blocks in the bound.
    run_case(
        "bnd-many-sequences",
        [256] * 16,
        2,
        64,
        torch.bfloat16,
        seed=39,
        expected_blocks=160,
    )
    # Thirty-two sequences - the partition count the dense region actually hands this
    # kernel at prefill-16k, where `cu_seqlens` is the host's partition table rather than
    # the batch's sequence lengths.  Half the grid is redundant here, which is the case
    # `min(cid, total - 1)` exists for.
    run_case(
        "bnd-32-sequences",
        [64] * 32,
        2,
        64,
        torch.bfloat16,
        seed=42,
        expected_blocks=128,
    )
    # beta = 1 (the largest step the harness domain reaches).
    run_case("bnd-beta-one", [128], 2, 128, torch.bfloat16, seed=38, beta_value=1.0)

    # The scaffold's own call form: a torch dtype for the tensor dtypes instead of the
    # string ``str(k.dtype).split(".")[-1]``.  It must build the same numbers.
    inputs = make_inputs([128], 2, 64, torch.bfloat16, seed=40)
    a_str, _ = _call(2, 64, torch.bfloat16, inputs)
    a_typed, _ = _call(2, 64, torch.bfloat16, inputs, typed=True)
    if not torch.equal(a_str, a_typed):
        raise AssertionError("the torch-dtype call form builds other numbers")
    print("  OK bnd-scaffold-call: the torch-dtype build matches bitwise", flush=True)

    # Builds outside the contract must refuse rather than compute something else.
    for kwargs, label in (
        ({"chunk_size": 32}, "chunk32"),
        ({"dim_k": 96}, "dk96"),
        ({"dim_k": 32}, "dk32"),
        ({"dtype": "float32"}, "dtype-fp32"),
        ({"key_head": 3}, "head-not-a-multiple"),
        ({"uniform_seq_len": 100}, "uniform-not-a-divisor"),
        ({"total_tokens": 0}, "no-tokens"),
        ({"offsets_dtype": "float32"}, "offsets-fp32"),
    ):
        args = {
            "total_tokens": 128,
            "num_sequences": 1,
            "head": 2,
            "key_head": 2,
            "chunk_size": CHUNK,
            "dim_k": 64,
            "dtype": "bfloat16",
            "offsets_dtype": "int64",
        }
        args.update(kwargs)
        try:
            _prefill_blocksolve_A_bthd_tl(**args)
        except ValueError:
            print(f"  OK bnd-refuse-{label}: ValueError", flush=True)
        else:
            raise AssertionError(f"{label} must be refused")

    # The artifact's UB of every flag combination this suite exercised must stay under the
    # measured limit (DESIGN.md sec 4.5 sums 83 840 B at D = 128, 59 264 B at D = 64).
    for dim, l2norm, use_gate, label in (
        (128, True, False, "D=128-l2"),
        (128, False, False, "D=128"),
        (64, True, False, "D=64-l2"),
        (64, False, True, "D=64-gated"),
    ):
        inputs = make_inputs([128], 2, dim, torch.bfloat16, seed=41, l2norm=l2norm, use_gate=use_gate)
        kernel, _args, _A, _rn = _launch(2, dim, torch.bfloat16, inputs)
        used, _path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(f"{label}: {used} B of UB is over {UB_LIMIT} B")
        print(f"  OK ub-{label}: {used} B of {UB_LIMIT}", flush=True)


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
