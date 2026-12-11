# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Partition states and transitions of the ungated delta-rule prefill (Ascend 950PR).

The migrated function ``_build_partition_states_kernel`` of ``DeltaNetFwdOp`` (GPU source
``src/tileops/kernels/linear_attention/deltanet/prefill_prepare.py``).  For every
``(partition, head)`` it walks the partition's 64-token chunks, once from a zero state and
once from the identity, and stores

    W_c = A_c diag(beta_c) K_c,   U_c = A_c diag(beta_c) V_c
    H  <- H + K_c^T (U_c - W_c H)      (H_0 = 0)   -> ht[p, h]
    M  <- M - K_c^T (W_c M)            (M_0 = I)   -> mt[p, h]

so that the partition's end state from any starting state S is ``M S + H``.  ``K_c`` is
``k`` scaled by ``k_rnorm`` on the l2norm build; a partition with ``replay[p] == 0``
stores ``0`` and ``I`` (the source writes both unconditionally too).

NPU algorithm (DESIGN.md sec 3.3, family C3 = C2 + C10): one block per
``(partition, head, column tile)`` with ``BD = 64`` state columns, both chains fused into
one ``[H | M]`` buffer ``2*BD = 128`` lanes wide, the contraction index in the outer loop
with the output row block resident in per-lane registers (U: RBU rows, W/tz: RBW rows,
state update: ROWS rows), ``U`` landing straight in ``tz`` (never materialised) and ``W``
resident only as a row block.  State and intermediates stay fp32; only the store rounds
to the 16-bit activation dtype (DESIGN.md sec 0.5 O15: the source's eight per-chunk
16-bit materialisations are deliberately not reproduced, so the fp64 golden of the
mathematical contract - not the GPU output - is the reference).

Stage 4, third round (`examples/deltanet_fwd_opt_r3`): the `d == 64` build moves the four
products of a chunk to `T.gemm` with the two chains fused into one `2*BD = 128`-column
operand (see `_build_partition_states_cube`); the `d == 128` build keeps the SIMD body,
selected by `dim` in `_build_partition_states_kernel`.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH
(platform constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 _build_partition_states_kernel.py --level L0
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
# State columns per block: 2 * BD = 128 lanes (a full vector) for the fused [H | M].
BD = 64
THREADS = 128
# Output rows resident in registers per statement (DESIGN.md sec 1.6.3 / 5.2).
RBU = 32   # U stage
RBW = 16   # W stage and the tz statement that consumes its row block
ROWS = 32  # state update
L2NORM_EPS = 1e-6
# Vector cores observed on Ascend950PR_9579 (torch.npu.get_device_properties).
VECTOR_CORES = 56
# The partition width the host's _local_chunks floors at.
MIN_LOCAL_CHUNKS = 4

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
# The op's prefill tolerances (examples/TileOPs/tests/ops/test_deltanet_fwd.py).  The
# state bounds are the tighter of the two the harness applies to ht/mt.
_TOL = {torch.bfloat16: (1.6e-2, 1.6e-2), torch.float16: (1e-3, 1e-3)}


# ---------------------------------------------------------------------------
# Golden: fp64 reference of the mathematical contract (DESIGN.md sec 8.1)
# ---------------------------------------------------------------------------


def golden_partition_states(k, v, a, beta, k_rnorm, offsets, replay, l2norm):
    """FP64 reference of the source semantics, independent of the NPU structure.

    k, v: (1, T, heads, D); a: (1, T, heads, 64); beta: (1, T, heads); k_rnorm:
    (1, T or 1, heads) fp32; offsets: (P + 1,) int32; replay: (P,) int32.  Returns
    (ht, mt) in k's dtype.  The two chains are kept separate and the contraction is a
    plain matrix product: §1.6.1's O1-O4 rewrites are the kernel's structure, not the
    contract, so the reference must not share them.
    """
    partitions, heads, dim = int(replay.shape[0]), k.shape[2], k.shape[-1]
    k64 = k.detach().cpu().double()
    if l2norm:
        k64 = k64 * k_rnorm.detach().cpu().double().unsqueeze(-1)
    v64 = v.detach().cpu().double()
    a64 = a.detach().cpu().double()
    b64 = beta.detach().cpu().double()
    off = [int(x) for x in offsets.detach().cpu().tolist()]
    rep = [int(x) for x in replay.detach().cpu().tolist()]

    ht = torch.zeros(partitions, heads, dim, dim, dtype=torch.float64)
    mt = torch.zeros(partitions, heads, dim, dim, dtype=torch.float64)
    for p in range(partitions):
        for h in range(heads):
            state_h = torch.zeros(dim, dim, dtype=torch.float64)
            state_m = torch.eye(dim, dtype=torch.float64)
            for c in range(rep[p]):
                lo = off[p] + c * CHUNK
                key = k64[0, lo : lo + CHUNK, h]
                ab = a64[0, lo : lo + CHUNK, h] * b64[0, lo : lo + CHUNK, h].unsqueeze(0)
                w = ab @ key
                u = ab @ v64[0, lo : lo + CHUNK, h]
                state_h = state_h + key.transpose(0, 1) @ (u - w @ state_h)
                state_m = state_m - key.transpose(0, 1) @ (w @ state_m)
            ht[p, h] = state_h
            mt[p, h] = state_m
    return ht.to(k.dtype), mt.to(k.dtype)


# The name the design document uses for the reference (DESIGN.md sec 8.1).
golden_partition_states_fp64 = golden_partition_states


# ---------------------------------------------------------------------------
# Kernel (DESIGN.md sec 3.3)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=32)
def _build_partition_states_simd(heads, dim, dtype, l2norm, num_stages):
    """Build the partition-states program for one (shape, dtype, flag) combination.

    Same five positional parameters and same 9-tensor call as the scaffold's
    ``deltanet_partition_states``: ``kernel(k, v, a, b, k_rnorm, offsets, replay, ht, mt)``
    with ``ht``/``mt`` allocated by the caller (``out_idx=[]``, like the source).
    ``num_stages`` is a build identity only: a block moves 40 KiB per chunk against
    2.9 MMAC (70 MAC/byte), so prefetch overlap measured 0.27% (DESIGN.md sec 0.5 O3).
    """
    if dim not in (64, 128):
        raise ValueError(f"partition states require dim in (64, 128), got {dim}")
    if heads < 1:
        raise ValueError(f"heads must be positive, got {heads}")

    num_partitions = T.dynamic("num_partitions")
    num_tokens = T.dynamic("num_tokens")
    tokens_per_chunk = CHUNK
    d = dim
    column_tiles = d // BD                # D = 64 -> 1 tile, D = 128 -> 2 tiles
    fused = 2 * BD                        # [H | M] width, one element per lane
    rnorm_tokens = num_tokens if l2norm else 1

    @T.prim_func
    def partition_states_kernel(
        k: T.Tensor((1, num_tokens, heads, d), dtype),
        v: T.Tensor((1, num_tokens, heads, d), dtype),
        a: T.Tensor((1, num_tokens, heads, tokens_per_chunk), dtype),
        b: T.Tensor((1, num_tokens, heads), dtype),
        k_rnorm: T.Tensor((1, rnorm_tokens, heads), "float32"),
        offsets: T.Tensor([num_partitions + 1], "int32"),
        replay: T.Tensor([num_partitions], "int32"),
        ht: T.Tensor((num_partitions, heads, d, d), dtype),
        mt: T.Tensor((num_partitions, heads, d, d), dtype),
    ):
        with T.Kernel(num_partitions * heads * column_tiles) as bx:
            col = (bx % column_tiles) * BD
            bh = (bx // column_tiles) % heads
            bp = bx // (column_tiles * heads)

            # State column tile, resident in UB for the whole partition.
            hm = T.alloc_shared((d, fused), "float32")          # [H | M]
            # Per-chunk [t | z]; U lands in the first half, the second half starts at 0.
            tz = T.alloc_shared((tokens_per_chunk, fused), "float32")
            wb = T.alloc_shared((RBW, d), "float32")            # W row block
            kf = T.alloc_shared((tokens_per_chunk, d), "float32")   # K (l2norm applied)
            ab = T.alloc_shared((tokens_per_chunk, tokens_per_chunk), "float32")
            # 16-bit staging: T.copy does not convert dtypes, so inputs and outputs pass
            # through buffers of their own dtype (DESIGN.md sec 0.5 O7).
            k16 = T.alloc_shared((tokens_per_chunk, d), dtype)
            v16 = T.alloc_shared((tokens_per_chunk, d), dtype)
            a16 = T.alloc_shared((tokens_per_chunk, tokens_per_chunk), dtype)
            out16 = T.alloc_shared((d, BD), dtype)
            bu = T.alloc_shared((tokens_per_chunk, 1), dtype)
            ku = T.alloc_shared((tokens_per_chunk, 1), "float32")
            start = T.alloc_local((1,), "int32")
            chunks = T.alloc_local((1,), "int32")

            start[0] = offsets[bp]
            chunks[0] = replay[bp]

            # H = 0, M = I.  On a replay[p] == 0 partition these values are the output.
            with T.SimtVF(threads=THREADS):
                for i, j in T.Parallel(d, fused):
                    hm[i, j] = T.float32(0)
                for jj in T.Parallel(BD):
                    hm[col + jj, BD + jj] = T.float32(1)

            for cs in T.serial(chunks[0]):  # runtime trip count from replay[bp]
                left = start[0] + cs * tokens_per_chunk
                T.copy(k[0, left : left + tokens_per_chunk, bh, 0:d], k16)
                T.copy(v[0, left : left + tokens_per_chunk, bh, 0:d], v16)
                T.copy(a[0, left : left + tokens_per_chunk, bh, 0:tokens_per_chunk], a16)
                T.copy(b[0, left : left + tokens_per_chunk, bh : bh + 1], bu)
                if l2norm:
                    T.copy(k_rnorm[0, left : left + tokens_per_chunk, bh : bh + 1], ku)

                with T.SimtVF(threads=THREADS):
                    accu = T.alloc_fragment((RBU, BD), "float32")
                    accw = T.alloc_fragment((RBW, d), "float32")
                    accp = T.alloc_fragment((RBW, fused), "float32")
                    accs = T.alloc_fragment((ROWS, fused), "float32")

                    # kf = K * kappa (kappa is a per-row scalar), ab = A diag(beta) - the
                    # step size scales A's columns, so beta is indexed by the column.
                    if l2norm:
                        for j, dd in T.Parallel(tokens_per_chunk, d):
                            kf[j, dd] = T.cast(k16[j, dd], "float32") * ku[j, 0]
                    else:
                        for j, dd in T.Parallel(tokens_per_chunk, d):
                            kf[j, dd] = T.cast(k16[j, dd], "float32")
                    for i, j in T.Parallel(tokens_per_chunk, tokens_per_chunk):
                        ab[i, j] = T.cast(a16[i, j], "float32") * T.cast(bu[j, 0], "float32")

                    # tz = [U | 0]: U = Ab V over this column tile, never materialised.
                    for i0 in T.serial(tokens_per_chunk // RBU):
                        for r, nn in T.Parallel(RBU, BD):
                            accu[r, nn] = T.float32(0)
                        for j in T.serial(tokens_per_chunk):
                            for r, nn in T.Parallel(RBU, BD):
                                accu[r, nn] = accu[r, nn] + ab[i0 * RBU + r, j] * T.cast(
                                    v16[j, col + nn], "float32"
                                )
                        for r, nn in T.Parallel(RBU, BD):
                            tz[i0 * RBU + r, nn] = accu[r, nn]
                            tz[i0 * RBU + r, BD + nn] = T.float32(0)

                    # W row block, consumed immediately by [t | z] += -(W @ [H | M]).
                    # The two stages share the row block: W is only resident RBW rows.
                    for i0 in T.serial(tokens_per_chunk // RBW):
                        for r, dd in T.Parallel(RBW, d):
                            accw[r, dd] = T.float32(0)
                        for j in T.serial(tokens_per_chunk):
                            for r, dd in T.Parallel(RBW, d):
                                accw[r, dd] = accw[r, dd] + ab[i0 * RBW + r, j] * kf[j, dd]
                        for r, dd in T.Parallel(RBW, d):
                            wb[r, dd] = accw[r, dd]
                        for r, nn in T.Parallel(RBW, fused):
                            accp[r, nn] = T.float32(0)
                        for dd in T.serial(d):
                            for r, nn in T.Parallel(RBW, fused):
                                accp[r, nn] = accp[r, nn] - wb[r, dd] * hm[dd, nn]
                        for r, nn in T.Parallel(RBW, fused):
                            tz[i0 * RBW + r, nn] = tz[i0 * RBW + r, nn] + accp[r, nn]

                    # [H | M] += K^T [t | z], output row block resident.
                    for d0 in T.serial(d // ROWS):
                        for r, nn in T.Parallel(ROWS, fused):
                            accs[r, nn] = T.float32(0)
                        for c in T.serial(tokens_per_chunk):
                            for r, nn in T.Parallel(ROWS, fused):
                                accs[r, nn] = accs[r, nn] + kf[c, d0 * ROWS + r] * tz[c, nn]
                        for r, nn in T.Parallel(ROWS, fused):
                            hm[d0 * ROWS + r, nn] = hm[d0 * ROWS + r, nn] + accs[r, nn]

            # One 16-bit rounding per output element, through a buffer of the same dtype.
            with T.SimtVF(threads=THREADS):
                for i, jj in T.Parallel(d, BD):
                    out16[i, jj] = T.cast(hm[i, jj], dtype)
            T.copy(out16, ht[bp, bh, 0:d, col : col + BD])
            with T.SimtVF(threads=THREADS):
                for i, jj in T.Parallel(d, BD):
                    out16[i, jj] = T.cast(hm[i, BD + jj], dtype)
            T.copy(out16, mt[bp, bh, 0:d, col : col + BD])

    return tilelang.compile(partition_states_kernel, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=32)
def _build_partition_states_cube(heads, dim, dtype, l2norm, num_stages):
    """Cube form of the partition-states program for ``dim == 64``.

    Round 3 structural change, same idiom as `_build_prefill_fwd_cube`: the four products
    of a chunk move from ``T.SimtVF`` vector matrix products (20.7 GMAC/s/vector-core) to
    ``T.gemm`` (the round-2 probe measured this operator's chunk step at 270.6
    GMAC/s/cube-core).

        H <- H + K~^T (U - W H),  M <- M - K~^T (W M),  W = A diag(beta) K~,
        U = A diag(beta) V

    Both chains run in one ``[H | M]`` operand of ``2*BD = 128`` columns: the two
    ``W [H|M]`` and ``K~^T [t|z]`` products become one gemm each, so a chunk is four
    gemms (A K~, A V, W [H|M], K~^T [t|z]) instead of six.

    ``beta`` is folded into the rows of ``K``/``V`` (``A diag(beta) X == A (diag(beta) X)``)
    so every per-token scalar stays a row scalar of a tile this AIV owns.
    """
    if dim != 64:
        raise ValueError(f"the Cube build exists only for dim == 64, got {dim}")

    num_partitions = T.dynamic("num_partitions")
    num_tokens = T.dynamic("num_tokens")
    tokens_per_chunk = CHUNK
    d = dim
    BD = 64
    column_tiles = d // BD                # 1 for d == 64
    fused = 2 * BD                        # [H | M]
    rnorm_tokens = num_tokens if l2norm else 1
    HT = CHUNK // 2                       # token rows of this AIV
    HK = d // 2                           # key rows of this AIV

    @T.prim_func
    def partition_states_cube(
        k: T.Tensor((1, num_tokens, heads, d), dtype),
        v: T.Tensor((1, num_tokens, heads, d), dtype),
        a: T.Tensor((1, num_tokens, heads, tokens_per_chunk), dtype),
        b: T.Tensor((1, num_tokens, heads), dtype),
        k_rnorm: T.Tensor((1, rnorm_tokens, heads), "float32"),
        offsets: T.Tensor([num_partitions + 1], "int32"),
        replay: T.Tensor([num_partitions], "int32"),
        ht: T.Tensor((num_partitions, heads, d, d), dtype),
        mt: T.Tensor((num_partitions, heads, d, d), dtype),
    ):
        with T.Kernel(num_partitions * heads * column_tiles) as bx:
            col = (bx % column_tiles) * BD
            bh = (bx // column_tiles) % heads
            bp = bx // (column_tiles * heads)

            # ---- L1 operands ----------------------------------------------
            k1 = T.alloc_l1((CHUNK, d), dtype)          # diag(beta) diag(k_rnorm) K
            v1 = T.alloc_l1((CHUNK, BD), dtype)         # diag(beta) V
            kt1 = T.alloc_l1((d, CHUNK), dtype)         # (diag(k_rnorm) K)^T
            a1 = T.alloc_l1((CHUNK, CHUNK), dtype)
            # r8 / S1-B: the [H | M] fusion is split into two independent 64-wide chains
            # (H half, M half) that are issued interleaved, so the AIV epilogue of one
            # half overlaps the Cube unit of the other.  Byte-neutral.
            s1a = T.alloc_l1((d, BD), dtype)            # H, rounded once per chunk
            s1b = T.alloc_l1((d, BD), dtype)            # M
            w1 = T.alloc_l1((CHUNK, d), dtype)          # W, rounded once
            r1a = T.alloc_l1((CHUNK, BD), dtype)        # t = U - W H
            r1b = T.alloc_l1((CHUNK, BD), dtype)        # z = -W M
            # ---- L0 ---------------------------------------------------------
            aa = T.alloc_l0a((CHUNK, CHUNK), dtype)
            wa = T.alloc_l0a((CHUNK, d), dtype)
            kta = T.alloc_l0a((d, CHUNK), dtype)
            kb = T.alloc_l0b((CHUNK, d), dtype)
            va = T.alloc_l0b((CHUNK, BD), dtype)
            sa0 = T.alloc_l0b((d, BD), dtype)
            sa1 = T.alloc_l0b((d, BD), dtype)
            rb0 = T.alloc_l0b((CHUNK, BD), dtype)
            rb1 = T.alloc_l0b((CHUNK, BD), dtype)
            w_c = T.alloc_l0c((CHUNK, d), "float32")
            u_c = T.alloc_l0c((CHUNK, BD), "float32")
            t_c0 = T.alloc_l0c((CHUNK, BD), "float32")
            t_c1 = T.alloc_l0c((CHUNK, BD), "float32")
            s_c0 = T.alloc_l0c((d, BD), "float32")
            s_c1 = T.alloc_l0c((d, BD), "float32")
            # ---- UB, per-AIV halves ----------------------------------------
            kac = T.alloc_shared((CHUNK, HK), dtype)
            ktc = T.alloc_shared((HK, CHUNK), dtype)
            kr = T.alloc_shared((HT, d), dtype)
            vr = T.alloc_shared((HT, BD), dtype)
            ar = T.alloc_shared((HT, CHUNK), dtype)
            kuf = T.alloc_shared((CHUNK, 1), "float32")
            bu = T.alloc_shared((HT, 1), dtype)
            st32a = T.alloc_shared((HK, BD), "float32")     # H, this AIV's key rows
            st32b = T.alloc_shared((HK, BD), "float32")     # M
            s16a = T.alloc_shared((HK, BD), dtype)
            s16b = T.alloc_shared((HK, BD), dtype)
            ds32a = T.alloc_shared((HK, BD), "float32")
            ds32b = T.alloc_shared((HK, BD), "float32")
            w32 = T.alloc_shared((HT, d), "float32")
            w16 = T.alloc_shared((HT, d), dtype)
            u32 = T.alloc_shared((HT, BD), "float32")
            t32a = T.alloc_shared((HT, BD), "float32")
            t32b = T.alloc_shared((HT, BD), "float32")
            r16a = T.alloc_shared((HT, BD), dtype)
            r16b = T.alloc_shared((HT, BD), dtype)
            out16 = T.alloc_shared((HK, BD), dtype)
            sh = T.alloc_shared((2,), "int32")
            chunks = T.alloc_local((1,), "int32")
            start = T.alloc_local((1,), "int32")

            sh[0] = T.call_extern("int32", "asc_get_sub_block_id")
            sh[1] = sh[0] * HK
            start[0] = offsets[bp]
            chunks[0] = replay[bp]

            # H = 0, M = I (a replay == 0 partition stores exactly these)
            with T.SimtVF(threads=THREADS):
                for i, j in T.Parallel(HK, BD):
                    st32a[i, j] = T.float32(0)
                for i, j in T.Parallel(HK, BD):
                    # M[r, r] = 1 for this AIV's key rows (column_tiles == 1, col == 0)
                    st32b[i, j] = T.if_then_else(
                        j == sh[1] + i, T.float32(1), T.float32(0)
                    )

            for cs in T.serial(chunks[0]):
                left = start[0] + cs * tokens_per_chunk
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, BD):
                        s16a[i, j] = T.cast(st32a[i, j], dtype)
                    for i, j in T.Parallel(HK, BD):
                        s16b[i, j] = T.cast(st32b[i, j], dtype)
                T.dual_copy(s16a, s1a)
                T.dual_copy(s16b, s1b)

                # ---- loads ----
                if l2norm:
                    T.copy(
                        k_rnorm[0, left : left + tokens_per_chunk, bh : bh + 1],
                        kuf,
                    )
                T.copy(k[0, left : left + tokens_per_chunk, bh, sh[1] : sh[1] + HK], kac)
                with T.SimtVF(threads=THREADS):
                    if l2norm:
                        for i, j in T.Parallel(CHUNK, HK):
                            kac[i, j] = T.cast(
                                T.cast(kac[i, j], "float32") * kuf[i, 0], dtype
                            )
                    for i, j in T.Parallel(HK, CHUNK):
                        ktc[i, j] = kac[j, i]
                T.dual_copy(ktc, kt1)
                T.copy(
                    k[0, left + sh[1] : left + sh[1] + HT, bh, 0:d], kr
                )
                T.copy(
                    v[0, left + sh[1] : left + sh[1] + HT, bh, col : col + BD], vr
                )
                T.copy(
                    a[0, left + sh[1] : left + sh[1] + HT, bh, 0:CHUNK], ar
                )
                T.copy(b[0, left + sh[1] : left + sh[1] + HT, bh : bh + 1], bu)
                # ---- VF: fold beta (a column scale of A) into K/V's rows ----
                with T.SimtVF(threads=THREADS):
                    if l2norm:
                        for i, j in T.Parallel(HT, d):
                            kr[i, j] = T.cast(
                                T.cast(kr[i, j], "float32")
                                * kuf[sh[1] + i, 0]
                                * T.cast(bu[i, 0], "float32"),
                                dtype,
                            )
                    else:
                        for i, j in T.Parallel(HT, d):
                            kr[i, j] = T.cast(
                                T.cast(kr[i, j], "float32")
                                * T.cast(bu[i, 0], "float32"),
                                dtype,
                            )
                    for i, j in T.Parallel(HT, BD):
                        vr[i, j] = T.cast(
                            T.cast(vr[i, j], "float32") * T.cast(bu[i, 0], "float32"),
                            dtype,
                        )
                T.dual_copy(kr, k1)
                T.dual_copy(vr, v1)
                T.dual_copy(ar, a1)

                # ---- the four products ------------------------------------
                T.copy(a1, aa)
                T.copy(k1, kb)
                T.copy(v1, va)
                T.copy(kt1, kta)
                T.copy(s1a, sa0)
                T.copy(s1b, sa1)
                T.gemm(aa, kb, w_c, clear_accum=True)      # W = A K~'      (shared)
                T.gemm(aa, va, u_c, clear_accum=True)      # U = A V'       (shared)
                T.dual_copy(w_c, w32)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HT, d):
                        w16[i, j] = T.cast(w32[i, j], dtype)
                T.dual_copy(w16, w1)
                T.copy(w1, wa)
                T.gemm(wa, sa0, t_c0, clear_accum=True)    # W H            (C0)
                T.gemm(wa, sa1, t_c1, clear_accum=True)    # W M            (C1)
                T.dual_copy(u_c, u32)
                T.dual_copy(t_c0, t32a)
                T.dual_copy(t_c1, t32b)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HT, BD):
                        r16a[i, j] = T.cast(u32[i, j] - t32a[i, j], dtype)
                    for i, j in T.Parallel(HT, BD):
                        r16b[i, j] = T.cast(T.float32(0) - t32b[i, j], dtype)
                T.dual_copy(r16a, r1a)
                T.dual_copy(r16b, r1b)
                T.copy(r1a, rb0)
                T.copy(r1b, rb1)
                T.gemm(kta, rb0, s_c0, clear_accum=True)   # K~^T t         (C0)
                T.gemm(kta, rb1, s_c1, clear_accum=True)   # K~^T z         (C1)
                T.dual_copy(s_c0, ds32a)
                T.dual_copy(s_c1, ds32b)
                with T.SimtVF(threads=THREADS):
                    for i, j in T.Parallel(HK, BD):
                        st32a[i, j] = st32a[i, j] + ds32a[i, j]
                    for i, j in T.Parallel(HK, BD):
                        st32b[i, j] = st32b[i, j] + ds32b[i, j]

            # ---- store H and M (one 16-bit rounding each) ----
            with T.SimtVF(threads=THREADS):
                for i, j in T.Parallel(HK, BD):
                    out16[i, j] = T.cast(st32a[i, j], dtype)
            T.dual_copy(out16, ht[bp, bh, 0:d, col : col + BD])
            with T.SimtVF(threads=THREADS):
                for i, j in T.Parallel(HK, BD):
                    out16[i, j] = T.cast(st32b[i, j], dtype)
            T.dual_copy(out16, mt[bp, bh, 0:d, col : col + BD])

    return tilelang.compile(partition_states_cube, target="ascend", out_idx=[])


def _build_partition_states_kernel(heads, dim, dtype, l2norm, num_stages):
    """Dispatch: the Cube path for the 64-wide state, the Stage 3 SIMD path above it."""
    if dim == 64:
        return _build_partition_states_cube(heads, dim, dtype, l2norm, num_stages)
    return _build_partition_states_simd(heads, dim, dtype, l2norm, num_stages)



# ---------------------------------------------------------------------------
# Host helpers: the production partition metadata and block-solve inputs
# ---------------------------------------------------------------------------


def _local_chunks(num_tokens_total, heads, core_count=VECTOR_CORES):
    """Chunks per partition, as ``DeltaNetDensePrefillFwdKernel._local_chunks``.

    The GPU divided by its SM count; on ascend the vector-core count plays that role.
    ``num_chunks`` there is the total chunk count of the packed call.
    """
    num_chunks = -(-num_tokens_total // CHUNK)
    local = 2 ** round(math.log2(math.sqrt(heads * num_chunks / core_count) * 3))
    if heads >= 64 and num_chunks >= 512:
        local = max(local, 256)
    return max(local, MIN_LOCAL_CHUNKS)


def _partition_metadata(seq_lens, heads):
    """Partition offsets and replay counts, as ``_partition_metadata`` builds them.

    Every sequence is cut into ``local_chunks * 64`` token partitions; the last
    partition of a sequence is its final one and replays no chunk (its state is the
    sequence's start state, which the scan pass fills in).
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


def _blocksolve_a(k, beta, k_rnorm, identity=False):
    """The per-chunk triangular inverse the producer hands this kernel.

    ``A = (I + strict_tril(diag(beta) K K^T))^-1`` per 64-token chunk, generated in fp64
    and rounded to the activation dtype once (a caller's fp16 inverse would not be the
    same matrix).  ``K`` is the l2-normalized key where k_rnorm is given.
    """
    _, total, heads, dim = k.shape
    chunks = total // CHUNK
    # The tensor spans every token: the rows of a sequence's short tail chunk are not a
    # chunk the solve produces and no partition replays them, so they stay zero.
    out = torch.zeros(1, total, heads, CHUNK, dtype=k.dtype)
    if identity:
        eye = torch.eye(CHUNK, dtype=k.dtype)
        out[:, : chunks * CHUNK] = eye.reshape(1, 1, CHUNK, CHUNK).expand(
            1, chunks, heads, CHUNK, CHUNK
        ).reshape(1, chunks * CHUNK, heads, CHUNK)
        return out.contiguous()
    key = k.double()
    if k_rnorm is not None:
        key = key * k_rnorm.double().unsqueeze(-1)
    step = beta.double()
    key_b = key[0, : chunks * CHUNK].reshape(chunks, CHUNK, heads, dim).permute(0, 2, 1, 3)
    step_b = step[0, : chunks * CHUNK].reshape(chunks, CHUNK, heads).permute(0, 2, 1)
    gram = key_b @ key_b.transpose(-1, -2)                  # (chunks, heads, C, C)
    gram = gram * step_b.unsqueeze(-1)                      # row i scaled by beta_i
    lower = torch.eye(CHUNK, dtype=torch.float64) + torch.tril(gram, diagonal=-1)
    inv = torch.linalg.inv(lower)
    out[:, : chunks * CHUNK] = inv.permute(0, 2, 1, 3).reshape(
        1, chunks * CHUNK, heads, CHUNK
    ).to(k.dtype)
    return out.contiguous()


def make_inputs(
    seq_lens,
    heads,
    dim,
    dtype,
    *,
    seed=0,
    l2norm=False,
    a_identity=False,
    beta_value=None,
    k_rnorm_fill=None,
    meta=None,
):
    """One call's host inputs, matching the harness magnitudes (randn * 0.1, rand * 0.5)."""
    torch.manual_seed(seed)
    total = sum(seq_lens)
    shape = (1, total, heads, dim)
    k = (torch.randn(shape, dtype=torch.float32) * 0.1).to(dtype)
    v = (torch.randn(shape, dtype=torch.float32) * 0.1).to(dtype)
    if beta_value is None:
        beta = (torch.rand(shape[:3], dtype=torch.float32) * 0.5).to(dtype)
    else:
        beta = torch.full(shape[:3], float(beta_value), dtype=torch.float32).to(dtype)
    if l2norm:
        k64 = k.double()
        # (1, total, heads): the reciprocal norm of each token's key vector.
        k_rnorm = (
            1.0 / torch.sqrt((k64 * k64).sum(-1, keepdim=True) + L2NORM_EPS)
        ).float().squeeze(-1)
    else:
        # The l2norm build reads per-token norms; the other build is handed one slot
        # that nothing reads (the source declares it one token wide too).
        fill = 0.0 if k_rnorm_fill is None else float(k_rnorm_fill)
        k_rnorm = torch.full((1, 1, heads), fill, dtype=torch.float32)
    a = _blocksolve_a(k, beta, k_rnorm if l2norm else None, identity=a_identity)
    offsets, replay = meta if meta is not None else _partition_metadata(seq_lens, heads)
    return {
        "k": k,
        "v": v,
        "a": a,
        "beta": beta,
        "k_rnorm": k_rnorm,
        "offsets": offsets,
        "replay": replay,
    }


def _device():
    return "npu"


def _call(heads, dim, dtype, inputs, *, l2norm, num_stages=3, unread_fill=None):
    """Build the program, run it on the device, and return the caller-owned outputs.

    ``ht``/``mt`` start as zeros so a partition the kernel forgets to store shows up as a
    mismatch (``mt`` must be ``I`` even for ``replay == 0``).
    """
    kernel = _build_partition_states_kernel(
        heads, dim, _TORCH_TO_TL[dtype], l2norm, num_stages
    )
    dev = _device()
    partitions = len(inputs["replay"])
    ht = torch.zeros(partitions, heads, dim, dim, dtype=dtype, device=dev)
    mt = torch.zeros_like(ht)
    rnorm = inputs["k_rnorm"]
    if unread_fill is not None and not l2norm:
        rnorm = torch.full((1, 1, heads), float(unread_fill), dtype=torch.float32)
    kernel(
        inputs["k"].to(dev),
        inputs["v"].to(dev),
        inputs["a"].to(dev),
        inputs["beta"].to(dev),
        rnorm.to(dev),
        torch.tensor(inputs["offsets"], dtype=torch.int32, device=dev),
        torch.tensor(inputs["replay"], dtype=torch.int32, device=dev),
        ht,
        mt,
    )
    torch.npu.synchronize()
    return ht, mt


def _check(name, got, want, dtype):
    """Compare against the fp64 golden at the prefill tolerance.

    The bound is ``atol + rtol * |ref|`` from the op's prefill verification, widened to
    one rounding unit of the store dtype where that is larger.  The literal bound is
    *tighter* than one bfloat16 step for |x| < 0.95, so an element whose fp32 value sits
    on a rounding boundary can differ by exactly one store step; both counts are printed
    so a boundary straddle is not read as an accuracy loss.
    """
    atol, rtol = _TOL[dtype]
    got32 = got.float()
    want32 = want.float()
    diff = (got32 - want32).abs()
    literal = atol + rtol * want32.abs()
    step = want32.abs().clamp_min(torch.finfo(want.dtype).tiny) * torch.finfo(want.dtype).eps
    bad = int((diff > torch.maximum(literal, step)).sum())
    strict_bad = int((diff > literal).sum())
    if bad:
        index = int(diff.argmax())
        raise AssertionError(
            f"{name}: {bad}/{diff.numel()} elements exceed {atol}/{rtol} "
            f"(max_abs_diff={diff.max().item():.6e} at flat index {index}, "
            f"ref={want32.flatten()[index].item():.6e})"
        )
    return diff.max().item(), (diff / step).max().item(), strict_bad


def run_case(
    name,
    seq_lens,
    heads,
    dim,
    dtype=torch.bfloat16,
    *,
    l2norm=False,
    seed=0,
    a_identity=False,
    beta_value=None,
    num_stages=3,
    meta=None,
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
        a_identity=a_identity,
        beta_value=beta_value,
        meta=meta,
    )
    ht, mt = _call(heads, dim, dtype, inputs, l2norm=l2norm, num_stages=num_stages)
    ref_h, ref_m = golden_partition_states(
        inputs["k"],
        inputs["v"],
        inputs["a"],
        inputs["beta"],
        inputs["k_rnorm"],
        torch.tensor(inputs["offsets"], dtype=torch.int32),
        torch.tensor(inputs["replay"], dtype=torch.int32),
        l2norm,
    )
    h_max, h_ulp, h_strict = _check(name, ht.cpu(), ref_h, dtype)
    m_max, m_ulp, m_strict = _check(f"{name}.mt", mt.cpu(), ref_m, dtype)
    blocks = len(inputs["replay"]) * heads * (dim // BD)
    meta = ""
    if expected is not None:
        partitions = len(inputs["replay"])
        nonfinal = sum(1 for r in inputs["replay"] if r)
        meta = (
            f" P={partitions} nonfinal={nonfinal}"
            f" ({'matches' if (partitions, nonfinal) == expected else 'DIFFERS from'} "
            f"design {expected[0]}/{expected[1]})"
        )
    print(
        f"  OK {name}: H={heads} D={dim} {str(dtype)[6:]} l2norm={l2norm} "
        f"tokens={sum(seq_lens)} blocks={blocks}{meta} | "
        f"ht max_abs={h_max:.3e} max_store_ulp={h_ulp:.2f} literal_viol={h_strict} | "
        f"mt max_abs={m_max:.3e} max_store_ulp={m_ulp:.2f} literal_viol={m_strict}",
        flush=True,
    )
    return max(h_max, m_max)


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def run_L0():
    """DESIGN.md sec 8.3: both widths, both dtypes, both builds, degenerate inputs.

    The replay/offset lists are given explicitly so each case hits the branch the plan
    names (a single chunk, a recurrence, a ``replay == 0`` partition).
    """
    print("L0: partition-states threshold cases (DESIGN.md sec 8.3)", flush=True)
    run_case("L0-a", [64], 1, 64, torch.bfloat16, seed=1, meta=([0, 64], [1]))
    # P=2 with a zero-replay final partition: it must still store 0 and I.
    run_case("L0-b", [192], 1, 64, torch.bfloat16, seed=2, meta=([0, 128, 192], [2, 0]))
    run_case("L0-c", [192], 2, 64, torch.float16, l2norm=True, seed=3, meta=([0, 192], [3]))
    run_case("L0-d", [128], 1, 128, torch.bfloat16, seed=4, meta=([0, 128], [2]))
    run_case("L0-e", [64], 1, 128, torch.float16, l2norm=True, seed=5, meta=([0, 64], [1]))
    # Multi partition x multi head: bp, bh and bcol are all non-zero.
    run_case("L0-f", [192], 2, 64, torch.bfloat16, seed=6, meta=([0, 64, 192], [1, 2]))
    # a = I: Ab = diag(beta), so W = diag(beta) K and U = diag(beta) V (analytically known).
    run_case("L0-g", [64], 1, 64, torch.bfloat16, seed=7, meta=([0, 64], [1]), a_identity=True)
    # beta = 0: W = U = 0, so H = 0 and M = I even with a chunk replayed.
    run_case("L0-h", [64], 1, 64, torch.bfloat16, seed=8, meta=([0, 64], [1]), beta_value=0.0)


# The manifest's partition workloads (linear_attention.yaml) with the partition count and
# non-final count DESIGN.md sec 5.5 derives from the host's own arithmetic.
L1_WORKLOADS = [
    ("prefill-2k", (2048, 2048), 4, 64, False, (8, 6)),
    ("prefill-8k", (8192, 8192), 4, 64, False, (16, 14)),
    ("prefill-16k", (16384, 16384), 4, 64, False, (32, 30)),
    ("prefill-4k", (4096,), 16, 128, False, (4, 3)),
    ("prefill-12k-continued", (12288, 12288), 4, 64, False, (24, 22)),
    ("varlen-4x1k", (1024, 1024, 1024, 1024), 4, 64, False, (8, 4)),
    ("varlen-ragged", (1, 63, 1000, 3032), 16, 128, False, (6, 2)),
    ("prefill-3000", (3000, 3000), 4, 64, False, (12, 10)),
    ("prefill-l2norm-4k", (4096,), 16, 128, True, (4, 3)),
    ("prefill-l2norm-ragged", (1, 59, 937, 2003), 6, 64, True, (8, 4)),
]


def run_L1():
    """Every manifest workload whose longest sequence reaches the partition pass."""
    print("L1: manifest partition workloads", flush=True)
    for case, seq_lens, heads, dim, l2norm, expected in L1_WORKLOADS:
        run_case(
            case,
            list(seq_lens),
            heads,
            dim,
            torch.bfloat16,
            seed=100 + len(seq_lens),
            l2norm=l2norm,
            expected=expected,
        )


def _unit_mac(dim):
    """MAC of one (partition, head) chunk: DESIGN.md sec 5.1's closed form.

    C*BD*C (U) + C*D*C (W) + 2*C*BD*D (tz: W@[H|M]) + 2*D*BD*C (state update), per
    column tile, times the D/BD tiles that recompute W and U between them.
    """
    per_tile = (CHUNK * BD * CHUNK) + (CHUNK * dim * CHUNK) + 2 * CHUNK * BD * dim
    per_tile += 2 * dim * BD * CHUNK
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
    """Wall-clock timing of the larger workloads.

    The Stage 4 measurement owns the msprof Task Duration; this is the same shape's smoke
    number against DESIGN.md sec 1.6.0's estimate (2.0-4.6 ms at prefill-16k).
    """
    print("L2: wall-clock timing (us), not the Stage 4 measurement", flush=True)
    for case, seq_lens, heads, dim, l2norm, _expected in L1_WORKLOADS:
        if case in ("varlen-4x1k", "prefill-l2norm-ragged", "prefill-3000", "prefill-8k"):
            continue
        inputs = make_inputs(
            seq_lens, heads, dim, torch.bfloat16, seed=7, l2norm=l2norm
        )
        kernel = _build_partition_states_kernel(heads, dim, _TORCH_TO_TL[torch.bfloat16], l2norm, 3)
        dev = _device()
        partitions = len(inputs["replay"])
        ht = torch.zeros(partitions, heads, dim, dim, dtype=torch.bfloat16, device=dev)
        mt = torch.zeros_like(ht)
        args = (
            inputs["k"].to(dev),
            inputs["v"].to(dev),
            inputs["a"].to(dev),
            inputs["beta"].to(dev),
            inputs["k_rnorm"].to(dev),
            torch.tensor(inputs["offsets"], dtype=torch.int32, device=dev),
            torch.tensor(inputs["replay"], dtype=torch.int32, device=dev),
            ht,
            mt,
        )
        us = _bench(lambda: kernel(*args)) * 1e6
        gmac = sum(inputs["replay"]) * heads * _unit_mac(dim) / 1e9
        print(
            f"  {case}: blocks={partitions * heads * (dim // BD)} {gmac:.2f} GMAC "
            f"wall={us:.0f} us ({gmac / us * 1e3:.3f} T MAC/s, launch included)",
            flush=True,
        )



def run_boundary():
    """Flag combinations, degenerate values and builds outside the contract."""
    print("boundary: flag combinations, degenerate values, refusals", flush=True)
    run_case("bnd-64-fp16-nol2", [192], 2, 64, torch.float16, seed=31, meta=([0, 192], [3]))
    run_case("bnd-128-bf16-l2", [128], 1, 128, torch.bfloat16, l2norm=True, seed=32,
             meta=([0, 128], [2]))
    run_case("bnd-heads3", [128], 3, 64, torch.bfloat16, seed=33, meta=([0, 128], [2]))
    # a = I on the two-tile width: Ab = diag(beta) on every column tile.
    run_case("bnd-a-identity-128", [64], 2, 128, torch.bfloat16, seed=34,
             meta=([0, 64], [1]), a_identity=True)
    # Every partition is a sequence's last: no chunk is replayed at all.
    run_case("bnd-all-replay-zero", [128], 2, 64, torch.bfloat16, seed=35,
             meta=([0, 64, 128], [0, 0]))
    # beta = 0 on the l2norm build (the key scaling must not resurrect a state).
    run_case("bnd-beta-zero-l2", [64], 1, 64, torch.float16, l2norm=True, seed=36,
             meta=([0, 64], [1]), beta_value=0.0)
    # A one-token partition whose single chunk is the whole tensor.
    run_case("bnd-single-chunk-128", [64], 1, 128, torch.float16, seed=37,
             meta=([0, 64], [1]))

    # The unread k_rnorm slot (l2norm=False) must not influence the result.
    inputs = make_inputs([128], 2, 64, torch.bfloat16, seed=40, meta=([0, 128], [2]))
    ht_a, mt_a = _call(2, 64, torch.bfloat16, inputs, l2norm=False, unread_fill=0.0)
    ht_b, mt_b = _call(2, 64, torch.bfloat16, inputs, l2norm=False, unread_fill=7.5)
    assert torch.equal(ht_a, ht_b), "the unread k_rnorm slot changed ht"
    assert torch.equal(mt_a, mt_b), "the unread k_rnorm slot changed mt"
    print("  OK bnd-unread-rnorm: k_rnorm is never read when l2norm=False", flush=True)

    # num_stages is a build identity only (DESIGN.md sec 9.1 #11).
    ht_c, mt_c = _call(2, 64, torch.bfloat16, inputs, l2norm=False, num_stages=2)
    assert torch.equal(ht_a, ht_c), "num_stages changed ht"
    assert torch.equal(mt_a, mt_c), "num_stages changed mt"
    print("  OK bnd-num-stages: num_stages=2 and 3 build the same numbers", flush=True)

    # Builds outside the contract must refuse rather than compute something else.
    for dim, label in ((96, "dim96"), (32, "dim32")):
        try:
            _build_partition_states_kernel(1, dim, "bfloat16", False, 3)
        except ValueError:
            print(f"  OK bnd-refuse-{label}: ValueError", flush=True)
        else:
            raise AssertionError(f"dim={dim} must be refused")
    try:
        _build_partition_states_kernel(0, 64, "bfloat16", False, 3)
    except ValueError:
        print("  OK bnd-refuse-heads0: ValueError", flush=True)
    else:
        raise AssertionError("heads=0 must be refused")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0", choices=["L0", "L1", "L2", "boundary", "all"])
    args = parser.parse_args()
    checks = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    for run in checks.values() if args.level == "all" else [checks[args.level]]:
        run()
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
