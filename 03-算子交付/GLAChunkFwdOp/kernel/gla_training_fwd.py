"""GLA training forward with full-precision chunk boundary states."""

import functools
from typing import ClassVar

import torch

from tileops._kernels.ascend.linear_attention.gla import T, tilelang
from tileops._kernels.ascend.linear_attention.gla_chunked import (
    output,
    preprocessing,
    preprocessing_mixed,
    scores_cross,
    scores_diagonal,
)
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.linear_attention.call_spec import GLAChunkFwdInterface


def summary_scan_fused(
    B, N, H, K, V, dtype, initial, chunk_size, kt=32, vt=64, kw_tok=False
):
    """Block summaries and the chunk-state walk in one kernel.

    `k^T v` leaves the Cube accumulator and `T.dual_copy` hands each AIV half of the tile
    in UB, so U never reaches global. The state update then runs on that half. Tiling
    (K/kt) x (V/vt) fills the cores; (32, 64) reads KW once and duplicates VB only by
    K/kt, the cheapest of the tile choices measured.
    """
    stride = chunk_size // 32
    count = N // stride
    ktiles = K // kt
    vtiles = V // vt
    jobs = B * H * ktiles * vtiles
    grid = min(_vector_cores(), jobs)
    half = kt // 2

    @T.prim_func
    def main(
        KW: T.Tensor(((B * N * H, 32, K) if kw_tok else (B * N * H, K, 32)), dtype),
        VB: T.Tensor((B * N * H, 32, V), dtype),
        D: T.Tensor((B * N * H, K), "float32"),
        H0: T.Tensor((B, H, K, V), "float32"),
        HB: T.Tensor((B * N * H, K, V), dtype),
        HT: T.Tensor((B, H, K, V), "float32"),
        HS: T.Tensor((B, count + 1, H, K, V), "float32"),
    ):
        with T.Kernel(grid) as bx:
            a = T.alloc_l1((kt, 32), dtype)
            b = T.alloc_l1((vt, 32), dtype)
            aa = T.alloc_l0a((kt, 32), dtype)
            bb = T.alloc_l0b((vt, 32), dtype)
            cc = T.alloc_l0c((kt, vt), "float32")
            u_half = T.alloc_shared((half, vt), "float32")
            d_half = T.alloc_shared((1, half), "float32")
            state = T.alloc_shared((half, vt), "float32")
            state_d = T.alloc_shared((half, vt), dtype)
            for step in T.serial((jobs + grid - 1) // grid):
                job = step * grid + bx
                if job < jobs:
                    kv = job % vtiles
                    kti = job // vtiles % ktiles
                    bh = job // (vtiles * ktiles)
                    b_i = bh // H
                    h = bh % H
                    k0 = kti * kt
                    col = kv * vt
                    if initial:
                        T.dual_copy(H0[b_i, h, k0 : k0 + kt, col : col + vt], state)
                    else:
                        with T.SimtVF(threads=256):
                            for i, j in T.Parallel(half, vt):
                                state[i, j] = 0
                    for n in T.serial(N):
                        index = (b_i * N + n) * H + h
                        if kw_tok:
                            T.copy(KW[index, :, k0 : k0 + kt], a, transpose=True)
                        else:
                            T.copy(KW[index, k0 : k0 + kt, :], a)
                        T.copy(VB[index, :, col : col + vt], b, transpose=True)
                        T.copy(a, aa)
                        T.copy(b, bb)
                        T.gemm(aa, bb, cc, transpose_B=True, clear_accum=True)
                        T.dual_copy(cc, u_half)
                        T.dual_copy(D[index : index + 1, k0 : k0 + kt], d_half)
                        if n % stride == 0:
                            T.dual_copy(
                                state, HS[b_i, n // stride, h, k0 : k0 + kt, col : col + vt]
                            )
                        with T.SimtVF(threads=256):
                            for i, j in T.Parallel(half, vt):
                                state_d[i, j] = T.cast(state[i, j], dtype)
                        T.dual_copy(state_d, HB[index, k0 : k0 + kt, col : col + vt])
                        with T.SimtVF(threads=256):
                            for i, j in T.Parallel(half, vt):
                                state[i, j] = state[i, j] * d_half[0, i] + u_half[i, j]
                    T.dual_copy(state, HT[b_i, h, k0 : k0 + kt, col : col + vt])
                    T.dual_copy(state, HS[b_i, count, h, k0 : k0 + kt, col : col + vt])

    return main


@functools.lru_cache(maxsize=1)
def _vector_cores():
    """Blocks these vector kernels may occupy: one per vector core."""
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        return max(1, int(getattr(props, "vector_core_num", 0)) or 64)
    except Exception:  # CPU-only import or no torch_npu
        return 64


@functools.lru_cache(maxsize=1)
def _cube_cores():
    """Blocks a Cube kernel may occupy: one per Cube core."""
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        return max(1, int(getattr(props, "cube_core_num", 0)) or 32)
    except Exception:  # CPU-only import or no torch_npu
        return 32


def preprocessing_heads(B, S, H, K, V, dtype, scale, C=32, hp=4):
    """Gate cumsum and the q/k factors with `hp` heads per job.

    A per-head job reads each tensor as C rows of K elements strided by H*K: for H=4 and
    fp16 that is 32 separate 128-byte transactions per tensor. Taking all heads of a chunk
    together makes every token's hp*K slice contiguous (512 bytes at H=4), so the same
    bytes move in 4x fewer transactions. Only used when H fits and H % hp == 0.
    """
    N = (S + C - 1) // C
    groups = H // hp
    jobs = B * N * groups
    grid = min(_vector_cores(), jobs)
    per_bn = N * groups

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H, K), dtype),
        KK: T.Tensor((B, S, H, K), dtype),
        VV: T.Tensor((B, S, H, V), dtype),
        G: T.Tensor((B, S, H, K), dtype),
        GC: T.Tensor((B * N * H, C, K), "float32"),
        QG: T.Tensor((B * N * H, C, K), dtype),
        KW: T.Tensor((B * N * H, C, K), dtype),
        VB: T.Tensor((B * N * H, C, V), dtype),
        D: T.Tensor((B * N * H, K), "float32"),
    ):
        with T.Kernel(grid) as bx:
            q = T.alloc_shared((C, hp, K), dtype)
            k = T.alloc_shared((C, hp, K), dtype)
            g = T.alloc_shared((C, hp, K), dtype)
            v = T.alloc_shared((C, hp, V), dtype)
            gc = T.alloc_shared((hp, C, K), "float32")
            qg = T.alloc_shared((hp, C, K), dtype)
            vb = T.alloc_shared((hp, C, V), dtype)
            kw = T.alloc_shared((hp, C, K), dtype)
            dd = T.alloc_shared((hp, K), "float32")
            # The next job's four input DMA reads overlap this job's five output
            # stores; only the inputs are double-buffered so UB stays in budget.
            T.annotate_buffer_versions({q: 2, k: 2, g: 2, v: 2})
            for step in T.Pipelined((jobs + grid - 1) // grid, num_stages=2):
                job = step * grid + bx
                if job < jobs:
                    b = job // per_bn
                    rem = job % per_bn
                    n = rem // groups
                    h0 = rem % groups * hp
                    start = n * C
                    T.copy(Q[b, start : start + C, h0 : h0 + hp, :], q)
                    T.copy(KK[b, start : start + C, h0 : h0 + hp, :], k)
                    T.copy(G[b, start : start + C, h0 : h0 + hp, :], g)
                    T.copy(VV[b, start : start + C, h0 : h0 + hp, :], v)
                    with T.SimtVF(threads=128):
                        accum = T.alloc_fragment((hp, K), "float32")
                        for hh, i in T.Parallel(hp, K):
                            accum[hh, i] = 0
                        for t in T.serial(C):
                            for hh, i in T.Parallel(hp, K):
                                accum[hh, i] = accum[hh, i] + T.cast(g[t, hh, i], "float32")
                                gc[hh, t, i] = accum[hh, i]
                        for hh, i in T.Parallel(hp, K):
                            dd[hh, i] = T.exp(accum[hh, i])
                    with T.SimtVF(threads=256):
                        for t, hh, i in T.Parallel(C, hp, K):
                            qg[hh, t, i] = (
                                T.cast(q[t, hh, i], "float32") * T.exp(gc[hh, t, i]) * scale
                            )
                            if i < V:
                                vb[hh, t, i] = v[t, hh, i]
                            kw[hh, t, i] = T.cast(k[t, hh, i], "float32") * T.exp(
                                gc[hh, C - 1, i] - gc[hh, t, i]
                            )
                    for hh in range(hp):
                        job_h = (b * N + n) * H + h0 + hh
                        T.copy(gc[hh, :, :], GC[job_h, :, :])
                        T.copy(qg[hh, :, :], QG[job_h, :, :])
                        T.copy(kw[hh, :, :], KW[job_h, :, :])
                        T.copy(vb[hh, :, :], VB[job_h, :, :])
                        T.copy(dd[hh, :], D[job_h, :])

    return main


def scores_gemm(B, S, H, K, dtype, scale, C=32):
    """Causal within-chunk attention as one Cube GEMM per chunk.

    A chunk's gate factors are `q * exp(gc)` and `k * exp(-gc)`, so their product is the
    pair weight `exp(gc_i - gc_j)`. Both factors are carried in fp32. The result is the
    full (unmasked) C x C tile; `scores_fix` overwrites the chunks whose gate span outruns
    fp32, and `output` masks the rest while it has the rows. The span is measured here,
    while the gates are already in UB, and published for those decisions.
    """
    N = (S + C - 1) // C
    J = B * N * H
    grid = min(_vector_cores(), J)

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H, K), dtype),
        KK: T.Tensor((B, S, H, K), dtype),
        GC: T.Tensor((J, C, K), "float32"),
        A: T.Tensor((J, C, C), dtype),
        SP: T.Tensor((J,), "float32"),
    ):
        with T.Kernel(grid) as bx:
            q = T.alloc_shared((C, K), dtype)
            k = T.alloc_shared((C, K), dtype)
            gc = T.alloc_shared((C, K), "float32")
            qe = T.alloc_shared((C, K), "float32")
            kf = T.alloc_shared((C, K), "float32")
            qa = T.alloc_l1((C, K), "float32")
            kb = T.alloc_l1((C, K), "float32")
            q0 = T.alloc_l0a((C, K), "float32")
            k0 = T.alloc_l0b((C, K), "float32")
            cc = T.alloc_l0c((C, C), "float32")
            for step in T.serial((J + grid - 1) // grid):
                job = step * grid + bx
                if job < J:
                    b = job // (N * H)
                    h = job % H
                    start = job // H % N * C
                    T.copy(Q[b, start : start + C, h, :], q)
                    T.copy(KK[b, start : start + C, h, :], k)
                    T.copy(GC[job, :, :], gc)
                    with T.SimtVF(threads=256):
                        span = T.alloc_reducer((1,), "float32", op="max")
                        T.reducer_init(span)
                        for t, z in T.Parallel(C, K):
                            qe[t, z] = (
                                T.cast(q[t, z], "float32") * T.exp(gc[t, z]) * scale
                            )
                            kf[t, z] = T.cast(k[t, z], "float32") * T.exp(-gc[t, z])
                            T.reducer_update(span[0], T.abs(gc[t, z]))
                        sv = T.alloc_fragment((1,), "float32")
                        T.finalize_reducer(span, sv)
                        SP[job] = sv[0]
                    T.copy(qe, qa)
                    T.copy(kf, kb)
                    T.copy(qa, q0)
                    T.copy(kb, k0)
                    T.gemm(q0, k0, cc, transpose_B=True, clear_accum=True)
                    T.copy(cc, A[job, :, :])

    return main


def scores_fix(B, S, H, K, dtype, scale, C=32, R=16, workers=1024, threshold=60.0):
    """The exact pair-by-pair fallback for chunks the factored product cannot carry.

    A gate span beyond fp32's exponent (`exp(-gc)` overflowing or `exp(gc)` flushing)
    makes the factored product unusable; those chunks form their attention directly from
    `exp(gc_i - gc_j)`, as the op has always done for them. Safe chunks are left to
    `output`, which masks them while it already has the rows.
    """
    N = (S + C - 1) // C
    J = B * N * H
    rows = C // R
    jobs = J * rows
    grid = min(_vector_cores(), jobs)

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H, K), dtype),
        KK: T.Tensor((B, S, H, K), dtype),
        GC: T.Tensor((J, C, K), "float32"),
        A: T.Tensor((J, C, C), dtype),
        SP: T.Tensor((J,), "float32"),
    ):
        with T.Kernel(grid) as bx:
            q = T.alloc_shared((R, K), dtype)
            k = T.alloc_shared((C, K), dtype)
            gc = T.alloc_shared((C, K), "float32")
            out = T.alloc_shared((R, C), dtype)
            for step in T.serial((jobs + grid - 1) // grid):
                job = step * grid + bx
                if job < jobs:
                    index = job // rows
                    r = job % rows * R
                    b = index // (N * H)
                    h = index % H
                    start = index // H % N * C
                    if SP[index] >= T.float32(threshold):
                        nt = T.min(C, S - start)
                        nr = T.max(0, T.min(R, nt - r))
                        if nt < C or nr < R:
                            with T.SimtVF(threads=256):
                                for t, i in T.Parallel(R, K):
                                    q[t, i] = 0
                                for t, i in T.Parallel(C, K):
                                    k[t, i] = 0
                        if nr > 0:
                            T.copy(Q[b, start + r : start + r + nr, h, :], q[:nr, :])
                        T.copy(KK[b, start : start + nt, h, :], k[:nt, :])
                        T.copy(GC[index, :, :], gc)
                        with T.SimtVF(threads=workers):
                            sums = T.alloc_reducer((R, C), "float32", op="sum")
                            T.reducer_init(sums)
                            for i, j, z in T.Parallel(R, C, K):
                                if j <= r + i:
                                    delta = gc[r + i, z] - gc[j, z]
                                    T.reducer_update(
                                        sums[i, j],
                                        T.cast(q[i, z], "float32")
                                        * T.cast(k[j, z], "float32")
                                        * T.exp(delta),
                                    )
                            values = T.alloc_fragment((R, C), "float32")
                            T.finalize_reducer(sums, values)
                            for i, j in T.Parallel(R, C):
                                out[i, j] = values[i, j] * scale
                        T.copy(out, A[index, r : r + R, :])

    return main


def output_mask(B, S, H, K, V, dtype, C=32, threshold=60.0):
    """The output GEMMs, masking a safe chunk's scores on the way into Cube.

    The scores kernel writes the full tile; a safe chunk is masked here, where the job
    already owns all C rows, instead of paying a separate read+write pass over A. A chunk
    `scores_fix` overwrote is already causal, so it goes straight to L1.
    """
    N = (S + C - 1) // C
    J = B * N * H
    grid = min(_cube_cores(), J)

    @T.prim_func
    def main(
        QG: T.Tensor((J, C, K), dtype),
        HB: T.Tensor((J, K, V), dtype),
        A: T.Tensor((J, C, C), dtype),
        VB: T.Tensor((J, C, V), dtype),
        SP: T.Tensor((J,), "float32"),
        O: T.Tensor((B, N * C, H, V), dtype),
    ):
        with T.Kernel(grid) as bx:
            q = T.alloc_l1((C, K), dtype)
            h = T.alloc_l1((V, K), dtype)
            a = T.alloc_l1((C, C), dtype)
            v = T.alloc_l1((V, C), dtype)
            a_s = T.alloc_shared((C, C), dtype)
            a_m = T.alloc_shared((C, C), dtype)
            q0 = T.alloc_l0a((C, K), dtype)
            h0 = T.alloc_l0b((V, K), dtype)
            a0 = T.alloc_l0a((C, C), dtype)
            v0 = T.alloc_l0b((V, C), dtype)
            cc = T.alloc_l0c((C, V), "float32")
            for step in T.serial((J + grid - 1) // grid):
                job = step * grid + bx
                if job < J:
                    T.copy(QG[job, :, :], q)
                    T.copy(HB[job, :, :], h, transpose=True)
                    T.copy(q, q0)
                    T.copy(h, h0)
                    T.gemm(q0, h0, cc, transpose_B=True, clear_accum=True)
                    if SP[job] < T.float32(threshold):
                        T.copy(A[job, :, :], a_s)
                        with T.SimtVF(threads=256):
                            for i, j in T.Parallel(C, C):
                                a_m[i, j] = a_s[i, j] if j <= i else T.cast(0, dtype)
                        T.copy(a_m, a)
                    else:
                        T.copy(A[job, :, :], a)
                    T.copy(VB[job, :, :], v, transpose=True)
                    T.copy(a, a0)
                    T.copy(v, v0)
                    T.gemm(a0, v0, cc, transpose_B=True, clear_accum=False)
                    b_i = job // (N * H)
                    head = job % H
                    start = job // H % N * C
                    T.copy(cc, O[b_i, start : start + C, head, :])

    return main


@functools.lru_cache(maxsize=128)
def build_recurrent_states(batch, length, heads, dk, dv, dtype, scale, initial, chunk_size):
    offsets = ()
    packed = bool(offsets)
    sequences = len(offsets) - 1 if packed else batch
    columns = 16 if sequences * heads < 16 else 32
    kp = (dk + 15) // 16 * 16
    keys = tilelang.next_power_of_2(dk)
    tiles = (dv + columns - 1) // columns
    jobs = sequences * heads * tiles
    grid = min(_vector_cores(), jobs)

    @T.prim_func
    def main(
        Q: T.Tensor((batch, length, heads, dk), dtype),
        K: T.Tensor((batch, length, heads, dk), dtype),
        V: T.Tensor((batch, length, heads, dv), dtype),
        G: T.Tensor((batch, length, heads, dk), dtype),
        H0: T.Tensor((sequences, heads, dk, dv), "float32"),
        O: T.Tensor((batch, length, heads, dv), dtype),
        HT: T.Tensor((sequences, heads, dk, dv), "float32"),
        HS: T.Tensor((batch, length // chunk_size + 1, heads, dk, dv), "float32"),
    ):
        with T.Kernel(grid) as bx:
            q = T.alloc_shared((kp,), dtype)
            k = T.alloc_shared((kp,), dtype)
            g = T.alloc_shared((kp,), dtype)
            v = T.alloc_shared((columns,), dtype)
            state = T.alloc_shared((kp, columns), "float32")
            out = T.alloc_shared((columns,), dtype)
            for job_index in T.serial((jobs + grid - 1) // grid):
                job = job_index * grid + bx
                if job < jobs:
                    seq = job // (heads * tiles)
                    head = job // tiles % heads
                    col = job % tiles * columns
                    valid = T.min(columns, dv - col)
                    b = 0 if packed else seq
                    if initial:
                        T.copy(H0[seq, head, :, col : col + valid], state[:dk, :valid])
                    else:
                        with T.SimtVF(threads=256):
                            for i, j in T.Parallel(kp, columns):
                                state[i, j] = 0.0
                    T.copy(state[:dk, :valid], HS[seq, 0, head, :, col : col + valid])
                    for chunk in T.serial(length // chunk_size):
                        for within in T.serial(chunk_size):
                            token = chunk * chunk_size + within
                            T.copy(Q[b, token, head, :], q[:dk])
                            T.copy(K[b, token, head, :], k[:dk])
                            T.copy(G[b, token, head, :], g[:dk])
                            T.copy(V[b, token, head, col : col + valid], v[:valid])
                            with T.SimtVF(threads=min(1024, keys * columns)):
                                total = T.alloc_reducer((columns,), "float32", op="sum")
                                T.reducer_init(total)
                                for i, j in T.Parallel(keys, columns):
                                    if i < dk and j < valid:
                                        value = T.exp(T.cast(g[i], "float32")) * state[
                                            i, j
                                        ] + T.cast(k[i], "float32") * T.cast(v[j], "float32")
                                        state[i, j] = value
                                        T.reducer_update(total[j], T.cast(q[i], "float32") * value)
                                result = T.alloc_fragment((columns,), "float32")
                                T.finalize_reducer(total, result)
                                for j in T.Parallel(columns):
                                    out[j] = result[j] * scale
                            T.copy(out[:valid], O[b, token, head, col : col + valid])
                        T.copy(state[:dk, :valid], HS[seq, chunk + 1, head, :, col : col + valid])
                    T.copy(state[:dk, :valid], HT[seq, head, :, col : col + valid])

    return tilelang.compile(main, target="ascend", out_idx=[5, 6, 7])


class TrainingGLA:
    def __init__(self, B, S, H, K, V, dtype, scale, initial, chunk_size):
        C = 32
        self.length = S
        N = (S + C - 1) // C
        J = B * N * H
        self.mixed = K == 128
        if self.mixed:
            factories = [
                (preprocessing_mixed(B, S, H, K, V, dtype, scale, C), [4, 5, 6, 7, 8, 9, 10]),
                (summary_scan_fused(B, N, H, K, V, dtype, initial, chunk_size), [4, 5, 6]),
                (scores_diagonal(B, S, H, K, dtype, scale), [3]),
                (scores_cross(J, K, dtype), []),
                (output(B, S, H, K, V, dtype, C), [4]),
            ]
        else:
            head_batched = H in (2, 4) and K == 64 and V <= 64
            prep = (
                preprocessing_heads(B, S, H, K, V, dtype, scale, C, H)
                if head_batched
                else preprocessing(B, S, H, K, V, dtype, scale, C)
            )
            factories = [
                (prep, [4, 5, 6, 7, 8]),
                (
                    summary_scan_fused(
                        B, N, H, K, V, dtype, initial, chunk_size, kw_tok=True
                    )
                    if head_batched
                    else summary_scan_fused(B, N, H, K, V, dtype, initial, chunk_size),
                    [4, 5, 6],
                ),
                (scores_gemm(B, S, H, K, dtype, scale, C), [3, 4]),
                (scores_fix(B, S, H, K, dtype, scale, C), []),
                (output_mask(B, S, H, K, V, dtype, C), [5]),
            ]
        self.kernels = [
            tilelang.compile(fn, target="ascend", out_idx=indices) for fn, indices in factories
        ]

    def __call__(self, q, k, v, g, state):
        prepared = self.kernels[0](q, k, v, g)
        gc, qg, kw, vb, decay = prepared[:5]
        if self.mixed:
            boundaries, final, states = self.kernels[1](kw, vb, decay, state)
            attention = self.kernels[2](q, k, gc)
            self.kernels[3](prepared[5], prepared[6], attention)
            out = self.kernels[4](qg, boundaries, attention, vb)
        else:
            # The scores branch reads only preprocessing's gate cumsum, so it can run
            # beside the summary+scan kernel instead of after it. Output joins both.
            if self.length <= 2048:
                # Below 2k the stream hand-off (~20 us of events and switches) costs
                # more than the scores branch can hide; run it inline.
                attention, sp = self.kernels[2](q, k, gc)
                self.kernels[3](q, k, gc, attention, sp)
                boundaries, final, states = self.kernels[1](kw, vb, decay, state)
            else:
                if getattr(self, "_scores_stream", None) is None:
                    self._scores_stream = torch.npu.Stream()
                current = torch.npu.current_stream()
                ready = torch.npu.Event()
                ready.record(current)
                with torch.npu.stream(self._scores_stream):
                    self._scores_stream.wait_event(ready)
                    attention, sp = self.kernels[2](q, k, gc)
                    self.kernels[3](q, k, gc, attention, sp)
                    done = torch.npu.Event()
                    done.record(self._scores_stream)
                boundaries, final, states = self.kernels[1](kw, vb, decay, state)
                current.wait_event(done)
            out = self.kernels[4](qg, boundaries, attention, vb, sp)
        return out[:, : self.length].contiguous(), final, states

    def get_kernel_source(self):
        return "\n\n".join(
            f"// Stage {i}\n" + kernel.get_kernel_source() for i, kernel in enumerate(self.kernels)
        )


build_training = functools.lru_cache(maxsize=64)(TrainingGLA)


class AscendGLAChunkFwdKernel(Kernel, GLAChunkFwdInterface):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__()
        self.call = call

    def forward(self, q, k, v, g, initial_state=None):
        c = self.call
        q, k, v, g = (x.contiguous() for x in (q, k, v, g))
        seeded = initial_state is not None
        state = (
            initial_state.contiguous()
            if seeded
            else torch.empty(
                (c.batch, c.heads, c.dim_k, c.dim_v), dtype=torch.float32, device=q.device
            )
        )
        args = (
            c.batch,
            c.seq_len,
            c.heads,
            c.dim_k,
            c.dim_v,
            str(c.dtype).removeprefix("torch."),
            c.scale,
            seeded,
            c.chunk_size,
        )
        if (
            c.dtype in (torch.float16, torch.bfloat16)
            and c.dim_k in (64, 128)
            and c.dim_v in (64, 128)
            and c.chunk_size % 32 == 0
        ):
            self.compiled = build_training(*args)
        else:
            self.compiled = build_recurrent_states(*args)
        return self.compiled(q, k, v, g, state)


if T is not None:
    from tileops.backend._registry import register_kernel_type

    register_kernel_type("GLAChunkFwdOp", "ascend", AscendGLAChunkFwdKernel)
