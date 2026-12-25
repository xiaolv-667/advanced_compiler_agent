"""Fused chunk_state (weighted_x + state_gemm) + state_passing (env gate ``TILEOPS_MAMBA2_WXP=1``).

The next producer -> only-consumer pair after ``chunks_wxgemm``:

* fused ``chunk_state`` writes ``chunk_states`` (B,C,H,P,N) fp32 = 67.1 MB; its **only**
  consumer is ``passing`` (read exactly once);
* ``passing`` reads it and writes ``prev16`` (B,C,H,P,N) fp16 = 33.55 MB (only consumer is
  ``scan``) plus ``Final`` (B,H,P,N) fp32.

Keeping ``chunk_states`` on chip removes 134.2 MB (write + read) = 83 us @1618 GB/s = 15.3%
of the 0.5434 ms operator.

Shape / grid
------------
``T.MixedKernel(28, sids=2)`` = 28 AIC + 56 AIV.  A task is an adjacent head pair (h0, h0+1)
of one batch and walks all ``chunks`` sequentially, because the passing recurrence is
sequential in the chunk index.  ``tasks = batch * heads / 2 = 32`` for the representative
case: 4 blocks walk 2 pairs, 24 walk 1 pair.

The two AIVs own one head each: ``T.dual_copy(acc (2P,N) -> drain (P,N))`` is the M split
(rows [0,P) -> AIV0, [P,2P) -> AIV1), so each AIV keeps its head's (P,N) = 8192 fp32 state
tile (32 KB UB).  ``prev16`` is written with the same M split: destination rows
[h0*P, (h0+2)*P) of the (B,C,H*P,N) view are exactly the two heads in the passing layout.

Per chunk the same code as ``chunks_wxgemm`` produces Xw in UB -> L1 (no HBM), the AIC keeps
the same K split / transpose_A / accumulation, and the AIC drains L0C -> UB (``dual_copy``)
instead of GM.  The AIV then applies the **same** passing update as
``chunks_v2._passing_v2_dual_pipe_noy_simd``: dcy = SimtVF ``T.exp`` of the chunk's
``dA_cumsum[..., chunk-1]`` (same value as cumsum3's ``Last``), snapshot = RN vcvt to fp16,
state = ``vmadd(state, dcy, drain)`` (single-rounding FMA).

The chunk loop is software-pipelined by 2 with explicit double buffers: half A produces
chunk c0+1 (AIC gemm -> drain_b) while AIV consumes chunk c0 (drain_a), half B vice versa,
so DMA/vector/cube overlap instead of ping-ponging on the state dependency.

UB budget (per AIV, physical limit 248 KB): obuf_a/b 64 + nd2nz scratch 32 + state 32 +
drain_a/b 64 + snap_a/b 32 + rows 4 = ~228 KB.  X is loaded **in place** into the Xw staging
buffer (same layout, elementwise multiply), so there is no separate 32 KB xbuf.

Env (read by the installer, never by default files):
  TILEOPS_MAMBA2_WXP=1   enable the fusion (default 0 -> nothing installed)
  M2WXP_BLOCKS           AIC grid cap (default 28)
  M2WXP_ACTIVE=0         install but take the original full-op path (A/B switch)
"""
import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

_BLOCKS = int(os.environ.get("M2WXP_BLOCKS", "28"))


def enabled() -> bool:
    return os.environ.get("TILEOPS_MAMBA2_WXP", "0") in ("1", "true", "True")


def _eligible(batch, chunks, chunk, heads, width, groups, d_state, dtype, dt_dtype):
    return (
        dtype == "float16"
        and dt_dtype == "float16"
        and groups == 1
        and chunk == 256
        and width == 64
        and d_state == 128
        and chunks % 2 == 0
        and chunks >= 2
    )


@functools.lru_cache(maxsize=8)
def _build(batch, chunks, chunk, heads, width, d_state, dtype, dt_dtype, blocks_cap):
    hgrp = 1
    half = chunk // 2
    hp_n = width // 2                 # each AIV owns half of the head's P rows
    bk = 128
    nk = chunk // bk
    total_tasks = batch * heads
    blocks = min(blocks_cap, total_tasks)
    W = width * d_state               # 8192 fp32 per head = one AIV's state
    TUN = (0, 1, 2, 3)
    SEG = 256                         # 4 x 64-lane groups, same as passing simd_u=4
    nseg = (hp_n * d_state) // SEG

    @T.prim_func
    def main(
        X: T.Tensor((batch, chunks * chunk, heads * width), dtype),
        Dt: T.Tensor((batch, heads, chunks, chunk), dt_dtype),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Bv: T.Tensor((batch * chunks, chunk, d_state), dtype),
        Final: T.Tensor((batch, heads * width, d_state), "float32"),
        Prev: T.Tensor((batch, chunks, heads * width, d_state), dtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            # Nominal UB ~131 KB (one head per task, one AIV half of P each); physical UB
            # 248 KB.  The Z3 default shared budget here is only ~86 KB, so lift it; no UB
            # buffer is versioned (see annotate below).
            T.annotate_unlimit_memory("shared")
            # ---- AIV UB: two Xw staging buffers (X loaded in place), state, drains ----
            obuf_a = T.alloc_shared((half, width), dtype)
            obuf_b = T.alloc_shared((half, width), dtype)
            arow_a = T.alloc_shared((chunk,), "float32")
            arow_b = T.alloc_shared((chunk,), "float32")
            dtrow_a = T.alloc_shared((chunk,), dt_dtype)
            dtrow_b = T.alloc_shared((chunk,), dt_dtype)
            wrow = T.alloc_shared((half,), "float32")
            dcy = T.alloc_shared((chunks,), "float32")
            state = T.alloc_shared((hp_n, d_state), "float32")
            drain_a = T.alloc_shared((hp_n, d_state), "float32")
            drain_b = T.alloc_shared((hp_n, d_state), "float32")
            snap_a = T.alloc_shared((hp_n, d_state), dtype)
            snap_b = T.alloc_shared((hp_n, d_state), dtype)
            # ---- shared L1 / L0 ----
            xw_l1_a = T.alloc_l1((chunk, width), dtype)
            xw_l1_b = T.alloc_l1((chunk, width), dtype)
            b_l1 = T.alloc_l1((chunk, d_state), dtype)
            a_l0 = T.alloc_l0a((bk, width), dtype)
            b_l0 = T.alloc_l0b((bk, d_state), dtype)
            acc = T.alloc_l0c((width, d_state), "float32")
            T.annotate_buffer_versions({
                obuf_a: 1, obuf_b: 1, arow_a: 1, arow_b: 1,
                dtrow_a: 1, dtrow_b: 1, wrow: 1, dcy: 1,
                state: 1, drain_a: 1, drain_b: 1, snap_a: 1, snap_b: 1,
                b_l1: 2, a_l0: 2, b_l0: 2,
            })

            for step in T.serial(T.ceildiv(total_tasks, blocks)):
                task = step * blocks + bx
                if task < total_tasks:
                    b = task // heads
                    h0 = task % heads
                    t0 = sid * half

                    with T.SimtVF(threads=256):
                        for i, n in T.Parallel(hp_n, d_state):
                            state[i, n] = T.float32(0)
                    # Passing computes exp(A_last) once per chunk in SimtVF; same instruction,
                    # same value (dA_cumsum[..., chunk-1] == cumsum3 Last).
                    with T.SimtVF(threads=256):
                        for cc in T.Parallel(chunks):
                            dcy[cc] = T.exp(A[b, h0, cc, chunk - 1])

                    # ---- prologue: chunk 0 -> drain_a; prefetch chunk 1 into *_b ----
                    T.copy(X[b, t0 : t0 + half, h0 * width : (h0 + 1) * width], obuf_a)
                    T.copy(A[b, h0, 0, :chunk], arow_a)
                    T.copy(Dt[b, h0, 0, :chunk], dtrow_a)
                    T.copy(
                        X[b, chunk + t0 : chunk + t0 + half,
                          h0 * width : (h0 + 1) * width],
                        obuf_b,
                    )
                    T.copy(A[b, h0, 1, :chunk], arow_b)
                    T.copy(Dt[b, h0, 1, :chunk], dtrow_b)
                    with T.SimtVF(threads=256):
                        for t in T.Parallel(half):
                            wrow[t] = T.exp(
                                T.min(arow_a[chunk - 1] - arow_a[t0 + t], 0)
                            ) * T.cast(dtrow_a[t0 + t], "float32")
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for t0i in T.serial(half // 4):
                            for u in TUN:
                                t = t0i * 4 + u
                                wt = T.simd.vld(wrow[t], dist="BRC_B32")
                                xv = T.simd.vcvt(
                                    T.simd.vld(obuf_a[t, 0], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                T.simd.vsts(
                                    obuf_a[t, 0],
                                    T.simd.vcvt(
                                        T.simd.vmul(wt, xv, full), dtype, full, sat=False
                                    ),
                                    full,
                                    dist="PK_B32",
                                )
                    T.dual_copy(obuf_a, xw_l1_a)
                    T.copy(Bv[b * chunks, 0:chunk, 0:d_state], b_l1)
                    for ki in T.serial(nk):
                        T.copy(xw_l1_a[ki * bk : (ki + 1) * bk, 0:width], a_l0)
                        T.copy(b_l1[ki * bk : (ki + 1) * bk, 0:d_state], b_l0)
                        T.gemm(
                            a_l0, b_l0, acc,
                            transpose_A=True, transpose_B=False,
                            clear_accum=ki == 0,
                        )
                    T.dual_copy(acc, drain_a)

                    for c2 in T.serial(chunks // 2):
                        c0 = c2 * 2
                        c1 = c0 + 1
                        bc1 = b * chunks + c1
                        c2n = T.min(c0 + 2, chunks - 1)
                        # ================= half A: prefetch c0+2; produce c0+1, consume c0 =====
                        T.copy(
                            X[b, c2n * chunk + t0 : c2n * chunk + t0 + half,
                              h0 * width : (h0 + 1) * width],
                            obuf_a,
                        )
                        T.copy(A[b, h0, c2n, :chunk], arow_a)
                        T.copy(Dt[b, h0, c2n, :chunk], dtrow_a)
                        with T.SimtVF(threads=256):
                            for t in T.Parallel(half):
                                wrow[t] = T.exp(
                                    T.min(arow_b[chunk - 1] - arow_b[t0 + t], 0)
                                ) * T.cast(dtrow_b[t0 + t], "float32")
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for t0i in T.serial(half // 4):
                                for u in TUN:
                                    t = t0i * 4 + u
                                    wt = T.simd.vld(wrow[t], dist="BRC_B32")
                                    xv = T.simd.vcvt(
                                        T.simd.vld(obuf_b[t, 0], dist="UNPK_B16"),
                                        "float32",
                                        full,
                                        part=0,
                                    )
                                    T.simd.vsts(
                                        obuf_b[t, 0],
                                        T.simd.vcvt(
                                            T.simd.vmul(wt, xv, full), dtype, full, sat=False
                                        ),
                                        full,
                                        dist="PK_B32",
                                    )
                        T.dual_copy(obuf_b, xw_l1_b)
                        T.copy(Bv[bc1, 0:chunk, 0:d_state], b_l1)
                        for ki in T.serial(nk):
                            T.copy(xw_l1_b[ki * bk : (ki + 1) * bk, 0:width], a_l0)
                            T.copy(b_l1[ki * bk : (ki + 1) * bk, 0:d_state], b_l0)
                            T.gemm(
                                a_l0, b_l0, acc,
                                transpose_A=True, transpose_B=False,
                                clear_accum=ki == 0,
                            )
                        T.dual_copy(acc, drain_b)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            dcyv = T.simd.vld(dcy[c0], dist="BRC_B32")
                            UV = tuple(T.simd.alloc_local(1, "float32") for _ in TUN)
                            SV = tuple(T.simd.alloc_local(1, "float32") for _ in TUN)
                            for ns in T.serial(nseg):
                                for t in TUN:
                                    n = ns * SEG + t * 64
                                    row = n // d_state
                                    col = n % d_state
                                    sv = T.simd.vld(state[row, col])
                                    T.simd.vsts(
                                        snap_a[row, col],
                                        T.simd.vcvt(sv, dtype, full, sat=False),
                                        full,
                                        dist="PK_B32",
                                    )
                                    SV[t][0] = sv
                                    UV[t][0] = T.simd.vld(drain_a[row, col])
                                    T.simd.vmadd(SV[t][0], dcyv, UV[t][0], full)
                                    T.simd.vsts(state[row, col], SV[t][0], full)
                        T.dual_copy(snap_a, Prev[b, c0, h0 * width : (h0 + 1) * width, :])

                        # ================= half B: prefetch c0+3; produce c0+2, consume c0+1 =====
                        c3n = T.min(c0 + 3, chunks - 1)
                        bc2 = b * chunks + c2n
                        T.copy(
                            X[b, c3n * chunk + t0 : c3n * chunk + t0 + half,
                              h0 * width : (h0 + 1) * width],
                            obuf_b,
                        )
                        T.copy(A[b, h0, c3n, :chunk], arow_b)
                        T.copy(Dt[b, h0, c3n, :chunk], dtrow_b)
                        with T.SimtVF(threads=256):
                            for t in T.Parallel(half):
                                wrow[t] = T.exp(
                                    T.min(arow_a[chunk - 1] - arow_a[t0 + t], 0)
                                ) * T.cast(dtrow_a[t0 + t], "float32")
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for t0i in T.serial(half // 4):
                                for u in TUN:
                                    t = t0i * 4 + u
                                    wt = T.simd.vld(wrow[t], dist="BRC_B32")
                                    xv = T.simd.vcvt(
                                        T.simd.vld(obuf_a[t, 0], dist="UNPK_B16"),
                                        "float32",
                                        full,
                                        part=0,
                                    )
                                    T.simd.vsts(
                                        obuf_a[t, 0],
                                        T.simd.vcvt(
                                            T.simd.vmul(wt, xv, full), dtype, full, sat=False
                                        ),
                                        full,
                                        dist="PK_B32",
                                    )
                        T.dual_copy(obuf_a, xw_l1_a)
                        T.copy(Bv[bc2, 0:chunk, 0:d_state], b_l1)
                        for ki in T.serial(nk):
                            T.copy(xw_l1_a[ki * bk : (ki + 1) * bk, 0:width], a_l0)
                            T.copy(b_l1[ki * bk : (ki + 1) * bk, 0:d_state], b_l0)
                            T.gemm(
                                a_l0, b_l0, acc,
                                transpose_A=True, transpose_B=False,
                                clear_accum=ki == 0,
                            )
                        T.dual_copy(acc, drain_a)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            dcyv = T.simd.vld(dcy[c0 + 1], dist="BRC_B32")
                            UV = tuple(T.simd.alloc_local(1, "float32") for _ in TUN)
                            SV = tuple(T.simd.alloc_local(1, "float32") for _ in TUN)
                            for ns in T.serial(nseg):
                                for t in TUN:
                                    n = ns * SEG + t * 64
                                    row = n // d_state
                                    col = n % d_state
                                    sv = T.simd.vld(state[row, col])
                                    T.simd.vsts(
                                        snap_b[row, col],
                                        T.simd.vcvt(sv, dtype, full, sat=False),
                                        full,
                                        dist="PK_B32",
                                    )
                                    SV[t][0] = sv
                                    UV[t][0] = T.simd.vld(drain_b[row, col])
                                    T.simd.vmadd(SV[t][0], dcyv, UV[t][0], full)
                                    T.simd.vsts(state[row, col], SV[t][0], full)
                        T.dual_copy(
                            snap_b, Prev[b, c0 + 1, h0 * width : (h0 + 1) * width, :]
                        )

                    # ---- final state (fp32) ----
                    T.dual_copy(state, Final[b, h0 * width : (h0 + 1) * width, :])

    return tilelang.compile(main, target="ascend", out_idx=[4, 5])


def fused(batch, chunks, chunk, heads, width, d_state, dtype, dt_dtype):
    return _build(batch, chunks, chunk, heads, width, d_state, dtype, dt_dtype, _BLOCKS)


_installed = False


def install():
    """Patch ``Mamba2FwdOp.forward`` with the chunk_state+passing fusion (env gated)."""
    global _installed
    if _installed:
        return
    _installed = True
    if not enabled():
        return
    from tileops.ops.mamba import mamba2_fwd as _m2

    cls = _m2.Mamba2FwdOp
    orig = cls.forward
    active = os.environ.get("M2WXP_ACTIVE", "1") in ("1", "true", "True")

    def _ok(self, x, dt, A, B, C, initial_states):
        try:
            batch, seqlen, n_heads, d_head = x.shape
            d_state = B.shape[3]
            n_groups = B.shape[2]
        except Exception:
            return False
        return (
            active
            and initial_states is None
            and x.dtype == torch.float16
            and dt.dtype == torch.float32
            and A.dtype == torch.float32
            and _m2._direct_enabled()
            and _m2._direct_ok(x.dtype, n_groups, d_state, self.chunk_size)
            and _m2._cumsum3_enabled()
            and _m2._da_last_enabled()
            and _eligible(
                batch, seqlen // self.chunk_size, self.chunk_size, n_heads, d_head,
                n_groups, d_state, "float16", "float16",
            )
            and x.is_contiguous()
            and dt.is_contiguous()
            and A.is_contiguous()
            and B.is_contiguous()
            and C.is_contiguous()
            and B.shape == C.shape
            and B.shape[0] == batch
            and B.shape[1] == seqlen
            and seqlen % self.chunk_size == 0
        )

    def forward(self, x, dt, A, B, C, dt_bias=None, initial_states=None):
        if not _ok(self, x, dt, A, B, C, initial_states):
            return orig(self, x, dt, A, B, C, dt_bias=dt_bias, initial_states=initial_states)
        batch, seqlen, n_heads, d_head = x.shape
        d_state = B.shape[3]
        n_groups = B.shape[2]
        chunk_size = self.chunk_size
        num_chunks = seqlen // chunk_size
        dt_c, a_c = dt.contiguous(), A.contiguous()
        dt_out, dA_cumsum, dA_last = _m2._cumsum3(
            batch, seqlen, n_heads, chunk_size, "float16",
            self.dt_softplus, dt_bias is not None,
        )(dt_c, a_c, a_c if dt_bias is None else dt_bias.contiguous())
        cb = self._ssd_chunk_coupling_op(C, B)
        final, prev16 = fused(
            batch, num_chunks, chunk_size, n_heads, d_head, d_state, "float16", "float16"
        )(
            x.view(batch, seqlen, n_heads * d_head), dt_out, dA_cumsum,
            B.view(batch * num_chunks * n_groups, chunk_size, d_state),
        )
        cp = (
            C.view(batch, num_chunks, chunk_size, n_groups, d_state)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(batch * num_chunks * n_groups, chunk_size, d_state)
        )
        y = _m2._scan_direct(
            batch, num_chunks, chunk_size, n_heads, n_groups, d_head, d_state, "float16"
        )(
            cb, dA_cumsum, dt_out, x, cp,
            prev16.view(batch * num_chunks * n_heads, d_head, d_state),
        )
        return y, final.reshape(batch, n_heads, d_head, d_state)

    cls.forward = forward
