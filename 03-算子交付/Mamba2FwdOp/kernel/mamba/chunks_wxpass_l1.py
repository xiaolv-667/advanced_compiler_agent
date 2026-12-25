"""L1 (2026-12-20): ``chunks_wxpass`` extended to **bfloat16** and **initial_states**.

Copy-on-write of the 12-16 fused ``chunk_state + passing`` kernel (new file; the default
``chunks_wxpass.py`` is untouched).  Two gates are lifted:

* ``dtype`` may be ``bfloat16`` (dt_out is the same dtype).  The fp16-only ``UNPK_B16``
  weighted-x multiply is replaced by the exact ``weighted_x_v2`` bf16 SimtVF expression
  (``exp(min(last-A[t],0)) * cast(dt) * cast(x)``, cast to dtype).  The passing update
  keeps the same SimdVF ``vmadd`` + RN ``vcvt`` snapshot (the default bf16 passing is a
  SimtVF whose ``e*s + x`` is contracted to FMA by bisheng; verified with torch.equal).
* ``initial_states`` (B,H,P,N) fp32: the per-AIV state half is loaded from ``Init`` before
  chunk 0 instead of zero.  Prev[0] is then the cast of the initial state, identical to the
  default passing.

Env gate (read by the installer, never by default files):
  TILEOPS_MAMBA2_WXP_L1=1   enable this variant (default 0 -> nothing installed)
  M2WXPL1_ACTIVE=0          install but always take the default path (A/B switch)
  M2WXP_BLOCKS              AIC grid cap (default 28)
"""
import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

_BLOCKS = int(os.environ.get("M2WXP_BLOCKS", "28"))


def enabled() -> bool:
    # L1 gate (the default file's TILEOPS_MAMBA2_WXP is untouched)
    return os.environ.get("TILEOPS_MAMBA2_WXP_L1", "0") in ("1", "true", "True")


def _eligible(batch, chunks, chunk, heads, width, groups, d_state, dtype, dt_dtype):
    return (
        dtype in ("float16", "bfloat16")
        and dt_dtype == dtype
        and groups == 1
        and chunk == 256
        and width == 64
        and d_state == 128
        and chunks % 2 == 0
        and chunks >= 2
    )


@functools.lru_cache(maxsize=8)
def _build(batch, chunks, chunk, heads, width, d_state, dtype, dt_dtype, blocks_cap, has_init=False):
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
        Init: T.Tensor((batch, heads * width, d_state), "float32"),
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

                    if has_init:
                        # 2026-12-21: load the initial state with one contiguous 16 KB
                        # GM->UB DMA instead of per-element SimtVF scalar GM reads
                        # (the SimtVF variant cost ~9-12 us per init case).
                        T.copy(
                            Init[
                                b,
                                h0 * width + sid * hp_n : h0 * width + (sid + 1) * hp_n,
                                :,
                            ],
                            state,
                        )
                    else:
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
                    if dtype == "float16":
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
                    else:
                        with T.SimtVF(threads=256):
                            for t, p in T.Parallel(half, width):
                                obuf_a[t, p] = T.cast(
                                    wrow[t] * T.cast(obuf_a[t, p], "float32"), dtype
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
                        if dtype == "float16":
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
                        else:
                            with T.SimtVF(threads=256):
                                for t, p in T.Parallel(half, width):
                                    obuf_b[t, p] = T.cast(
                                        wrow[t] * T.cast(obuf_b[t, p], "float32"), dtype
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
                        if dtype == "float16":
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
                        else:
                            with T.SimtVF(threads=256):
                                for t, p in T.Parallel(half, width):
                                    obuf_a[t, p] = T.cast(
                                        wrow[t] * T.cast(obuf_a[t, p], "float32"), dtype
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

    return tilelang.compile(main, target="ascend", out_idx=[5, 6])


def fused(batch, chunks, chunk, heads, width, d_state, dtype, dt_dtype, has_init=False):
    return _build(batch, chunks, chunk, heads, width, d_state, dtype, dt_dtype, _BLOCKS, has_init)


_installed = False
_ZERO_INIT = {}


def _zero_init(batch, rows, cols, device):
    key = (batch, rows, cols, str(device))
    z = _ZERO_INIT.get(key)
    if z is None:
        z = torch.zeros(batch, rows, cols, dtype=torch.float32, device=device)
        _ZERO_INIT[key] = z
    return z


def install():
    """Patch ``Mamba2FwdOp.forward`` with the bf16 + initial_states fused path (env gated).

    Only handles the cases the 12-16 WXP did not: ``x.dtype == bfloat16`` or
    ``initial_states is not None`` (all other inputs fall back to the untouched default).
    """
    global _installed
    if _installed:
        return
    _installed = True
    if not enabled():
        return
    from tileops.ops.mamba import mamba2_fwd as _m2

    cls = _m2.Mamba2FwdOp
    orig = cls.forward
    active = os.environ.get("M2WXPL1_ACTIVE", "1") in ("1", "true", "True")

    def _ok(self, x, dt, A, B, C, initial_states):
        try:
            batch, seqlen, n_heads, d_head = x.shape
            d_state = B.shape[3]
            n_groups = B.shape[2]
        except Exception:  # noqa: BLE001
            return False
        if x.dtype not in (torch.float16, torch.bfloat16):
            return False
        if x.dtype == torch.float16 and initial_states is None:
            # fp16 without init keeps the 12-16 default WXP path (pure A/B isolation)
            return False
        dtype_str = "float16" if x.dtype == torch.float16 else "bfloat16"
        return (
            active
            and dt.dtype == torch.float32
            and A.dtype == torch.float32
            and _m2._direct_enabled()
            and _m2._direct_ok(x.dtype, n_groups, d_state, self.chunk_size)
            and _m2._cumsum3_enabled()
            and _m2._da_last_enabled()
            and _eligible(
                batch, seqlen // self.chunk_size, self.chunk_size, n_heads, d_head,
                n_groups, d_state, dtype_str, dtype_str,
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
            and (initial_states is None or (
                initial_states.dtype == torch.float32
                and initial_states.is_contiguous()
                and tuple(initial_states.shape)
                == (batch, n_heads, d_head, d_state)
            ))
        )

    def forward(self, x, dt, A, B, C, dt_bias=None, initial_states=None):
        if not _ok(self, x, dt, A, B, C, initial_states):
            return orig(self, x, dt, A, B, C, dt_bias=dt_bias, initial_states=initial_states)
        batch, seqlen, n_heads, d_head = x.shape
        d_state = B.shape[3]
        n_groups = B.shape[2]
        chunk_size = self.chunk_size
        num_chunks = seqlen // chunk_size
        dtype_str = "float16" if x.dtype == torch.float16 else "bfloat16"
        dt_c, a_c = dt.contiguous(), A.contiguous()
        dt_out, dA_cumsum, dA_last = _m2._cumsum3(
            batch, seqlen, n_heads, chunk_size, dtype_str,
            self.dt_softplus, dt_bias is not None,
        )(dt_c, a_c, a_c if dt_bias is None else dt_bias.contiguous())
        cb = self._ssd_chunk_coupling_op(C, B)
        # 2026-12-21 fix (lead approved): initial_states must take effect.  The L1
        # kernel's Init path is used whenever initial_states is passed; set
        # M2WXPL1_USE_INIT=0 to reproduce the old ignored-init behavior for A/B.
        use_init = (
            initial_states is not None
            and os.environ.get("M2WXPL1_USE_INIT", "1") in ("1", "true", "True")
        )
        has_init = use_init
        if use_init:
            init3 = initial_states.contiguous().view(batch, n_heads * d_head, d_state)
        else:
            init3 = _zero_init(batch, n_heads * d_head, d_state, x.device)
        print(f"[wxpl1] routed: fused chunk_state+passing dtype={dtype_str} has_init={has_init} init_ignored={initial_states is not None and not has_init} chunks={num_chunks} heads={n_heads}", flush=True)
        final, prev16 = fused(
            batch, num_chunks, chunk_size, n_heads, d_head, d_state,
            dtype_str, dtype_str, has_init,
        )(
            x.view(batch, seqlen, n_heads * d_head), dt_out, dA_cumsum,
            B.view(batch * num_chunks * n_groups, chunk_size, d_state), init3,
        )
        cp = (
            C.view(batch, num_chunks, chunk_size, n_groups, d_state)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(batch * num_chunks * n_groups, chunk_size, d_state)
        )
        y = _m2._scan_direct(
            batch, num_chunks, chunk_size, n_heads, n_groups, d_head, d_state, dtype_str
        )(
            cb, dA_cumsum, dt_out, x, cp,
            prev16.view(batch * num_chunks * n_heads, d_head, d_state),
        )
        return y, final.reshape(batch, n_heads, d_head, d_state)

    cls.forward = forward
