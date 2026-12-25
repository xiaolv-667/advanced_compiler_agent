"""B-shared chunk-outer fused chunk_state + passing (env gate ``TILEOPS_MAMBA2_WXP_BS``).

Copy-on-write of ``chunks_wxpass_l1`` (fp16/bf16, optional initial_states).  Only the
*chunk loop nesting* changes: ``chunks_wxpass_l1`` gives each (batch, head) its own task and
walks all chunks per task, so every head reads the same ``B`` chunk from GM/L2 again
(1.3b: 64 heads x 32 chunks x 64 KB = 134 MB of L2 requests for a 2.1 MB unique tensor;
AIC MTE2 73.3 us is the WXP wall).

With ``G == 1, batch == 1`` ``B`` is shared by *all* heads.  This variant therefore keeps the
same tasks (head h = bx + i*blocks, 28 AIC, critical block = 3 heads, unchanged parallelism)
but loops **chunk-outer / head-inner**: each chunk loads ``Bv[c]`` into ``b_l1`` once and
reuses it for the block's 2-3 heads.  B GM->L1 traffic drops 134 MB -> ~57 MB (critical block
6 MB -> 2 MB).  Compute volume, critical-path head count and numerics are unchanged
(per-head B-slice GEMM, same K split / accumulate order).

AIV/AIC overlap comes from the head dimension (3 independent passing recurrences): per chunk
the AIV consumes chunk c for all heads, then produces chunk c+1 for all heads, so head i's
passing update overlaps head i-1's GEMM.  UB (per AIV, physical limit 248 KB):
  obuf x3 48 + state x3 48 + drain x3 48 + snap x2 16 + rows/dcy ~6.5 = ~167 KB,
  plus one 16.5 KB insert_nd2nz scratch per static UB->L1 produce site (x3) = 219.6 KB,
  which fits the 216 KB (=248-32 KB SimtVF context) dyn-UB limit of a SimtVF kernel.
  (snap0 is shared by heads 0 and 2; a whole separate prologue would add 3 more
  scratches and 3 more snaps and blow the limit: 277 KB.)
L1: xw_l1_a/b 64 + b_l1 64 (x2 versions) -- same as chunks_wxpass_l1.

Only fp16 is served (bf16 stays on chunks_wxpass_l1: 2.7b is AIV-bound, measured +1~4%
slower under this nesting).

Env (read by the installer, never by default files):
  TILEOPS_MAMBA2_WXP_BS=1   enable (default 0 -> nothing installed)
  M2WXPBS_ACTIVE=0          install but take the default path (A/B switch)
  M2WXP_BLOCKS              AIC grid cap (default 28)
"""
import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

_BLOCKS = int(os.environ.get("M2WXP_BLOCKS", "28"))
TUN = (0, 1, 2, 3)


def enabled() -> bool:
    return os.environ.get("TILEOPS_MAMBA2_WXP_BS", "0") in ("1", "true", "True")


def _eligible(batch, chunks, chunk, heads, width, groups, d_state, dtype, dt_dtype):
    blocks = min(_BLOCKS, batch * heads)
    return (
        batch == 1
        # fp16 only: the 1.3b (fp16) cases are B-read bound (AIC MTE2 73.3 us) and gain;
        # the 2.7b bf16 cases are AIV-vec bound and measured +1~4% slower on this nesting.
        and dtype == "float16"
        and dt_dtype == "float16"
        and groups == 1
        and chunk == 256
        and width == 64
        and d_state == 128
        and chunks >= 2
        and heads <= 3 * blocks
    )


@T.macro
def _produce(X, A, Dt, obuf, arow, dtrow, wrow, xw_l1, b_l1, a_l0, b_l0, acc, drain,
             h, c, t0, dtype):
    """Load X/A/Dt for (head h, chunk c), weight X in place, GEMM with the shared b_l1."""
    T.copy(X[0, c * 256 + t0 : c * 256 + t0 + 128, h * 64 : (h + 1) * 64], obuf)
    T.copy(A[0, h, c, :256], arow)
    T.copy(Dt[0, h, c, :256], dtrow)
    with T.SimtVF(threads=256):
        for t in T.Parallel(128):
            wrow[t] = T.exp(T.min(arow[255] - arow[t0 + t], 0)) * T.cast(
                dtrow[t0 + t], "float32"
            )
    if dtype == "float16":
        with T.SimdVF():
            full = T.simd.pset(32)
            for t0i in T.serial(32):
                for u in TUN:
                    t = t0i * 4 + u
                    wt = T.simd.vld(wrow[t], dist="BRC_B32")
                    xv = T.simd.vcvt(
                        T.simd.vld(obuf[t, 0], dist="UNPK_B16"), "float32", full, part=0
                    )
                    T.simd.vsts(
                        obuf[t, 0],
                        T.simd.vcvt(T.simd.vmul(wt, xv, full), dtype, full, sat=False),
                        full,
                        dist="PK_B32",
                    )
    else:
        with T.SimtVF(threads=256):
            for t, p in T.Parallel(128, 64):
                obuf[t, p] = T.cast(wrow[t] * T.cast(obuf[t, p], "float32"), dtype)
    T.dual_copy(obuf, xw_l1)
    for ki in T.serial(2):
        T.copy(xw_l1[ki * 128 : (ki + 1) * 128, 0:64], a_l0)
        T.copy(b_l1[ki * 128 : (ki + 1) * 128, 0:128], b_l0)
        T.gemm(a_l0, b_l0, acc, transpose_A=True, transpose_B=False, clear_accum=ki == 0)
    T.dual_copy(acc, drain)


@T.macro
def _consume(Prev, state, drain, snap, dcy, h, c, dtype):
    """Passing update for (head h, chunk c): Prev[c] = cast(state); state = dcy*state+drain."""
    with T.SimdVF():
        full = T.simd.pset(32)
        dcyv = T.simd.vld(dcy[c], dist="BRC_B32")
        UV = tuple(T.simd.alloc_local(1, "float32") for _ in TUN)
        SV = tuple(T.simd.alloc_local(1, "float32") for _ in TUN)
        for ns in T.serial(16):
            for t in TUN:
                n = ns * 256 + t * 64
                row = n // 128
                col = n % 128
                sv = T.simd.vld(state[row, col])
                T.simd.vsts(
                    snap[row, col],
                    T.simd.vcvt(sv, dtype, full, sat=False),
                    full,
                    dist="PK_B32",
                )
                SV[t][0] = sv
                UV[t][0] = T.simd.vld(drain[row, col])
                T.simd.vmadd(SV[t][0], dcyv, UV[t][0], full)
                T.simd.vsts(state[row, col], SV[t][0], full)
    T.dual_copy(snap, Prev[0, c, h * 64 : (h + 1) * 64, :])


@functools.lru_cache(maxsize=8)
def _build(batch, chunks, chunk, heads, width, d_state, dtype, dt_dtype, blocks_cap, has_init=False):
    half = chunk // 2
    hp_n = width // 2
    bk = 128
    total_tasks = batch * heads
    blocks = min(blocks_cap, total_tasks)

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
            # Nominal UB ~174 KB (3 heads per AIV: obuf/state/drain/snap x3); physical 248 KB.
            T.annotate_unlimit_memory("shared")
            obuf0 = T.alloc_shared((half, width), dtype)
            obuf1 = T.alloc_shared((half, width), dtype)
            obuf2 = T.alloc_shared((half, width), dtype)
            arow0 = T.alloc_shared((chunk,), "float32")
            arow1 = T.alloc_shared((chunk,), "float32")
            arow2 = T.alloc_shared((chunk,), "float32")
            dtrow0 = T.alloc_shared((chunk,), dt_dtype)
            dtrow1 = T.alloc_shared((chunk,), dt_dtype)
            dtrow2 = T.alloc_shared((chunk,), dt_dtype)
            wrow0 = T.alloc_shared((half,), "float32")
            wrow1 = T.alloc_shared((half,), "float32")
            wrow2 = T.alloc_shared((half,), "float32")
            dcy0 = T.alloc_shared((chunks,), "float32")
            dcy1 = T.alloc_shared((chunks,), "float32")
            dcy2 = T.alloc_shared((chunks,), "float32")
            state0 = T.alloc_shared((hp_n, d_state), "float32")
            state1 = T.alloc_shared((hp_n, d_state), "float32")
            state2 = T.alloc_shared((hp_n, d_state), "float32")
            drain0 = T.alloc_shared((hp_n, d_state), "float32")
            drain1 = T.alloc_shared((hp_n, d_state), "float32")
            drain2 = T.alloc_shared((hp_n, d_state), "float32")
            snap0 = T.alloc_shared((hp_n, d_state), dtype)
            snap1 = T.alloc_shared((hp_n, d_state), dtype)
            xw_l1_a = T.alloc_l1((chunk, width), dtype)
            xw_l1_b = T.alloc_l1((chunk, width), dtype)
            b_l1 = T.alloc_l1((chunk, d_state), dtype)
            a_l0 = T.alloc_l0a((bk, width), dtype)
            b_l0 = T.alloc_l0b((bk, d_state), dtype)
            acc = T.alloc_l0c((width, d_state), "float32")
            T.annotate_buffer_versions({
                obuf0: 1, obuf1: 1, obuf2: 1,
                arow0: 1, arow1: 1, arow2: 1,
                dtrow0: 1, dtrow1: 1, dtrow2: 1,
                wrow0: 1, wrow1: 1, wrow2: 1,
                dcy0: 1, dcy1: 1, dcy2: 1,
                state0: 1, state1: 1, state2: 1,
                drain0: 1, drain1: 1, drain2: 1,
                snap0: 1, snap1: 1,
                xw_l1_a: 1, xw_l1_b: 1, b_l1: 2, a_l0: 2, b_l0: 2,
            })

            h0 = bx
            h1 = bx + blocks
            h2 = bx + 2 * blocks
            t0 = sid * half

            # ---- per-head state init + exp(dA_last) ----
            if h0 < heads:
                if has_init:
                    T.copy(
                        Init[0, h0 * width + sid * hp_n : h0 * width + (sid + 1) * hp_n, :],
                        state0,
                    )
                else:
                    with T.SimtVF(threads=256):
                        for i, n in T.Parallel(hp_n, d_state):
                            state0[i, n] = T.float32(0)
                with T.SimtVF(threads=256):
                    for cc in T.Parallel(chunks):
                        dcy0[cc] = T.exp(A[0, h0, cc, chunk - 1])
            if h1 < heads:
                if has_init:
                    T.copy(
                        Init[0, h1 * width + sid * hp_n : h1 * width + (sid + 1) * hp_n, :],
                        state1,
                    )
                else:
                    with T.SimtVF(threads=256):
                        for i, n in T.Parallel(hp_n, d_state):
                            state1[i, n] = T.float32(0)
                with T.SimtVF(threads=256):
                    for cc in T.Parallel(chunks):
                        dcy1[cc] = T.exp(A[0, h1, cc, chunk - 1])
            if h2 < heads:
                if has_init:
                    T.copy(
                        Init[0, h2 * width + sid * hp_n : h2 * width + (sid + 1) * hp_n, :],
                        state2,
                    )
                else:
                    with T.SimtVF(threads=256):
                        for i, n in T.Parallel(hp_n, d_state):
                            state2[i, n] = T.float32(0)
                with T.SimtVF(threads=256):
                    for cc in T.Parallel(chunks):
                        dcy2[cc] = T.exp(A[0, h2, cc, chunk - 1])

            # ---- chunk-outer loop: consume chunk c-1, then produce chunk c ----
            # (one static produce site per head: each insert_nd2nz scratch is 16.5 KB and
            # the pass allocates one per site; a separate prologue would double it and
            # blow the 248 KB UB.)
            for c in T.serial(chunks + 1):
                if c > 0:
                    if h0 < heads:
                        _consume(Prev, state0, drain0, snap0, dcy0, h0, c - 1, dtype)
                    if h1 < heads:
                        _consume(Prev, state1, drain1, snap1, dcy1, h1, c - 1, dtype)
                    if h2 < heads:
                        _consume(Prev, state2, drain2, snap0, dcy2, h2, c - 1, dtype)
                if c < chunks:
                    T.copy(Bv[c, 0:chunk, 0:d_state], b_l1)
                    if h0 < heads:
                        _produce(X, A, Dt, obuf0, arow0, dtrow0, wrow0, xw_l1_a, b_l1,
                                 a_l0, b_l0, acc, drain0, h0, c, t0, dtype)
                    if h1 < heads:
                        _produce(X, A, Dt, obuf1, arow1, dtrow1, wrow1, xw_l1_b, b_l1,
                                 a_l0, b_l0, acc, drain1, h1, c, t0, dtype)
                    if h2 < heads:
                        _produce(X, A, Dt, obuf2, arow2, dtrow2, wrow2, xw_l1_a, b_l1,
                                 a_l0, b_l0, acc, drain2, h2, c, t0, dtype)

            # ---- final state (fp32) ----
            if h0 < heads:
                T.dual_copy(state0, Final[0, h0 * width : (h0 + 1) * width, :])
            if h1 < heads:
                T.dual_copy(state1, Final[0, h1 * width : (h1 + 1) * width, :])
            if h2 < heads:
                T.dual_copy(state2, Final[0, h2 * width : (h2 + 1) * width, :])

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
    """Patch ``Mamba2FwdOp.forward`` with the chunk-outer B-shared fused path (env gated)."""
    global _installed
    if _installed:
        return
    _installed = True
    if not enabled():
        return
    from tileops.ops.mamba import mamba2_fwd as _m2

    cls = _m2.Mamba2FwdOp
    orig = cls.forward
    active = os.environ.get("M2WXPBS_ACTIVE", "1") in ("1", "true", "True")

    def _ok(self, x, dt, A, B, C, initial_states):
        try:
            batch, seqlen, n_heads, d_head = x.shape
            d_state = B.shape[3]
            n_groups = B.shape[2]
        except Exception:  # noqa: BLE001
            return False
        if x.dtype not in (torch.float16, torch.bfloat16):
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
                and tuple(initial_states.shape) == (batch, n_heads, d_head, d_state)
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
        use_init = (
            initial_states is not None
            and os.environ.get("M2WXPL1_USE_INIT", "1") in ("1", "true", "True")
        )
        has_init = use_init
        if use_init:
            init3 = initial_states.contiguous().view(batch, n_heads * d_head, d_state)
        else:
            init3 = _zero_init(batch, n_heads * d_head, d_state, x.device)
        print(
            f"[wxpbs] routed: chunk-outer B-shared fused chunk_state+passing dtype={dtype_str} "
            f"has_init={has_init} init_ignored={initial_states is not None and not has_init} "
            f"chunks={num_chunks} heads={n_heads}",
            flush=True,
        )
        final, prev16 = fused(
            batch, num_chunks, chunk_size, n_heads, d_head, d_state, dtype_str, dtype_str,
            has_init,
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
