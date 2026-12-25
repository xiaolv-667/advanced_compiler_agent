"""CCFUSE2: fused cumsum+coupling with the cumsum softplus moved from SimtVF to SimdVF.

Copy-on-write of ``chunks_cumsum_coupling`` (default file untouched).  Only the AIV
cumsum input stage changes: for staged head tiles (heads % tile_h == 0) and softplus=True,
the scalar ``logf(1+expf(min(v,20)))`` pass is replaced by one SimdVF using the *same*
instruction sequence that selective_scan_v4js proved bit-identical to the SimtVF scalar
path (vmins -> vexp -> vadds -> vln -> vcmps -> vsel).  ``raw`` is (chunk, tile_h) while
``values/dt`` are (tile_h, chunk), so a ``vgather2`` with a prebuilt per-lane index
``i*tile_h`` transposes on load; no explicit 8x8 transpose buffer is needed.
Prefix scan / Last / D,Y stores / coupling AIC/AIV work are unchanged.

Env (read by the installer / wire, never by default files):
  TILEOPS_MAMBA2_CCFUSE2=1  enable (default 0)
  M2CCF2_ACTIVE=0           install but fall back (A/B switch)
"""
import functools
import math
import os

import tilelang
import tilelang.ascend.language as T


def enabled() -> bool:
    return os.environ.get("TILEOPS_MAMBA2_CCFUSE2", "0") in ("1", "true", "True")


@functools.lru_cache(maxsize=16)
def cumsum_coupling(batch, length, heads, chunk, dtype, bias, softplus,
                    q, n, bcg, tile_h=8, blocks_max=28):
    assert q % 64 == 0 and n == 128 and dtype in ("float16", "bfloat16")
    chunks = length // chunk
    assert length == chunks * chunk and chunks > 0
    tile_h = min(tile_h, heads)
    staged_inputs = heads % tile_h == 0 and heads % 8 == 0
    groups = (heads + tile_h - 1) // tile_h
    stages = (chunk - 1).bit_length()
    bm = 64
    mt = q // bm
    tiles = mt * (mt + 1) // 2
    blocks = min(blocks_max, bcg * tiles)
    odtype = dtype
    promote = dtype == "bfloat16"
    lower = 0.0
    upper = float("inf")
    nwork = batch * chunks * groups
    aiv = 2 * blocks

    def triangle_row(index):
        row = T.int32(0)
        for candidate in range(1, mt):
            row = T.if_then_else(index >= candidate * (candidate + 1) // 2, candidate, row)
        return row

    @T.prim_func
    def main(
        X: T.Tensor((batch, length, heads), "float32"),
        A: T.Tensor((heads,), "float32"),
        Bias: T.Tensor((heads,), "float32"),
        C: T.Tensor((bcg, q, n), dtype),
        B: T.Tensor((bcg, q, n), dtype),
        D: T.Tensor((batch, heads, chunks, chunk), dtype),
        Y: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Last: T.Tensor((batch, heads, chunks), "float32"),
        CB: T.Tensor((bcg, q // bm, q, bm), odtype),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            half = bm // 2
            # ---------------- coupling buffers ----------------
            c16 = T.alloc_shared((half, n), dtype)
            b16 = T.alloc_shared((half, n), dtype)
            c32 = T.alloc_shared((half, n), "float32")
            b32 = T.alloc_shared((half, n), "float32")
            a_l1 = T.alloc_l1((bm, n), "float32" if promote else dtype)
            bb_l1 = T.alloc_l1((bm, n), "float32" if promote else dtype)
            a0 = T.alloc_l0a((bm, n), "float32" if promote else dtype)
            b0 = T.alloc_l0b((bm, n), "float32" if promote else dtype)
            acc = T.alloc_l0c((bm, bm), "float32")
            dr = T.alloc_shared((half, bm), "float32")
            out16 = T.alloc_shared((half, bm), odtype)
            # ---------------- cumsum buffers ----------------
            values = T.alloc_shared((tile_h, chunk), "float32")
            scratch = T.alloc_shared((tile_h, chunk), "float32")
            dt = T.alloc_shared((tile_h, chunk), dtype)
            raw = T.alloc_shared((chunk, tile_h), "float32")
            scales = T.alloc_shared((tile_h,), "float32")
            biases = T.alloc_shared((tile_h,), "float32")
            idx = T.alloc_shared((64,), "uint32")

            with T.SimtVF(threads=256):
                for i in T.Parallel(64):
                    idx[i] = T.cast(i * tile_h, "uint32")
            csteps = (bcg * tiles + blocks - 1) // blocks
            nrounds = (nwork + aiv - 1) // aiv
            for step in T.serial(max(csteps, nrounds)):
                # ---- coupling first half: AIV load/promote -> L1, AIC GEMM ----
                if step < csteps:
                    work = step * blocks + bx
                    if work < bcg * tiles:
                        item = work // tiles
                        tile_id = work % tiles
                        rt = triangle_row(tile_id)
                        sb = tile_id - rt * (rt + 1) // 2
                        row = rt * bm
                        col = sb * bm
                        # each AIV loads its 32-row half of the C and B tiles
                        T.copy(C[item, row + sid * half : row + sid * half + half, 0:n], c16)
                        T.copy(B[item, col + sid * half : col + sid * half + half, 0:n], b16)
                        if promote:
                            with T.SimtVF(threads=256):
                                for i, d in T.Parallel(half, n):
                                    c32[i, d] = T.cast(c16[i, d], "float32")
                                    b32[i, d] = T.cast(b16[i, d], "float32")
                            T.dual_copy(c32, a_l1)
                            T.dual_copy(b32, bb_l1)
                        else:
                            T.dual_copy(c16, a_l1)
                            T.dual_copy(b16, bb_l1)
                        T.copy(a_l1, a0)
                        T.copy(bb_l1, b0)
                        T.gemm(a0, b0, acc, transpose_B=True, clear_accum=True)
                # ---- AIV-only cumsum round, inside the AIC GEMM window ----
                if step < nrounds:
                    work_c = step * aiv + bx * 2 + sid
                    if work_c < nwork:
                        b = work_c // (chunks * groups)
                        c = work_c // groups % chunks
                        h0 = work_c % groups * tile_h
                        # Stage regular head tiles once; avoid three scalar GM reads
                        # per element. Irregular head tails retain the guarded gather.
                        if staged_inputs:
                            T.copy(X[b, c * chunk : (c + 1) * chunk, h0 : h0 + tile_h], raw)
                            T.copy(A[h0 : h0 + tile_h], scales)
                            if bias:
                                T.copy(Bias[h0 : h0 + tile_h], biases)
                        if staged_inputs and softplus and chunk % 64 == 0:
                            # SimdVF softplus, bit-identical to the scalar logf/expf form
                            # (same sequence validated in selective_scan_v4js).  raw is
                            # (chunk, tile_h); vgather2 with idx=l*tile_h transposes.
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                zero = T.simd.vdup(T.float32(0), "float32")
                                idxv = T.simd.vld(idx[0])
                                for h in T.serial(tile_h):
                                    scv = T.simd.vld(scales[h], dist="BRC_B32")
                                    if bias:
                                        bv = T.simd.vld(biases[h], dist="BRC_B32")
                                    for seg in T.serial(chunk // 64):
                                        v = T.simd.vgather2(raw[seg * 64, h], idxv)
                                        if bias:
                                            v = T.simd.vadd(v, bv, full)
                                        vmin = T.simd.vmins(v, T.float32(20), full)
                                        lg = T.simd.vln(
                                            T.simd.vadds(
                                                T.simd.vexp(vmin, full), T.float32(1), full
                                            ),
                                            full,
                                        )
                                        msk = T.simd.vcmps(v, T.float32(20), full, op="gt")
                                        v = T.simd.vsel(v, lg, msk)
                                        v = T.simd.vmax(v, zero, full)
                                        T.simd.vsts(
                                            dt[h, seg * 64],
                                            T.simd.vcvt(v, dtype, full, sat=False),
                                            full,
                                            dist="PK_B32",
                                        )
                                        T.simd.vsts(
                                            values[h, seg * 64],
                                            T.simd.vmul(v, scv, full),
                                            full,
                                        )
                        else:
                            with T.SimtVF(threads=256):
                                for t, h in T.Parallel(chunk, tile_h):
                                    if h0 + h < heads:
                                        v = raw[t, h] if staged_inputs else X[b, c * chunk + t, h0 + h]
                                        if bias:
                                            v = v + (biases[h] if staged_inputs else Bias[h0 + h])
                                        if softplus:
                                            v = T.if_then_else(v > 20, v, T.log(1 + T.exp(T.min(v, 20))))
                                        v = T.max(v, lower)
                                        if math.isfinite(upper):
                                            v = T.min(v, upper)
                                        dt[h, t] = T.cast(v, dtype)
                                        values[h, t] = v * (scales[h] if staged_inputs else A[h0 + h])
                        if chunk % 64 == 0:
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                index = T.simd.vci(T.int32(0), "int32")
                                zero_i = T.simd.vdup(T.int32(0), "int32")
                                zero = T.simd.vdup(T.float32(0), "float32")
                                for h in T.serial(tile_h):
                                    carry = T.simd.alloc_local(1, "float32")
                                    carry[0] = zero
                                    for segment in T.serial(chunk // 64):
                                        prefix = T.simd.alloc_local(1, "float32")
                                        prefix[0] = T.simd.vld(values[h, segment * 64])
                                        for shift in T.unroll(6):
                                            active = T.simd.vcmps(
                                                index, T.int32(1 << shift), mask, op="ge"
                                            )
                                            earlier = T.simd.vmax(
                                                T.simd.vsub(
                                                    index,
                                                    T.simd.vdup(T.int32(1 << shift), "int32"),
                                                    mask,
                                                ),
                                                zero_i,
                                                mask,
                                            )
                                            contribution = T.simd.vsel(
                                                T.simd.vselr(prefix[0], earlier), zero, active
                                            )
                                            prefix[0] = T.simd.vadd(prefix[0], contribution, mask)
                                        prefix[0] = T.simd.vadd(prefix[0], carry[0], mask)
                                        T.simd.vsts(values[h, segment * 64], prefix[0], mask)
                                        carry[0] = T.simd.vselr(
                                            prefix[0], T.simd.vdup(T.int32(63), "int32")
                                        )
                        else:
                            for level in T.unroll(stages):
                                with T.SimtVF(threads=256):
                                    for h, t in T.Parallel(tile_h, chunk):
                                        if level % 2 == 0:
                                            scratch[h, t] = values[h, t] + T.if_then_else(
                                                t >= (1 << level),
                                                values[h, T.max(0, t - (1 << level))],
                                                0,
                                            )
                                        else:
                                            values[h, t] = scratch[h, t] + T.if_then_else(
                                                t >= (1 << level),
                                                scratch[h, T.max(0, t - (1 << level))],
                                                0,
                                            )
                        valid_heads = T.min(tile_h, heads - h0)
                        T.copy(dt[:valid_heads, :], D[b, h0 : h0 + valid_heads, c, :])
                        if chunk % 64 == 0 or stages % 2 == 0:
                            with T.SimtVF(threads=256):
                                for h in T.Parallel(tile_h):
                                    if h0 + h < heads:
                                        Last[b, h0 + h, c] = values[h, chunk - 1]
                            T.copy(values[:valid_heads, :], Y[b, h0 : h0 + valid_heads, c, :])
                        else:
                            with T.SimtVF(threads=256):
                                for h in T.Parallel(tile_h):
                                    if h0 + h < heads:
                                        Last[b, h0 + h, c] = scratch[h, chunk - 1]
                            T.copy(scratch[:valid_heads, :], Y[b, h0 : h0 + valid_heads, c, :])
                # ---- coupling second half: AIC drain + AIV mask/cast/store ----
                if step < csteps:
                    work = step * blocks + bx
                    if work < bcg * tiles:
                        item = work // tiles
                        tile_id = work % tiles
                        rt = triangle_row(tile_id)
                        sb = tile_id - rt * (rt + 1) // 2
                        row = rt * bm
                        T.dual_copy(acc, dr)
                        # causal mask (same 64-lane vcvt as _causal_mask) + cast
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            cols = T.simd.vci(T.int32(0), "int32")
                            zero = T.simd.vdup(T.float32(0), "float32")
                            for i in T.serial(half):
                                lim = T.if_then_else(
                                    sb == rt, sid * half + i, bm - 1
                                )
                                keep = T.simd.vcmps(cols, lim, full, op="le")
                                value = T.simd.vsel(
                                    T.simd.vld(dr[i, 0]), zero, keep
                                )
                                narrowed = T.simd.vcvt(
                                    value, odtype, full, sat=False
                                )
                                T.simd.vsts(out16[i, 0], narrowed, full, dist="PK_B32")
                        T.dual_copy(out16, CB[item, sb, row : row + bm, 0:bm])

    # All tensors are inputs: the op already holds the cumsum output tensors (the stub
    # allocated them), so the fused kernel writes them in place -> no extra copies.
    return tilelang.compile(main, target="ascend", out_idx=[])


# ---------------------------------------------------------------- op wiring ----
# The op module runs `_cumsum3(...)` then `self._ssd_chunk_coupling_op(C, B)`.
# `install()` turns the first into a stub that allocates the three cumsum outputs
# and stashes its inputs; the coupling patch then launches the fused kernel and
# returns CB.  Anything not matching the eligible shapes falls back to the two
# untouched kernels.
_pending = {"state": None}
_installed = False


def _shape_ok(b, c, q, g, n, dtype):
    return dtype in ("float16", "bfloat16") and g == 1 and q == 256 and n == 128


def install():
    global _installed
    if _installed:
        return
    _installed = True
    if not enabled():
        return
    import torch

    from tileops.kernels.ascend.mamba import chunks as _ch
    from tileops.kernels.ascend.mamba import cumsum_v3
    from tileops.ops.mamba import mamba2_fwd as _op

    cls = _ch.AscendSSDChunkCouplingKernel
    orig_forward = cls.forward  # chunks_g2w_l3b's patched forward (installed earlier)
    active = os.environ.get("M2CCF_ACTIVE", "1") in ("1", "true", "True")

    def _run_standalone_cumsum(st):
        # used when the following coupling call is not eligible
        k = cumsum_v3.cumsum3(
            st["batch"], st["seqlen"], st["heads"], st["chunk"], st["dtype"],
            st["bias"], st["softplus"], 0.0, float("inf"), 8, 56,
        )
        out = k(st["dt"], st["A"], st["Bias"])
        for dst, src in zip(st["outs"], out):
            dst.copy_(src)
        torch.npu.synchronize()

    def _cumsum3_stub(batch, seqlen, heads, chunk, dtype_str, softplus, has_bias):
        dt_cls = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_str]
        device = torch.npu.current_device()

        def launch(dt, A, bias):
            outs = (
                torch.empty(batch, heads, seqlen // chunk, chunk, dtype=dt_cls, device=f"npu:{device}"),
                torch.empty(batch, heads, seqlen // chunk, chunk, dtype=torch.float32, device=f"npu:{device}"),
                torch.empty(batch, heads, seqlen // chunk, dtype=torch.float32, device=f"npu:{device}"),
            )
            _pending["state"] = {
                "batch": batch, "seqlen": seqlen, "heads": heads, "chunk": chunk,
                "dtype": dtype_str, "softplus": bool(softplus), "bias": bool(has_bias),
                "dt": dt, "A": A, "Bias": bias, "outs": outs,
            }
            return outs

        return launch

    def forward(self, C_mat, B_mat):
        b, c, q, g, n = self._shape
        dtype = "float16" if C_mat.dtype == torch.float16 else "bfloat16"
        st = _pending["state"]
        _pending["state"] = None
        eligible = (
            active
            and C_mat.dtype in (torch.float16, torch.bfloat16)
            and _shape_ok(b, c, q, g, n, dtype)
            and st is not None
            and _shape_ok(
                st["batch"], st["seqlen"] // st["chunk"], st["chunk"], g, n, st["dtype"]
            )
            and st["batch"] == b and st["chunk"] == q
        )
        if not eligible:
            if st is not None:
                _run_standalone_cumsum(st)
            return orig_forward(self, C_mat, B_mat)
        cp = C_mat.view(self._shape).permute(0, 1, 3, 2, 4).contiguous().view(b * c * g, q, n)
        bp = B_mat.view(self._shape).permute(0, 1, 3, 2, 4).contiguous().view(b * c * g, q, n)
        out_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
        cb = torch.empty(b * c * g, q // 64, q, 64, dtype=out_dtype, device=C_mat.device)
        cumsum_coupling(
            st["batch"], st["seqlen"], st["heads"], st["chunk"], st["dtype"],
            st["bias"], st["softplus"], q, n, b * c * g,
        )(st["dt"], st["A"], st["Bias"], cp, bp, *st["outs"], cb)
        print(
            f"[ccfuse2] routed: fused cumsum+coupling dtype={dtype} bcg={b * c * g} "
            f"q={q} n={n} heads={st['heads']} chunks={c} bias={st['bias']} "
            f"softplus={st['softplus']}",
            flush=True,
        )
        return cb.view(b, c, g, q, q)

    cls.forward = forward
    _op._cumsum3 = _cumsum3_stub
    _op._cumsum3.cache_clear = lambda: None  # not an lru_cache anymore
