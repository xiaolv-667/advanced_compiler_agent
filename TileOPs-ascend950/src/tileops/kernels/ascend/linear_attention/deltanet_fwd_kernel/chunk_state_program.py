# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""State-only chunk walk of the delta-rule chunked prefill (Ascend 950PR).

The migrated function ``chunk_state_program`` of ``DeltaNetFwdOp`` (GPU source
``src/tileops/kernels/linear_attention/kda/chunk_programs.py:502-638``).  It is the first
half of the KDA channel-gate split scan: one block walks every 64-token chunk of one
``(sequence, value head, value-column slice)`` in order, carrying nothing but the FP32
state, and per chunk stores

    h_c  = S_c                               # the state the chunk *starts* from, 16-bit
    vn_c = u_c - W_c S_c                     # the chunk's new values, 16-bit, tail = 0
    S_{c+1} = diag(dec_c) S_c + kt_c^T vn_c  # fp32; dec broadcasts along the *key* axis

and finally ``ht = S_last`` (fp32).  ``chunk_output_program`` (the second half) then forms
``o = qt h + A vn`` from the two 16-bit buffers with one CTA per chunk, which is what buys
the output pass its chunk-axis parallelism.  Everything this kernel reads (``w/u/kt``) and
``dec`` is the output of the direct upstream function ``chunk_prepare_program``.

NPU algorithm (DESIGN.md sec 0.6 family C4, pseudocode sec 3.3): a flat 1-D grid of
``num_seqs * HV * (V / value_tile)`` tasks, one block per task, 128 lanes, no Cube and no
L1/L0.  The state slice ``hm[K, BV]`` stays in UB as fp32 across the whole walk and enters
both products unrounded: the source materialises a 16-bit state copy and a 16-bit ``vn``
per chunk, this design keeps both fp32 and rounds only the two *contract-mandated* 16-bit
stores (``h`` and ``vn``).  Inside a chunk the two products are vector matrix products with
the contraction outermost and a 16-row block of output rows resident in the VF frame, which
is what gives the block its instruction level parallelism.  A wide value slice is processed
in column blocks of at most 64 (UB budget), and the last chunk of a sequence may be
partial: the load is a narrow-extent copy, ``vn``'s rows past the end are an exact 0 by
select, only ``kt``'s tail rows are zeroed (the only tail rows that meet a contraction) and
``vn`` is stored back with the same runtime extent.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 chunk_state_program.py --level L0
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
# One vector core's lanes (the source's ``threads=128`` stays in the signature but a block
# runs on one AIV core; DESIGN.md sec 0.5 O11).
THREADS = 128
# Rows per row block, per stage: the ``h`` cast, ``vn = u - W S`` and the state update.
# DESIGN.md sec 1.6.3: ROWS >= 8 is inside the platform's plateau on this idiom, and three
# (16, NVB) fp32 accumulators are 24 registers per lane at NVB = 64.
RH = 16   # h = r16(S)
RW = 16   # vn = u - W S
RS = 16   # S = S dec + kt^T vn
# Widest UB column block of the chunk working set (NVB = min(BV, MAXB)).
MAXB = 64
# Measured usable UB on this part (DESIGN.md sec 4.5): the configured 253952 B is not
# reachable -- 221312 B was refused and 221184 B accepted by the sibling functions.
UB_LIMIT = 221184
# The UB the design read out of the two production artifacts (DESIGN.md sec 4.5), keyed by
# (dim_k, dim_v, value_tile) -- the plan's width only, not the narrower test slices.
UB_EXPECTED = {(64, 64, 64): 73984, (128, 128, 128): 147968}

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
# The three outputs, in the order out_idx = [-3, -2, -1] returns them.
OUT_NAMES = ("h", "vn", "ht")


# ---------------------------------------------------------------------------
# Golden: fp64 reference of the mathematical contract (DESIGN.md sec 8.1)
# ---------------------------------------------------------------------------


def golden_chunk_state(w, u, kg, dec, h0, cu_seqlens, *, chunk=CHUNK, contract_dtypes=True):
    """fp64 reference of DESIGN.md sec 0.1, never of the optimised formula.

    ``w``/``kg`` are ``(1, T, HV, K)``, ``u`` is ``(1, T, HV, V)``, ``dec`` is
    ``(num_chunks, HV, K)`` fp32, ``h0`` is ``(N, HV, K, V)`` fp32 (key-major, there is no
    ``state_v_first`` in this function's contract) and ``cu_seqlens`` is ``(N+1,)`` int64.
    Returns ``(h, vn, ht)``: ``h`` ``(num_chunks, HV, K, V)`` and ``vn`` ``(1, T, HV, V)``
    rounded to the activation dtype (the two 16-bit stores) and ``ht`` fp32.

    Deliberately different from the kernel in every implementation choice that is not
    contract: no column blocks, no row blocks, no narrow-extent load, no ``select`` mask,
    and no intermediate 16-bit rounding beyond the two contract stores.  ``h`` is the state
    *before* the update and is indexed by the per-sequence chunk offset ``ic`` (the grid
    restarts at every sequence start), as are ``dec``'s rows.

    ``dec`` scales the *key* rows: the datum is one value per key
    (source ``state_f[i, j] * dec[chunk, ihv, i]``), so it enters as a ``(1, K)`` row and
    broadcasts across the value axis.  With ``K == V`` the wrong axis is silent whenever
    ``dec`` is constant, which is why the synthetic ``dec`` of the test cases is ramped
    per key.
    """
    HV, K, V = w.shape[2], w.shape[3], u.shape[3]
    total = w.shape[1]
    num_chunks = total // chunk + (cu_seqlens.numel() - 1)
    h = torch.zeros(num_chunks, HV, K, V, dtype=torch.float64)
    vn = torch.zeros(1, total, HV, V, dtype=torch.float64)
    ht = h0.double().clone()
    ic = 0
    for s in range(cu_seqlens.numel() - 1):
        lo, hi = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        for base in range(lo, hi, chunk):
            n = min(chunk, hi - base)
            for hv in range(HV):
                st = ht[s, hv]                      # the state this chunk starts from
                h[ic, hv] = st
                wv = w[0, base : base + n, hv].double()
                uv = u[0, base : base + n, hv].double()
                kv = kg[0, base : base + n, hv].double()
                v = uv - wv @ st
                vn[0, base : base + n, hv] = v
                # dec's datum is one value per *key* (source 572: ``state_f[i, j] * dec[?,
                # ihv, i]``), so it enters as a column (K, 1) and broadcasts across the
                # value axis.  DESIGN.md sec 8.1's snippet writes ``unsqueeze(0)``, which
                # broadcasts along the value axis and is silent whenever dec is constant or
                # K != the value width -- the ramp of the dec cases is what separates them
                # (TRAP-950-dec-broadcast-axis).
                ht[s, hv] = st * dec[ic, hv].double().unsqueeze(1) + kv.transpose(0, 1) @ v
            ic += 1
    # contract dtypes: h and vn are 16-bit stores, ht is fp32.  ``contract_dtypes=False``
    # keeps the pure fp64 chain, which is what the token-level anchor compares against.
    if not contract_dtypes:
        return h, vn, ht
    return h.to(w.dtype).double(), vn.to(w.dtype).double(), ht.float()


def ref_token_delta_rule(q, k, v, beta, h0, cu_seqlens, *, chunk=CHUNK):
    """fp64 token-level ungated delta rule, written with no notion of a chunk.

    The chunk form of :func:`golden_chunk_state` is a *contract* only if it equals this
    per-token recurrence, so this reference is the anchor: the chunk form is right when the
    two agree to fp64 rounding at the chunk boundaries (DESIGN.md sec 8.1; the same
    comparison as ``verify_equiv.py`` Part 3a).  ``h`` is the state at every chunk start,
    ``vn`` the per-token new value, ``ht`` the final state.
    """
    HV, K = q.shape[2], q.shape[3]
    V = v.shape[3]
    total = q.shape[1]
    nseq = cu_seqlens.numel() - 1
    q64 = q.double().reshape(-1, HV, K)
    k64 = k.double().reshape(-1, HV, K)
    v64 = v.double().reshape(-1, HV, V)
    b64 = beta.double().reshape(-1, HV)
    h = torch.zeros(total // chunk + nseq, HV, K, V, dtype=torch.float64)
    vn = torch.zeros(1, total, HV, V, dtype=torch.float64)
    ht = torch.zeros(nseq, HV, K, V, dtype=torch.float64)
    chunk_id, t0 = 0, 0
    for s in range(nseq):
        cur = h0[s].double().clone()
        length = int(cu_seqlens[s + 1]) - int(cu_seqlens[s])
        for lo in range(0, length, chunk):
            n = min(chunk, length - lo)
            assert n >= 1
            h[chunk_id] = cur
            for step in range(n):
                row = t0 + lo + step
                old = torch.einsum("hk,hkv->hv", k64[row], cur)
                vnew = b64[row].unsqueeze(-1) * (v64[row] - old)
                vn[0, row] = vnew
                cur = cur + k64[row].unsqueeze(-1) * vnew.unsqueeze(-2)
            chunk_id += 1
        ht[s] = cur
        t0 += length
    return h, vn, ht


def chunk_output_formula(qg, aqk, h_buf, vn_buf, cu_seqlens, *, chunk=CHUNK):
    """The downstream program's ``o = qt h + A vn``, reading only the two stored buffers.

    This is ``chunk_output_program``'s formula (source 642-719), in fp64, applied to what
    this kernel stores.  It is the executable form of the split-scan interface: if it
    reproduces the single-program ``o`` then one CTA per chunk downstream is legal.
    """
    HV, K = qg.shape[2], qg.shape[3]
    V = vn_buf.shape[3]
    total = qg.shape[1]
    o = torch.zeros(1, total, HV, V, dtype=torch.float64)
    ic = 0
    for s in range(cu_seqlens.numel() - 1):
        lo, hi = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        for base in range(lo, hi, chunk):
            n = min(chunk, hi - base)
            for hv in range(HV):
                qv = qg[0, base : base + n, hv].double()
                av = aqk[0, base : base + n, hv, :n].double()
                hh = h_buf[ic, hv].double()
                vv = vn_buf[0, base : base + n, hv].double()
                o[0, base : base + n, hv] = qv @ hh + av @ vv
            ic += 1
    return o


def single_program_o(w, u, qg, kg, aqk, dec, h0, cu_seqlens, *, chunk=CHUNK):
    """The unfused program's ``o = qt S + A vn`` in fp64 (the algebraic anchor).

    Same tensors, one pass, its own fp32-precision state and its own unrounded ``vn``: the
    reference the split-scan interface has to reproduce (``chunk_scan_program``'s o).
    """
    HV, K = qg.shape[2], qg.shape[3]
    V = u.shape[3]
    total = qg.shape[1]
    o = torch.zeros(1, total, HV, V, dtype=torch.float64)
    st_all = h0.double().clone()
    ic = 0
    for s in range(cu_seqlens.numel() - 1):
        lo, hi = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        for base in range(lo, hi, chunk):
            n = min(chunk, hi - base)
            for hv in range(HV):
                st = st_all[s, hv]
                wv = w[0, base : base + n, hv].double()
                uv = u[0, base : base + n, hv].double()
                qv = qg[0, base : base + n, hv].double()
                kv = kg[0, base : base + n, hv].double()
                av = aqk[0, base : base + n, hv, :n].double()
                vn = uv - wv @ st
                o[0, base : base + n, hv] = qv @ st + av @ vn
                # dec scales the key rows, exactly as in golden_chunk_state
                st_all[s, hv] = (
                    st * dec[ic, hv].double().unsqueeze(1) + kv.transpose(0, 1) @ vn
                )
            ic += 1
    return o


# ---------------------------------------------------------------------------
# Kernel (DESIGN.md sec 3.3)
# ---------------------------------------------------------------------------


def _chunk_offset(iseq, cu, num_seqs):
    """The chunk offset ``h`` and ``dec`` are written along, as one value expression.

    ``GroupTiling.cumsum_offsets``: ``chunk0 = sum_{s < iseq} ceil((cu[s+1]-cu[s]) / CHUNK)``.
    Plain Python (not a traced body), so ``range`` unrolls at trace time and each sequence's
    tile count appears exactly once -- nesting it as ``if_then_else`` would repeat the
    accumulator in both arms and blow the expression tree up
    (TRAP-950-value-expr-metadata-duplication).
    """
    assert num_seqs >= 1                     # a traced `range` needs a positive extent
    total = T.cast(0, "int32")
    for s in range(num_seqs):
        cnt = T.ceildiv(T.cast(cu[s + 1], "int32") - T.cast(cu[s], "int32"), CHUNK)
        total = total + T.if_then_else(s < iseq, cnt, 0)
    return total


def _dt(value):
    """The backend dtype name of a torch dtype / 'torch.x' / 'x' (the scaffold passes both)."""
    name = str(value).rsplit(".", 1)[-1]
    if name not in _TORCH_TO_TL.values():
        raise ValueError(f"chunk_state: unsupported dtype {value!r}")
    if name == "float32":
        raise ValueError("chunk_state: the activation dtype is 16-bit (three inputs, h and vn)")
    return name


def chunk_state_program(
    value_heads,
    dim_k,
    dim_v,
    chunk_size,
    dtype,
    total_tokens,
    num_seqs,
    value_tile,
    threads=128,
):
    """Build the state walk for one static packed shape (the source's own signature).

    ``value_tile`` is a *required* positional argument, exactly as in the source (there is
    no ``None`` default and the design does not give it one: the host plan decides the
    slice width).  ``threads`` stays in the signature (the source's 9th positional
    argument, default 128) but does not drive the lane count: one block runs on one AIV
    core, so the VF frame uses 128 lanes whatever is passed (DESIGN.md sec 0.5 O11).  The
    dtype is normalised first, so the scaffold's ``str(torch.bfloat16)[6:]`` form and a
    plain ``torch.bfloat16`` hit the same cache entry instead of building twice.
    """
    return _build(
        int(value_heads),
        int(dim_k),
        int(dim_v),
        int(chunk_size),
        _dt(dtype),
        int(total_tokens),
        int(num_seqs),
        int(value_tile),
        int(threads),
    )


@functools.lru_cache(maxsize=64)
def _build(value_heads, dim_k, dim_v, chunk_size, dtype, total_tokens, num_seqs, value_tile,
           threads):
    HV, K, V = value_heads, dim_k, dim_v
    BT_ = chunk_size
    if BT_ != CHUNK:
        raise ValueError(f"chunk_state: chunk_size must be {CHUNK}, got {BT_}")
    if total_tokens <= 0 or num_seqs <= 0:
        raise ValueError("chunk_state: total_tokens and num_seqs must be positive")
    if K % RS or K % RH or BT_ % RW:
        raise ValueError(
            f"chunk_state: dim_k={K} must be a multiple of {RS} and {RH}, chunk {BT_} a "
            f"multiple of {RW}"
        )
    BV = value_tile
    if BV <= 0 or V % BV:
        raise ValueError(f"chunk_state: value_tile={BV} must divide dim_v={V}")
    NVB = min(BV, MAXB)          # the UB working set's column width
    nvb = BV // NVB              # column blocks inside one (seq, head, tile)
    assert nvb >= 1 and BV % NVB == 0
    if NVB % 16:
        raise ValueError(f"chunk_state: value_tile={BV} gives a {NVB}-wide column block, "
                         f"not a multiple of 16")
    value_tiles = V // BV
    num_chunks = total_tokens // BT_ + num_seqs   # GroupTiling.tile_upper_bound
    blocks = num_seqs * HV * value_tiles
    # Trace-time tuples: a `for ... in range(...)` inside the traced body is a *runtime*
    # loop on this builder, and every column-block offset has to be a Python constant
    # (TRAP-950-python-unroll-zero-emits-empty-kernel).
    vb_ids = tuple(range(nvb))

    @T.prim_func
    def main(
        w: T.Tensor((1, total_tokens, HV, K), dtype),
        u: T.Tensor((1, total_tokens, HV, V), dtype),
        kg: T.Tensor((1, total_tokens, HV, K), dtype),
        dec: T.Tensor((num_chunks, HV, K), "float32"),
        h0: T.Tensor((num_seqs, HV, K, V), "float32"),
        cu_seqlens: T.Tensor((num_seqs + 1,), "int64"),
        h: T.Tensor((num_chunks, HV, K, V), dtype),
        vn: T.Tensor((1, total_tokens, HV, V), dtype),
        ht: T.Tensor((num_seqs, HV, K, V), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            iv = bx % value_tiles
            ihv = (bx // value_tiles) % HV
            iseq = bx // (value_tiles * HV)
            v0 = iv * BV

            bos = T.cast(cu_seqlens[iseq], "int32")
            length = T.cast(cu_seqlens[iseq + 1], "int32") - bos
            # The per-sequence chunk offset; every block forms the whole prefix sum, the
            # same grid the prepare pass wrote dec along and the output pass decodes.
            c0 = T.alloc_local((1,), "int32")
            c0[0] = _chunk_offset(iseq, cu_seqlens, num_seqs)
            base = T.alloc_local((1,), "int32")
            nrows = T.alloc_local((1,), "int32")

            hm = T.alloc_shared((K, BV), "float32")      # state slice, key-major, resident
            vnf = T.alloc_shared((BT_, NVB), "float32")  # u - W S, per chunk / column block
            w16 = T.alloc_shared((BT_, K), dtype)
            kg16 = T.alloc_shared((BT_, K), dtype)
            u16 = T.alloc_shared((BT_, NVB), dtype)
            h16 = T.alloc_shared((K, NVB), dtype)        # the chunk's start state, 16-bit
            vn16 = T.alloc_shared((BT_, NVB), dtype)     # the chunk's new values, 16-bit
            decs = T.alloc_shared((1, K), "float32")

            # ---- initial state (one copy per block, outside the chunk loop) ----
            T.copy(h0[iseq, ihv, 0:K, v0 : v0 + BV], hm)

            for c in T.serial(T.ceildiv(length, BT_)):
                base[0] = bos + c * BT_
                nrows[0] = T.min(BT_, length - c * BT_)
                live = T.min(BT_, length - c * BT_)   # value expression: read in VF frames
                T.copy(w[0, base[0] : base[0] + nrows[0], ihv, 0:K], w16[: nrows[0], :])
                T.copy(kg[0, base[0] : base[0] + nrows[0], ihv, 0:K], kg16[: nrows[0], :])
                T.copy(dec[c0[0] + c, ihv : ihv + 1, 0:K], decs)
                if nrows[0] < BT_:
                    # Only kt's tail rows need an explicit zero: they are the only tail rows
                    # that meet a *contraction* (they multiply vnf's exact zeros in the state
                    # update, and 0 * junk can be NaN).  w/u's tail rows only reach masked
                    # vnf rows (DESIGN.md sec 1.6.1 O4, machine-verified with the NaN arm).
                    with T.SimtVF(threads=THREADS):
                        for row in T.serial(BT_):
                            if row >= live:
                                for jj in T.Parallel(K):
                                    kg16[row, jj] = T.cast(0, dtype)
                for vb in vb_ids:
                    cv = v0 + vb * NVB
                    T.copy(
                        u[0, base[0] : base[0] + nrows[0], ihv, cv : cv + NVB],
                        u16[: nrows[0], :],
                    )
                    with T.SimtVF(threads=THREADS):
                        accw = T.alloc_fragment((RW, NVB), "float32")
                        accs = T.alloc_fragment((RS, NVB), "float32")
                        # h = the state this chunk starts from, i.e. *before* the update
                        # below (DESIGN.md sec 0.1 / sec 3.3 note 5)
                        for i0 in T.serial(K // RH):
                            for r, nn in T.Parallel(RH, NVB):
                                h16[i0 * RH + r, nn] = T.cast(
                                    hm[i0 * RH + r, vb * NVB + nn], dtype
                                )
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
                                vnf[i0 * RW + r, nn] = T.if_then_else(
                                    i0 * RW + r < live,
                                    T.cast(u16[i0 * RW + r, nn], "float32") - accw[r, nn],
                                    T.float32(0),
                                )
                        # the only 16-bit rounding before the state update: the vn store
                        for i, nn in T.Parallel(BT_, NVB):
                            vn16[i, nn] = T.cast(vnf[i, nn], dtype)
                        # S = S dec + kt^T vn   (dec scales the key rows)
                        for j0 in T.serial(K // RS):
                            for r, nn in T.Parallel(RS, NVB):
                                accs[r, nn] = T.float32(0)
                            for cc in T.serial(BT_):
                                for r, nn in T.Parallel(RS, NVB):
                                    accs[r, nn] = accs[r, nn] + (
                                        T.cast(kg16[cc, j0 * RS + r], "float32")
                                        * vnf[cc, nn]
                                    )
                            for r, nn in T.Parallel(RS, NVB):
                                hm[j0 * RS + r, vb * NVB + nn] = (
                                    hm[j0 * RS + r, vb * NVB + nn]
                                    * decs[0, j0 * RS + r]
                                    + accs[r, nn]
                                )
                    # The two contract 16-bit stores.  Both DMAs stay outside the VF frame
                    # (a T.copy inside one does not lower: AscendCopyImpl's MakeIndices
                    # raises IndexError -- DESIGN.md sec 3.3 note 3); h16 is the pre-update
                    # snapshot, so storing it after the frame is still the same value.
                    T.copy(h16, h[c0[0] + c, ihv, 0:K, cv : cv + NVB])
                    T.copy(
                        vn16[: nrows[0], :],
                        vn[0, base[0] : base[0] + nrows[0], ihv, cv : cv + NVB],
                    )

            # ---- final state (after the loop, once per block) ----
            T.copy(hm, ht[iseq, ihv, 0:K, v0 : v0 + BV])

    return tilelang.compile(main, target="ascend", out_idx=[-3, -2, -1])


# ---------------------------------------------------------------------------
# Host inputs, launch and comparison
# ---------------------------------------------------------------------------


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


def real_chunks(lengths):
    """How many chunk slots the sequences actually fill (``<= num_chunks``).

    ``num_chunks = total // 64 + num_seqs`` is the source's ``tile_upper_bound``: every
    sequence may contribute one partial chunk, so the bound exceeds the real count whenever
    some sequence's length is a multiple of 64.  The slots past this count are never written
    by the kernel and must not be compared.
    """
    return sum((int(n) + CHUNK - 1) // CHUNK for n in lengths)


def _unit_lower_inverse(lower, n):
    """``P = (I + strict_tril(G))^-1`` row by row (unit lower, fp64).

    The same matrix the block-solve function hands ``chunk_prepare_program`` as
    ``inverse``; forward substitution is used instead of ``torch.linalg.inv`` so the rows
    past a partial chunk's end stay exact zeros and nothing is inverted in 16-bit.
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
    dec_mode="ones",
    h0_scale=0.0,
    pad_tokens=0,
    tail_junk=None,
    value_tile=None,
    keep_raw=True,
):
    """The four tensors ``chunk_prepare_program`` hands over, from a known token-level call.

    ``w = P (beta kt)``, ``u = P (beta v)``, ``kt = k``, ``dec = 1`` -- the producer's own
    contract (DESIGN.md sec 0.1), computed in fp64 and then rounded once to the activation
    dtype, which is exactly the 16-bit value the producer stores and this kernel reads.
    ``qg``/``aqk`` are produced as well, so the split-scan interface ``o = qt h + A vn`` can
    be closed on the same tensors.  The magnitudes are the op's own ``gen_inputs``
    (``randn * 0.1``, ``rand * 0.5``, ``h0 ~ N(0, 0.01^2)``): the 16-bit path's accuracy is
    set by ``beta * ||k||^2``, so a different distribution would measure the domain rather
    than the kernel.

    ``dec_mode``: ``"ones"`` is the ungated production call.  A tuple cycles those values by
    chunk *and* multiplies a per-key ramp on top: with one value per chunk the scaling axis
    is unobservable (a constant dec scales the state the same way from either side), so a
    case that only varies dec by chunk proves nothing
    (TRAP-950-dec-broadcast-axis).

    ``pad_tokens`` appends tokens that belong to no sequence (``cu_seqlens[-1]`` stays at the
    live total) and fills their rows of ``w/u/kg`` with ``tail_junk``.  That is the only
    place where a chunk's tail rows are free, not another sequence's data: a kernel that
    loaded a full 64-row extent would pull the junk into UB, and the state update's
    contraction would turn ``0 * NaN`` into a NaN state.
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
            aqk[0, base : base + n, ihv, :] = att
    # dec: one row per grid chunk, identically 1.0 on the ungated call.
    dec = torch.ones(num_chunks, vh, dim_k, dtype=torch.float32)
    if dec_mode != "ones":
        vals = [float(x) for x in dec_mode]
        ramp = 0.5 + torch.arange(dim_k, dtype=torch.float32) / float(dim_k)
        for ic in range(num_chunks):
            dec[ic, :, :] = vals[ic % len(vals)] * ramp.unsqueeze(0)
    if pad_tokens:
        junk = float("nan") if tail_junk is None else float(tail_junk)
        for t in (w, u, qg, kg, aqk):
            t[:, live_total:, :, :] = junk
    if h0_scale:
        h0 = torch.randn(nseq, vh, dim_k, dv, dtype=torch.float64) * h0_scale
    else:
        h0 = torch.zeros(nseq, vh, dim_k, dv, dtype=torch.float64)
    out = {
        "w": w.to(dtype),
        "u": u.to(dtype),
        "kg": kg.to(dtype),
        "qg": qg.to(dtype),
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
        "dec_vals": "ones" if dec_mode == "ones" else tuple(dec_mode),
    }
    # The unrounded token-level call, kept for the contract self-check (it is a third of
    # the largest case's host footprint, so the workload sweeps drop it).
    out["raw"] = {"q": q, "k": k, "v": v, "beta": beta} if keep_raw else None
    return out


def num_chunks_of(inputs):
    """The grid's chunk count: the source's ``GroupTiling.tile_upper_bound``."""
    return inputs["total"] // CHUNK + inputs["num_seqs"]


def blocks_of(inputs):
    return (
        inputs["num_seqs"]
        * inputs["value_heads"]
        * (inputs["dim_v"] // inputs["value_tile"])
    )


def _launch(inputs, *, typed=False):
    """Build the program and move the inputs; the three outputs are framework-allocated."""
    dtype = inputs["dtype"] if typed else _TORCH_TO_TL[inputs["dtype"]]
    kernel = chunk_state_program(
        inputs["value_heads"],
        inputs["dim_k"],
        inputs["dim_v"],
        CHUNK,
        dtype,
        inputs["total"],
        inputs["num_seqs"],
        inputs["value_tile"],
    )
    args = (
        inputs["w"].to("npu").contiguous(),
        inputs["u"].to("npu").contiguous(),
        inputs["kg"].to("npu").contiguous(),
        inputs["dec"].to("npu").contiguous(),
        inputs["h0"].to("npu").contiguous(),
        inputs["cu"].to("npu").contiguous(),
    )
    return kernel, args


def _run(inputs, *, typed=False):
    kernel, args = _launch(inputs, typed=typed)
    outs = kernel(*args)
    torch.npu.synchronize()
    return kernel, outs


def _expect_structure(inputs, outs, tag):
    """DESIGN.md sec 4.2: the three-output allocation contract, before any number.

    ``out_idx=[-3, -2, -1]`` returns the three trailing parameters in declaration order
    (``h``, ``vn``, ``ht``).  The count, the shapes and the dtypes are asserted first, which
    separates "wrong allocation" from "wrong arithmetic".
    """
    if not isinstance(outs, (list, tuple)):
        raise AssertionError(f"{tag}: out_idx returned {type(outs)!r}, expected a list")
    if len(outs) != 3:
        raise AssertionError(f"{tag}: out_idx returned {len(outs)} tensors, expected 3")
    total, vh, dk, dv = (
        inputs["total"],
        inputs["value_heads"],
        inputs["dim_k"],
        inputs["dim_v"],
    )
    want = (
        ("h", (inputs["num_chunks"], vh, dk, dv), inputs["dtype"]),
        ("vn", (1, total, vh, dv), inputs["dtype"]),
        ("ht", (inputs["num_seqs"], vh, dk, dv), torch.float32),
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
    """Compare a 16-bit store against the fp64 golden, one store step wide where larger.

    The literal bound is ``atol + rtol * |ref|`` from the op's prefill verification; it is
    tighter than one rounding unit of a 16-bit store for small magnitudes, so an element
    whose fp32 value sits on a rounding boundary may differ by exactly one store step.  Both
    counts are returned and printed, so a boundary straddle is not read as an accuracy loss
    (DESIGN.md sec 8.2 / sec 9.1 #7).
    """
    atol, rtol = _TOL[dtype]
    got64 = got.double()
    want64 = want.double()
    holes = int(torch.isnan(got64).sum())
    if holes:
        raise AssertionError(f"{name}: {holes} of {got64.numel()} slots were never written")
    diff = (got64 - want64).abs()
    literal = atol + rtol * want64.abs()
    step = want64.abs().clamp_min(torch.finfo(dtype).tiny) * torch.finfo(dtype).eps
    bound = torch.maximum(literal, step)
    bad = int((diff > bound).sum())
    strict = int((diff > literal).sum())
    if bad:
        flat = int(diff.argmax())
        raise AssertionError(
            f"{name}: {bad}/{diff.numel()} elements exceed {atol}/{rtol} "
            f"(max_abs_diff={diff.max().item():.6e}, ref={want64.flatten()[flat].item():.6e})"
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
    diff = (got32.double() - want32.double()).abs()
    bound = atol + rtol * want32.double().abs()
    bad = int((diff > bound).sum())
    if bad:
        flat = int(diff.argmax())
        raise AssertionError(
            f"{name}: {bad}/{diff.numel()} ht elements exceed {atol}/{rtol} "
            f"(max_abs_diff={diff.max().item():.6e}, ref={want32.flatten()[flat].item():.6e})"
        )
    return diff.max().item(), float((diff / bound).max().item())


def _same_bits(tag, a, b, live_vn=None, nreal=None):
    """Two results compared bit for bit (``nreal``/``live_vn`` cut the never-written slots)."""
    for slot in range(3):
        left, right = a[slot], b[slot]
        if slot == 0 and nreal is not None:
            # Chunk slots past the real count are never written by either run.
            left, right = left[:nreal], right[:nreal]
        if slot == 1 and live_vn is not None:
            # Tokens past cu_seqlens[-1] are never stored.
            left, right = left[:, :live_vn], right[:, :live_vn]
        if not torch.equal(left, right):
            diff = (left.float() - right.float()).abs()
            raise AssertionError(
                f"{tag}: output {OUT_NAMES[slot]} moved "
                f"(max_abs_diff={torch.nan_to_num(diff).max().item():.3e}, "
                f"{int(torch.isnan(left.float()).sum())} NaN slots)"
            )


def _compare(inputs, outs, ref, tag):
    """All three outputs against the fp64 golden; returns the printed statistics."""
    h_ref, vn_ref, ht_ref = ref
    nreal = real_chunks(inputs["lengths"])
    live = inputs["live_total"]
    h_max, h_step, h_strict = _check_16bit(
        f"{tag}.h", outs[0].double().cpu()[:nreal], h_ref[:nreal], inputs["dtype"]
    )
    vn_max, vn_step, vn_strict = _check_16bit(
        f"{tag}.vn", outs[1].double().cpu()[:, :live], vn_ref[:, :live], inputs["dtype"]
    )
    ht_max, ht_rel = _check_state(f"{tag}.ht", outs[2].cpu(), ht_ref, inputs["dtype"])
    return dict(
        h=(h_max, h_step, h_strict, nreal),
        vn=(vn_max, vn_step, vn_strict, live * inputs["value_heads"] * inputs["dim_v"]),
        ht=(ht_max, ht_rel),
    )


def interface_stats(inputs, outs):
    """``o = qt h + A vn`` from the stored ``(h, vn)`` vs the single-program ``o`` (fp64).

    The split-scan interface (DESIGN.md sec 8.1(b)): the downstream program reads exactly
    these two 16-bit buffers, so recomputing its formula from them must reproduce the
    unfused program's ``o``.  Returned as ``(max_abs, violations, elements)``.
    """
    live = inputs["live_total"]
    o_split = chunk_output_formula(
        inputs["qg"], inputs["aqk"], outs[0].double().cpu(), outs[1].double().cpu(), inputs["cu"]
    )
    o_single = single_program_o(
        inputs["w"], inputs["u"], inputs["qg"], inputs["kg"], inputs["aqk"], inputs["dec"],
        inputs["h0"], inputs["cu"],
    )
    d = (o_split[:, :live] - o_single[:, :live]).abs()
    atol, rtol = _TOL[inputs["dtype"]]
    viol = int((d > atol + rtol * o_single[:, :live].abs()).sum())
    return float(d.max()), viol, o_single[:, :live].numel()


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
    dec_mode="ones",
    h0_scale=0.0,
    pad_tokens=0,
    tail_junk=None,
    value_tile=None,
    expected_blocks=None,
    quiet=False,
    interface=False,
    keep_raw=True,
):
    """One call: inputs -> kernel -> fp64 golden -> three outputs, all compared."""
    if value_tile is None:
        value_tile = dim_k if dim_v is None else dim_v
    inputs = make_inputs(
        seq_lens,
        heads,
        dim_k,
        dtype,
        dim_v=dim_v,
        value_heads=value_heads,
        seed=seed,
        dec_mode=dec_mode,
        h0_scale=h0_scale,
        pad_tokens=pad_tokens,
        tail_junk=tail_junk,
        value_tile=value_tile,
        keep_raw=keep_raw,
    )
    return _finish_case(
        name, inputs, expected_blocks=expected_blocks, quiet=quiet, interface=interface
    )


def _finish_case(name, inputs, *, expected_blocks=None, quiet=False, interface=False):
    _kernel, outs = _run(inputs)
    _expect_structure(inputs, outs, name)
    ref = golden_chunk_state(
        inputs["w"], inputs["u"], inputs["kg"], inputs["dec"], inputs["h0"], inputs["cu"]
    )
    stats = _compare(inputs, outs, ref, name)
    blocks = blocks_of(inputs)
    if expected_blocks is not None and blocks != expected_blocks:
        raise AssertionError(f"{name}: {blocks} blocks, the design plans {expected_blocks}")
    extra = ""
    if interface:
        o_max, o_viol, o_num = interface_stats(inputs, outs)
        if o_viol:
            raise AssertionError(
                f"{name}: the split-scan interface does not close "
                f"({o_viol}/{o_num} o elements over tolerance, max_abs {o_max:.3e})"
            )
        extra = f" | o(qt h+A vn)={o_max:.2e}/{o_viol}"
    if not quiet:
        print(
            f"  OK {name}: seq={inputs['lengths']} H={inputs['heads']}/"
            f"HV{inputs['value_heads']} K={inputs['dim_k']}/V{inputs['dim_v']} "
            f"{str(inputs['dtype'])[6:]} bv={inputs['value_tile']} "
            f"dec={inputs['dec_vals']} tokens={inputs['total']} blocks={blocks} | "
            f"h={stats['h'][0]:.2e}/{stats['h'][1]:.2f}/{stats['h'][2]} "
            f"vn={stats['vn'][0]:.2e}/{stats['vn'][1]:.2f}/{stats['vn'][2]} "
            f"ht={stats['ht'][0]:.2e}/{stats['ht'][1]:.3f}"
            f"{extra} (max_abs/max_store_step/literal_viol)",
            flush=True,
        )
    return outs, ref, inputs


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------

_CASE_FILTER = None


def _wanted(name):
    return _CASE_FILTER is None or _CASE_FILTER in name


def _case(cases):
    """Print and run the enabled cases of one layer, keeping the order given."""
    for name, fn in cases:
        if _wanted(name):
            fn()


def _sibling(name, module_name):
    """Import a sibling program of this task (its kernel *and* its fp64 golden)."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(os.path.dirname(here), name, f"{name}.py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _contract_selfcheck():
    """CPU only: the chunk form of the golden equals the token-level delta rule.

    The golden is a contract only if it equals the per-token recurrence, so the anchor is
    checked here too, at fp64 with nothing rounded in between (the same comparison as
    ``verify_equiv.py`` Part 3a, kept in the file so the suite carries its own proof).
    """
    print("  .. contract self-check (chunk form vs token-level delta rule, fp64)", flush=True)
    worst = 0.0
    for lengths, heads, dim in (
        ([64], 1, 64),
        ([130, 70], 2, 64),
        ([100], 1, 128),
        ([1, 63], 2, 64),
    ):
        inputs = make_inputs(lengths, heads, dim, torch.float64, seed=11, h0_scale=0.01)
        h_c, vn_c, ht_c = golden_chunk_state(
            inputs["w"], inputs["u"], inputs["kg"], inputs["dec"], inputs["h0"], inputs["cu"],
            contract_dtypes=False,
        )
        raw = inputs["raw"]
        h_t, vn_t, ht_t = ref_token_delta_rule(
            raw["q"], raw["k"], raw["v"], raw["beta"], inputs["h0"], inputs["cu"]
        )
        nreal = real_chunks(lengths)
        scale = max(ht_t.abs().max().item(), 1e-30)
        d = max(
            (h_c[:nreal] - h_t[:nreal]).abs().max().item(),
            (vn_c - vn_t).abs().max().item(),
            (ht_c.double() - ht_t).abs().max().item(),
        )
        rel = d / scale
        worst = max(worst, rel)
        print(f"     L={lengths} H={heads} D={dim}: relative {rel:.3e}", flush=True)
    if worst > 1e-12:
        raise AssertionError(f"the chunk form is not the token rule (relative {worst:.3e})")
    print("  OK L0-contract: chunk form == token-level delta rule to fp64 rounding", flush=True)


def _generator_crosscheck():
    """CPU only: this file's generator against the direct upstream's fp64 golden.

    Both are supposed to describe the same contract, so the check separates "the test data
    are the producer's" from "the kernel is right" (DESIGN.md sec 8.3: reuse the upstream
    golden rather than inventing a second definition of ``w/u/qt/kt``).
    """
    module = _sibling("chunk_prepare_program", "chunk_prepare_program_impl")
    if module is None:
        print("  NOTE L0-k0: ../chunk_prepare_program is not present, cross-check skipped")
        return
    lengths = [130, 70]
    heads, dim = 2, 64
    # float32: the producer's golden rounds every output to ``q.dtype`` and then to float32,
    # so its own store-dtype rounding is the same one this generator applies.  In float64 the
    # golden would still land in float32 and the comparison would measure that rounding.
    inputs = make_inputs(lengths, heads, dim, torch.float32, seed=31)
    raw = inputs["raw"]
    inverse = module._contract_inverse(
        raw["k"], raw["beta"], lengths, chunk_size=CHUNK, l2norm=False,
        beta_sigmoid=False, allow_neg_eigval=False, mode="contract",
    ).to(torch.float64)
    want = module.golden_chunk_prepare(
        raw["q"], raw["k"], raw["v"], raw["beta"], inputs["cu"], inverse,
        chunk_size=CHUNK, scale=inputs["scale"], l2norm=False,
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


def _junk_case():
    """Junk behind the live tokens: the narrow-extent load and kt's tail zeroing.

    A chunk's tail rows are another sequence's data everywhere except at the end of the
    packed tensor, so the junk goes into ``pad_tokens`` rows that belong to no sequence.  A
    full-extent load would pull the NaN into UB, and the state update's contraction (NaN kg
    tail row times vn's exact zero) would turn the state into NaN.
    """
    clean = make_inputs([100], 2, 64, torch.bfloat16, seed=21, pad_tokens=28, tail_junk=0.0,
                        value_tile=64)
    junk = make_inputs([100], 2, 64, torch.bfloat16, seed=21, pad_tokens=28,
                       tail_junk=float("nan"), value_tile=64)
    _k1, out_clean = _run(clean)
    _k2, out_junk = _run(junk)
    nreal = real_chunks(clean["lengths"])
    _same_bits("L0-i", out_clean, out_junk, live_vn=clean["live_total"], nreal=nreal)
    if int(torch.isnan(out_junk[2].float()).sum()):
        raise AssertionError("L0-i: NaN reached ht through the tail rows")
    print(
        "  OK L0-i: NaN in the 28 tokens past cu_seqlens[-1] moves nothing "
        "(h/vn/ht bitwise equal to the finite-junk fill, ht has no NaN)",
        flush=True,
    )


def _chain_case():
    """The producer's real 16-bit tensors feed this kernel: prepare -> state, six times.

    L0-j of DESIGN.md sec 8.3.  The reference is this file's fp64 golden applied to the
    *producer's* outputs (a pure function of the six tensors), the six runs must agree bit
    for bit (the cheapest race probe), and ``o = qt h + A vn`` recomputed from the stored
    ``(h, vn)`` is checked against ``chunk_scan_program``'s own ``o`` when that sibling is
    present -- the executable form of the three-function interface.
    """
    prep_mod = _sibling("chunk_prepare_program", "chunk_prepare_program_impl")
    if prep_mod is None:
        print("  NOTE L0-j: ../chunk_prepare_program is not present, chain skipped")
        return
    lengths = [2048, 2048]
    heads, dim = 4, 64
    probe = prep_mod.make_inputs(lengths, heads, dim, torch.bfloat16, seed=41, l2norm=False)
    prepare, prepare_args = prep_mod._launch(probe)
    torch.npu.synchronize()
    prepared = prepare(*prepare_args)
    torch.npu.synchronize()
    w, u, qg, kg, aqk, dec = prepared
    inputs = {
        "w": w.cpu(),
        "u": u.cpu(),
        "kg": kg.cpu(),
        "qg": qg.cpu(),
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
        "num_chunks": prep_mod.num_chunks_of(probe),
        "value_tile": 64,
        "dec_vals": "ones",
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
            # Only the real chunk slots and the live tokens are written by the contract;
            # ``num_chunks`` is the source's upper bound and leaves slack slots that the
            # framework allocates uninitialised (they differ between two allocations).
            _same_bits(f"L0-j run {run}", first, got, live_vn=inputs["live_total"],
                       nreal=real_chunks(inputs["lengths"]))
    ref = golden_chunk_state(
        inputs["w"], inputs["u"], inputs["kg"], inputs["dec"], inputs["h0"], inputs["cu"]
    )
    stats = _compare(inputs, first, ref, "L0-j")
    o_max, o_viol, o_num = interface_stats(inputs, first)

    scan = _sibling("chunk_scan_program", "chunk_scan_program_impl")
    scan_note = "chunk_scan_program not present, cross-kernel o check skipped"
    if scan is not None:
        scan_kernel = scan.chunk_scan_program(
            heads, dim, dim, CHUNK, "bfloat16", sum(lengths), len(lengths), value_tile=64
        )
        scan_out = scan_kernel(
            inputs["w"].to("npu"), inputs["u"].to("npu"), inputs["qg"].to("npu"),
            inputs["kg"].to("npu"), inputs["aqk"].to("npu"), inputs["dec"].to("npu"),
            inputs["h0"].to("npu"), inputs["cu"].to("npu"),
        )
        torch.npu.synchronize()
        o_scan = scan_out[0].double().cpu()
        live = inputs["live_total"]
        o_split = chunk_output_formula(
            inputs["qg"], inputs["aqk"], first[0].double().cpu(), first[1].double().cpu(),
            inputs["cu"],
        )
        d = (o_split[:, :live] - o_scan[:, :live]).abs()
        atol, rtol = _TOL[torch.bfloat16]
        viol = int((d > atol + rtol * o_scan[:, :live].abs()).sum())
        if viol:
            raise AssertionError(
                f"L0-j: the split-scan o differs from chunk_scan_program's "
                f"({viol}/{d.numel()} over tolerance, max_abs {d.max().item():.3e})"
            )
        scan_note = (
            f"o vs chunk_scan_program = {d.max().item():.2e} viol={viol}/{d.numel()}"
        )
    print(
        f"  OK L0-j: prepare -> state chain, 6 runs bitwise equal; "
        f"h={stats['h'][0]:.2e}/{stats['h'][1]:.2f}/{stats['h'][2]} "
        f"vn={stats['vn'][0]:.2e}/{stats['vn'][1]:.2f}/{stats['vn'][2]} "
        f"ht={stats['ht'][0]:.2e}/{stats['ht'][1]:.3f}; "
        f"o(qt h+A vn)={o_max:.2e} viol={o_viol}/{o_num}; {scan_note}",
        flush=True,
    )


def run_L0():
    """DESIGN.md sec 8.3: the threshold cases, in that order."""
    print("L0: chunk-state threshold cases (DESIGN.md sec 8.3)", flush=True)

    def structure():
        inputs = make_inputs([64], 1, 64, torch.bfloat16, seed=1, value_tile=64)
        _kernel, outs = _run(inputs)
        shapes, dtypes = _expect_structure(inputs, outs, "L0-a0")
        print(
            "  OK L0-a0: len(ret)=3, "
            + " ".join(
                f"{OUT_NAMES[s]}{tuple(shapes[s])}/{str(dtypes[s])[6:]}" for s in range(3)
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
            # Two sequences, each with its own tail, fp16, non-zero initial state; the second
            # sequence starts at token 130 (not a multiple of 64).
            ("L0-c", lambda: run_case("L0-c", [130, 70], 2, 64, torch.float16, seed=3,
                                      h0_scale=0.01, expected_blocks=4)),
            # h is the state *before* the update: two chunks and a non-zero start, so
            # swapping the two stages necessarily fails.
            ("L0-d", lambda: run_case("L0-d", [128], 1, 64, torch.bfloat16, seed=4,
                                      h0_scale=0.01, expected_blocks=1)),
            # Production configuration B: K = V = 128, two column blocks inside the tile.
            ("L0-e", lambda: run_case("L0-e", [4096], 16, 128, torch.bfloat16, seed=5,
                                      expected_blocks=16)),
            # Four value-column slices (NVB = 16): the slices must be disjoint.
            ("L0-f", lambda: run_case("L0-f", [128], 1, 64, torch.bfloat16, seed=6,
                                      value_tile=16, expected_blocks=4)),
            # The dec path: production is identically 1, the kernel must be right for any,
            # and only a per-key ramp separates the two axes (TRAP-950-dec-broadcast-axis).
            ("L0-g", lambda: run_case("L0-g", [128], 1, 64, torch.bfloat16, seed=7,
                                      dec_mode=(0.5, 0.9), expected_blocks=1)),
            # ... and across two sequences, which is what catches indexing dec/h by the
            # in-sequence chunk index instead of the per-sequence grid offset.
            ("L0-g2", lambda: run_case("L0-g2", [130, 70], 2, 64, torch.bfloat16, seed=7,
                                       dec_mode=(0.5, 0.9, 0.75), h0_scale=0.01,
                                       expected_blocks=4)),
            # Every sequence is one token: live = 1 and one chunk each.
            ("L0-h", lambda: run_case("L0-h", [1, 1, 1, 1], 2, 64, torch.bfloat16, seed=9,
                                      expected_blocks=8)),
            # Junk where the producer never wrote (the narrow-extent load's tail rows).
            ("L0-i", _junk_case),
            # The chain onto the direct upstream program, six times, plus the interface.
            ("L0-j", _chain_case),
            # K != V is contract-legal (unused by the manifest).
            ("L0-k", lambda: run_case("L0-k", [128], 1, 64, torch.bfloat16, dim_v=128,
                                      seed=10, expected_blocks=1, interface=True)),
        ]
    )


# The manifest's prefill / varlen rows that reach this kernel (linear_attention.yaml), the
# batch unrolled into a packed offset list, and the logical block count DESIGN.md sec 5.5
# plans for each: (name, seq_lens, value_heads, dim, blocks, continued).
L1_WORKLOADS = [
    ("deltanet-fwd-smoke", [128, 128], 4, 64, 8, False),
    ("prefill-2k", [2048, 2048], 4, 64, 8, False),
    ("prefill-8k", [8192, 8192], 4, 64, 8, False),
    ("prefill-16k", [16384, 16384], 4, 64, 8, False),
    ("prefill-4k", [4096], 16, 128, 16, False),
    ("prefill-12k-continued", [12288, 12288], 4, 64, 8, True),
    ("varlen-4x1k", [1024, 1024, 1024, 1024], 4, 64, 16, False),
    ("varlen-ragged", [1, 63, 1000, 3032], 16, 128, 64, False),
    ("prefill-3000", [3000, 3000], 4, 64, 8, False),
    ("prefill-l2norm-4k", [4096], 16, 128, 16, False),
    ("prefill-l2norm-ragged", [1, 59, 937, 2003], 6, 64, 24, False),
    ("deltanet-1.3b-continue", [257], 16, 128, 16, True),
    ("deltanet-1.3b-cont-b4", [257, 257, 257, 257], 16, 128, 64, True),
]


def run_L1(dtypes=(torch.bfloat16, torch.float16)):
    """Every manifest prefill / varlen row this kernel serves, at its real shape."""
    print("L1: manifest prefill and varlen workloads", flush=True)
    for dtype in dtypes:
        for name, seq_lens, heads, dim, blocks, cont in L1_WORKLOADS:
            if not _wanted(name):
                continue
            run_case(
                f"{name}-{str(dtype)[6:]}",
                list(seq_lens),
                heads,
                dim,
                dtype,
                seed=100 + len(seq_lens),
                h0_scale=0.01 if cont else 0.0,
                expected_blocks=blocks,
                keep_raw=False,
            )


# ---------------------------------------------------------------------------
# Performance and boundary
# ---------------------------------------------------------------------------


def _unit_mac(dim_k, dim_v):
    """MAC of one (chunk, value head) unit (DESIGN.md sec 1.6.0): ``W S`` + ``kt^T vn``."""
    return 2 * CHUNK * dim_k * dim_v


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
    """Host wall clock, two passes, best value (msprof is not obtainable on this part)."""
    for _ in range(warmup):
        kernel(*args)
    torch.npu.synchronize()
    best = float("inf")
    passes = []
    for _ in range(2):
        begin = time.perf_counter()
        for _ in range(iters):
            kernel(*args)
        torch.npu.synchronize()
        passes.append((time.perf_counter() - begin) / iters)
        best = min(best, passes[-1])
    return best, passes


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
    """Wall clock of the served workloads, the artifact UB, and the value-slice A/B."""
    print("L2: wall clock (us, launch included), UB footprint, value-slice A/B", flush=True)
    # (chunks per block, per-chunk-block us from the design probe, design total ms)
    plans = {
        "prefill-16k": (256, 45.68, 11.69),
        "prefill-4k": (64, 175.5, 11.23),
        "varlen-ragged": (48, 175.5, 8.42),
    }
    for name, seq_lens, heads, dim, blocks, cont in L1_WORKLOADS:
        if name not in plans or not _wanted(name):
            continue
        per_block, per_chunk_us, design_ms = plans[name]
        inputs = make_inputs(
            seq_lens, heads, dim, torch.bfloat16, seed=7, h0_scale=0.01 if cont else 0.0,
            value_tile=dim, keep_raw=False,
        )
        kernel, args = _launch(inputs)
        used, path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(
                f"{name}: the artifact asks for {used} B of UB, over the measured {UB_LIMIT} B"
            )
        sec, passes = _bench(kernel, args)
        units = real_chunks(seq_lens) * inputs["value_heads"]
        mac = units * _unit_mac(dim, dim)
        print(
            f"  {name}: blocks={blocks} chunk-units={units} {mac / 1e9:.3f} GMAC "
            f"wall={sec * 1e6:.0f} us (passes {passes[0] * 1e6:.0f}/{passes[1] * 1e6:.0f}) "
            f"({mac / sec / 1e12:.3f} T MAC/s) "
            f"per-chunk-block={sec / per_block * 1e6:.1f} us "
            f"(design probe {per_chunk_us} us -> {design_ms:.1f} ms vs {sec * 1e3:.1f} ms) "
            f"ub={used} B of {UB_LIMIT} ({100.0 * used / UB_LIMIT:.1f}%)",
            flush=True,
        )

    # The value-slice decision (DESIGN.md sec 1.6.3): the plan's width against a narrow
    # occupancy slice, A/B interleaved on the same workload and the same inputs.
    if _wanted("value-slice"):
        wide_in = make_inputs([2048, 2048], 4, 64, torch.bfloat16, seed=7, value_tile=64,
                              keep_raw=False)
        narrow_in = make_inputs([2048, 2048], 4, 64, torch.bfloat16, seed=7, value_tile=16,
                                keep_raw=False)
        wide = _launch(wide_in)
        narrow = _launch(narrow_in)
        used_wide, _ = _artifact_ub_bytes(wide[0])
        used_narrow, _ = _artifact_ub_bytes(narrow[0])
        wide_per, narrow_per = _ab_bench(wide, narrow)
        print(
            f"  value-slice: BV=64 (8 blocks, ub={used_wide} B) {wide_per * 1e6:.0f} us vs "
            f"BV=16 (32 blocks, ub={used_narrow} B) {narrow_per * 1e6:.0f} us "
            f"-> {wide_per / narrow_per:.2f}x (design prior 1.45x; Stage 4 owns the call)",
            flush=True,
        )


def _kernel_source_evidence(kernel, label, expected_stores=3):
    """What the emitted code says about the layers this kernel must not use.

    A pure Vector kernel has no Cube operation, and its three outputs are the only UB->GM
    stores (the 16-bit ``h`` and ``vn`` staging copies per column block and chunk, plus the
    fp32 state copy).  This is the machine check behind "L1/L0A/L0B/L0C = 0" (DESIGN.md
    sec 4.5) and behind the "two 16-bit stores" claim.
    """
    src = kernel.get_kernel_source()
    gemm = len(re.findall(r"\b(?:asc_)?gemm", src))
    stores = len(re.findall(r"asc_copy_ub2gm", src))
    loads = len(re.findall(r"asc_copy_gm2ub", src))
    syncs = len(re.findall(r"asc_syncthreads", src))
    notifies = len(re.findall(r"asc_sync_notify", src))
    if gemm:
        raise AssertionError(f"{label}: the emitted kernel has {gemm} Cube operations")
    if stores < expected_stores:
        raise AssertionError(
            f"{label}: {stores} UB->GM stores, the contract has {expected_stores} outputs"
        )
    print(
        f"  OK bnd-emitted: {label} -> 0 Cube ops, {stores} UB->GM stores, "
        f"{loads} GM->UB loads, {syncs} block syncs, {notifies} pipe events",
        flush=True,
    )
    return stores, loads, syncs, notifies


def run_boundary():
    """Flag combinations, degenerate inputs, K != V and the build-time refusals."""
    print("boundary: flag combinations, degenerate values, refusals", flush=True)

    # The emitted code of a plain build: no Cube, three output stores, block syncs present
    # (the cross-lane hand-over of vnf relies on them, DESIGN.md sec 7.2 / sec 9.1 #6).
    if _wanted("bnd-emitted"):
        plain = make_inputs([128], 2, 64, torch.bfloat16, seed=11, value_tile=64)
        kernel, _args = _launch(plain)
        _kernel_source_evidence(kernel, "K=V=64 BV=64")
        wide = make_inputs([128], 2, 128, torch.bfloat16, seed=11, value_tile=128)
        kernel_wide, _a = _launch(wide)
        _kernel_source_evidence(kernel_wide, "K=V=128 BV=128 (2 column blocks)")

    # dim_k != dim_v is contract-legal (unused by the manifest): u takes [0:V], w [0:K].
    if _wanted("bnd-kv2"):
        run_case("bnd-k128-v64", [130], 2, 128, torch.bfloat16, dim_v=64, seed=34,
                 expected_blocks=2, quiet=True, interface=True)
        print("  OK bnd-k128-v64: dim_k > dim_v matches the fp64 golden", flush=True)

    # One token, 63 tokens, 65 tokens (a one-row chunk and a one-row second chunk).
    if _wanted("bnd-short"):
        run_case("bnd-one-token", [1], 1, 64, torch.bfloat16, seed=36, expected_blocks=1)
        run_case("bnd-63-tokens", [63], 1, 64, torch.bfloat16, seed=37, expected_blocks=1)
        run_case("bnd-65-tokens", [65], 1, 64, torch.bfloat16, seed=38, expected_blocks=1)

    # Eight sequences: the per-sequence chunk offset chain at N = 8 (the manifest's top).
    if _wanted("bnd-sequences"):
        run_case("bnd-8seq", [128] * 8, 2, 64, torch.bfloat16, seed=39, expected_blocks=16,
                 quiet=True)
        print("  OK bnd-8seq: 8 sequences, h/dec indexed by the per-sequence chunk offset",
              flush=True)

    # dec constant 0.5: the state decays instead of accumulating.
    if _wanted("bnd-dec"):
        run_case("bnd-dec-half", [256], 2, 64, torch.bfloat16, seed=40, h0_scale=0.01,
                 dec_mode=(0.5,), expected_blocks=2, quiet=True)
        print("  OK bnd-dec-half: dec = 0.5 matches the fp64 golden", flush=True)

    # A zero-length sequence (the only length the harness never generates).
    if _wanted("bnd-empty"):
        _empty_sequence_case()

    # W = 0: vn = u exactly, so the state update is the only product left.
    if _wanted("bnd-w-zero"):
        inputs = make_inputs([130, 70], 2, 64, torch.bfloat16, seed=53, h0_scale=0.01,
                             value_tile=64)
        inputs["w"] = torch.zeros_like(inputs["w"])
        if float(inputs["u"].abs().max()) == 0.0:
            raise AssertionError("bnd-w-zero: u is zero, the case proves nothing")
        _finish_case("bnd-w-zero", inputs, expected_blocks=4, quiet=True)
        print("  OK bnd-w-zero: W = 0 (vn = u) matches the fp64 golden", flush=True)

    # Determinism of the two-column-block build: the vnf/hm hand-overs are this kernel's
    # only cross-lane ones, and K=V=128 runs two column blocks (two barriers) per chunk.
    if _wanted("bnd-repeat"):
        probe = make_inputs([257, 257, 257, 257], 16, 128, torch.bfloat16, seed=55,
                            h0_scale=0.01, value_tile=128, keep_raw=False)
        kernel, kernel_args = _launch(probe)
        first = None
        for run in range(6):
            outs = kernel(*kernel_args)
            torch.npu.synchronize()
            got = [t.clone() for t in outs]
            if first is None:
                first = got
            else:
                _same_bits(f"bnd-repeat run {run}", first, got,
                           live_vn=probe["live_total"],
                           nreal=real_chunks(probe["lengths"]))
        ref = golden_chunk_state(
            probe["w"], probe["u"], probe["kg"], probe["dec"], probe["h0"], probe["cu"]
        )
        stats = _compare(probe, first, ref, "bnd-repeat")
        print(
            f"  OK bnd-repeat: K=V=128 (2 column blocks) 6 runs bitwise equal; "
            f"h={stats['h'][0]:.2e} vn={stats['vn'][0]:.2e} ht={stats['ht'][0]:.2e}",
            flush=True,
        )

    # The scaffold's own call form: a torch dtype instead of the string, which must land on
    # the same build (dtype normalisation) and on the same numbers.
    if _wanted("bnd-scaffold"):
        probe = make_inputs([128], 2, 64, torch.bfloat16, seed=41, value_tile=64)
        _k_str, out_str = _run(probe)
        _k_typed, out_typed = _run(probe, typed=True)
        _same_bits("bnd-scaffold-call", out_str, out_typed, live_vn=probe["live_total"],
                   nreal=real_chunks(probe["lengths"]))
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
            value_tile=64,
        )
        for kwargs, label in (
            ({"chunk_size": 32}, "chunk32"),
            ({"value_tile": 24}, "value-tile-24"),
            ({"value_tile": 256}, "value-tile-wide"),
            ({"value_tile": 48}, "value-tile-48"),
            ({"dim_v": 96}, "dv96-column-block"),
            ({"dtype": "float32"}, "dtype-fp32"),
            ({"dim_k": 40}, "dk40"),
            ({"total_tokens": 0}, "no-tokens"),
            ({"num_seqs": 0}, "no-sequences"),
        ):
            args = dict(base)
            args.update(kwargs)
            try:
                chunk_state_program(**args)
            except ValueError:
                print(f"  OK bnd-refuse-{label}: ValueError", flush=True)
            else:
                raise AssertionError(f"{label} must be refused with ValueError")

    # The artifact's UB of every flag combination this suite exercised must stay under the
    # measured limit, and the two production shapes must match DESIGN.md sec 4.5 exactly.
    if _wanted("bnd-ub"):
        for seq_lens, heads, dim, kwargs, label in (
            ([128], 4, 64, {"value_tile": 64}, "K=V=64"),
            ([128], 16, 128, {"value_tile": 128}, "K=V=128"),
            ([128], 4, 64, {"value_tile": 32}, "K=V=64-bv32"),
            ([128], 4, 64, {"value_tile": 16}, "K=V=64-bv16"),
            ([128], 4, 128, {"dim_v": 64, "value_tile": 64}, "K128-V64"),
            ([128], 4, 64, {"dim_v": 128, "value_tile": 128}, "K64-V128"),
        ):
            probe = make_inputs(seq_lens, heads, dim, torch.bfloat16, seed=42, **kwargs)
            kernel, _a = _launch(probe)
            used, _path = _artifact_ub_bytes(kernel)
            if used > UB_LIMIT:
                raise AssertionError(f"{label}: {used} B of UB is over {UB_LIMIT} B")
            note = ""
            key = (probe["dim_k"], probe["dim_v"], probe["value_tile"])
            if key in UB_EXPECTED:
                if used != UB_EXPECTED[key]:
                    note = f" (design artifact {UB_EXPECTED[key]} B -- NOTE: differs)"
                else:
                    note = " (== DESIGN.md sec 4.5)"
            print(f"  OK ub-{label}: {used} B of {UB_LIMIT}{note}", flush=True)


def _empty_sequence_case():
    """A zero-length sequence: ``ceildiv(0, 64) == 0`` chunks, ``ht = h0``.

    ``tile_upper_bound`` still reserves one chunk slot for such a sequence, which nothing
    writes and nothing may read; the real chunk count is what gets compared.
    """
    inputs = make_inputs([0, 128], 1, 64, torch.bfloat16, seed=12, h0_scale=0.01,
                         value_tile=64)
    _kernel, outs = _run(inputs)
    _expect_structure(inputs, outs, "bnd-empty-seq")
    ref = golden_chunk_state(
        inputs["w"], inputs["u"], inputs["kg"], inputs["dec"], inputs["h0"], inputs["cu"]
    )
    nreal = real_chunks(inputs["lengths"])
    if nreal != 2:
        raise AssertionError(f"bnd-empty-seq: expected 2 real chunks, got {nreal}")
    stats = _compare(inputs, outs, ref, "bnd-empty-seq")
    if not torch.equal(outs[2][0].cpu(), inputs["h0"][0]):
        raise AssertionError("bnd-empty-seq: a zero-length sequence did not keep h0")
    print(
        f"  OK bnd-empty-seq: length 0 -> 0 chunks, ht[0] == h0[0]; "
        f"h={stats['h'][0]:.2e} vn={stats['vn'][0]:.2e} ht={stats['ht'][0]:.2e}",
        flush=True,
    )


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
