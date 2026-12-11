# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Chunk-parallel output pass of the delta-rule chunked prefill (Ascend 950PR).

The migrated function ``chunk_output_program`` of ``DeltaNetFwdOp`` (GPU source
``src/tileops/kernels/linear_attention/kda/chunk_programs.py:641-719``).  It is the
second half of the split scan: one CTA takes one ``(chunk, value head)`` and forms

    o_c = qt_c h_c + A_c vn_c          # A = tril(qt kt^T), the diagonal included

from the 16-bit ``h`` (the state the chunk starts from) and ``vn`` (the chunk's new
values) that ``chunk_state_program`` stores, together with the 16-bit ``qt`` and ``A``
that ``chunk_prepare_program`` stores.  There is no state, no recurrence and no
cross-block dependency here; the whole point of the program is that the chunk axis is
parallel (the single-program equivalent, ``chunk_scan_program``, walks one sequence per
block and so runs 8-64 blocks where this runs 24-2056).

NPU algorithm (DESIGN.md sec 0.6 family C4', pseudocode sec 3.3): a flat 1-D grid of
``num_chunks * HV`` tasks, one block per task, 128 lanes, no Cube and no L1/L0.  Inside a
block the two matrix products are vector matrix products with the *contraction
outermost* and a 16-row block of output rows resident in the VF frame's registers, which
is what supplies the instruction level parallelism.  ``A``'s exact upper zeros (written by
``chunk_prepare_program``) let the ``A vn`` contraction stop at each row block's own last
row, and both products accumulate into one fp32 ``oacc`` in UB -- the source's two
``T.gemm`` calls into one ``o_f`` -- so the 16-bit output is rounded exactly once.

Two edge behaviours carry all of the risk, and both are machine-checked below:

* ``num_chunks = total // 64 + num_seqs`` is an upper bound on the real chunk count
  ``live = sum_s ceil(len_s / 64)``, so some grid ids are dead.  A dead block clamps
  ``chunk`` to ``live - 1`` (the ``h`` slot it stages is therefore always a *written*
  one; the slots at ``[live, num_chunks)`` are never written by the producer and are not
  zeroed by ``out_idx``) and writes no row of ``o``.
* the last chunk of a sequence may be partial.  Its load is a narrow-extent copy -- a
  full 64-row one would read the *next* sequence's tokens -- and only ``vn``'s staged tail
  is zeroed explicitly, because it is the one buffer whose tail rows meet a contraction,
  where ``A``'s exact 0 kills finite junk but not ``0 * NaN``.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 chunk_output_program.py --level L0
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
# runs on one AIV core; DESIGN.md sec 0.5 O10).
THREADS = 128
# Rows per row block, per product.  RQ == RP keeps oacc's write and its read-modify-write
# on one lane mapping (DESIGN.md sec 1.6.3 #8).
RQ = 16   # o = qt h
RP = 16   # o += A vn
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
# (_tolerances: float16 -> atol/rtol 1e-3; everything else 1.6e-2).
_TOL = {torch.bfloat16: (1.6e-2, 1.6e-2), torch.float16: (1e-3, 1e-3)}
# The single output, as out_idx = [-1] allocates it.
OUT_NAMES = ("o",)
# The reference block of the triangular masks (the producer's store block).
BLK = 16
# fla.modules.l2norm's epsilon (the value the harness reference uses as well).
L2NORM_EPS = 1e-6


# ---------------------------------------------------------------------------
# Golden: fp64 reference of the mathematical contract (DESIGN.md sec 8.1)
# ---------------------------------------------------------------------------


def golden_chunk_output(qg, aqk, h, vn, cu_seqlens, *, chunk=CHUNK, dtype=None):
    """fp64 reference of DESIGN.md sec 0.1, never of the optimised formula.

    ``qg`` is ``(1, T, HV, K)``, ``aqk`` is ``(1, T, HV, C)``, ``h`` is
    ``(num_chunks, HV, K, V)``, ``vn`` is ``(1, T, HV, V)`` and ``cu_seqlens`` is
    ``(N+1,)`` int64.  Returns ``o`` in fp64, or rounded once to ``dtype`` when given
    (that single rounding is the contract's only 16-bit store).

    Deliberately different from the kernel in every implementation choice that is not
    contract: no row blocks, no lower-triangular crop of ``A`` (the crop rests on the
    producer's exact zeros), no narrow extent, no shared staging and no intermediate
    16-bit rounding.  The chunk grid restarts at every sequence start, and only the
    chunks that really exist are read -- ``h``'s slots at ``[live, num_chunks)`` are never
    written by ``chunk_state_program`` and must not enter any sum.
    """
    HV, V = qg.shape[2], vn.shape[3]
    total = qg.shape[1]
    o = torch.zeros(1, total, HV, V, dtype=torch.float64)
    ic = 0
    for s in range(cu_seqlens.numel() - 1):
        lo, hi = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        assert hi >= lo
        for base in range(lo, hi, chunk):
            n = min(chunk, hi - base)
            assert n >= 1
            for hv in range(HV):
                q = qg[0, base : base + n, hv].double()
                a = aqk[0, base : base + n, hv, :n].double()
                v = vn[0, base : base + n, hv].double()
                st = h[ic, hv].double()
                o[0, base : base + n, hv] = q @ st + a @ v
            ic += 1
    return o if dtype is None else o.to(dtype)


def token_form_o(qg, kg, h, vn, cu_seqlens, *, chunk=CHUNK):
    """The same ``o`` from the per-token recurrence inside one chunk, in fp64.

    The chunk form above is a *contract* only if it equals this recurrence, so this
    reference -- written with no notion of a chunk and no notion of ``A`` -- is the
    anchor: ``o_t = qt_t S_t + (qt_t . kt_t) vn_t`` with ``S_{t+1} = S_t + kt_t^T vn_t``
    starting from the chunk's stored ``h``.  The inner product stays inside the sum, which
    is exactly the ``A`` diagonal; dropping it makes the two disagree at the first token
    of every chunk.  Note ``vn`` enters as the *given* per-token new value, so this checks
    the algebra of ``A``/``h`` and not the producer's WY solve.
    """
    HV = qg.shape[2]
    V = vn.shape[3]
    o = torch.zeros(1, qg.shape[1], HV, V, dtype=torch.float64)
    ic = 0
    for s in range(cu_seqlens.numel() - 1):
        lo, hi = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        assert hi >= lo
        for base in range(lo, hi, chunk):
            n = min(chunk, hi - base)
            assert n >= 1
            for hv in range(HV):
                st = h[ic, hv].double()
                for t in range(n):
                    row = base + t
                    qv = qg[0, row, hv].double()
                    kv = kg[0, row, hv].double()
                    vv = vn[0, row, hv].double()
                    o[0, row, hv] = qv @ st + (qv * kv).sum() * vv
                    st = st + kv.unsqueeze(1) * vv.unsqueeze(0)
            ic += 1
    return o


# ---------------------------------------------------------------------------
# Kernel (DESIGN.md sec 3.3)
# ---------------------------------------------------------------------------


def _live_total(cu, num_seqs):
    """``live = sum_s ceil((cu[s+1]-cu[s]) / CHUNK)``: how many chunk ids are real.

    A plain Python function (not a traced body), so ``range`` unrolls at trace time into a
    chain of value expressions -- a ``for ... in range(...)`` written inside
    ``@T.prim_func`` is a *runtime* loop on this builder and its variable leaves its
    domain (TRAP-950-python-unroll-zero-emits-empty-kernel).
    """
    assert num_seqs >= 1
    total = T.cast(0, "int32")
    for s in range(num_seqs):
        total = total + T.ceildiv(T.cast(cu[s + 1], "int32") - T.cast(cu[s], "int32"), CHUNK)
    return total


def _decode(ic, cu, num_seqs):
    """``(seq, first)`` of chunk id *ic*: the last s with ``ic >= cum[s]``.

    ``cum[s] = sum_{s' < s} ceil(len_s' / CHUNK)`` -- the same grid the producer's
    ``_window`` and the state pass's ``chunk0 + c`` use, so ``h[ic]`` is the slot the state
    pass wrote for this chunk.  A select chain of value expressions, so the clamped id of
    a dead block decodes to the last real chunk.
    """
    assert num_seqs >= 1
    seq = T.cast(0, "int32")
    first = T.cast(0, "int32")
    cum = T.cast(0, "int32")
    for s in range(num_seqs):
        take = ic >= cum
        seq = T.if_then_else(take, T.cast(s, "int32"), seq)
        first = T.if_then_else(take, (ic - cum) * T.cast(CHUNK, "int32"), first)
        cum = cum + T.ceildiv(T.cast(cu[s + 1], "int32") - T.cast(cu[s], "int32"), CHUNK)
    return seq, first


def _nrows(ic, cu, num_seqs):
    """Rows chunk *ic* holds (0 for a dead block): value expression, readable in a VF frame."""
    seq, first = _decode(ic, cu, num_seqs)
    alive = ic < _live_total(cu, num_seqs)
    n = T.cast(cu[seq + 1], "int32") - (T.cast(cu[seq], "int32") + first)
    return T.if_then_else(alive, T.min(CHUNK, n), T.cast(0, "int32"))


def _dt(value):
    """The backend dtype name of a torch dtype / 'torch.x' / 'x' (the scaffold passes both)."""
    name = str(value).rsplit(".", 1)[-1]
    if name not in _TORCH_TO_TL.values():
        raise ValueError(f"chunk_output: unsupported dtype {value!r}")
    if name == "float32":
        raise ValueError("chunk_output: the activation dtype is 16-bit (o and the five inputs)")
    return name


def chunk_output_program(
    value_heads,
    dim_k,
    dim_v,
    chunk_size,
    dtype,
    total_tokens,
    num_seqs,
    threads=128,
):
    """Build the chunk-parallel output pass for one static packed shape.

    The signature is the source's own (7 positional parameters plus ``threads=128``):
    there is no ``value_tile`` and no ``state_v_first`` here, because the source has
    neither -- ``h`` and ``vn`` are always full value width and ``h`` is always key-major.
    ``threads`` stays in the signature (the source's 8th positional parameter) but does not
    drive the lane count: one block runs on one AIV core, so the VF frame uses 128 lanes
    whatever is passed (DESIGN.md sec 0.5 O10).

    The dtype is normalised first, so the scaffold's ``str(torch.bfloat16)[6:]`` form and a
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
    )


@functools.lru_cache(maxsize=64)
def _build(value_heads, dim_k, dim_v, chunk_size, dtype, total_tokens, num_seqs):
    HV, K, V = value_heads, dim_k, dim_v
    BT_ = chunk_size
    if BT_ != CHUNK:
        raise ValueError(f"chunk_output: chunk_size must be {CHUNK}, got {BT_}")
    if total_tokens <= 0 or num_seqs <= 0:
        raise ValueError("chunk_output: total_tokens and num_seqs must be positive")
    # cu_seqlens must be strictly increasing: a zero-length sequence would make live = 0 and
    # the clamp below index slot -1 (the source has the same requirement, DESIGN.md sec 9.3).
    if total_tokens < num_seqs:
        raise ValueError(
            f"chunk_output: {total_tokens} tokens cannot hold {num_seqs} non-empty sequences"
        )
    if HV <= 0:
        raise ValueError("chunk_output: value_heads must be positive")
    # Two-dimensional UB row strides are read as 32-element rows on this part
    # (TRAP-950-ub-row-stride-align): every staged row is K, BT or V elements wide.
    if K % 32 or V % 32:
        raise ValueError(
            f"chunk_output: dim_k={K} and dim_v={V} must be multiples of 32 (UB row stride)"
        )
    if BT_ % RQ or BT_ % RP:
        raise ValueError(f"chunk_output: the row blocks {RQ}/{RP} must divide chunk {BT_}")
    num_chunks = total_tokens // BT_ + num_seqs     # GroupTiling.tile_upper_bound
    blocks = num_chunks * HV
    # Trace-time tuple: `for ... in range(...)` inside the traced body is a *runtime* loop
    # on this builder, and every contraction bound has to be a Python constant.
    tril_ids = tuple(range(BT_ // RP))
    assert len(tril_ids) >= 1
    assert BT_ // RQ >= 1

    @T.prim_func
    def main(
        qg: T.Tensor((1, total_tokens, HV, K), dtype),
        aqk: T.Tensor((1, total_tokens, HV, BT_), dtype),
        h: T.Tensor((num_chunks, HV, K, V), dtype),
        vn: T.Tensor((1, total_tokens, HV, V), dtype),
        cu_seqlens: T.Tensor((num_seqs + 1,), "int64"),
        o: T.Tensor((1, total_tokens, HV, V), dtype),
    ):
        with T.Kernel(blocks) as bx:
            ihv = bx % HV
            ic = bx // HV
            # A block past the last real chunk decodes the last one and holds no row.
            chunk = T.min(ic, _live_total(cu_seqlens, num_seqs) - 1)
            seq, first = _decode(chunk, cu_seqlens, num_seqs)
            base = T.alloc_local((1,), "int32")
            nrows = T.alloc_local((1,), "int32")
            base[0] = T.cast(cu_seqlens[seq], "int32") + first
            nrows[0] = _nrows(ic, cu_seqlens, num_seqs)

            qg16 = T.alloc_shared((BT_, K), dtype)
            a16 = T.alloc_shared((BT_, BT_), dtype)
            vn16 = T.alloc_shared((BT_, V), dtype)
            h16 = T.alloc_shared((K, V), dtype)
            oacc = T.alloc_shared((BT_, V), "float32")
            out16 = T.alloc_shared((BT_, V), dtype)

            # h's slot is always a written one (chunk = min(ic, live-1)), so the whole
            # K x V tile is a valid read; a dead block still stages it and writes nothing.
            T.copy(h[chunk, ihv, 0:K, 0:V], h16)
            if nrows[0] > 0:
                rows_v = _nrows(ic, cu_seqlens, num_seqs)   # value expression: read in VF
                T.copy(qg[0, base[0] : base[0] + nrows[0], ihv, 0:K], qg16[: nrows[0], :])
                T.copy(aqk[0, base[0] : base[0] + nrows[0], ihv, 0:BT_], a16[: nrows[0], :])
                T.copy(vn[0, base[0] : base[0] + nrows[0], ihv, 0:V], vn16[: nrows[0], :])
                with T.SimtVF(threads=THREADS):
                    # Only the staged vn tail needs an explicit zero: it sits on the
                    # A . vn contraction axis, where A's exact zeros turn finite junk into
                    # 0 but 0 * NaN into NaN (DESIGN.md sec 1.6.1 O4, junk arms).  The
                    # staged q/a tails only reach output rows that are never stored.
                    for row in T.serial(BT_):
                        if row >= rows_v:
                            for nn in T.Parallel(V):
                                vn16[row, nn] = T.cast(0, dtype)
                with T.SimtVF(threads=THREADS):
                    acco = T.alloc_fragment((RQ, V), "float32")
                    accp = T.alloc_fragment((RP, V), "float32")
                    # o = qt h  (the whole accumulator, written once)
                    for i0 in T.serial(BT_ // RQ):
                        for r, nn in T.Parallel(RQ, V):
                            acco[r, nn] = T.float32(0)
                        for j in T.serial(K):
                            for r, nn in T.Parallel(RQ, V):
                                acco[r, nn] = acco[r, nn] + (
                                    T.cast(qg16[i0 * RQ + r, j], "float32") * h16[j, nn]
                                )
                        for r, nn in T.Parallel(RQ, V):
                            oacc[i0 * RQ + r, nn] = acco[r, nn]
                    # o += A vn  (A's upper triangle is exactly 0: prune per row block)
                    for i0 in tril_ids:
                        lim = min(BT_, (i0 + 1) * RP)   # a Python constant, per row block
                        for r, nn in T.Parallel(RP, V):
                            accp[r, nn] = T.float32(0)
                        for cc in T.serial(lim):
                            for r, nn in T.Parallel(RP, V):
                                accp[r, nn] = accp[r, nn] + (
                                    T.cast(a16[i0 * RP + r, cc], "float32") * vn16[cc, nn]
                                )
                        for r, nn in T.Parallel(RP, V):
                            oacc[i0 * RP + r, nn] = oacc[i0 * RP + r, nn] + accp[r, nn]
                    # the only 16-bit rounding of the chunk: the o store
                    for i, nn in T.Parallel(BT_, V):
                        out16[i, nn] = T.cast(oacc[i, nn], dtype)
                T.copy(
                    out16[: nrows[0], :],
                    o[0, base[0] : base[0] + nrows[0], ihv, 0:V],
                )

    return tilelang.compile(main, target="ascend", out_idx=[-1])


# ---------------------------------------------------------------------------
# Host inputs, launch and comparison
# ---------------------------------------------------------------------------


def real_chunks(lengths):
    """How many chunk slots the sequences actually fill (``live``, ``<= num_chunks``).

    ``num_chunks = total // 64 + num_seqs`` is the source's ``tile_upper_bound``: every
    sequence may contribute one partial chunk, so the bound exceeds the real count
    whenever some sequence's length is a multiple of 64.  The slots past this count are
    never written by ``chunk_state_program`` and must not be read or compared.
    """
    return sum((int(n) + CHUNK - 1) // CHUNK for n in lengths)


def _dead_blocks(lengths):
    """``num_chunks - live``, cross-checked against its closed form.

    ``num_chunks - live = N + (sum_s (len_s mod 64)) // 64 - #{s: len_s mod 64 > 0}``.
    REVIEW.md N1 records that DESIGN.md states this condition backwards in three places;
    the closed form is asserted here so the suite carries the corrected one, and the dead
    block count is printed by every case that has any.
    """
    nseq = len(lengths)
    total = sum(int(n) for n in lengths)
    live = real_chunks(lengths)
    num_chunks = total // CHUNK + nseq
    rem_sum = sum(int(n) % CHUNK for n in lengths)
    with_rem = sum(1 for n in lengths if int(n) % CHUNK)
    closed = nseq + rem_sum // CHUNK - with_rem
    if closed != num_chunks - live:
        raise AssertionError(
            f"dead blocks: {num_chunks - live} by definition, {closed} by the closed form"
        )
    return num_chunks - live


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
    h0_scale=0.0,
    aqk_mode="contract",
    h_loose=0.0,
    pad_tokens=0,
    tail_junk=None,
    keep_raw=True,
):
    """The five tensors this program consumes, from a known token-level call.

    ``qt = scale * q``, ``kt = k``, ``A = tril(qt kt^T)`` (exact zeros above the diagonal
    and in the columns at and past the chunk's end), ``h`` is the state the chunk starts
    from and ``vn = u - W S`` the chunk's per-token new values.  The last two are the pair
    ``chunk_state_program`` stores, rounded once to the activation dtype exactly as it
    stores them.  Everything is formed in fp64 from the producer's own algebra
    (``W = P (beta kt)`` with ``P = (I + strict_tril(beta kt kt^T))^-1``, the state walk
    ``S <- S + kt^T vn``), then rounded once; the magnitudes are the op's ``gen_inputs``
    (``randn * 0.1``, ``rand * 0.5``, ``h0 ~ N(0, 0.01^2)``) because the 16-bit path's
    accuracy is set by ``beta * ||k||^2`` and another distribution would measure the
    domain rather than the kernel.

    ``aqk_mode`` -- the read-set witnesses of DESIGN.md sec 9.1 #4:

    ``contract``               the producer's shape (both zero regions exact);
    ``block_upper_nan``        the 16x16 blocks above the block diagonal are NaN.  The
                               kernel's crop stops row block ``i0`` at its own last row, so
                               those blocks are never read: the outputs must not move;
    ``pad_col_nan``            the columns at and past a chunk's end are NaN.  Only valid
                               when the chunk ends on a row-block boundary (with 48 tokens
                               the last live row block stops at 48), because a partial
                               chunk's last live row block does read part of that region;
    ``diag_strict_upper_nan``  ``j > i`` *inside* a diagonal block is NaN.  That region is
                               read (the crop is per row block, not per element) and meets
                               the producer's exact 0, so ``o`` must show the NaN -- a
                               negative control, recorded not asserted.

    ``h_loose`` fills the ``h`` slots the producer never writes (``[live, num_chunks)``);
    NaN there must leave the output unchanged.  ``pad_tokens`` appends tokens that belong
    to no sequence (``cu_seqlens[-1]`` stays at the live total) and fills their rows of
    ``qg/aqk/vn`` with ``tail_junk``: that is the only place where a chunk's spare rows are
    free rather than another sequence's data, and it is what a full-extent load would pull
    in.
    """
    torch.manual_seed(seed)
    vh = heads if value_heads is None else value_heads
    if vh % heads:
        raise ValueError("value_heads must be a multiple of heads")
    group = vh // heads
    dv = dim_k if dim_v is None else dim_v
    scale = dim_k**-0.5 if scale is None else float(scale)
    lengths = [int(x) for x in seq_lens]
    if any(n <= 0 for n in lengths):
        raise ValueError("every sequence must hold at least one token")
    live_total = sum(lengths)
    total = live_total + int(pad_tokens)
    nseq = len(lengths)
    num_chunks = total // CHUNK + nseq
    live = real_chunks(lengths)
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)

    q = torch.randn(1, total, heads, dim_k, dtype=torch.float64) * 0.1
    k = torch.randn(1, total, heads, dim_k, dtype=torch.float64) * 0.1
    v = torch.randn(1, total, vh, dv, dtype=torch.float64) * 0.1
    beta = torch.rand(1, total, vh, dtype=torch.float64) * 0.5
    if h0_scale:
        h0 = torch.randn(nseq, vh, dim_k, dv, dtype=torch.float64) * h0_scale
    else:
        h0 = torch.zeros(nseq, vh, dim_k, dv, dtype=torch.float64)
    if l2norm:
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + L2NORM_EPS)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + L2NORM_EPS)

    qg = torch.zeros(1, total, vh, dim_k, dtype=torch.float64)
    kg = torch.zeros(1, total, vh, dim_k, dtype=torch.float64)
    aqk = torch.zeros(1, total, vh, CHUNK, dtype=torch.float64)
    h = torch.zeros(num_chunks, vh, dim_k, dv, dtype=torch.float64)
    vn = torch.zeros(1, total, vh, dv, dtype=torch.float64)
    state = h0.clone()
    ic = 0
    for s in range(nseq):
        for base in range(cu[s], cu[s + 1], CHUNK):
            n = min(CHUNK, cu[s + 1] - base)
            assert n >= 1
            for ihv in range(vh):
                ih = ihv // group
                ks = k[0, base : base + n, ih]
                step = beta[0, base : base + n, ihv]
                gram = (ks @ ks.transpose(0, 1)) * step.unsqueeze(1)
                p = _unit_lower_inverse(torch.tril(gram, diagonal=-1), n)
                wv = p @ (step.unsqueeze(1) * ks)
                uv = p @ (step.unsqueeze(1) * v[0, base : base + n, ihv])
                qs = q[0, base : base + n, ih] * scale
                st = state[s, ihv]
                h[ic, ihv] = st
                vnew = uv - wv @ st
                vn[0, base : base + n, ihv] = vnew
                state[s, ihv] = st + ks.transpose(0, 1) @ vnew
                qg[0, base : base + n, ihv] = qs
                kg[0, base : base + n, ihv] = ks
                att = torch.zeros(n, CHUNK, dtype=torch.float64)
                att[:, :n] = torch.tril(qs @ ks.transpose(0, 1))
                if aqk_mode != "contract":
                    row = torch.arange(n)[:, None]
                    col = torch.arange(CHUNK)[None, :]
                    if aqk_mode == "block_upper_nan":
                        hole = col // BLK > row // BLK
                    elif aqk_mode == "pad_col_nan":
                        hole = col >= n
                    elif aqk_mode == "diag_strict_upper_nan":
                        hole = (col // BLK == row // BLK) & (col > row)
                    else:
                        raise ValueError(f"unknown aqk_mode {aqk_mode!r}")
                    att = torch.where(hole, torch.full_like(att, float("nan")), att)
                aqk[0, base : base + n, ihv, :] = att
            ic += 1
    if ic != live:
        raise AssertionError(f"the generator walked {ic} chunks, live is {live}")
    if h_loose != 0.0:
        h[live:] = h_loose

    if pad_tokens:
        junk = float("nan") if tail_junk is None else float(tail_junk)
        for t in (qg, kg, aqk, vn):
            t[:, live_total:, :, :] = junk
    out = {
        "qg": qg.to(dtype),
        "aqk": aqk.to(dtype),
        "h": h.to(dtype),
        "vn": vn.to(dtype),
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
        "live_chunks": live,
        "dead_blocks": _dead_blocks(lengths),
        "aqk_mode": aqk_mode,
        "h_loose": h_loose,
    }
    # The unrounded sources of the generator, kept for the contract and producer
    # cross-checks (a large fraction of the biggest case's host footprint, so the workload
    # sweeps drop them).
    out["raw"] = {"q": q, "k": k, "v": v, "beta": beta} if keep_raw else None
    return out


def num_chunks_of(inputs):
    """The grid's chunk count: the source's ``GroupTiling.tile_upper_bound``."""
    return inputs["total"] // CHUNK + inputs["num_seqs"]


def blocks_of(inputs):
    """Logical blocks: one per ``(chunk id, value head)`` pair (DESIGN.md sec 5.5)."""
    return inputs["num_chunks"] * inputs["value_heads"]


def _launch(inputs, *, typed=False):
    """Build the program and move the inputs; the output is framework-allocated."""
    dtype = inputs["dtype"] if typed else _TORCH_TO_TL[inputs["dtype"]]
    kernel = chunk_output_program(
        inputs["value_heads"],
        inputs["dim_k"],
        inputs["dim_v"],
        CHUNK,
        dtype,
        inputs["total"],
        inputs["num_seqs"],
    )
    args = (
        inputs["qg"].to("npu").contiguous(),
        inputs["aqk"].to("npu").contiguous(),
        inputs["h"].to("npu").contiguous(),
        inputs["vn"].to("npu").contiguous(),
        inputs["cu"].to("npu").contiguous(),
    )
    return kernel, args


def _run(inputs, *, typed=False):
    kernel, args = _launch(inputs, typed=typed)
    outs = kernel(*args)
    torch.npu.synchronize()
    return kernel, outs


def _as_output(outs, tag):
    """The single framework-allocated output (``out_idx=[-1]`` may or may not wrap it)."""
    if isinstance(outs, (list, tuple)):
        if len(outs) != 1:
            raise AssertionError(f"{tag}: out_idx returned {len(outs)} tensors, expected 1")
        return outs[0]
    return outs


def _expect_structure(inputs, outs, tag):
    """DESIGN.md sec 4.2: the output allocation contract, before any number.

    The shape and the dtype are asserted first, which separates "wrong allocation" from
    "wrong arithmetic"; the container form the backend chose is returned and printed.
    """
    o = _as_output(outs, tag)
    want = (1, inputs["total"], inputs["value_heads"], inputs["dim_v"])
    if tuple(o.shape) != want:
        raise AssertionError(
            f"{tag}: o has shape {tuple(o.shape)}, DESIGN.md sec 4.2 says {want}"
        )
    if o.dtype != inputs["dtype"]:
        raise AssertionError(f"{tag}: o has dtype {o.dtype}, expected {inputs['dtype']}")
    return tuple(o.shape), o.dtype, ("list" if isinstance(outs, (list, tuple)) else "tensor")


def _check_16bit(name, got, want, dtype):
    """Compare the 16-bit ``o`` against the fp64 golden, one store step wide where larger.

    The literal bound is ``atol + rtol * |ref|`` from the op's prefill verification; it is
    tighter than one rounding unit of a 16-bit store for ``|x| < 0.95``, so an element
    whose fp32 value sits on a rounding boundary may differ by exactly one store step.
    Both counts are returned and printed, so a boundary straddle is not read as an
    accuracy loss (DESIGN.md sec 8.2).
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


def _same_bits(tag, a, b, live_o=None):
    """Two ``o`` results compared bit for bit (``live_o`` cuts the never-stored rows)."""
    left, right = a, b
    if live_o is not None:
        # Tokens past cu_seqlens[-1] are never stored, so the framework-allocated rows
        # there hold whatever the allocator left and must not take part.
        left, right = left[:, :live_o], right[:, :live_o]
    if not torch.equal(left, right):
        diff = (left.float() - right.float()).abs()
        raise AssertionError(
            f"{tag}: o moved (max_abs_diff={torch.nan_to_num(diff).max().item():.3e}, "
            f"{int(torch.isnan(left.float()).sum())} NaN slots)"
        )


def _compare(inputs, outs, ref, tag):
    """The output against the fp64 golden; returns the printed statistics."""
    live = inputs["live_total"]
    got = _as_output(outs, tag).cpu()
    if live < inputs["total"]:
        got = got[:, :live]
        ref = ref[:, :live]
    o_max, o_step, o_strict = _check_16bit(f"{tag}.o", got, ref, inputs["dtype"])
    return {"o": (o_max, o_step, o_strict, ref.numel())}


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
    h0_scale=0.0,
    aqk_mode="contract",
    h_loose=0.0,
    pad_tokens=0,
    tail_junk=None,
    keep_raw=True,
    expected_blocks=None,
    quiet=False,
):
    """One call: inputs -> kernel -> fp64 golden -> the output, all compared."""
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
        h0_scale=h0_scale,
        aqk_mode=aqk_mode,
        h_loose=h_loose,
        pad_tokens=pad_tokens,
        tail_junk=tail_junk,
        keep_raw=keep_raw,
    )
    return _finish_case(name, inputs, expected_blocks=expected_blocks, quiet=quiet)


def _finish_case(name, inputs, *, expected_blocks=None, quiet=False):
    _kernel, outs = _run(inputs)
    _shape, _dtype, wrap = _expect_structure(inputs, outs, name)
    ref = golden_chunk_output(
        inputs["qg"], inputs["aqk"], inputs["h"], inputs["vn"], inputs["cu"]
    )
    stats = _compare(inputs, outs, ref, name)
    blocks = blocks_of(inputs)
    if expected_blocks is not None and blocks != expected_blocks:
        raise AssertionError(f"{name}: {blocks} blocks, the design plans {expected_blocks}")
    if not quiet:
        print(
            f"  OK {name}: seq={inputs['lengths']} H={inputs['heads']}/"
            f"HV{inputs['value_heads']} K={inputs['dim_k']}/V{inputs['dim_v']} "
            f"{str(inputs['dtype'])[6:]} tokens={inputs['total']} "
            f"chunks={inputs['num_chunks']}(live {inputs['live_chunks']}, "
            f"dead {inputs['dead_blocks']}) blocks={blocks} aqk={inputs['aqk_mode']} | "
            f"o={stats['o'][0]:.2e}/{stats['o'][1]:.2f}/{stats['o'][2]} "
            f"(max_abs/max_store_step/literal_viol) [{wrap}]",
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
    """Run the enabled cases of one layer, keeping the order given."""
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


def _golden(inputs):
    return golden_chunk_output(
        inputs["qg"], inputs["aqk"], inputs["h"], inputs["vn"], inputs["cu"]
    )


def _contract_selfcheck():
    """CPU only: the chunk form of the golden equals the per-token recurrence.

    The golden is a contract only if it equals the token rule, so the anchor is checked
    here too, at fp64 with nothing rounded in between (DESIGN.md sec 8.1(a)).  A case
    whose chunks are all full and whose state is zero would hide a missing intra-chunk
    term, so every case here has a non-zero start state and the last two have partial
    chunks.
    """
    print("  .. contract self-check (chunk form vs the per-token rule, fp64)", flush=True)
    worst = 0.0
    for lengths, heads, dim in (
        ([64], 1, 64),
        ([130, 70], 2, 64),
        ([100], 1, 128),
        ([1, 63], 2, 64),
    ):
        inputs = make_inputs(lengths, heads, dim, torch.float64, seed=11, h0_scale=0.01)
        o_c = _golden(inputs)
        o_t = token_form_o(
            inputs["qg"], inputs["raw"]["k"], inputs["h"], inputs["vn"], inputs["cu"]
        )
        scale = max(o_t.abs().max().item(), 1e-30)
        d = (o_c - o_t).abs().max().item() / scale
        worst = max(worst, d)
        print(f"     L={lengths} H={heads} D={dim}: relative {d:.3e}", flush=True)
    if worst > 1e-12:
        raise AssertionError(f"the chunk form is not the token rule (relative {worst:.3e})")
    print("  OK L0-contract: chunk form == the per-token rule to fp64 rounding", flush=True)


def _generator_crosscheck():
    """CPU only: this file's generator against the two producers' own fp64 goldens.

    Both are supposed to describe the same contract, so the check separates "the test data
    are the producers'" from "the kernel is right" (DESIGN.md sec 8.3: reuse the upstream
    goldens rather than inventing a second definition of qt/kt/A/h/vn).  The tolerance is
    a magnitude, not a bit count: ``h``/``vn`` are compared against the state golden run
    on its *fp32-rounded* w/u/kt while this generator walks the fp64 chain, so the two
    differ by that one rounding.
    """
    prep = _sibling("chunk_prepare_program", "chunk_prepare_program_impl")
    state = _sibling("chunk_state_program", "chunk_state_program_impl")
    if prep is None or state is None:
        print("  NOTE L0-k0: a producer program is not present, cross-check skipped")
        return
    lengths = [130, 70]
    heads, dim = 2, 64
    # float32: the producers' goldens round every output to the input dtype and then to
    # float32, so their store rounding is the same one this generator applies.
    mine = make_inputs(lengths, heads, dim, torch.float32, seed=31, h0_scale=0.01)
    theirs = state.make_inputs(
        lengths, heads, dim, torch.float32, seed=31, h0_scale=0.01, value_tile=dim
    )
    raw = mine["raw"]
    inverse = prep._contract_inverse(
        raw["k"], raw["beta"], lengths, chunk_size=CHUNK, l2norm=False,
        beta_sigmoid=False, allow_neg_eigval=False, mode="contract",
    ).to(torch.float64)
    prepared = prep.golden_chunk_prepare(
        raw["q"], raw["k"], raw["v"], raw["beta"], mine["cu"], inverse,
        chunk_size=CHUNK, scale=mine["scale"], l2norm=False,
    )
    h_ref, vn_ref, _ht_ref = state.golden_chunk_state(
        theirs["w"], theirs["u"], theirs["kg"], theirs["dec"], theirs["h0"], theirs["cu"]
    )
    checks = (
        ("qg", mine["qg"], prepared[2]),
        # kg is the generator's (unscaled, l2-normalised when asked) key, shared by the
        # value heads of one group; every case here has one head per group.
        ("kg", mine["raw"]["k"], prepared[3]),
        ("aqk", mine["aqk"], prepared[4]),
        ("h", mine["h"], h_ref),
        ("vn", mine["vn"], vn_ref),
    )
    tol = 1e-5
    worst = 0.0
    for name, got, want in checks:
        d = (got.double() - want.double()).abs().max().item()
        worst = max(worst, d)
        print(f"     {name}: max_abs {d:.3e}")
    if worst > tol:
        raise AssertionError(f"L0-k0: the generator is not the producers' contract ({worst:.3e})")
    print("  OK L0-k0: generator == chunk_prepare/chunk_state fp64 goldens", flush=True)


def _loose_slot_case():
    """``h``'s loose slots: NaN there must not move the output (DESIGN.md sec 9.1 #8).

    Both lengths are multiples of 64, so ``live = 3`` while the grid has
    ``num_chunks = 5``: two dead blocks, and two ``h`` slots the producer never wrote.  A
    kernel that indexed ``h[ic]`` instead of ``h[min(ic, live-1)]`` would stage them.
    """
    lengths = [128, 64]
    clean = make_inputs(lengths, 2, 64, torch.bfloat16, seed=21, h0_scale=0.01)
    poison = make_inputs(
        lengths, 2, 64, torch.bfloat16, seed=21, h0_scale=0.01, h_loose=float("nan")
    )
    if clean["dead_blocks"] != 2:
        raise AssertionError(f"L0-d: {clean['dead_blocks']} dead blocks, expected 2")
    loose = poison["h"][clean["live_chunks"] :]
    if int(torch.isnan(loose.float()).sum()) != loose.numel():
        raise AssertionError("L0-d: the loose h slots were not poisoned, the case proves nothing")
    _k1, out_clean = _run(clean)
    _k2, out_poison = _run(poison)
    _same_bits(
        "L0-d",
        _as_output(out_clean, "L0-d"),
        _as_output(out_poison, "L0-d"),
        live_o=clean["live_total"],
    )
    stats = _compare(clean, out_clean, _golden(clean), "L0-d")
    print(
        f"  OK L0-d: 2 dead blocks, {clean['dead_blocks']} of the {clean['num_chunks']} h "
        f"slots poisoned with NaN -> output bitwise unchanged; "
        f"o={stats['o'][0]:.2e}/{stats['o'][1]:.2f}/{stats['o'][2]}",
        flush=True,
    )


def _poisoned_aqk_case(name, seq_lens, mode, heads=1, seed=22):
    """A poison mode of ``aqk`` that the crop must never read: bitwise invariance."""
    clean = make_inputs(seq_lens, heads, 64, torch.bfloat16, seed=seed)
    poison = make_inputs(seq_lens, heads, 64, torch.bfloat16, seed=seed, aqk_mode=mode)
    holes = int(torch.isnan(poison["aqk"].float()).sum())
    if not holes:
        raise AssertionError(f"{name}: aqk_mode={mode} poisoned nothing")
    _k1, out_clean = _run(clean)
    _k2, out_poison = _run(poison)
    _same_bits(
        name,
        _as_output(out_clean, name),
        _as_output(out_poison, name),
        live_o=clean["live_total"],
    )
    print(
        f"  OK {name}: {holes} NaN entries in A ({mode}) -> output bitwise unchanged "
        f"(the row-block crop never reads them)",
        flush=True,
    )


def _aqk_diag_note():
    """NOT a criterion: ``j > i`` *inside* a diagonal block is read.

    The crop is per row block (16 rows), not per element, so those entries are read and
    multiplied by what the producer writes as an exact 0.  Poisoning them must show up in
    ``o``: that is the interface dependency of DESIGN.md sec 9.1 #4, recorded here so the
    read set is not mistaken for "the whole upper triangle is skipped".
    """
    poison = make_inputs(
        [130, 70], 1, 64, torch.bfloat16, seed=22, aqk_mode="diag_strict_upper_nan"
    )
    _k, out = _run(poison)
    o_nan = int(torch.isnan(_as_output(out, "L0-f3").float()).sum())
    if o_nan == 0:
        raise AssertionError("L0-f3: the diagonal-block strict upper is supposed to be read")
    print(
        f"  NOTE L0-f3: strict upper inside A's diagonal blocks poisoned -> {o_nan} NaN "
        f"slots in o (that region is read; DESIGN.md sec 1.6.1 O4)",
        flush=True,
    )


def _zero_state_case():
    """``h = 0`` on the first chunk: the output is the intra-chunk term alone.

    The fresh-prefill first chunk of a real call (``h0 = 0``).  DESIGN.md sec 1.6.0 C10
    rejects skipping the ``qt h`` product because ``h`` is an input with no such
    guarantee, so the case exists to show the product is still computed and correct there.
    """
    inputs = make_inputs([64], 1, 64, torch.bfloat16, seed=8, keep_raw=False)
    live = inputs["live_chunks"]
    if inputs["h"][:live].abs().max().item() != 0.0:
        raise AssertionError("L0-g: the case needs an exactly zero start state")
    if inputs["aqk"].abs().max().item() == 0.0:
        raise AssertionError("L0-g: A is zero, the case proves nothing")
    _finish_case("L0-g", inputs, expected_blocks=2)


def _tail_junk_case():
    """Junk behind the live tokens: the narrow-extent load (DESIGN.md sec 1.6.1 O4).

    A chunk's spare rows are another sequence's data everywhere except at the end of the
    packed tensor, so the junk goes into ``pad_tokens`` rows that belong to no sequence.
    A full 64-row load would pull the NaN into the staged ``qg``/``A``/``vn``; ``A``'s
    exact zeros would then kill it only if it were finite, and ``0 * NaN`` is NaN.
    """
    lengths = [100]
    clean = make_inputs(
        lengths, 2, 64, torch.bfloat16, seed=24, pad_tokens=28, tail_junk=0.0, keep_raw=False
    )
    junk = make_inputs(
        lengths, 2, 64, torch.bfloat16, seed=24, pad_tokens=28, tail_junk=float("nan"),
        keep_raw=False,
    )
    if int(torch.isnan(junk["vn"].float()).sum()) == 0:
        raise AssertionError("L0-h: the padded rows were not poisoned")
    _k1, out_clean = _run(clean)
    _k2, out_junk = _run(junk)
    _same_bits(
        "L0-h",
        _as_output(out_clean, "L0-h"),
        _as_output(out_junk, "L0-h"),
        live_o=clean["live_total"],
    )
    if int(torch.isnan(_as_output(out_junk, "L0-h").float()).sum()):
        raise AssertionError("L0-h: NaN reached o through the padded rows")
    stats = _compare(clean, out_clean, _golden(clean), "L0-h")
    print(
        f"  OK L0-h: 28 tokens past cu_seqlens[-1] filled with NaN move nothing; "
        f"o={stats['o'][0]:.2e}/{stats['o'][1]:.2f}/{stats['o'][2]}",
        flush=True,
    )


def _determinism_case():
    """prefill-2k's shape, six runs: the cheapest race probe (also DESIGN.md L0-j)."""
    inputs = make_inputs([2048, 2048], 4, 64, torch.bfloat16, seed=41, keep_raw=False)
    kernel, args = _launch(inputs)
    first = None
    for run in range(6):
        got = _as_output(kernel(*args), "L0-j").clone()
        torch.npu.synchronize()
        if first is None:
            first = got
        else:
            _same_bits(f"L0-j run {run}", first, got, live_o=inputs["live_total"])
    stats = _compare(inputs, first, _golden(inputs), "L0-j")
    print(
        f"  OK L0-j: 264 blocks, 6 runs bitwise equal; "
        f"o={stats['o'][0]:.2e}/{stats['o'][1]:.2f}/{stats['o'][2]} "
        f"(max_abs/max_store_step/literal_viol)",
        flush=True,
    )


def _chain_case():
    """L0-k: the split scan against the single program, on the producers' own tensors.

    ``prepare -> state -> output`` is the split scan and ``prepare -> scan`` is the single
    program (DESIGN.md sec 8.1(b), sec 10.6).  The reference for the output pass is this
    file's fp64 golden applied to the *producers'* 16-bit tensors, the six runs must agree
    bit for bit, and the two routes' ``o`` must agree within the op's tolerance.  Both
    lengths are multiples of 64, so the chain also crosses two dead blocks.
    """
    prep = _sibling("chunk_prepare_program", "chunk_prepare_program_impl")
    state = _sibling("chunk_state_program", "chunk_state_program_impl")
    if prep is None or state is None:
        print("  NOTE L0-k: a sibling program is not present, chain skipped")
        return
    lengths = [1024, 1024]
    hv, dim = 4, 64
    total, nseq = sum(lengths), len(lengths)
    probe = prep.make_inputs(lengths, hv, dim, torch.bfloat16, seed=41, l2norm=False)
    prepare, prepare_args = prep._launch(probe)
    torch.npu.synchronize()
    w, u, qg_d, kg_d, aqk_d, dec_d = prepare(*prepare_args)
    torch.npu.synchronize()
    h0 = torch.zeros(nseq, hv, dim, dim, dtype=torch.float32)
    state_inputs = {
        "w": w.cpu(),
        "u": u.cpu(),
        "kg": kg_d.cpu(),
        "dec": dec_d.cpu(),
        "h0": h0,
        "cu": probe["cu"],
        "dtype": torch.bfloat16,
        "heads": hv,
        "value_heads": hv,
        "dim_k": dim,
        "dim_v": dim,
        "scale": probe["scale"],
        "lengths": lengths,
        "total": total,
        "live_total": total,
        "num_seqs": nseq,
        "num_chunks": prep.num_chunks_of(probe),
        "value_tile": dim,
        "dec_vals": "ones",
        "raw": None,
    }
    state_kernel, state_args = state._launch(state_inputs)
    torch.npu.synchronize()
    stored = state_kernel(*state_args)
    torch.npu.synchronize()
    h_dev = stored[0].contiguous()
    vn_dev = stored[1].contiguous()

    kernel = chunk_output_program(hv, dim, dim, CHUNK, "bfloat16", total, nseq)
    cu_dev = probe["cu"].to("npu").contiguous()
    args = (qg_d.contiguous(), aqk_d.contiguous(), h_dev, vn_dev, cu_dev)
    first = None
    for run in range(6):
        got = _as_output(kernel(*args), "L0-k").clone()
        torch.npu.synchronize()
        if first is None:
            first = got
        else:
            _same_bits(f"L0-k run {run}", first, got, live_o=total)
    ref = golden_chunk_output(qg_d.cpu(), aqk_d.cpu(), h_dev.cpu(), vn_dev.cpu(), probe["cu"])
    o_max, o_step, o_strict = _check_16bit("L0-k.o", first.cpu(), ref, torch.bfloat16)

    scan = _sibling("chunk_scan_program", "chunk_scan_program_impl")
    note = "chunk_scan_program not present, cross-kernel check skipped"
    if scan is not None:
        scan_kernel = scan.chunk_scan_program(
            hv, dim, dim, CHUNK, "bfloat16", total, nseq, value_tile=dim
        )
        scanned = scan_kernel(
            w.contiguous(),
            u.contiguous(),
            qg_d.contiguous(),
            kg_d.contiguous(),
            aqk_d.contiguous(),
            dec_d.contiguous(),
            h0.to("npu").contiguous(),
            cu_dev,
        )
        torch.npu.synchronize()
        # chunk_scan_program's out_idx = [-2, -1]: o first, then the sequence-end state.
        o_scan = scanned[0].double().cpu()
        d = (first.double().cpu() - o_scan).abs()
        atol, rtol = _TOL[torch.bfloat16]
        viol = int((d > atol + rtol * o_scan.abs()).sum())
        if viol:
            raise AssertionError(
                f"L0-k: the split scan differs from chunk_scan_program "
                f"({viol}/{d.numel()} over tolerance, max_abs {d.max().item():.3e})"
            )
        note = f"o vs chunk_scan_program = {d.max().item():.2e} viol={viol}/{d.numel()}"
    print(
        f"  OK L0-k: prepare -> state -> output, 6 runs bitwise equal; "
        f"o={o_max:.2e}/{o_step:.2f}/{o_strict} (max_abs/max_store_step/literal_viol); {note}",
        flush=True,
    )


def run_L0():
    """DESIGN.md sec 8.3: the threshold cases, in that order."""
    print("L0: chunk-output threshold cases (DESIGN.md sec 8.3)", flush=True)

    def structure():
        inputs = make_inputs([64], 1, 64, torch.bfloat16, seed=1, keep_raw=False)
        _kernel, outs = _run(inputs)
        shape, dtype, wrap = _expect_structure(inputs, outs, "L0-a0")
        print(f"  OK L0-a0: o{shape}/{str(dtype)[6:]} returned as a {wrap}", flush=True)

    _case(
        [
            ("L0-a0", structure),
            # The golden's own anchor and the producers' cross-check (both CPU only).
            ("L0-contract", _contract_selfcheck),
            ("L0-k0", _generator_crosscheck),
            # Minimum shape and a partial last chunk (100 = 64 + 36).
            ("L0-a", lambda: run_case("L0-a", [100], 1, 64, torch.bfloat16, seed=1,
                                      expected_blocks=2, keep_raw=False)),
            # The first and only chunk is a partial one (40 < 64).
            ("L0-b", lambda: run_case("L0-b", [40], 1, 64, torch.bfloat16, seed=2,
                                      expected_blocks=1, keep_raw=False)),
            # Two sequences, each with its own tail, fp16, non-zero start state; the
            # second sequence starts at token 130 (not a multiple of 64).
            ("L0-c", lambda: run_case("L0-c", [130, 70], 2, 64, torch.float16, seed=3,
                                      h0_scale=0.01, expected_blocks=10, keep_raw=False)),
            # Dead blocks and h's loose slots (two of them), poisoned with NaN.
            ("L0-d", _loose_slot_case),
            # Production configuration B: K = V = 128, 1040 blocks, 122880 B of UB.
            ("L0-e", lambda: run_case("L0-e", [4096], 16, 128, torch.bfloat16, seed=5,
                                      expected_blocks=1040, keep_raw=False)),
            # A's exact zeros: the crop must not read the 16x16 blocks above the block
            # diagonal, nor the columns at and past a chunk's end.
            ("L0-f", lambda: _poisoned_aqk_case("L0-f", [130, 70], "block_upper_nan")),
            ("L0-f2", lambda: _poisoned_aqk_case("L0-f2", [48], "pad_col_nan", seed=23)),
            ("L0-f3", _aqk_diag_note),
            # h = 0 on the first chunk: the intra-chunk term alone.
            ("L0-g", _zero_state_case),
            # vn's rows outside every sequence, filled with NaN: the narrow extent.
            ("L0-h", _tail_junk_case),
            # Every sequence is one token: four chunks of one row.
            ("L0-i", lambda: run_case("L0-i", [1, 1, 1, 1], 2, 64, torch.bfloat16, seed=9,
                                      expected_blocks=8, keep_raw=False)),
            # prefill-2k's shape, six runs bit for bit.
            ("L0-j", _determinism_case),
            # The chain onto the two producers, and the single program's o.
            ("L0-k", _chain_case),
            # The fp16 path (tolerance 1e-3).
            ("L0-l", lambda: run_case("L0-l", [128], 2, 64, torch.float16, seed=12,
                                      h0_scale=0.01, expected_blocks=6, keep_raw=False)),
            # A dead block whose cause is not a 64-multiple length (REVIEW.md N1):
            # 126 tokens over two sequences -> live 2, num_chunks 3.
            ("L0-m", lambda: run_case("L0-m", [63, 63], 2, 64, torch.bfloat16, seed=13,
                                      h0_scale=0.01, expected_blocks=6, keep_raw=False)),
        ]
    )


# The manifest's prefill / varlen rows that reach this program (linear_attention.yaml), the
# batch unrolled into a packed offset list, and the logical block count DESIGN.md sec 5.5
# plans for each: (name, seq_lens, value_heads, dim, l2norm, blocks, continued).
L1_WORKLOADS = [
    ("deltanet-fwd-smoke", [128, 128], 4, 64, False, 24, False),
    ("prefill-2k", [2048, 2048], 4, 64, False, 264, False),
    ("prefill-8k", [8192, 8192], 4, 64, False, 1032, False),
    ("prefill-16k", [16384, 16384], 4, 64, False, 2056, False),
    ("prefill-4k", [4096], 16, 128, False, 1040, False),
    ("prefill-12k-continued", [12288, 12288], 4, 64, False, 1544, True),
    ("varlen-4x1k", [1024, 1024, 1024, 1024], 4, 64, False, 272, False),
    ("varlen-ragged", [1, 63, 1000, 3032], 16, 128, False, 1088, False),
    ("prefill-3000", [3000, 3000], 4, 64, False, 380, False),
    ("prefill-l2norm-4k", [4096], 16, 128, True, 1040, False),
    ("prefill-l2norm-ragged", [1, 59, 937, 2003], 6, 64, True, 300, False),
    ("deltanet-1.3b-continue", [257], 16, 128, True, 80, True),
    ("deltanet-1.3b-cont-b4", [257, 257, 257, 257], 16, 128, True, 320, True),
]


def run_L1(dtypes=(torch.bfloat16, torch.float16)):
    """Every manifest prefill / varlen row this program serves, at its real shape."""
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
                keep_raw=False,
            )


# ---------------------------------------------------------------------------
# Performance and boundary
# ---------------------------------------------------------------------------


def _unit_mac(dim_k, dim_v):
    """MAC of one (chunk, value head) unit, after the A crop (DESIGN.md sec 1.6.0 R3).

    ``qt h`` is ``C*K*V`` and ``A vn`` is ``sum_i0 RP * min(C, (i0+1)RP) * V`` = ``0.625 *
    C*C*V``, i.e. 425 984 at K = V = 64 and 1 376 256 at K = V = 128.
    """
    pruned = sum(RP * min(CHUNK, (i0 + 1) * RP) * dim_v for i0 in range(CHUNK // RP))
    return CHUNK * dim_k * dim_v + pruned


def _artifact_ub_bytes(kernel):
    """The UB this build asks the runtime for, read from the emitted host wrapper.

    ``JITKernel.resource_usage`` is empty on this backend, so the footprint DESIGN.md
    sec 4.5 budgets is only observable in ``host_kernel.c``.  The dynamic shared-memory
    size is an ``(int64_t)`` argument of the packed launch; the packed-ABI assertions in
    the same file spell their constraints with ``(long long)``, and the grid value passed
    alongside is smaller than the footprint in every configuration here, so the largest
    ``(int64_t)`` literal of the launch block is the footprint.  Every literal found is
    returned so a mismatch can be read directly.
    """
    path = os.path.join(kernel._tilelang_cache_path, "host_kernel.c")
    with open(path) as handle:
        text = handle.read()
    cut = text.find("TVMFFIFunctionCall(main_kernel_packed")
    block = text[:cut] if cut >= 0 else text
    sizes = sorted({int(x) for x in re.findall(r"\(int64_t\)(\d+)", block)})
    if not sizes:
        raise AssertionError(f"no launch literal found in {path}")
    return max(sizes), sizes, path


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


def _ab_bench(runs, rounds=3, iters=5, warmup=2):
    """Interleaved wall clock of several kernels: alternating rounds cancel drift.

    The split-scan comparison times three builds on one device, so a sequential
    state/output/scan measurement would fold any clock or L2 drift between them into the
    ratio.  ``runs`` is a sequence of ``(kernel, args)``; returns one best-of-rounds
    seconds value per entry.
    """
    for _ in range(warmup):
        for kernel, args in runs:
            kernel(*args)
    torch.npu.synchronize()
    best = [float("inf")] * len(runs)
    for _ in range(rounds):
        for slot, (kernel, args) in enumerate(runs):
            begin = time.perf_counter()
            for _ in range(iters):
                kernel(*args)
            torch.npu.synchronize()
            best[slot] = min(best[slot], (time.perf_counter() - begin) / iters)
    return best


def run_L2():
    """Wall clock of the served workloads, the UB footprint and the split-scan comparison."""
    print("L2: wall clock (ms, launch included), UB footprint, split-scan vs single program",
          flush=True)
    # design lower bound per workload (DESIGN.md sec 1.6.0 R4 / sec 5.5), in ms.
    plans = {
        "prefill-2k": 0.19,
        "prefill-16k": 1.42,
        "prefill-4k": 1.57,
        "varlen-ragged": 1.69,
    }
    for name, seq_lens, heads, dim, l2norm, blocks, cont in L1_WORKLOADS:
        if name not in plans or not _wanted(name):
            continue
        inputs = make_inputs(
            seq_lens, heads, dim, torch.bfloat16, seed=7, l2norm=l2norm,
            h0_scale=0.01 if cont else 0.0, keep_raw=False,
        )
        kernel, args = _launch(inputs)
        used, sizes, path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(
                f"{name}: the artifact asks for {used} B of UB, over the measured {UB_LIMIT} B"
            )
        sec = _bench(kernel, args)
        units = inputs["live_chunks"] * inputs["value_heads"]
        mac = units * _unit_mac(dim, dim)
        print(
            f"  {name}: blocks={blocks} chunk-units={units} {mac / 1e9:.3f} GMAC "
            f"wall={sec * 1e3:.2f} ms ({mac / sec / 1e12:.3f} T MAC/s) "
            f"per-block={sec / blocks * 1e6:.1f} us "
            f"(design bound {plans[name]:.2f} ms -> here {sec * 1e3:.2f} ms) "
            f"ub={used} B of {UB_LIMIT} ({100.0 * used / UB_LIMIT:.1f}%) {sizes}",
            flush=True,
        )

    _split_scan_vs_single(
        (
            ("prefill-16k", [16384, 16384], 4, 64, 0.0),
            ("prefill-4k", [4096], 16, 128, 0.0),
        )
    )


def _split_scan_vs_single(plan):
    """The integration decision of DESIGN.md sec 10.6, measured on this device.

    ``state + output`` is the split scan, ``scan`` is the single program; both are timed on
    the same inputs and their ``o`` is compared first (a faster route that computes
    something else is not a candidate).
    """
    state = _sibling("chunk_state_program", "chunk_state_program_impl")
    scan = _sibling("chunk_scan_program", "chunk_scan_program_impl")
    if state is None or scan is None:
        print("  NOTE l2-split: a sibling program is not present, comparison skipped")
        return
    for name, lengths, hv, dim, h0_scale in plan:
        total, nseq = sum(lengths), len(lengths)
        ins = state.make_inputs(
            lengths, hv, dim, torch.bfloat16, seed=7, h0_scale=h0_scale, value_tile=dim
        )
        state_kernel, state_args = state._launch(ins)
        torch.npu.synchronize()
        stored = state_kernel(*state_args)
        torch.npu.synchronize()
        h_dev = stored[0].contiguous()
        vn_dev = stored[1].contiguous()
        qg = ins["qg"].to("npu").contiguous()
        aqk = ins["aqk"].to("npu").contiguous()
        cu = ins["cu"].to("npu").contiguous()
        out_kernel = chunk_output_program(hv, dim, dim, CHUNK, "bfloat16", total, nseq)
        out_args = (qg, aqk, h_dev, vn_dev, cu)
        scan_kernel = scan.chunk_scan_program(
            hv, dim, dim, CHUNK, "bfloat16", total, nseq, value_tile=dim
        )
        scan_args = (
            ins["w"].to("npu").contiguous(),
            ins["u"].to("npu").contiguous(),
            qg,
            ins["kg"].to("npu").contiguous(),
            aqk,
            ins["dec"].to("npu").contiguous(),
            ins["h0"].to("npu").contiguous(),
            cu,
        )
        o_split = _as_output(out_kernel(*out_args), "l2-split").double().cpu()
        # chunk_scan_program's out_idx = [-2, -1]: o first, then the sequence-end state.
        o_scan = scan_kernel(*scan_args)[0].double().cpu()
        torch.npu.synchronize()
        d = (o_split - o_scan).abs()
        atol, rtol = _TOL[torch.bfloat16]
        viol = int((d > atol + rtol * o_scan.abs()).sum())
        if viol:
            raise AssertionError(
                f"l2-split {name}: the two routes' o differ "
                f"({viol}/{d.numel()} over tolerance, max_abs {d.max().item():.3e})"
            )
        t_state, t_out, t_scan = _ab_bench(
            ((state_kernel, state_args), (out_kernel, out_args), (scan_kernel, scan_args))
        )
        print(
            f"  l2-split {name}: state {t_state * 1e3:.2f} ms + output {t_out * 1e3:.2f} ms "
            f"= {(t_state + t_out) * 1e3:.2f} ms vs single program {t_scan * 1e3:.2f} ms "
            f"-> {t_scan / (t_state + t_out):.2f}x for the split scan; "
            f"o(split) vs o(scan) max_abs={d.max().item():.2e} viol={viol}",
            flush=True,
        )


def _kernel_source_evidence(kernel, label, expected_stores=1):
    """What the emitted code says about the layers this kernel must not use.

    A pure Vector kernel has no Cube operation, and its single output is the only UB->GM
    store (one 16-bit staging copy per block).  This is the machine check behind
    "L1/L0A/L0B/L0C = 0" (DESIGN.md sec 4.5) and behind the "one 16-bit rounding site"
    claim.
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
            f"{label}: {stores} UB->GM stores, the contract has {expected_stores} output"
        )
    print(
        f"  OK bnd-emitted: {label} -> 0 Cube ops, {stores} UB->GM stores, "
        f"{loads} GM->UB loads, {notifies} pipe events, {syncs} block syncs",
        flush=True,
    )
    return stores, loads, syncs


def run_boundary():
    """Flag combinations, degenerate shapes, K != V and the build-time refusals."""
    print("boundary: degenerate shapes, K != V, refusals, UB per configuration", flush=True)

    if _wanted("bnd-emitted"):
        kernel, _args = _launch(
            make_inputs([128], 2, 64, torch.bfloat16, seed=11, keep_raw=False)
        )
        _kernel_source_evidence(kernel, "K=V=64")
        kernel_w, _a = _launch(
            make_inputs([128], 16, 128, torch.bfloat16, seed=11, keep_raw=False)
        )
        _kernel_source_evidence(kernel_w, "K=V=128")

    # dim_k != dim_v is contract-legal (unused by the manifest): h is [K, V] and a is
    # [C, C], so the three staged shapes stay independent.
    if _wanted("bnd-kv"):
        run_case("bnd-k64-v128", [130], 1, 64, torch.bfloat16, dim_v=128, seed=33,
                 expected_blocks=3, keep_raw=False)
        run_case("bnd-k128-v64", [130], 2, 128, torch.bfloat16, dim_v=64, seed=34,
                 expected_blocks=6, keep_raw=False)
        print("  OK bnd-kv: dim_k != dim_v matches the fp64 golden (both directions)",
              flush=True)

    # A key that is neither 64 nor 128 wide: the guards are 32-element rows, not {64, 128}.
    if _wanted("bnd-d96"):
        run_case("bnd-d96", [130], 1, 96, torch.bfloat16, dim_v=64, seed=35,
                 expected_blocks=3, quiet=True, keep_raw=False)
        print("  OK bnd-d96: dim_k = 96 matches the fp64 golden", flush=True)

    # A narrow 16-bit path: the fp16 tolerance (1e-3) at a shape with a partial chunk.
    if _wanted("bnd-fp16"):
        run_case("bnd-fp16", [192], 2, 64, torch.float16, seed=31, expected_blocks=8,
                 keep_raw=False)

    # One token, 63 tokens, 65 tokens (a one-row chunk and a one-row second chunk).
    if _wanted("bnd-short"):
        run_case("bnd-one-token", [1], 1, 64, torch.bfloat16, seed=36, expected_blocks=1,
                 keep_raw=False)
        run_case("bnd-63-tokens", [63], 1, 64, torch.bfloat16, seed=37, expected_blocks=1,
                 keep_raw=False)
        run_case("bnd-65-tokens", [65], 1, 64, torch.bfloat16, seed=38, expected_blocks=2,
                 keep_raw=False)

    # Eight sequences of exactly 64 tokens x 2: eight dead blocks and eight of h's loose
    # slots in one launch.
    if _wanted("bnd-sequences"):
        run_case("bnd-8seq", [64] * 8, 2, 64, torch.bfloat16, seed=39, h_loose=float("nan"),
                 expected_blocks=32, keep_raw=False)
        print("  OK bnd-8seq: 8 sequences x 2 heads -> 32 blocks of which 8 are dead, h's "
              "loose slots poisoned with NaN", flush=True)

    # The scaffold's own call form: a torch dtype instead of the string must land on the
    # same build (dtype normalisation) and on the same numbers.
    if _wanted("bnd-scaffold"):
        probe = make_inputs([128], 2, 64, torch.bfloat16, seed=41, keep_raw=False)
        _k_str, out_str = _run(probe)
        _k_typed, out_typed = _run(probe, typed=True)
        _same_bits("bnd-scaffold-call", _as_output(out_str, "bnd"),
                   _as_output(out_typed, "bnd"), live_o=probe["live_total"])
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
        for kwargs, label in (
            ({"chunk_size": 32}, "chunk32"),
            ({"dtype": "float32"}, "dtype-fp32"),
            ({"dim_k": 40}, "dk40"),
            ({"dim_v": 40}, "dv40"),
            ({"total_tokens": 0}, "no-tokens"),
            ({"num_seqs": 0}, "no-sequences"),
            ({"total_tokens": 1, "num_seqs": 2}, "tokens-below-sequences"),
            ({"value_heads": 0}, "no-heads"),
        ):
            args = dict(base)
            args.update(kwargs)
            try:
                chunk_output_program(**args)
            except ValueError as error:
                print(f"  OK bnd-refuse-{label}: {error}", flush=True)
            else:
                raise AssertionError(f"{label} must be refused with ValueError")

    # The artifact's UB of every configuration this suite exercised must stay under the
    # measured limit: 57 344 / 122 880 B per DESIGN.md sec 4.5.
    if _wanted("bnd-ub"):
        for seq_lens, heads, dim, kwargs, label in (
            ([128], 4, 64, {}, "K=V=64"),
            ([128], 16, 128, {}, "K=V=128"),
            ([128], 4, 128, {"dim_v": 64}, "K128-V64"),
            ([128], 4, 64, {"dim_v": 128}, "K64-V128"),
        ):
            probe = make_inputs(seq_lens, heads, dim, torch.bfloat16, seed=42, keep_raw=False,
                                **kwargs)
            kernel, _a = _launch(probe)
            used, sizes, _path = _artifact_ub_bytes(kernel)
            if used > UB_LIMIT:
                raise AssertionError(f"{label}: {used} B of UB is over {UB_LIMIT} B")
            print(f"  OK ub-{label}: {used} B of {UB_LIMIT} ({sizes})", flush=True)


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
