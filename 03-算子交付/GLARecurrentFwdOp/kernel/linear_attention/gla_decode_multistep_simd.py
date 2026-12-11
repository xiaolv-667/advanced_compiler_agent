"""Native-SIMD multi-step GLA decode body (T = 2..8, DK = DV = 128, 16-bit dtype).

One call advances the recurrence by ``T`` tokens, so the state is fetched and
written once per call instead of once per token: the HBM traffic per token drops
from 64 KiB to ``64/T`` KiB.

Layout follows the GLA family's BTHD convention (``call_spec.GLAChunkFwdInterface``):
``q/k/gk`` are ``[B, T, H, DK]``, ``v/o`` are ``[B, T, H, DV]`` and the state stays
``[B, H, DK, DV]`` (it has no token axis).  A single token (``T = 1``) is not built
here: ``build_any`` forwards it to the sealed single-step body, which is untouched.

Loop inversion
--------------
The step loop is *inside* the row loop (outer ``dk``, inner ``t``).  If ``t`` were
outer, every step would pay the full row pass and ``T = 4`` would cost ``4 x 24``
us of vector work.  Inverted, a state row is loaded and widened once
(``vlds_norm + 2 vcvt``), then stays in two fp32 registers while all ``T`` steps
update it and accumulate their readouts, and is narrowed/written once at the end::

    for dk in 0..127:                       # one 256 B state row
        s0, s1 = widen(state_ub[dk])        # once
        for t in 0..T-1:                    # compile-time unrolled
            s = s*decay[t][dk] + v[t]*k[t][dk]
            o_acc[t] += s * q[t][dk]
        state_ub[dk] = narrow(s0, s1)       # once

That is ``7 + 9T`` vector instructions per row: 20/step for the sealed single-step
body, 12.5 (T=2), 10.75 (T=4), and 10.75 (T=8, two BT=4 blocks: a single
8-step block spills the 32 vector registers).  The row loop is unrolled by 2, not 8:
the state-row pair for every unrolled row stays live in registers, so 4 rows plus
``v``/``acc`` already exceeds the 32-register file and the measured time triples.  The update is written as ``vmul`` +
``vmadd`` (``dst = dst*src0 + src1``) so the row registers are updated in place
with no register move.

Numerics: the row is carried in fp32 across all ``T`` steps and narrowed only on
write-back (mode A).  The fp32 PyTorch reference does the same, so this is closer
to it than "T separate single-step calls", which narrow the state to the token
dtype between steps.  ``exact_steps=True`` builds the mode-B control body that
narrows after every step, for measuring that difference; it is never the default.

Safety
------
* The state load pins ``l2_cache_ctrl=_STATE_L2`` = ``notalloc_clean`` (mode 5).
  ``notalloc_drop`` (mode 6) silently zeroes the source on the first call through
  the op path on this CANN/TileLang pair; see the single-step module.
* ``new_state`` may alias ``state``: a work item reads its whole state tile into
  UB before writing anything, and only touches its own ``(request, head)``.
* ``q/k/gk/v`` are BTHD, so each head's ``T`` rows are ``T`` separate 256 B bursts;
  that is 4*T bursts per slot against one 32 KiB state burst.
"""

import functools

import tilelang
import tilelang.ascend.language as T

_STATE_L2 = "notalloc_clean"


def _align_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def ub_bytes(dim_k, dim_v, dtype, works, seq_len, chunks=None):
    """Peak UB of the multi-step body, in bytes."""
    slots = 1 if works <= 56 else 3
    width = 4 if dtype == "float32" else 2
    dv_pad = _align_up(dim_v, 32)
    per_slot = dim_k * dv_pad * width          # state
    per_slot += seq_len * dim_k * 4            # decay (fp32)
    per_slot += 2 * seq_len * dim_k * 4        # q32 / k32
    per_slot += 3 * seq_len * dim_k * width    # q/k/g raw
    per_slot += seq_len * dv_pad * 4           # v32
    per_slot += 2 * seq_len * dv_pad * width   # v/o raw
    return slots * per_slot


def registers(seq_len):
    """Vector registers live across the row loop: accumulators + v + row + temps."""
    return 4 * seq_len + 10


@functools.lru_cache(maxsize=64)
def _decode_multi(batch, heads, dim_k, dim_v, seq_len, scale, dtype,
                  unroll, chunks, exact_steps, pregate):
    assert dim_v == 128 and dim_k == 128, "the SIMD body is specialised to 128x128"
    assert 1 <= seq_len <= 8, "multi-step body serves T = 1..8 (T=1 only for A/B)"
    assert dim_k % unroll == 0, "the row loop must tile dim_k exactly"
    assert sum(chunks) == seq_len and max(chunks) <= 4, chunks
    dv_pad = _align_up(dim_v, 32)
    works = batch * heads
    blocks = min(works, 56)
    steps = (works + blocks - 1) // blocks
    nslot = 1 if works <= 56 else 3
    vdtype = dtype + "x128"

    @T.prim_func
    def main(
        Q: T.Tensor((batch, seq_len, heads, dim_k), dtype),
        K: T.Tensor((batch, seq_len, heads, dim_k), dtype),
        V: T.Tensor((batch, seq_len, heads, dim_v), dtype),
        Gk: T.Tensor((batch, seq_len, heads, dim_k), dtype),
        State: T.Tensor((batch, heads, dim_k, dim_v), dtype),
        O: T.Tensor((batch, seq_len, heads, dim_v), dtype),
        NewState: T.Tensor((batch, heads, dim_k, dim_v), dtype),
    ):
        with T.Kernel(blocks) as bx:
            state_ub = T.alloc_shared((nslot, dim_k, dv_pad), dtype)
            decay = T.alloc_shared((nslot, seq_len, dim_k), "float32")
            q32 = T.alloc_shared((nslot, seq_len, dim_k), "float32")
            k32 = T.alloc_shared((nslot, seq_len, dim_k), "float32")
            v32 = T.alloc_shared((nslot, seq_len, dv_pad), "float32")
            q_raw = T.alloc_shared((nslot, seq_len, dim_k), dtype)
            k_raw = T.alloc_shared((nslot, seq_len, dim_k), dtype)
            g_raw = T.alloc_shared((nslot, seq_len, dim_k), dtype)
            v_raw = T.alloc_shared((nslot, seq_len, dv_pad), dtype)
            o_raw = T.alloc_shared((nslot, seq_len, dv_pad), dtype)

            # ---- prologue: first two units ----
            head0 = bx % heads
            req0 = bx // heads
            for t in range(seq_len):
                T.copy(Q[req0, t, head0, :], q_raw[0, t, :])
                T.copy(K[req0, t, head0, :], k_raw[0, t, :])
                T.copy(Gk[req0, t, head0, :], g_raw[0, t, :])
                T.copy(V[req0, t, head0, :], v_raw[0, t, :])
            T.copy(State[req0, head0, :, :], state_ub[0, :, :],
                   l2_cache_ctrl=_STATE_L2)
            T.ascend_set_flag("MTE2_V", 0)

            u1 = blocks + bx
            if u1 < works:
                head1 = u1 % heads
                req1 = u1 // heads
                for t in range(seq_len):
                    T.copy(Q[req1, t, head1, :], q_raw[1, t, :])
                    T.copy(K[req1, t, head1, :], k_raw[1, t, :])
                    T.copy(Gk[req1, t, head1, :], g_raw[1, t, :])
                    T.copy(V[req1, t, head1, :], v_raw[1, t, :])
                T.copy(State[req1, head1, :, :], state_ub[1, :, :],
                       l2_cache_ctrl=_STATE_L2)
                T.ascend_set_flag("MTE2_V", 1)

            for step in T.serial(steps):
                work = step * blocks + bx
                if work < works:
                    cur = step % nslot
                    T.ascend_wait_flag("MTE2_V", cur)
                    head = work % heads
                    request = work // heads

                    # ---- widen q/k/v and compute all T decays, once per slot ----
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for t in T.Unroll(0, seq_len, 1, explicit=True):
                            gp = T.simd.vld(g_raw[cur, t, 0])
                            ge = T.simd.vcvt(gp, "float32", part=0)
                            go = T.simd.vcvt(gp, "float32", part=1)
                            if pregate:
                                # Gk carries the pre-gate activation x and the body
                                # applies gk = -softplus(x): decay = exp(gk) = 1/(1+e^x)
                                one = T.simd.vdup(T.float32(1.0), "float32")
                                dlo = T.simd.vdiv(
                                    one, T.simd.vadd(T.simd.vexp(ge, m32), one, m32), m32)
                                dhi = T.simd.vdiv(
                                    one, T.simd.vadd(T.simd.vexp(go, m32), one, m32), m32)
                            else:
                                dlo = T.simd.vexp(ge, m32)
                                dhi = T.simd.vexp(go, m32)
                            T.simd.vsts(decay[cur, t, 0], dlo, m32)
                            T.simd.vsts(decay[cur, t, 64], dhi, m32)
                            qp = T.simd.vld(q_raw[cur, t, 0])
                            T.simd.vsts(q32[cur, t, 0],
                                        T.simd.vcvt(qp, "float32", part=0), m32)
                            T.simd.vsts(q32[cur, t, 64],
                                        T.simd.vcvt(qp, "float32", part=1), m32)
                            kp = T.simd.vld(k_raw[cur, t, 0])
                            T.simd.vsts(k32[cur, t, 0],
                                        T.simd.vcvt(kp, "float32", part=0), m32)
                            T.simd.vsts(k32[cur, t, 64],
                                        T.simd.vcvt(kp, "float32", part=1), m32)
                            vp = T.simd.vld(v_raw[cur, t, 0])
                            T.simd.vsts(v32[cur, t, 0],
                                        T.simd.vcvt(vp, "float32", part=0), m32)
                            T.simd.vsts(v32[cur, t, 64],
                                        T.simd.vcvt(vp, "float32", part=1), m32)
                    T.ascend_set_flag("V_S", 3)
                    T.ascend_wait_flag("V_S", 3)

                    # ---- outer dk, inner t: the row lives in two fp32 registers ----
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16)
                        for blk in tuple(range(len(chunks))):
                            t0 = sum(chunks[:blk])
                            tn = chunks[blk]
                            v0 = T.simd.alloc_local((tn,), "float32")
                            v1 = T.simd.alloc_local((tn,), "float32")
                            acc_e = T.simd.alloc_local((tn,), "float32")
                            acc_o = T.simd.alloc_local((tn,), "float32")
                            for i in tuple(range(tn)):
                                v0[i] = T.simd.vld(v32[cur, t0 + i, 0])
                                v1[i] = T.simd.vld(v32[cur, t0 + i, 64])
                                acc_e[i] = T.simd.vdup(T.float32(0.0), "float32")
                                acc_o[i] = T.simd.vdup(T.float32(0.0), "float32")
                            s0 = T.simd.alloc_local(1, "float32")
                            s1 = T.simd.alloc_local(1, "float32")
                            n0 = T.simd.alloc_local(1, "float32")
                            n1 = T.simd.alloc_local(1, "float32")
                            nb0 = T.simd.alloc_local(1, dtype)
                            nb1 = T.simd.alloc_local(1, dtype)
                            merged = T.simd.alloc_local(1, "uint16")
                            for base in range(0, dim_k, unroll):
                                for j in T.Unroll(0, unroll, 1, explicit=True):
                                    dk = base + j
                                    sp = T.simd.vld(state_ub[cur, dk, 0])
                                    s0[0] = T.simd.vcvt(sp, "float32", part=0)
                                    s1[0] = T.simd.vcvt(sp, "float32", part=1)
                                    for i in tuple(range(tn)):
                                        # decay/q/k are stored even/odd
                                        # deinterleaved: index (dk>>1)+(dk&1)*64.
                                        idx = (dk >> 1) + (dk & 1) * 64
                                        dvec = T.simd.vld(decay[cur, t0 + i, idx],
                                                          dist="BRC_B32")
                                        kvec = T.simd.vld(k32[cur, t0 + i, idx],
                                                          dist="BRC_B32")
                                        qvec = T.simd.vld(q32[cur, t0 + i, idx],
                                                          dist="BRC_B32")
                                        n0[0] = T.simd.vmul(v0[i], kvec, m32)
                                        T.simd.vmadd(s0[0], dvec, n0[0], m32)
                                        n1[0] = T.simd.vmul(v1[i], kvec, m32)
                                        T.simd.vmadd(s1[0], dvec, n1[0], m32)
                                        T.simd.vmula(acc_e[i], s0[0], qvec, m32)
                                        T.simd.vmula(acc_o[i], s1[0], qvec, m32)
                                        if exact_steps:
                                            # mode-B control: narrow the row after
                                            # every step, exactly like T separate
                                            # single-step calls.
                                            nb0[0] = T.simd.vcvt(s0[0], dtype,
                                                                part=0, sat=False)
                                            nb1[0] = T.simd.vcvt(s1[0], dtype,
                                                                part=1, sat=False)
                                            merged[0] = T.simd.vor(
                                                T.reinterpret(nb0[0], "uint16x128"),
                                                T.reinterpret(nb1[0], "uint16x128"),
                                                m16)
                                            T.simd.vsts(state_ub[cur, dk, 0],
                                                        T.reinterpret(merged[0], vdtype),
                                                        m16)
                                            sp = T.simd.vld(state_ub[cur, dk, 0])
                                            s0[0] = T.simd.vcvt(sp, "float32", part=0)
                                            s1[0] = T.simd.vcvt(sp, "float32", part=1)
                                    nb0[0] = T.simd.vcvt(s0[0], dtype, part=0,
                                                         sat=False)
                                    nb1[0] = T.simd.vcvt(s1[0], dtype, part=1,
                                                         sat=False)
                                    merged[0] = T.simd.vor(
                                        T.reinterpret(nb0[0], "uint16x128"),
                                        T.reinterpret(nb1[0], "uint16x128"), m16)
                                    T.simd.vsts(state_ub[cur, dk, 0],
                                                T.reinterpret(merged[0], vdtype), m16)
                            for i in tuple(range(tn)):
                                ae = T.simd.vmuls(acc_e[i], T.float32(scale), m32)
                                ao = T.simd.vmuls(acc_o[i], T.float32(scale), m32)
                                ob0 = T.simd.vcvt(ae, dtype, part=0, sat=False)
                                ob1 = T.simd.vcvt(ao, dtype, part=1, sat=False)
                                omer = T.simd.vor(
                                    T.reinterpret(ob0, "uint16x128"),
                                    T.reinterpret(ob1, "uint16x128"), m16)
                                T.simd.vsts(o_raw[cur, t0 + i, 0],
                                            T.reinterpret(omer, vdtype), m16)

                    T.ascend_set_flag("V_MTE3", 4)
                    T.ascend_wait_flag("V_MTE3", 4)
                    for t in range(seq_len):
                        T.copy(o_raw[cur, t, :], O[request, t, head, :])
                    T.copy(state_ub[cur, :, :], NewState[request, head, :, :])
                    T.ascend_set_flag("MTE3_S", 5 + cur)

                    u2 = (step + 2) * blocks + bx
                    if u2 < works:
                        nxt = (step + 2) % nslot
                        if step >= 1:
                            T.ascend_wait_flag("MTE3_S", 5 + nxt)
                        head2 = u2 % heads
                        req2 = u2 // heads
                        for t in range(seq_len):
                            T.copy(Q[req2, t, head2, :], q_raw[nxt, t, :])
                            T.copy(K[req2, t, head2, :], k_raw[nxt, t, :])
                            T.copy(Gk[req2, t, head2, :], g_raw[nxt, t, :])
                            T.copy(V[req2, t, head2, :], v_raw[nxt, t, :])
                        T.copy(State[req2, head2, :, :], state_ub[nxt, :, :],
                               l2_cache_ctrl=_STATE_L2)
                        T.ascend_set_flag("MTE2_V", nxt)

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


_MEASURED_SPLITS = {2: (2,), 3: (3,), 4: (4,),
                    5: (3, 2), 6: (3, 3), 7: (3, 2, 2), 8: (4, 4)}


def split_chunks(seq_len, max_chunk=4):
    """Split ``seq_len`` into blocks of at most ``max_chunk`` steps.

    A single block is only feasible up to ``T = 4``: at ``T = 5`` the live set is
    ``4T + ~8 > 32`` vector registers and bisheng refuses with an explicit
    ``Vector Slots: 32 / Spilled`` error (`T = 5..8` all fail as one block).  Above
    that the block hands the row over through UB, never through GM.

    The split is a measured table, not a formula: for the two-block cases a
    four-step *first* block costs ~35% more than a three-step one (`b8-h64`:
    T=5 [4,1] 47.2 us vs [3,2] 34.6 us; T=6 [4,2] 56.2 vs [3,3] 39.8; T=7 [4,3]
    69.6 vs [3,4] 50.3), while [4,4] (T=8) is fine.  For T=7 a finer sweep put
    [3,2,2] at 48.5 us (6.93 us/token) ahead of [3,4] (50.6, 7.23) and [2,2,3]
    (48.9), so the table carries the three-block split there.
    """
    if seq_len in _MEASURED_SPLITS:
        return _MEASURED_SPLITS[seq_len]
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    raise ValueError(
        f"no measured chunk split for T={seq_len}; the vector body serves T = 2..8"
    )


def build(batch, heads, dim_k, dim_v, seq_len, scale, dtype,
          unroll=2, chunks=None, exact_steps=False, pregate=False):
    """Build the multi-step body for ``seq_len`` in 2..8.

    ``seq_len > 8`` is declined rather than stacked on the vector unit: that is
    prefill territory, and the chunked path has no Ascend kernel in this tree.

    ``pregate=True`` reinterprets the ``Gk`` tensor as the *pre-gate* activation
    ``x`` and applies ``gk = -softplus(x)`` inside VF-0 as ``decay = 1/(1+exp(x))``:
    one less kernel and one less 2*B*S*H*DK-byte round trip for the same
    recurrence (measured -14%..-26% on the gate+decode pair).

    ``unroll = 2`` is deliberate: the row loop keeps two state-row pairs, the
    ``2T`` accumulators and the ``2T`` v pairs live, which is already 4T + ~8
    vector registers.  At ``unroll = 4`` the scheduler runs out of registers and
    the measured `b8-h64` time triples (121 us vs 28 us at T=4); 2 is the measured
    optimum for T = 2..8.
    """
    if seq_len > 8:
        raise ValueError(
            f"the vector multi-step body serves T = 2..8, got T={seq_len}; the "
            "chunked GLA kernel has no Ascend implementation in this tree, so call "
            "with T <= 8 and carry the state between calls"
        )
    assert seq_len > 1
    if chunks is None:
        chunks = split_chunks(seq_len)
    return _decode_multi(batch, heads, dim_k, dim_v, seq_len, scale, dtype,
                         unroll, tuple(chunks), exact_steps, pregate)


def build_any(batch, heads, dim_k, dim_v, seq_len, scale, dtype, **kwargs):
    """Route by sequence length: ``T == 1`` is the sealed single-step body."""
    if seq_len == 1:
        from tileops.kernels.ascend.linear_attention import gla_decode_simd

        return gla_decode_simd.build(batch, heads, dim_k, dim_v, scale, dtype)
    return build(batch, heads, dim_k, dim_v, seq_len, scale, dtype, **kwargs)
