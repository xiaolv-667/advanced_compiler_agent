"""Native-SIMD body for the GLA decode kernel (DK = DV = 128, 16-bit dtype).

Each state row is one full 256 B vector (128 bf16 / fp16 lanes), so the update
and the readout walk DK rows with no cross-lane reduction: ``o[DV]`` is
accumulated as two fp32x64 vectors (even/odd halves) and merged once at the end.

Small grids run one work item per block.  When ``B * H > 56`` a 56-block
persistent loop walks the heads with a three-slot in-place state ring, so
MTE2(next), VEC(cur) and MTE3(prev) can be in flight together; the four
``PIPE_ALL`` barriers of the SimtVF body become ``MTE2_V`` / ``V_S`` /
``V_MTE3`` / ``MTE3_S`` events.

Row architecture (ported back from the multi-step body)
------------------------------------------------------
``q``/``k``/``v`` are widened to fp32 once per head (``q32``/``k32``/``v32``), so
the row loop broadcasts fp32 and never converts.  The row update is
``vmul`` + ``vmadd`` (``dst = dst*src0 + src1``) and the readout uses one fp32
accumulator per half: 16 vector instructions per row instead of 20.  Two rows
are unrolled per iteration: the row pair stays in registers, so a wider unroll
competes for the 32-entry vector register file and the scheduler degrades (the
8-row / 8-accumulator form this replaced measured 0.55 IPC; this one measures
~1.0).  ``_UNROLL`` is the measured optimum for ``T = 1``.

The state is a pure stream: each element is read once and written once per call,
so no later read revisits it.  Allocating those 32 KiB reads in L2 therefore buys
nothing and, on a cold L2, costs HBM bandwidth: the allocation evicts dirty lines
left by whatever ran before this kernel, and those writebacks compete with the
state traffic for the same bus.  ``_STATE_L2`` loads the state with
``notalloc_clean`` (do not allocate, mark the line clean).  ``notalloc_drop``
measures the same but is unsafe here: on this CANN/TileLang pair it zeroes the
source on the first call through the op path, so the policy is pinned to
``notalloc_clean``.
"""

import functools

import tilelang
import tilelang.ascend.language as T

# GM->UB cache policy for the recurrent state.  The state is read once per call
# and never reused, so the load must not allocate in L2 (see the module docstring).
_STATE_L2 = "notalloc_clean"

# Rows unrolled per iteration.  One row keeps its two fp32 halves plus the two
# fp32 v regs and the two accumulators live; two rows already fill 16 of the 32
# vector registers, and four rows push the scheduler into spilling.
_UNROLL = 2


def _align_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def ub_bytes(dim_k, dim_v, dtype, works):
    """Peak UB of the SIMD body: one ring slot when flat, three when persistent."""
    slots = 1 if works <= 56 else 3
    width = 4 if dtype == "float32" else 2
    dv_pad = _align_up(dim_v, 32)
    per_slot = (dim_k * dv_pad * width   # state
                + dim_k * 4              # decay
                + 3 * dim_k * width      # q/k/g
                + 2 * dv_pad * width     # v/o
                + 2 * dim_k * 4          # q32 / k32
                + dv_pad * 4)            # v32
    return slots * per_slot


@functools.lru_cache(maxsize=64)
def _decode_simd(batch, heads, dim_k, dim_v, scale, dtype, unroll):
    assert dim_v == 128 and dim_k == 128, "the SIMD body is specialised to 128x128"
    assert dim_k % unroll == 0, "the row loop must tile dim_k exactly"
    dv_pad = _align_up(dim_v, 32)
    works = batch * heads
    blocks = min(works, 56)
    steps = (works + blocks - 1) // blocks
    nslot = 1 if works <= 56 else 3
    vdtype = dtype + "x128"

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, dim_k), dtype),
        K: T.Tensor((batch, heads, dim_k), dtype),
        V: T.Tensor((batch, heads, dim_v), dtype),
        Gk: T.Tensor((batch, heads, dim_k), dtype),
        State: T.Tensor((batch, heads, dim_k, dim_v), dtype),
        O: T.Tensor((batch, heads, dim_v), dtype),
        NewState: T.Tensor((batch, heads, dim_k, dim_v), dtype),
    ):
        with T.Kernel(blocks) as bx:
            state_ub = T.alloc_shared((nslot, dim_k, dv_pad), dtype)
            decay = T.alloc_shared((nslot, dim_k), "float32")
            q32 = T.alloc_shared((nslot, dim_k), "float32")
            k32 = T.alloc_shared((nslot, dim_k), "float32")
            v32 = T.alloc_shared((nslot, dv_pad), "float32")
            q_raw = T.alloc_shared((nslot, dim_k), dtype)
            k_raw = T.alloc_shared((nslot, dim_k), dtype)
            g_raw = T.alloc_shared((nslot, dim_k), dtype)
            v_raw = T.alloc_shared((nslot, dv_pad), dtype)
            o_raw = T.alloc_shared((nslot, dv_pad), dtype)

            # ---- prologue: first two units ----
            head0 = bx % heads
            req0 = bx // heads
            T.copy(Q[req0, head0, :], q_raw[0, :])
            T.copy(K[req0, head0, :], k_raw[0, :])
            T.copy(Gk[req0, head0, :], g_raw[0, :])
            T.copy(V[req0, head0, :], v_raw[0, :])
            T.copy(State[req0, head0, :, :], state_ub[0, :, :],
                   l2_cache_ctrl=_STATE_L2)
            T.ascend_set_flag("MTE2_V", 0)

            u1 = blocks + bx
            if u1 < works:
                head1 = u1 % heads
                req1 = u1 // heads
                T.copy(Q[req1, head1, :], q_raw[1, :])
                T.copy(K[req1, head1, :], k_raw[1, :])
                T.copy(Gk[req1, head1, :], g_raw[1, :])
                T.copy(V[req1, head1, :], v_raw[1, :])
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

                    # ---- decay + widen q/k/v, once per head ----
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        gp = T.simd.vld(g_raw[cur, 0])
                        ge = T.simd.vcvt(gp, "float32", part=0)
                        go = T.simd.vcvt(gp, "float32", part=1)
                        dlo = T.simd.vexp(ge, m32)
                        dhi = T.simd.vexp(go, m32)
                        T.simd.vsts(decay[cur, 0], dlo, m32)
                        T.simd.vsts(decay[cur, 64], dhi, m32)
                        qp = T.simd.vld(q_raw[cur, 0])
                        T.simd.vsts(q32[cur, 0],
                                    T.simd.vcvt(qp, "float32", part=0), m32)
                        T.simd.vsts(q32[cur, 64],
                                    T.simd.vcvt(qp, "float32", part=1), m32)
                        kp = T.simd.vld(k_raw[cur, 0])
                        T.simd.vsts(k32[cur, 0],
                                    T.simd.vcvt(kp, "float32", part=0), m32)
                        T.simd.vsts(k32[cur, 64],
                                    T.simd.vcvt(kp, "float32", part=1), m32)
                        vp = T.simd.vld(v_raw[cur, 0])
                        T.simd.vsts(v32[cur, 0],
                                    T.simd.vcvt(vp, "float32", part=0), m32)
                        T.simd.vsts(v32[cur, 64],
                                    T.simd.vcvt(vp, "float32", part=1), m32)
                    T.ascend_set_flag("V_S", 3)
                    T.ascend_wait_flag("V_S", 3)

                    # ---- rows: one widen + one narrow per row, SSA row chain ----
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        m16 = T.simd.pset(16)
                        v0 = T.simd.alloc_local(1, "float32")
                        v1 = T.simd.alloc_local(1, "float32")
                        v0[0] = T.simd.vld(v32[cur, 0])
                        v1[0] = T.simd.vld(v32[cur, 64])
                        acc_e = T.simd.alloc_local(1, "float32")
                        acc_o = T.simd.alloc_local(1, "float32")
                        acc_e[0] = T.simd.vdup(T.float32(0.0), "float32")
                        acc_o[0] = T.simd.vdup(T.float32(0.0), "float32")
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
                                # decay/q32/k32 are stored even/odd
                                # deinterleaved: index (dk>>1)+(dk&1)*64.
                                idx = (dk >> 1) + (dk & 1) * 64
                                sp = T.simd.vld(state_ub[cur, dk, 0])
                                s0[0] = T.simd.vcvt(sp, "float32", part=0)
                                s1[0] = T.simd.vcvt(sp, "float32", part=1)
                                dvec = T.simd.vld(decay[cur, idx], dist="BRC_B32")
                                kvec = T.simd.vld(k32[cur, idx], dist="BRC_B32")
                                qvec = T.simd.vld(q32[cur, idx], dist="BRC_B32")
                                n0[0] = T.simd.vmul(v0[0], kvec, m32)
                                T.simd.vmadd(s0[0], dvec, n0[0], m32)
                                n1[0] = T.simd.vmul(v1[0], kvec, m32)
                                T.simd.vmadd(s1[0], dvec, n1[0], m32)
                                T.simd.vmula(acc_e[0], s0[0], qvec, m32)
                                T.simd.vmula(acc_o[0], s1[0], qvec, m32)
                                nb0[0] = T.simd.vcvt(s0[0], dtype, part=0,
                                                     sat=False)
                                nb1[0] = T.simd.vcvt(s1[0], dtype, part=1,
                                                     sat=False)
                                merged[0] = T.simd.vor(
                                    T.reinterpret(nb0[0], "uint16x128"),
                                    T.reinterpret(nb1[0], "uint16x128"), m16)
                                T.simd.vsts(state_ub[cur, dk, 0],
                                            T.reinterpret(merged[0], vdtype), m16)
                        se = T.simd.vmuls(acc_e[0], T.float32(scale), m32)
                        so = T.simd.vmuls(acc_o[0], T.float32(scale), m32)
                        ob0 = T.simd.vcvt(se, dtype, part=0, sat=False)
                        ob1 = T.simd.vcvt(so, dtype, part=1, sat=False)
                        omer = T.simd.vor(T.reinterpret(ob0, "uint16x128"),
                                          T.reinterpret(ob1, "uint16x128"), m16)
                        T.simd.vsts(o_raw[cur, 0], T.reinterpret(omer, vdtype), m16)

                    T.ascend_set_flag("V_MTE3", 4)
                    T.ascend_wait_flag("V_MTE3", 4)
                    T.copy(o_raw[cur, :], O[request, head, :])
                    T.copy(state_ub[cur, :, :], NewState[request, head, :, :])
                    T.ascend_set_flag("MTE3_S", 5 + cur)

                    u2 = (step + 2) * blocks + bx
                    if u2 < works:
                        nxt = (step + 2) % nslot
                        if step >= 1:
                            T.ascend_wait_flag("MTE3_S", 5 + nxt)
                        head2 = u2 % heads
                        req2 = u2 // heads
                        T.copy(Q[req2, head2, :], q_raw[nxt, :])
                        T.copy(K[req2, head2, :], k_raw[nxt, :])
                        T.copy(Gk[req2, head2, :], g_raw[nxt, :])
                        T.copy(V[req2, head2, :], v_raw[nxt, :])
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


def build(batch, heads, dim_k, dim_v, scale, dtype, unroll=None):
    """Build the SIMD kernel: flat when one block per head fits the grid."""
    if unroll is None:
        unroll = _UNROLL
    return _decode_simd(batch, heads, dim_k, dim_v, scale, dtype, unroll)
