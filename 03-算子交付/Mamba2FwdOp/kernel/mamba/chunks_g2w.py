"""L2 (2026-12-20, rev2): G=2 scan + half-row split across the two AIV subcores.

Env gate ``TILEOPS_MAMBA2_L2`` (default 0); copy-on-write of the default
``scan_fused_tri4(causal_masked=True, tri2=1, cw_simd=1)``.

Two heads per work item
-----------------------
Planes are ordered ``((b*chunks)+c)*heads+h``; a work item is the adjacent pair
(h0, h0+1), sharing ``(b, c, g)``:

* ``cb_ub`` is loaded once per (ti,ki) and shared across the two heads
  (CB 96 -> 48 KB/plane);
* ``Cp`` is loaded once per ti and shared (Cp 64 -> 32 KB/plane, -28% scan bytes);
* the two heads' w/cw live in ``w_ub[0]`` and ``w_ub[1]`` (the "2nd w_ub").

The real bottleneck (rev2)
--------------------------
``T.Kernel`` on a mixed kernel lowers to ``__mix__(1, 2)`` with
``num_aiv_subcores = 2`` by default.  With no explicit ``sid`` the *same* vector
body runs on both AIVs: the generated C had one SIMD VF body, no sid arithmetic,
and the profiler reported ``Mix Block Num=112`` for ``Block Num=56``.  Every
vector element was therefore computed twice.  G=2 CB/Cp sharing alone (rev1,
independent c_ub/c_l1 + fused vector) was bit-exact but only ~3.5% faster on scan
because MTE2 was not the critical path.

This version switches to ``T.MixedKernel(blocks, sids=2) as (bx, sid)`` and gives
each AIV half of the bm=128 t-rows:

* A rows, CB rows and Cp rows are loaded with ``sid * 64`` offsets (per-AIV UB);
* w/cw are produced per AIV as (G, 64, 128) and united into the full
  (G, 128, 128) L1 tile with ``T.dual_copy`` (M split); the history path uses
  the same split into ``c_l1``;
* the AIC side still runs the same GEMM per head, so all arithmetic and its order
  are unchanged.  c_ub/c_l1 stay separate from CB/a_l1 (as in tri4).

The generated AIV body now contains ``sid`` offsets on the GM->UB loads and the
UB->L1 writes; each AIV computes one head-pair half-row tile.  Per-AIV dynamic UB
is ~131.5 KB (w 32 + cb 16 + c 16 + 2x16 SDK nd2nz scratch + rows), no
``annotate_unlimit_memory`` and no explicit buffer-version annotations.

Result (2026-12-20, card 4; bit-exact)
---------------------------------------
* scan-only: 1.3b fp16 351.3 -> **238.9 us** (-32.0%), 2.7b bf16 121.9 -> **80.0 us**
  (-34.4%).
* full-op A/B/A (8 cases, read-flush, 5 repeats): A0 26.30 / **B1 35.07** / A2 26.40
  (mean MBU; **+8.7pp**).  1.3b 0.496 -> 0.379 ms; 2.7b bf16 0.170 -> 0.124 ms.
* bit-exact vs rev1/tri4: y/fs int32 bit_diff = 0/33.5M, 0/10.5M (NaN counts equal);
  pytest tests/ops/test_mamba2_ascend.py -q --tileops-device npu = 4 passed (card 5).
* default is NOT flipped; L2 still requires the env gate + wire.

Env gate (read by the installer / wire, never by default files):
  TILEOPS_MAMBA2_L2=1    enable (default 0 -> nothing installed)
  M2L2_ACTIVE=0          install but fall back to the untouched default scan (A/B switch)
"""
import functools
import os

import tilelang
import tilelang.ascend.language as T

G = 2


def enabled() -> bool:
    return os.environ.get("TILEOPS_MAMBA2_L2", "0") in ("1", "true", "True")


def _eligible(batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str):
    return (
        dtype_str in ("float16", "bfloat16")
        and groups == 1
        and chunk == 256
        and d_head == 64
        and d_state == 128
        and heads % G == 0
        and chunk % 128 == 0
    )


@functools.lru_cache(maxsize=16)
def scan_fused_g2w(batch, chunks, chunk, heads, groups, d_head, d_state, dtype,
                   bm=128, bk=128, l2_ctrl=None):
    assert chunk % bm == 0 and chunk % bk == 0 and d_state == bk, "tile constraints"
    assert heads % G == 0 and G == 2, "G fixed at 2, heads must be even"
    planes = batch * chunks * heads
    works = planes // G
    blocks = min(56, works)
    per_group = heads // groups
    nk = chunk // bk
    nt = chunk // bm
    TUN = (0, 1)

    @T.prim_func
    def main(
        CB: T.Tensor((batch, chunks, groups, chunk, chunk), dtype),
        A: T.Tensor((batch, heads, chunks, chunk), "float32"),
        Dt: T.Tensor((batch, heads, chunks, chunk), dtype),
        X: T.Tensor((batch, chunks * chunk, heads, d_head), dtype),
        Cp: T.Tensor((batch * chunks * groups, chunk, d_state), dtype),
        Pv: T.Tensor((planes, d_head, d_state), dtype),
        Y: T.Tensor((batch, chunks * chunk, heads, d_head), "float32"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            # Row split across the two AIVs: each AIV owns half of the 128 t rows.
            # Before this, T.Kernel ran the same vector body on *both* AIVs (duplicate
            # work); the sid split halves AIV vector work without touching the math.
            half = bm // 2
            w_ub = T.alloc_shared((G, half, bk), dtype)
            cb_ub = T.alloc_shared((half, bk), dtype)
            c_ub = T.alloc_shared((half, d_state), dtype)
            # per head
            a_row = T.alloc_shared((G, half), "float32")
            a_col = T.alloc_shared((G, bk), "float32")
            dt_col = T.alloc_shared((G, bk), dtype)
            scale_ub = T.alloc_shared((G, half), "float32")
            x_l1 = T.alloc_l1((G, d_head, chunk), dtype)
            p_l1 = T.alloc_l1((G, d_head, d_state), dtype)
            # two L1 slots so both UB->L1 copies can be issued up front; the history C
            # product reuses the same L1 slots (same (bm, bk) shape, intra already done).
            a_l1 = T.alloc_l1((G, bm, bk), dtype)
            c_l1 = T.alloc_l1((G, bm, d_state), dtype)
            a_l0 = T.alloc_l0a((bm, bk), dtype)
            c_l0 = T.alloc_l0a((bm, d_state), dtype)
            b_l0 = T.alloc_l0b((d_head, bk), dtype)
            p_l0 = T.alloc_l0b((d_head, d_state), dtype)
            acc0 = T.alloc_l0c((bm, d_head), "float32")
            acc1 = T.alloc_l0c((bm, d_head), "float32")
            ACC = (acc0, acc1)
            for step in T.serial(T.ceildiv(works, blocks)):
                p0 = (step * blocks + bx) * G
                if p0 < planes:
                    b = p0 // (chunks * heads)
                    c = p0 // heads % chunks
                    h0 = p0 % heads
                    g = h0 // per_group
                    for hh in TUN:
                        T.copy(
                            X[b, c * chunk : (c + 1) * chunk, h0 + hh, :],
                            x_l1[hh, 0:d_head, 0:chunk],
                            transpose=True,
                        )
                        T.copy(Pv[p0 + hh, :, :], p_l1[hh, :, :])
                    for ti in T.serial(nt):
                        t0 = ti * bm
                        rbase = t0 + sid * half
                        for hh in TUN:
                            T.copy(A[b, h0 + hh, c, rbase : rbase + half], a_row[hh, :])
                        # ---- intra: acc[hh] += w[hh] @ x_l1[hh] ----
                        for ki in T.serial(nk):
                            s0 = ki * bk
                            nrow = T.if_then_else(s0 > t0 + bm - 1, 0, half)
                            if ki <= ti:
                                # one CB tile shared by both heads, this AIV's row half
                                T.copy(
                                    CB[b, c, g, rbase : rbase + half, s0 : s0 + bk],
                                    cb_ub,
                                )
                                for hh in TUN:
                                    T.copy(A[b, h0 + hh, c, s0 : s0 + bk], a_col[hh, :])
                                    T.copy(Dt[b, h0 + hh, c, s0 : s0 + bk], dt_col[hh, :])
                            # fused per-head vector streams: CB vld + 2 vcvt shared
                            # by both heads (each head still has its own exp/dt/round)
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                narrow = T.simd.pset(16)
                                packed_dt0 = T.simd.vld(dt_col[0, 0])
                                dt0_even = T.simd.vcvt(packed_dt0, "float32", part=0)
                                dt0_odd = T.simd.vcvt(packed_dt0, "float32", part=1)
                                lo0, hi0 = T.simd.vdintlv(
                                    T.simd.vld(a_col[0, 0]),
                                    T.simd.vld(a_col[0, 0 + 64]),
                                )
                                packed_dt1 = T.simd.vld(dt_col[1, 0])
                                dt1_even = T.simd.vcvt(packed_dt1, "float32", part=0)
                                dt1_odd = T.simd.vcvt(packed_dt1, "float32", part=1)
                                lo1, hi1 = T.simd.vdintlv(
                                    T.simd.vld(a_col[1, 0]),
                                    T.simd.vld(a_col[1, 0 + 64]),
                                )
                                DT_E = (dt0_even, dt1_even)
                                DT_O = (dt0_odd, dt1_odd)
                                LO = (lo0, lo1)
                                HI = (hi0, hi1)
                                for r in T.serial(nrow):
                                    for i in range(bk // 128):
                                        base = i * 128
                                        packed_cb = T.simd.vld(cb_ub[r, base])
                                        cb_even = T.simd.vcvt(
                                            packed_cb, "float32", part=0
                                        )
                                        cb_odd = T.simd.vcvt(
                                            packed_cb, "float32", part=1
                                        )
                                        for hh in TUN:
                                            at = T.simd.vld(a_row[hh, r], dist="BRC_B32")
                                            exp_even = T.simd.vmins(
                                                T.simd.vexpdif(at, LO[hh], full), 1.0, full
                                            )
                                            exp_odd = T.simd.vmins(
                                                T.simd.vexpdif(at, HI[hh], full), 1.0, full
                                            )
                                            value_even = T.simd.vmul(
                                                T.simd.vmul(cb_even, exp_even, full),
                                                DT_E[hh],
                                                full,
                                            )
                                            value_odd = T.simd.vmul(
                                                T.simd.vmul(cb_odd, exp_odd, full),
                                                DT_O[hh],
                                                full,
                                            )
                                            tight_even = T.simd.vcvt(
                                                value_even, dtype, full, sat=False, part=0
                                            )
                                            tight_odd = T.simd.vcvt(
                                                value_odd, dtype, full, sat=False, part=1
                                            )
                                            merged = T.simd.vor(
                                                T.reinterpret(tight_even, "uint16x128"),
                                                T.reinterpret(tight_odd, "uint16x128"),
                                                narrow,
                                            )
                                            T.simd.vsts(
                                                w_ub[hh, r, base],
                                                T.reinterpret(merged, dtype + "x128"),
                                                narrow,
                                            )
                            if s0 <= t0 + bm - 1:
                                for hh in TUN:
                                    T.dual_copy(w_ub[hh, :, :], a_l1[hh, :, :])
                                for hh in TUN:
                                    T.copy(a_l1[hh, :, :], a_l0)
                                    T.copy(x_l1[hh, 0:d_head, s0 : s0 + bk], b_l0)
                                    T.gemm(
                                        a_l0,
                                        b_l0,
                                        ACC[hh],
                                        transpose_B=True,
                                        clear_accum=ki == 0,
                                    )
                        # ---- history: acc[hh] += cw[hh] @ p_l1[hh] ----
                        T.copy(
                            Cp[b * chunks * groups + c * groups + g,
                               rbase : rbase + half, :],
                            c_ub,
                        )
                        with T.SimtVF(threads=256):
                            for hh, r in T.Parallel(G, half):
                                scale_ub[hh, r] = T.exp(a_row[hh, r])
                        # fused cw: C vld + fp32 convert shared by both heads
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for r in T.serial(half):
                                sc0 = T.simd.vld(scale_ub[0, r], dist="BRC_B32")
                                sc1 = T.simd.vld(scale_ub[1, r], dist="BRC_B32")
                                SC = (sc0, sc1)
                                for nseg in (0, 1):
                                    nc = nseg * 64
                                    cv = T.simd.vcvt(
                                        T.simd.vld(c_ub[r, nc], dist="UNPK_B16"),
                                        "float32",
                                        full,
                                        part=0,
                                    )
                                    for hh in TUN:
                                        T.simd.vsts(
                                            w_ub[hh, r, nc],
                                            T.simd.vcvt(
                                                T.simd.vmul(SC[hh], cv, full),
                                                dtype,
                                                full,
                                                sat=False,
                                            ),
                                            full,
                                            dist="PK_B32",
                                        )
                        # separate c_l1 so the history copy does not wait for intra's a_l1
                        for hh in TUN:
                            T.dual_copy(w_ub[hh, :, :], c_l1[hh, :, :])
                        for hh in TUN:
                            T.copy(c_l1[hh, :, :], c_l0)
                            T.copy(p_l1[hh, :, :], p_l0)
                            T.gemm(
                                c_l0, p_l0, ACC[hh], transpose_B=True, clear_accum=False
                            )
                            T.copy(
                                ACC[hh],
                                Y[b, c * chunk + t0 : c * chunk + t0 + bm, h0 + hh, :],
                                l2_cache_ctrl=l2_ctrl,
                            )

    return tilelang.compile(main, target="ascend", out_idx=[6])


_installed = False


def install():
    """Patch ``mamba2_fwd._scan_direct`` with the G=2 dual-w scan (env gated)."""
    global _installed
    if _installed:
        return
    _installed = True
    if not enabled():
        return
    from tileops.ops.mamba import mamba2_fwd as _m2

    orig = _m2._scan_direct
    active = os.environ.get("M2L2_ACTIVE", "1") in ("1", "true", "True")

    @functools.lru_cache(maxsize=8)
    def _scan_direct_l2(batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str):
        if active and _eligible(
            batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str
        ):
            print(
                f"[l2] routed: scan G=2 dual-w dtype={dtype_str} chunks={chunks} "
                f"heads={heads} d_head={d_head} d_state={d_state}",
                flush=True,
            )
            return scan_fused_g2w(
                batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str
            )
        return orig(batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str)

    _m2._scan_direct = _scan_direct_l2
