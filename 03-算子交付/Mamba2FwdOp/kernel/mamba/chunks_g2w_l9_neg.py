"""L9-neg (2026-12-21): L8 + x_l1/p_l1 versions -- SLOWER, do not use.

NEGATIVE RESULT: versioning x_l1/p_l1 (L1 344 KB -> 432 KB) compiles cleanly but the
scan gets slower (card 6, read-flush): 1.3b 170.8/170.1 -> 193.4/197.6 us;
2.7b 58.3/56.1 -> 71.1/71.3 us.  Kept only as evidence.

Original docstring:
L8 (2026-12-21): L7 pipelined scan + unconditional intra loads (ki in 0..ti).

Copy-on-write of ``chunks_g2w_l7`` (new file; L7 file untouched).

Two edits over L7:

* the intra ``ki`` loop now runs ``T.Pipelined(ti + 1, num_stages=2)`` instead of
  ``T.Pipelined(nk)`` with an ``if ki <= ti`` body guard, and the ``if s0 <= ...``
  guard is dropped (with the trip count they are equivalent: only the causal lower
  tiles exist);
* because the loads are now top-level in the loop body, AutoSchedule can version
  **cb0_ub / cb1_ub / a_col / dt_col** as well (L7 logged four
  "did not enable multi-buffering" warnings; L8 has none).

Per-element math and per-head MMA accumulation order unchanged.  Scan-only
interleaved A/B (Event, read-flush, card 6): 1.3b L7 181.9/177.7 -> L8 170.9/167.7 us
(-6%); 2.7b L7 63.6/63.3 -> L8 56.3/57.2 us (-10%).

Env gate (read by the installer / wire, never by default files):
  TILEOPS_MAMBA2_L8=1    enable (default 0 -> nothing installed, L7 untouched)
  M2L8_ACTIVE=0          install but always take the L7 scan
"""
import functools
import os

import tilelang
import tilelang.ascend.language as T

G = 2


def enabled() -> bool:
    return os.environ.get("TILEOPS_MAMBA2_L8", "0") in ("1", "true", "True")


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
def scan_fused_g2w_l9(batch, chunks, chunk, heads, groups, d_head, d_state, dtype,
                       bm=128, bk=128, l2_ctrl=None):
    assert chunk % bm == 0 and chunk % bk == 0 and d_state == bk, "tile constraints"
    assert heads % G == 0 and G == 2, "G fixed at 2, heads must be even"
    planes = batch * chunks * heads
    works = planes // G
    blocks = min(int(os.environ.get("M2L6_BLOCKS", "28")), works)
    per_group = heads // groups
    nk = chunk // bk
    nt = chunk // bm
    TUN = (0, 1)

    @T.prim_func
    def main(
        CB: T.Tensor((batch * chunks * groups, chunk // 64, chunk, 64), dtype),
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
            cb0_ub = T.alloc_shared((half, 64), dtype)
            cb1_ub = T.alloc_shared((half, 64), dtype)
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
            T.annotate_buffer_versions({
                w_ub: 2, cb0_ub: 2, cb1_ub: 2, a_row: 2, a_col: 2, dt_col: 2,
                c_ub: 2, scale_ub: 2, a_l1: 2, c_l1: 2, x_l1: 2, p_l1: 2,
            })
            for step in T.Pipelined(T.ceildiv(works, blocks), num_stages=2):
                p0 = (step * blocks + bx) * G
                if p0 < planes:
                    b = p0 // (chunks * heads)
                    c = p0 // heads % chunks
                    h0 = p0 % heads
                    g = h0 // per_group
                    bcg = b * chunks * groups + c * groups + g
                    for hh in TUN:
                        T.copy(
                            X[b, c * chunk : (c + 1) * chunk, h0 + hh, :],
                            x_l1[hh, 0:d_head, 0:chunk],
                            transpose=True,
                        )
                        T.copy(Pv[p0 + hh, :, :], p_l1[hh, :, :])
                    for ti in T.Pipelined(nt, num_stages=2):
                        t0 = ti * bm
                        rbase = t0 + sid * half
                        for hh in TUN:
                            T.copy(A[b, h0 + hh, c, rbase : rbase + half], a_row[hh, :])
                        # ---- intra: acc[hh] += w[hh] @ x_l1[hh] ----
                        for ki in T.Pipelined(ti + 1, num_stages=2):
                            s0 = ki * bk
                            nrow = half
                            # blocked CB: two contiguous 8 KB 64x64 blocks per
                            # AIV.  Diagonal tile + sid=0: right block is the
                            # zero upper-right 64x64 -> skip the load, zero-fill.
                            T.copy(
                                CB[bcg, ki * 2, rbase : rbase + half, 0:64],
                                cb0_ub,
                            )
                            if (ki == ti) and (sid == 0):
                                with T.SimdVF():
                                    m64 = T.simd.pset(16, "PAT_VL64")
                                    z16 = T.reinterpret(
                                        T.simd.vdup(T.int16(0), "int16"),
                                        dtype + "x128",
                                    )
                                    for r in T.serial(half):
                                        T.simd.vsts(cb1_ub[r, 0], z16, m64)
                            else:
                                T.copy(
                                    CB[bcg, ki * 2 + 1, rbase : rbase + half, 0:64],
                                    cb1_ub,
                                )
                            for hh in TUN:
                                T.copy(A[b, h0 + hh, c, s0 : s0 + bk], a_col[hh, :])
                                T.copy(Dt[b, h0 + hh, c, s0 : s0 + bk], dt_col[hh, :])
                            # 64-wide segments (one contiguous CB block each);
                            # same per-element arithmetic as the 128-wide L2 path.
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                cb_pair = (cb0_ub, cb1_ub)
                                for seg in (0, 1):
                                    base = seg * 64
                                    dt_seg0 = T.simd.vcvt(
                                        T.simd.vld(dt_col[0, base], dist="UNPK_B16"),
                                        "float32",
                                        full,
                                        part=0,
                                    )
                                    dt_seg1 = T.simd.vcvt(
                                        T.simd.vld(dt_col[1, base], dist="UNPK_B16"),
                                        "float32",
                                        full,
                                        part=0,
                                    )
                                    ac_seg0 = T.simd.vld(a_col[0, base])
                                    ac_seg1 = T.simd.vld(a_col[1, base])
                                    DT_S = (dt_seg0, dt_seg1)
                                    AC_S = (ac_seg0, ac_seg1)
                                    for r in T.serial(nrow):
                                        cbv = T.simd.vcvt(
                                            T.simd.vld(cb_pair[seg][r, 0], dist="UNPK_B16"),
                                            "float32",
                                            full,
                                            part=0,
                                        )
                                        for hh in TUN:
                                            at = T.simd.vld(a_row[hh, r], dist="BRC_B32")
                                            expv = T.simd.vmins(
                                                T.simd.vexpdif(at, AC_S[hh], full), 1.0, full
                                            )
                                            value = T.simd.vmul(
                                                T.simd.vmul(cbv, expv, full), DT_S[hh], full
                                            )
                                            tight = T.simd.vcvt(
                                                value, dtype, full, sat=False
                                            )
                                            T.simd.vsts(
                                                w_ub[hh, r, base],
                                                tight,
                                                full,
                                                dist="PK_B32",
                                            )
                            for hh in TUN:
                                T.dual_copy(w_ub[hh, :, :], a_l1[hh, :, :])
                            # L6: two independent L0A/L0B slots (a_l0/c_l0 and b_l0/p_l0)
                            # so the second head's L1->L0 load (MTE1) overlaps the first
                            # head's MAC.  Same per-element math and accumulation order.
                            AL0 = (a_l0, c_l0)
                            BL0 = (b_l0, p_l0)
                            for hh in TUN:
                                T.copy(a_l1[hh, :, :], AL0[hh])
                                T.copy(x_l1[hh, 0:d_head, s0 : s0 + bk], BL0[hh])
                            for hh in TUN:
                                T.gemm(
                                    AL0[hh],
                                    BL0[hh],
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
                        AL0 = (a_l0, c_l0)
                        BL0 = (b_l0, p_l0)
                        for hh in TUN:
                            T.copy(c_l1[hh, :, :], AL0[hh])
                            T.copy(p_l1[hh, :, :], BL0[hh])
                        for hh in TUN:
                            T.gemm(AL0[hh], BL0[hh], ACC[hh], transpose_B=True, clear_accum=False)
                            T.copy(
                                ACC[hh],
                                Y[b, c * chunk + t0 : c * chunk + t0 + bm, h0 + hh, :],
                                l2_cache_ctrl=l2_ctrl,
                            )

    return tilelang.compile(main, target="ascend", out_idx=[6])


_installed = False


def install():
    """L8: L7 chain + unconditional intra loads (all staging buffers versioned)."""
    global _installed
    if _installed:
        return
    _installed = True
    if not enabled():
        return
    os.environ.setdefault("TILEOPS_MAMBA2_L2", "1")
    os.environ.setdefault("TILEOPS_MAMBA2_L3", "1")
    os.environ.setdefault("TILEOPS_MAMBA2_L6", "1")
    os.environ.setdefault("TILEOPS_MAMBA2_L7", "1")
    from tileops.kernels.ascend.mamba import chunks_g2w_l7

    chunks_g2w_l7.install()
    from tileops.ops.mamba import mamba2_fwd as _m2

    orig = _m2._scan_direct
    active = os.environ.get("M2L8_ACTIVE", "1") in ("1", "true", "True")

    @functools.lru_cache(maxsize=8)
    def _scan_direct_l8(batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str):
        if active and _eligible(
            batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str
        ):
            print(
                f"[l8] routed: scan L8 all-buffers-pipelined dtype={dtype_str} "
                f"chunks={chunks} heads={heads} d_head={d_head} d_state={d_state}",
                flush=True,
            )
            kern = scan_fused_g2w_l9(
                batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str
            )

            def _call_l8(cb, *args):
                return kern(
                    cb.view(batch * chunks * groups, chunk // 64, chunk, 64), *args
                )

            return _call_l8
        return orig(batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str)

    _m2._scan_direct = _scan_direct_l8
