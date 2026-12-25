"""L3 (2026-12-20): L2 G=2 scan + blocked CB + diagonal zero-block skip.

Env gate ``TILEOPS_MAMBA2_L3`` (default 0); companion of
``chunks_coupling_blocked`` (fused contract+mask producing the blocked CB).

Blocked CB
----------
``chunks_coupling_blocked`` writes CB as ``(b*c*g, chunk/64, chunk, 64)``
(64x64 column blocks, 8 KB each); only the 10 lower 64x64 tiles of the causal
4x4 grid are written.  This scan loads each 64x64 block as **one contiguous
8 KB DMA** (previously 64 bursts of 256 B, and 64 x 128 B for a half block):

* every 128x128 tile is processed as two 64-column segments, each with its own
  contiguous CB block and the 64-lane vector path (UNPK_B16 -> vcvt -> PK_B32);
* on a diagonal 128x128 tile (``ki == ti``) the AIV ``sid=0`` owns rows 0..63,
  so its right 64-column block is the identically zero upper-right 64x64 of
  the causal tile: it is **not loaded** (8 KB saved per diagonal tile, 16 KB
  per (b,c,g) = 8 KB/plane) and zero-filled in UB instead;
* the vector body keeps the same per-element arithmetic (``cb * exp * dt``
  with the same vexpdif/vmul/vcvt ops), so y / final_states are bit-identical
  (int32 compare) to the L2 row-major scan.

Scan bytes per 1.3b plane: CB 48 -> 40 KB (193.5 -> 185.5 KB, -4.1%).

Env gate (read by the installer / wire, never by default files):
  TILEOPS_MAMBA2_L3=1    enable (default 0 -> nothing installed)
  M2L3B_ACTIVE=0         install but fall back to the untouched L2 chain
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
def scan_fused_g2w_l3b(batch, chunks, chunk, heads, groups, d_head, d_state, dtype,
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
            for step in T.serial(T.ceildiv(works, blocks)):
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
    """Patch coupling (blocked CB) + ``_scan_direct`` with the L3 chain (env gated)."""
    global _installed
    if _installed:
        return
    _installed = True
    if not enabled():
        return
    from tileops.kernels.ascend.mamba import chunks_g2w

    chunks_g2w.install()
    if os.environ.get("M2L3B_CTILE", "128") == "64":
        from tileops.kernels.ascend.mamba import chunks_coupling_blocked

        chunks_coupling_blocked.install()
    else:
        from tileops.kernels.ascend.mamba import chunks_coupling_blocked128

        chunks_coupling_blocked128.install()
    from tileops.ops.mamba import mamba2_fwd as _m2

    orig = _m2._scan_direct
    active = os.environ.get("M2L3B_ACTIVE", "1") in ("1", "true", "True")

    @functools.lru_cache(maxsize=8)
    def _scan_direct_l3b(batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str):
        if active and _eligible(
            batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str
        ):
            print(
                f"[l3] routed: scan G=2 dual-w blocked-CB dtype={dtype_str} "
                f"chunks={chunks} heads={heads} d_head={d_head} d_state={d_state}",
                flush=True,
            )
            kern = scan_fused_g2w_l3b(
                batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str
            )

            def _call_l3b(cb, *args):
                return kern(
                    cb.view(batch * chunks * groups, chunk // 64, chunk, 64), *args
                )

            return _call_l3b
        return orig(batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str)

    _m2._scan_direct = _scan_direct_l3b
