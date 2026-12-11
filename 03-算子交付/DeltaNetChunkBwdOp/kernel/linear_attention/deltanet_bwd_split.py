"""Three-stage DeltaNet chunk backward for Ascend 950PR.

The monolithic kernel in ``deltanet_bwd.py`` walks one ``(batch, head)`` per block and
carries ``dS`` in UB.  Only ``B*H = 8`` blocks run, and every chunk does all 23 GEMMs
plus the whole vector chain.  This module keeps the *same arithmetic* but moves the work
into three kernels:

* Stage 1 (parallel over ``B*H*NC``): ``vn = u - w Sp`` (G01), ``Mt = triu(k q^T)``
  (G04), and the source term ``qdo = q^T do`` (G03).
* Stage 2 (serial over ``NC``, one block per ``(b, h)``): the minimal ``dS`` recurrence
  ``dvn = Mt do + k dS`` (G05 + G10), ``dS += qdo - w^T dvn`` (G03 source + G12).
  It stores ``dS_pre[c]`` (fp32) and ``dvn[c]`` (dtype).
* Stage 3 (parallel over ``B*H*NC``): every remaining gradient (the other 17 GEMMs),
  reading ``dS_pre[c]`` and ``dvn[c]``.

Every 16-bit staging point is the same as the monolithic kernel (``vn/Mt/dvn/dw/du`` in
the operator dtype, ``dS/qdo/dP/kk`` in fp32), so the split is intended to be bit-exact
against ``TILEOPS_DELTANET_BWD_IMPL=legacy`` on the 64 x 64 shapes it serves.

``dim_k = dim_v = 128`` (the ``deltanet-1.3b-train`` shape, chunk 64) is served by the
separate ``deltanet_bwd_wide.py`` kernels: NBK = NBV = 2 with 64 x 64 Cube tiles, full
fp32 ``dS``/``qdo``/partial sums, and every 128-wide landing/cast split into two legal
2:1 ``T.dual_copy`` halves.  The 64 path selects the original kernels unchanged.
"""

import functools
import os

import torch

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:  # keep the module importable without the toolchain
    tilelang = None
    T = None

from .deltanet_bwd import MAD_K, plan

__all__ = ["split_plan", "bwd_split_launch", "SplitBwdRunner"]


def split_plan(chunk, dim_k, dim_v, dtype):
    """Only the served 64 x 64 path is split."""
    pl = plan(chunk, dim_k, dim_v, dtype)
    if pl is None or dim_k != MAD_K or dim_v != MAD_K:
        return None
    return pl


def _cfg(chunk, dim_k, dim_v, dtype, blocks):
    pl = split_plan(chunk, dim_k, dim_v, dtype)
    if pl is None:
        raise ValueError("split backward only serves chunk=dim_k=dim_v=64")
    return {
        "ck": chunk, "dim_k": dim_k, "dim_v": dim_v, "bv": pl["bv"],
        "dtype": dtype, "blocks": blocks,
        "dk_mad": dim_k // MAD_K, "n_bv": dim_v // pl["bv"],
        "threads": min(512, 8 * chunk),
    }


# --------------------------------------------------------------------------- #
# Stage 1: vn = u - w Sp, Mt = triu(k q^T), qdo = q^T do                      #
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=32)
def _stage1(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    c = _cfg(chunk, dim_k, dim_v, dtype, blocks)
    ck, bv, dk_mad = c["ck"], c["bv"], c["dk_mad"]
    threads = c["threads"]
    nc = length // chunk
    works = batch * heads * nc

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        S: T.Tensor((batch, heads, nc + 1, dim_k, dim_v), "float32"),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        U: T.Tensor((batch, heads, length, dim_v), dtype),
        VN: T.Tensor((batch, heads, nc, ck, bv), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, bv), "float32"),
        XG1: T.Tensor((blocks, ck, ck), "float32"),
        XG2: T.Tensor((blocks, ck, bv), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            vn_ub = T.alloc_shared((ck, bv), dtype)
            s_dt = T.alloc_shared((dim_k, bv), dtype)
            s_land = T.alloc_shared((dim_k, bv), "float32")
            small = T.alloc_shared((ck, ck), "float32")
            cc_dt = T.alloc_shared((ck, ck), dtype)
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            sp_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (vn_ub, s_dt, s_land, small, cc_dt)})

            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1)
                    T.copy(Q[request, head, row0 : row0 + ck, :], qt_l1, transpose=True)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1)
                    T.copy(W[request, head, row0 : row0 + ck, :], w_l1)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1)
                    T.copy(U[request, head, row0 : row0 + ck, :], vn_ub)
                    T.copy(S[request, head, ci, 0:dim_k, 0:bv], s_land)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(dim_k, bv):
                            s_dt[i, j] = T.cast(s_land[i, j], dtype)
                    T.copy(s_dt, sp_col_l1)

                    # G01 vn = u - w Sp
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(w_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(sp_col_l1[c0 : c0 + MAD_K, 0:bv], right_nt[0:MAD_K, 0:bv])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_nt[0:MAD_K, 0:bv],
                               acc_v[0:ck, 0:bv], clear_accum=(mad == 0))
                    T.copy(acc_v[0:ck, 0:bv], XG2[bx, :, :])
                    T.copy(XG2[bx, :, :], small[0:ck, 0:bv])
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(ck, bv):
                            vn_ub[i, j] = T.cast(
                                T.cast(vn_ub[i, j], "float32") - small[i, j], dtype)
                    T.copy(vn_ub, VN[request, head, ci, :, :])

                    # G04 Mt = triu(k q^T)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(q_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                    T.copy(acc_cc[0:ck, 0:ck], XG1[bx, :, :])
                    T.copy(XG1[bx, :, :], small[0:ck, 0:ck])
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(ck, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j >= i, small[i, j], T.float32(0.0)), dtype)
                    T.copy(cc_dt, MT[request, head, ci, :, :])

                    # G03 qdo = q^T do
                    T.copy(qt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                    T.copy(do_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                    T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                           acc_ds[0:dim_k, 0:bv], clear_accum=True)
                    T.copy(acc_ds[0:dim_k, 0:bv], QDO[request, head, ci, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


# --------------------------------------------------------------------------- #
# Stage 2: serial dS recurrence                                              #
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=32)
def _stage2(batch, heads, length, dim_k, dim_v, chunk, dtype):
    c = _cfg(chunk, dim_k, dim_v, dtype, batch * heads)
    ck, bv, dk_mad = c["ck"], c["bv"], c["dk_mad"]
    threads = c["threads"]
    nc = length // chunk
    works = batch * heads

    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        MT: T.Tensor((batch, heads, nc, ck, ck), dtype),
        QDO: T.Tensor((batch, heads, nc, dim_k, bv), "float32"),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, bv), dtype),
        XG3: T.Tensor((works, ck, bv), "float32"),
        XG4: T.Tensor((works, dim_k, bv), "float32"),
    ):
        with T.Kernel(works) as bx:
            request, head = bx // heads, bx % heads
            ds = T.alloc_shared((dim_k, dim_v), "float32")
            ds_land = T.alloc_shared((dim_k, bv), "float32")
            ds_dt = T.alloc_shared((dim_k, bv), dtype)
            du_ub = T.alloc_shared((ck, bv), dtype)
            small = T.alloc_shared((ck, ck), "float32")
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_v = T.alloc_l0c((ck, bv), "float32")
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (ds, ds_land, ds_dt, du_ub, small)})

            with T.SimtVF(threads=threads):
                for i, j in T.Parallel(dim_k, dim_v):
                    ds[i, j] = T.float32(0.0)  # the contract has no dS0
            T.ascend_pipe_barrier("PIPE_ALL")

            for it in T.serial(nc):
                ci = nc - 1 - it
                row0 = ci * ck
                T.copy(K[request, head, row0 : row0 + ck, :], k_l1)
                T.copy(W[request, head, row0 : row0 + ck, :], w_l1)
                T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True)
                T.copy(DO[request, head, row0 : row0 + ck, :], do_l1)
                T.copy(MT[request, head, ci, :, :], mt_l1)
                # the state consumed by this chunk's G10/G09, saved for Stage 3
                T.copy(ds, DS[request, head, ci, :, :])
                T.ascend_pipe_barrier("PIPE_ALL")
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(dim_k, bv):
                        ds_dt[i, j] = T.cast(ds[i, j], dtype)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(ds_dt, ds_col_l1)

                # G05 dvn = Mt do, G10 dvn += k dS
                T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                T.copy(do_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:bv],
                       acc_v[0:ck, 0:bv], clear_accum=True)
                for mad in range(dk_mad):
                    c0 = mad * MAD_K
                    T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                    T.copy(ds_col_l1[c0 : c0 + MAD_K, 0:bv], right_nt[0:MAD_K, 0:bv])
                    T.gemm(left_l0[0:ck, 0:MAD_K], right_nt[0:MAD_K, 0:bv],
                           acc_v[0:ck, 0:bv], clear_accum=False)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(acc_v[0:ck, 0:bv], XG3[bx, :, :])
                T.copy(XG3[bx, :, :], small[0:ck, 0:bv])
                T.ascend_pipe_barrier("PIPE_ALL")
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(ck, bv):
                        du_ub[i, j] = T.cast(small[i, j], dtype)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(du_ub, DVN[request, head, ci, :, :])
                T.copy(du_ub, du_l1)

                # G12 dS -= w^T du, then dS += qdo (G03 source)
                T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                T.copy(du_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                       acc_ds[0:dim_k, 0:bv], clear_accum=True)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(acc_ds[0:dim_k, 0:bv], XG4[bx, :, :])
                T.copy(XG4[bx, :, :], ds_land)
                T.ascend_pipe_barrier("PIPE_ALL")
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(dim_k, bv):
                        ds[i, j] = ds[i, j] - ds_land[i, j]
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(QDO[request, head, ci, :, :], ds_land)
                T.ascend_pipe_barrier("PIPE_ALL")
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(dim_k, bv):
                        ds[i, j] = ds[i, j] + ds_land[i, j]
                T.ascend_pipe_barrier("PIPE_ALL")

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


# --------------------------------------------------------------------------- #
# Stage 3: all remaining chunk-parallel gradients                            #
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=32)
def _stage3(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks):
    c = _cfg(chunk, dim_k, dim_v, dtype, blocks)
    ck, bv, dk_mad, n_bv = c["ck"], c["bv"], c["dk_mad"], c["n_bv"]
    threads = c["threads"]
    nc = length // chunk
    works = batch * heads * nc
    n_k = dim_k // ck

    @T.prim_func
    def main(
        DO: T.Tensor((batch, heads, length, dim_v), dtype),
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        V: T.Tensor((batch, heads, length, dim_v), dtype),
        BETA: T.Tensor((batch, heads, length), dtype),
        S: T.Tensor((batch, heads, nc + 1, dim_k, dim_v), "float32"),
        AW: T.Tensor((batch, heads, length, chunk), dtype),
        AU: T.Tensor((batch, heads, length, chunk), dtype),
        VN: T.Tensor((batch, heads, nc, ck, bv), dtype),
        DS: T.Tensor((batch, heads, nc, dim_k, dim_v), "float32"),
        DVN: T.Tensor((batch, heads, nc, ck, bv), dtype),
        DQ: T.Tensor((batch, heads, length, dim_k), dtype),
        DKO: T.Tensor((batch, heads, length, dim_k), dtype),
        DVO: T.Tensor((batch, heads, length, dim_v), dtype),
        DBETA: T.Tensor((batch, heads, length), dtype),
        XG6: T.Tensor((blocks, ck, bv), "float32"),
        XG7: T.Tensor((blocks, ck, dim_k), "float32"),
        XG8: T.Tensor((blocks, ck, ck), "float32"),
        XG9: T.Tensor((blocks, ck, ck), "float32"),
        XG10: T.Tensor((blocks, ck, dim_k), "float32"),
        XG11: T.Tensor((blocks, ck, dim_k), "float32"),
        XG12: T.Tensor((blocks, ck, ck), "float32"),
        XG13: T.Tensor((blocks, ck, ck), "float32"),
        XG14: T.Tensor((blocks, ck, ck), "float32"),
        XG15: T.Tensor((blocks, ck, ck), "float32"),
        XG16: T.Tensor((blocks, ck, dim_k), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            v_ub = T.alloc_shared((ck, bv), dtype)
            vn_ub = T.alloc_shared((ck, bv), dtype)
            du_ub = T.alloc_shared((ck, bv), dtype)
            s_dt = T.alloc_shared((dim_k, bv), dtype)
            ds_dt = T.alloc_shared((dim_k, bv), dtype)
            beta_tmp = T.alloc_shared((ck,), dtype)
            cc_dt = T.alloc_shared((ck, ck), dtype)
            ct_ub = T.alloc_shared((ck, ck), dtype)
            cc_f32 = T.alloc_shared((ck, ck), "float32")
            small = T.alloc_shared((ck, ck), "float32")
            # dS is consumed before dP lands in `cc_f32`, so the two 16 KiB fp32 tiles
            # can share one storage (the monolithic kernel aliases `ds_land` into
            # `small` for the same reason).
            ds_ub = cc_f32 if dim_k <= ck else T.alloc_shared((dim_k, dim_v), "float32")
            # At dim_k <= chunk the S landing *is* `small` (the monolithic kernel does
            # exactly this); above that it needs its own (dim_k, bv) tile.
            ds_land = small if dim_k <= ck else T.alloc_shared((dim_k, bv), "float32")
            beta_s = T.alloc_shared((ck,), "float32")
            dbeta_s = T.alloc_shared((ck,), "float32")
            row_wide = T.alloc_shared((dim_k,), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            v_l1 = T.alloc_l1((ck, dim_v), dtype)
            aw_l1 = T.alloc_l1((ck, ck), dtype)
            awt_l1 = T.alloc_l1((ck, ck), dtype)
            aut_l1 = T.alloc_l1((ck, ck), dtype)
            dqk_l1 = T.alloc_l1((ck, ck), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            dg_l1 = T.alloc_l1((ck, ck), dtype)
            dgt_l1 = T.alloc_l1((ck, ck), dtype)
            da_l1 = T.alloc_l1((ck, ck), dtype)
            dp1_l1 = T.alloc_l1((ck, ck), dtype)
            sp_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            vn_l1 = T.alloc_l1((ck, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            dw_l1 = T.alloc_l1((ck, dim_k), dtype)
            awtb_l1 = T.alloc_l1((ck, ck), dtype)
            left_l0 = T.alloc_l0a((max(ck, dim_k), MAD_K), dtype)
            right_nt = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            right_t = T.alloc_l0b((max(ck, dim_k, dim_v), max(ck, dim_k, bv)), dtype)
            acc_dq = T.alloc_l0c((ck, dim_k), "float32")
            acc_dk = T.alloc_l0c((ck, dim_k), "float32")
            acc_dw = T.alloc_l0c((ck, dim_k), "float32")
            acc_dm = T.alloc_l0c((ck, ck), "float32")
            acc_dmt = T.alloc_l0c((ck, ck), "float32")
            acc_cc = T.alloc_l0c((ck, ck), "float32")
            acc_v = T.alloc_l0c((ck, bv), "float32")
            T.annotate_buffer_versions(
                {b: 1 for b in (v_ub, vn_ub, du_ub, s_dt, ds_dt, beta_tmp, cc_dt,
                                ct_ub, cc_f32, small, beta_s, dbeta_s, row_wide)})

            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    ci = work % nc
                    bh = work // nc
                    request, head = bh // heads, bh % heads
                    row0 = ci * ck

                    T.copy(Q[request, head, row0 : row0 + ck, :], q_l1)
                    T.copy(K[request, head, row0 : row0 + ck, :], k_l1)
                    T.copy(DO[request, head, row0 : row0 + ck, :], do_l1)
                    T.copy(V[request, head, row0 : row0 + ck, :], v_ub)
                    T.copy(V[request, head, row0 : row0 + ck, :], v_l1)
                    T.copy(AW[request, head, row0 : row0 + ck, :], awt_l1, transpose=True)
                    T.copy(AU[request, head, row0 : row0 + ck, :], aut_l1, transpose=True)
                    T.copy(AW[request, head, row0 : row0 + ck, :], aw_l1)
                    T.copy(BETA[request, head, row0 : row0 + ck], beta_tmp)
                    T.copy(VN[request, head, ci, :, :], vn_ub)
                    T.copy(DVN[request, head, ci, :, :], du_ub)
                    T.copy(DS[request, head, ci, :, :], ds_ub)
                    T.copy(S[request, head, ci, 0:dim_k, 0:bv], ds_land)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(ck):
                            beta_s[i] = T.cast(beta_tmp[i], "float32")
                        for i in T.Parallel(ck):
                            dbeta_s[i] = T.float32(0.0)
                        for i, j in T.Parallel(dim_k, bv):
                            s_dt[i, j] = T.cast(ds_land[i, j], dtype)
                        for i, j in T.Parallel(dim_k, bv):
                            ds_dt[i, j] = T.cast(ds_ub[i, j], dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(s_dt, sp_col_l1)
                    T.copy(ds_dt, ds_col_l1)
                    T.copy(vn_ub, vn_l1)
                    T.copy(du_ub, du_l1)

                    # diag(beta) * Aw^T, for `dk += beta * tk`
                    T.copy(AW[request, head, row0 : row0 + ck, :], cc_dt)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(ck, ck):
                            ct_ub[i, j] = T.cast(beta_s[i] * T.cast(cc_dt[j, i], "float32"),
                                                 dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(ct_ub, awtb_l1)
                    T.ascend_pipe_barrier("PIPE_ALL")

                    for bv_i in range(n_bv):
                        j0 = bv_i * bv
                        # G02 dq += do Sp^T
                        T.copy(do_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(sp_col_l1[0:dim_k, 0:bv], right_t[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                               acc_dq[0:ck, 0:dim_k], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G06 dM = do vn^T ; G06t dM^T = vn do^T
                        T.copy(do_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                        T.copy(vn_l1[0:ck, 0:bv], right_t[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:ck, 0:bv],
                               acc_dm[0:ck, 0:ck], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        T.copy(vn_l1[0:ck, 0:bv], left_l0[0:ck, 0:bv])
                        T.copy(do_l1[0:ck, j0 : j0 + bv], right_t[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:ck, 0:bv],
                               acc_dmt[0:ck, 0:ck], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G09 dk += vn dS^T
                        T.copy(vn_l1[0:ck, 0:bv], left_l0[0:ck, 0:bv])
                        T.copy(ds_col_l1[0:dim_k, 0:bv], right_t[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                               acc_dk[0:ck, 0:dim_k], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G11 dw += du Sp^T
                        T.copy(du_l1[0:ck, 0:bv], left_l0[0:ck, 0:bv])
                        T.copy(sp_col_l1[0:dim_k, 0:bv], right_t[0:dim_k, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                               acc_dw[0:ck, 0:dim_k], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G16 dAinv += du v^T
                        T.copy(du_l1[0:ck, 0:bv], left_l0[0:ck, 0:bv])
                        T.copy(v_l1[0:ck, j0 : j0 + bv], right_t[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:bv], right_t[0:ck, 0:bv],
                               acc_cc[0:ck, 0:ck], transpose_B=True,
                               clear_accum=(bv_i == 0))
                        # G14 tv = Au^T du ; dv = beta * tv, dbeta += rowsum(tv * v)
                        T.copy(aut_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(du_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:bv],
                               acc_v[0:ck, 0:bv], clear_accum=True)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(acc_v[0:ck, 0:bv], XG6[bx, :, :])
                        T.copy(XG6[bx, :, :], small[0:ck, 0:bv])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(ck, bv):
                                vn_ub[i, j] = T.cast(beta_s[i] * small[i, j], dtype)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(vn_ub, DVO[request, head, row0 : row0 + ck, j0 : j0 + bv])
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(ck, bv):
                                small[i, j] = small[i, j] * T.cast(v_ub[i, j], "float32")
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(ck):
                                av = T.alloc_local((1,), "float32")
                                av[0] = T.float32(0.0)
                                for j in T.serial(bv):
                                    av[0] = av[0] + small[i, j]
                                row_wide[i] = av[0]
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(ck):
                                dbeta_s[i] = dbeta_s[i] + row_wide[i]
                        T.ascend_pipe_barrier("PIPE_ALL")

                    # dw = -G11 -> L1
                    T.copy(acc_dw[0:ck, 0:dim_k], XG7[bx, :, :])
                    for m in range(n_k):
                        c0 = m * ck
                        T.copy(XG7[bx, :, c0 : c0 + ck], small)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(ck, ck):
                                cc_dt[i, j] = T.cast(T.float32(-1.0) * small[i, j], dtype)
                        T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(cc_dt, dw_l1)
                    T.ascend_pipe_barrier("PIPE_ALL")

                    # dqk = tril(dM) ; dqk^T = triu(dM^T)
                    T.copy(acc_dm[0:ck, 0:ck], XG8[bx, :, :])
                    T.copy(XG8[bx, :, :], cc_f32[0:ck, 0:ck])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(ck, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j <= i, cc_f32[i, j], T.float32(0.0)), dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(cc_dt, dqk_l1)
                    T.copy(acc_dmt[0:ck, 0:ck], XG9[bx, :, :])
                    T.copy(XG9[bx, :, :], cc_f32[0:ck, 0:ck])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(ck, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j >= i, cc_f32[i, j], T.float32(0.0)), dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(cc_dt, mt_l1)
                    T.ascend_pipe_barrier("PIPE_ALL")

                    # G07 dq += dqk k ; G08 dk += dqk^T q ; G13 dk += beta*tk
                    T.copy(dqk_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dq[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(q_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(awtb_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(dw_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], clear_accum=False)
                    T.ascend_pipe_barrier("PIPE_ALL")

                    # dq -> GM
                    T.copy(acc_dq[0:ck, 0:dim_k], XG10[bx, :, :])
                    for m in range(n_k):
                        c0 = m * ck
                        T.copy(XG10[bx, :, c0 : c0 + ck], small)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(ck, ck):
                                cc_dt[i, j] = T.cast(small[i, j], dtype)
                        T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(cc_dt, DQ[request, head, row0 : row0 + ck, :])

                    # G13b tk = Aw^T dw ; dbeta += rowsum(tk * k)
                    T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(dw_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dq[0:ck, 0:dim_k], clear_accum=True)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(acc_dq[0:ck, 0:dim_k], XG11[bx, :, :])
                    for m in range(n_k):
                        c0 = m * ck
                        T.copy(XG11[bx, :, c0 : c0 + ck], small)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(K[request, head, row0 : row0 + ck, c0 : c0 + ck], cc_dt)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(ck, ck):
                                small[i, j] = small[i, j] * T.cast(cc_dt[i, j], "float32")
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(ck):
                                av = T.alloc_local((1,), "float32")
                                av[0] = T.float32(0.0)
                                for j in T.serial(ck):
                                    av[0] = av[0] + small[i, j]
                                row_wide[i] = av[0]
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(ck):
                                dbeta_s[i] = dbeta_s[i] + row_wide[i]
                        T.ascend_pipe_barrier("PIPE_ALL")

                    # G15 dAinv = dw k^T  (acc_cc already holds G16's du v^T)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(dw_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=False)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(acc_cc[0:ck, 0:ck], XG12[bx, :, :])
                    T.copy(XG12[bx, :, :], cc_f32[0:ck, 0:ck])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(ck, ck):
                            cc_dt[i, j] = T.cast(cc_f32[i, j] * beta_s[j], dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(cc_dt, da_l1)
                    T.ascend_pipe_barrier("PIPE_ALL")

                    # G17 X = Aw^T dAinv ; G18 dP = X Aw^T
                    T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(da_l1[0:ck, 0:ck], right_nt[0:ck, 0:ck])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:ck],
                           acc_cc[0:ck, 0:ck], clear_accum=True)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(acc_cc[0:ck, 0:ck], XG13[bx, :, :])
                    T.copy(XG13[bx, :, :], cc_f32[0:ck, 0:ck])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(ck, ck):
                            cc_dt[i, j] = T.cast(cc_f32[i, j], dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(cc_dt, dp1_l1)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(dp1_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(aw_l1[0:ck, 0:ck], right_t[0:ck, 0:ck])
                    T.gemm(left_l0[0:ck, 0:ck], right_t[0:ck, 0:ck],
                           acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=True)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(acc_cc[0:ck, 0:ck], XG14[bx, :, :])
                    T.copy(XG14[bx, :, :], cc_f32[0:ck, 0:ck])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # dG = strict_tril(dP) * beta  (dP itself stays in cc_f32)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(ck, ck):
                            cc_dt[i, j] = T.cast(
                                T.if_then_else(j < i, T.float32(-1.0) * cc_f32[i, j] * beta_s[i],
                                               T.float32(0.0)), dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(cc_dt, dg_l1)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(ck, ck):
                            ct_ub[j, i] = cc_dt[i, j]
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(ct_ub, dgt_l1)
                    T.ascend_pipe_barrier("PIPE_ALL")

                    # G19 kk = k k^T ; dbeta += rowsum(-strict_tril(dP) * kk)
                    for mad in range(dk_mad):
                        c0 = mad * MAD_K
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                        T.copy(k_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                        T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                               acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(acc_cc[0:ck, 0:ck], XG15[bx, :, :])
                    T.copy(XG15[bx, :, :], small[0:ck, 0:ck])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(ck, ck):
                            small[i, j] = small[i, j] * T.if_then_else(
                                j < i, T.float32(-1.0) * cc_f32[i, j], T.float32(0.0))
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(ck):
                            av = T.alloc_local((1,), "float32")
                            av[0] = T.float32(0.0)
                            for j in T.serial(ck):
                                av[0] = av[0] + small[i, j]
                            row_wide[i] = av[0]
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(ck):
                            dbeta_s[i] = dbeta_s[i] + row_wide[i]
                    T.ascend_pipe_barrier("PIPE_ALL")

                    # G20/G21 dk += dG k + dG^T k
                    T.copy(dg_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], clear_accum=False)
                    T.copy(dgt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                    T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                           acc_dk[0:ck, 0:dim_k], clear_accum=False)
                    T.ascend_pipe_barrier("PIPE_ALL")

                    # dk -> GM
                    T.copy(acc_dk[0:ck, 0:dim_k], XG16[bx, :, :])
                    for m in range(n_k):
                        c0 = m * ck
                        T.copy(XG16[bx, :, c0 : c0 + ck], small)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(ck, ck):
                                cc_dt[i, j] = T.cast(small[i, j], dtype)
                        T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(cc_dt, DKO[request, head, row0 : row0 + ck, :])
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(ck):
                            beta_tmp[i] = T.cast(dbeta_s[i], dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(beta_tmp, DBETA[request, head, row0 : row0 + ck])
                    T.ascend_pipe_barrier("PIPE_ALL")

    return tilelang.compile(main, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_fast_math": False})


# --------------------------------------------------------------------------- #
# runner                                                                     #
# --------------------------------------------------------------------------- #
class SplitBwdRunner:
    """Callable that owns the three compiled stages and their intermediate buffers."""

    def __init__(self, batch, heads, length, dim_k, dim_v, chunk, dtype):
        self._wide = (
            dim_k == 2 * MAD_K and dim_v == 2 * MAD_K and chunk == MAD_K
            and dtype in ("float16", "bfloat16")
        )
        if self._wide:
            from .deltanet_bwd_wide import wide_plan

            pl = wide_plan(chunk, dim_k, dim_v, dtype)
        else:
            pl = split_plan(chunk, dim_k, dim_v, dtype)
        if pl is None:
            raise ValueError(
                "split backward only serves chunk=dim_k=dim_v=64, "
                "or chunk=64 with dim_k=dim_v=128"
            )
        self.shape = (batch, heads, length, dim_k, dim_v, chunk)
        self.nc = length // chunk
        self.dtype = getattr(torch, dtype)
        self.dev = None
        self._dual = os.environ.get("TILEOPS_DELTANET_BWD_DUAL", "1").strip() == "1"
        self._b3a = os.environ.get("TILEOPS_DELTANET_BWD_B3A", "1").strip() == "1"
        self._b3b = os.environ.get("TILEOPS_DELTANET_BWD_B3B", "1").strip() == "1"
        # S2 P/B reformulation (64 path): dS' = dS - Pm dS + B.
        self._pb = (not self._wide and self._dual
                    and os.environ.get("TILEOPS_DELTANET_BWD_PB", "1").strip() == "1")
        if self._wide:
            if not self._dual:
                raise ValueError("the 128 x 128 split path requires TILEOPS_DELTANET_BWD_DUAL=1")
            from .deltanet_bwd_wide import (
                _stage1_dual_wide,
                _stage2_dual_wide,
                _stage3_dual_wide,
            )

            self._s1 = _stage1_dual_wide(
                batch, heads, length, dim_k, dim_v, chunk, dtype, 28)
            # bv-split S2 is only worth it when the doubled grid still fits the
            # 28 AIC waves better than the full-width chain (measured 0.55x per
            # half): B*H=32/64 yes, B*H=16/48 no.
            bh = batch * heads
            base_waves = (bh + 27) // 28
            split_waves = (2 * bh + 27) // 28
            use_bv = (os.environ.get("TILEOPS_DELTANET_BWD_BVSPLIT", "1").strip() == "1"
                      and split_waves * 0.55 < base_waves)
            if use_bv:
                from .deltanet_bwd_wide import _stage2_wide_bv

                self._s2 = _stage2_wide_bv(
                    batch, heads, length, dim_k, dim_v, chunk, dtype)
            else:
                self._s2 = _stage2_dual_wide(
                    batch, heads, length, dim_k, dim_v, chunk, dtype)
            self._s3 = _stage3_dual_wide(
                batch, heads, length, dim_k, dim_v, chunk, dtype, 28)
        else:
            if self._dual and self._pb:
                from .deltanet_bwd_dual import _stage1_dual_pb

                self._s1 = _stage1_dual_pb(
                    batch, heads, length, dim_k, dim_v, chunk, dtype, 28)
            elif self._dual:
                from .deltanet_bwd_dual import _stage1_dual

                self._s1 = _stage1_dual(
                    batch, heads, length, dim_k, dim_v, chunk, dtype, 28)
            else:
                self._s1 = _stage1(
                    batch, heads, length, dim_k, dim_v, chunk, dtype, 28)
            if self._dual:
                if self._pb:
                    from .deltanet_bwd_dual import _stage2_dual_pb

                    self._s2 = _stage2_dual_pb(
                        batch, heads, length, dim_k, dim_v, chunk, dtype)
                elif self._b3a:
                    from .deltanet_bwd_dual import _stage2_dual_simd

                    self._s2 = _stage2_dual_simd(
                        batch, heads, length, dim_k, dim_v, chunk, dtype)
                else:
                    from .deltanet_bwd_dual import _stage2_dual

                    self._s2 = _stage2_dual(
                        batch, heads, length, dim_k, dim_v, chunk, dtype)
            else:
                self._s2 = _stage2(
                    batch, heads, length, dim_k, dim_v, chunk, dtype)
            self._b2 = os.environ.get("TILEOPS_DELTANET_BWD_B2", "0").strip() == "1"
            if self._dual:
                if self._b3b:
                    from .deltanet_bwd_dual import _stage3_dual_b3

                    self._s3 = _stage3_dual_b3(
                        batch, heads, length, dim_k, dim_v, chunk, dtype, 28)
                elif self._b2:
                    # B2 is folded into B3; keep the flag as an alias.
                    from .deltanet_bwd_dual import _stage3_dual_b3

                    self._s3 = _stage3_dual_b3(
                        batch, heads, length, dim_k, dim_v, chunk, dtype, 28)
                else:
                    from .deltanet_bwd_dual import _stage3_dual

                    self._s3 = _stage3_dual(
                        batch, heads, length, dim_k, dim_v, chunk, dtype, 28)
            else:
                self._s3 = _stage3(
                    batch, heads, length, dim_k, dim_v, chunk, dtype, 28)
        self._bufs = None

    def _buffers(self, dev):
        if self._bufs is not None and self.dev == dev:
            return self._bufs
        batch, heads, length, dim_k, dim_v, chunk = self.shape
        nc = self.nc
        ck, bv = chunk, dim_v
        f32 = torch.float32
        dt = self.dtype
        if self._pb:
            self._bufs = {
                "VN": torch.empty((batch, heads, nc, ck, bv), dtype=dt, device=dev),
                "MD": torch.empty((batch, heads, nc, ck, dim_v), dtype=f32, device=dev),
                "PM": torch.empty((batch, heads, nc, dim_k, dim_k), dtype=dt, device=dev),
                "B": torch.empty((batch, heads, nc, dim_k, dim_v), dtype=f32, device=dev),
                "DS": torch.empty((batch, heads, nc, dim_k, dim_v), dtype=f32, device=dev),
                "DVN": torch.empty((batch, heads, nc, ck, bv), dtype=dt, device=dev),
            }
            self.dev = dev
            return self._bufs
        self._bufs = {
            "VN": torch.empty((batch, heads, nc, ck, bv), dtype=dt, device=dev),
            "MT": torch.empty((batch, heads, nc, ck, ck), dtype=dt, device=dev),
            "QDO": torch.empty((batch, heads, nc, dim_k, bv), dtype=f32, device=dev),
            "DS": torch.empty((batch, heads, nc, dim_k, dim_v), dtype=f32, device=dev),
            "DVN": torch.empty((batch, heads, nc, ck, bv), dtype=dt, device=dev),
            **({} if self._dual else {
                "S1_XG1": torch.empty((28, ck, ck), dtype=f32, device=dev),
                "S1_XG2": torch.empty((28, ck, bv), dtype=f32, device=dev),
            }),
            **({} if self._dual else {
                "S2_XG3": torch.empty((batch * heads, ck, bv), dtype=f32, device=dev),
                "S2_XG4": torch.empty((batch * heads, dim_k, bv), dtype=f32, device=dev),
            }),
            **({} if self._dual else {
                "S3_XG6": torch.empty((28, ck, bv), dtype=f32, device=dev),
                "S3_XG7": torch.empty((28, ck, dim_k), dtype=f32, device=dev),
                "S3_XG8": torch.empty((28, ck, ck), dtype=f32, device=dev),
                "S3_XG9": torch.empty((28, ck, ck), dtype=f32, device=dev),
                "S3_XG10": torch.empty((28, ck, dim_k), dtype=f32, device=dev),
                "S3_XG11": torch.empty((28, ck, dim_k), dtype=f32, device=dev),
                "S3_XG12": torch.empty((28, ck, ck), dtype=f32, device=dev),
                "S3_XG13": torch.empty((28, ck, ck), dtype=f32, device=dev),
                "S3_XG14": torch.empty((28, ck, ck), dtype=f32, device=dev),
                "S3_XG15": torch.empty((28, ck, ck), dtype=f32, device=dev),
                "S3_XG16": torch.empty((28, ck, dim_k), dtype=f32, device=dev),
            }),
        }
        self.dev = dev
        return self._bufs

    def __call__(self, do, q, k, v, beta, S, Aw, Au, w, u, dq, dk, dv, dbeta):
        b = self._buffers(q.device)
        if self._pb:
            self._s1(q, k, do, S, w, u, b["VN"], b["MD"], b["PM"], b["B"])
            self._s2(k, b["MD"], b["PM"], b["B"], b["DS"], b["DVN"])
        elif self._dual:
            self._s1(q, k, do, S, w, u, b["VN"], b["MT"], b["QDO"])
            self._s2(k, w, do, b["MT"], b["QDO"], b["DS"], b["DVN"])
        else:
            self._s1(q, k, do, S, w, u, b["VN"], b["MT"], b["QDO"],
                     b["S1_XG1"], b["S1_XG2"])
            self._s2(k, w, do, b["MT"], b["QDO"], b["DS"], b["DVN"],
                     b["S2_XG3"], b["S2_XG4"])
        if self._dual:
            self._s3(do, q, k, v, beta, S, Aw, Au, b["VN"], b["DS"], b["DVN"],
                     dq, dk, dv, dbeta)
        else:
            self._s3(do, q, k, v, beta, S, Aw, Au, b["VN"], b["DS"], b["DVN"],
                     dq, dk, dv, dbeta,
                     b["S3_XG6"], b["S3_XG7"], b["S3_XG8"], b["S3_XG9"],
                     b["S3_XG10"], b["S3_XG11"], b["S3_XG12"], b["S3_XG13"],
                     b["S3_XG14"], b["S3_XG15"], b["S3_XG16"])
        return dq, dk, dv, dbeta


def bwd_split_launch(do, q, k, v, beta, S, Aw, Au, w, u, chunk):
    dt = str(do.dtype).split(".")[-1]
    batch, heads, length, dim_k = q.shape
    dim_v = v.shape[-1]
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dbeta = torch.empty_like(beta)
    runner = SplitBwdRunner(batch, heads, length, dim_k, dim_v, chunk, dt)
    runner(do, q, k, v, beta, S, Aw, Au, w, u, dq, dk, dv, dbeta)
    return dq, dk, dv, dbeta
