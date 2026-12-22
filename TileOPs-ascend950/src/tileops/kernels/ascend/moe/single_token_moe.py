"""Dedicated T == 1 routed-expert path (56-AIV balanced GEMV, double buffered).

For a single token with top-k routes the expert FFN is two memory-bound GEMV
launches:

1. ``gate_up``: each of the 56 vector cores owns a balanced contiguous slice of
   the ``K x F`` (gate, up) output pairs.  ``hidden`` stays resident in UB as
   fp32; weight rows stream in batches of 8 pairs (8 gate rows + 8 up rows =
   two 32 KiB contiguous bursts) through a ping-pong pair of UB slots so the
   MTE2 copy of the next batch overlaps the SIMD dot products of the current
   batch.  Each dot folds 256 hidden lanes per group into four independent
   64-lane fp32 accumulators before one ``vcadd`` reduction; silu(gate)*up is
   written as one scalar per pair to ``Act[K*F]``.
2. ``down_reduce``: each core owns a balanced slice of the ``H`` output columns
   (<= ceil(H/56) = 37 for H=2048) and loads the whole slice's weight block for
   each route in one contiguous copy (max_cols x F contiguous rows), ping-pong
   double buffered across the top-k routes.  The dot product is scaled by
   ``topk_weights[k]`` and accumulated in fp32 in UB across routes before a
   single output store of its column slice.
"""

import functools

import torch
import tilelang
import tilelang.ascend.language as T

_FLUSH_PASS = {
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
    tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}

_BATCH = 8


def _simd_blocks(total: int) -> int:
    from tilelang.carver.arch.driver import get_num_vector_cores

    return min(get_num_vector_cores(), total)


@functools.lru_cache(maxsize=16)
def _build_gate_up_gemv(
    top_k: int, hidden: int, ffn: int, experts: int, dtype: str, out_dtype: str
):
    total = top_k * ffn
    blocks = _simd_blocks(total)
    max_pairs = (total + blocks - 1) // blocks + 1
    max_pad = ((max_pairs + 63) // 64) * 64
    groups_h = hidden // 256
    B = min(_BATCH, ffn)
    max_batches = (max_pairs + B - 1) // B + 1

    @T.prim_func
    def main(
        Hidden: T.Tensor((1, hidden), dtype),
        Ids: T.Tensor((1, top_k), "int32"),
        W1: T.Tensor((experts, 2 * ffn, hidden), dtype),
        Act: T.Tensor((top_k * ffn,), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            x_bf = T.alloc_shared((hidden,), dtype)
            x32 = T.alloc_shared((hidden,), "float32")
            ids_ub = T.alloc_shared((top_k,), "int32")
            wg0 = T.alloc_shared((B, hidden), dtype)
            wu0 = T.alloc_shared((B, hidden), dtype)
            wg1 = T.alloc_shared((B, hidden), dtype)
            wu1 = T.alloc_shared((B, hidden), dtype)
            act32 = T.alloc_shared((max_pad,), "float32")
            act_bf = T.alloc_shared((max_pad,), out_dtype)
            p0 = bx * total // blocks
            p1 = (bx + 1) * total // blocks
            n_pairs = p1 - p0
            T.ascend_set_flag("V_MTE2", 0)
            T.ascend_set_flag("V_MTE2", 1)
            T.ascend_wait_flag("V_MTE2", 0)
            T.copy(Hidden[0, 0:hidden], x_bf)
            T.copy(Ids[0, 0:top_k], ids_ub)
            T.ascend_set_flag("MTE2_S", 0)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_S", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                full = T.simd.pset(32)
                for chunk in T.serial(hidden // 64):
                    base = chunk * 64
                    v = T.simd.vcvt(
                        T.simd.vld(x_bf[base], dist="UNPK_B16"), "float32", part=0
                    )
                    T.simd.vsts(x32[base], v, full)
            T.ascend_set_flag("V_MTE2", 0)
            pl = T.alloc_var("int32", init=0)
            for k in T.serial(top_k):
                rstart = k * ffn
                rend = rstart + ffn
                lo = T.max(p0, rstart)
                hi = T.min(p1, rend)
                if lo < hi:
                    eid = ids_ub[k]
                    jlo = lo - rstart
                    jhi = hi - rstart
                    js0 = T.min(jlo, ffn - B)
                    T.ascend_wait_flag("V_MTE2", 0)
                    T.copy(W1[eid, js0 : js0 + B, 0:hidden], wg0)
                    T.copy(W1[eid, ffn + js0 : ffn + js0 + B, 0:hidden], wu0)
                    T.ascend_set_flag("MTE2_V", 0)
                    for bi in T.serial(max_batches):
                        j = jlo + bi * B
                        if j < jhi:
                            cnt = T.min(B, jhi - j)
                            cur = bi % 2
                            nxt = 1 - cur
                            jn = j + B
                            if jn < jhi:
                                jsn = T.min(jn, ffn - B)
                                T.ascend_wait_flag("V_MTE2", nxt)
                                if nxt == 0:
                                    T.copy(W1[eid, jsn : jsn + B, 0:hidden], wg0)
                                    T.copy(
                                        W1[eid, ffn + jsn : ffn + jsn + B, 0:hidden], wu0
                                    )
                                else:
                                    T.copy(W1[eid, jsn : jsn + B, 0:hidden], wg1)
                                    T.copy(
                                        W1[eid, ffn + jsn : ffn + jsn + B, 0:hidden], wu1
                                    )
                                T.ascend_set_flag("MTE2_V", nxt)
                            T.ascend_wait_flag("MTE2_V", cur)
                            js = T.min(j, ffn - B)
                            off = j - js
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                one = T.simd.pset(32, "PAT_VL1")
                                onef = T.simd.vdup(T.float32(1.0), "float32", full)
                                zero = T.simd.vdup(T.float32(0.0), "float32", full)
                                T.simd.mem_bar("VST_VLD")
                                gs_tmp = T.simd.alloc_local(4, "float32")
                                us_tmp = T.simd.alloc_local(4, "float32")
                                for r in T.serial(B):
                                    if r < cnt:
                                        row = off + r
                                        accg = T.simd.alloc_local(4, "float32")
                                        accu = T.simd.alloc_local(4, "float32")
                                        accg[0] = zero
                                        accg[1] = zero
                                        accg[2] = zero
                                        accg[3] = zero
                                        accu[0] = zero
                                        accu[1] = zero
                                        accu[2] = zero
                                        accu[3] = zero
                                        for g in T.serial(groups_h):
                                            base = g * 256
                                            x0 = T.simd.vld(x32[base])
                                            x1 = T.simd.vld(x32[base + 64])
                                            x2 = T.simd.vld(x32[base + 128])
                                            x3 = T.simd.vld(x32[base + 192])
                                            if cur == 0:
                                                gs_tmp[0] = T.simd.vcvt(
                                                    T.simd.vld(wg0[row, base], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                gs_tmp[1] = T.simd.vcvt(
                                                    T.simd.vld(wg0[row, base + 64], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                gs_tmp[2] = T.simd.vcvt(
                                                    T.simd.vld(wg0[row, base + 128], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                gs_tmp[3] = T.simd.vcvt(
                                                    T.simd.vld(wg0[row, base + 192], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                us_tmp[0] = T.simd.vcvt(
                                                    T.simd.vld(wu0[row, base], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                us_tmp[1] = T.simd.vcvt(
                                                    T.simd.vld(wu0[row, base + 64], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                us_tmp[2] = T.simd.vcvt(
                                                    T.simd.vld(wu0[row, base + 128], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                us_tmp[3] = T.simd.vcvt(
                                                    T.simd.vld(wu0[row, base + 192], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                            else:
                                                gs_tmp[0] = T.simd.vcvt(
                                                    T.simd.vld(wg1[row, base], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                gs_tmp[1] = T.simd.vcvt(
                                                    T.simd.vld(wg1[row, base + 64], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                gs_tmp[2] = T.simd.vcvt(
                                                    T.simd.vld(wg1[row, base + 128], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                gs_tmp[3] = T.simd.vcvt(
                                                    T.simd.vld(wg1[row, base + 192], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                us_tmp[0] = T.simd.vcvt(
                                                    T.simd.vld(wu1[row, base], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                us_tmp[1] = T.simd.vcvt(
                                                    T.simd.vld(wu1[row, base + 64], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                us_tmp[2] = T.simd.vcvt(
                                                    T.simd.vld(wu1[row, base + 128], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                                us_tmp[3] = T.simd.vcvt(
                                                    T.simd.vld(wu1[row, base + 192], dist="UNPK_B16"),
                                                    "float32", part=0,
                                                )
                                            T.simd.vmula(accg[0], x0, gs_tmp[0], full)
                                            T.simd.vmula(accg[1], x1, gs_tmp[1], full)
                                            T.simd.vmula(accg[2], x2, gs_tmp[2], full)
                                            T.simd.vmula(accg[3], x3, gs_tmp[3], full)
                                            T.simd.vmula(accu[0], x0, us_tmp[0], full)
                                            T.simd.vmula(accu[1], x1, us_tmp[1], full)
                                            T.simd.vmula(accu[2], x2, us_tmp[2], full)
                                            T.simd.vmula(accu[3], x3, us_tmp[3], full)
                                        sg = T.simd.vadd(
                                            T.simd.vadd(accg[0], accg[1], full),
                                            T.simd.vadd(accg[2], accg[3], full),
                                            full,
                                        )
                                        su = T.simd.vadd(
                                            T.simd.vadd(accu[0], accu[1], full),
                                            T.simd.vadd(accu[2], accu[3], full),
                                            full,
                                        )
                                        gs = T.simd.vdupv(T.simd.vcadd(sg, full), full)
                                        us = T.simd.vdupv(T.simd.vcadd(su, full), full)
                                        ex = T.simd.vexp(
                                            T.simd.vmuls(gs, T.float32(-1.0), full), full
                                        )
                                        inv = T.simd.vdiv(
                                            onef,
                                            T.simd.vadds(ex, T.float32(1.0), full),
                                            full,
                                            precision="exact",
                                        )
                                        val = T.simd.vmul(
                                            T.simd.vmul(gs, inv, full), us, full
                                        )
                                        T.simd.vsts(
                                            act32[pl + r], val, one, "ONEPT_B32", extent=1
                                        )
                            T.ascend_set_flag("V_MTE2", cur)
                            pl = pl + cnt
            T.ascend_wait_flag("V_MTE2", 0)
            T.ascend_wait_flag("V_MTE2", 1)
            with T.SimdVF():
                full = T.simd.pset(32)
                T.simd.mem_bar("VST_VLD")
                for chunk in T.serial(max_pad // 64):
                    base = chunk * 64
                    v = T.simd.vld(act32[base])
                    o = T.simd.vcvt(v, out_dtype, part=0)
                    T.simd.vsts(act_bf[base], o, full, dist="PK_B32")
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(act_bf[0:n_pairs], Act[p0:p1])

    return tilelang.compile(main, target="ascend", out_idx=[], pass_configs=_FLUSH_PASS)


@functools.lru_cache(maxsize=16)
def _build_down_reduce_gemv(
    top_k: int,
    hidden: int,
    ffn: int,
    experts: int,
    dtype: str,
    out_dtype: str,
    scale: float,
):
    blocks = _simd_blocks(hidden)
    max_cols = (hidden + blocks - 1) // blocks
    max_pad = ((max_cols + 63) // 64) * 64
    groups_f = ffn // 256
    act_elems = top_k * ffn
    act_chunks = act_elems // 64
    parts = 1
    part_cols = (max_cols + parts - 1) // parts
    n_chunks = top_k * parts

    @T.prim_func
    def main(
        Act: T.Tensor((top_k * ffn,), dtype),
        Ids: T.Tensor((1, top_k), "int32"),
        Wts: T.Tensor((1, top_k), "float32"),
        W2: T.Tensor((experts, hidden, ffn), dtype),
        Y: T.Tensor((1, hidden), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            act_bf = T.alloc_shared((top_k * ffn,), dtype)
            act32 = T.alloc_shared((top_k * ffn,), "float32")
            ids_ub = T.alloc_shared((top_k,), "int32")
            w_ub = T.alloc_shared((top_k,), "float32")
            wb0 = T.alloc_shared((part_cols, ffn), dtype)
            wb1 = T.alloc_shared((part_cols, ffn), dtype)
            col32 = T.alloc_shared((max_pad,), "float32")
            out_bf = T.alloc_shared((max_pad,), out_dtype)
            c0 = bx * hidden // blocks
            c1 = (bx + 1) * hidden // blocks
            n_cols = c1 - c0
            T.ascend_set_flag("V_MTE2", 0)
            T.ascend_set_flag("V_MTE2", 1)
            T.ascend_wait_flag("V_MTE2", 0)
            T.copy(Act[0:top_k * ffn], act_bf)
            T.copy(Ids[0, 0:top_k], ids_ub)
            T.copy(Wts[0, 0:top_k], w_ub)
            T.ascend_set_flag("MTE2_S", 0)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_S", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                full = T.simd.pset(32)
                for chunk in T.serial(act_chunks):
                    base = chunk * 64
                    v = T.simd.vcvt(
                        T.simd.vld(act_bf[base], dist="UNPK_B16"), "float32", part=0
                    )
                    T.simd.vsts(act32[base], v, full)
                zero = T.simd.vdup(T.float32(0.0), "float32", full)
                for chunk in T.serial(max_pad // 64):
                    T.simd.vsts(col32[chunk * 64], zero, full)
            T.ascend_set_flag("V_MTE2", 0)
            pst0 = T.min(c0, hidden - part_cols)
            T.ascend_wait_flag("V_MTE2", 0)
            T.copy(W2[ids_ub[0], pst0 : pst0 + part_cols, 0:ffn], wb0)
            T.ascend_set_flag("MTE2_V", 0)
            for t in T.serial(n_chunks):
                k = t // parts
                part = t % parts
                cur = t % 2
                nxt = 1 - cur
                if t + 1 < n_chunks:
                    kn = (t + 1) // parts
                    partn = (t + 1) % parts
                    pstn = T.min(c0 + partn * part_cols, hidden - part_cols)
                    T.ascend_wait_flag("V_MTE2", nxt)
                    if nxt == 0:
                        T.copy(W2[ids_ub[kn], pstn : pstn + part_cols, 0:ffn], wb0)
                    else:
                        T.copy(W2[ids_ub[kn], pstn : pstn + part_cols, 0:ffn], wb1)
                    T.ascend_set_flag("MTE2_V", nxt)
                T.ascend_wait_flag("MTE2_V", cur)
                pst = T.min(c0 + part * part_cols, hidden - part_cols)
                poff = c0 + part * part_cols - pst
                pcnt = T.min(part_cols, n_cols - part * part_cols)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    one = T.simd.pset(32, "PAT_VL1")
                    wk = T.simd.vdup(w_ub[k], "float32", full)
                    zero = T.simd.vdup(T.float32(0.0), "float32", full)
                    T.simd.mem_bar("VST_VLD")
                    w_tmp = T.simd.alloc_local(4, "float32")
                    for r in T.serial(part_cols):
                        if r < pcnt:
                            row = poff + r
                            cidx = part * part_cols + r
                            acc = T.simd.alloc_local(4, "float32")
                            acc[0] = zero
                            acc[1] = zero
                            acc[2] = zero
                            acc[3] = zero
                            for g in T.serial(groups_f):
                                base = g * 256
                                a0 = T.simd.vld(act32[k * ffn + base])
                                a1 = T.simd.vld(act32[k * ffn + base + 64])
                                a2 = T.simd.vld(act32[k * ffn + base + 128])
                                a3 = T.simd.vld(act32[k * ffn + base + 192])
                                if cur == 0:
                                    w_tmp[0] = T.simd.vcvt(
                                        T.simd.vld(wb0[row, base], dist="UNPK_B16"),
                                        "float32", part=0,
                                    )
                                    w_tmp[1] = T.simd.vcvt(
                                        T.simd.vld(wb0[row, base + 64], dist="UNPK_B16"),
                                        "float32", part=0,
                                    )
                                    w_tmp[2] = T.simd.vcvt(
                                        T.simd.vld(wb0[row, base + 128], dist="UNPK_B16"),
                                        "float32", part=0,
                                    )
                                    w_tmp[3] = T.simd.vcvt(
                                        T.simd.vld(wb0[row, base + 192], dist="UNPK_B16"),
                                        "float32", part=0,
                                    )
                                else:
                                    w_tmp[0] = T.simd.vcvt(
                                        T.simd.vld(wb1[row, base], dist="UNPK_B16"),
                                        "float32", part=0,
                                    )
                                    w_tmp[1] = T.simd.vcvt(
                                        T.simd.vld(wb1[row, base + 64], dist="UNPK_B16"),
                                        "float32", part=0,
                                    )
                                    w_tmp[2] = T.simd.vcvt(
                                        T.simd.vld(wb1[row, base + 128], dist="UNPK_B16"),
                                        "float32", part=0,
                                    )
                                    w_tmp[3] = T.simd.vcvt(
                                        T.simd.vld(wb1[row, base + 192], dist="UNPK_B16"),
                                        "float32", part=0,
                                    )
                                T.simd.vmula(acc[0], a0, w_tmp[0], full)
                                T.simd.vmula(acc[1], a1, w_tmp[1], full)
                                T.simd.vmula(acc[2], a2, w_tmp[2], full)
                                T.simd.vmula(acc[3], a3, w_tmp[3], full)
                            s = T.simd.vadd(
                                T.simd.vadd(acc[0], acc[1], full),
                                T.simd.vadd(acc[2], acc[3], full),
                                full,
                            )
                            sv = T.simd.vdupv(T.simd.vcadd(s, full), full)
                            prod = T.simd.vmul(sv, wk, full)
                            prev = T.simd.vld(col32[cidx], dist="BRC_B32")
                            tot = T.simd.vadd(prev, prod, full)
                            T.simd.vsts(col32[cidx], tot, one, "ONEPT_B32", extent=1)
                T.ascend_set_flag("V_MTE2", cur)
            T.ascend_wait_flag("V_MTE2", 0)
            T.ascend_wait_flag("V_MTE2", 1)
            with T.SimdVF():
                full = T.simd.pset(32)
                T.simd.mem_bar("VST_VLD")
                for chunk in T.serial(max_pad // 64):
                    base = chunk * 64
                    v = T.simd.vld(col32[base])
                    if scale != 1.0:
                        v = T.simd.vmuls(v, T.float32(scale), full)
                    o = T.simd.vcvt(v, out_dtype, part=0)
                    T.simd.vsts(out_bf[base], o, full, dist="PK_B32")
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(out_bf[0:n_cols], Y[0, c0:c1])

    return tilelang.compile(main, target="ascend", out_idx=[], pass_configs=_FLUSH_PASS)


def run_single_token_moe(
    hidden_states,
    topk_ids,
    topk_weights,
    w_gate_up,
    w_down,
    output,
    scale: float,
):
    top_k = topk_ids.shape[1]
    experts, ffn2, hidden = w_gate_up.shape
    ffn = ffn2 // 2
    dtype_name = str(w_gate_up.dtype).split(".")[-1]
    out_dtype = str(output.dtype).split(".")[-1]
    scale_f = float(scale)
    act = torch.empty((top_k * ffn,), dtype=w_gate_up.dtype, device=hidden_states.device)
    k1 = _build_gate_up_gemv(top_k, hidden, ffn, experts, dtype_name, dtype_name)
    k2 = _build_down_reduce_gemv(
        top_k, hidden, ffn, experts, dtype_name, out_dtype, scale_f
    )
    k1(hidden_states, topk_ids, w_gate_up, act)
    k2(act, topk_ids, topk_weights, w_down, output)
    return output
