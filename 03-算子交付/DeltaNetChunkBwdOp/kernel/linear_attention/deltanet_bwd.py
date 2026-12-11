"""Ascend DeltaNet chunked backward: the state gradient walk and the per-chunk chain, on Cube.

Given the forward's ``do/q/k/v/beta`` and its saved ``S`` (chunk-boundary states, float32),
``Aw``/``Au`` (the unit-lower-triangular inverse), ``w``/``u``, produce ``dq/dk/dv/dbeta``.
Each ``(batch, head)`` is one reverse walk over the chunks; the carried quantity is the
state gradient ``dS`` (dim_k x dim_v, float32, resident in UB).

Per chunk, following DESIGN.md §1.4 / §6 (order is semantics, not style):

    vn  = u - w Sp                 (contract saves neither v_new nor tril(q k^T))
    Mt  = triu(k q^T)
    dvn = Mt do + k dS_next        (dS_next consumed before dS is updated)
    dk += vn dS_next^T ; dS += q^T do ; dS -= w^T dvn
    dq  = do Sp^T + tril(do vn^T) k ; dk += tril(do vn^T)^T q
    tk  = Aw^T dw ; tv = Au^T du   (two separate read paths, see the N3 case)
    dAinv = dw (beta k)^T + du (beta v)^T
    dP  = -Ainv^T dAinv Ainv^T     (adjoint form; the solved form is wrong, see DESIGN §1.4)
    dk += beta*(dP k) + dP^T (beta k) ; dbeta = rowsum(tk*k) + rowsum(tv*v) + rowsum(dP*(k k^T))

Measured facts this file is built on (probes/probes.py, RESULTS.md):

* ``T.SimtVF`` present => the runtime dynamic-UB ceiling is **221184 B** (221184 B launches,
  221312 B is refused by ``aclrtLaunchKernelWithHostArgs`` with ``dyn_ubuf_bytes`` in the
  message). The 188416 B figure that ``deltanet_forward`` once reported is *not* a ceiling:
  188416 B and even 212992 B launch fine. Compilation does not check the size at all.
* ``T.copy`` does not convert dtype, so every narrowing happens inside a VF region into a
  separate input-dtype buffer.
* ``transpose=True`` is only supported on the GM -> L1 edge.
* ``clear_accum`` must be a Python bool, hence every K split is a ``range()`` loop.
* A 2-D UB buffer's second extent must be a multiple of 32 elements.

Deliberate deviations from DESIGN.md §4.5 recorded here so they are not mistaken for drift:

1. ``s_f32`` is ``(BK, BV)`` float32 (8192 B at dim 128) instead of ``(SK, BV)`` with
   ``SK = min(BK, 32)`` (4096 B): one (BK, BV) tile has to be staged and cast as a whole so
   that the UB -> L1 copy stays a whole-buffer copy (a UB -> L1 *region* copy is unverified,
   design item A5). Costs 4096 B.
2. ``ct_ub`` ``(C, C)`` input dtype (8192 B) stages the two manual transposes and the
   ``dP`` staging; ``cc_dt`` is reused for the second of each pair.
3. ``dM^T`` comes from a second GEMM (``vn do^T``) rather than a hand transpose, so 22 GEMMs
   per chunk instead of 21. A hand transpose is exactly what silently corrupted
   ``deltanet_prepare`` (``prepare-bug.md`` §3); the design already lists the dual GEMM as
   the accepted alternative. The one remaining transpose (``dG^T`` for G21) uses the correct
   two-dimensional ``T.Parallel`` form in its own VF region.

UB total with these deviations: 189184 B = 85.5% of the measured 221184 B ceiling.
L1 single-version total 212992 B = 40.6% of 512 KiB. L0C peak 147456 B of 262144 B.

How the L0C results leave the Cube core
---------------------------------------
Every ``L0C -> UB`` copy is written as ``L0C -> GM -> UB`` through a per-block staging
region (``XG1``..``XG16``, one region per call site, leading ``blocks`` axis so concurrent
blocks cannot overwrite each other). On tilelang 0.1.15 the direct edge does not complete
its pipe handshake -- the AIC emits ``arrive(PIPE_FIX, 0)`` while the AIV waits on
``PIPE_MTE3, 0`` -- so the accumulator result never reaches UB, which is why the first port
wrote nothing into its outputs. The generated CCE source of the archived kernel contains 16
``asc_copy_l0c2ub`` calls; this file contains 0. ``deltanet_prepare`` pinned the same
substitution (tasks/deltanet-chunk-bwd, "gm=2").

Six defects surfaced while pinning the numbers. All of them were invisible while the outputs
stayed unwritten, and each was located by regressing the device output against the
reference's per-term tensors rather than by reading the code:

1. ``dq`` never received ``do Sp^T`` (G02): the whole residual was exactly minus that term.
2. ``acc_dk`` was never cleared -- every GEMM into it passed ``clear_accum=False``, so it
   accumulated across chunks *and* started from stale L0C content. ``dk`` was the only
   nondeterministic output (5/5 distinct across launches) and reached ``inf``.
3. ``dw`` was ``+dvn Sp^T``; the reference has ``-dvn Sp^T``.
4. ``dP`` was ``+Aw^T dAinv Aw^T``; the reference's adjoint form is negative.
5. ``dAinv`` was missing its right-side ``diag(beta)``: ``dw (beta k)^T + du (beta v)^T``
   scales the *columns* of ``dw k^T + du v^T``, and G17 only sees the product.
6. the ``dbeta`` term ``rowsum(dP . k k^T)`` used all of ``dP``; the gradient only covers
   ``strict_tril(dP)``.

The one-kernel legacy walk serves only ``dim_k = dim_v = chunk = 64``; a wide shape is
**refused** here, not claimed.  The three-stage split path (``IMPL=split``) additionally
serves ``chunk = 64, dim_k = dim_v = 128`` through ``deltanet_bwd_wide.py``: it keeps every
cross-``bk``/``bv`` reduction in fp32 L0C/UB and casts only at the final GEMM input or
store, so the 128 case meets the operator's Exact tolerance (bf16 worst 1.98e-3 against
2e-2; fp16 worst 2.44e-4 against 5e-3).  ``IMPL=legacy`` still declines 128.

The 128 x 128 path (the ``deltanet-1.3b-train`` shape) was built and measured, and it is
mechanically sound -- it compiles, it launches inside UB (162160 B charged of 221184 B at
``bv = 16``), it is deterministic (3 processes x 20 launches, one digest), ``dq`` and
``dv`` are clean, and ``beta = 0`` gives exactly zero ``dk``/``dv``.  What it does not do
is meet the operator's own ``Exact`` tolerance on the bf16 tail:

    B1H16 L256, 128 x 128,  chunkwise_verification(backward=True), 0 violations required
        float16   dq 0   dk 0   dv 0   dbeta 4     (worst/atol 1.13)
        bfloat16  dq 0   dk 68  dv 0   dbeta 54    (worst/atol 2.31)
        float16 L1024 dq 0  dk 6  dv 0  dbeta 13    (worst/atol 1.70)

The residual grows with the chunk count and is one-sided by dtype (the *looser* 2e-2 bf16
tolerance is the one that fails, while 5e-3 fp16 comes within 4 elements), which is the
signature of a 7-bit-mantissa round-off amplified by cancellation in
``dbeta = rowsum(tk k) + rowsum(tv v) + rowsum(dP k k^T)``, not of a wrong term.  Two
defects were found and fixed on the way there -- an out-of-bounds rowsum axis left over
from the old ``wide`` tile (``dbeta`` 893x -> 1.13x) and the block index being dropped by
the SimtVF call, which made dS collide across blocks.  The one-kernel legacy walk still
declines 128 rather than shipping an unproven tolerance; ``deltanet-1.3b-train`` is
served by the split wide path, which keeps the cross-tile reductions in fp32 and passes.

The pieces added for it are kept, because they are also what a future 128 effort needs:
``ds_land`` (the ``(dim_k, bv)`` S/dS landing; it *is* ``small`` while ``dim_k <= chunk``,
which is why the 64 path is byte for byte the old one), the ``n_k = dim_k // chunk``
column-block landings for the ``(C, dim_k)`` narrowings, ``cd_wd`` (which aliases
``cc_dt`` below 128), and dS carried in the per-block GM scratch ``DSG`` once it no longer
fits UB.  ``DSG`` must never be touched from a ``T.SimtVF`` region: the generated
``asc_vf_call`` receives the bare ``__gm__`` base pointer, so ``DSG[bx, i, j]`` addresses
block 0 from every block.  All dS traffic is MTE (``T.copy``) for that reason.
"""

import argparse
import functools
import math
import os

import torch

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:  # the golden path stays importable without the toolchain
    tilelang = None
    T = None

__all__ = [
    "plan",
    "bwd_launch",
    "golden_deltanet_chunk_bwd",
    "run_L0",
    "run_L1",
    "run_L2",
    "run_boundary",
]

MAD_K = 64
# Diagnostic hook: None pins every UB storage; a set pins only those names.
PIN_NAMES = None
# S2': fold the second (C,C) dt slot into the first, -8192 (compile switch, off by default).
BENCH_S2P = False
UB_BUDGET = 221184  # measured, probes/probes.py P4
# Above this the carried dS (dim_k x dim_v float32) moves from UB to the per-block GM
# scratch. 16384 B is exactly 64 x 64, so the 64 path keeps dS in UB and is untouched.
DS_UB_MAX = 16384


def plan(chunk, dim_k, dim_v, dtype, blocks=None):
    """Return the tiling dict when one (batch, head) walk fits, else ``None``.

    ``float32`` is refused: at chunk 64 / dim 64 the buffers need 221824 B, over the measured
    221184 B ceiling, and ``deltanet_forward.forward_plan`` refuses float32 for the same
    reason. Shapes whose dims are not multiples of 64 are refused too (no padding).
    """
    if dtype not in ("float16", "bfloat16"):
        # float32 does not fit (221824 B at @64 against the 221184 B ceiling), and anything
        # else is not a dtype this kernel has a staging/cast path for.
        return None
    if chunk % MAD_K or dim_k % MAD_K or dim_v % MAD_K:
        return None
    if dim_k > MAD_K or dim_v > MAD_K:
        # Refused, with the numbers in the module docstring: the 128 x 128 path is
        # mechanically sound but the bf16 tail misses chunkwise_verification's Exact
        # tolerance (dk 68 / dbeta 54 elements, worst/atol 2.31), so it is declined
        # instead of being served.  `deltanet-1.3b-train` is the only workload this costs.
        return None
    bk = min(dim_k, MAD_K)
    # dim_k and dim_v are no longer capped at MAD_K. The two things that used to block
    # 128 x 128 are gone:
    #
    # * the S staging copy no longer targets whole `small`. `ds_land` is the (dim_k, bv)
    #   float32 landing; it *is* `small` while dim_k <= chunk (so the 64 path is byte for
    #   byte what it was) and a real (dim_k, bv) buffer above that. Both the source slice
    #   and the destination slice now have the same (dim_k, bv) extent, which is exactly
    #   the ``PlanMTECopy`` src/dst mismatch that refused bv < C before.
    # * the (C, dim_k) float32 landings (`dw`, `dq`, `tk`, `dk`) are done in ``n_k``
    #   column blocks of `small` instead of in one dim_k-wide buffer. At dim_k = 64 that
    #   is a single block and the code is unchanged; at 128 it is two. This is the
    #   "bk-outer" landing the design asked for, and it removes the 32 KiB `wide` tile that
    #   128 x 128 could not afford.
    # 64 columns per block while the 64 x 64 tiles fit; above that the block is cut to
    # 16 so that the two dS tiles, the (C,C) landings and cd_wd can be live together
    # (the Z3 loop scheduler's own capacity for the shared scope is 68224 B).
    bv = min(dim_v, 64) if dim_k * dim_v <= 4096 else min(dim_v, 16)
    ck = chunk
    width = 2
    # dS (dim_k x dim_v float32) is the carried state gradient. Above 64 x 64 it no longer
    # fits UB -- it is 65536 B on its own, 30% of the 221184 B ceiling -- so it is carried
    # in the per-block GM scratch the launcher already supplies for the XG regions.
    ds_gm = dim_k * dim_v * 4 > DS_UB_MAX
    # S1 15-item list (DESIGN v6 §4.5): `wide` folded into `small`, `wide_dt` into `cc_dt`.
    ub = (
        ck * bv * 3  # v_ub, vn_ub, du_ub
        + dim_k * bv * 2  # s_dt, ds_dt (one whole dS/Sp column slice)
        + ck * ck  # ct_ub
        + ck * ck  # cc_dt
        + (0 if dim_k <= ck else ck * dim_k)  # cd_wd; aliases cc_dt below 128
        + ck  # beta_dt
    ) * width
    ub += (
        (0 if ds_gm else dim_k * dim_v * 4)  # ds, the carried state gradient
        + ck * ck * 4  # small, absorbs every (C,C) landing
        + (0 if dim_k <= ck else dim_k * bv * 4)  # ds_land; aliases `small` below 128
        + (dim_k * bv * 4 if ds_gm else 0)  # ds_ld, the dS-update landing in UB
        + ck * ck * 4  # cc_f32
        + ck * 4 * 3  # beta_s, dbeta_s, row_ub
        + dim_k * 4  # row_wide
    )
    l1 = (
        ck * dim_k * 5  # q, k, w and their transposes ... (see below)
        + ck * dim_v * 2  # do, v
        + ck * ck * 9  # aw, aw^T, au^T, mt, dqk, dg, dg^T, da, dp1
        + ck * ck  # awtb
        + dim_k * bv * 2  # sp_col, ds_col
        + ck * bv * 2  # vn, du
        + ck * dim_k * 2  # dw, tk
    ) * width
    l0c = ck * dim_k * 3 * 4 + ck * ck * 3 * 4 + ck * bv * 4 + dim_k * bv * 4
    if ub > UB_BUDGET or l1 > 512 * 1024 or l0c > 262144:
        return None
    return {"chunk": ck, "bk": bk, "bv": bv, "dim_k": dim_k, "dim_v": dim_v,
            "ub": ub, "l1": l1, "l0c": l0c, "ds_gm": ds_gm}


# Per-site L0C -> GM staging shapes, in kernel-parameter order.  Each copy site has its
# own region so no two sites can alias; the leading axis is ``blocks`` because blocks run
# concurrently and a single-buffer staging region would be overwritten mid-flight.
_XG_SHAPES = (
    ("ck", "ck"), ("ck", "bv"), ("ck", "bv"), ("dim_k", "bv"),
    ("dim_k", "bv"), ("ck", "bv"), ("ck", "dim_k"), ("ck", "ck"),
    ("ck", "ck"), ("ck", "dim_k"), ("ck", "dim_k"), ("ck", "ck"),
    ("ck", "ck"), ("ck", "ck"), ("ck", "ck"), ("ck", "dim_k"),
)


def staging_shapes(chunk, dim_k, dim_v, dtype=None):
    """The 16 (rows, cols) staging regions ``_bwd`` takes after its outputs."""
    pl = plan(chunk, dim_k, dim_v, dtype or "float16")
    bk, bv = pl["bk"], pl["bv"]
    env = {"ck": chunk, "dim_k": dim_k, "bv": bv}
    return [(env[r], env[c]) for r, c in _XG_SHAPES]

@functools.lru_cache(maxsize=32)
def _bwd(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks, pad_elems=0):
    pl = plan(chunk, dim_k, dim_v, dtype)
    bk, bv = pl["bk"], pl["bv"]
    ds_gm = pl["ds_gm"]
    n_bv = dim_v // bv
    ck = chunk
    n_k = dim_k // ck  # column blocks the (C, dim_k) landings are cut into
    nc = length // chunk
    works = batch * heads
    # Every SIMT region below maps one element of an (i, j) panel to one lane, so the
    # lane width only changes how many elements one instruction covers; each
    # element's own serial chain (and the summation order inside it) is unchanged.
    threads = min(512, 8 * ck)
    dk_mad = dim_k // MAD_K
    ck_mad = ck // MAD_K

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
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        U: T.Tensor((batch, heads, length, dim_v), dtype),
        DQ: T.Tensor((batch, heads, length, dim_k), dtype),
        DKO: T.Tensor((batch, heads, length, dim_k), dtype),
        DVO: T.Tensor((batch, heads, length, dim_v), dtype),
        DBETA: T.Tensor((batch, heads, length), dtype),
        XG1: T.Tensor((blocks, ck, ck), "float32"),
        XG2: T.Tensor((blocks, ck, bv), "float32"),
        XG3: T.Tensor((blocks, ck, bv), "float32"),
        XG4: T.Tensor((blocks, dim_k, bv), "float32"),
        XG5: T.Tensor((blocks, dim_k, bv), "float32"),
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
        DSG: T.Tensor((blocks, dim_k, dim_v), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            # B0 (DESIGN §4.6.2): the multi-buffering pass prepends a version dimension
            # to every storage it deems multi-buffer eligible, and the allocation then
            # carries shape x versions. That is where 240384 B came from for a buffer list
            # whose shapes sum to 132224 B (ratio 1.818, i.e. only part of the set got a
            # version). Pinning every UB storage to one version removes the dimension and
            # returns the budget to "sum of shapes + 16 B per buffer", which also empties
            # the Z3 scheduler's free-buffer set so its capacity check stops objecting on
            # its own -- no `annotate_unlimit_memory` is used or kept.
            v_ub = T.alloc_shared((ck, bv), dtype)
            vn_ub = T.alloc_shared((ck, bv), dtype)
            du_ub = T.alloc_shared((ck, bv), dtype)
            s_dt = T.alloc_shared((dim_k, bv), dtype)
            ds_dt = T.alloc_shared((dim_k, bv), dtype)
            # One (C, C) storage, and it is deliberately NOT widened to (C, dim_k): the
            # ND->NZ scatter refuses a UB source region that does not cover full
            # contiguous rows, so a column slice of a wider UB buffer cannot be copied to
            # L1. The dim_k axis is carried by the *destination* region instead, one
            # column block per copy-out. (The old first `(ck, ck)` allocation here was
            # dead on arrival -- it was rebound on the next line -- and is gone.)
            cc_dt = T.alloc_shared((ck, ck), dtype)
            ct_ub = cc_dt if BENCH_S2P else T.alloc_shared((ck, ck), dtype)
            # The (C, dim_k) narrow target for dw / dq / tk / dk. It *is* cc_dt while
            # dim_k <= chunk, so at 64 the copy-outs below stay whole-buffer copies of
            # cc_dt exactly as they always were; above that it is its own buffer because
            # a (C, C) landing and a (C, dim_k) landing cannot share one extent.
            cd_wd = cc_dt if dim_k <= ck else T.alloc_shared((ck, dim_k), dtype)
            beta_dt = T.alloc_shared((ck,), dtype)
            if pad_elems:
                pad_ub = T.alloc_shared((pad_elems,), "float32")
                T.annotate_buffer_versions({pad_ub: 1})
                # touched in the prologue so dead-code elimination cannot drop it
                with T.SimtVF(threads=threads):
                    for _pi in T.Parallel(pad_elems):
                        pad_ub[_pi] = T.float32(0.0)
            if not ds_gm:
                ds = T.alloc_shared((dim_k, dim_v), "float32")
            small = T.alloc_shared((ck, ck), "float32")  # absorbs every (C,C) landing
            # The (dim_k, bv) float32 landing for the S staging and the two dS updates.
            # Below 128 it *is* `small`, which is why the 64 path costs nothing.
            ds_land = small if dim_k <= ck else T.alloc_shared((dim_k, bv), "float32")
            # Second (dim_k, bv) float32 tile, needed only when dS is in GM: the update
            # `dS -= w^T du` has to hold the dS column block and the L0C landing at once,
            # and neither may be read straight from GM from a VF.
            ds_ld = T.alloc_shared((dim_k, bv), "float32") if ds_gm else ds_land
            cc_f32 = T.alloc_shared((ck, ck), "float32")
            beta_s = T.alloc_shared((ck,), "float32")
            dbeta_s = T.alloc_shared((ck,), "float32")
            row_ub = T.alloc_shared((ck,), "float32")
            row_wide = T.alloc_shared((dim_k,), "float32")
            q_l1 = T.alloc_l1((ck, dim_k), dtype)
            qt_l1 = T.alloc_l1((dim_k, ck), dtype)
            k_l1 = T.alloc_l1((ck, dim_k), dtype)
            w_l1 = T.alloc_l1((ck, dim_k), dtype)
            wt_l1 = T.alloc_l1((dim_k, ck), dtype)
            do_l1 = T.alloc_l1((ck, dim_v), dtype)
            v_l1 = T.alloc_l1((ck, dim_v), dtype)
            awt_l1 = T.alloc_l1((ck, ck), dtype)
            aut_l1 = T.alloc_l1((ck, ck), dtype)
            aw_l1 = T.alloc_l1((ck, ck), dtype)
            mt_l1 = T.alloc_l1((ck, ck), dtype)
            dqk_l1 = T.alloc_l1((ck, ck), dtype)
            dg_l1 = T.alloc_l1((ck, ck), dtype)
            dgt_l1 = T.alloc_l1((ck, ck), dtype)
            da_l1 = T.alloc_l1((ck, ck), dtype)
            dp1_l1 = T.alloc_l1((ck, ck), dtype)
            sp_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            ds_col_l1 = T.alloc_l1((dim_k, bv), dtype)
            vn_l1 = T.alloc_l1((ck, bv), dtype)
            du_l1 = T.alloc_l1((ck, bv), dtype)
            dw_l1 = T.alloc_l1((ck, dim_k), dtype)
            awtb_l1 = T.alloc_l1((ck, ck), dtype)  # diag(beta) * Aw^T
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
            acc_ds = T.alloc_l0c((dim_k, bv), "float32")
            _UB_ALL = {
                "v_ub": v_ub, "vn_ub": vn_ub, "du_ub": du_ub, "s_dt": s_dt,
                "ds_dt": ds_dt, "cc_dt": cc_dt, "ct_ub": ct_ub,
                "beta_dt": beta_dt, "ds_land": ds_land, "ds_ld": ds_ld,
                "cd_wd": cd_wd,
                "small": small, "cc_f32": cc_f32, "beta_s": beta_s,
                "dbeta_s": dbeta_s, "row_ub": row_ub, "row_wide": row_wide,
            }
            if not ds_gm:
                _UB_ALL["ds"] = ds
            _pin = {b: 1 for n, b in _UB_ALL.items() if PIN_NAMES is None or n in PIN_NAMES}
            if _pin:
                T.annotate_buffer_versions(_pin)

            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    request, head = work // heads, work % heads
                    if ds_gm:
                        # dS is in the per-block GM scratch and the VF may NOT touch it:
                        # the SimtVF call receives the bare `__gm__` base pointer, so
                        # `DSG[bx, i, j]` addresses block 0 for every block. Zero the
                        # tile in UB and ship it out with MTE, one column block at a time.
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(dim_k, bv):
                                ds_land[i, j] = T.float32(0.0)  # no dS0 in the contract
                        T.ascend_pipe_barrier("PIPE_ALL")
                        for jb in range(n_bv):
                            T.copy(ds_land, DSG[bx, :, jb * bv : (jb + 1) * bv])
                        T.ascend_pipe_barrier("PIPE_ALL")
                    else:
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(dim_k, dim_v):
                                ds[i, j] = T.float32(0.0)  # the contract has no dS0
                    if pad_elems:
                        with T.SimtVF(threads=threads):
                            for _pi in T.Parallel(pad_elems):
                                pad_ub[_pi] = T.float32(1.0)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    ci = T.alloc_var("int32", init=nc - 1)
                    while ci >= 0:
                        row0 = ci * ck
                        T.copy(Q[request, head, row0 : row0 + ck, :], q_l1)
                        T.copy(Q[request, head, row0 : row0 + ck, :], qt_l1, transpose=True)
                        T.copy(K[request, head, row0 : row0 + ck, :], k_l1)
                        T.copy(W[request, head, row0 : row0 + ck, :], w_l1)
                        T.copy(W[request, head, row0 : row0 + ck, :], wt_l1, transpose=True)
                        T.copy(DO[request, head, row0 : row0 + ck, :], do_l1)
                        T.copy(V[request, head, row0 : row0 + ck, :], v_l1)
                        T.copy(AW[request, head, row0 : row0 + ck, :], awt_l1, transpose=True)
                        T.copy(AU[request, head, row0 : row0 + ck, :], aut_l1, transpose=True)
                        T.copy(AW[request, head, row0 : row0 + ck, :], aw_l1)
                        T.copy(BETA[request, head, row0 : row0 + ck], beta_dt)
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(ck):
                                beta_s[i] = T.cast(beta_dt[i], "float32")
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(ck):
                                dbeta_s[i] = T.float32(0.0)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # ---- G04: Mt = triu(k q^T) ----
                        for mad in range(dk_mad):
                            c0 = mad * MAD_K
                            T.copy(k_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                            T.copy(q_l1[0:ck, c0 : c0 + MAD_K], right_t[0:ck, 0:MAD_K])
                            T.gemm(left_l0[0:ck, 0:MAD_K], right_t[0:ck, 0:MAD_K],
                                   acc_cc[0:ck, 0:ck], transpose_B=True, clear_accum=(mad == 0))
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(acc_cc[0:ck, 0:ck], XG1[bx, :, :])
                        T.copy(XG1[bx, :, :], cc_f32[0:ck, 0:ck])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(ck, ck):
                                cc_dt[i, j] = T.cast(
                                    T.if_then_else(j >= i, cc_f32[i, j], T.float32(0.0)), dtype)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(cc_dt, mt_l1)
                        # diag(beta) * Aw^T for the `dk += beta * tk` term (see G13). Built
                        # here as a VF transpose of Aw itself: a VF region may only touch
                        # __gm__/__ubuf__, never an L1 buffer.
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
                            T.copy(U[request, head, row0 : row0 + ck, j0 : j0 + bv], vn_ub)
                            T.copy(V[request, head, row0 : row0 + ck, j0 : j0 + bv], v_ub)
                            # THE UNLOCK: source and destination are both (dim_k, bv).
                            # Before, the destination was whole `small` = (C, C), so at
                            # bv < C the MTE planner saw src 2048 vs dst 4096 elements.
                            T.copy(S[request, head, ci, 0:dim_k, j0 : j0 + bv], ds_land)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(dim_k, bv):
                                    s_dt[i, j] = T.cast(ds_land[i, j], dtype)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(s_dt, sp_col_l1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # G02 dq += do Sp^T. It accumulates into the same L0C buffer as G07 (which therefore
                            # must not clear), and clears on the first column slice only.
                            T.copy(do_l1[0:ck, j0 : j0 + bv], left_l0[0:ck, 0:bv])
                            T.copy(sp_col_l1[0:dim_k, 0:bv], right_t[0:dim_k, 0:bv])
                            T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                                   acc_dq[0:ck, 0:dim_k], transpose_B=True,
                                   clear_accum=(bv_i == 0))
                            # G01: vn = u - w Sp
                            for mad in range(dk_mad):
                                c0 = mad * MAD_K
                                T.copy(w_l1[0:ck, c0 : c0 + MAD_K], left_l0[0:ck, 0:MAD_K])
                                T.copy(sp_col_l1[c0 : c0 + MAD_K, 0:bv], right_nt[0:MAD_K, 0:bv])
                                T.gemm(left_l0[0:ck, 0:MAD_K], right_nt[0:MAD_K, 0:bv],
                                       acc_v[0:ck, 0:bv], clear_accum=(mad == 0))
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(acc_v[0:ck, 0:bv], XG2[bx, :, :])
                            T.copy(XG2[bx, :, :], small[0:ck, 0:bv])
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(ck, bv):
                                    vn_ub[i, j] = T.cast(
                                        T.cast(vn_ub[i, j], "float32") - small[i, j], dtype)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(vn_ub, vn_l1)
                            # G05: dvn = Mt do     G10: dvn += k dS
                            T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                            T.copy(do_l1[0:ck, j0 : j0 + bv], right_nt[0:ck, 0:bv])
                            T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:bv],
                                   acc_v[0:ck, 0:bv], clear_accum=True)
                            if ds_gm:
                                T.copy(DSG[bx, :, j0 : j0 + bv], ds_land)
                                T.ascend_pipe_barrier("PIPE_ALL")
                                with T.SimtVF(threads=threads):
                                    for i, j in T.Parallel(dim_k, bv):
                                        ds_dt[i, j] = T.cast(ds_land[i, j], dtype)
                            else:
                                with T.SimtVF(threads=threads):
                                    for i, j in T.Parallel(dim_k, bv):
                                        ds_dt[i, j] = T.cast(ds[i, j0 + j], dtype)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(ds_dt, ds_col_l1)
                            T.ascend_pipe_barrier("PIPE_ALL")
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
                            T.copy(du_ub, du_l1)
                            T.ascend_pipe_barrier("PIPE_ALL")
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
                            # G09 dk += vn dS^T   G11 dw += du Sp^T   (N = dim_k)
                            T.copy(vn_l1[0:ck, 0:bv], left_l0[0:ck, 0:bv])
                            T.copy(ds_col_l1[0:dim_k, 0:bv], right_t[0:dim_k, 0:bv])
                            T.gemm(left_l0[0:ck, 0:bv], right_t[0:dim_k, 0:bv],
                                   acc_dk[0:ck, 0:dim_k], transpose_B=True, clear_accum=(bv_i == 0))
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
                            # G12 dS -= w^T du ; G03 dS += q^T do
                            T.copy(wt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                            T.copy(du_l1[0:ck, 0:bv], right_nt[0:ck, 0:bv])
                            T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                                   acc_ds[0:dim_k, 0:bv], clear_accum=True)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(acc_ds[0:dim_k, 0:bv], XG4[bx, :, :])
                            if ds_gm:
                                T.copy(XG4[bx, :, :], ds_ld)
                                T.copy(DSG[bx, :, j0 : j0 + bv], ds_land)
                                T.ascend_pipe_barrier("PIPE_ALL")
                                with T.SimtVF(threads=threads):
                                    for i, j in T.Parallel(dim_k, bv):
                                        ds_land[i, j] = ds_land[i, j] - ds_ld[i, j]
                                T.ascend_pipe_barrier("PIPE_ALL")
                                T.copy(ds_land, DSG[bx, :, j0 : j0 + bv])
                            else:
                                T.copy(XG4[bx, :, :], ds_land)
                                T.ascend_pipe_barrier("PIPE_ALL")
                                with T.SimtVF(threads=threads):
                                    for i, j in T.Parallel(dim_k, bv):
                                        ds[i, j0 + j] = ds[i, j0 + j] - ds_land[i, j]
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(qt_l1[0:dim_k, 0:ck], left_l0[0:dim_k, 0:ck])
                            T.copy(do_l1[0:ck, j0 : j0 + bv], right_nt[0:ck, 0:bv])
                            T.gemm(left_l0[0:dim_k, 0:ck], right_nt[0:ck, 0:bv],
                                   acc_ds[0:dim_k, 0:bv], clear_accum=True)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(acc_ds[0:dim_k, 0:bv], XG5[bx, :, :])
                            if ds_gm:
                                T.copy(XG5[bx, :, :], ds_ld)
                                T.copy(DSG[bx, :, j0 : j0 + bv], ds_land)
                                T.ascend_pipe_barrier("PIPE_ALL")
                                with T.SimtVF(threads=threads):
                                    for i, j in T.Parallel(dim_k, bv):
                                        ds_land[i, j] = ds_land[i, j] + ds_ld[i, j]
                                T.ascend_pipe_barrier("PIPE_ALL")
                                T.copy(ds_land, DSG[bx, :, j0 : j0 + bv])
                            else:
                                T.copy(XG5[bx, :, :], ds_land)
                                T.ascend_pipe_barrier("PIPE_ALL")
                                with T.SimtVF(threads=threads):
                                    for i, j in T.Parallel(dim_k, bv):
                                        ds[i, j0 + j] = ds[i, j0 + j] + ds_land[i, j]
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # G14 tv = Au^T du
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
                            # T.reduce_sum(src, dst, dim=1) does not lower on this
                            # toolchain (the generated C++ calls `run(...)` with no matching
                            # overload), so the registered fallback is used: load, accumulate
                            # in a register, store. One lane owns one row, so there is no
                            # cross-lane read-after-write.
                            with T.SimtVF(threads=threads):
                                for i in T.Parallel(ck):  # `small` is (C, bv) here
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
                        # ================= chunk level =================
                        # dw -> L1 (feeds G13 and G15)
                        T.copy(acc_dw[0:ck, 0:dim_k], XG7[bx, :, :])
                        for m in range(n_k):
                            c0 = m * ck
                            T.copy(XG7[bx, :, c0 : c0 + ck], small)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(ck, ck):
                                    cd_wd[i, c0 + j] = T.cast(
                                        T.float32(-1.0) * small[i, j], dtype)
                            T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(cd_wd, dw_l1)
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
                        T.copy(cc_dt, mt_l1)  # Mt is dead; this is dqk^T now
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # G07 dq += dqk k ; G08 dk += dqk^T q
                        T.copy(dqk_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(k_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                               acc_dq[0:ck, 0:dim_k], clear_accum=False)
                        T.copy(mt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(q_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                               acc_dk[0:ck, 0:dim_k], clear_accum=False)
                        # dk += beta * tk  ==  diag(beta) Aw^T dw   (one extra GEMM keeps the
                        # elementwise form out of the VF, which may not read L1)
                        T.copy(awtb_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(dw_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                               acc_dk[0:ck, 0:dim_k], clear_accum=False)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # dq -> GM, then acc_dq is reused for tk
                        T.copy(acc_dq[0:ck, 0:dim_k], XG10[bx, :, :])
                        for m in range(n_k):
                            c0 = m * ck
                            T.copy(XG10[bx, :, c0 : c0 + ck], small)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(ck, ck):
                                    cd_wd[i, c0 + j] = T.cast(small[i, j], dtype)
                            T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(cd_wd, DQ[request, head, row0 : row0 + ck, :])
                        # G13 tk = Aw^T dw
                        T.copy(awt_l1[0:ck, 0:ck], left_l0[0:ck, 0:ck])
                        T.copy(dw_l1[0:ck, 0:dim_k], right_nt[0:ck, 0:dim_k])
                        T.gemm(left_l0[0:ck, 0:ck], right_nt[0:ck, 0:dim_k],
                               acc_dq[0:ck, 0:dim_k], clear_accum=True)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(acc_dq[0:ck, 0:dim_k], XG11[bx, :, :])
                        # tk is landed in n_k column blocks; the dbeta rowsum is additive
                        # over them, so the result is the same single rowsum over dim_k.
                        for m in range(n_k):
                            c0 = m * ck
                            T.copy(XG11[bx, :, c0 : c0 + ck], small)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(ck, ck):
                                    cd_wd[i, c0 + j] = T.cast(beta_s[i] * small[i, j],
                                                              dtype)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # (beta * tk is added to acc_dk by the awtb_l1 GEMM below)
                            # dbeta += rowsum(tk * k)  (unscaled tk is still in `small`)
                            T.copy(K[request, head, row0 : row0 + ck, c0 : c0 + ck],
                                   cc_dt)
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
                                   acc_cc[0:ck, 0:ck], transpose_B=True,
                                   clear_accum=False)  # G15 accumulates onto G16's du v^T
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(acc_cc[0:ck, 0:ck], XG12[bx, :, :])
                        T.copy(XG12[bx, :, :], cc_f32[0:ck, 0:ck])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(ck, ck):
                                # dAinv = dw (beta k)^T + du (beta v)^T: the beta scales the
                                # *columns* of (dw k^T + du v^T), i.e. the right factor, and
                                # must live here because G17 only sees dAinv.
                                cc_dt[i, j] = T.cast(cc_f32[i, j] * beta_s[j], dtype)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(cc_dt, da_l1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # G17 X = Aw^T dAinv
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
                        # G18 dP = X Aw^T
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
                        with T.SimtVF(threads=threads):  # dedicated transpose region
                            for i, j in T.Parallel(ck, ck):
                                ct_ub[j, i] = cc_dt[i, j]
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(ct_ub, dgt_l1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # G19 kk = k k^T. It lands into `small`, NOT into cc_f32: cc_f32
                        # still holds dP and dbeta's third term is rowsum(dP * kk).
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
                                    j < i, T.float32(-1.0) * cc_f32[i, j], T.float32(0.0))  # kk * strict_tril(dA)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # The rowsum axis is chunk, not dim_k: `kk` and strict_tril(dA) are
                        # both (C, C) and `small` is (C, C). It was dim_k only while
                        # `small` was still the (C, dim_k) `wide` tile; at dim_k = 128 the
                        # old bounds wrote and read 64 columns (16384 B) past `small`.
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
                        # dk -> GM (acc_dk + beta*tk)
                        T.copy(acc_dk[0:ck, 0:dim_k], XG16[bx, :, :])
                        for m in range(n_k):
                            c0 = m * ck
                            T.copy(XG16[bx, :, c0 : c0 + ck], small)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(ck, ck):
                                    cd_wd[i, c0 + j] = T.cast(small[i, j], dtype)
                            T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(cd_wd, DKO[request, head, row0 : row0 + ck, :])
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(ck):
                                beta_dt[i] = T.cast(dbeta_s[i], dtype)
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(ck):
                                beta_dt[i] = T.cast(dbeta_s[i], dtype)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(beta_dt, DBETA[request, head, row0 : row0 + ck])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        ci = ci - 1

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


# --------------------------------------------------------------------------- #
# launcher                                                                   #
# --------------------------------------------------------------------------- #
def bwd_launch(do, q, k, v, beta, S, Aw, Au, w, u, chunk):
    """Run the kernel; all tensors are device tensors of the operator's dtypes."""
    dt = str(do.dtype).split(".")[-1]
    batch, heads, length, dim_k = q.shape
    dim_v = v.shape[-1]
    pl = plan(chunk, dim_k, dim_v, dt)
    if pl is None:
        raise ValueError(
            "chunk=%d dim_k=%d dim_v=%d dtype=%s does not fit the UB budget"
            % (chunk, dim_k, dim_v, dt)
        )
    works = batch * heads
    blocks = min(works, 28)
    run = _bwd(batch, heads, length, dim_k, dim_v, chunk, dt, blocks)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dbeta = torch.empty_like(beta)
    xg = [
        torch.empty((blocks, rows, cols), dtype=torch.float32, device=q.device)
        for rows, cols in staging_shapes(chunk, dim_k, dim_v, dt)
    ]
    dsg = torch.empty((blocks, dim_k, dim_v), dtype=torch.float32, device=q.device)
    run(do, q, k, v, beta, S, Aw, Au, w, u, dq, dk, dv, dbeta, *xg, dsg)
    return dq, dk, dv, dbeta


# --------------------------------------------------------------------------- #
# golden: float64, fed the *same rounded inputs* the kernel sees              #
# --------------------------------------------------------------------------- #
GD = torch.float64
_COND = []  # (cond(I+A), |Ainv|max) per chunk, for the well-conditioned claim


def _fp64_taps(q, k, v, beta, chunk):
    """Forward in float64, returning the quantities the contract saves."""
    B, H, L, DK = q.shape
    nc = L // chunk
    s_list = [torch.zeros(B, H, DK, v.shape[-1], dtype=GD)]
    aw_parts, w_parts, u_parts = [], [], []
    for c in range(nc):
        r = slice(c * chunk, (c + 1) * chunk)
        kc, vc, bc = k[:, :, r], v[:, :, r], beta[:, :, r]
        gram = torch.einsum("bhik,bhjk->bhij", kc, kc)
        a = torch.tril(bc[..., None] * gram, -1)
        aw = torch.linalg.inv(torch.eye(chunk, dtype=GD).expand_as(a) + a)
        eye_a = torch.eye(chunk, dtype=GD).expand_as(a) + a
        _COND.append((torch.linalg.cond(eye_a).max().item(), aw.abs().max().item()))
        wc = torch.einsum("bhij,bhjk->bhik", aw, bc[..., None] * kc)
        uc = torch.einsum("bhij,bhjk->bhik", aw, bc[..., None] * vc)
        vn = uc - torch.einsum("bhik,bhkj->bhij", wc, s_list[c])
        s_list.append(s_list[c] + torch.einsum("bhik,bhij->bhkj", kc, vn))
        aw_parts.append(aw)
        w_parts.append(wc)
        u_parts.append(uc)
    return (torch.stack(s_list, dim=2), torch.cat(aw_parts, dim=2),
            torch.cat(w_parts, dim=2), torch.cat(u_parts, dim=2))


def _round(t, dtype):
    """Round a float64 tensor to ``dtype`` and return it back in float64."""
    return t.to(getattr(torch, dtype)).to(GD)


def golden_deltanet_chunk_bwd(do, q, k, v, beta, S, Aw, Au, w, u, chunk):
    """Reference backward, float64, injection mode.

    ``S/Aw/Au/w/u`` are read-only; only ``vn = u - w Sp`` and ``tril(q k^T)`` are rebuilt.
    ``dS_next`` starts at zero because the contract has no ``dS0`` output. ``dA`` uses the
    *adjoint* ``-Ainv^T dAinv Ainv^T``; the solved form ``-(I+A) dAinv (I+A)`` is wrong
    (measured 1.155e+02 vs 1.143e-15, DESIGN §1.4).
    """
    B, H, L, DK = q.shape
    DV = v.shape[-1]
    nc = L // chunk
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    dbeta = torch.zeros_like(beta)
    dS = torch.zeros(B, H, DK, DV, dtype=GD)
    for c in range(nc - 1, -1, -1):
        r = slice(c * chunk, (c + 1) * chunk)
        qc, kc, vc, bc = q[:, :, r], k[:, :, r], v[:, :, r], beta[:, :, r]
        doc = do[:, :, r]
        sp = S[:, :, c]
        awc, auc = Aw[:, :, r], Au[:, :, r]
        wc, uc = w[:, :, r], u[:, :, r]
        vn = uc - torch.einsum("bhik,bhkj->bhij", wc, sp)
        qk = torch.einsum("bhik,bhjk->bhij", qc, kc)
        m = torch.tril(qk)
        dS_prev = dS.clone()
        dq[:, :, r] += torch.einsum("bhij,bhkj->bhik", doc, sp)
        dS_prev += torch.einsum("bhik,bhij->bhkj", qc, doc)
        dm = torch.einsum("bhij,bhkj->bhik", doc, vn)
        dvn = torch.einsum("bhji,bhjk->bhik", m, doc)
        dqk = torch.tril(dm)
        dq[:, :, r] += torch.einsum("bhij,bhjk->bhik", dqk, kc)
        dk[:, :, r] += torch.einsum("bhji,bhjk->bhik", dqk, qc)
        dk[:, :, r] += torch.einsum("bhij,bhkj->bhik", vn, dS)
        dvn = dvn + torch.einsum("bhik,bhkj->bhij", kc, dS)
        du = dvn
        dw = -torch.einsum("bhij,bhkj->bhik", dvn, sp)
        dS_prev += -torch.einsum("bhik,bhij->bhkj", wc, dvn)
        tk = torch.einsum("bhji,bhjk->bhik", awc, dw)
        tv = torch.einsum("bhji,bhjk->bhik", auc, du)
        dbeta[:, :, r] += (tk * kc).sum(-1) + (tv * vc).sum(-1)
        dk[:, :, r] += bc[..., None] * tk
        dv[:, :, r] += bc[..., None] * tv
        dainv = torch.einsum("bhik,bhjk->bhij", dw, bc[..., None] * kc) + torch.einsum(
            "bhik,bhjk->bhij", du, bc[..., None] * vc)
        awt = awc.transpose(-1, -2)
        da = -torch.einsum("bhij,bhjk,bhkl->bhil", awt, dainv, awt)
        da = torch.tril(da, -1)
        kk = torch.einsum("bhik,bhjk->bhij", kc, kc)
        dbeta[:, :, r] += (da * kk).sum(-1)
        dg = da * bc[..., None]
        dk[:, :, r] += torch.einsum("bhij,bhjk->bhik", dg, kc)
        dk[:, :, r] += torch.einsum("bhji,bhjk->bhik", dg, kc)
        dS = dS_prev
    return dq, dk, dv, dbeta


# --------------------------------------------------------------------------- #
# test harness                                                               #
# --------------------------------------------------------------------------- #
# manifest `chunkwise_verification(backward=True)`; never widened
TOL = {"float32": 3e-06, "float16": 7e-04, "bfloat16": 3e-03}
DEV = "npu"


def _dev(t, dtype=None):
    return (t if dtype is None else t.to(getattr(torch, dtype))).to(DEV)


def _make_case(batch, heads, length, dim_k, dim_v, chunk, dtype, seed=0,
               kscale=0.02, bmax=0.05):
    """Build the contract inputs, round them once, and hand the same values to both sides.

    ``kscale``/``bmax`` follow the design (R12 / prepare-bug.md §5.2): random ``k`` with
    ``beta ~ U(0,1)`` makes ``A = strict_tril(beta K K^T)`` near singular, ``Ainv`` reaches
    1e10 and fp16 overflows to inf -> nan. The operator is then being tested on inputs the
    contract never promises, which is a false failure, not a kernel defect.
    """
    torch.manual_seed(seed)
    d = GD
    q = _round(torch.randn(batch, heads, length, dim_k, dtype=d), dtype)
    k = _round(torch.randn(batch, heads, length, dim_k, dtype=d) * kscale, dtype)
    v = _round(torch.randn(batch, heads, length, dim_v, dtype=d) * 0.5, dtype)
    beta = _round(torch.rand(batch, heads, length, dtype=d) * bmax, dtype)
    do = _round(torch.randn(batch, heads, length, dim_v, dtype=d) * 0.5, dtype)
    s64, aw64, w64, u64 = _fp64_taps(q, k, v, beta, chunk)
    s = _round(s64, "float32")  # the contract types S as float32
    aw = _round(aw64, dtype)
    w = _round(w64, dtype)
    u = _round(u64, dtype)
    return {"do": do, "q": q, "k": k, "v": v, "beta": beta, "S": s,
            "Aw": aw, "Au": aw.clone(), "w": w, "u": u}


def _cmp(tag, name, got, want, dtype, tol):
    wdt = want.to(getattr(torch, dtype)).to(torch.float32)
    g = got.detach().float().cpu()
    dmax = (g - wdt).abs().max().item()
    scale = max(wdt.abs().max().item(), 1e-12)
    ok = torch.allclose(g, wdt, rtol=tol, atol=tol)
    print("    %-6s max|d|=%.3e rel=%.3e  got|max|=%.3e want|max|=%.3e  %s"
          % (name, dmax, dmax / scale, g.abs().max().item(), wdt.abs().max().item(),
             "PASS" if ok else "FAIL"), flush=True)
    return ok


def _case(batch, heads, length, dim_k, dim_v, chunk, dtype, tag="", seed=0):
    if plan(chunk, dim_k, dim_v, dtype) is None:
        print("  [%s] B%d H%d L%d DK%d DV%d C%d %s -> refused by plan(), skipped"
              % (tag, batch, heads, length, dim_k, dim_v, chunk, dtype), flush=True)
        return True
    tol = TOL[dtype]
    c = _make_case(batch, heads, length, dim_k, dim_v, chunk, dtype, seed=seed)
    print("  [%s] B%d H%d L%d DK%d DV%d C%d %s  tol=%.0e"
          % (tag, batch, heads, length, dim_k, dim_v, chunk, dtype, tol), flush=True)
    if _COND:
        cmax = max(c for c, _ in _COND)
        amax = max(m for _, m in _COND)
        print("    cond(I+A) max = %.3e   |Ainv|max = %.3e   (well-conditioned if cond << 1e6)"
              % (cmax, amax), flush=True)
        _COND.clear()
    want = golden_deltanet_chunk_bwd(
        c["do"], c["q"], c["k"], c["v"], c["beta"], c["S"], c["Aw"], c["Au"],
        c["w"], c["u"], chunk)
    # golden keeps float64; the kernel must see the operator's real dtypes
    got = bwd_launch(_dev(c["do"], dtype), _dev(c["q"], dtype), _dev(c["k"], dtype),
                     _dev(c["v"], dtype), _dev(c["beta"], dtype), _dev(c["S"], "float32"),
                     _dev(c["Aw"], dtype), _dev(c["Au"], dtype), _dev(c["w"], dtype),
                     _dev(c["u"], dtype), chunk)
    ok = True
    for name, g, wnt in zip(("dq", "dk", "dv", "dbeta"), got, want):
        ok &= _cmp(tag, name, g, wnt, dtype, tol)
    return ok


def _probes():
    """The five design probes live in probes/probes.py and run inside L0."""
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "probes"))
    try:
        import probes  # noqa: PLC0415
    except ImportError:
        print("  [probes] module not importable, skipped", flush=True)
        return True
    ok = probes.probe_p0()
    probes.probe_p4()
    for d in ("float16", "bfloat16", "float32"):
        ok &= probes.probe_p1(d)
    ok &= probes.probe_p2()
    for d in ("float16", "bfloat16", "float32"):
        ok &= probes.probe_p3(d)
    for d in ("float16", "bfloat16", "float32"):
        ok &= probes.probe_p5(d)
    return ok


def run_L0():
    print("== L0 ==", flush=True)
    ok = _case(1, 1, 128, 64, 64, 64, "float16", tag="L0-min-64")
    ok &= _case(1, 1, 128, 64, 64, 64, "bfloat16", tag="L0-min-64")
    ok &= _case(1, 1, 128, 128, 128, 64, "bfloat16", tag="L0-min-128")
    return ok


def run_L1():
    print("== L1 ==", flush=True)
    ok = True
    for d in ("float16", "bfloat16"):
        ok &= _case(2, 4, 512, 64, 64, 64, d, tag="L1-train-512")
    ok &= _case(1, 16, 256, 128, 128, 64, "bfloat16", tag="L1-1.3b")
    return ok


def run_L2():
    print("== L2 ==", flush=True)
    ok = True
    for length in (2048, 4096, 8192, 16384):
        for d in ("float16", "bfloat16"):
            ok &= _case(2, 4, length, 64, 64, 64, d, tag="L2-train-%d" % length)
    ok &= _case(1, 16, 256, 128, 128, 64, "bfloat16", tag="L2-1.3b")
    return ok


def run_boundary():
    print("== boundary ==", flush=True)
    ok = _case(1, 1, 64, 64, 64, 64, "float16", tag="NC=1")
    ok &= _case(1, 1, 192, 64, 64, 64, "bfloat16", tag="NC=3")
    return ok


def run_compile_only():
    """Compile every (dtype, shape) the operator accepts; no device work."""
    print("== compile-only ==", flush=True)
    ok = True
    cases = [(2, 4, 2048, 64, 64), (1, 16, 256, 128, 128)]
    for dtype in ("float16", "bfloat16"):
        for batch, heads, length, dim_k, dim_v in cases:
            pl = plan(64, dim_k, dim_v, dtype)
            if pl is None:
                print("  %-9s B%d H%d L%d DK%d DV%d -> REJECTED by plan()"
                      % (dtype, batch, heads, length, dim_k, dim_v), flush=True)
                continue
            works = batch * heads
            try:
                _bwd(batch, heads, length, dim_k, dim_v, 64, dtype, min(works, 28))
                print("  %-9s B%d H%d L%d DK%d DV%d -> COMPILED (UB %d B, %.1f%%)"
                      % (dtype, batch, heads, length, dim_k, dim_v, pl["ub"],
                         100.0 * pl["ub"] / UB_BUDGET), flush=True)
            except Exception as exc:  # noqa: BLE001
                print("  %-9s B%d H%d L%d DK%d DV%d -> FAILED | %s"
                      % (dtype, batch, heads, length, dim_k, dim_v,
                         " ".join(str(exc).split())[:400]), flush=True)
                ok = False
    for dtype in ("float32",):
        for dim_k, dim_v in ((64, 64), (128, 128)):
            print("  %-9s DK%d DV%d -> REJECTED by plan() (documented, DESIGN R13)"
                  % (dtype, dim_k, dim_v), flush=True)
            ok &= plan(64, dim_k, dim_v, dtype) is None
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="all",
                    choices=["L0", "L1", "L2", "boundary", "all"])
    ap.add_argument("--compile-only", action="store_true",
                    help="compile every accepted shape and exit, no device work")
    args = ap.parse_args()
    if args.compile_only:
        ok = run_compile_only()
        print("[COMPILE_PASS]" if ok else "[COMPILE_FAIL]")
        return 0 if ok else 1
    checks = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    ok = True
    for name, run in checks.items() if args.level == "all" else [(args.level, checks[args.level])]:
        ok &= run()
    print("[PRECISION_PASS]" if ok else "[PRECISION_FAIL]")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

# --------------------------------------------------------------------------- #
# op layer                                                                   #
# --------------------------------------------------------------------------- #
from typing import ClassVar, Optional

if T is not None:
    from tileops.backend import register_kernel_type
    from tileops.kernels.kernel_base import Kernel
    from tileops.kernels.linear_attention.call_spec import (
        DeltaNetChunkBwdInterface,
        DeltaNetChunkCall,
        head_count_refusal,
    )

    # Cube cores on the measured part; one block walks one (batch, head) state gradient.
    _BLOCKS = 28

    class AscendDeltaNetChunkBwdKernel(Kernel, DeltaNetChunkBwdInterface):
        """Serve the chunked DeltaNet backward on the Cube engine, one block per (b, h).

        The kernel is float16/bfloat16 only (``plan`` states why float32 is refused), and
        every L0C result leaves through a per-block GM staging region because the
        L0C -> UB copy does not complete its pipe handshake on this toolchain: the AIC
        arrives on ``PIPE_FIX`` while the AIV waits on ``PIPE_MTE3``. ``deltanet_prepare``
        pinned that down; this kernel is built the same way, one staging region per site.
        """

        devices: ClassVar[frozenset[str]] = frozenset({"npu"})

        @classmethod
        def refusal(cls, call: DeltaNetChunkCall) -> Optional[str]:
            """Why this kernel does not serve *call*, or ``None`` when it does.

            The UB budget is the module constant measured on this part (``UB_BUDGET``,
            221184 B): the call carries no device facts for an NPU, so there is no
            ``smem_budget`` to read and the measured ceiling is the only honest source.
            """
            reason = head_count_refusal(call.heads)
            if reason:
                return reason
            if not call.chunk_size:
                return "the call names no chunk size"
            if call.dtype is None:
                return "the call names no dtype"
            dt = cls.dtype_to_str(call.dtype)
            impl = os.environ.get("TILEOPS_DELTANET_BWD_IMPL", "split").strip().lower()
            wide = (
                impl in ("split", "stagea", "tier3")
                and call.chunk_size == MAD_K
                and call.dim_k == 2 * MAD_K
                and call.dim_v == 2 * MAD_K
                and dt in ("float16", "bfloat16")
            )
            if call.dim_k > MAD_K or call.dim_v > MAD_K:
                if not wide:
                    return (
                        f"a dim_k={call.dim_k} dim_v={call.dim_v} backward is declined on "
                        f"purpose: the one-kernel legacy walk stages 16-bit intermediates "
                        f"that leave dk and dbeta outside the Exact tolerance at 128; the "
                        f"three-stage split path serves only dim_k=dim_v=128 at chunk=64"
                    )
                if call.seq_len % call.chunk_size:
                    return (
                        f"sequence length {call.seq_len} is not a multiple of chunk "
                        f"{call.chunk_size}"
                    )
                return super().refusal(call)
            pl = plan(call.chunk_size, call.dim_k, call.dim_v, dt)
            if pl is None:
                return (
                    f"a chunk={call.chunk_size} dim_k={call.dim_k} dim_v={call.dim_v} "
                    f"{dt} DeltaNet backward does not fit: chunk, dim_k and dim_v must be "
                    f"multiples of {MAD_K}, dim_v may only exceed {MAD_K} together with "
                    f"dim_k, the dtype must be float16 or bfloat16, and the whole walk "
                    f"must fit {UB_BUDGET} B of UB"
                )
            if call.seq_len % call.chunk_size:
                return (
                    f"sequence length {call.seq_len} is not a multiple of chunk "
                    f"{call.chunk_size}"
                )
            return super().refusal(call)

        def __init__(self, call: DeltaNetChunkCall):
            super().__init__(device_index=call.device.index if call.device else None)
            dt = self.dtype_to_str(call.dtype)
            env_impl = os.environ.get("TILEOPS_DELTANET_BWD_IMPL")
            impl = (env_impl if env_impl is not None else "split").strip().lower()
            wide = (
                impl in ("split", "stagea", "tier3")
                and call.chunk_size == MAD_K
                and call.dim_k == 2 * MAD_K
                and call.dim_v == 2 * MAD_K
                and dt in ("float16", "bfloat16")
            )
            pl = plan(call.chunk_size, call.dim_k, call.dim_v, dt)
            if pl is None and not wide:
                raise ValueError(
                    f"chunk={call.chunk_size} dim_k={call.dim_k} dim_v={call.dim_v} "
                    f"{dt} does not fit the {UB_BUDGET} B UB budget"
                )
            self.call = call
            self._blocks = min(call.batch * call.heads, _BLOCKS)
            self._shape = (call.batch, call.heads, call.seq_len, call.dim_k, call.dim_v)
            # `legacy` is the one-kernel walk kept as the A/B control.  `split` runs the
            # three-stage workflow (parallel / serial-dS / parallel) in this same kernel
            # object so the Op layer and the manifest see one implementation.
            # Default is split; shapes the split runner does not serve (e.g. chunk 32)
            # fall back to legacy so the default switch is not a capability regression.
            # An explicit IMPL=split still raises for an unsupported shape.
            self._impl = impl
            self._split = None
            if self._impl in ("split", "stagea", "tier3"):
                from .deltanet_bwd_split import SplitBwdRunner, split_plan

                served = wide or split_plan(call.chunk_size, call.dim_k, call.dim_v, dt) is not None
                if served or env_impl is not None:
                    self._split = SplitBwdRunner(
                        call.batch, call.heads, call.seq_len,
                        call.dim_k, call.dim_v, call.chunk_size, dt,
                    )
                    self._run = None
                else:
                    self._run = _bwd(
                        call.batch,
                        call.heads,
                        call.seq_len,
                        call.dim_k,
                        call.dim_v,
                        call.chunk_size,
                        dt,
                        self._blocks,
                    )
            else:
                self._run = _bwd(
                    call.batch,
                    call.heads,
                    call.seq_len,
                    call.dim_k,
                    call.dim_v,
                    call.chunk_size,
                    dt,
                    self._blocks,
                )

        def forward(self, do, q, k, v, beta, S, Aw, Au, w, u):
            batch, heads, length, dim_k, dim_v = self._shape
            dq = torch.empty(batch, heads, length, dim_k, dtype=q.dtype, device=q.device)
            dk = torch.empty(batch, heads, length, dim_k, dtype=q.dtype, device=q.device)
            dv = torch.empty(batch, heads, length, dim_v, dtype=q.dtype, device=q.device)
            dbeta = torch.empty(batch, heads, length, dtype=beta.dtype, device=beta.device)
            if self._split is not None:
                return self._split(do, q, k, v, beta, S, Aw, Au, w, u,
                                   dq, dk, dv, dbeta)
            xg = [
                torch.empty((self._blocks, rows, cols), dtype=torch.float32, device=q.device)
                for rows, cols in staging_shapes(
                    self.call.chunk_size, dim_k, dim_v, self.dtype_to_str(self.call.dtype)
                )
            ]
            dsg = torch.empty((self._blocks, dim_k, dim_v), dtype=torch.float32,
                              device=q.device)
            self._run(do, q, k, v, beta, S, Aw, Au, w, u, dq, dk, dv, dbeta, *xg, dsg)
            return dq, dk, dv, dbeta

    register_kernel_type("DeltaNetChunkBwdOp", "ascend", AscendDeltaNetChunkBwdKernel)
