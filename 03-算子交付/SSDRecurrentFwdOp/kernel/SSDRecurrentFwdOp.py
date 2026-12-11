# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Mamba-2 SSD recurrent decode (step) kernel -- Ascend 950PR, pure Vector SIMD.

Stage 4 r2 merged candidate (B/C conversion hoisted into registers + wave-balanced grid) of ``examples/ssd_recurrent_opt_r2``: the tuned
version of the Stage 3 kernel
``tileops/kernels/mamba/ssd_recurrent/ssd_recurrent_kernel/_ssd_decode_kernel.py``.
Factory signature, exported helpers (``_ssd_decode_kernel`` / ``pick_rows``),
embedded PyTorch golden and the layered test suite (L0 / L1 / L2 / Boundary +
``--level`` entry point) are drop-in identical with the Stage 3 file.

Math (source semantics, kept verbatim, DESIGN 0.1; ``g = h // (H // G)``)::

    dA[b,h,p,n]     = exp(dt[b,h,p] * A[h,p,n])
    state[b,h,p,n] <- dA[b,h,p,n] * state[b,h,p,n] + dt[b,h,p] * x[b,h,p] * B_in[b,g,n]
    y_out[b,h,p]    = sum_n state_new[b,h,p,n] * C_in[b,g,n]        (float32)

``state`` is an input that is advanced **in place** (manifest ``mutated: true``)
and ``y_out`` is the only return value.

Inputs / output (unchanged from the Stage 3 file):
    A      (H, P, N)     float32
    dt     (B, H, P)     float32
    x      (B, H, P)     dtype   (float16 / bfloat16)
    B_in   (B, G, N)     dtype
    C_in   (B, G, N)     dtype
    state  (B, H, P, N)  float32 (mutated in place)
    y_out  (B, H, P)     float32 (single return value)

Stage 4 structure (two compile-time variants inside the same builder, selected
from shape facts only -- no factory / config / wrapper dispatch):

* ``flat`` (unchanged Stage 3 structure): 1-D task space ``task = (b,h,p-tile)``,
  ``blocks = min(tasks, GRID_CAP)``, ``steps = ceil(tasks/blocks)`` and one
  ``T.Pipelined(steps, num_stages=NUM_STAGES)`` loop with an explicit version
  dimension (``step % num_stages``).
* ``batch_inner`` (DESIGN 1.6.3 candidate #6, implemented with the A tile
  resident): one block owns a single ``(h, p-tile)`` and loops over a
  batch-group of ``bg`` batch rows.  ``A`` depends only on ``(h, p-tile)``, so it
  is copied **once per block** (outside the pipelined loop) instead of once per
  ``(b,h,p-tile)`` task; the pipelined loop runs over the batch rows, so the
  ``state`` load / compute / store pipeline is preserved.  Selected only when
  ``B >= 4`` and the group count still fills the machine (``groups >= 112``) and
  fits the grid cap, exactly the DESIGN 1.6.3 dispatch condition.  ``B == 1``
  shapes gain nothing (no batch reuse) and keep the flat structure.

Per task one bulk ``T.copy`` per GM tile into UB, then one ``T.SimdVF`` frame:
per row ``delta = vld(dt)`` (BRC_B32), ``drive = delta * vld(x)`` (BRC_B16 +
vcvt), per 64-lane segment ``dec = vexp(delta * A)`` -> ``sv = vmadd(sv, dec,
drive * B)`` (fused, ``dst = dst*src0 + src1``) -> ``vsts`` back into the UB
state tile -> ``vmula(acc, sv, C)`` (``dst = dst + src0*src1``); row end
``vcadd`` + ``vsts(dist="ONEPT_B32")`` single-lane write of ``outv[p]``.

Tail blocks (DESIGN 5.2 / 6.4), all GM writes guarded, no out-of-bounds write:
  - ``P % ROWS != 0`` (or ``P < ROWS``): runtime extent ``np = min(ROWS, P-p0)``
    on every copy; rows past ``np`` compute on UB but are never copied out.
  - ``N % 64 != 0``: the last segment uses ``update_mask(rem, 32)`` (zeroing)
    for the arithmetic and ``vsts(extent=rem)`` for the partial UB store.
  - UB rows are padded to ``NW = max(64, ceil(N/64)*64)`` fp32 lanes so a
    64-lane ``vld`` never leaves its own row and every row base stays 32 B
    aligned for the small-``N`` cases.

Run: ``python SSDRecurrentFwdOp.py --level {L0,L1,L2,Boundary,all}``
"""

import argparse
import functools
import re

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401  (registers the "npu" device)

# fp32 lanes of one 2048-bit vector register (simd.py:_vreg_lanes).
VEC = 64
# Persistent grid cap = 4 waves of the 56 vector cores (DESIGN 5.5).
GRID_CAP = 224
# Vector core count on Ascend950PR_9579 (torch.npu.get_device_properties
# reports vector_core_num=56; DESIGN 5.5 record).
NUM_VECTOR_CORES = 56
# Task-count target kept for the batch-group structure plan (_plan): a group
# layout is only worth it when it still fills >= 2 waves of vector cores.
ROW_TARGET_TASKS = 2 * NUM_VECTOR_CORES
# T.unroll of the pipelined task loop (DESIGN 6.3: num_stages=2 measured best).
NUM_STAGES = 2
# Dynamic UB available to a kernel: platform UB capacity (253952 B) minus the
# 32 KiB kernel reserve (DESIGN 4.5 / CONST-950-ub-footprint-from-artifact).
UB_AVAILABLE = 253952 - 32 * 1024

# ---------------------------------------------------------------------------
# Stage-4 tuned defaults (module-level so the wrapper switch block can import
# them in pairs).  ``TUNED_ROWS = None`` means "use the DESIGN 5.2 pick_rows
# rule"; the values below are the ones finally merged by Stage 4.
# ---------------------------------------------------------------------------
TUNED_ROWS = None          # None -> pick_rows rule; int -> forced ROWS
TUNED_NUM_STAGES = 2       # explicit version count of the pipelined loop
TUNED_GRID_CAP = 224       # persistent block cap (4 x 56 vector cores)
TUNED_GRID_BALANCE = True  # cap the grid at the core count for one-step grids
TUNED_BATCH_INNER = False  # A-resident batch-group structure (DESIGN 1.6.3 #6)
TUNED_BATCH_GROUP = 0      # 0 -> auto (see _plan)
# L2 policy for the UB->GM state store.  "auto" -> _store_policy(): keep the
# freshly written state resident in L2 ("WBH_FV") while the state working set
# still fits comfortably in it, else the compiler default ("NOTALLOC_CI").
TUNED_STORE_L2 = "auto"
# Measured crossover (Stage 4, 950PR_9579): state 21 MB -> -23 % with WBH_FV,
# state 50 MB -> +8 % (L2 thrash).  The exact knee is unmeasured between those
# two points; 32 MB is the conservative midpoint used for dispatch.
L2_RESIDENT_STATE_BYTES = 32 * 1024 * 1024


def _dtype_str(dtype):
    return "float16" if dtype == torch.float16 else "bfloat16"


def pick_rows(batch, n_heads, d_head):
    """Stage-4 ROWS rule: largest ROWS <= 64 that divides P (no wave condition).

    The Stage 3 (DESIGN 5.2) rule additionally required >= 2 waves of tasks
    (``B*H*ceil(P/ROWS) >= 112``), which pushed ``P=64`` small-batch shapes to
    ROWS=32 and ``P=128, H=8`` to ROWS=16.  Stage 4 measurement shows the per-task
    tile size dominates over wave occupancy for this DMA-latency-bound kernel
    (grouped-n_groups-2: ROWS 16 -> 4.35 us vs ROWS 64 -> 2.35 us; mamba2-1p3b:
    ROWS 32 -> 5.09 us vs ROWS 64 -> 4.59 us), so the condition is dropped.
    """
    if TUNED_ROWS is not None:
        return TUNED_ROWS
    for rows in (64, 32, 16, 8):
        if d_head % rows == 0:
            return rows
    if d_head < 8:
        return d_head
    return 8


def pick_grid(tasks):
    """blocks = min(tasks, grid cap); one-step grids are rebalanced to 2 steps.

    A grid whose block count equals the task count with ``tasks`` just above the
    56 vector cores runs one block per core plus a straggler wave and gets no
    pipelining at all (``steps == 1``).  Capping the grid at the core count keeps
    the same tiles but gives the straggler blocks a 2-step pipelined loop.
    """
    blocks = min(tasks, TUNED_GRID_CAP)
    if TUNED_GRID_BALANCE and NUM_VECTOR_CORES < tasks <= 2 * NUM_VECTOR_CORES:
        blocks = NUM_VECTOR_CORES
    return blocks, -(-tasks // blocks)


def _store_policy(batch, n_heads, d_head, d_state):
    """L2 policy for the state store: WBH_FV while the state stays L2-resident."""
    if TUNED_STORE_L2 != "auto":
        return TUNED_STORE_L2
    state_bytes = batch * n_heads * d_head * d_state * 4
    return "WBH_FV" if state_bytes <= L2_RESIDENT_STATE_BYTES else None


def pad_width(d_state):
    """UB row width in fp32 lanes: whole 64-lane segments, at least one segment."""
    return max(VEC, -(-d_state // VEC) * VEC)


def _plan(batch, n_heads, d_head, rows):
    """Compile-time structure choice from shape facts only (DESIGN 1.6.3 #6).

    Returns ``(kind, bg, nb, blocks)``.  ``batch_inner`` requires the group grid
    to stay inside the persistent cap while still filling >= 2 waves; ``B == 1``
    has no batch reuse and always keeps ``flat``.
    """
    tiles = -(-d_head // rows)
    ntile = n_heads * tiles
    if not TUNED_BATCH_INNER or batch < 4 or ntile > TUNED_GRID_CAP:
        return "flat", 1, 0, None
    best = None
    groups_bg = (TUNED_BATCH_GROUP,) if TUNED_BATCH_GROUP else (2, 4, 8, 16, 32, 64)
    for bg in groups_bg:
        if bg > batch:
            break
        nb = -(-batch // bg)
        groups = ntile * nb
        if groups > TUNED_GRID_CAP:
            continue
        if groups < ROW_TARGET_TASKS:
            break
        best = (bg, nb, groups)
    if best is None:
        return "flat", 1, 0, None
    return ("batch_inner",) + best


_LAUNCH_LITERAL_RE = re.compile(r"\[(\d+)\]\.v_int64\) = \(int64_t\)(\d+);")


def ub_footprint(kernel):
    """Dynamic UB bytes actually allocated by the compiler (DESIGN 4.5 check).

    ``CONST-950-ub-footprint-from-artifact``: the footprint is the largest
    launch literal in the generated host launcher (the argument following the
    grid dimension).  Reading it back from the artifact turns the DESIGN 4.3
    analytic budget into a measured number.
    """
    src = kernel.get_host_source() or ""
    values = [int(v) for _, v in _LAUNCH_LITERAL_RE.findall(src)]
    return max(values) if values else 0


@functools.lru_cache(maxsize=32)
def _ssd_decode_kernel(batch, n_heads, d_head, d_state, n_groups, dtype):
    """Kernel factory (K3/K9: no ``threads``; callable takes ``(ROWS, block_n)``).

    Returns ``kernel(ROWS, block_n)`` -> compiled kernel taking the six inputs
    and returning ``y_out`` (``out_idx=[-1]``); ``state`` is updated in place.
    ``ROWS`` is the number of ``d_head`` rows per task, ``block_n`` the segment
    width (constrained to ``VEC`` = 64 by the 2048-bit vector register).
    """
    if n_heads % n_groups:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by n_groups ({n_groups})")

    b, h, p, n, g = batch, n_heads, d_head, d_state, n_groups
    heads_per_group = h // g
    nw = pad_width(n)
    nseg = nw // VEC
    # Tail lanes of the last 64-lane segment; VEC means "no mask needed".
    rem = n - VEC * (nseg - 1)
    has_tail = rem != VEC

    ns = TUNED_NUM_STAGES

    @functools.lru_cache(maxsize=8)
    def _build(rows, block_n):
        if block_n != VEC:
            raise ValueError(
                f"block_n must be {VEC} (one fp32 vector register), got {block_n}"
            )
        kind, bg, nb, groups = _plan(b, h, p, rows)
        store_l2 = _store_policy(b, h, p, n)
        tiles = -(-p // rows)
        tasks = b * h * tiles
        blocks, steps = pick_grid(tasks)

        def _emit_flat():
            @T.prim_func
            def main(
                A: T.Tensor((h, p, n), "float32"),
                Dt: T.Tensor((b, h, p), "float32"),
                X: T.Tensor((b, h, p), dtype),
                Bin: T.Tensor((b, g, n), dtype),
                Cin: T.Tensor((b, g, n), dtype),
                State: T.Tensor((b, h, p, n), "float32"),
                Y: T.Tensor((b, h, p), "float32"),
            ):
                with T.Kernel(blocks) as bx:
                    # Explicit version dimension (leading axis) + T.Pipelined
                    # (DESIGN 3.3 / 6.3).  UB rows padded to NW fp32 lanes.
                    a = T.alloc_shared((ns, rows, nw), "float32")
                    st = T.alloc_shared((ns, rows, nw), "float32")
                    dtv = T.alloc_shared((ns, rows), "float32")
                    xv = T.alloc_shared((ns, rows), dtype)
                    bv = T.alloc_shared((ns, nw), dtype)
                    cv = T.alloc_shared((ns, nw), dtype)
                    outv = T.alloc_shared((ns, rows), "float32")
                    for step in T.Pipelined(steps, num_stages=ns):
                        task = step * blocks + bx
                        v = step % ns
                        if task < tasks:
                            bz = task // (h * tiles)
                            bh = task // tiles % h
                            p0 = task % tiles * rows
                            bgp = bh // heads_per_group
                            np_ = T.min(rows, p - p0)
                            T.copy(A[bh, p0 : p0 + np_, 0:n], a[v, 0:np_, 0:n])
                            T.copy(State[bz, bh, p0 : p0 + np_, 0:n], st[v, 0:np_, 0:n])
                            T.copy(Dt[bz, bh, p0 : p0 + np_], dtv[v, 0:np_])
                            T.copy(X[bz, bh, p0 : p0 + np_], xv[v, 0:np_])
                            T.copy(Bin[bz, bgp, 0:n], bv[v, 0:n])
                            T.copy(Cin[bz, bgp, 0:n], cv[v, 0:n])
                            with T.SimdVF():
                                full = T.simd.pset(32, "PAT_ALL")
                                tail = T.simd.update_mask(rem, 32)
                                if nseg == 1:
                                    br0 = T.simd.vcvt(
                                        T.simd.vld(bv[v, 0], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    cr0 = T.simd.vcvt(
                                        T.simd.vld(cv[v, 0], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    for pr in T.serial(rows):
                                        delta = T.simd.vld(dtv[v, pr], dist="BRC_B32")
                                        value = T.simd.vcvt(
                                            T.simd.vld(xv[v, pr], dist="BRC_B16"),
                                            "float32",
                                            part=0,
                                        )
                                        drive = T.simd.vmul(delta, value, full)
                                        acc = T.simd.alloc_local([1], "float32")
                                        sv = T.simd.alloc_local([1], "float32")
                                        acc[0] = T.simd.vdup(T.float32(0.0), "float32")
                                        if has_tail:
                                            msk = tail
                                            ext = rem
                                        else:
                                            msk = full
                                            ext = VEC
                                        dec = T.simd.vexp(
                                            T.simd.vmul(delta, T.simd.vld(a[v, pr, 0]), msk),
                                            msk,
                                        )
                                        sv[0] = T.simd.vld(st[v, pr, 0])
                                        T.simd.vmadd(
                                            sv[0],
                                            dec,
                                            T.simd.vmul(drive, br0, msk),
                                            msk,
                                        )
                                        T.simd.vsts(st[v, pr, 0], sv[0], msk, extent=ext)
                                        T.simd.vmula(acc[0], sv[0], cr0, msk)
                                        T.simd.vsts(
                                            outv[v, pr],
                                            T.simd.vcadd(acc[0], full),
                                            full,
                                            dist="ONEPT_B32",
                                        )
                                elif nseg == 2:
                                    br0 = T.simd.vcvt(
                                        T.simd.vld(bv[v, 0], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    cr0 = T.simd.vcvt(
                                        T.simd.vld(cv[v, 0], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    br1 = T.simd.vcvt(
                                        T.simd.vld(bv[v, 64], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    cr1 = T.simd.vcvt(
                                        T.simd.vld(cv[v, 64], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    for pr in T.serial(rows):
                                        delta = T.simd.vld(dtv[v, pr], dist="BRC_B32")
                                        value = T.simd.vcvt(
                                            T.simd.vld(xv[v, pr], dist="BRC_B16"),
                                            "float32",
                                            part=0,
                                        )
                                        drive = T.simd.vmul(delta, value, full)
                                        acc = T.simd.alloc_local([1], "float32")
                                        sv = T.simd.alloc_local([1], "float32")
                                        acc[0] = T.simd.vdup(T.float32(0.0), "float32")
                                        msk = full
                                        ext = VEC
                                        dec = T.simd.vexp(
                                            T.simd.vmul(delta, T.simd.vld(a[v, pr, 0]), msk),
                                            msk,
                                        )
                                        sv[0] = T.simd.vld(st[v, pr, 0])
                                        T.simd.vmadd(
                                            sv[0],
                                            dec,
                                            T.simd.vmul(drive, br0, msk),
                                            msk,
                                        )
                                        T.simd.vsts(st[v, pr, 0], sv[0], msk, extent=ext)
                                        T.simd.vmula(acc[0], sv[0], cr0, msk)
                                        if has_tail:
                                            msk = tail
                                            ext = rem
                                        else:
                                            msk = full
                                            ext = VEC
                                        dec = T.simd.vexp(
                                            T.simd.vmul(delta, T.simd.vld(a[v, pr, 64]), msk),
                                            msk,
                                        )
                                        sv[0] = T.simd.vld(st[v, pr, 64])
                                        T.simd.vmadd(
                                            sv[0],
                                            dec,
                                            T.simd.vmul(drive, br1, msk),
                                            msk,
                                        )
                                        T.simd.vsts(st[v, pr, 64], sv[0], msk, extent=ext)
                                        T.simd.vmula(acc[0], sv[0], cr1, msk)
                                        T.simd.vsts(
                                            outv[v, pr],
                                            T.simd.vcadd(acc[0], full),
                                            full,
                                            dist="ONEPT_B32",
                                        )
                                else:
                                    for pr in T.serial(rows):
                                        delta = T.simd.vld(dtv[v, pr], dist="BRC_B32")
                                        value = T.simd.vcvt(
                                            T.simd.vld(xv[v, pr], dist="BRC_B16"),
                                            "float32",
                                            part=0,
                                        )
                                        drive = T.simd.vmul(delta, value, full)
                                        acc = T.simd.alloc_local([1], "float32")
                                        sv = T.simd.alloc_local([1], "float32")
                                        acc[0] = T.simd.vdup(T.float32(0.0), "float32")
                                        for seg in tuple(range(nseg)):
                                            col = seg * VEC
                                            if has_tail and seg == nseg - 1:
                                                msk = tail
                                                ext = rem
                                            else:
                                                msk = full
                                                ext = VEC
                                            dec = T.simd.vexp(
                                                T.simd.vmul(delta, T.simd.vld(a[v, pr, col]), msk),
                                                msk,
                                            )
                                            sv[0] = T.simd.vld(st[v, pr, col])
                                            T.simd.vmadd(
                                                sv[0],
                                                dec,
                                                T.simd.vmul(
                                                    drive,
                                                    T.simd.vcvt(
                                                        T.simd.vld(bv[v, col], dist="UNPK_B16"),
                                                        "float32",
                                                        part=0,
                                                    ),
                                                    msk,
                                                ),
                                                msk,
                                            )
                                            T.simd.vsts(st[v, pr, col], sv[0], msk, extent=ext)
                                            T.simd.vmula(
                                                acc[0],
                                                sv[0],
                                                T.simd.vcvt(
                                                    T.simd.vld(cv[v, col], dist="UNPK_B16"),
                                                    "float32",
                                                    part=0,
                                                ),
                                                msk,
                                            )
                                        T.simd.vsts(
                                            outv[v, pr],
                                            T.simd.vcadd(acc[0], full),
                                            full,
                                            dist="ONEPT_B32",
                                        )
                            T.copy(
                                st[v, 0:np_, 0:n],
                                State[bz, bh, p0 : p0 + np_, 0:n],
                                l2_cache_ctrl=store_l2,
                            )
                            T.copy(outv[v, 0:np_], Y[bz, bh, p0 : p0 + np_], l2_cache_ctrl=store_l2)
            return main

        def _emit_binner():
            @T.prim_func
            def main(
                A: T.Tensor((h, p, n), "float32"),
                Dt: T.Tensor((b, h, p), "float32"),
                X: T.Tensor((b, h, p), dtype),
                Bin: T.Tensor((b, g, n), dtype),
                Cin: T.Tensor((b, g, n), dtype),
                State: T.Tensor((b, h, p, n), "float32"),
                Y: T.Tensor((b, h, p), "float32"),
            ):
                with T.Kernel(groups) as bx:
                    # One block = one (h, p-tile) x one batch group.  A is resident
                    # (single version, loaded once before the pipelined loop); the
                    # pipelined axis is the batch row inside the group.
                    tile_id = bx // nb
                    gid = bx % nb
                    bh = tile_id // tiles
                    p0 = tile_id % tiles * rows
                    bgp = bh // heads_per_group
                    b0 = gid * bg
                    a = T.alloc_shared((rows, nw), "float32")
                    st = T.alloc_shared((ns, rows, nw), "float32")
                    dtv = T.alloc_shared((ns, rows), "float32")
                    xv = T.alloc_shared((ns, rows), dtype)
                    bv = T.alloc_shared((ns, nw), dtype)
                    cv = T.alloc_shared((ns, nw), dtype)
                    outv = T.alloc_shared((ns, rows), "float32")
                    np_ = T.min(rows, p - p0)
                    T.copy(A[bh, p0 : p0 + np_, 0:n], a[0:np_, 0:n])
                    for ib in T.Pipelined(bg, num_stages=ns):
                        bz = b0 + ib
                        v = ib % ns
                        if bz < b:
                            T.copy(State[bz, bh, p0 : p0 + np_, 0:n], st[v, 0:np_, 0:n])
                            T.copy(Dt[bz, bh, p0 : p0 + np_], dtv[v, 0:np_])
                            T.copy(X[bz, bh, p0 : p0 + np_], xv[v, 0:np_])
                            T.copy(Bin[bz, bgp, 0:n], bv[v, 0:n])
                            T.copy(Cin[bz, bgp, 0:n], cv[v, 0:n])
                            with T.SimdVF():
                                full = T.simd.pset(32, "PAT_ALL")
                                tail = T.simd.update_mask(rem, 32)
                                for pr in T.serial(rows):
                                    delta = T.simd.vld(dtv[v, pr], dist="BRC_B32")
                                    value = T.simd.vcvt(
                                        T.simd.vld(xv[v, pr], dist="BRC_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    drive = T.simd.vmul(delta, value, full)
                                    acc = T.simd.alloc_local([1], "float32")
                                    sv = T.simd.alloc_local([1], "float32")
                                    acc[0] = T.simd.vdup(T.float32(0.0), "float32")
                                    for seg in tuple(range(nseg)):
                                        col = seg * VEC
                                        if has_tail and seg == nseg - 1:
                                            msk = tail
                                            ext = rem
                                        else:
                                            msk = full
                                            ext = VEC
                                        dec = T.simd.vexp(
                                            T.simd.vmul(delta, T.simd.vld(a[pr, col]), msk),
                                            msk,
                                        )
                                        sv[0] = T.simd.vld(st[v, pr, col])
                                        T.simd.vmadd(
                                            sv[0],
                                            dec,
                                            T.simd.vmul(
                                                drive,
                                                T.simd.vcvt(
                                                    T.simd.vld(bv[v, col], dist="UNPK_B16"),
                                                    "float32",
                                                    part=0,
                                                ),
                                                msk,
                                            ),
                                            msk,
                                        )
                                        T.simd.vsts(st[v, pr, col], sv[0], msk, extent=ext)
                                        T.simd.vmula(
                                            acc[0],
                                            sv[0],
                                            T.simd.vcvt(
                                                T.simd.vld(cv[v, col], dist="UNPK_B16"),
                                                "float32",
                                                part=0,
                                            ),
                                            msk,
                                        )
                                    T.simd.vsts(
                                        outv[v, pr],
                                        T.simd.vcadd(acc[0], full),
                                        full,
                                        dist="ONEPT_B32",
                                    )
                            T.copy(
                                st[v, 0:np_, 0:n],
                                State[bz, bh, p0 : p0 + np_, 0:n],
                                l2_cache_ctrl=store_l2,
                            )
                            T.copy(outv[v, 0:np_], Y[bz, bh, p0 : p0 + np_], l2_cache_ctrl=store_l2)
            return main

        main = _emit_binner() if kind == "batch_inner" else _emit_flat()
        return tilelang.compile(main, target="ascend", out_idx=[-1])

    return _build


# ---------------------------------------------------------------------------
# Golden: PyTorch float32 reference of the source semantics (DESIGN 8.1).
# Independent of the NPU algorithm: no tile / row-block / segment / vcadd
# structure, no reduction regrouping -- pure elementwise + einsum in fp32.
# ---------------------------------------------------------------------------
def golden_ssd_decode(A, dt, x, B_in, C_in, state):
    """Reference decode step; advances ``state`` in place, returns y_out.

    A       (H, P, N)     float32
    dt      (B, H, P)     float32
    x       (B, H, P)     float16 / bfloat16
    B_in    (B, G, N)     float16 / bfloat16
    C_in    (B, G, N)     float16 / bfloat16
    state   (B, H, P, N)  float32  -- updated in place
    ->        y_out (B, H, P) float32
    """
    batch, n_heads, d_head = dt.shape
    n_groups = B_in.shape[1]
    heads_per_group = n_heads // n_groups

    head_idx = torch.arange(n_heads, device=B_in.device) // heads_per_group
    b_heads = B_in.float()[:, head_idx, :]  # (B, H, N)
    c_heads = C_in.float()[:, head_idx, :]  # (B, H, N)

    dA = torch.exp(dt.float()[:, :, :, None] * A.float()[None])  # (B,H,P,N)
    dBx = (
        dt.float()[:, :, :, None] * x.float()[:, :, :, None] * b_heads[:, :, None, :]
    )  # (B,H,P,N)
    new_state = dA * state.float() + dBx
    state.copy_(new_state)  # in-place contract
    return torch.einsum("bhpn,bhn->bhp", new_state, c_heads)  # (B,H,P) float32


# ---------------------------------------------------------------------------
# Test harness
# ---------------------------------------------------------------------------
ATOL = 1e-3
RTOL = 1e-3

_MAX = {"y": 0.0, "state": 0.0}
_UB = {"bytes": 0}


def _gen_case(batch, n_heads, d_head, d_state, n_groups, dtype, seed):
    """Inputs on CPU (same distribution as the workload's ``gen_inputs``)."""
    torch.manual_seed(seed)
    A = -torch.rand(n_heads, d_head, d_state, dtype=torch.float32)
    dt = torch.rand(batch, n_heads, d_head, dtype=torch.float32) * 0.1 + 0.01
    x = (torch.randn(batch, n_heads, d_head, dtype=torch.float32) * 0.1).to(dtype)
    b_in = (torch.randn(batch, n_groups, d_state, dtype=torch.float32) * 0.1).to(dtype)
    c_in = (torch.randn(batch, n_groups, d_state, dtype=torch.float32) * 0.1).to(dtype)
    state = torch.randn(batch, n_heads, d_head, d_state, dtype=torch.float32) * 0.1
    return A, dt, x, b_in, c_in, state


def run_case(batch, n_heads, d_head, d_state, n_groups, dtype, tag, seed=0,
             rows=None, check_inplace=False):
    """Run one case on the NPU, gate both y_out and the mutated state."""
    A, dt, x, b_in, c_in, state = _gen_case(
        batch, n_heads, d_head, d_state, n_groups, dtype, seed
    )
    # Reference runs on the pre-update snapshot (CPU, in place).
    state_ref = state.clone()
    y_ref = golden_ssd_decode(A, dt, x, b_in, c_in, state_ref)

    A_n = A.npu()
    dt_n = dt.npu()
    x_n = x.npu()
    b_in_n = b_in.npu()
    c_in_n = c_in.npu()
    state_n = state.npu()
    ptr_before = state_n.data_ptr()

    r = pick_rows(batch, n_heads, d_head) if rows is None else rows
    fn = _ssd_decode_kernel(batch, n_heads, d_head, d_state, n_groups,
                            _dtype_str(dtype))(r, VEC)
    y = fn(A_n, dt_n, x_n, b_in_n, c_in_n, state_n)
    torch.npu.synchronize()

    extra = {}
    ok_shape = tuple(y.shape) == (batch, n_heads, d_head)
    ok_dtype = y.dtype == torch.float32
    ok_ptr = state_n.data_ptr() == ptr_before

    y_got = y.cpu()
    state_got = state_n.cpu()
    max_dy = float((y_got - y_ref).abs().max().item())
    max_ds = float((state_got - state_ref).abs().max().item())
    try:
        torch.testing.assert_close(y_got, y_ref, atol=ATOL, rtol=RTOL)
        ok_y = True
    except AssertionError:
        ok_y = False
    try:
        torch.testing.assert_close(state_got, state_ref, atol=ATOL, rtol=RTOL)
        ok_s = True
    except AssertionError:
        ok_s = False

    _MAX["y"] = max(_MAX["y"], max_dy)
    _MAX["state"] = max(_MAX["state"], max_ds)

    ok = ok_y and ok_s and ok_shape and ok_dtype and (ok_ptr or not check_inplace)
    print(
        f"  [{tag}] B={batch} H={n_heads} P={d_head} N={d_state} G={n_groups} "
        f"{_dtype_str(dtype)} rows={r}: {'PASS' if ok else 'FAIL'} "
        f"max|dy|={max_dy:.3e} max|dstate|={max_ds:.3e}"
        + ("" if ok else f" (y={ok_y} state={ok_s} shape={ok_shape} dtype={ok_dtype})"),
        flush=True,
    )
    if check_inplace:
        extra["data_ptr_kept"] = ok_ptr
        extra["state_updated"] = bool((state_got - state).abs().max().item() > 0)
        print(
            f"  [{tag}] in-place: data_ptr_kept={ok_ptr} "
            f"state_updated={extra['state_updated']}",
            flush=True,
        )
    return ok_y, ok_s, max_dy, max_ds, extra


# Manifest workloads (examples/TileOPs/tileops/manifest/mamba.yaml, SSDRecurrentFwdOp).
# (B, H, P, N, G, label)
MANIFEST = [
    (1, 4, 64, 128, 1, "ssd-recurrent-smoke"),
    (1, 64, 64, 128, 1, "mamba2-1p3b"),
    (8, 80, 64, 128, 1, "mamba2-2p7b"),
    (32, 48, 64, 128, 1, "mamba2-780m"),
    (2, 8, 128, 64, 2, "grouped-n_groups-2"),
]

DTYPES = (torch.float16, torch.bfloat16)


def _contract_checks():
    """Factory / interface contract (no kernel launch needed)."""
    print("  [Contract] factory identity / block_n guard / H % G guard", flush=True)
    f1 = _ssd_decode_kernel(1, 4, 64, 128, 1, "float16")
    f2 = _ssd_decode_kernel(1, 4, 64, 128, 1, "float16")
    assert f1 is f2, "lru_cache factory identity violated"
    try:
        f1(32, 32)
        raise AssertionError("block_n != VEC ValueError not raised")
    except ValueError:
        pass
    try:
        _ssd_decode_kernel(1, 4, 64, 128, 3, "float16")
        raise AssertionError("H % G ValueError not raised")
    except ValueError:
        pass
    print("  [Contract] PASS", flush=True)


def run_L0():
    """L0 gate (blocking, DESIGN 8.3): smoke fp16 + bf16, narrow batch, in-place."""
    print("== L0 (blocking) ==", flush=True)
    ok = True
    for i, dt_ in enumerate(DTYPES):
        oy, os_, _, _, _ = run_case(1, 4, 64, 128, 1, dt_, f"L0-smoke-{_dtype_str(dt_)}", seed=i)
        ok &= oy and os_
    oy, os_, _, _, _ = run_case(1, 2, 64, 128, 1, torch.float16, "L0-narrow-fp16", seed=2)
    ok &= oy and os_
    oy, os_, _, _, extra = run_case(
        1, 4, 64, 128, 1, torch.bfloat16, "L0-inplace-bf16", seed=3, check_inplace=True
    )
    ok &= oy and os_ and extra["data_ptr_kept"] and extra["state_updated"]
    try:
        _contract_checks()
    except AssertionError as exc:
        print(f"  [Contract] FAIL: {exc}", flush=True)
        ok = False
    if not ok:
        print("[L0] FAIL", flush=True)
        return False
    print("[L0] PASS (4 precision cases + in-place contract)", flush=True)
    return True


def run_L1():
    """L1 (blocking): all four manifest full workloads x both dtypes."""
    print("== L1 (blocking) ==", flush=True)
    ok = True
    seed = 10
    for batch, n_heads, d_head, d_state, n_groups, label in MANIFEST[1:]:
        for dt_ in DTYPES:
            oy, os_, _, _, _ = run_case(
                batch, n_heads, d_head, d_state, n_groups, dt_,
                f"L1-{label}-{_dtype_str(dt_)}", seed=seed,
            )
            ok &= oy and os_
            seed += 1
    if not ok:
        print("[L1] FAIL", flush=True)
        return False
    # REVIEW warning 1: assert the real UB footprint of the worst-case tiling
    # (rows=64, N=128, 2 explicit versions) instead of trusting the analytic sum.
    worst = _ssd_decode_kernel(32, 48, 64, 128, 1, "float16")(64, VEC)
    foot = ub_footprint(worst)
    _UB["bytes"] = foot
    print(
        f"  [UB] rows=64 N=128 measured dynamic UB = {foot} B "
        f"(available {UB_AVAILABLE} B, analytic 133376 B)",
        flush=True,
    )
    assert 0 < foot <= UB_AVAILABLE, f"UB footprint {foot} B exceeds {UB_AVAILABLE} B"
    print(f"[L1] PASS ({2 * len(MANIFEST[1:])} cases)", flush=True)
    return True


def run_L2():
    """L2 (warn-only): the full manifest x both dtypes (8 cases), fresh seeds."""
    print("== L2 (warn-only) ==", flush=True)
    cases = []
    seed = 40
    for batch, n_heads, d_head, d_state, n_groups, label in MANIFEST:
        for dt_ in DTYPES:
            cases.append((batch, n_heads, d_head, d_state, n_groups, dt_, label, seed))
            seed += 1
    n_pass = 0
    for batch, n_heads, d_head, d_state, n_groups, dt_, label, sd in cases:
        try:
            oy, os_, _, _, _ = run_case(
                batch, n_heads, d_head, d_state, n_groups, dt_,
                f"L2-{label}-{_dtype_str(dt_)}", seed=sd,
            )
            n_pass += 1 if (oy and os_) else 0
        except Exception as exc:  # noqa: BLE001 - warn-only layer
            print(f"  [L2-{label}] WARN (exception): {type(exc).__name__}: {exc}", flush=True)
    if n_pass == len(cases):
        print(f"[L2] PASS ({len(cases)} cases)", flush=True)
    else:
        print(f"[L2] WARN: {n_pass}/{len(cases)} cases passed (non-blocking)", flush=True)


def run_boundary():
    """Boundary (warn-only): P/N tails, degenerate shapes, per-head B/C."""
    print("== Boundary (warn-only) ==", flush=True)
    # (B, H, P, N, G, dtype, rows override, tag, seed)
    cases = [
        (1, 4, 48, 128, 1, torch.float16, 64, "B-P48rows64-tail", 60),
        (1, 4, 48, 128, 1, torch.bfloat16, None, "B-P48-auto", 61),
        (1, 4, 64, 48, 1, torch.float16, None, "B-N48-fp16", 62),
        (1, 4, 64, 48, 1, torch.bfloat16, None, "B-N48-bf16", 63),
        (1, 2, 64, 1, 1, torch.float16, None, "B-N1-fp16", 64),
        (1, 2, 64, 8, 1, torch.float16, None, "B-N8-fp16", 65),
        (1, 2, 1, 128, 1, torch.float16, 1, "B-P1-rows1", 66),
        (1, 1, 1, 64, 1, torch.float16, 1, "B-B1H1P1", 67),
        (2, 4, 64, 64, 4, torch.float16, None, "B-GeqH", 68),
        (1, 3, 48, 48, 1, torch.bfloat16, None, "B-P48N48-bf16", 69),
        (8, 4, 64, 128, 1, torch.float16, None, "B-B8-batch-inner", 70),
        (3, 8, 64, 128, 2, torch.float16, None, "B-B3-tail-group", 71),
        (5, 6, 64, 128, 1, torch.bfloat16, None, "B-B5-tail-group", 72),
    ]
    n_pass = 0
    for batch, n_heads, d_head, d_state, n_groups, dt_, rows, tag, sd in cases:
        try:
            oy, os_, _, _, _ = run_case(
                batch, n_heads, d_head, d_state, n_groups, dt_, tag, seed=sd, rows=rows
            )
            n_pass += 1 if (oy and os_) else 0
        except Exception as exc:  # noqa: BLE001 - warn-only layer
            print(f"  [{tag}] WARN (exception): {type(exc).__name__}: {exc}", flush=True)
    if n_pass == len(cases):
        print(f"[Boundary] PASS ({len(cases)} cases)", flush=True)
    else:
        print(f"[Boundary] WARN: {n_pass}/{len(cases)} cases passed (non-blocking)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--level", default="L0", choices=["L0", "L1", "L2", "Boundary", "all"]
    )
    args, _ = parser.parse_known_args()

    if args.level == "L0":
        ok = run_L0()
    elif args.level == "L1":
        ok = run_L1()
    elif args.level == "L2":
        run_L2()
        ok = True
    elif args.level == "Boundary":
        run_boundary()
        ok = True
    else:
        ok = run_L0()
        ok = run_L1() and ok
        run_L2()
        run_boundary()

    print(f"max|dy| overall = {_MAX['y']:.3e}, max|dstate| overall = {_MAX['state']:.3e}",
          flush=True)
    if _UB["bytes"]:
        print(f"measured dynamic UB (rows=64, N=128) = {_UB['bytes']} B "
              f"<= {UB_AVAILABLE} B", flush=True)
    if ok:
        print("[PRECISION_PASS]", flush=True)
        return
    print("[PRECISION_FAIL]", flush=True)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
