"""Ascend paged multi-head attention decode (MHA, one KV head per query head).

Every work item is one ``(batch, query, head)`` triple: it walks the request's cache
page by page, gathers one page of K and V rows into UB, accumulates the softmax
statistics and the weighted values, and writes one ``(dim,)`` output row.

A causal call only narrows the visible key prefix: query ``i`` sees the keys with
position ``<= i + real_seqlen_kv - seqlen_q``, which is a prefix of the request's
cache, so the loop bound becomes ``real_seqlen_kv - seqlen_q + 1 + i``. A query that
sees no key writes zeros, matching the reference.

The main path (`_build_simd_split`) is native SIMD: each 64-key sub-block runs QK,
online softmax and PV as 64-lane ``T.SimdVF`` register operations, keeping the running
max/sum/accumulator in vector registers and persisting them across pages through UB.
QK stays transpose-free (K is staged in its natural layout), and PV feeds each
probability through a ``BRC_B32`` vector broadcast rather than a scalar read. The
toolchain constraints this design works around are documented on that builder.

``_build_simt_split`` remains the fallback for shapes the SIMD path does not cover
(``dim`` outside {64, 128}, page size not a multiple of 64, or a page too large for
the four-parity SIMD staging). It still uses ``T.SimtVF``. Mixing ``T.SimtVF``
and ``T.SimdVF`` *over the same shared buffers within one kernel* produced garbage
here, so each kernel keeps a single compute engine and only global-memory copies cross
it. Scalar ``T.exp`` is fine inside ``T.Parallel``; only at kernel scope does this
compiler fail to emit ``expf``.

`wave_split_count` schedules split-K by the wave model rather than a fixed heuristic;
the legacy Cube route is retired.

The chunk helpers stay outside the traced kernel body on purpose: a Python ``for``
inside the body is traced as a loop region, and rebinding an intermediate expression
there fails with "Immutable variable ... is used outside its defining region".
"""

import functools
from typing import ClassVar

import torch

from tileops.kernels.attention.call_spec import AttentionCall, MHAPagedDecodeFwdInterface
from tileops.kernels.kernel_base import Entry, Kernel

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    T = None

_LANES = 64
_BLOCKS = 56  # 950PR vector cores; 64 leaves an 8-block second wave
_WIDE = 128  # score/PV lanes
_KPAD = 16  # pad the staged K row stride; breaks the per-lane UB bank conflict
_SIMD_SUB = 64  # score/softmax sub-block: one 64-lane fp32 vector
_CUBE_WORKS = 8  # Cube wins only while the mix kernel's AIV part does not serialize
_UB_BUDGET = 160 * 1024
_SUPPORTED = (torch.float16, torch.bfloat16)
_NEG = -3.0e38


def _key_rows(page_size: int, dim: int) -> int:
    """Rows of K and V staged together.

    One tile must cover a whole page: a tile that stopped short of the page end would
    silently skip that page's remaining keys, which no output shape reveals. The caller
    refuses a page that does not fit UB, so a valid build has tile == page_size.
    """
    # K is staged padded (dim + _KPAD) while V stays at dim.
    need = page_size * dim * 4 + page_size * _KPAD * 2
    return page_size if need <= _UB_BUDGET else 0


@functools.lru_cache(maxsize=64)
def _build_simt(
    batch: int,
    seqlen_q: int,
    heads: int,
    dim: int,
    page_size: int,
    max_pages: int,
    is_causal: bool,
    dtype: str,
    blocks: int,
):
    works = batch * seqlen_q * heads
    scale = dim**-0.5
    rows_max = _key_rows(page_size, dim)
    assert rows_max == page_size, "a tile must cover a whole page"
    kv = T.dynamic("kv")

    @T.prim_func
    def main(
        Q: T.Tensor((batch, seqlen_q, heads, dim), dtype),
        K: T.Tensor((kv, heads, dim), dtype),
        V: T.Tensor((kv, heads, dim), dtype),
        Lens: T.Tensor((batch,), "int32"),
        Table: T.Tensor((batch, max_pages), "int32"),
        O: T.Tensor((batch, seqlen_q, heads, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            k_ub = T.alloc_shared((rows_max, dim + _KPAD), dtype)
            v_ub = T.alloc_shared((rows_max, dim), dtype)
            q_raw = T.alloc_shared((dim,), dtype)
            o_raw = T.alloc_shared((dim,), dtype)
            score_ub = T.alloc_shared((rows_max,), "float32")
            prob_ub = T.alloc_shared((rows_max,), "float32")
            acc_ub = T.alloc_shared((dim,), "float32")
            stats_ub = T.alloc_shared((2,), "float32")  # running max, running sum
            corr_ub = T.alloc_shared((1,), "float32")
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    head = work % heads
                    query = work // heads % seqlen_q
                    request = work // (heads * seqlen_q)
                    length = Lens[request]
                    if is_causal:
                        # A causal query sees the cache prefix up to its own position.
                        length = length - seqlen_q + 1 + query
                    if length > 0:
                        T.copy(Q[request, query, head, :], q_raw[:dim])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=min(_LANES, dim)):
                            for d in T.Parallel(dim):
                                acc_ub[d] = T.float32(0.0)
                        stats_ub[0] = T.float32(_NEG)
                        stats_ub[1] = T.float32(0.0)
                        # Walk only the request's own pages. A static bound of the table
                        # width breaks this kernel: with 8 table columns and 4 live pages
                        # the results are wrong while the same data with a 4-column table
                        # is exact, so the loop bound is taken from the device length.
                        pages = T.ceildiv(length, page_size)
                        for page in T.serial(pages):
                            first = page * page_size
                            if first < length:
                                rows = T.min(rows_max, length - first)
                                slot = Table[request, page] * page_size
                                T.assume(slot >= 0)
                                # Whole page of K and V: one strided burst each.
                                T.copy(K[slot : slot + rows, head, :], k_ub[:rows, :dim])
                                T.copy(V[slot : slot + rows, head, :], v_ub[:rows, :])
                                T.ascend_pipe_barrier("PIPE_ALL")
                                # One lane per key row: score = q . K[row] * scale.
                                with T.SimtVF(threads=min(_WIDE, rows_max)):
                                    for r in T.Parallel(rows_max):
                                        if r < rows:
                                            part = T.alloc_local((1,), "float32")
                                            part[0] = T.float32(0.0)
                                            for d in T.serial(dim):
                                                part[0] = part[0] + T.cast(
                                                    q_raw[d], "float32"
                                                ) * T.cast(k_ub[r, d], "float32")
                                            score_ub[r] = part[0] * T.float32(scale)
                                T.ascend_pipe_barrier("PIPE_ALL")
                                # One lane scans the page: running max, exponentials, sum.
                                with T.SimtVF(threads=32):
                                    for _lane in T.Parallel(1):
                                        page_max = T.alloc_local((1,), "float32")
                                        page_max[0] = stats_ub[0]
                                        for r in T.serial(rows):
                                            page_max[0] = T.max(page_max[0], score_ub[r])
                                        corr_ub[0] = T.exp(stats_ub[0] - page_max[0])
                                        page_sum = T.alloc_local((1,), "float32")
                                        page_sum[0] = T.float32(0.0)
                                        for r in T.serial(rows):
                                            prob_ub[r] = T.exp(score_ub[r] - page_max[0])
                                            page_sum[0] = page_sum[0] + prob_ub[r]
                                        stats_ub[1] = stats_ub[1] * corr_ub[0] + page_sum[0]
                                        stats_ub[0] = page_max[0]
                                T.ascend_pipe_barrier("PIPE_ALL")
                                # One lane per channel: rescale then add this page's values.
                                with T.SimtVF(threads=min(_WIDE, dim)):
                                    for d in T.Parallel(dim):
                                        part = T.alloc_local((1,), "float32")
                                        part[0] = T.float32(0.0)
                                        for r in T.serial(rows):
                                            part[0] = part[0] + prob_ub[r] * T.cast(
                                                v_ub[r, d], "float32"
                                            )
                                        acc_ub[d] = acc_ub[d] * corr_ub[0] + part[0]
                                T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=min(_WIDE, dim)):
                            for d in T.Parallel(dim):
                                o_raw[d] = T.cast(acc_ub[d] / stats_ub[1], dtype)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(o_raw[:dim], O[request, query, head, :])
                    else:
                        # A causal query that sees no key writes zeros.
                        with T.SimtVF(threads=min(_LANES, dim)):
                            for d in T.Parallel(dim):
                                o_raw[d] = T.cast(T.float32(0.0), dtype)
                        T.copy(o_raw[:dim], O[request, query, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[5])



@functools.lru_cache(maxsize=128)
def wave_split_count(
    works: int, blocks: int, chunks: int, dim: int, page_size: int, is_causal: bool
) -> int:
    """Pick the split count that minimises the page-slot cost of a two-level wave.

    Single-kernel crossover guard (measured 2026-12-08 on 5 shapes): when the split
    makespan gain is smaller than the combine kernel + second launch, a single kernel
    that normalises in its own epilogue wins.  The guard is a general predicate over
    (works*chunks, chunks, dim, page_size, causal), not a case list:

      chunks <= 2                          -> one page per split cannot fill 56 cores
      dim == 128 and works*chunks <= 256   -> wide pages already saturate the vector pipe
      causal and works*chunks <= 256       -> per-item prologue dominates short splits
      dim == 64 and page_size <= 128 and works*chunks <= 8192
                                           -> 128-row pages amortise the prologue
    """
    items = works * chunks
    if works < blocks:
        # Short/low-occupancy shapes: combine + second launch cost more than the
        # split gain.  Long single requests (chunks > 16) must fall through so
        # split-K can fill the 56 cores.
        if chunks <= 2:
            return 1
        if chunks <= 16 and page_size <= 128:
            return 1
    else:
        # Causal tail waves and wide-page D=128 small splits keep one kernel.
        if is_causal and items <= 256:
            # Experimental P1-a: a 2-page split keeps static parity and reduces
            # the 8-page-slot wave to 6 for the speculative-decode shape.
            if works >= blocks and chunks >= 2:
                return 2
            return 1
        if dim == 128 and page_size <= 128 and chunks <= 4:
            return 1
    chunks = max(1, chunks)
    costs = {}
    for k in range(1, min(16, chunks) + 1):
        costs[k] = -(-works * k // blocks) * -(-chunks // k)
    vmin = min(costs.values())
    # Accept up to 2% above the model minimum so a tiny wave gain does not buy a much
    # larger combine; among accepted k the smallest (fewest items, least combine) wins.
    limit = vmin * 1.02
    for k in range(1, min(16, chunks) + 1):
        if costs[k] <= limit:
            return k
    return min(costs, key=costs.get)


@functools.lru_cache(maxsize=64)
def _build_simt_split(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int, n_splits: int,
):
    works = batch * seqlen_q * heads
    scale = dim**-0.5
    rows_max = _key_rows(page_size, dim)
    assert rows_max == page_size, "a tile must cover a whole page"
    kv = T.dynamic("kv")

    @T.prim_func
    def main(
        Q: T.Tensor((batch, seqlen_q, heads, dim), dtype),
        K: T.Tensor((kv, heads, dim), dtype),
        V: T.Tensor((kv, heads, dim), dtype),
        Lens: T.Tensor((batch,), "int32"),
        Table: T.Tensor((batch, max_pages), "int32"),
        PartMax: T.Tensor((works, n_splits), "float32"),
        PartSum: T.Tensor((works, n_splits), "float32"),
        PartAcc: T.Tensor((works, n_splits, dim), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            k_ub = T.alloc_shared((rows_max, dim + _KPAD), dtype)
            v_ub = T.alloc_shared((rows_max, dim), dtype)
            q_raw = T.alloc_shared((dim,), dtype)
            score_ub = T.alloc_shared((rows_max,), "float32")
            prob_ub = T.alloc_shared((rows_max,), "float32")
            acc_ub = T.alloc_shared((dim,), "float32")
            stats_ub = T.alloc_shared((2,), "float32")
            corr_ub = T.alloc_shared((1,), "float32")
            total = works * n_splits
            for step in T.serial(T.ceildiv(total, blocks)):
                t = step * blocks + bx
                if t < total:
                    work = t // n_splits
                    split = t % n_splits
                    head = work % heads
                    query = work // heads % seqlen_q
                    request = work // (heads * seqlen_q)
                    length = Lens[request]
                    if is_causal:
                        length = length - seqlen_q + 1 + query
                    pages = T.ceildiv(length, page_size)
                    ppb = T.ceildiv(pages, n_splits)
                    first_page = split * ppb
                    last_page = T.min(first_page + ppb, pages)
                    with T.SimtVF(threads=min(_LANES, dim)):
                        for d in T.Parallel(dim):
                            acc_ub[d] = T.float32(0.0)
                    stats_ub[0] = T.float32(_NEG)
                    stats_ub[1] = T.float32(0.0)
                    if first_page < last_page:
                        T.copy(Q[request, query, head, :], q_raw[:dim])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        for page in T.serial(last_page - first_page):
                            pg = first_page + page
                            first = pg * page_size
                            rows = T.min(rows_max, length - first)
                            slot = Table[request, pg] * page_size
                            T.assume(slot >= 0)
                            T.copy(K[slot : slot + rows, head, :], k_ub[:rows, :dim])
                            T.copy(V[slot : slot + rows, head, :], v_ub[:rows, :])
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimtVF(threads=min(_WIDE, rows_max)):
                                for r in T.Parallel(rows_max):
                                    if r < rows:
                                        part = T.alloc_local((1,), "float32")
                                        part[0] = T.float32(0.0)
                                        for d in T.serial(dim):
                                            part[0] = part[0] + T.cast(q_raw[d], "float32") * T.cast(k_ub[r, d], "float32")
                                        score_ub[r] = part[0] * T.float32(scale)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimtVF(threads=32):
                                for _lane in T.Parallel(1):
                                    page_max = T.alloc_local((1,), "float32")
                                    page_max[0] = stats_ub[0]
                                    for r in T.serial(rows):
                                        page_max[0] = T.max(page_max[0], score_ub[r])
                                    corr_ub[0] = T.exp(stats_ub[0] - page_max[0])
                                    page_sum = T.alloc_local((1,), "float32")
                                    page_sum[0] = T.float32(0.0)
                                    for r in T.serial(rows):
                                        prob_ub[r] = T.exp(score_ub[r] - page_max[0])
                                        page_sum[0] = page_sum[0] + prob_ub[r]
                                    stats_ub[1] = stats_ub[1] * corr_ub[0] + page_sum[0]
                                    stats_ub[0] = page_max[0]
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimtVF(threads=min(_WIDE, dim)):
                                for d in T.Parallel(dim):
                                    part = T.alloc_local((1,), "float32")
                                    part[0] = T.float32(0.0)
                                    for r in T.serial(rows):
                                        part[0] = part[0] + prob_ub[r] * T.cast(v_ub[r, d], "float32")
                                    acc_ub[d] = acc_ub[d] * corr_ub[0] + part[0]
                            T.ascend_pipe_barrier("PIPE_ALL")
                    PartMax[work, split] = stats_ub[0]
                    PartSum[work, split] = stats_ub[1]
                    with T.SimtVF(threads=min(_WIDE, dim)):
                        for d in T.Parallel(dim):
                            PartAcc[work, split, d] = acc_ub[d]
                    T.ascend_pipe_barrier("PIPE_ALL")

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=64)
def _build_simd_split(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int, n_splits: int,
):
    """Native-SIMD split-K main kernel (dim in {64, 128}, page_size multiple of 64).

    Per page, K and V are staged in their natural layout. Each 64-key sub-block runs two
    register-resident passes over the key rows:

    * pass 1 recomputes QK and folds every score into the running max. QK uses ``vld``
      (two rows for D=64, one for D=128), ``vcvt`` of the even/odd lanes to fp32, and for
      D=64 ``vintlv`` back to two natural-order rows; the dot is ``vmul`` + ``vcadd``,
      then ``vdupv`` broadcasts the scalar for ``vmax``. No score is written to memory.
    * one rescale per sub-block: ``alpha = exp(m_old - m_new)`` applied to the running sum
      and accumulator.
    * pass 2 recomputes QK, makes ``p = exp(s - m_new)`` an all-lane vector with
      ``vexpdif``, adds it to the running sum, and accumulates ``p * V_row`` with
      ``vmula``. Because ``p`` is a full vector, PV needs no broadcast load and no
      probability staging.

    This two-pass form removes the old 64 one-lane ``vsts`` + 64 scalar slot-to-score
    moves (measured at 81-86% of QK wall time) and every ``mem_bar`` from the compute
    path; the replayed QK is cheap relative to the scalar compaction it replaces. Rows
    past ``length`` are skipped by the runtime loop bound, so unread NaN cache rows never
    enter a score.

    The running max/sum/accumulator persist across pages in UB (the compiler keeps
    ``alloc_local`` registers inside one SimdVF region), and each split writes the
    unnormalised partial statistics that ``_build_combine`` consumes.
    """
    works = batch * seqlen_q * heads
    scale = dim**-0.5
    rows_max = _key_rows(page_size, dim)
    assert rows_max == page_size, "a tile must cover a whole page"
    assert dim in (64, 128) and page_size % _SIMD_SUB == 0
    kv = T.dynamic("kv")
    neg = -3.0e38

    @T.prim_func
    def main(
        Q: T.Tensor((batch, seqlen_q, heads, dim), dtype),
        K: T.Tensor((kv, heads, dim), dtype),
        V: T.Tensor((kv, heads, dim), dtype),
        Lens: T.Tensor((batch,), "int32"),
        Table: T.Tensor((batch, max_pages), "int32"),
        PartMax: T.Tensor((works, n_splits), "float32"),
        PartSum: T.Tensor((works, n_splits), "float32"),
        PartAcc: T.Tensor((works, n_splits, dim), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            k_ub_a = T.alloc_shared((page_size, dim), dtype)
            k_ub_b = T.alloc_shared((page_size, dim), dtype)
            v_ub_a = T.alloc_shared((page_size, dim), dtype)
            v_ub_b = T.alloc_shared((page_size, dim), dtype)
            q16 = T.alloc_shared((dim + 64,), dtype)
            acc_ub = T.alloc_shared((dim,), "float32")
            st_ub = T.alloc_shared((16,), "float32")  # [0] running max, [8] running sum
            if dim == 64:
                # Staged broadcast scores: pass-1 writes 64 fp32 per key row,
                # pass-2 reloads them instead of replaying QK.
                s_ub = T.alloc_shared((_SIMD_SUB, dim), "float32")
            total = works * n_splits
            for step in T.serial(T.ceildiv(total, blocks)):
                t = step * blocks + bx
                if t < total:
                    work = t // n_splits
                    split = t % n_splits
                    head = work % heads
                    query = work // heads % seqlen_q
                    request = work // (heads * seqlen_q)
                    length = Lens[request]
                    if is_causal:
                        length = length - seqlen_q + 1 + query
                    pages = T.ceildiv(length, page_size)
                    ppb = T.ceildiv(pages, n_splits)
                    first_page = split * ppb
                    last_page = T.min(first_page + ppb, pages)
                    st_ub[0] = T.float32(neg)
                    st_ub[8] = T.float32(0.0)
                    # Zero the accumulator without mixing in SimtVF: a tiny SimdVF keeps
                    # the whole kernel in one compute engine.
                    with T.SimdVF():
                        z = T.simd.pset(32)
                        T.simd.vsts(acc_ub[0], T.simd.vdup(T.float32(0.0), "float32"), z)
                        if dim == 128:
                            T.simd.vsts(acc_ub[64], T.simd.vdup(T.float32(0.0), "float32"), z)
                    if first_page < last_page:
                        # Prologue: page `first_page` lands in parity A. Later pages are
                        # prefetched into the idle parity while the active one reduces, so
                        # the K/V DMA overlaps the SIMD compute.
                        first0 = first_page * page_size
                        rows0 = T.min(page_size, length - first0)
                        slot0 = Table[request, first_page] * page_size
                        T.assume(slot0 >= 0)
                        T.copy(K[slot0 : slot0 + rows0, head, :], k_ub_a[:rows0, :])
                        T.copy(V[slot0 : slot0 + rows0, head, :], v_ub_a[:rows0, :])
                        T.copy(Q[request, query, head, :], q16[:dim])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        for page in T.serial(last_page - first_page):
                            pg = first_page + page
                            first = pg * page_size
                            rows = T.min(page_size, length - first)
                            even = page % 2
                            # Static parity prefetch: page+1 goes into the idle buffer.
                            if page + 1 < last_page:
                                pg1 = pg + 1
                                first1 = pg1 * page_size
                                rows1 = T.min(page_size, length - first1)
                                slot1 = Table[request, pg1] * page_size
                                T.assume(slot1 >= 0)
                                if even == 0:
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_b[:rows1, :])
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_b[:rows1, :])
                                else:
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_a[:rows1, :])
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_a[:rows1, :])
                            if even == 0:
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    one = T.simd.pset(32, "PAT_VL1")
                                    if dim == 64:
                                        qa, _qb = T.simd.vintlv(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=0),
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=1),
                                        )
                                        qv = T.simd.vmuls(qa, T.float32(scale), mask)
                                    else:
                                        qe = T.simd.vmuls(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=0),
                                            T.float32(scale), mask)
                                        qo = T.simd.vmuls(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=1),
                                            T.float32(scale), mask)
                                    a0 = T.simd.alloc_local(1, "float32")
                                    a1 = T.simd.alloc_local(1, "float32")
                                    mv = T.simd.alloc_local(1, "float32")
                                    lv = T.simd.alloc_local(1, "float32")
                                    oldm = T.simd.alloc_local(1, "float32")
                                    if dim == 64:
                                        mx = T.simd.alloc_local(1, "float32")
                                        ps = T.simd.alloc_local(1, "float32")
                                    a0[0] = T.simd.vld(acc_ub[0])
                                    if dim == 128:
                                        a1[0] = T.simd.vld(acc_ub[64])
                                    else:
                                        a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                                    mv[0] = T.simd.vld(st_ub[0], dist="BRC_B32")
                                    lv[0] = T.simd.vld(st_ub[8], dist="BRC_B32")
                                    for sb in T.serial(T.ceildiv(rows, _SIMD_SUB)):
                                        base = sb * _SIMD_SUB
                                        valid = T.min(_SIMD_SUB, rows - base)
                                        oldm[0] = mv[0]
                                        # ---- pass 1: fold this sub-block into the running max.
                                        if dim == 64:
                                            if valid == _SIMD_SUB:
                                                for r2 in T.serial(_SIMD_SUB // 2):
                                                    packed = T.simd.vld(k_ub_a[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    sa = T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(va, qv, mask), mask), mask)
                                                    sbv = T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(vb, qv, mask), mask), mask)
                                                    T.simd.vsts(s_ub[r2 * 2, 0], sa, mask)
                                                    T.simd.vsts(s_ub[r2 * 2 + 1, 0], sbv, mask)
                                                    mx[0] = T.simd.vmax(sa, sbv, mask)
                                                    mv[0] = T.simd.vmax(mv[0], mx[0], mask)
                                            else:
                                                for r2 in T.serial(T.ceildiv(valid, 2)):
                                                    packed = T.simd.vld(k_ub_a[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    mv[0] = T.simd.vmax(
                                                        mv[0],
                                                        T.simd.vdupv(T.simd.vcadd(
                                                            T.simd.vmul(va, qv, mask), mask), mask),
                                                        mask)
                                                    if r2 * 2 + 1 < valid:
                                                        mv[0] = T.simd.vmax(
                                                            mv[0],
                                                            T.simd.vdupv(T.simd.vcadd(
                                                                T.simd.vmul(vb, qv, mask), mask), mask),
                                                            mask)
                                        else:
                                            for r in T.serial(valid):
                                                packed = T.simd.vld(k_ub_a[base + r, 0])
                                                prod = T.simd.vadd(
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=0),
                                                                qe, mask),
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=1),
                                                                qo, mask), mask)
                                                mv[0] = T.simd.vmax(
                                                    mv[0],
                                                    T.simd.vdupv(T.simd.vcadd(prod, mask), mask),
                                                    mask)
                                        # ---- one rescale per sub-block
                                        alpha = T.simd.vexp(T.simd.vsub(oldm[0], mv[0], mask), mask)
                                        lv[0] = T.simd.vmul(lv[0], alpha, mask)
                                        a0[0] = T.simd.vmul(a0[0], alpha, mask)
                                        if dim == 128:
                                            a1[0] = T.simd.vmul(a1[0], alpha, mask)
                                        # ---- pass 2: exp + PV; the probability is an all-lane
                                        # vector, so PV is a plain vector multiply-accumulate.
                                        if dim == 64:
                                            if valid == _SIMD_SUB:
                                                for r2 in T.serial(_SIMD_SUB // 2):
                                                    sa = T.simd.vld(s_ub[r2 * 2, 0])
                                                    sbv = T.simd.vld(s_ub[r2 * 2 + 1, 0])
                                                    pa = T.simd.vexpdif(sa, mv[0], mask)
                                                    pb = T.simd.vexpdif(sbv, mv[0], mask)
                                                    ps[0] = T.simd.vadd(pa, pb, mask)
                                                    lv[0] = T.simd.vadd(lv[0], ps[0], mask)
                                                    packedv = T.simd.vld(v_ub_a[base + r2 * 2, 0])
                                                    vva, vvb = T.simd.vintlv(
                                                        T.simd.vcvt(packedv, "float32", part=0),
                                                        T.simd.vcvt(packedv, "float32", part=1),
                                                    )
                                                    T.simd.vmula(a0[0], vva, pa, mask)
                                                    T.simd.vmula(a0[0], vvb, pb, mask)
                                            else:
                                                for r2 in T.serial(T.ceildiv(valid, 2)):
                                                    packed = T.simd.vld(k_ub_a[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    pa = T.simd.vexpdif(
                                                        T.simd.vdupv(T.simd.vcadd(
                                                            T.simd.vmul(va, qv, mask), mask), mask),
                                                        mv[0], mask)
                                                    lv[0] = T.simd.vadd(lv[0], pa, mask)
                                                    packedv = T.simd.vld(v_ub_a[base + r2 * 2, 0])
                                                    vva, vvb = T.simd.vintlv(
                                                        T.simd.vcvt(packedv, "float32", part=0),
                                                        T.simd.vcvt(packedv, "float32", part=1),
                                                    )
                                                    T.simd.vmula(a0[0], vva, pa, mask)
                                                    if r2 * 2 + 1 < valid:
                                                        pb = T.simd.vexpdif(
                                                            T.simd.vdupv(T.simd.vcadd(
                                                                T.simd.vmul(vb, qv, mask), mask), mask),
                                                            mv[0], mask)
                                                        lv[0] = T.simd.vadd(lv[0], pb, mask)
                                                        T.simd.vmula(a0[0], vvb, pb, mask)
                                        else:
                                            for r in T.serial(valid):
                                                packed = T.simd.vld(k_ub_a[base + r, 0])
                                                prod = T.simd.vadd(
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=0),
                                                                qe, mask),
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=1),
                                                                qo, mask), mask)
                                                p = T.simd.vexpdif(
                                                    T.simd.vdupv(T.simd.vcadd(prod, mask), mask),
                                                    mv[0], mask)
                                                lv[0] = T.simd.vadd(lv[0], p, mask)
                                                packedv = T.simd.vld(v_ub_a[base + r, 0])
                                                T.simd.vmula(a0[0],
                                                             T.simd.vcvt(packedv, "float32", part=0),
                                                             p, mask)
                                                T.simd.vmula(a1[0],
                                                             T.simd.vcvt(packedv, "float32", part=1),
                                                             p, mask)
                                    T.simd.vsts(acc_ub[0], a0[0], mask)
                                    if dim == 128:
                                        T.simd.vsts(acc_ub[64], a1[0], mask)
                                    T.simd.vsts(st_ub[0], mv[0], one, extent=1)
                                    T.simd.vsts(st_ub[8], lv[0], one, extent=1)
                            else:
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    one = T.simd.pset(32, "PAT_VL1")
                                    if dim == 64:
                                        qa, _qb = T.simd.vintlv(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=0),
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=1),
                                        )
                                        qv = T.simd.vmuls(qa, T.float32(scale), mask)
                                    else:
                                        qe = T.simd.vmuls(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=0),
                                            T.float32(scale), mask)
                                        qo = T.simd.vmuls(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=1),
                                            T.float32(scale), mask)
                                    a0 = T.simd.alloc_local(1, "float32")
                                    a1 = T.simd.alloc_local(1, "float32")
                                    mv = T.simd.alloc_local(1, "float32")
                                    lv = T.simd.alloc_local(1, "float32")
                                    oldm = T.simd.alloc_local(1, "float32")
                                    if dim == 64:
                                        mx = T.simd.alloc_local(1, "float32")
                                        ps = T.simd.alloc_local(1, "float32")
                                    a0[0] = T.simd.vld(acc_ub[0])
                                    if dim == 128:
                                        a1[0] = T.simd.vld(acc_ub[64])
                                    else:
                                        a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                                    mv[0] = T.simd.vld(st_ub[0], dist="BRC_B32")
                                    lv[0] = T.simd.vld(st_ub[8], dist="BRC_B32")
                                    for sb in T.serial(T.ceildiv(rows, _SIMD_SUB)):
                                        base = sb * _SIMD_SUB
                                        valid = T.min(_SIMD_SUB, rows - base)
                                        oldm[0] = mv[0]
                                        # ---- pass 1: fold this sub-block into the running max.
                                        if dim == 64:
                                            if valid == _SIMD_SUB:
                                                for r2 in T.serial(_SIMD_SUB // 2):
                                                    packed = T.simd.vld(k_ub_b[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    sa = T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(va, qv, mask), mask), mask)
                                                    sbv = T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(vb, qv, mask), mask), mask)
                                                    T.simd.vsts(s_ub[r2 * 2, 0], sa, mask)
                                                    T.simd.vsts(s_ub[r2 * 2 + 1, 0], sbv, mask)
                                                    mx[0] = T.simd.vmax(sa, sbv, mask)
                                                    mv[0] = T.simd.vmax(mv[0], mx[0], mask)
                                            else:
                                                for r2 in T.serial(T.ceildiv(valid, 2)):
                                                    packed = T.simd.vld(k_ub_b[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    mv[0] = T.simd.vmax(
                                                        mv[0],
                                                        T.simd.vdupv(T.simd.vcadd(
                                                            T.simd.vmul(va, qv, mask), mask), mask),
                                                        mask)
                                                    if r2 * 2 + 1 < valid:
                                                        mv[0] = T.simd.vmax(
                                                            mv[0],
                                                            T.simd.vdupv(T.simd.vcadd(
                                                                T.simd.vmul(vb, qv, mask), mask), mask),
                                                            mask)
                                        else:
                                            for r in T.serial(valid):
                                                packed = T.simd.vld(k_ub_b[base + r, 0])
                                                prod = T.simd.vadd(
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=0),
                                                                qe, mask),
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=1),
                                                                qo, mask), mask)
                                                mv[0] = T.simd.vmax(
                                                    mv[0],
                                                    T.simd.vdupv(T.simd.vcadd(prod, mask), mask),
                                                    mask)
                                        # ---- one rescale per sub-block
                                        alpha = T.simd.vexp(T.simd.vsub(oldm[0], mv[0], mask), mask)
                                        lv[0] = T.simd.vmul(lv[0], alpha, mask)
                                        a0[0] = T.simd.vmul(a0[0], alpha, mask)
                                        if dim == 128:
                                            a1[0] = T.simd.vmul(a1[0], alpha, mask)
                                        # ---- pass 2: exp + PV; the probability is an all-lane
                                        # vector, so PV is a plain vector multiply-accumulate.
                                        if dim == 64:
                                            if valid == _SIMD_SUB:
                                                for r2 in T.serial(_SIMD_SUB // 2):
                                                    sa = T.simd.vld(s_ub[r2 * 2, 0])
                                                    sbv = T.simd.vld(s_ub[r2 * 2 + 1, 0])
                                                    pa = T.simd.vexpdif(sa, mv[0], mask)
                                                    pb = T.simd.vexpdif(sbv, mv[0], mask)
                                                    ps[0] = T.simd.vadd(pa, pb, mask)
                                                    lv[0] = T.simd.vadd(lv[0], ps[0], mask)
                                                    packedv = T.simd.vld(v_ub_b[base + r2 * 2, 0])
                                                    vva, vvb = T.simd.vintlv(
                                                        T.simd.vcvt(packedv, "float32", part=0),
                                                        T.simd.vcvt(packedv, "float32", part=1),
                                                    )
                                                    T.simd.vmula(a0[0], vva, pa, mask)
                                                    T.simd.vmula(a0[0], vvb, pb, mask)
                                            else:
                                                for r2 in T.serial(T.ceildiv(valid, 2)):
                                                    packed = T.simd.vld(k_ub_b[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    pa = T.simd.vexpdif(
                                                        T.simd.vdupv(T.simd.vcadd(
                                                            T.simd.vmul(va, qv, mask), mask), mask),
                                                        mv[0], mask)
                                                    lv[0] = T.simd.vadd(lv[0], pa, mask)
                                                    packedv = T.simd.vld(v_ub_b[base + r2 * 2, 0])
                                                    vva, vvb = T.simd.vintlv(
                                                        T.simd.vcvt(packedv, "float32", part=0),
                                                        T.simd.vcvt(packedv, "float32", part=1),
                                                    )
                                                    T.simd.vmula(a0[0], vva, pa, mask)
                                                    if r2 * 2 + 1 < valid:
                                                        pb = T.simd.vexpdif(
                                                            T.simd.vdupv(T.simd.vcadd(
                                                                T.simd.vmul(vb, qv, mask), mask), mask),
                                                            mv[0], mask)
                                                        lv[0] = T.simd.vadd(lv[0], pb, mask)
                                                        T.simd.vmula(a0[0], vvb, pb, mask)
                                        else:
                                            for r in T.serial(valid):
                                                packed = T.simd.vld(k_ub_b[base + r, 0])
                                                prod = T.simd.vadd(
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=0),
                                                                qe, mask),
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=1),
                                                                qo, mask), mask)
                                                p = T.simd.vexpdif(
                                                    T.simd.vdupv(T.simd.vcadd(prod, mask), mask),
                                                    mv[0], mask)
                                                lv[0] = T.simd.vadd(lv[0], p, mask)
                                                packedv = T.simd.vld(v_ub_b[base + r, 0])
                                                T.simd.vmula(a0[0],
                                                             T.simd.vcvt(packedv, "float32", part=0),
                                                             p, mask)
                                                T.simd.vmula(a1[0],
                                                             T.simd.vcvt(packedv, "float32", part=1),
                                                             p, mask)
                                    T.simd.vsts(acc_ub[0], a0[0], mask)
                                    if dim == 128:
                                        T.simd.vsts(acc_ub[64], a1[0], mask)
                                    T.simd.vsts(st_ub[0], mv[0], one, extent=1)
                                    T.simd.vsts(st_ub[8], lv[0], one, extent=1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                    PartMax[work, split] = st_ub[0]
                    PartSum[work, split] = st_ub[8]
                    T.ascend_pipe_barrier("PIPE_ALL")
                    if dim == 128:
                        # a0/a1 hold even/odd dimensions; interleave them back to the
                        # natural (0..63, 64..127) order the combine kernel reads.
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            va, vb = T.simd.vintlv(T.simd.vld(acc_ub[0]),
                                                   T.simd.vld(acc_ub[64]))
                            T.simd.vsts(acc_ub[0], va, mask)
                            T.simd.vsts(acc_ub[64], vb, mask)
                        T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(acc_ub, PartAcc[work, split, :], l2_cache_ctrl="NORMAL_FV")
                    T.ascend_pipe_barrier("PIPE_ALL")

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=64)
def _build_simd(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int,
):
    """Native-SIMD split-K main kernel (dim in {64, 128}, page_size multiple of 64).

    Per page, K and V are staged in their natural layout. Each 64-key sub-block runs two
    register-resident passes over the key rows:

    * pass 1 recomputes QK and folds every score into the running max. QK uses ``vld``
      (two rows for D=64, one for D=128), ``vcvt`` of the even/odd lanes to fp32, and for
      D=64 ``vintlv`` back to two natural-order rows; the dot is ``vmul`` + ``vcadd``,
      then ``vdupv`` broadcasts the scalar for ``vmax``. No score is written to memory.
    * one rescale per sub-block: ``alpha = exp(m_old - m_new)`` applied to the running sum
      and accumulator.
    * pass 2 recomputes QK, makes ``p = exp(s - m_new)`` an all-lane vector with
      ``vexpdif``, adds it to the running sum, and accumulates ``p * V_row`` with
      ``vmula``. Because ``p`` is a full vector, PV needs no broadcast load and no
      probability staging.

    This two-pass form removes the old 64 one-lane ``vsts`` + 64 scalar slot-to-score
    moves (measured at 81-86% of QK wall time) and every ``mem_bar`` from the compute
    path; the replayed QK is cheap relative to the scalar compaction it replaces. Rows
    past ``length`` are skipped by the runtime loop bound, so unread NaN cache rows never
    enter a score.

    The running max/sum/accumulator persist across pages in UB (the compiler keeps
    ``alloc_local`` registers inside one SimdVF region), and each split writes the
    unnormalised partial statistics that ``_build_combine`` consumes.
    """
    works = batch * seqlen_q * heads
    scale = dim**-0.5
    rows_max = _key_rows(page_size, dim)
    assert rows_max == page_size, "a tile must cover a whole page"
    assert dim in (64, 128) and page_size % _SIMD_SUB == 0
    kv = T.dynamic("kv")
    neg = -3.0e38

    @T.prim_func
    def main(
        Q: T.Tensor((batch, seqlen_q, heads, dim), dtype),
        K: T.Tensor((kv, heads, dim), dtype),
        V: T.Tensor((kv, heads, dim), dtype),
        Lens: T.Tensor((batch,), "int32"),
        Table: T.Tensor((batch, max_pages), "int32"),
        O: T.Tensor((batch, seqlen_q, heads, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            k_ub_a = T.alloc_shared((page_size, dim), dtype)
            k_ub_b = T.alloc_shared((page_size, dim), dtype)
            v_ub_a = T.alloc_shared((page_size, dim), dtype)
            v_ub_b = T.alloc_shared((page_size, dim), dtype)
            q16 = T.alloc_shared((dim + 64,), dtype)
            acc_ub = T.alloc_shared((dim,), "float32")
            st_ub = T.alloc_shared((16,), "float32")  # [0] running max, [8] running sum
            # Staged broadcast scores: pass-1 writes one 64-lane fp32 vector per
            # key row, pass-2 reloads it instead of replaying QK.
            s_ub = T.alloc_shared((_SIMD_SUB, _LANES), "float32")
            o_raw = T.alloc_shared((dim,), dtype)
            total = works
            for step in T.serial(T.ceildiv(total, blocks)):
                t = step * blocks + bx
                if t < total:
                    work = t

                    head = work % heads
                    query = work // heads % seqlen_q
                    request = work // (heads * seqlen_q)
                    length = Lens[request]
                    if is_causal:
                        length = length - seqlen_q + 1 + query
                    pages = T.ceildiv(length, page_size)
                    first_page = 0
                    last_page = pages
                    st_ub[0] = T.float32(neg)
                    st_ub[8] = T.float32(0.0)
                    # Zero the accumulator without mixing in SimtVF: a tiny SimdVF keeps
                    # the whole kernel in one compute engine.
                    with T.SimdVF():
                        z = T.simd.pset(32)
                        T.simd.vsts(acc_ub[0], T.simd.vdup(T.float32(0.0), "float32"), z)
                        if dim == 128:
                            T.simd.vsts(acc_ub[64], T.simd.vdup(T.float32(0.0), "float32"), z)
                    if first_page < last_page:
                        # Prologue: page `first_page` lands in parity A. Later pages are
                        # prefetched into the idle parity while the active one reduces, so
                        # the K/V DMA overlaps the SIMD compute.
                        first0 = first_page * page_size
                        rows0 = T.min(page_size, length - first0)
                        slot0 = Table[request, first_page] * page_size
                        T.assume(slot0 >= 0)
                        T.copy(K[slot0 : slot0 + rows0, head, :], k_ub_a[:rows0, :])
                        T.copy(V[slot0 : slot0 + rows0, head, :], v_ub_a[:rows0, :])
                        T.copy(Q[request, query, head, :], q16[:dim])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        for page in T.serial(last_page - first_page):
                            pg = first_page + page
                            first = pg * page_size
                            rows = T.min(page_size, length - first)
                            even = page % 2
                            # Static parity prefetch: page+1 goes into the idle buffer.
                            if pg + 1 < last_page:
                                pg1 = pg + 1
                                first1 = pg1 * page_size
                                rows1 = T.min(page_size, length - first1)
                                slot1 = Table[request, pg1] * page_size
                                T.assume(slot1 >= 0)
                                if even == 0:
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_b[:rows1, :])
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_b[:rows1, :])
                                else:
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_a[:rows1, :])
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_a[:rows1, :])
                            if even == 0:
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    one = T.simd.pset(32, "PAT_VL1")
                                    if dim == 64:
                                        qa, _qb = T.simd.vintlv(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=0),
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=1),
                                        )
                                        qv = T.simd.vmuls(qa, T.float32(scale), mask)
                                    else:
                                        qe = T.simd.vmuls(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=0),
                                            T.float32(scale), mask)
                                        qo = T.simd.vmuls(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=1),
                                            T.float32(scale), mask)
                                    a0 = T.simd.alloc_local(1, "float32")
                                    a1 = T.simd.alloc_local(1, "float32")
                                    mv = T.simd.alloc_local(1, "float32")
                                    lv = T.simd.alloc_local(1, "float32")
                                    oldm = T.simd.alloc_local(1, "float32")
                                    if dim == 64:
                                        mx = T.simd.alloc_local(1, "float32")
                                        ps = T.simd.alloc_local(1, "float32")
                                    a0[0] = T.simd.vld(acc_ub[0])
                                    if dim == 128:
                                        a1[0] = T.simd.vld(acc_ub[64])
                                    else:
                                        a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                                    mv[0] = T.simd.vld(st_ub[0], dist="BRC_B32")
                                    lv[0] = T.simd.vld(st_ub[8], dist="BRC_B32")
                                    for sb in T.serial(T.ceildiv(rows, _SIMD_SUB)):
                                        base = sb * _SIMD_SUB
                                        valid = T.min(_SIMD_SUB, rows - base)
                                        oldm[0] = mv[0]
                                        # ---- pass 1: fold this sub-block into the running max.
                                        if dim == 64:
                                            if valid == _SIMD_SUB:
                                                for r2 in T.serial(_SIMD_SUB // 2):
                                                    packed = T.simd.vld(k_ub_a[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    sa = T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(va, qv, mask), mask), mask)
                                                    sbv = T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(vb, qv, mask), mask), mask)
                                                    T.simd.vsts(s_ub[r2 * 2, 0], sa, mask)
                                                    T.simd.vsts(s_ub[r2 * 2 + 1, 0], sbv, mask)
                                                    mx[0] = T.simd.vmax(sa, sbv, mask)
                                                    mv[0] = T.simd.vmax(mv[0], mx[0], mask)
                                            else:
                                                for r2 in T.serial(T.ceildiv(valid, 2)):
                                                    packed = T.simd.vld(k_ub_a[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    mv[0] = T.simd.vmax(
                                                        mv[0],
                                                        T.simd.vdupv(T.simd.vcadd(
                                                            T.simd.vmul(va, qv, mask), mask), mask),
                                                        mask)
                                                    if r2 * 2 + 1 < valid:
                                                        mv[0] = T.simd.vmax(
                                                            mv[0],
                                                            T.simd.vdupv(T.simd.vcadd(
                                                                T.simd.vmul(vb, qv, mask), mask), mask),
                                                            mask)
                                        else:
                                            for r in T.serial(valid):
                                                packed = T.simd.vld(k_ub_a[base + r, 0])
                                                prod = T.simd.vadd(
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=0),
                                                                qe, mask),
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=1),
                                                                qo, mask), mask)
                                                sv = T.simd.vdupv(
                                                    T.simd.vcadd(prod, mask), mask)
                                                mv[0] = T.simd.vmax(mv[0], sv, mask)
                                                T.simd.vsts(s_ub[r, 0], sv, mask)
                                        # ---- one rescale per sub-block
                                        alpha = T.simd.vexp(T.simd.vsub(oldm[0], mv[0], mask), mask)
                                        lv[0] = T.simd.vmul(lv[0], alpha, mask)
                                        a0[0] = T.simd.vmul(a0[0], alpha, mask)
                                        if dim == 128:
                                            a1[0] = T.simd.vmul(a1[0], alpha, mask)
                                        # ---- pass 2: exp + PV; the probability is an all-lane
                                        # vector, so PV is a plain vector multiply-accumulate.
                                        if dim == 64:
                                            if valid == _SIMD_SUB:
                                                for r2 in T.serial(_SIMD_SUB // 2):
                                                    sa = T.simd.vld(s_ub[r2 * 2, 0])
                                                    sbv = T.simd.vld(s_ub[r2 * 2 + 1, 0])
                                                    pa = T.simd.vexpdif(sa, mv[0], mask)
                                                    pb = T.simd.vexpdif(sbv, mv[0], mask)
                                                    ps[0] = T.simd.vadd(pa, pb, mask)
                                                    lv[0] = T.simd.vadd(lv[0], ps[0], mask)
                                                    packedv = T.simd.vld(v_ub_a[base + r2 * 2, 0])
                                                    vva, vvb = T.simd.vintlv(
                                                        T.simd.vcvt(packedv, "float32", part=0),
                                                        T.simd.vcvt(packedv, "float32", part=1),
                                                    )
                                                    T.simd.vmula(a0[0], vva, pa, mask)
                                                    T.simd.vmula(a0[0], vvb, pb, mask)
                                            else:
                                                for r2 in T.serial(T.ceildiv(valid, 2)):
                                                    packed = T.simd.vld(k_ub_a[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    pa = T.simd.vexpdif(
                                                        T.simd.vdupv(T.simd.vcadd(
                                                            T.simd.vmul(va, qv, mask), mask), mask),
                                                        mv[0], mask)
                                                    lv[0] = T.simd.vadd(lv[0], pa, mask)
                                                    packedv = T.simd.vld(v_ub_a[base + r2 * 2, 0])
                                                    vva, vvb = T.simd.vintlv(
                                                        T.simd.vcvt(packedv, "float32", part=0),
                                                        T.simd.vcvt(packedv, "float32", part=1),
                                                    )
                                                    T.simd.vmula(a0[0], vva, pa, mask)
                                                    if r2 * 2 + 1 < valid:
                                                        pb = T.simd.vexpdif(
                                                            T.simd.vdupv(T.simd.vcadd(
                                                                T.simd.vmul(vb, qv, mask), mask), mask),
                                                            mv[0], mask)
                                                        lv[0] = T.simd.vadd(lv[0], pb, mask)
                                                        T.simd.vmula(a0[0], vvb, pb, mask)
                                        else:
                                            for r in T.serial(valid):
                                                p = T.simd.vexpdif(
                                                    T.simd.vld(s_ub[r, 0]), mv[0], mask)
                                                lv[0] = T.simd.vadd(lv[0], p, mask)
                                                packedv = T.simd.vld(v_ub_a[base + r, 0])
                                                T.simd.vmula(a0[0],
                                                             T.simd.vcvt(packedv, "float32", part=0),
                                                             p, mask)
                                                T.simd.vmula(a1[0],
                                                             T.simd.vcvt(packedv, "float32", part=1),
                                                             p, mask)
                                    T.simd.vsts(acc_ub[0], a0[0], mask)
                                    if dim == 128:
                                        T.simd.vsts(acc_ub[64], a1[0], mask)
                                    T.simd.vsts(st_ub[0], mv[0], one, extent=1)
                                    T.simd.vsts(st_ub[8], lv[0], one, extent=1)
                            else:
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    one = T.simd.pset(32, "PAT_VL1")
                                    if dim == 64:
                                        qa, _qb = T.simd.vintlv(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=0),
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=1),
                                        )
                                        qv = T.simd.vmuls(qa, T.float32(scale), mask)
                                    else:
                                        qe = T.simd.vmuls(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=0),
                                            T.float32(scale), mask)
                                        qo = T.simd.vmuls(
                                            T.simd.vcvt(T.simd.vld(q16[0]), "float32", part=1),
                                            T.float32(scale), mask)
                                    a0 = T.simd.alloc_local(1, "float32")
                                    a1 = T.simd.alloc_local(1, "float32")
                                    mv = T.simd.alloc_local(1, "float32")
                                    lv = T.simd.alloc_local(1, "float32")
                                    oldm = T.simd.alloc_local(1, "float32")
                                    if dim == 64:
                                        mx = T.simd.alloc_local(1, "float32")
                                        ps = T.simd.alloc_local(1, "float32")
                                    a0[0] = T.simd.vld(acc_ub[0])
                                    if dim == 128:
                                        a1[0] = T.simd.vld(acc_ub[64])
                                    else:
                                        a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                                    mv[0] = T.simd.vld(st_ub[0], dist="BRC_B32")
                                    lv[0] = T.simd.vld(st_ub[8], dist="BRC_B32")
                                    for sb in T.serial(T.ceildiv(rows, _SIMD_SUB)):
                                        base = sb * _SIMD_SUB
                                        valid = T.min(_SIMD_SUB, rows - base)
                                        oldm[0] = mv[0]
                                        # ---- pass 1: fold this sub-block into the running max.
                                        if dim == 64:
                                            if valid == _SIMD_SUB:
                                                for r2 in T.serial(_SIMD_SUB // 2):
                                                    packed = T.simd.vld(k_ub_b[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    sa = T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(va, qv, mask), mask), mask)
                                                    sbv = T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(vb, qv, mask), mask), mask)
                                                    T.simd.vsts(s_ub[r2 * 2, 0], sa, mask)
                                                    T.simd.vsts(s_ub[r2 * 2 + 1, 0], sbv, mask)
                                                    mx[0] = T.simd.vmax(sa, sbv, mask)
                                                    mv[0] = T.simd.vmax(mv[0], mx[0], mask)
                                            else:
                                                for r2 in T.serial(T.ceildiv(valid, 2)):
                                                    packed = T.simd.vld(k_ub_b[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    mv[0] = T.simd.vmax(
                                                        mv[0],
                                                        T.simd.vdupv(T.simd.vcadd(
                                                            T.simd.vmul(va, qv, mask), mask), mask),
                                                        mask)
                                                    if r2 * 2 + 1 < valid:
                                                        mv[0] = T.simd.vmax(
                                                            mv[0],
                                                            T.simd.vdupv(T.simd.vcadd(
                                                                T.simd.vmul(vb, qv, mask), mask), mask),
                                                            mask)
                                        else:
                                            for r in T.serial(valid):
                                                packed = T.simd.vld(k_ub_b[base + r, 0])
                                                prod = T.simd.vadd(
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=0),
                                                                qe, mask),
                                                    T.simd.vmul(T.simd.vcvt(packed, "float32", part=1),
                                                                qo, mask), mask)
                                                sv = T.simd.vdupv(
                                                    T.simd.vcadd(prod, mask), mask)
                                                mv[0] = T.simd.vmax(mv[0], sv, mask)
                                                T.simd.vsts(s_ub[r, 0], sv, mask)
                                        # ---- one rescale per sub-block
                                        alpha = T.simd.vexp(T.simd.vsub(oldm[0], mv[0], mask), mask)
                                        lv[0] = T.simd.vmul(lv[0], alpha, mask)
                                        a0[0] = T.simd.vmul(a0[0], alpha, mask)
                                        if dim == 128:
                                            a1[0] = T.simd.vmul(a1[0], alpha, mask)
                                        # ---- pass 2: exp + PV; the probability is an all-lane
                                        # vector, so PV is a plain vector multiply-accumulate.
                                        if dim == 64:
                                            if valid == _SIMD_SUB:
                                                for r2 in T.serial(_SIMD_SUB // 2):
                                                    sa = T.simd.vld(s_ub[r2 * 2, 0])
                                                    sbv = T.simd.vld(s_ub[r2 * 2 + 1, 0])
                                                    pa = T.simd.vexpdif(sa, mv[0], mask)
                                                    pb = T.simd.vexpdif(sbv, mv[0], mask)
                                                    ps[0] = T.simd.vadd(pa, pb, mask)
                                                    lv[0] = T.simd.vadd(lv[0], ps[0], mask)
                                                    packedv = T.simd.vld(v_ub_b[base + r2 * 2, 0])
                                                    vva, vvb = T.simd.vintlv(
                                                        T.simd.vcvt(packedv, "float32", part=0),
                                                        T.simd.vcvt(packedv, "float32", part=1),
                                                    )
                                                    T.simd.vmula(a0[0], vva, pa, mask)
                                                    T.simd.vmula(a0[0], vvb, pb, mask)
                                            else:
                                                for r2 in T.serial(T.ceildiv(valid, 2)):
                                                    packed = T.simd.vld(k_ub_b[base + r2 * 2, 0])
                                                    va, vb = T.simd.vintlv(
                                                        T.simd.vcvt(packed, "float32", part=0),
                                                        T.simd.vcvt(packed, "float32", part=1),
                                                    )
                                                    pa = T.simd.vexpdif(
                                                        T.simd.vdupv(T.simd.vcadd(
                                                            T.simd.vmul(va, qv, mask), mask), mask),
                                                        mv[0], mask)
                                                    lv[0] = T.simd.vadd(lv[0], pa, mask)
                                                    packedv = T.simd.vld(v_ub_b[base + r2 * 2, 0])
                                                    vva, vvb = T.simd.vintlv(
                                                        T.simd.vcvt(packedv, "float32", part=0),
                                                        T.simd.vcvt(packedv, "float32", part=1),
                                                    )
                                                    T.simd.vmula(a0[0], vva, pa, mask)
                                                    if r2 * 2 + 1 < valid:
                                                        pb = T.simd.vexpdif(
                                                            T.simd.vdupv(T.simd.vcadd(
                                                                T.simd.vmul(vb, qv, mask), mask), mask),
                                                            mv[0], mask)
                                                        lv[0] = T.simd.vadd(lv[0], pb, mask)
                                                        T.simd.vmula(a0[0], vvb, pb, mask)
                                        else:
                                            for r in T.serial(valid):
                                                p = T.simd.vexpdif(
                                                    T.simd.vld(s_ub[r, 0]), mv[0], mask)
                                                lv[0] = T.simd.vadd(lv[0], p, mask)
                                                packedv = T.simd.vld(v_ub_b[base + r, 0])
                                                T.simd.vmula(a0[0],
                                                             T.simd.vcvt(packedv, "float32", part=0),
                                                             p, mask)
                                                T.simd.vmula(a1[0],
                                                             T.simd.vcvt(packedv, "float32", part=1),
                                                             p, mask)
                                    T.simd.vsts(acc_ub[0], a0[0], mask)
                                    if dim == 128:
                                        T.simd.vsts(acc_ub[64], a1[0], mask)
                                    T.simd.vsts(st_ub[0], mv[0], one, extent=1)
                                    T.simd.vsts(st_ub[8], lv[0], one, extent=1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                    if first_page < last_page:
                        T.ascend_pipe_barrier("PIPE_ALL")
                        if dim == 128:
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                va, vb = T.simd.vintlv(T.simd.vld(acc_ub[0]), T.simd.vld(acc_ub[64]))
                                T.simd.vsts(acc_ub[0], va, mask)
                                T.simd.vsts(acc_ub[64], vb, mask)
                            T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            inv = T.simd.vdiv(
                                T.simd.vdup(T.float32(1.0), "float32"),
                                T.simd.vld(st_ub[8], dist="BRC_B32"),
                                mask,
                            )
                            out0 = T.simd.vcvt(
                                T.simd.vmul(T.simd.vld(acc_ub[0]), inv, mask), dtype, mask, sat=False
                            )
                            T.simd.vsts(o_raw[0], out0, mask, dist="PK_B32")
                            if dim == 128:
                                out1 = T.simd.vcvt(
                                    T.simd.vmul(T.simd.vld(acc_ub[64]), inv, mask), dtype, mask, sat=False
                                )
                                T.simd.vsts(o_raw[64], out1, mask, dist="PK_B32")
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(o_raw[:dim], O[request, query, head, :])
                    else:
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            zero = T.simd.vcvt(
                                T.simd.vdup(T.float32(0.0), "float32"), dtype, mask, sat=False
                            )
                            T.simd.vsts(o_raw[0], zero, mask, dist="PK_B32")
                            if dim == 128:
                                T.simd.vsts(o_raw[64], zero, mask, dist="PK_B32")
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(o_raw[:dim], O[request, query, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[5])



@functools.lru_cache(maxsize=64)
def _build_simd_g2(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int,
):
    """Single-kernel adjacent-2-head SIMD decode (D=64, page<=128, heads even).

    One work item owns heads (h0, h0+1).  A 256 B ``vld`` of the staged K/V row
    yields both heads through one ``vintlv``; the two heads run independent
    register chains and never take the G=1 pair guard.  The epilogue normalises
    each head in UB and writes both output rows (store policy 4).
    """
    assert dim == 64 and page_size % _SIMD_SUB == 0 and heads % 2 == 0
    works = batch * seqlen_q * heads
    works_g2 = works // 2
    tile = min(page_size, 128)
    subs_per_page = page_size // tile
    scale = dim**-0.5
    rows_max = _key_rows(page_size, dim)
    assert rows_max == page_size, "a tile must cover a whole page"
    kv = T.dynamic("kv")
    neg = -3.0e38

    @T.prim_func
    def main(
        Q: T.Tensor((batch, seqlen_q, heads, dim), dtype),
        K: T.Tensor((kv, heads, dim), dtype),
        V: T.Tensor((kv, heads, dim), dtype),
        Lens: T.Tensor((batch,), "int32"),
        Table: T.Tensor((batch, max_pages), "int32"),
        O: T.Tensor((batch, seqlen_q, heads, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            if tile < page_size:
                T.annotate_unlimit_memory("shared")
            k_ub_a = T.alloc_shared((tile, 2, dim), dtype)
            k_ub_b = T.alloc_shared((tile, 2, dim), dtype)
            v_ub_a = T.alloc_shared((tile, 2, dim), dtype)
            v_ub_b = T.alloc_shared((tile, 2, dim), dtype)
            q16 = T.alloc_shared((2, dim), dtype)
            acc_ub = T.alloc_shared((2, dim), "float32")
            st_ub = T.alloc_shared((32,), "float32")
            o_raw = T.alloc_shared((2, dim), dtype)
            total = works_g2
            for step in T.serial(T.ceildiv(total, blocks)):
                t = step * blocks + bx
                if t < total:
                    work = t
                    hp = work % (heads // 2)
                    query = work // (heads // 2) % seqlen_q
                    request = work // ((heads // 2) * seqlen_q)
                    h0 = hp * 2
                    length = Lens[request]
                    if is_causal:
                        length = length - seqlen_q + 1 + query
                    subs = T.ceildiv(length, tile)
                    st_ub[0] = T.float32(neg)
                    st_ub[8] = T.float32(0.0)
                    st_ub[16] = T.float32(neg)
                    st_ub[24] = T.float32(0.0)
                    with T.SimdVF():
                        z = T.simd.pset(32)
                        T.simd.vsts(acc_ub[0, 0], T.simd.vdup(T.float32(0.0), "float32"), z)
                        T.simd.vsts(acc_ub[1, 0], T.simd.vdup(T.float32(0.0), "float32"), z)
                    if length > 0:
                        rows0 = T.min(tile, length)
                        slot0 = Table[request, 0] * page_size
                        T.assume(slot0 >= 0)
                        T.copy(K[slot0 : slot0 + rows0, h0 : h0 + 2, :], k_ub_a[:rows0, :, :])
                        T.copy(V[slot0 : slot0 + rows0, h0 : h0 + 2, :], v_ub_a[:rows0, :, :])
                        T.copy(Q[request, query, h0 : h0 + 2, :], q16)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        for sp in T.serial(subs):
                            first = sp * tile
                            rows = T.min(tile, length - first)
                            even = sp % 2
                            if sp + 1 < subs:
                                pg1 = sp + 1
                                first1 = pg1 * tile
                                rows1 = T.min(tile, length - first1)
                                slot1 = (Table[request, pg1 // subs_per_page] * page_size
                                         + (pg1 % subs_per_page) * tile)
                                T.assume(slot1 >= 0)
                                if even == 0:
                                    T.copy(K[slot1 : slot1 + rows1, h0 : h0 + 2, :], k_ub_b[:rows1, :, :])
                                    T.copy(V[slot1 : slot1 + rows1, h0 : h0 + 2, :], v_ub_b[:rows1, :, :])
                                else:
                                    T.copy(K[slot1 : slot1 + rows1, h0 : h0 + 2, :], k_ub_a[:rows1, :, :])
                                    T.copy(V[slot1 : slot1 + rows1, h0 : h0 + 2, :], v_ub_a[:rows1, :, :])
                            if even == 0:
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    one = T.simd.pset(32, "PAT_VL1")
                                    qp = T.simd.vld(q16[0, 0])
                                    qa, qb = T.simd.vintlv(
                                        T.simd.vcvt(qp, "float32", part=0),
                                        T.simd.vcvt(qp, "float32", part=1),
                                    )
                                    qv0 = T.simd.vmuls(qa, T.float32(scale), mask)
                                    qv1 = T.simd.vmuls(qb, T.float32(scale), mask)
                                    a0 = T.simd.alloc_local(1, "float32")
                                    a1 = T.simd.alloc_local(1, "float32")
                                    mv0 = T.simd.alloc_local(1, "float32")
                                    mv1 = T.simd.alloc_local(1, "float32")
                                    lv0 = T.simd.alloc_local(1, "float32")
                                    lv1 = T.simd.alloc_local(1, "float32")
                                    oldm0 = T.simd.alloc_local(1, "float32")
                                    oldm1 = T.simd.alloc_local(1, "float32")
                                    a0[0] = T.simd.vld(acc_ub[0, 0])
                                    a1[0] = T.simd.vld(acc_ub[1, 0])
                                    mv0[0] = T.simd.vld(st_ub[0], dist="BRC_B32")
                                    lv0[0] = T.simd.vld(st_ub[8], dist="BRC_B32")
                                    mv1[0] = T.simd.vld(st_ub[16], dist="BRC_B32")
                                    lv1[0] = T.simd.vld(st_ub[24], dist="BRC_B32")
                                    for sb in T.serial(T.ceildiv(rows, _SIMD_SUB)):
                                        base = sb * _SIMD_SUB
                                        valid = T.min(_SIMD_SUB, rows - base)
                                        oldm0[0] = mv0[0]
                                        oldm1[0] = mv1[0]
                                        if valid == _SIMD_SUB:
                                            for r in T.serial(_SIMD_SUB):
                                                packed = T.simd.vld(k_ub_a[base + r, 0, 0])
                                                k0, k1 = T.simd.vintlv(
                                                    T.simd.vcvt(packed, "float32", part=0),
                                                    T.simd.vcvt(packed, "float32", part=1),
                                                )
                                                mv0[0] = T.simd.vmax(
                                                    mv0[0],
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k0, qv0, mask), mask), mask),
                                                    mask)
                                                mv1[0] = T.simd.vmax(
                                                    mv1[0],
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k1, qv1, mask), mask), mask),
                                                    mask)
                                        else:
                                            for r in T.serial(valid):
                                                packed = T.simd.vld(k_ub_a[base + r, 0, 0])
                                                k0, k1 = T.simd.vintlv(
                                                    T.simd.vcvt(packed, "float32", part=0),
                                                    T.simd.vcvt(packed, "float32", part=1),
                                                )
                                                mv0[0] = T.simd.vmax(
                                                    mv0[0],
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k0, qv0, mask), mask), mask),
                                                    mask)
                                                mv1[0] = T.simd.vmax(
                                                    mv1[0],
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k1, qv1, mask), mask), mask),
                                                    mask)
                                        alpha0 = T.simd.vexp(T.simd.vsub(oldm0[0], mv0[0], mask), mask)
                                        alpha1 = T.simd.vexp(T.simd.vsub(oldm1[0], mv1[0], mask), mask)
                                        lv0[0] = T.simd.vmul(lv0[0], alpha0, mask)
                                        lv1[0] = T.simd.vmul(lv1[0], alpha1, mask)
                                        a0[0] = T.simd.vmul(a0[0], alpha0, mask)
                                        a1[0] = T.simd.vmul(a1[0], alpha1, mask)
                                        if valid == _SIMD_SUB:
                                            for r in T.serial(_SIMD_SUB):
                                                packed = T.simd.vld(k_ub_a[base + r, 0, 0])
                                                k0, k1 = T.simd.vintlv(
                                                    T.simd.vcvt(packed, "float32", part=0),
                                                    T.simd.vcvt(packed, "float32", part=1),
                                                )
                                                p0 = T.simd.vexpdif(
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k0, qv0, mask), mask), mask),
                                                    mv0[0], mask)
                                                p1 = T.simd.vexpdif(
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k1, qv1, mask), mask), mask),
                                                    mv1[0], mask)
                                                lv0[0] = T.simd.vadd(lv0[0], p0, mask)
                                                lv1[0] = T.simd.vadd(lv1[0], p1, mask)
                                                packedv = T.simd.vld(v_ub_a[base + r, 0, 0])
                                                v0, v1 = T.simd.vintlv(
                                                    T.simd.vcvt(packedv, "float32", part=0),
                                                    T.simd.vcvt(packedv, "float32", part=1),
                                                )
                                                T.simd.vmula(a0[0], v0, p0, mask)
                                                T.simd.vmula(a1[0], v1, p1, mask)
                                        else:
                                            for r in T.serial(valid):
                                                packed = T.simd.vld(k_ub_a[base + r, 0, 0])
                                                k0, k1 = T.simd.vintlv(
                                                    T.simd.vcvt(packed, "float32", part=0),
                                                    T.simd.vcvt(packed, "float32", part=1),
                                                )
                                                p0 = T.simd.vexpdif(
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k0, qv0, mask), mask), mask),
                                                    mv0[0], mask)
                                                p1 = T.simd.vexpdif(
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k1, qv1, mask), mask), mask),
                                                    mv1[0], mask)
                                                lv0[0] = T.simd.vadd(lv0[0], p0, mask)
                                                lv1[0] = T.simd.vadd(lv1[0], p1, mask)
                                                packedv = T.simd.vld(v_ub_a[base + r, 0, 0])
                                                v0, v1 = T.simd.vintlv(
                                                    T.simd.vcvt(packedv, "float32", part=0),
                                                    T.simd.vcvt(packedv, "float32", part=1),
                                                )
                                                T.simd.vmula(a0[0], v0, p0, mask)
                                                T.simd.vmula(a1[0], v1, p1, mask)
                                    T.simd.vsts(acc_ub[0, 0], a0[0], mask)
                                    T.simd.vsts(acc_ub[1, 0], a1[0], mask)
                                    T.simd.vsts(st_ub[0], mv0[0], one, extent=1)
                                    T.simd.vsts(st_ub[8], lv0[0], one, extent=1)
                                    T.simd.vsts(st_ub[16], mv1[0], one, extent=1)
                                    T.simd.vsts(st_ub[24], lv1[0], one, extent=1)
                            else:
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    one = T.simd.pset(32, "PAT_VL1")
                                    qp = T.simd.vld(q16[0, 0])
                                    qa, qb = T.simd.vintlv(
                                        T.simd.vcvt(qp, "float32", part=0),
                                        T.simd.vcvt(qp, "float32", part=1),
                                    )
                                    qv0 = T.simd.vmuls(qa, T.float32(scale), mask)
                                    qv1 = T.simd.vmuls(qb, T.float32(scale), mask)
                                    a0 = T.simd.alloc_local(1, "float32")
                                    a1 = T.simd.alloc_local(1, "float32")
                                    mv0 = T.simd.alloc_local(1, "float32")
                                    mv1 = T.simd.alloc_local(1, "float32")
                                    lv0 = T.simd.alloc_local(1, "float32")
                                    lv1 = T.simd.alloc_local(1, "float32")
                                    oldm0 = T.simd.alloc_local(1, "float32")
                                    oldm1 = T.simd.alloc_local(1, "float32")
                                    a0[0] = T.simd.vld(acc_ub[0, 0])
                                    a1[0] = T.simd.vld(acc_ub[1, 0])
                                    mv0[0] = T.simd.vld(st_ub[0], dist="BRC_B32")
                                    lv0[0] = T.simd.vld(st_ub[8], dist="BRC_B32")
                                    mv1[0] = T.simd.vld(st_ub[16], dist="BRC_B32")
                                    lv1[0] = T.simd.vld(st_ub[24], dist="BRC_B32")
                                    for sb in T.serial(T.ceildiv(rows, _SIMD_SUB)):
                                        base = sb * _SIMD_SUB
                                        valid = T.min(_SIMD_SUB, rows - base)
                                        oldm0[0] = mv0[0]
                                        oldm1[0] = mv1[0]
                                        if valid == _SIMD_SUB:
                                            for r in T.serial(_SIMD_SUB):
                                                packed = T.simd.vld(k_ub_b[base + r, 0, 0])
                                                k0, k1 = T.simd.vintlv(
                                                    T.simd.vcvt(packed, "float32", part=0),
                                                    T.simd.vcvt(packed, "float32", part=1),
                                                )
                                                mv0[0] = T.simd.vmax(
                                                    mv0[0],
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k0, qv0, mask), mask), mask),
                                                    mask)
                                                mv1[0] = T.simd.vmax(
                                                    mv1[0],
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k1, qv1, mask), mask), mask),
                                                    mask)
                                        else:
                                            for r in T.serial(valid):
                                                packed = T.simd.vld(k_ub_b[base + r, 0, 0])
                                                k0, k1 = T.simd.vintlv(
                                                    T.simd.vcvt(packed, "float32", part=0),
                                                    T.simd.vcvt(packed, "float32", part=1),
                                                )
                                                mv0[0] = T.simd.vmax(
                                                    mv0[0],
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k0, qv0, mask), mask), mask),
                                                    mask)
                                                mv1[0] = T.simd.vmax(
                                                    mv1[0],
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k1, qv1, mask), mask), mask),
                                                    mask)
                                        alpha0 = T.simd.vexp(T.simd.vsub(oldm0[0], mv0[0], mask), mask)
                                        alpha1 = T.simd.vexp(T.simd.vsub(oldm1[0], mv1[0], mask), mask)
                                        lv0[0] = T.simd.vmul(lv0[0], alpha0, mask)
                                        lv1[0] = T.simd.vmul(lv1[0], alpha1, mask)
                                        a0[0] = T.simd.vmul(a0[0], alpha0, mask)
                                        a1[0] = T.simd.vmul(a1[0], alpha1, mask)
                                        if valid == _SIMD_SUB:
                                            for r in T.serial(_SIMD_SUB):
                                                packed = T.simd.vld(k_ub_b[base + r, 0, 0])
                                                k0, k1 = T.simd.vintlv(
                                                    T.simd.vcvt(packed, "float32", part=0),
                                                    T.simd.vcvt(packed, "float32", part=1),
                                                )
                                                p0 = T.simd.vexpdif(
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k0, qv0, mask), mask), mask),
                                                    mv0[0], mask)
                                                p1 = T.simd.vexpdif(
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k1, qv1, mask), mask), mask),
                                                    mv1[0], mask)
                                                lv0[0] = T.simd.vadd(lv0[0], p0, mask)
                                                lv1[0] = T.simd.vadd(lv1[0], p1, mask)
                                                packedv = T.simd.vld(v_ub_b[base + r, 0, 0])
                                                v0, v1 = T.simd.vintlv(
                                                    T.simd.vcvt(packedv, "float32", part=0),
                                                    T.simd.vcvt(packedv, "float32", part=1),
                                                )
                                                T.simd.vmula(a0[0], v0, p0, mask)
                                                T.simd.vmula(a1[0], v1, p1, mask)
                                        else:
                                            for r in T.serial(valid):
                                                packed = T.simd.vld(k_ub_b[base + r, 0, 0])
                                                k0, k1 = T.simd.vintlv(
                                                    T.simd.vcvt(packed, "float32", part=0),
                                                    T.simd.vcvt(packed, "float32", part=1),
                                                )
                                                p0 = T.simd.vexpdif(
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k0, qv0, mask), mask), mask),
                                                    mv0[0], mask)
                                                p1 = T.simd.vexpdif(
                                                    T.simd.vdupv(T.simd.vcadd(
                                                        T.simd.vmul(k1, qv1, mask), mask), mask),
                                                    mv1[0], mask)
                                                lv0[0] = T.simd.vadd(lv0[0], p0, mask)
                                                lv1[0] = T.simd.vadd(lv1[0], p1, mask)
                                                packedv = T.simd.vld(v_ub_b[base + r, 0, 0])
                                                v0, v1 = T.simd.vintlv(
                                                    T.simd.vcvt(packedv, "float32", part=0),
                                                    T.simd.vcvt(packedv, "float32", part=1),
                                                )
                                                T.simd.vmula(a0[0], v0, p0, mask)
                                                T.simd.vmula(a1[0], v1, p1, mask)
                                    T.simd.vsts(acc_ub[0, 0], a0[0], mask)
                                    T.simd.vsts(acc_ub[1, 0], a1[0], mask)
                                    T.simd.vsts(st_ub[0], mv0[0], one, extent=1)
                                    T.simd.vsts(st_ub[8], lv0[0], one, extent=1)
                                    T.simd.vsts(st_ub[16], mv1[0], one, extent=1)
                                    T.simd.vsts(st_ub[24], lv1[0], one, extent=1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            inv0 = T.simd.vdiv(
                                T.simd.vdup(T.float32(1.0), "float32"),
                                T.simd.vld(st_ub[8], dist="BRC_B32"), mask)
                            inv1 = T.simd.vdiv(
                                T.simd.vdup(T.float32(1.0), "float32"),
                                T.simd.vld(st_ub[24], dist="BRC_B32"), mask)
                            out0 = T.simd.vcvt(
                                T.simd.vmul(T.simd.vld(acc_ub[0, 0]), inv0, mask),
                                dtype, mask, sat=False)
                            out1 = T.simd.vcvt(
                                T.simd.vmul(T.simd.vld(acc_ub[1, 0]), inv1, mask),
                                dtype, mask, sat=False)
                            T.simd.vsts(o_raw[0, 0], out0, mask, dist="PK_B32")
                            T.simd.vsts(o_raw[1, 0], out1, mask, dist="PK_B32")
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(o_raw, O[request, query, h0 : h0 + 2, :])
                    else:
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            zero = T.simd.vcvt(
                                T.simd.vdup(T.float32(0.0), "float32"), dtype, mask, sat=False)
                            T.simd.vsts(o_raw[0, 0], zero, mask, dist="PK_B32")
                            T.simd.vsts(o_raw[1, 0], zero, mask, dist="PK_B32")
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(o_raw, O[request, query, h0 : h0 + 2, :])

    return tilelang.compile(main, target="ascend", out_idx=[5])


@functools.lru_cache(maxsize=64)
def _build_simd_g2_streamk(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int,
):
    """Page-balanced G=2 decode: one contiguous flat slot range per block.

    The flat space is ``works_g2 * slots`` page slots (``slots = max_pages`` times
    the tile sub-pages).  Block ``bx`` owns ``[g_start, g_end)`` so the makespan is
    ``ceil(works_g2 * slots / blocks)`` slots instead of
    ``ceil(works_g2 / blocks) * slots``: for b16 that is 74 slots instead of 80
    (7.5%).  A work that crosses a block boundary is computed in two pieces: the
    piece that contains page 0 writes partial slot 0, the continuation writes
    slot 1, and ``_build_streamk_combine`` merges exactly those boundary works.
    A work that lies inside one block is normalised here and written straight to
    ``O``, so the combine never touches it.

    Per work the schedule matches ``_build_simd_g2`` (one prologue, then
    static-parity prefetch of the next slot), so the balance is the only change.
    ``slots <= per`` holds whenever ``works_g2 >= blocks``: a work then spans at
    most two blocks and each of its two partial slots has exactly one writer.
    """
    assert dim == 64 and page_size % _SIMD_SUB == 0 and heads % 2 == 0
    works = batch * seqlen_q * heads
    works_g2 = works // 2
    pairs = heads // 2
    tile = min(page_size, 128)
    subs_per_page = page_size // tile
    slots = max_pages * subs_per_page
    total = works_g2 * slots
    per = total // blocks
    rem = total % blocks
    assert per >= slots, "stream-K needs at least one whole work per block"
    scale = dim**-0.5
    neg = -3.0e38
    kv = T.dynamic("kv")
    n_splits = 2

    @T.macro
    def _emit_part(PartMax, PartSum, PartAcc, acc_ub, zero_ub, st_ub, work, slot, real):
        """Write one partial: running stats plus the raw or zero accumulator."""
        if real:
            PartMax[work * 2, slot] = st_ub[0]
            PartMax[work * 2 + 1, slot] = st_ub[16]
            PartSum[work * 2, slot] = st_ub[8]
            PartSum[work * 2 + 1, slot] = st_ub[24]
        else:
            PartMax[work * 2, slot] = T.float32(neg)
            PartMax[work * 2 + 1, slot] = T.float32(neg)
            PartSum[work * 2, slot] = T.float32(0.0)
            PartSum[work * 2 + 1, slot] = T.float32(0.0)
        T.ascend_pipe_barrier("PIPE_ALL")
        if real:
            T.copy(acc_ub[0:dim], PartAcc[work * 2, slot, :],
                   l2_cache_ctrl="NORMAL_FV")
            T.copy(acc_ub[dim : 2 * dim], PartAcc[work * 2 + 1, slot, :],
                   l2_cache_ctrl="NORMAL_FV")
        else:
            T.copy(zero_ub, PartAcc[work * 2, slot, :], l2_cache_ctrl="NORMAL_FV")
            T.copy(zero_ub, PartAcc[work * 2 + 1, slot, :],
                   l2_cache_ctrl="NORMAL_FV")

    @T.macro
    def _emit_out(O, o_raw, acc_ub, st_ub, request, query, h0, real):
        """Normalise the two heads and store the final ``O`` row (policy 4)."""
        with T.SimdVF():
            mask = T.simd.pset(32)
            if real:
                inv0 = T.simd.vdiv(
                    T.simd.vdup(T.float32(1.0), "float32"),
                    T.simd.vld(st_ub[8], dist="BRC_B32"), mask)
                inv1 = T.simd.vdiv(
                    T.simd.vdup(T.float32(1.0), "float32"),
                    T.simd.vld(st_ub[24], dist="BRC_B32"), mask)
                out0 = T.simd.vcvt(
                    T.simd.vmul(T.simd.vld(acc_ub[0]), inv0, mask),
                    dtype, mask, sat=False)
                out1 = T.simd.vcvt(
                    T.simd.vmul(T.simd.vld(acc_ub[dim]), inv1, mask),
                    dtype, mask, sat=False)
            else:
                zero = T.simd.vcvt(
                    T.simd.vdup(T.float32(0.0), "float32"), dtype, mask, sat=False)
                out0 = zero
                out1 = zero
            T.simd.vsts(o_raw[0, 0], out0, mask, dist="PK_B32")
            T.simd.vsts(o_raw[1, 0], out1, mask, dist="PK_B32")
        T.ascend_pipe_barrier("PIPE_ALL")
        T.copy(o_raw, O[request, query, h0 : h0 + 2, :])

    @T.macro
    def _emit_tile(q16, acc_ub, st_ub, s_ub, kbuf, vbuf, rows):
        """One 128-row tile: QK max pass, one rescale, exp+PV pass."""
        with T.SimdVF():
            mask = T.simd.pset(32)
            one = T.simd.pset(32, "PAT_VL1")
            qp = T.simd.vld(q16[0, 0])
            qa, qb = T.simd.vintlv(
                T.simd.vcvt(qp, "float32", part=0),
                T.simd.vcvt(qp, "float32", part=1),
            )
            qv0 = T.simd.vmuls(qa, T.float32(scale), mask)
            qv1 = T.simd.vmuls(qb, T.float32(scale), mask)
            a0 = T.simd.alloc_local(1, "float32")
            a1 = T.simd.alloc_local(1, "float32")
            mv0 = T.simd.alloc_local(1, "float32")
            mv1 = T.simd.alloc_local(1, "float32")
            lv0 = T.simd.alloc_local(1, "float32")
            lv1 = T.simd.alloc_local(1, "float32")
            oldm0 = T.simd.alloc_local(1, "float32")
            oldm1 = T.simd.alloc_local(1, "float32")
            a0[0] = T.simd.vld(acc_ub[0])
            a1[0] = T.simd.vld(acc_ub[dim])
            mv0[0] = T.simd.vld(st_ub[0], dist="BRC_B32")
            lv0[0] = T.simd.vld(st_ub[8], dist="BRC_B32")
            mv1[0] = T.simd.vld(st_ub[16], dist="BRC_B32")
            lv1[0] = T.simd.vld(st_ub[24], dist="BRC_B32")
            for sb in T.serial(T.ceildiv(rows, _SIMD_SUB)):
                base = sb * _SIMD_SUB
                valid = T.min(_SIMD_SUB, rows - base)
                oldm0[0] = mv0[0]
                oldm1[0] = mv1[0]
                if valid == _SIMD_SUB:
                    for r in T.serial(_SIMD_SUB):
                        packed = T.simd.vld(kbuf[base + r, 0, 0])
                        k0, k1 = T.simd.vintlv(
                            T.simd.vcvt(packed, "float32", part=0),
                            T.simd.vcvt(packed, "float32", part=1),
                        )
                        sv0 = T.simd.vdupv(T.simd.vcadd(
                            T.simd.vmul(k0, qv0, mask), mask), mask)
                        sv1 = T.simd.vdupv(T.simd.vcadd(
                            T.simd.vmul(k1, qv1, mask), mask), mask)
                        mv0[0] = T.simd.vmax(mv0[0], sv0, mask)
                        mv1[0] = T.simd.vmax(mv1[0], sv1, mask)
                        T.simd.vsts(s_ub[r, 0], sv0, mask)
                        T.simd.vsts(s_ub[_SIMD_SUB + r, 0], sv1, mask)
                else:
                    # A partial sub-block keeps the replay form: the staged copy
                    # is only load-bearing for a full 64-row block (see report).
                    for r in T.serial(valid):
                        packed = T.simd.vld(kbuf[base + r, 0, 0])
                        k0, k1 = T.simd.vintlv(
                            T.simd.vcvt(packed, "float32", part=0),
                            T.simd.vcvt(packed, "float32", part=1),
                        )
                        mv0[0] = T.simd.vmax(
                            mv0[0],
                            T.simd.vdupv(T.simd.vcadd(
                                T.simd.vmul(k0, qv0, mask), mask), mask),
                            mask)
                        mv1[0] = T.simd.vmax(
                            mv1[0],
                            T.simd.vdupv(T.simd.vcadd(
                                T.simd.vmul(k1, qv1, mask), mask), mask),
                            mask)
                alpha0 = T.simd.vexp(T.simd.vsub(oldm0[0], mv0[0], mask), mask)
                alpha1 = T.simd.vexp(T.simd.vsub(oldm1[0], mv1[0], mask), mask)
                lv0[0] = T.simd.vmul(lv0[0], alpha0, mask)
                lv1[0] = T.simd.vmul(lv1[0], alpha1, mask)
                a0[0] = T.simd.vmul(a0[0], alpha0, mask)
                a1[0] = T.simd.vmul(a1[0], alpha1, mask)
                if valid == _SIMD_SUB:
                    for r in T.serial(_SIMD_SUB):
                        p0 = T.simd.vexpdif(T.simd.vld(s_ub[r, 0]), mv0[0], mask)
                        p1 = T.simd.vexpdif(T.simd.vld(s_ub[_SIMD_SUB + r, 0]),
                                            mv1[0], mask)
                        lv0[0] = T.simd.vadd(lv0[0], p0, mask)
                        lv1[0] = T.simd.vadd(lv1[0], p1, mask)
                        packedv = T.simd.vld(vbuf[base + r, 0, 0])
                        v0, v1 = T.simd.vintlv(
                            T.simd.vcvt(packedv, "float32", part=0),
                            T.simd.vcvt(packedv, "float32", part=1),
                        )
                        T.simd.vmula(a0[0], v0, p0, mask)
                        T.simd.vmula(a1[0], v1, p1, mask)
                else:
                    for r in T.serial(valid):
                        packed = T.simd.vld(kbuf[base + r, 0, 0])
                        k0, k1 = T.simd.vintlv(
                            T.simd.vcvt(packed, "float32", part=0),
                            T.simd.vcvt(packed, "float32", part=1),
                        )
                        p0 = T.simd.vexpdif(
                            T.simd.vdupv(T.simd.vcadd(
                                T.simd.vmul(k0, qv0, mask), mask), mask),
                            mv0[0], mask)
                        p1 = T.simd.vexpdif(
                            T.simd.vdupv(T.simd.vcadd(
                                T.simd.vmul(k1, qv1, mask), mask), mask),
                            mv1[0], mask)
                        lv0[0] = T.simd.vadd(lv0[0], p0, mask)
                        lv1[0] = T.simd.vadd(lv1[0], p1, mask)
                        packedv = T.simd.vld(vbuf[base + r, 0, 0])
                        v0, v1 = T.simd.vintlv(
                            T.simd.vcvt(packedv, "float32", part=0),
                            T.simd.vcvt(packedv, "float32", part=1),
                        )
                        T.simd.vmula(a0[0], v0, p0, mask)
                        T.simd.vmula(a1[0], v1, p1, mask)
            T.simd.vsts(acc_ub[0], a0[0], mask)
            T.simd.vsts(acc_ub[dim], a1[0], mask)
            T.simd.vsts(st_ub[0], mv0[0], one, extent=1)
            T.simd.vsts(st_ub[8], lv0[0], one, extent=1)
            T.simd.vsts(st_ub[16], mv1[0], one, extent=1)
            T.simd.vsts(st_ub[24], lv1[0], one, extent=1)

    @T.prim_func
    def main(
        Q: T.Tensor((batch, seqlen_q, heads, dim), dtype),
        K: T.Tensor((kv, heads, dim), dtype),
        V: T.Tensor((kv, heads, dim), dtype),
        Lens: T.Tensor((batch,), "int32"),
        Table: T.Tensor((batch, max_pages), "int32"),
        PartMax: T.Tensor((works, n_splits), "float32"),
        PartSum: T.Tensor((works, n_splits), "float32"),
        PartAcc: T.Tensor((works, n_splits, dim), "float32"),
        O: T.Tensor((batch, seqlen_q, heads, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            k_ub_a = T.alloc_shared((tile, 2, dim), dtype)
            k_ub_b = T.alloc_shared((tile, 2, dim), dtype)
            v_ub_a = T.alloc_shared((tile, 2, dim), dtype)
            v_ub_b = T.alloc_shared((tile, 2, dim), dtype)
            q16 = T.alloc_shared((2, dim), dtype)
            acc_ub = T.alloc_shared((2 * dim,), "float32")
            st_ub = T.alloc_shared((32,), "float32")
            o_raw = T.alloc_shared((2, dim), dtype)
            zero_ub = T.alloc_shared((dim,), "float32")
            s_ub = T.alloc_shared((2 * _SIMD_SUB, dim), "float32")

            with T.SimdVF():
                zz = T.simd.pset(32)
                T.simd.vsts(zero_ub[0], T.simd.vdup(T.float32(0.0), "float32"), zz)
            T.ascend_pipe_barrier("PIPE_ALL")

            g_start = bx * per + T.min(bx, rem)
            n_slots = per + T.Select(bx < rem, 1, 0)
            g_end = g_start + n_slots
            w_lo = g_start // slots
            w_hi = (g_end - 1) // slots
            for i in T.serial(w_hi - w_lo + 1):
                work = w_lo + i
                hp = work % pairs
                query = work // pairs % seqlen_q
                request = work // (pairs * seqlen_q)
                h0 = hp * 2
                first = g_start - work * slots
                last = g_end - work * slots
                fp = T.Select(first > 0, first, 0)
                lp = T.Select(last < slots, last, slots)
                role0 = T.Select(fp == 0, 1, 0)
                role1 = T.Select(lp == slots, 1, 0)
                length = Lens[request]
                if is_causal:
                    length = length - seqlen_q + 1 + query
                pages = T.ceildiv(length, tile)
                f0 = T.min(fp, pages)
                l0 = T.min(lp, pages)
                st_ub[0] = T.float32(neg)
                st_ub[8] = T.float32(0.0)
                st_ub[16] = T.float32(neg)
                st_ub[24] = T.float32(0.0)
                with T.SimdVF():
                    z = T.simd.pset(32)
                    T.simd.vsts(acc_ub[0], T.simd.vdup(T.float32(0.0), "float32"), z)
                    T.simd.vsts(acc_ub[dim], T.simd.vdup(T.float32(0.0), "float32"), z)
                if f0 < l0:
                    rows0 = T.min(tile, length - f0 * tile)
                    slot0 = (Table[request, f0 // subs_per_page] * page_size
                             + (f0 % subs_per_page) * tile)
                    T.assume(slot0 >= 0)
                    T.copy(K[slot0 : slot0 + rows0, h0 : h0 + 2, :], k_ub_a[:rows0, :, :])
                    T.copy(V[slot0 : slot0 + rows0, h0 : h0 + 2, :], v_ub_a[:rows0, :, :])
                    T.copy(Q[request, query, h0 : h0 + 2, :], q16)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    for sp in T.serial(l0 - f0):
                        page = f0 + sp
                        rows = T.min(tile, length - page * tile)
                        even = sp % 2
                        if page + 1 < l0:
                            pg1 = page + 1
                            rows1 = T.min(tile, length - pg1 * tile)
                            slot1 = (Table[request, pg1 // subs_per_page] * page_size
                                     + (pg1 % subs_per_page) * tile)
                            T.assume(slot1 >= 0)
                            if even == 0:
                                T.copy(K[slot1 : slot1 + rows1, h0 : h0 + 2, :],
                                       k_ub_b[:rows1, :, :])
                                T.copy(V[slot1 : slot1 + rows1, h0 : h0 + 2, :],
                                       v_ub_b[:rows1, :, :])
                            else:
                                T.copy(K[slot1 : slot1 + rows1, h0 : h0 + 2, :],
                                       k_ub_a[:rows1, :, :])
                                T.copy(V[slot1 : slot1 + rows1, h0 : h0 + 2, :],
                                       v_ub_a[:rows1, :, :])
                        if even == 0:
                            _emit_tile(q16, acc_ub, st_ub, s_ub, k_ub_a, v_ub_a, rows)
                        else:
                            _emit_tile(q16, acc_ub, st_ub, s_ub, k_ub_b, v_ub_b, rows)
                        T.ascend_pipe_barrier("PIPE_ALL")
                    if role0 == 1:
                        _emit_part(PartMax, PartSum, PartAcc, acc_ub, zero_ub, st_ub, work, 0, True)
                    if role1 == 1:
                        if role0 == 1:
                            _emit_part(PartMax, PartSum, PartAcc, acc_ub, zero_ub, st_ub, work, 1, False)
                        else:
                            _emit_part(PartMax, PartSum, PartAcc, acc_ub, zero_ub, st_ub, work, 1, True)
                    if role0 * role1 == 1:
                        _emit_out(O, o_raw, acc_ub, st_ub, request, query, h0, True)
                else:
                    if role0 == 1:
                        _emit_part(PartMax, PartSum, PartAcc, acc_ub, zero_ub, st_ub, work, 0, False)
                    if role1 == 1:
                        _emit_part(PartMax, PartSum, PartAcc, acc_ub, zero_ub, st_ub, work, 1, False)
                    if role0 * role1 == 1:
                        _emit_out(O, o_raw, acc_ub, st_ub, request, query, h0, False)

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=64)
def _build_streamk_combine(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, dtype: str, blocks: int,
):
    """Merge the two partials of every work that a block boundary cut in half.

    The boundary positions are ``g_start(bx)`` for ``bx in [1, blocks)``; a
    boundary that lands on a page-0 slot cuts nothing, so it is skipped.  Each
    remaining boundary maps to exactly one split work.  Works that lie inside a
    block were normalised by the main kernel and are not touched here.
    """
    works = batch * seqlen_q * heads
    tile = min(page_size, 128)
    slots = max_pages * (page_size // tile)
    total = (works // 2) * slots
    per = total // blocks
    rem = total % blocks
    n_splits = 2

    @T.prim_func
    def main(
        PartMax: T.Tensor((works, n_splits), "float32"),
        PartSum: T.Tensor((works, n_splits), "float32"),
        PartAcc: T.Tensor((works, n_splits, dim), "float32"),
        O: T.Tensor((batch, seqlen_q, heads, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            pacc_ub = T.alloc_shared((2, n_splits, dim), "float32")
            pmax_ub = T.alloc_shared((2, n_splits), "float32")
            psum_ub = T.alloc_shared((2, n_splits), "float32")
            acc_ub = T.alloc_shared((dim,), "float32")
            o_raw = T.alloc_shared((dim,), dtype)
            sc_ub = T.alloc_shared((32,), "float32")
            if bx > 0:
                g = bx * per + T.min(bx, rem)
                if g % slots != 0:
                    pair = g // slots
                    # Both heads of the cut work: issue every load before the
                    # barrier so the two 256 B accumulator reads share one
                    # global-memory latency instead of paying two.
                    T.copy(PartAcc[pair * 2, :, :], pacc_ub[0, :, :])
                    T.copy(PartAcc[pair * 2 + 1, :, :], pacc_ub[1, :, :])
                    T.copy(PartMax[pair * 2 : pair * 2 + 2, :], pmax_ub)
                    T.copy(PartSum[pair * 2 : pair * 2 + 2, :], psum_ub)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    for hh in T.serial(2):
                        sc_ub[hh * 16] = pmax_ub[hh, 0]
                        for s_ in T.serial(n_splits):
                            sc_ub[hh * 16] = T.max(sc_ub[hh * 16], pmax_ub[hh, s_])
                    for hh in T.serial(2):
                        work = pair * 2 + hh
                        head = work % heads
                        query = work // heads % seqlen_q
                        request = work // (heads * seqlen_q)
                        if sc_ub[hh * 16] < T.float32(_NEG * 0.5):
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                zero = T.simd.vcvt(
                                    T.simd.vdup(T.float32(0.0), "float32"), dtype, mask,
                                    sat=False)
                                T.simd.vsts(o_raw[0], zero, mask, dist="PK_B32")
                        else:
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                one = T.simd.pset(32, "PAT_VL1")
                                mvec = T.simd.vld(sc_ub[hh * 16], dist="BRC_B32")
                                a0 = T.simd.alloc_local(1, "float32")
                                sm = T.simd.alloc_local(1, "float32")
                                a0[0] = T.simd.vdup(T.float32(0.0), "float32")
                                sm[0] = T.simd.vdup(T.float32(0.0), "float32")
                                for s_ in T.serial(n_splits):
                                    wgt = T.simd.vexpdif(
                                        T.simd.vld(pmax_ub[hh, s_], dist="BRC_B32"),
                                        mvec, mask)
                                    sm[0] = T.simd.vadd(
                                        sm[0],
                                        T.simd.vmul(
                                            wgt,
                                            T.simd.vld(psum_ub[hh, s_], dist="BRC_B32"),
                                            mask),
                                        mask)
                                    a0[0] = T.simd.vadd(
                                        a0[0],
                                        T.simd.vmul(
                                            T.simd.vld(pacc_ub[hh, s_, 0]), wgt, mask),
                                        mask)
                                T.simd.vsts(sc_ub[hh * 16 + 8], sm[0], one, extent=1)
                                T.simd.vsts(acc_ub[0], a0[0], mask)
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                inv = T.simd.vdiv(
                                    T.simd.vdup(T.float32(1.0), "float32"),
                                    T.simd.vld(sc_ub[hh * 16 + 8], dist="BRC_B32"), mask)
                                out0 = T.simd.vcvt(
                                    T.simd.vmul(T.simd.vld(acc_ub[0]), inv, mask),
                                    dtype, mask, sat=False)
                                T.simd.vsts(o_raw[0], out0, mask, dist="PK_B32")
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(o_raw[:dim], O[request, query, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=64)
def _build_combine(batch: int, seqlen_q: int, heads: int, dim: int, dtype: str, blocks: int, n_splits: int):
    works = batch * seqlen_q * heads

    @T.prim_func
    def main(
        PartMax: T.Tensor((works, n_splits), "float32"),
        PartSum: T.Tensor((works, n_splits), "float32"),
        PartAcc: T.Tensor((works, n_splits, dim), "float32"),
        O: T.Tensor((batch, seqlen_q, heads, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            pacc_ub = T.alloc_shared((n_splits, dim), "float32")
            pmax_ub = T.alloc_shared((n_splits,), "float32")
            psum_ub = T.alloc_shared((n_splits,), "float32")
            acc_ub = T.alloc_shared((dim,), "float32")
            o_raw = T.alloc_shared((dim,), dtype)
            # 32 B-spaced scalar slots: [0] running max, [8] running sum.
            sc_ub = T.alloc_shared((32,), "float32")
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    head = work % heads
                    query = work // heads % seqlen_q
                    request = work // (heads * seqlen_q)
                    sc_ub[0] = PartMax[work, 0]
                    for s in T.serial(n_splits):
                        pmax_ub[s] = PartMax[work, s]
                        psum_ub[s] = PartSum[work, s]
                        sc_ub[0] = T.max(sc_ub[0], pmax_ub[s])
                    if sc_ub[0] < T.float32(_NEG * 0.5):
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            zero = T.simd.vcvt(
                                T.simd.vdup(T.float32(0.0), "float32"), dtype, mask, sat=False
                            )
                            T.simd.vsts(o_raw[0], zero, mask, dist="PK_B32")
                            if dim == 128:
                                T.simd.vsts(o_raw[64], zero, mask, dist="PK_B32")
                    else:
                        T.copy(PartAcc[work, :, :], pacc_ub)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            mvec = T.simd.vld(sc_ub[0], dist="BRC_B32")
                            a0 = T.simd.alloc_local(1, "float32")
                            a1 = T.simd.alloc_local(1, "float32")
                            sm = T.simd.alloc_local(1, "float32")
                            a0[0] = T.simd.vdup(T.float32(0.0), "float32")
                            a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                            sm[0] = T.simd.vdup(T.float32(0.0), "float32")
                            for s in T.serial(n_splits):
                                w = T.simd.vexpdif(
                                    T.simd.vld(pmax_ub[s], dist="BRC_B32"), mvec, mask
                                )
                                sm[0] = T.simd.vadd(
                                    sm[0],
                                    T.simd.vmul(w, T.simd.vld(psum_ub[s], dist="BRC_B32"), mask),
                                    mask,
                                )
                                a0[0] = T.simd.vadd(
                                    a0[0],
                                    T.simd.vmul(T.simd.vld(pacc_ub[s, 0]), w, mask),
                                    mask,
                                )
                                if dim == 128:
                                    a1[0] = T.simd.vadd(
                                        a1[0],
                                        T.simd.vmul(T.simd.vld(pacc_ub[s, 64]), w, mask),
                                        mask,
                                    )
                            T.simd.vsts(sc_ub[8], sm[0], one, extent=1)
                            T.simd.vsts(acc_ub[0], a0[0], mask)
                            if dim == 128:
                                T.simd.vsts(acc_ub[64], a1[0], mask)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            inv = T.simd.vdiv(
                                T.simd.vdup(T.float32(1.0), "float32"),
                                T.simd.vld(sc_ub[8], dist="BRC_B32"),
                                mask,
                            )
                            out0 = T.simd.vcvt(
                                T.simd.vmul(T.simd.vld(acc_ub[0]), inv, mask),
                                dtype,
                                mask,
                                sat=False,
                            )
                            T.simd.vsts(o_raw[0], out0, mask, dist="PK_B32")
                            if dim == 128:
                                out1 = T.simd.vcvt(
                                    T.simd.vmul(T.simd.vld(acc_ub[64]), inv, mask),
                                    dtype,
                                    mask,
                                    sat=False,
                                )
                                T.simd.vsts(o_raw[64], out1, mask, dist="PK_B32")
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(o_raw[:dim], O[request, query, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


def _build(
    batch: int,
    seqlen_q: int,
    heads: int,
    dim: int,
    page_size: int,
    max_pages: int,
    is_causal: bool,
    dtype: str,
    blocks: int,
):
    """Cube page-GEMM for few work items, the AIV kernel otherwise.

    A mixed (Cube+AIV) kernel serializes its vector section across work items on
    this backend: 8 items take 116 us and 16 take 223 us on the same per-item
    work. The Cube path therefore only pays off up to ``_CUBE_WORKS`` items.
    """
    if (dim in (64, 128) and page_size % _SIMD_SUB == 0
            and 4 * page_size * dim * 2 + 1024 <= 221184):
        return _build_simd(
            batch, seqlen_q, heads, dim, page_size, max_pages, is_causal, dtype, blocks
        )
    return _build_simt(
        batch, seqlen_q, heads, dim, page_size, max_pages, is_causal, dtype, blocks
    )


class AscendMHADecodePagedKernel(Kernel, MHAPagedDecodeFwdInterface):
    """Paged MHA decode, one work item per (batch, query, head)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def entry_for(cls, call: AttentionCall) -> Entry:
        return call, lambda: cls(call)

    @classmethod
    def refusal(cls, call: AttentionCall):
        if call.dtype not in _SUPPORTED or call.cache_dtype not in _SUPPORTED:
            return "paged decode requires float16 or bfloat16"
        if call.dtype != call.cache_dtype:
            return "paged decode requires one element type for queries and cache"
        if call.heads_kv != call.heads:
            return "this kernel serves MHA (heads_kv == heads); GQA is not implemented"
        if call.dim <= 0 or call.dim % _LANES:
            return f"paged decode requires dim to be a positive multiple of {_LANES}"
        if call.page_size <= 0 or call.page_size % 16:
            return "paged decode requires page_size to be a positive multiple of 16"
        if call.batch <= 0 or call.max_seqlen_q <= 0 or call.heads <= 0:
            return "paged decode requires positive batch, query length and heads"
        if call.max_pages_per_req <= 0:
            return "paged decode requires a positive page table width"
        if _key_rows(call.page_size, call.dim) <= 0:
            return "one page of K and V does not fit the UB budget"
        if call.sm_scale is not None:
            return "an explicit sm_scale is not implemented"
        return super().refusal(call)

    def __init__(self, call: AttentionCall):
        """Specialize shapes, page size, causality and the staged page tile."""
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self.dim = call.dim
        works = call.batch * call.max_seqlen_q * call.heads
        pages_req = max(1, call.max_pages_per_req)
        # Four parity K/V buffers must fit the 216 KiB UB.  page=256,D=128
        # needs 256 KiB, so it must fall back to the two-buffer SIMT path.
        simd_ok = (call.dim in (64, 128) and call.page_size % _SIMD_SUB == 0
                   and 4 * call.page_size * call.dim * 2 + 1024 <= 221184)
        works_g2 = works // 2
        g2_ok = (
            simd_ok
            and call.dim == 64
            and call.heads % 2 == 0
            and (call.page_size <= 128
                 or (call.page_size > 128
                     and call.page_size % 128 == 0))
            and works_g2 >= _BLOCKS
        )
        self._streamk = False
        if g2_ok:
            # G=2 already fills every core; it must not fall back to G=1 just
            # because works*chunks crosses the old 8192 threshold.
            slots = call.max_pages_per_req * max(1, call.page_size // min(call.page_size, 128))
            waves = -(-works_g2 // _BLOCKS)
            balanced = -(-works_g2 * slots // _BLOCKS)
            if works_g2 >= 2 * _BLOCKS and (waves * slots - balanced) * 25 >= waves * slots:
                self._ns = 2
                self.use_split = True
                self._streamk = True
                self._split = _build_simd_g2_streamk(
                    call.batch, call.max_seqlen_q, call.heads, call.dim, call.page_size,
                    call.max_pages_per_req, bool(call.is_causal),
                    self.dtype_to_str(call.dtype), _BLOCKS,
                )
                self._combine = _build_streamk_combine(
                    call.batch, call.max_seqlen_q, call.heads, call.dim, call.page_size,
                    call.max_pages_per_req, self.dtype_to_str(call.dtype), _BLOCKS,
                )
            else:
                self._ns = 1
                self.use_split = False
                self._run = _build_simd_g2(
                    call.batch, call.max_seqlen_q, call.heads, call.dim, call.page_size,
                    call.max_pages_per_req, bool(call.is_causal),
                    self.dtype_to_str(call.dtype), _BLOCKS,
                )
        else:
            self._ns = wave_split_count(
                works, _BLOCKS, pages_req, call.dim, call.page_size, bool(call.is_causal)
            )
            self.use_split = works >= _CUBE_WORKS and self._ns >= 2
            if self.use_split:
                builder = _build_simd_split if simd_ok else _build_simt_split
                self._split = builder(
                    call.batch,
                    call.max_seqlen_q,
                    call.heads,
                    call.dim,
                    call.page_size,
                    call.max_pages_per_req,
                    bool(call.is_causal),
                    self.dtype_to_str(call.dtype),
                    _BLOCKS,
                    self._ns,
                )
                self._combine = _build_combine(
                    call.batch,
                    call.max_seqlen_q,
                    call.heads,
                    call.dim,
                    self.dtype_to_str(call.dtype),
                    _BLOCKS,
                    self._ns,
                )
            else:
                self._run = _build(
                    call.batch, call.max_seqlen_q, call.heads, call.dim, call.page_size,
                    call.max_pages_per_req, bool(call.is_causal),
                    self.dtype_to_str(call.dtype), _BLOCKS,
                )

    def forward(self, q, k_pool, v_pool, real_seqlen_kv, block_table):
        """Attend each request's queries over its paged cache and return ``o``."""
        c = self.call
        if q.dtype != self.dtype or tuple(q.shape) != (c.batch, c.max_seqlen_q, c.heads, c.dim):
            raise ValueError("q does not match the paged decode specialization")
        if k_pool.dtype != self.dtype or tuple(k_pool.shape[1:]) != (c.heads, c.dim):
            raise ValueError("k_pool does not match the paged decode specialization")
        if not q.is_contiguous() or not k_pool.is_contiguous() or not v_pool.is_contiguous():
            raise ValueError("paged decode expects contiguous inputs")
        if self.use_split:
            works = c.batch * c.max_seqlen_q * c.heads
            pmax = torch.empty((works, self._ns), dtype=torch.float32, device=q.device)
            psum = torch.empty((works, self._ns), dtype=torch.float32, device=q.device)
            pacc = torch.empty((works, self._ns, c.dim), dtype=torch.float32, device=q.device)
            out = torch.empty(
                (c.batch, c.max_seqlen_q, c.heads, c.dim), dtype=self.dtype, device=q.device
            )
            if self._streamk:
                self._split(q, k_pool, v_pool, real_seqlen_kv, block_table,
                            pmax, psum, pacc, out)
            else:
                self._split(q, k_pool, v_pool, real_seqlen_kv, block_table, pmax, psum, pacc)
            self._combine(pmax, psum, pacc, out)
            return out
        return self._run(q, k_pool, v_pool, real_seqlen_kv, block_table)


if T is not None:
    from tileops.backend import register_kernel_type

    register_kernel_type("MHADecodePagedWithKVCacheFwdOp", "ascend", AscendMHADecodePagedKernel)
