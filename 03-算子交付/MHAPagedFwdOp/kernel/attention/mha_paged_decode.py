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

from tileops._kernels.attention.call_spec import AttentionCall, MHAPagedDecodeFwdInterface
from tileops._kernels.kernel_base import Entry, Kernel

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
_QGROUP_NS = 3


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
    l2_stream: bool = False,
):
    works = batch * seqlen_q * heads
    stat_cols = max(8, n_splits)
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
        PartMax: T.Tensor((works, stat_cols), "float32"),
        PartSum: T.Tensor((works, stat_cols), "float32"),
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
    l2_stream: bool = False, l2_keep: bool = False,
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
    stat_cols = max(8, n_splits)
    scale = dim**-0.5
    rows_max = _key_rows(page_size, dim)
    assert rows_max == page_size, "a tile must cover a whole page"
    assert dim in (64, 128) and page_size % _SIMD_SUB == 0
    kv = T.dynamic("kv")
    neg = -3.0e38

    l2p = "NOTALLOC_KEEP" if (l2_stream or l2_keep) else None
    @T.prim_func
    def main(
        Q: T.Tensor((batch, seqlen_q, heads, dim), dtype),
        K: T.Tensor((kv, heads, dim), dtype),
        V: T.Tensor((kv, heads, dim), dtype),
        Lens: T.Tensor((batch,), "int32"),
        Table: T.Tensor((batch, max_pages), "int32"),
        PartMax: T.Tensor((works, stat_cols), "float32"),
        PartSum: T.Tensor((works, stat_cols), "float32"),
        PartAcc: T.Tensor((works, n_splits, dim), "float32"),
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
            pacc_ub = T.alloc_shared((n_splits, dim), "float32")
            pmax_ub = T.alloc_shared((stat_cols,), "float32")
            psum_ub = T.alloc_shared((stat_cols,), "float32")
            o_raw = T.alloc_shared((dim,), dtype)
            if dim == 64:
                # Staged broadcast scores: pass-1 writes 64 fp32 per key row,
                # pass-2 reloads them instead of replaying QK.
                s_ub = T.alloc_shared((_SIMD_SUB, dim), "float32")
            T.ascend_set_flag("V_MTE2", 0)
            T.ascend_set_flag("V_MTE2", 1)
            T.ascend_set_flag("V_MTE2", 2)
            T.ascend_set_flag("MTE3_V", 0)
            total = works * n_splits
            for step in T.serial(T.ceildiv(total, blocks)):
                t = step * blocks + bx
                if t < total:
                    work_v = T.alloc_var("int32", init=0)
                    split_v = T.alloc_var("int32", init=0)
                    head_v = T.alloc_var("int32", init=0)
                    query_v = T.alloc_var("int32", init=0)
                    request_v = T.alloc_var("int32", init=0)
                    length_v = T.alloc_var("int32", init=0)
                    pages_v = T.alloc_var("int32", init=0)
                    ppb_v = T.alloc_var("int32", init=0)
                    first_v = T.alloc_var("int32", init=0)
                    last_v = T.alloc_var("int32", init=0)
                    work_v = t // n_splits
                    split_v = t % n_splits
                    head_v = work_v % heads
                    query_v = work_v // heads % seqlen_q
                    request_v = work_v // (heads * seqlen_q)
                    length_v = Lens[request_v]
                    if is_causal:
                        length_v = length_v - seqlen_q + 1 + query_v
                    pages_v = T.ceildiv(length_v, page_size)
                    ppb_v = T.ceildiv(pages_v, n_splits)
                    first_v = split_v * ppb_v
                    last_v = T.min(first_v + ppb_v, pages_v)
                    work = work_v
                    split = split_v
                    head = head_v
                    query = query_v
                    request = request_v
                    length = length_v
                    first_page = first_v
                    last_page = last_v
                    st_ub[0] = T.float32(neg)
                    st_ub[8] = T.float32(0.0)
                    T.ascend_set_flag("S_V", 0)
                    T.ascend_wait_flag("MTE3_V", 0)
                    # Zero the accumulator without mixing in SimtVF: a tiny SimdVF keeps
                    # the whole kernel in one compute engine.
                    with T.SimdVF():
                        z = T.simd.pset(32)
                        T.simd.vsts(acc_ub[0], T.simd.vdup(T.float32(0.0), "float32"), z)
                        if dim == 128:
                            T.simd.vsts(acc_ub[64], T.simd.vdup(T.float32(0.0), "float32"), z)
                    T.ascend_wait_flag("S_V", 0)
                    if first_page < last_page:
                        # Prologue: page `first_page` lands in parity A. Later pages are
                        # prefetched into the idle parity while the active one reduces, so
                        # the K/V DMA overlaps the SIMD compute.
                        first0 = first_page * page_size
                        rows0 = T.min(page_size, length - first0)
                        slot0 = Table[request, first_page] * page_size
                        T.assume(slot0 >= 0)
                        T.ascend_wait_flag("V_MTE2", 0)
                        T.copy(K[slot0 : slot0 + rows0, head, :], k_ub_a[:rows0, :], l2_cache_ctrl=l2p)
                        T.copy(V[slot0 : slot0 + rows0, head, :], v_ub_a[:rows0, :], l2_cache_ctrl=l2p)
                        T.ascend_wait_flag("V_MTE2", 2)
                        T.copy(Q[request, query, head, :], q16[:dim])
                        T.ascend_set_flag("MTE2_V", 0)
                        pass  # PIPE_ALL removed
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
                                    T.ascend_wait_flag("V_MTE2", 1)
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_b[:rows1, :], l2_cache_ctrl=l2p)
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_b[:rows1, :], l2_cache_ctrl=l2p)
                                    T.ascend_set_flag("MTE2_V", 1)
                                else:
                                    T.ascend_wait_flag("V_MTE2", 0)
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_a[:rows1, :], l2_cache_ctrl=l2p)
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_a[:rows1, :], l2_cache_ctrl=l2p)
                                    T.ascend_set_flag("MTE2_V", 0)
                            if even == 0:
                                T.ascend_wait_flag("MTE2_V", 0)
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
                                T.ascend_set_flag("V_MTE2", 0)
                            else:
                                T.ascend_wait_flag("MTE2_V", 1)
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
                                T.ascend_set_flag("V_MTE2", 1)
                            pass  # PIPE_ALL removed
                        T.ascend_set_flag("V_MTE2", 2)
                    if dim == 128:
                        # a0/a1 hold even/odd dimensions; interleave them back to the
                        # natural (0..63, 64..127) order the combine kernel reads.
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            va, vb = T.simd.vintlv(T.simd.vld(acc_ub[0]),
                                                   T.simd.vld(acc_ub[64]))
                            T.simd.vsts(acc_ub[0], va, mask)
                            T.simd.vsts(acc_ub[64], vb, mask)
                        pass  # PIPE_ALL removed
                    T.ascend_set_flag("V_S", 0)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_S", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    PartMax[work, split] = st_ub[0]
                    PartSum[work, split] = st_ub[8]
                    pass  # PIPE_ALL removed
                    T.copy(acc_ub, PartAcc[work, split, :], l2_cache_ctrl="NORMAL_FV")
                    T.ascend_set_flag("MTE3_V", 0)
                    pass  # PIPE_ALL removed
            T.ascend_wait_flag("MTE3_V", 0)
            T.ascend_wait_flag("V_MTE2", 0)
            T.ascend_wait_flag("V_MTE2", 1)
            T.ascend_wait_flag("V_MTE2", 2)
            # ---- P0 fused combine ----
            T.ascend_set_flag("S_MTE3", 0)
            T.ascend_wait_flag("S_MTE3", 0)
            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            if bx < works:
                work_c = bx
                head_c = work_c % heads
                query_c = work_c // heads % seqlen_q
                request_c = work_c // (heads * seqlen_q)
                T.copy(PartMax[work_c, :], pmax_ub)
                T.copy(PartSum[work_c, :], psum_ub)
                T.copy(PartAcc[work_c, :, :], pacc_ub)
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    mvec = T.simd.alloc_local(1, "float32")
                    a0 = T.simd.alloc_local(1, "float32")
                    a1 = T.simd.alloc_local(1, "float32")
                    sm = T.simd.alloc_local(1, "float32")
                    mvec[0] = T.simd.vld(pmax_ub[0], dist="BRC_B32")
                    for sp in T.serial(1, n_splits):
                        mvec[0] = T.simd.vmax(mvec[0], T.simd.vld(pmax_ub[sp], dist="BRC_B32"), mask)
                    a0[0] = T.simd.vdup(T.float32(0.0), "float32")
                    if dim == 128:
                        a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                    sm[0] = T.simd.vdup(T.float32(0.0), "float32")
                    for sp in T.serial(n_splits):
                        w = T.simd.vexpdif(T.simd.vld(pmax_ub[sp], dist="BRC_B32"), mvec[0], mask)
                        sm[0] = T.simd.vadd(sm[0], T.simd.vmul(w, T.simd.vld(psum_ub[sp], dist="BRC_B32"), mask), mask)
                        a0[0] = T.simd.vadd(a0[0], T.simd.vmul(T.simd.vld(pacc_ub[sp, 0]), w, mask), mask)
                        if dim == 128:
                            a1[0] = T.simd.vadd(a1[0], T.simd.vmul(T.simd.vld(pacc_ub[sp, 64]), w, mask), mask)
                    denom = T.simd.vmax(sm[0], T.simd.vdup(T.float32(1.0e-30), "float32"), mask)
                    inv = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"), denom, mask)
                    out0 = T.simd.vcvt(T.simd.vmul(a0[0], inv, mask), dtype, mask, sat=False)
                    T.simd.vsts(o_raw[0], out0, mask, dist="PK_B32")
                    if dim == 128:
                        out1 = T.simd.vcvt(T.simd.vmul(a1[0], inv, mask), dtype, mask, sat=False)
                        T.simd.vsts(o_raw[64], out1, mask, dist="PK_B32")
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(o_raw[:dim], O[request_c, query_c, head_c, :])
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_set_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 0)

    return tilelang.compile(main, target="ascend", out_idx=[], pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
    })


@functools.lru_cache(maxsize=64)
def _build_simd_subsplit(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int, n_splits: int,
    l2_stream: bool = False, l2_keep: bool = False,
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
    stat_cols = max(8, n_splits)
    scale = dim**-0.5
    rows_max = _key_rows(page_size, dim)
    assert rows_max == page_size, "a tile must cover a whole page"
    assert dim in (64, 128) and page_size % _SIMD_SUB == 0
    assert seqlen_q == 1
    subs_per_page = page_size // 64
    kv = T.dynamic("kv")
    neg = -3.0e38

    l2p = "NOTALLOC_KEEP" if (l2_stream or l2_keep) else None
    @T.prim_func
    def main(
        Q: T.Tensor((batch, seqlen_q, heads, dim), dtype),
        K: T.Tensor((kv, heads, dim), dtype),
        V: T.Tensor((kv, heads, dim), dtype),
        Lens: T.Tensor((batch,), "int32"),
        Table: T.Tensor((batch, max_pages), "int32"),
        PartMax: T.Tensor((works, stat_cols), "float32"),
        PartSum: T.Tensor((works, stat_cols), "float32"),
        PartAcc: T.Tensor((works, n_splits, dim), "float32"),
        O: T.Tensor((batch, seqlen_q, heads, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            k_ub_a = T.alloc_shared((64, dim), dtype)
            k_ub_b = T.alloc_shared((64, dim), dtype)
            v_ub_a = T.alloc_shared((64, dim), dtype)
            v_ub_b = T.alloc_shared((64, dim), dtype)
            q16 = T.alloc_shared((dim + 64,), dtype)
            acc_ub = T.alloc_shared((dim,), "float32")
            st_ub = T.alloc_shared((16,), "float32")  # [0] running max, [8] running sum
            pacc_ub = T.alloc_shared((n_splits, dim), "float32")
            pmax_ub = T.alloc_shared((stat_cols,), "float32")
            psum_ub = T.alloc_shared((stat_cols,), "float32")
            o_raw = T.alloc_shared((dim,), dtype)
            if dim == 64:
                # Staged broadcast scores: pass-1 writes 64 fp32 per key row,
                # pass-2 reloads them instead of replaying QK.
                s_ub = T.alloc_shared((_SIMD_SUB, dim), "float32")
            T.ascend_set_flag("V_MTE2", 0)
            T.ascend_set_flag("V_MTE2", 1)
            T.ascend_set_flag("V_MTE2", 2)
            T.ascend_set_flag("MTE3_V", 0)
            total = works * n_splits
            for step in T.serial(T.ceildiv(total, blocks)):
                t = step * blocks + bx
                if t < total:
                    work_v = T.alloc_var("int32", init=0)
                    split_v = T.alloc_var("int32", init=0)
                    head_v = T.alloc_var("int32", init=0)
                    query_v = T.alloc_var("int32", init=0)
                    request_v = T.alloc_var("int32", init=0)
                    length_v = T.alloc_var("int32", init=0)
                    pages_v = T.alloc_var("int32", init=0)
                    ppb_v = T.alloc_var("int32", init=0)
                    first_v = T.alloc_var("int32", init=0)
                    last_v = T.alloc_var("int32", init=0)
                    work_v = t // n_splits
                    split_v = t % n_splits
                    head_v = work_v % heads
                    query_v = work_v // heads % seqlen_q
                    request_v = work_v // (heads * seqlen_q)
                    length_v = Lens[request_v]
                    if is_causal:
                        length_v = length_v - seqlen_q + 1 + query_v
                    pages_v = T.ceildiv(length_v, 64)
                    ppb_v = pages_v // n_splits
                    first_v = split_v * ppb_v + T.min(split_v, pages_v % n_splits)
                    last_v = first_v + ppb_v + T.Select(split_v < pages_v % n_splits, 1, 0)
                    work = work_v
                    split = split_v
                    head = head_v
                    query = query_v
                    request = request_v
                    length = length_v
                    first_page = first_v
                    last_page = last_v
                    st_ub[0] = T.float32(neg)
                    st_ub[8] = T.float32(0.0)
                    T.ascend_set_flag("S_V", 0)
                    T.ascend_wait_flag("MTE3_V", 0)
                    # Zero the accumulator without mixing in SimtVF: a tiny SimdVF keeps
                    # the whole kernel in one compute engine.
                    with T.SimdVF():
                        z = T.simd.pset(32)
                        T.simd.vsts(acc_ub[0], T.simd.vdup(T.float32(0.0), "float32"), z)
                        if dim == 128:
                            T.simd.vsts(acc_ub[64], T.simd.vdup(T.float32(0.0), "float32"), z)
                    T.ascend_wait_flag("S_V", 0)
                    if first_page < last_page:
                        # Prologue: page `first_page` lands in parity A. Later pages are
                        # prefetched into the idle parity while the active one reduces, so
                        # the K/V DMA overlaps the SIMD compute.
                        first0 = first_page * 64
                        rows0 = T.min(64, length - first0)
                        slot0 = (Table[request, first_page // subs_per_page] * page_size
                                 + (first_page % subs_per_page) * 64)
                        T.assume(slot0 >= 0)
                        T.ascend_wait_flag("V_MTE2", 0)
                        T.copy(K[slot0 : slot0 + rows0, head, :], k_ub_a[:rows0, :], l2_cache_ctrl=l2p)
                        T.copy(V[slot0 : slot0 + rows0, head, :], v_ub_a[:rows0, :], l2_cache_ctrl=l2p)
                        T.ascend_wait_flag("V_MTE2", 2)
                        T.copy(Q[request, query, head, :], q16[:dim])
                        T.ascend_set_flag("MTE2_V", 0)
                        pass  # PIPE_ALL removed
                        for page in T.serial(last_page - first_page):
                            pg = first_page + page
                            first = pg * 64
                            rows = T.min(64, length - first)
                            even = page % 2
                            # Static parity prefetch: page+1 goes into the idle buffer.
                            if pg + 1 < last_page:
                                pg1 = pg + 1
                                first1 = pg1 * 64
                                rows1 = T.min(64, length - first1)
                                slot1 = (Table[request, pg1 // subs_per_page] * page_size
                                         + (pg1 % subs_per_page) * 64)
                                T.assume(slot1 >= 0)
                                if even == 0:
                                    T.ascend_wait_flag("V_MTE2", 1)
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_b[:rows1, :], l2_cache_ctrl=l2p)
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_b[:rows1, :], l2_cache_ctrl=l2p)
                                    T.ascend_set_flag("MTE2_V", 1)
                                else:
                                    T.ascend_wait_flag("V_MTE2", 0)
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_a[:rows1, :], l2_cache_ctrl=l2p)
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_a[:rows1, :], l2_cache_ctrl=l2p)
                                    T.ascend_set_flag("MTE2_V", 0)
                            if even == 0:
                                T.ascend_wait_flag("MTE2_V", 0)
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
                                T.ascend_set_flag("V_MTE2", 0)
                            else:
                                T.ascend_wait_flag("MTE2_V", 1)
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
                                T.ascend_set_flag("V_MTE2", 1)
                            pass  # PIPE_ALL removed
                        T.ascend_set_flag("V_MTE2", 2)
                    if dim == 128:
                        # a0/a1 hold even/odd dimensions; interleave them back to the
                        # natural (0..63, 64..127) order the combine kernel reads.
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            va, vb = T.simd.vintlv(T.simd.vld(acc_ub[0]),
                                                   T.simd.vld(acc_ub[64]))
                            T.simd.vsts(acc_ub[0], va, mask)
                            T.simd.vsts(acc_ub[64], vb, mask)
                        pass  # PIPE_ALL removed
                    T.ascend_set_flag("V_S", 0)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_S", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    PartMax[work, split] = st_ub[0]
                    PartSum[work, split] = st_ub[8]
                    pass  # PIPE_ALL removed
                    T.copy(acc_ub, PartAcc[work, split, :], l2_cache_ctrl="NORMAL_FV")
                    T.ascend_set_flag("MTE3_V", 0)
                    pass  # PIPE_ALL removed
            T.ascend_wait_flag("MTE3_V", 0)
            T.ascend_wait_flag("V_MTE2", 0)
            T.ascend_wait_flag("V_MTE2", 1)
            T.ascend_wait_flag("V_MTE2", 2)
            # ---- P0 fused combine ----
            T.ascend_set_flag("S_MTE3", 0)
            T.ascend_wait_flag("S_MTE3", 0)
            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            if bx < works:
                work_c = bx
                head_c = work_c % heads
                query_c = work_c // heads % seqlen_q
                request_c = work_c // (heads * seqlen_q)
                T.copy(PartMax[work_c, :], pmax_ub)
                T.copy(PartSum[work_c, :], psum_ub)
                T.copy(PartAcc[work_c, :, :], pacc_ub)
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    mvec = T.simd.alloc_local(1, "float32")
                    a0 = T.simd.alloc_local(1, "float32")
                    a1 = T.simd.alloc_local(1, "float32")
                    sm = T.simd.alloc_local(1, "float32")
                    mvec[0] = T.simd.vld(pmax_ub[0], dist="BRC_B32")
                    for sp in T.serial(1, n_splits):
                        mvec[0] = T.simd.vmax(mvec[0], T.simd.vld(pmax_ub[sp], dist="BRC_B32"), mask)
                    a0[0] = T.simd.vdup(T.float32(0.0), "float32")
                    if dim == 128:
                        a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                    sm[0] = T.simd.vdup(T.float32(0.0), "float32")
                    for sp in T.serial(n_splits):
                        w = T.simd.vexpdif(T.simd.vld(pmax_ub[sp], dist="BRC_B32"), mvec[0], mask)
                        sm[0] = T.simd.vadd(sm[0], T.simd.vmul(w, T.simd.vld(psum_ub[sp], dist="BRC_B32"), mask), mask)
                        a0[0] = T.simd.vadd(a0[0], T.simd.vmul(T.simd.vld(pacc_ub[sp, 0]), w, mask), mask)
                        if dim == 128:
                            a1[0] = T.simd.vadd(a1[0], T.simd.vmul(T.simd.vld(pacc_ub[sp, 64]), w, mask), mask)
                    denom = T.simd.vmax(sm[0], T.simd.vdup(T.float32(1.0e-30), "float32"), mask)
                    inv = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"), denom, mask)
                    out0 = T.simd.vcvt(T.simd.vmul(a0[0], inv, mask), dtype, mask, sat=False)
                    T.simd.vsts(o_raw[0], out0, mask, dist="PK_B32")
                    if dim == 128:
                        out1 = T.simd.vcvt(T.simd.vmul(a1[0], inv, mask), dtype, mask, sat=False)
                        T.simd.vsts(o_raw[64], out1, mask, dist="PK_B32")
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(o_raw[:dim], O[request_c, query_c, head_c, :])
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_set_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 0)

    return tilelang.compile(main, target="ascend", out_idx=[], pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
    })


@functools.lru_cache(maxsize=64)
def _build_simd(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int,
    l2_stream: bool = False,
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

    l2p = "NOTALLOC_KEEP" if l2_stream else None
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
                        T.copy(K[slot0 : slot0 + rows0, head, :], k_ub_a[:rows0, :], l2_cache_ctrl=l2p)
                        T.copy(V[slot0 : slot0 + rows0, head, :], v_ub_a[:rows0, :], l2_cache_ctrl=l2p)
                        T.copy(Q[request, query, head, :], q16[:dim])
                        pass  # PIPE_ALL removed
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
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_b[:rows1, :], l2_cache_ctrl=l2p)
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_b[:rows1, :], l2_cache_ctrl=l2p)
                                else:
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_a[:rows1, :], l2_cache_ctrl=l2p)
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_a[:rows1, :], l2_cache_ctrl=l2p)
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
                            if dim != 64:
                                T.ascend_pipe_barrier("PIPE_ALL")
                    if first_page < last_page:
                        pass  # PIPE_ALL removed
                        if dim == 128:
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                va, vb = T.simd.vintlv(T.simd.vld(acc_ub[0]), T.simd.vld(acc_ub[64]))
                                T.simd.vsts(acc_ub[0], va, mask)
                                T.simd.vsts(acc_ub[64], vb, mask)
                            pass  # PIPE_ALL removed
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
                        pass  # PIPE_ALL removed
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
                        pass  # PIPE_ALL removed
                        T.copy(o_raw[:dim], O[request, query, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[5])





@functools.lru_cache(maxsize=64)
def _build_simd_explicit(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int,
    l2_stream: bool = False,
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

    l2p = "NOTALLOC_KEEP" if l2_stream else None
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
            T.ascend_set_flag("V_MTE2", 0)
            T.ascend_set_flag("V_MTE2", 1)
            T.ascend_set_flag("V_MTE2", 2)
            T.ascend_set_flag("MTE3_V", 0)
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
                    T.ascend_set_flag("S_V", 0)
                    T.ascend_wait_flag("MTE3_V", 0)
                    with T.SimdVF():
                        z = T.simd.pset(32)
                        T.simd.vsts(acc_ub[0], T.simd.vdup(T.float32(0.0), "float32"), z)
                        if dim == 128:
                            T.simd.vsts(acc_ub[64], T.simd.vdup(T.float32(0.0), "float32"), z)
                    T.ascend_wait_flag("S_V", 0)
                    if first_page < last_page:
                        # Prologue: page `first_page` lands in parity A. Later pages are
                        # prefetched into the idle parity while the active one reduces, so
                        # the K/V DMA overlaps the SIMD compute.
                        first0 = first_page * page_size
                        rows0 = T.min(page_size, length - first0)
                        slot0 = Table[request, first_page] * page_size
                        T.assume(slot0 >= 0)
                        T.ascend_wait_flag("V_MTE2", 0)
                        T.copy(K[slot0 : slot0 + rows0, head, :], k_ub_a[:rows0, :], l2_cache_ctrl=l2p)
                        T.copy(V[slot0 : slot0 + rows0, head, :], v_ub_a[:rows0, :], l2_cache_ctrl=l2p)
                        T.ascend_wait_flag("V_MTE2", 2)
                        T.copy(Q[request, query, head, :], q16[:dim])
                        T.ascend_set_flag("MTE2_V", 0)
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
                                    T.ascend_wait_flag("V_MTE2", 1)
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_b[:rows1, :], l2_cache_ctrl=l2p)
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_b[:rows1, :], l2_cache_ctrl=l2p)
                                    T.ascend_set_flag("MTE2_V", 1)
                                else:
                                    T.ascend_wait_flag("V_MTE2", 0)
                                    T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_a[:rows1, :], l2_cache_ctrl=l2p)
                                    T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_a[:rows1, :], l2_cache_ctrl=l2p)
                                    T.ascend_set_flag("MTE2_V", 0)
                            if even == 0:
                                T.ascend_wait_flag("MTE2_V", 0)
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
                                T.ascend_set_flag("V_MTE2", 0)
                            else:
                                T.ascend_wait_flag("MTE2_V", 1)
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
                                T.ascend_set_flag("V_MTE2", 1)
                        T.ascend_set_flag("V_MTE2", 2)
                    if first_page < last_page:
                        if dim == 128:
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                va, vb = T.simd.vintlv(T.simd.vld(acc_ub[0]), T.simd.vld(acc_ub[64]))
                                T.simd.vsts(acc_ub[0], va, mask)
                                T.simd.vsts(acc_ub[64], vb, mask)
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
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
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
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(o_raw[:dim], O[request, query, head, :])
                    T.ascend_set_flag("MTE3_V", 0)
            T.ascend_wait_flag("MTE3_V", 0)
            T.ascend_wait_flag("V_MTE2", 0)
            T.ascend_wait_flag("V_MTE2", 1)
            T.ascend_wait_flag("V_MTE2", 2)

    return tilelang.compile(main, target="ascend", out_idx=[5], pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
    })



@functools.lru_cache(maxsize=64)
def _build_simd_g2(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int,
    l2_stream: bool = False,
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

    l2p = "NOTALLOC_KEEP" if l2_stream else None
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
                        T.copy(K[slot0 : slot0 + rows0, h0 : h0 + 2, :], k_ub_a[:rows0, :, :], l2_cache_ctrl=l2p)
                        T.copy(V[slot0 : slot0 + rows0, h0 : h0 + 2, :], v_ub_a[:rows0, :, :], l2_cache_ctrl=l2p)
                        T.copy(Q[request, query, h0 : h0 + 2, :], q16)
                        pass  # PIPE_ALL removed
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
                                    T.copy(K[slot1 : slot1 + rows1, h0 : h0 + 2, :], k_ub_b[:rows1, :, :], l2_cache_ctrl=l2p)
                                    T.copy(V[slot1 : slot1 + rows1, h0 : h0 + 2, :], v_ub_b[:rows1, :, :], l2_cache_ctrl=l2p)
                                else:
                                    T.copy(K[slot1 : slot1 + rows1, h0 : h0 + 2, :], k_ub_a[:rows1, :, :], l2_cache_ctrl=l2p)
                                    T.copy(V[slot1 : slot1 + rows1, h0 : h0 + 2, :], v_ub_a[:rows1, :, :], l2_cache_ctrl=l2p)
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
                        pass  # PIPE_ALL removed
                        T.copy(o_raw, O[request, query, h0 : h0 + 2, :])
                    else:
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            zero = T.simd.vcvt(
                                T.simd.vdup(T.float32(0.0), "float32"), dtype, mask, sat=False)
                            T.simd.vsts(o_raw[0, 0], zero, mask, dist="PK_B32")
                            T.simd.vsts(o_raw[1, 0], zero, mask, dist="PK_B32")
                        pass  # PIPE_ALL removed
                        T.copy(o_raw, O[request, query, h0 : h0 + 2, :])

    return tilelang.compile(main, target="ascend", out_idx=[5])


@functools.lru_cache(maxsize=64)
def _build_simd_g2_streamk(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int,
    l2_stream: bool = False,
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
        pass  # PIPE_ALL removed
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
        T.ascend_set_flag("V_MTE3", 2)
        T.ascend_wait_flag("V_MTE3", 2)
        T.ascend_set_flag("V_S", 0)
        T.ascend_wait_flag("V_S", 0)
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

    l2p = "NOTALLOC_KEEP" if l2_stream else None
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
            pacc_ub = T.alloc_shared((2, n_splits, dim), "float32")
            pmax_ub = T.alloc_shared((2, n_splits), "float32")
            psum_ub = T.alloc_shared((2, n_splits), "float32")

            with T.SimdVF():
                zz = T.simd.pset(32)
                T.simd.vsts(zero_ub[0], T.simd.vdup(T.float32(0.0), "float32"), zz)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            # Persistent free-buffer tokens for the double-buffered page loop.
            T.ascend_set_flag("V_MTE2", 0)
            T.ascend_set_flag("V_MTE2", 1)
            T.ascend_set_flag("V_MTE2", 2)
            T.ascend_set_flag("MTE3_V", 0)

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
                T.ascend_set_flag("S_V", 0)
                T.ascend_wait_flag("MTE3_V", 0)
                with T.SimdVF():
                    z = T.simd.pset(32)
                    T.simd.vsts(acc_ub[0], T.simd.vdup(T.float32(0.0), "float32"), z)
                    T.simd.vsts(acc_ub[dim], T.simd.vdup(T.float32(0.0), "float32"), z)
                T.ascend_wait_flag("S_V", 0)
                if f0 < l0:
                    rows0 = T.min(tile, length - f0 * tile)
                    slot0 = (Table[request, f0 // subs_per_page] * page_size
                             + (f0 % subs_per_page) * tile)
                    T.assume(slot0 >= 0)
                    T.ascend_wait_flag("V_MTE2", 0)
                    T.copy(K[slot0 : slot0 + rows0, h0 : h0 + 2, :], k_ub_a[:rows0, :, :], l2_cache_ctrl=l2p)
                    T.copy(V[slot0 : slot0 + rows0, h0 : h0 + 2, :], v_ub_a[:rows0, :, :], l2_cache_ctrl=l2p)
                    T.ascend_wait_flag("V_MTE2", 2)
                    T.copy(Q[request, query, h0 : h0 + 2, :], q16)
                    T.ascend_set_flag("MTE2_V", 0)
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
                                T.ascend_wait_flag("V_MTE2", 1)
                                T.copy(K[slot1 : slot1 + rows1, h0 : h0 + 2, :],
                                       k_ub_b[:rows1, :, :], l2_cache_ctrl=l2p)
                                T.copy(V[slot1 : slot1 + rows1, h0 : h0 + 2, :],
                                       v_ub_b[:rows1, :, :], l2_cache_ctrl=l2p)
                                T.ascend_set_flag("MTE2_V", 1)
                            else:
                                T.ascend_wait_flag("V_MTE2", 0)
                                T.copy(K[slot1 : slot1 + rows1, h0 : h0 + 2, :],
                                       k_ub_a[:rows1, :, :], l2_cache_ctrl=l2p)
                                T.copy(V[slot1 : slot1 + rows1, h0 : h0 + 2, :],
                                       v_ub_a[:rows1, :, :], l2_cache_ctrl=l2p)
                                T.ascend_set_flag("MTE2_V", 0)
                        if even == 0:
                            T.ascend_wait_flag("MTE2_V", 0)
                            _emit_tile(q16, acc_ub, st_ub, s_ub, k_ub_a, v_ub_a, rows)
                            T.ascend_set_flag("V_MTE2", 0)
                        else:
                            T.ascend_wait_flag("MTE2_V", 1)
                            _emit_tile(q16, acc_ub, st_ub, s_ub, k_ub_b, v_ub_b, rows)
                            T.ascend_set_flag("V_MTE2", 1)
                    T.ascend_set_flag("V_MTE2", 2)
                    T.ascend_set_flag("V_S", 0)
                    T.ascend_set_flag("V_MTE3", 1)
                    T.ascend_wait_flag("V_S", 0)
                    T.ascend_wait_flag("V_MTE3", 1)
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
                T.ascend_set_flag("MTE3_V", 0)
            T.ascend_wait_flag("MTE3_V", 0)
            T.ascend_wait_flag("V_MTE2", 0)
            T.ascend_wait_flag("V_MTE2", 1)
            T.ascend_wait_flag("V_MTE2", 2)
            # ---- P0 fused combine: mode-0 inter-core barrier then owner reduce ----
            T.ascend_set_flag("S_MTE3", 0)
            T.ascend_wait_flag("S_MTE3", 0)
            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            if bx > 0:
                g = bx * per + T.min(bx, rem)
                if g % slots != 0:
                    pair = g // slots
                    T.copy(PartAcc[pair * 2, :, :], pacc_ub[0, :, :])
                    T.copy(PartAcc[pair * 2 + 1, :, :], pacc_ub[1, :, :])
                    T.copy(PartMax[pair * 2 : pair * 2 + 2, :], pmax_ub)
                    T.copy(PartSum[pair * 2 : pair * 2 + 2, :], psum_ub)
                    T.ascend_set_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE2_V", 0)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        m0 = T.simd.alloc_local(1, "float32")
                        m1 = T.simd.alloc_local(1, "float32")
                        a0 = T.simd.alloc_local(1, "float32")
                        a1 = T.simd.alloc_local(1, "float32")
                        sm0 = T.simd.alloc_local(1, "float32")
                        sm1 = T.simd.alloc_local(1, "float32")
                        m0[0] = T.simd.vld(pmax_ub[0, 0], dist="BRC_B32")
                        m1[0] = T.simd.vld(pmax_ub[1, 0], dist="BRC_B32")
                        for sp in T.serial(1, n_splits):
                            m0[0] = T.simd.vmax(m0[0], T.simd.vld(pmax_ub[0, sp], dist="BRC_B32"), mask)
                            m1[0] = T.simd.vmax(m1[0], T.simd.vld(pmax_ub[1, sp], dist="BRC_B32"), mask)
                        a0[0] = T.simd.vdup(T.float32(0.0), "float32")
                        a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                        sm0[0] = T.simd.vdup(T.float32(0.0), "float32")
                        sm1[0] = T.simd.vdup(T.float32(0.0), "float32")
                        for sp in T.serial(n_splits):
                            w0 = T.simd.vexpdif(T.simd.vld(pmax_ub[0, sp], dist="BRC_B32"), m0[0], mask)
                            w1 = T.simd.vexpdif(T.simd.vld(pmax_ub[1, sp], dist="BRC_B32"), m1[0], mask)
                            sm0[0] = T.simd.vadd(sm0[0], T.simd.vmul(w0, T.simd.vld(psum_ub[0, sp], dist="BRC_B32"), mask), mask)
                            sm1[0] = T.simd.vadd(sm1[0], T.simd.vmul(w1, T.simd.vld(psum_ub[1, sp], dist="BRC_B32"), mask), mask)
                            a0[0] = T.simd.vadd(a0[0], T.simd.vmul(T.simd.vld(pacc_ub[0, sp, 0]), w0, mask), mask)
                            a1[0] = T.simd.vadd(a1[0], T.simd.vmul(T.simd.vld(pacc_ub[1, sp, 0]), w1, mask), mask)
                        inv0 = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"),
                                           T.simd.vmax(sm0[0], T.simd.vdup(T.float32(1.0e-30), "float32"), mask), mask)
                        inv1 = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"),
                                           T.simd.vmax(sm1[0], T.simd.vdup(T.float32(1.0e-30), "float32"), mask), mask)
                        out0 = T.simd.vcvt(T.simd.vmul(a0[0], inv0, mask), dtype, mask, sat=False)
                        out1 = T.simd.vcvt(T.simd.vmul(a1[0], inv1, mask), dtype, mask, sat=False)
                        T.simd.vsts(o_raw[0, 0], out0, mask, dist="PK_B32")
                        T.simd.vsts(o_raw[1, 0], out1, mask, dist="PK_B32")
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    head0 = (pair * 2) % heads
                    query = (pair * 2) // heads % seqlen_q
                    request = (pair * 2) // (heads * seqlen_q)
                    T.copy(o_raw[:2, :dim], O[request, query, head0 : head0 + 2, :])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        },
    )

@functools.lru_cache(maxsize=64)
def _build_streamk_combine(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, dtype: str, blocks: int,
):
    """Merge the two partials of every work that a block boundary cut in half."""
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
            o_raw = T.alloc_shared((2, dim), dtype)
            if bx > 0:
                g = bx * per + T.min(bx, rem)
                if g % slots != 0:
                    pair = g // slots
                    T.copy(PartAcc[pair * 2, :, :], pacc_ub[0, :, :])
                    T.copy(PartAcc[pair * 2 + 1, :, :], pacc_ub[1, :, :])
                    T.copy(PartMax[pair * 2 : pair * 2 + 2, :], pmax_ub)
                    T.copy(PartSum[pair * 2 : pair * 2 + 2, :], psum_ub)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        m0 = T.simd.alloc_local(1, "float32")
                        m1 = T.simd.alloc_local(1, "float32")
                        a0 = T.simd.alloc_local(1, "float32")
                        a1 = T.simd.alloc_local(1, "float32")
                        sm0 = T.simd.alloc_local(1, "float32")
                        sm1 = T.simd.alloc_local(1, "float32")
                        m0[0] = T.simd.vld(pmax_ub[0, 0], dist="BRC_B32")
                        m1[0] = T.simd.vld(pmax_ub[1, 0], dist="BRC_B32")
                        for s in T.serial(1, n_splits):
                            m0[0] = T.simd.vmax(
                                m0[0],
                                T.simd.vld(pmax_ub[0, s], dist="BRC_B32"),
                                mask,
                            )
                            m1[0] = T.simd.vmax(
                                m1[0],
                                T.simd.vld(pmax_ub[1, s], dist="BRC_B32"),
                                mask,
                            )
                        a0[0] = T.simd.vdup(T.float32(0.0), "float32")
                        a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                        sm0[0] = T.simd.vdup(T.float32(0.0), "float32")
                        sm1[0] = T.simd.vdup(T.float32(0.0), "float32")
                        for s in T.serial(n_splits):
                            w0 = T.simd.vexpdif(
                                T.simd.vld(pmax_ub[0, s], dist="BRC_B32"), m0[0], mask
                            )
                            w1 = T.simd.vexpdif(
                                T.simd.vld(pmax_ub[1, s], dist="BRC_B32"), m1[0], mask
                            )
                            sm0[0] = T.simd.vadd(
                                sm0[0],
                                T.simd.vmul(
                                    w0,
                                    T.simd.vld(psum_ub[0, s], dist="BRC_B32"),
                                    mask,
                                ),
                                mask,
                            )
                            sm1[0] = T.simd.vadd(
                                sm1[0],
                                T.simd.vmul(
                                    w1,
                                    T.simd.vld(psum_ub[1, s], dist="BRC_B32"),
                                    mask,
                                ),
                                mask,
                            )
                            a0[0] = T.simd.vadd(
                                a0[0],
                                T.simd.vmul(T.simd.vld(pacc_ub[0, s, 0]), w0, mask),
                                mask,
                            )
                            a1[0] = T.simd.vadd(
                                a1[0],
                                T.simd.vmul(T.simd.vld(pacc_ub[1, s, 0]), w1, mask),
                                mask,
                            )
                        inv0 = T.simd.vdiv(
                            T.simd.vdup(T.float32(1.0), "float32"),
                            T.simd.vmax(
                                sm0[0],
                                T.simd.vdup(T.float32(1.0e-30), "float32"),
                                mask,
                            ),
                            mask,
                        )
                        inv1 = T.simd.vdiv(
                            T.simd.vdup(T.float32(1.0), "float32"),
                            T.simd.vmax(
                                sm1[0],
                                T.simd.vdup(T.float32(1.0e-30), "float32"),
                                mask,
                            ),
                            mask,
                        )
                        out0 = T.simd.vcvt(
                            T.simd.vmul(a0[0], inv0, mask), dtype, mask, sat=False
                        )
                        out1 = T.simd.vcvt(
                            T.simd.vmul(a1[0], inv1, mask), dtype, mask, sat=False
                        )
                        T.simd.vsts(o_raw[0, 0], out0, mask, dist="PK_B32")
                        T.simd.vsts(o_raw[1, 0], out1, mask, dist="PK_B32")
                    head0 = (pair * 2) % heads
                    query = (pair * 2) // heads % seqlen_q
                    request = (pair * 2) // (heads * seqlen_q)
                    T.copy(o_raw[:2, :dim], O[request, query, head0 : head0 + 2, :])

    return tilelang.compile(main, target="ascend", out_idx=[])

def _combine_blocks(works: int, blocks: int) -> int:
    """Minimal combine grid that keeps the same max works-per-core depth."""
    if works <= blocks:
        return works
    depth = (works + blocks - 1) // blocks
    return (works + depth - 1) // depth


@functools.lru_cache(maxsize=64)
def _build_combine(batch: int, seqlen_q: int, heads: int, dim: int, dtype: str, blocks: int, n_splits: int,
                   h1_slots: int = 0, h1_per: int = 0, h1_rem: int = 0):
    works = batch * seqlen_q * heads
    stat_cols = max(8, n_splits)
    h1_split_const = h1_rem * (h1_per + 1) if h1_slots else 0

    def _h1_blk(x):
        if h1_rem == 0:
            return x // h1_per
        return T.Select(x < h1_split_const, x // (h1_per + 1),
                        h1_rem + (x - h1_split_const) // h1_per)

    @T.prim_func
    def main(
        PartMax: T.Tensor((works, stat_cols), "float32"),
        PartSum: T.Tensor((works, stat_cols), "float32"),
        PartAcc: T.Tensor((works, n_splits, dim), "float32"),
        O: T.Tensor((batch, seqlen_q, heads, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            pacc_ub = T.alloc_shared((n_splits, dim), "float32")
            pmax_ub = T.alloc_shared((stat_cols,), "float32")
            psum_ub = T.alloc_shared((stat_cols,), "float32")
            o_raw = T.alloc_shared((dim,), dtype)
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    head = work % heads
                    query = work // heads % seqlen_q
                    request = work // (heads * seqlen_q)
                    if h1_slots:
                        b0 = _h1_blk(work * h1_slots)
                        b1 = _h1_blk(work * h1_slots + h1_slots - 1)
                        pieces = b1 - b0 + 1
                        T.copy(PartMax[work, :pieces], pmax_ub[:pieces])
                        T.copy(PartSum[work, :pieces], psum_ub[:pieces])
                        T.copy(PartAcc[work, :pieces, :], pacc_ub[:pieces, :])
                    else:
                        pieces = n_splits
                        T.copy(PartMax[work, :], pmax_ub)
                        T.copy(PartSum[work, :], psum_ub)
                        T.copy(PartAcc[work, :, :], pacc_ub)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        mvec = T.simd.alloc_local(1, "float32")
                        a0 = T.simd.alloc_local(1, "float32")
                        a1 = T.simd.alloc_local(1, "float32")
                        sm = T.simd.alloc_local(1, "float32")
                        mvec[0] = T.simd.vld(pmax_ub[0], dist="BRC_B32")
                        for s in T.serial(1, pieces):
                            mvec[0] = T.simd.vmax(
                                mvec[0],
                                T.simd.vld(pmax_ub[s], dist="BRC_B32"),
                                mask,
                            )
                        a0[0] = T.simd.vdup(T.float32(0.0), "float32")
                        if dim == 128:
                            a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                        sm[0] = T.simd.vdup(T.float32(0.0), "float32")
                        for s in T.serial(pieces):
                            w = T.simd.vexpdif(
                                T.simd.vld(pmax_ub[s], dist="BRC_B32"), mvec[0], mask
                            )
                            sm[0] = T.simd.vadd(
                                sm[0],
                                T.simd.vmul(
                                    w,
                                    T.simd.vld(psum_ub[s], dist="BRC_B32"),
                                    mask,
                                ),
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
                        denom = T.simd.vmax(
                            sm[0],
                            T.simd.vdup(T.float32(1.0e-30), "float32"),
                            mask,
                        )
                        inv = T.simd.vdiv(
                            T.simd.vdup(T.float32(1.0), "float32"), denom, mask
                        )
                        out0 = T.simd.vcvt(
                            T.simd.vmul(a0[0], inv, mask),
                            dtype,
                            mask,
                            sat=False,
                        )
                        T.simd.vsts(o_raw[0], out0, mask, dist="PK_B32")
                        if dim == 128:
                            out1 = T.simd.vcvt(
                                T.simd.vmul(a1[0], inv, mask),
                                dtype,
                                mask,
                                sat=False,
                            )
                            T.simd.vsts(o_raw[64], out1, mask, dist="PK_B32")
                    T.copy(o_raw[:dim], O[request, query, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[])
@functools.lru_cache(maxsize=64)
def _build_simd_qgroup(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int, n_splits: int,
):
    """Query-group shared-KV SIMD decode (2 <= seqlen_q <= 8, dim in {64,128}).

    One work item owns all ``seqlen_q`` queries of one (batch, head) pair (and a
    page split when ``n_splits > 1``): every K/V page is loaded once into the
    static-parity UB buffers and reused for all queries, each with its own causal
    visible-length bound and independent online-softmax state.
    """
    works = batch * seqlen_q * heads
    stat_cols = max(8, n_splits)
    bh_works = batch * heads
    scale = dim**-0.5
    assert dim in (64, 128) and page_size % _SIMD_SUB == 0
    assert 2 <= seqlen_q <= 8
    kv = T.dynamic("kv")
    neg = -3.0e38
    tile = min(page_size, 128)
    subs_per_page = page_size // tile
    fused = dim == 64 and seqlen_q in (2, 4)

    @T.macro
    def _compute_query(q_ub, acc_ub, st_ub, s_ub, kbuf, vbuf, qi, rows):
        with T.SimdVF():
            mask = T.simd.pset(32)
            one = T.simd.pset(32, "PAT_VL1")
            if dim == 64:
                qp = T.simd.vld(q_ub[qi, 0])
                qa, _qb = T.simd.vintlv(
                    T.simd.vcvt(qp, "float32", part=0),
                    T.simd.vcvt(qp, "float32", part=1),
                )
                qv = T.simd.vmuls(qa, T.float32(scale), mask)
            else:
                qp = T.simd.vld(q_ub[qi, 0])
                qe = T.simd.vmuls(
                    T.simd.vcvt(qp, "float32", part=0), T.float32(scale), mask)
                qo = T.simd.vmuls(
                    T.simd.vcvt(qp, "float32", part=1), T.float32(scale), mask)
            a0 = T.simd.alloc_local(1, "float32")
            a1 = T.simd.alloc_local(1, "float32")
            mv = T.simd.alloc_local(1, "float32")
            lv = T.simd.alloc_local(1, "float32")
            oldm = T.simd.alloc_local(1, "float32")
            if dim == 64:
                mx = T.simd.alloc_local(1, "float32")
                ps = T.simd.alloc_local(1, "float32")
            a0[0] = T.simd.vld(acc_ub[qi, 0])
            if dim == 128:
                a1[0] = T.simd.vld(acc_ub[qi, 64])
            else:
                a1[0] = T.simd.vdup(T.float32(0.0), "float32")
            mv[0] = T.simd.vld(st_ub[qi * 16], dist="BRC_B32")
            lv[0] = T.simd.vld(st_ub[qi * 16 + 8], dist="BRC_B32")
            for sb in T.serial(T.ceildiv(rows, _SIMD_SUB)):
                base = sb * _SIMD_SUB
                valid = T.min(_SIMD_SUB, rows - base)
                oldm[0] = mv[0]
                if dim == 64:
                    if valid == _SIMD_SUB:
                        for r2 in T.serial(_SIMD_SUB // 2):
                            packed = T.simd.vld(kbuf[base + r2 * 2, 0])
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
                            packed = T.simd.vld(kbuf[base + r2 * 2, 0])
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
                        packed = T.simd.vld(kbuf[base + r, 0])
                        prod = T.simd.vadd(
                            T.simd.vmul(T.simd.vcvt(packed, "float32", part=0), qe, mask),
                            T.simd.vmul(T.simd.vcvt(packed, "float32", part=1), qo, mask),
                            mask)
                        mv[0] = T.simd.vmax(
                            mv[0], T.simd.vdupv(T.simd.vcadd(prod, mask), mask), mask)
                alpha = T.simd.vexp(T.simd.vsub(oldm[0], mv[0], mask), mask)
                lv[0] = T.simd.vmul(lv[0], alpha, mask)
                a0[0] = T.simd.vmul(a0[0], alpha, mask)
                if dim == 128:
                    a1[0] = T.simd.vmul(a1[0], alpha, mask)
                if dim == 64:
                    if valid == _SIMD_SUB:
                        for r2 in T.serial(_SIMD_SUB // 2):
                            sa = T.simd.vld(s_ub[r2 * 2, 0])
                            sbv = T.simd.vld(s_ub[r2 * 2 + 1, 0])
                            pa = T.simd.vexpdif(sa, mv[0], mask)
                            pb = T.simd.vexpdif(sbv, mv[0], mask)
                            ps[0] = T.simd.vadd(pa, pb, mask)
                            lv[0] = T.simd.vadd(lv[0], ps[0], mask)
                            packedv = T.simd.vld(vbuf[base + r2 * 2, 0])
                            vva, vvb = T.simd.vintlv(
                                T.simd.vcvt(packedv, "float32", part=0),
                                T.simd.vcvt(packedv, "float32", part=1),
                            )
                            T.simd.vmula(a0[0], vva, pa, mask)
                            T.simd.vmula(a0[0], vvb, pb, mask)
                    else:
                        for r2 in T.serial(T.ceildiv(valid, 2)):
                            packed = T.simd.vld(kbuf[base + r2 * 2, 0])
                            va, vb = T.simd.vintlv(
                                T.simd.vcvt(packed, "float32", part=0),
                                T.simd.vcvt(packed, "float32", part=1),
                            )
                            pa = T.simd.vexpdif(
                                T.simd.vdupv(T.simd.vcadd(
                                    T.simd.vmul(va, qv, mask), mask), mask),
                                mv[0], mask)
                            lv[0] = T.simd.vadd(lv[0], pa, mask)
                            packedv = T.simd.vld(vbuf[base + r2 * 2, 0])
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
                        packed = T.simd.vld(kbuf[base + r, 0])
                        prod = T.simd.vadd(
                            T.simd.vmul(T.simd.vcvt(packed, "float32", part=0), qe, mask),
                            T.simd.vmul(T.simd.vcvt(packed, "float32", part=1), qo, mask),
                            mask)
                        p = T.simd.vexpdif(
                            T.simd.vdupv(T.simd.vcadd(prod, mask), mask), mv[0], mask)
                        lv[0] = T.simd.vadd(lv[0], p, mask)
                        packedv = T.simd.vld(vbuf[base + r, 0])
                        T.simd.vmula(
                            a0[0], T.simd.vcvt(packedv, "float32", part=0), p, mask)
                        T.simd.vmula(
                            a1[0], T.simd.vcvt(packedv, "float32", part=1), p, mask)
            T.simd.vsts(acc_ub[qi, 0], a0[0], mask)
            if dim == 128:
                T.simd.vsts(acc_ub[qi, 64], a1[0], mask)
            T.simd.vsts(st_ub[qi * 16], mv[0], one, extent=1)
            T.simd.vsts(st_ub[qi * 16 + 8], lv[0], one, extent=1)

    if seqlen_q == 4:
        @T.macro
        def _compute_group4(q_ub, acc_ub, st_ub, s_ub, kbuf, vbuf, rows0, rows1, rows2, rows3):
            with T.SimdVF():
                mask = T.simd.pset(32)
                one = T.simd.pset(32, "PAT_VL1")
                qp0 = T.simd.vld(q_ub[0, 0])
                qa0, qb0 = T.simd.vintlv(
                    T.simd.vcvt(qp0, "float32", part=0),
                    T.simd.vcvt(qp0, "float32", part=1),
                )
                qv0 = T.simd.vmuls(qa0, T.float32(scale), mask)
                qp1 = T.simd.vld(q_ub[1, 0])
                qa1, qb1 = T.simd.vintlv(
                    T.simd.vcvt(qp1, "float32", part=0),
                    T.simd.vcvt(qp1, "float32", part=1),
                )
                qv1 = T.simd.vmuls(qa1, T.float32(scale), mask)
                qp2 = T.simd.vld(q_ub[2, 0])
                qa2, qb2 = T.simd.vintlv(
                    T.simd.vcvt(qp2, "float32", part=0),
                    T.simd.vcvt(qp2, "float32", part=1),
                )
                qv2 = T.simd.vmuls(qa2, T.float32(scale), mask)
                qp3 = T.simd.vld(q_ub[3, 0])
                qa3, qb3 = T.simd.vintlv(
                    T.simd.vcvt(qp3, "float32", part=0),
                    T.simd.vcvt(qp3, "float32", part=1),
                )
                qv3 = T.simd.vmuls(qa3, T.float32(scale), mask)
                a0 = T.simd.alloc_local(1, "float32")
                m0 = T.simd.alloc_local(1, "float32")
                l0 = T.simd.alloc_local(1, "float32")
                old0 = T.simd.alloc_local(1, "float32")
                mx0 = T.simd.alloc_local(1, "float32")
                ps0 = T.simd.alloc_local(1, "float32")
                a1 = T.simd.alloc_local(1, "float32")
                m1 = T.simd.alloc_local(1, "float32")
                l1 = T.simd.alloc_local(1, "float32")
                old1 = T.simd.alloc_local(1, "float32")
                mx1 = T.simd.alloc_local(1, "float32")
                ps1 = T.simd.alloc_local(1, "float32")
                a2 = T.simd.alloc_local(1, "float32")
                m2 = T.simd.alloc_local(1, "float32")
                l2 = T.simd.alloc_local(1, "float32")
                old2 = T.simd.alloc_local(1, "float32")
                mx2 = T.simd.alloc_local(1, "float32")
                ps2 = T.simd.alloc_local(1, "float32")
                a3 = T.simd.alloc_local(1, "float32")
                m3 = T.simd.alloc_local(1, "float32")
                l3 = T.simd.alloc_local(1, "float32")
                old3 = T.simd.alloc_local(1, "float32")
                mx3 = T.simd.alloc_local(1, "float32")
                ps3 = T.simd.alloc_local(1, "float32")
                a0[0] = T.simd.vld(acc_ub[0, 0])
                m0[0] = T.simd.vld(st_ub[0 * 16], dist="BRC_B32")
                l0[0] = T.simd.vld(st_ub[0 * 16 + 8], dist="BRC_B32")
                a1[0] = T.simd.vld(acc_ub[1, 0])
                m1[0] = T.simd.vld(st_ub[1 * 16], dist="BRC_B32")
                l1[0] = T.simd.vld(st_ub[1 * 16 + 8], dist="BRC_B32")
                a2[0] = T.simd.vld(acc_ub[2, 0])
                m2[0] = T.simd.vld(st_ub[2 * 16], dist="BRC_B32")
                l2[0] = T.simd.vld(st_ub[2 * 16 + 8], dist="BRC_B32")
                a3[0] = T.simd.vld(acc_ub[3, 0])
                m3[0] = T.simd.vld(st_ub[3 * 16], dist="BRC_B32")
                l3[0] = T.simd.vld(st_ub[3 * 16 + 8], dist="BRC_B32")
                rows_max = T.max(0, T.max(T.max(rows0, rows1), T.max(rows2, rows3)))
                rows_min = T.min(T.min(rows0, rows1), T.min(rows2, rows3))
                for sb in T.serial(T.ceildiv(rows_max, _SIMD_SUB)):
                    base = sb * _SIMD_SUB
                    old0[0] = m0[0]
                    old1[0] = m1[0]
                    old2[0] = m2[0]
                    old3[0] = m3[0]
                    if rows_min >= base + _SIMD_SUB:
                        for r2 in T.serial(_SIMD_SUB // 2):
                            packed = T.simd.vld(kbuf[base + r2 * 2, 0])
                            va, vb = T.simd.vintlv(
                                T.simd.vcvt(packed, "float32", part=0),
                                T.simd.vcvt(packed, "float32", part=1),
                            )
                            sa0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv0, mask), mask), mask)
                            sb0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv0, mask), mask), mask)
                            T.simd.vsts(s_ub[0, r2 * 2, 0], sa0, one, extent=1)
                            T.simd.vsts(s_ub[0, r2 * 2 + 1, 0], sb0, one, extent=1)
                            mx0[0] = T.simd.vmax(sa0, sb0, mask)
                            m0[0] = T.simd.vmax(m0[0], mx0[0], mask)
                            sa1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv1, mask), mask), mask)
                            sb1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv1, mask), mask), mask)
                            T.simd.vsts(s_ub[1, r2 * 2, 0], sa1, one, extent=1)
                            T.simd.vsts(s_ub[1, r2 * 2 + 1, 0], sb1, one, extent=1)
                            mx1[0] = T.simd.vmax(sa1, sb1, mask)
                            m1[0] = T.simd.vmax(m1[0], mx1[0], mask)
                            sa2 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv2, mask), mask), mask)
                            sb2 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv2, mask), mask), mask)
                            T.simd.vsts(s_ub[2, r2 * 2, 0], sa2, one, extent=1)
                            T.simd.vsts(s_ub[2, r2 * 2 + 1, 0], sb2, one, extent=1)
                            mx2[0] = T.simd.vmax(sa2, sb2, mask)
                            m2[0] = T.simd.vmax(m2[0], mx2[0], mask)
                            sa3 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv3, mask), mask), mask)
                            sb3 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv3, mask), mask), mask)
                            T.simd.vsts(s_ub[3, r2 * 2, 0], sa3, one, extent=1)
                            T.simd.vsts(s_ub[3, r2 * 2 + 1, 0], sb3, one, extent=1)
                            mx3[0] = T.simd.vmax(sa3, sb3, mask)
                            m3[0] = T.simd.vmax(m3[0], mx3[0], mask)
                    else:
                        max_valid = T.min(_SIMD_SUB, rows_max - base)
                        for r2 in T.serial(T.ceildiv(max_valid, 2)):
                            packed = T.simd.vld(kbuf[base + r2 * 2, 0])
                            va, vb = T.simd.vintlv(
                                T.simd.vcvt(packed, "float32", part=0),
                                T.simd.vcvt(packed, "float32", part=1),
                            )
                            if base + r2 * 2 < rows0:
                                sa0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv0, mask), mask), mask)
                                T.simd.vsts(s_ub[0, r2 * 2, 0], sa0, one, extent=1)
                                m0[0] = T.simd.vmax(m0[0], sa0, mask)
                            if base + r2 * 2 + 1 < rows0:
                                sb0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv0, mask), mask), mask)
                                T.simd.vsts(s_ub[0, r2 * 2 + 1, 0], sb0, one, extent=1)
                                m0[0] = T.simd.vmax(m0[0], sb0, mask)
                            if base + r2 * 2 < rows1:
                                sa1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv1, mask), mask), mask)
                                T.simd.vsts(s_ub[1, r2 * 2, 0], sa1, one, extent=1)
                                m1[0] = T.simd.vmax(m1[0], sa1, mask)
                            if base + r2 * 2 + 1 < rows1:
                                sb1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv1, mask), mask), mask)
                                T.simd.vsts(s_ub[1, r2 * 2 + 1, 0], sb1, one, extent=1)
                                m1[0] = T.simd.vmax(m1[0], sb1, mask)
                            if base + r2 * 2 < rows2:
                                sa2 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv2, mask), mask), mask)
                                T.simd.vsts(s_ub[2, r2 * 2, 0], sa2, one, extent=1)
                                m2[0] = T.simd.vmax(m2[0], sa2, mask)
                            if base + r2 * 2 + 1 < rows2:
                                sb2 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv2, mask), mask), mask)
                                T.simd.vsts(s_ub[2, r2 * 2 + 1, 0], sb2, one, extent=1)
                                m2[0] = T.simd.vmax(m2[0], sb2, mask)
                            if base + r2 * 2 < rows3:
                                sa3 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv3, mask), mask), mask)
                                T.simd.vsts(s_ub[3, r2 * 2, 0], sa3, one, extent=1)
                                m3[0] = T.simd.vmax(m3[0], sa3, mask)
                            if base + r2 * 2 + 1 < rows3:
                                sb3 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv3, mask), mask), mask)
                                T.simd.vsts(s_ub[3, r2 * 2 + 1, 0], sb3, one, extent=1)
                                m3[0] = T.simd.vmax(m3[0], sb3, mask)
                    alpha0 = T.simd.vexp(T.simd.vsub(old0[0], m0[0], mask), mask)
                    l0[0] = T.simd.vmul(l0[0], alpha0, mask)
                    a0[0] = T.simd.vmul(a0[0], alpha0, mask)
                    alpha1 = T.simd.vexp(T.simd.vsub(old1[0], m1[0], mask), mask)
                    l1[0] = T.simd.vmul(l1[0], alpha1, mask)
                    a1[0] = T.simd.vmul(a1[0], alpha1, mask)
                    alpha2 = T.simd.vexp(T.simd.vsub(old2[0], m2[0], mask), mask)
                    l2[0] = T.simd.vmul(l2[0], alpha2, mask)
                    a2[0] = T.simd.vmul(a2[0], alpha2, mask)
                    alpha3 = T.simd.vexp(T.simd.vsub(old3[0], m3[0], mask), mask)
                    l3[0] = T.simd.vmul(l3[0], alpha3, mask)
                    a3[0] = T.simd.vmul(a3[0], alpha3, mask)
                    if rows_min >= base + _SIMD_SUB:
                        for r2 in T.serial(_SIMD_SUB // 2):
                            packedv = T.simd.vld(vbuf[base + r2 * 2, 0])
                            vva, vvb = T.simd.vintlv(
                                T.simd.vcvt(packedv, "float32", part=0),
                                T.simd.vcvt(packedv, "float32", part=1),
                            )
                            sa = T.simd.vld(s_ub[0, r2 * 2, 0], dist="BRC_B32")
                            sbv = T.simd.vld(s_ub[0, r2 * 2 + 1, 0], dist="BRC_B32")
                            pa0 = T.simd.vexpdif(sa, m0[0], mask)
                            pb0 = T.simd.vexpdif(sbv, m0[0], mask)
                            ps0[0] = T.simd.vadd(pa0, pb0, mask)
                            l0[0] = T.simd.vadd(l0[0], ps0[0], mask)
                            T.simd.vmula(a0[0], vva, pa0, mask)
                            T.simd.vmula(a0[0], vvb, pb0, mask)
                            sa = T.simd.vld(s_ub[1, r2 * 2, 0], dist="BRC_B32")
                            sbv = T.simd.vld(s_ub[1, r2 * 2 + 1, 0], dist="BRC_B32")
                            pa1 = T.simd.vexpdif(sa, m1[0], mask)
                            pb1 = T.simd.vexpdif(sbv, m1[0], mask)
                            ps1[0] = T.simd.vadd(pa1, pb1, mask)
                            l1[0] = T.simd.vadd(l1[0], ps1[0], mask)
                            T.simd.vmula(a1[0], vva, pa1, mask)
                            T.simd.vmula(a1[0], vvb, pb1, mask)
                            sa = T.simd.vld(s_ub[2, r2 * 2, 0], dist="BRC_B32")
                            sbv = T.simd.vld(s_ub[2, r2 * 2 + 1, 0], dist="BRC_B32")
                            pa2 = T.simd.vexpdif(sa, m2[0], mask)
                            pb2 = T.simd.vexpdif(sbv, m2[0], mask)
                            ps2[0] = T.simd.vadd(pa2, pb2, mask)
                            l2[0] = T.simd.vadd(l2[0], ps2[0], mask)
                            T.simd.vmula(a2[0], vva, pa2, mask)
                            T.simd.vmula(a2[0], vvb, pb2, mask)
                            sa = T.simd.vld(s_ub[3, r2 * 2, 0], dist="BRC_B32")
                            sbv = T.simd.vld(s_ub[3, r2 * 2 + 1, 0], dist="BRC_B32")
                            pa3 = T.simd.vexpdif(sa, m3[0], mask)
                            pb3 = T.simd.vexpdif(sbv, m3[0], mask)
                            ps3[0] = T.simd.vadd(pa3, pb3, mask)
                            l3[0] = T.simd.vadd(l3[0], ps3[0], mask)
                            T.simd.vmula(a3[0], vva, pa3, mask)
                            T.simd.vmula(a3[0], vvb, pb3, mask)
                    else:
                        max_valid = T.min(_SIMD_SUB, rows_max - base)
                        for r2 in T.serial(T.ceildiv(max_valid, 2)):
                            packedv = T.simd.vld(vbuf[base + r2 * 2, 0])
                            vva, vvb = T.simd.vintlv(
                                T.simd.vcvt(packedv, "float32", part=0),
                                T.simd.vcvt(packedv, "float32", part=1),
                            )
                            if base + r2 * 2 < rows0:
                                pa0 = T.simd.vexpdif(T.simd.vld(s_ub[0, r2 * 2, 0], dist="BRC_B32"), m0[0], mask)
                                l0[0] = T.simd.vadd(l0[0], pa0, mask)
                                T.simd.vmula(a0[0], vva, pa0, mask)
                            if base + r2 * 2 + 1 < rows0:
                                pb0 = T.simd.vexpdif(T.simd.vld(s_ub[0, r2 * 2 + 1, 0], dist="BRC_B32"), m0[0], mask)
                                l0[0] = T.simd.vadd(l0[0], pb0, mask)
                                T.simd.vmula(a0[0], vvb, pb0, mask)
                            if base + r2 * 2 < rows1:
                                pa1 = T.simd.vexpdif(T.simd.vld(s_ub[1, r2 * 2, 0], dist="BRC_B32"), m1[0], mask)
                                l1[0] = T.simd.vadd(l1[0], pa1, mask)
                                T.simd.vmula(a1[0], vva, pa1, mask)
                            if base + r2 * 2 + 1 < rows1:
                                pb1 = T.simd.vexpdif(T.simd.vld(s_ub[1, r2 * 2 + 1, 0], dist="BRC_B32"), m1[0], mask)
                                l1[0] = T.simd.vadd(l1[0], pb1, mask)
                                T.simd.vmula(a1[0], vvb, pb1, mask)
                            if base + r2 * 2 < rows2:
                                pa2 = T.simd.vexpdif(T.simd.vld(s_ub[2, r2 * 2, 0], dist="BRC_B32"), m2[0], mask)
                                l2[0] = T.simd.vadd(l2[0], pa2, mask)
                                T.simd.vmula(a2[0], vva, pa2, mask)
                            if base + r2 * 2 + 1 < rows2:
                                pb2 = T.simd.vexpdif(T.simd.vld(s_ub[2, r2 * 2 + 1, 0], dist="BRC_B32"), m2[0], mask)
                                l2[0] = T.simd.vadd(l2[0], pb2, mask)
                                T.simd.vmula(a2[0], vvb, pb2, mask)
                            if base + r2 * 2 < rows3:
                                pa3 = T.simd.vexpdif(T.simd.vld(s_ub[3, r2 * 2, 0], dist="BRC_B32"), m3[0], mask)
                                l3[0] = T.simd.vadd(l3[0], pa3, mask)
                                T.simd.vmula(a3[0], vva, pa3, mask)
                            if base + r2 * 2 + 1 < rows3:
                                pb3 = T.simd.vexpdif(T.simd.vld(s_ub[3, r2 * 2 + 1, 0], dist="BRC_B32"), m3[0], mask)
                                l3[0] = T.simd.vadd(l3[0], pb3, mask)
                                T.simd.vmula(a3[0], vvb, pb3, mask)
                T.simd.vsts(acc_ub[0, 0], a0[0], mask)
                T.simd.vsts(st_ub[0 * 16], m0[0], one, extent=1)
                T.simd.vsts(st_ub[0 * 16 + 8], l0[0], one, extent=1)
                T.simd.vsts(acc_ub[1, 0], a1[0], mask)
                T.simd.vsts(st_ub[1 * 16], m1[0], one, extent=1)
                T.simd.vsts(st_ub[1 * 16 + 8], l1[0], one, extent=1)
                T.simd.vsts(acc_ub[2, 0], a2[0], mask)
                T.simd.vsts(st_ub[2 * 16], m2[0], one, extent=1)
                T.simd.vsts(st_ub[2 * 16 + 8], l2[0], one, extent=1)
                T.simd.vsts(acc_ub[3, 0], a3[0], mask)
                T.simd.vsts(st_ub[3 * 16], m3[0], one, extent=1)
                T.simd.vsts(st_ub[3 * 16 + 8], l3[0], one, extent=1)
        @T.macro
        def _compute_group4_full(q_ub, acc_ub, st_ub, s_ub, kbuf, vbuf):
            with T.SimdVF():
                mask = T.simd.pset(32)
                one = T.simd.pset(32, "PAT_VL1")
                qp0 = T.simd.vld(q_ub[0, 0])
                qa0, qb0 = T.simd.vintlv(
                    T.simd.vcvt(qp0, "float32", part=0),
                    T.simd.vcvt(qp0, "float32", part=1),
                )
                qv0 = T.simd.vmuls(qa0, T.float32(scale), mask)
                qp1 = T.simd.vld(q_ub[1, 0])
                qa1, qb1 = T.simd.vintlv(
                    T.simd.vcvt(qp1, "float32", part=0),
                    T.simd.vcvt(qp1, "float32", part=1),
                )
                qv1 = T.simd.vmuls(qa1, T.float32(scale), mask)
                qp2 = T.simd.vld(q_ub[2, 0])
                qa2, qb2 = T.simd.vintlv(
                    T.simd.vcvt(qp2, "float32", part=0),
                    T.simd.vcvt(qp2, "float32", part=1),
                )
                qv2 = T.simd.vmuls(qa2, T.float32(scale), mask)
                qp3 = T.simd.vld(q_ub[3, 0])
                qa3, qb3 = T.simd.vintlv(
                    T.simd.vcvt(qp3, "float32", part=0),
                    T.simd.vcvt(qp3, "float32", part=1),
                )
                qv3 = T.simd.vmuls(qa3, T.float32(scale), mask)
                a0 = T.simd.alloc_local(1, "float32")
                m0 = T.simd.alloc_local(1, "float32")
                l0 = T.simd.alloc_local(1, "float32")
                old0 = T.simd.alloc_local(1, "float32")
                mx0 = T.simd.alloc_local(1, "float32")
                ps0 = T.simd.alloc_local(1, "float32")
                a1 = T.simd.alloc_local(1, "float32")
                m1 = T.simd.alloc_local(1, "float32")
                l1 = T.simd.alloc_local(1, "float32")
                old1 = T.simd.alloc_local(1, "float32")
                mx1 = T.simd.alloc_local(1, "float32")
                ps1 = T.simd.alloc_local(1, "float32")
                a2 = T.simd.alloc_local(1, "float32")
                m2 = T.simd.alloc_local(1, "float32")
                l2 = T.simd.alloc_local(1, "float32")
                old2 = T.simd.alloc_local(1, "float32")
                mx2 = T.simd.alloc_local(1, "float32")
                ps2 = T.simd.alloc_local(1, "float32")
                a3 = T.simd.alloc_local(1, "float32")
                m3 = T.simd.alloc_local(1, "float32")
                l3 = T.simd.alloc_local(1, "float32")
                old3 = T.simd.alloc_local(1, "float32")
                mx3 = T.simd.alloc_local(1, "float32")
                ps3 = T.simd.alloc_local(1, "float32")
                a0[0] = T.simd.vld(acc_ub[0, 0])
                m0[0] = T.simd.vld(st_ub[0 * 16], dist="BRC_B32")
                l0[0] = T.simd.vld(st_ub[0 * 16 + 8], dist="BRC_B32")
                a1[0] = T.simd.vld(acc_ub[1, 0])
                m1[0] = T.simd.vld(st_ub[1 * 16], dist="BRC_B32")
                l1[0] = T.simd.vld(st_ub[1 * 16 + 8], dist="BRC_B32")
                a2[0] = T.simd.vld(acc_ub[2, 0])
                m2[0] = T.simd.vld(st_ub[2 * 16], dist="BRC_B32")
                l2[0] = T.simd.vld(st_ub[2 * 16 + 8], dist="BRC_B32")
                a3[0] = T.simd.vld(acc_ub[3, 0])
                m3[0] = T.simd.vld(st_ub[3 * 16], dist="BRC_B32")
                l3[0] = T.simd.vld(st_ub[3 * 16 + 8], dist="BRC_B32")
                for sb in T.serial(tile // _SIMD_SUB):
                    base = sb * _SIMD_SUB
                    old0[0] = m0[0]
                    old1[0] = m1[0]
                    old2[0] = m2[0]
                    old3[0] = m3[0]
                    for r2 in T.serial(_SIMD_SUB // 2):
                        packed = T.simd.vld(kbuf[base + r2 * 2, 0])
                        va, vb = T.simd.vintlv(
                            T.simd.vcvt(packed, "float32", part=0),
                            T.simd.vcvt(packed, "float32", part=1),
                        )
                        sa0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv0, mask), mask), mask)
                        sb0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv0, mask), mask), mask)
                        T.simd.vsts(s_ub[0, r2 * 2, 0], sa0, one, extent=1)
                        T.simd.vsts(s_ub[0, r2 * 2 + 1, 0], sb0, one, extent=1)
                        mx0[0] = T.simd.vmax(sa0, sb0, mask)
                        m0[0] = T.simd.vmax(m0[0], mx0[0], mask)
                        sa1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv1, mask), mask), mask)
                        sb1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv1, mask), mask), mask)
                        T.simd.vsts(s_ub[1, r2 * 2, 0], sa1, one, extent=1)
                        T.simd.vsts(s_ub[1, r2 * 2 + 1, 0], sb1, one, extent=1)
                        mx1[0] = T.simd.vmax(sa1, sb1, mask)
                        m1[0] = T.simd.vmax(m1[0], mx1[0], mask)
                        sa2 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv2, mask), mask), mask)
                        sb2 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv2, mask), mask), mask)
                        T.simd.vsts(s_ub[2, r2 * 2, 0], sa2, one, extent=1)
                        T.simd.vsts(s_ub[2, r2 * 2 + 1, 0], sb2, one, extent=1)
                        mx2[0] = T.simd.vmax(sa2, sb2, mask)
                        m2[0] = T.simd.vmax(m2[0], mx2[0], mask)
                        sa3 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv3, mask), mask), mask)
                        sb3 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv3, mask), mask), mask)
                        T.simd.vsts(s_ub[3, r2 * 2, 0], sa3, one, extent=1)
                        T.simd.vsts(s_ub[3, r2 * 2 + 1, 0], sb3, one, extent=1)
                        mx3[0] = T.simd.vmax(sa3, sb3, mask)
                        m3[0] = T.simd.vmax(m3[0], mx3[0], mask)
                    alpha0 = T.simd.vexp(T.simd.vsub(old0[0], m0[0], mask), mask)
                    l0[0] = T.simd.vmul(l0[0], alpha0, mask)
                    a0[0] = T.simd.vmul(a0[0], alpha0, mask)
                    alpha1 = T.simd.vexp(T.simd.vsub(old1[0], m1[0], mask), mask)
                    l1[0] = T.simd.vmul(l1[0], alpha1, mask)
                    a1[0] = T.simd.vmul(a1[0], alpha1, mask)
                    alpha2 = T.simd.vexp(T.simd.vsub(old2[0], m2[0], mask), mask)
                    l2[0] = T.simd.vmul(l2[0], alpha2, mask)
                    a2[0] = T.simd.vmul(a2[0], alpha2, mask)
                    alpha3 = T.simd.vexp(T.simd.vsub(old3[0], m3[0], mask), mask)
                    l3[0] = T.simd.vmul(l3[0], alpha3, mask)
                    a3[0] = T.simd.vmul(a3[0], alpha3, mask)
                    for r2 in T.serial(_SIMD_SUB // 2):
                        packedv = T.simd.vld(vbuf[base + r2 * 2, 0])
                        vva, vvb = T.simd.vintlv(
                            T.simd.vcvt(packedv, "float32", part=0),
                            T.simd.vcvt(packedv, "float32", part=1),
                        )
                        sa = T.simd.vld(s_ub[0, r2 * 2, 0], dist="BRC_B32")
                        sbv = T.simd.vld(s_ub[0, r2 * 2 + 1, 0], dist="BRC_B32")
                        pa0 = T.simd.vexpdif(sa, m0[0], mask)
                        pb0 = T.simd.vexpdif(sbv, m0[0], mask)
                        ps0[0] = T.simd.vadd(pa0, pb0, mask)
                        l0[0] = T.simd.vadd(l0[0], ps0[0], mask)
                        T.simd.vmula(a0[0], vva, pa0, mask)
                        T.simd.vmula(a0[0], vvb, pb0, mask)
                        sa = T.simd.vld(s_ub[1, r2 * 2, 0], dist="BRC_B32")
                        sbv = T.simd.vld(s_ub[1, r2 * 2 + 1, 0], dist="BRC_B32")
                        pa1 = T.simd.vexpdif(sa, m1[0], mask)
                        pb1 = T.simd.vexpdif(sbv, m1[0], mask)
                        ps1[0] = T.simd.vadd(pa1, pb1, mask)
                        l1[0] = T.simd.vadd(l1[0], ps1[0], mask)
                        T.simd.vmula(a1[0], vva, pa1, mask)
                        T.simd.vmula(a1[0], vvb, pb1, mask)
                        sa = T.simd.vld(s_ub[2, r2 * 2, 0], dist="BRC_B32")
                        sbv = T.simd.vld(s_ub[2, r2 * 2 + 1, 0], dist="BRC_B32")
                        pa2 = T.simd.vexpdif(sa, m2[0], mask)
                        pb2 = T.simd.vexpdif(sbv, m2[0], mask)
                        ps2[0] = T.simd.vadd(pa2, pb2, mask)
                        l2[0] = T.simd.vadd(l2[0], ps2[0], mask)
                        T.simd.vmula(a2[0], vva, pa2, mask)
                        T.simd.vmula(a2[0], vvb, pb2, mask)
                        sa = T.simd.vld(s_ub[3, r2 * 2, 0], dist="BRC_B32")
                        sbv = T.simd.vld(s_ub[3, r2 * 2 + 1, 0], dist="BRC_B32")
                        pa3 = T.simd.vexpdif(sa, m3[0], mask)
                        pb3 = T.simd.vexpdif(sbv, m3[0], mask)
                        ps3[0] = T.simd.vadd(pa3, pb3, mask)
                        l3[0] = T.simd.vadd(l3[0], ps3[0], mask)
                        T.simd.vmula(a3[0], vva, pa3, mask)
                        T.simd.vmula(a3[0], vvb, pb3, mask)
                T.simd.vsts(acc_ub[0, 0], a0[0], mask)
                T.simd.vsts(st_ub[0 * 16], m0[0], one, extent=1)
                T.simd.vsts(st_ub[0 * 16 + 8], l0[0], one, extent=1)
                T.simd.vsts(acc_ub[1, 0], a1[0], mask)
                T.simd.vsts(st_ub[1 * 16], m1[0], one, extent=1)
                T.simd.vsts(st_ub[1 * 16 + 8], l1[0], one, extent=1)
                T.simd.vsts(acc_ub[2, 0], a2[0], mask)
                T.simd.vsts(st_ub[2 * 16], m2[0], one, extent=1)
                T.simd.vsts(st_ub[2 * 16 + 8], l2[0], one, extent=1)
                T.simd.vsts(acc_ub[3, 0], a3[0], mask)
                T.simd.vsts(st_ub[3 * 16], m3[0], one, extent=1)
                T.simd.vsts(st_ub[3 * 16 + 8], l3[0], one, extent=1)
    elif seqlen_q == 2:
        @T.macro
        def _compute_group2(q_ub, acc_ub, st_ub, s_ub, kbuf, vbuf, rows0, rows1):
            with T.SimdVF():
                mask = T.simd.pset(32)
                one = T.simd.pset(32, "PAT_VL1")
                qp0 = T.simd.vld(q_ub[0, 0])
                qa0, qb0 = T.simd.vintlv(
                    T.simd.vcvt(qp0, "float32", part=0),
                    T.simd.vcvt(qp0, "float32", part=1),
                )
                qv0 = T.simd.vmuls(qa0, T.float32(scale), mask)
                qp1 = T.simd.vld(q_ub[1, 0])
                qa1, qb1 = T.simd.vintlv(
                    T.simd.vcvt(qp1, "float32", part=0),
                    T.simd.vcvt(qp1, "float32", part=1),
                )
                qv1 = T.simd.vmuls(qa1, T.float32(scale), mask)
                a0 = T.simd.alloc_local(1, "float32")
                m0 = T.simd.alloc_local(1, "float32")
                l0 = T.simd.alloc_local(1, "float32")
                old0 = T.simd.alloc_local(1, "float32")
                mx0 = T.simd.alloc_local(1, "float32")
                ps0 = T.simd.alloc_local(1, "float32")
                a1 = T.simd.alloc_local(1, "float32")
                m1 = T.simd.alloc_local(1, "float32")
                l1 = T.simd.alloc_local(1, "float32")
                old1 = T.simd.alloc_local(1, "float32")
                mx1 = T.simd.alloc_local(1, "float32")
                ps1 = T.simd.alloc_local(1, "float32")
                a0[0] = T.simd.vld(acc_ub[0, 0])
                m0[0] = T.simd.vld(st_ub[0 * 16], dist="BRC_B32")
                l0[0] = T.simd.vld(st_ub[0 * 16 + 8], dist="BRC_B32")
                a1[0] = T.simd.vld(acc_ub[1, 0])
                m1[0] = T.simd.vld(st_ub[1 * 16], dist="BRC_B32")
                l1[0] = T.simd.vld(st_ub[1 * 16 + 8], dist="BRC_B32")
                rows_max = T.max(0, T.max(rows0, rows1))
                rows_min = T.min(rows0, rows1)
                for sb in T.serial(T.ceildiv(rows_max, _SIMD_SUB)):
                    base = sb * _SIMD_SUB
                    old0[0] = m0[0]
                    old1[0] = m1[0]
                    if rows_min >= base + _SIMD_SUB:
                        for r2 in T.serial(_SIMD_SUB // 2):
                            packed = T.simd.vld(kbuf[base + r2 * 2, 0])
                            va, vb = T.simd.vintlv(
                                T.simd.vcvt(packed, "float32", part=0),
                                T.simd.vcvt(packed, "float32", part=1),
                            )
                            sa0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv0, mask), mask), mask)
                            sb0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv0, mask), mask), mask)
                            T.simd.vsts(s_ub[0, r2 * 2, 0], sa0, one, extent=1)
                            T.simd.vsts(s_ub[0, r2 * 2 + 1, 0], sb0, one, extent=1)
                            mx0[0] = T.simd.vmax(sa0, sb0, mask)
                            m0[0] = T.simd.vmax(m0[0], mx0[0], mask)
                            sa1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv1, mask), mask), mask)
                            sb1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv1, mask), mask), mask)
                            T.simd.vsts(s_ub[1, r2 * 2, 0], sa1, one, extent=1)
                            T.simd.vsts(s_ub[1, r2 * 2 + 1, 0], sb1, one, extent=1)
                            mx1[0] = T.simd.vmax(sa1, sb1, mask)
                            m1[0] = T.simd.vmax(m1[0], mx1[0], mask)
                    else:
                        max_valid = T.min(_SIMD_SUB, rows_max - base)
                        for r2 in T.serial(T.ceildiv(max_valid, 2)):
                            packed = T.simd.vld(kbuf[base + r2 * 2, 0])
                            va, vb = T.simd.vintlv(
                                T.simd.vcvt(packed, "float32", part=0),
                                T.simd.vcvt(packed, "float32", part=1),
                            )
                            if base + r2 * 2 < rows0:
                                sa0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv0, mask), mask), mask)
                                T.simd.vsts(s_ub[0, r2 * 2, 0], sa0, one, extent=1)
                                m0[0] = T.simd.vmax(m0[0], sa0, mask)
                            if base + r2 * 2 + 1 < rows0:
                                sb0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv0, mask), mask), mask)
                                T.simd.vsts(s_ub[0, r2 * 2 + 1, 0], sb0, one, extent=1)
                                m0[0] = T.simd.vmax(m0[0], sb0, mask)
                            if base + r2 * 2 < rows1:
                                sa1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv1, mask), mask), mask)
                                T.simd.vsts(s_ub[1, r2 * 2, 0], sa1, one, extent=1)
                                m1[0] = T.simd.vmax(m1[0], sa1, mask)
                            if base + r2 * 2 + 1 < rows1:
                                sb1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv1, mask), mask), mask)
                                T.simd.vsts(s_ub[1, r2 * 2 + 1, 0], sb1, one, extent=1)
                                m1[0] = T.simd.vmax(m1[0], sb1, mask)
                    alpha0 = T.simd.vexp(T.simd.vsub(old0[0], m0[0], mask), mask)
                    l0[0] = T.simd.vmul(l0[0], alpha0, mask)
                    a0[0] = T.simd.vmul(a0[0], alpha0, mask)
                    alpha1 = T.simd.vexp(T.simd.vsub(old1[0], m1[0], mask), mask)
                    l1[0] = T.simd.vmul(l1[0], alpha1, mask)
                    a1[0] = T.simd.vmul(a1[0], alpha1, mask)
                    if rows_min >= base + _SIMD_SUB:
                        for r2 in T.serial(_SIMD_SUB // 2):
                            packedv = T.simd.vld(vbuf[base + r2 * 2, 0])
                            vva, vvb = T.simd.vintlv(
                                T.simd.vcvt(packedv, "float32", part=0),
                                T.simd.vcvt(packedv, "float32", part=1),
                            )
                            sa = T.simd.vld(s_ub[0, r2 * 2, 0], dist="BRC_B32")
                            sbv = T.simd.vld(s_ub[0, r2 * 2 + 1, 0], dist="BRC_B32")
                            pa0 = T.simd.vexpdif(sa, m0[0], mask)
                            pb0 = T.simd.vexpdif(sbv, m0[0], mask)
                            ps0[0] = T.simd.vadd(pa0, pb0, mask)
                            l0[0] = T.simd.vadd(l0[0], ps0[0], mask)
                            T.simd.vmula(a0[0], vva, pa0, mask)
                            T.simd.vmula(a0[0], vvb, pb0, mask)
                            sa = T.simd.vld(s_ub[1, r2 * 2, 0], dist="BRC_B32")
                            sbv = T.simd.vld(s_ub[1, r2 * 2 + 1, 0], dist="BRC_B32")
                            pa1 = T.simd.vexpdif(sa, m1[0], mask)
                            pb1 = T.simd.vexpdif(sbv, m1[0], mask)
                            ps1[0] = T.simd.vadd(pa1, pb1, mask)
                            l1[0] = T.simd.vadd(l1[0], ps1[0], mask)
                            T.simd.vmula(a1[0], vva, pa1, mask)
                            T.simd.vmula(a1[0], vvb, pb1, mask)
                    else:
                        max_valid = T.min(_SIMD_SUB, rows_max - base)
                        for r2 in T.serial(T.ceildiv(max_valid, 2)):
                            packedv = T.simd.vld(vbuf[base + r2 * 2, 0])
                            vva, vvb = T.simd.vintlv(
                                T.simd.vcvt(packedv, "float32", part=0),
                                T.simd.vcvt(packedv, "float32", part=1),
                            )
                            if base + r2 * 2 < rows0:
                                pa0 = T.simd.vexpdif(T.simd.vld(s_ub[0, r2 * 2, 0], dist="BRC_B32"), m0[0], mask)
                                l0[0] = T.simd.vadd(l0[0], pa0, mask)
                                T.simd.vmula(a0[0], vva, pa0, mask)
                            if base + r2 * 2 + 1 < rows0:
                                pb0 = T.simd.vexpdif(T.simd.vld(s_ub[0, r2 * 2 + 1, 0], dist="BRC_B32"), m0[0], mask)
                                l0[0] = T.simd.vadd(l0[0], pb0, mask)
                                T.simd.vmula(a0[0], vvb, pb0, mask)
                            if base + r2 * 2 < rows1:
                                pa1 = T.simd.vexpdif(T.simd.vld(s_ub[1, r2 * 2, 0], dist="BRC_B32"), m1[0], mask)
                                l1[0] = T.simd.vadd(l1[0], pa1, mask)
                                T.simd.vmula(a1[0], vva, pa1, mask)
                            if base + r2 * 2 + 1 < rows1:
                                pb1 = T.simd.vexpdif(T.simd.vld(s_ub[1, r2 * 2 + 1, 0], dist="BRC_B32"), m1[0], mask)
                                l1[0] = T.simd.vadd(l1[0], pb1, mask)
                                T.simd.vmula(a1[0], vvb, pb1, mask)
                T.simd.vsts(acc_ub[0, 0], a0[0], mask)
                T.simd.vsts(st_ub[0 * 16], m0[0], one, extent=1)
                T.simd.vsts(st_ub[0 * 16 + 8], l0[0], one, extent=1)
                T.simd.vsts(acc_ub[1, 0], a1[0], mask)
                T.simd.vsts(st_ub[1 * 16], m1[0], one, extent=1)
                T.simd.vsts(st_ub[1 * 16 + 8], l1[0], one, extent=1)
        @T.macro
        def _compute_group2_full(q_ub, acc_ub, st_ub, s_ub, kbuf, vbuf):
            with T.SimdVF():
                mask = T.simd.pset(32)
                one = T.simd.pset(32, "PAT_VL1")
                qp0 = T.simd.vld(q_ub[0, 0])
                qa0, qb0 = T.simd.vintlv(
                    T.simd.vcvt(qp0, "float32", part=0),
                    T.simd.vcvt(qp0, "float32", part=1),
                )
                qv0 = T.simd.vmuls(qa0, T.float32(scale), mask)
                qp1 = T.simd.vld(q_ub[1, 0])
                qa1, qb1 = T.simd.vintlv(
                    T.simd.vcvt(qp1, "float32", part=0),
                    T.simd.vcvt(qp1, "float32", part=1),
                )
                qv1 = T.simd.vmuls(qa1, T.float32(scale), mask)
                a0 = T.simd.alloc_local(1, "float32")
                m0 = T.simd.alloc_local(1, "float32")
                l0 = T.simd.alloc_local(1, "float32")
                old0 = T.simd.alloc_local(1, "float32")
                mx0 = T.simd.alloc_local(1, "float32")
                ps0 = T.simd.alloc_local(1, "float32")
                a1 = T.simd.alloc_local(1, "float32")
                m1 = T.simd.alloc_local(1, "float32")
                l1 = T.simd.alloc_local(1, "float32")
                old1 = T.simd.alloc_local(1, "float32")
                mx1 = T.simd.alloc_local(1, "float32")
                ps1 = T.simd.alloc_local(1, "float32")
                a0[0] = T.simd.vld(acc_ub[0, 0])
                m0[0] = T.simd.vld(st_ub[0 * 16], dist="BRC_B32")
                l0[0] = T.simd.vld(st_ub[0 * 16 + 8], dist="BRC_B32")
                a1[0] = T.simd.vld(acc_ub[1, 0])
                m1[0] = T.simd.vld(st_ub[1 * 16], dist="BRC_B32")
                l1[0] = T.simd.vld(st_ub[1 * 16 + 8], dist="BRC_B32")
                for sb in T.serial(tile // _SIMD_SUB):
                    base = sb * _SIMD_SUB
                    old0[0] = m0[0]
                    old1[0] = m1[0]
                    for r2 in T.serial(_SIMD_SUB // 2):
                        packed = T.simd.vld(kbuf[base + r2 * 2, 0])
                        va, vb = T.simd.vintlv(
                            T.simd.vcvt(packed, "float32", part=0),
                            T.simd.vcvt(packed, "float32", part=1),
                        )
                        sa0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv0, mask), mask), mask)
                        sb0 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv0, mask), mask), mask)
                        T.simd.vsts(s_ub[0, r2 * 2, 0], sa0, one, extent=1)
                        T.simd.vsts(s_ub[0, r2 * 2 + 1, 0], sb0, one, extent=1)
                        mx0[0] = T.simd.vmax(sa0, sb0, mask)
                        m0[0] = T.simd.vmax(m0[0], mx0[0], mask)
                        sa1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(va, qv1, mask), mask), mask)
                        sb1 = T.simd.vdupv(T.simd.vcadd(T.simd.vmul(vb, qv1, mask), mask), mask)
                        T.simd.vsts(s_ub[1, r2 * 2, 0], sa1, one, extent=1)
                        T.simd.vsts(s_ub[1, r2 * 2 + 1, 0], sb1, one, extent=1)
                        mx1[0] = T.simd.vmax(sa1, sb1, mask)
                        m1[0] = T.simd.vmax(m1[0], mx1[0], mask)
                    alpha0 = T.simd.vexp(T.simd.vsub(old0[0], m0[0], mask), mask)
                    l0[0] = T.simd.vmul(l0[0], alpha0, mask)
                    a0[0] = T.simd.vmul(a0[0], alpha0, mask)
                    alpha1 = T.simd.vexp(T.simd.vsub(old1[0], m1[0], mask), mask)
                    l1[0] = T.simd.vmul(l1[0], alpha1, mask)
                    a1[0] = T.simd.vmul(a1[0], alpha1, mask)
                    for r2 in T.serial(_SIMD_SUB // 2):
                        packedv = T.simd.vld(vbuf[base + r2 * 2, 0])
                        vva, vvb = T.simd.vintlv(
                            T.simd.vcvt(packedv, "float32", part=0),
                            T.simd.vcvt(packedv, "float32", part=1),
                        )
                        sa = T.simd.vld(s_ub[0, r2 * 2, 0], dist="BRC_B32")
                        sbv = T.simd.vld(s_ub[0, r2 * 2 + 1, 0], dist="BRC_B32")
                        pa0 = T.simd.vexpdif(sa, m0[0], mask)
                        pb0 = T.simd.vexpdif(sbv, m0[0], mask)
                        ps0[0] = T.simd.vadd(pa0, pb0, mask)
                        l0[0] = T.simd.vadd(l0[0], ps0[0], mask)
                        T.simd.vmula(a0[0], vva, pa0, mask)
                        T.simd.vmula(a0[0], vvb, pb0, mask)
                        sa = T.simd.vld(s_ub[1, r2 * 2, 0], dist="BRC_B32")
                        sbv = T.simd.vld(s_ub[1, r2 * 2 + 1, 0], dist="BRC_B32")
                        pa1 = T.simd.vexpdif(sa, m1[0], mask)
                        pb1 = T.simd.vexpdif(sbv, m1[0], mask)
                        ps1[0] = T.simd.vadd(pa1, pb1, mask)
                        l1[0] = T.simd.vadd(l1[0], ps1[0], mask)
                        T.simd.vmula(a1[0], vva, pa1, mask)
                        T.simd.vmula(a1[0], vvb, pb1, mask)
                T.simd.vsts(acc_ub[0, 0], a0[0], mask)
                T.simd.vsts(st_ub[0 * 16], m0[0], one, extent=1)
                T.simd.vsts(st_ub[0 * 16 + 8], l0[0], one, extent=1)
                T.simd.vsts(acc_ub[1, 0], a1[0], mask)
                T.simd.vsts(st_ub[1 * 16], m1[0], one, extent=1)
                T.simd.vsts(st_ub[1 * 16 + 8], l1[0], one, extent=1)

    @T.macro
    def _run_pages(
        Q, K, V, Table,
        k_ub_a, k_ub_b, v_ub_a, v_ub_b, q_ub, acc_ub, st_ub, s_ub,
        request, head, first_page, last_page, length,
    ):
        for qi in T.serial(seqlen_q):
            st_ub[qi * 16] = T.float32(neg)
            st_ub[qi * 16 + 8] = T.float32(0.0)
        if fused:
            T.ascend_set_flag("S_V", 0)
            T.ascend_wait_flag("MTE3_V", 0)
        with T.SimdVF():
            z = T.simd.pset(32)
            zero = T.simd.vdup(T.float32(0.0), "float32")
            for qi in T.serial(seqlen_q):
                T.simd.vsts(acc_ub[qi, 0], zero, z)
                if dim == 128:
                    T.simd.vsts(acc_ub[qi, 64], zero, z)
        if fused:
            T.ascend_wait_flag("S_V", 0)
        if first_page < last_page:
            first0 = first_page * tile
            rows0 = T.min(tile, length - first0)
            slot0 = Table[request, first_page // subs_per_page] * page_size + (first_page % subs_per_page) * tile
            T.assume(slot0 >= 0)
            if fused:
                T.ascend_wait_flag("V_MTE2", 0)
            T.copy(K[slot0 : slot0 + rows0, head, :], k_ub_a[:rows0, :])
            T.copy(V[slot0 : slot0 + rows0, head, :], v_ub_a[:rows0, :])
            if fused:
                T.ascend_wait_flag("V_MTE2", 2)
            for qi in T.serial(seqlen_q):
                T.copy(Q[request, qi, head, :], q_ub[qi, :])
            if fused:
                T.ascend_set_flag("MTE2_V", 0)
            for page in T.serial(last_page - first_page):
                pg = first_page + page
                first = pg * tile
                even = page % 2
                if pg + 1 < last_page:
                    pg1 = pg + 1
                    first1 = pg1 * tile
                    rows1 = T.min(tile, length - first1)
                    slot1 = Table[request, pg1 // subs_per_page] * page_size + (pg1 % subs_per_page) * tile
                    T.assume(slot1 >= 0)
                    if even == 0:
                        if fused:
                            T.ascend_wait_flag("V_MTE2", 1)
                        T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_b[:rows1, :])
                        T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_b[:rows1, :])
                        if fused:
                            T.ascend_set_flag("MTE2_V", 1)
                    else:
                        if fused:
                            T.ascend_wait_flag("V_MTE2", 0)
                        T.copy(K[slot1 : slot1 + rows1, head, :], k_ub_a[:rows1, :])
                        T.copy(V[slot1 : slot1 + rows1, head, :], v_ub_a[:rows1, :])
                        if fused:
                            T.ascend_set_flag("MTE2_V", 0)
                if dim == 64 and seqlen_q == 4:
                    full_lim = length - seqlen_q + 1 if is_causal else length
                    if first + tile <= full_lim:
                        if even == 0:
                            if fused:
                                T.ascend_wait_flag("MTE2_V", 0)
                            _compute_group4_full(q_ub, acc_ub, st_ub, s_ub, k_ub_a, v_ub_a)
                            if fused:
                                T.ascend_set_flag("V_MTE2", 0)
                        else:
                            if fused:
                                T.ascend_wait_flag("MTE2_V", 1)
                            _compute_group4_full(q_ub, acc_ub, st_ub, s_ub, k_ub_b, v_ub_b)
                            if fused:
                                T.ascend_set_flag("V_MTE2", 1)
                    else:
                        if is_causal:
                            rq0 = T.min(tile, length - seqlen_q + 1 + 0 - first)
                            rq1 = T.min(tile, length - seqlen_q + 1 + 1 - first)
                            rq2 = T.min(tile, length - seqlen_q + 1 + 2 - first)
                            rq3 = T.min(tile, length - seqlen_q + 1 + 3 - first)
                        else:
                            rq0 = T.min(tile, length - first)
                            rq1 = rq0
                            rq2 = rq0
                            rq3 = rq0
                        if even == 0:
                            if fused:
                                T.ascend_wait_flag("MTE2_V", 0)
                            _compute_group4(q_ub, acc_ub, st_ub, s_ub, k_ub_a, v_ub_a,
                                            rq0, rq1, rq2, rq3)
                            if fused:
                                T.ascend_set_flag("V_MTE2", 0)
                        else:
                            if fused:
                                T.ascend_wait_flag("MTE2_V", 1)
                            _compute_group4(q_ub, acc_ub, st_ub, s_ub, k_ub_b, v_ub_b,
                                            rq0, rq1, rq2, rq3)
                            if fused:
                                T.ascend_set_flag("V_MTE2", 1)
                elif dim == 64 and seqlen_q == 2:
                    full_lim = length - seqlen_q + 1 if is_causal else length
                    if first + tile <= full_lim:
                        if even == 0:
                            if fused:
                                T.ascend_wait_flag("MTE2_V", 0)
                            _compute_group2_full(q_ub, acc_ub, st_ub, s_ub, k_ub_a, v_ub_a)
                            if fused:
                                T.ascend_set_flag("V_MTE2", 0)
                        else:
                            if fused:
                                T.ascend_wait_flag("MTE2_V", 1)
                            _compute_group2_full(q_ub, acc_ub, st_ub, s_ub, k_ub_b, v_ub_b)
                            if fused:
                                T.ascend_set_flag("V_MTE2", 1)
                    else:
                        if is_causal:
                            rq0 = T.min(tile, length - seqlen_q + 1 + 0 - first)
                            rq1 = T.min(tile, length - seqlen_q + 1 + 1 - first)
                        else:
                            rq0 = T.min(tile, length - first)
                            rq1 = rq0
                        if even == 0:
                            if fused:
                                T.ascend_wait_flag("MTE2_V", 0)
                            _compute_group2(q_ub, acc_ub, st_ub, s_ub, k_ub_a, v_ub_a,
                                            rq0, rq1)
                            if fused:
                                T.ascend_set_flag("V_MTE2", 0)
                        else:
                            if fused:
                                T.ascend_wait_flag("MTE2_V", 1)
                            _compute_group2(q_ub, acc_ub, st_ub, s_ub, k_ub_b, v_ub_b,
                                            rq0, rq1)
                            if fused:
                                T.ascend_set_flag("V_MTE2", 1)
                else:
                    if even == 0:
                        for qi in T.serial(seqlen_q):
                            if is_causal:
                                rq = T.min(tile, length - seqlen_q + 1 + qi - first)
                            else:
                                rq = T.min(tile, length - first)
                            if rq > 0:
                                _compute_query(
                                    q_ub, acc_ub, st_ub, s_ub,
                                    k_ub_a, v_ub_a, qi, rq)
                    else:
                        for qi in T.serial(seqlen_q):
                            if is_causal:
                                rq = T.min(tile, length - seqlen_q + 1 + qi - first)
                            else:
                                rq = T.min(tile, length - first)
                            if rq > 0:
                                _compute_query(
                                    q_ub, acc_ub, st_ub, s_ub,
                                    k_ub_b, v_ub_b, qi, rq)
            if fused:
                T.ascend_set_flag("V_MTE2", 2)


    if n_splits == 1:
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
                k_ub_a = T.alloc_shared((tile, dim), dtype)
                k_ub_b = T.alloc_shared((tile, dim), dtype)
                v_ub_a = T.alloc_shared((tile, dim), dtype)
                v_ub_b = T.alloc_shared((tile, dim), dtype)
                q_ub = T.alloc_shared((seqlen_q, dim), dtype)
                acc_ub = T.alloc_shared((seqlen_q, dim), "float32")
                st_ub = T.alloc_shared((seqlen_q * 16,), "float32")
                o_raw = T.alloc_shared((seqlen_q, dim), dtype)
                if dim == 64:
                    if fused:
                        # 32 B-spaced scalar score slots: 8 fp32 per row, one-lane
                        # aligned vsts / BRC_B32 reload; UB 8 KiB vs 64 KiB.
                        s_ub = T.alloc_shared((seqlen_q, _SIMD_SUB, 8), "float32")
                    else:
                        s_ub = T.alloc_shared((_SIMD_SUB, dim), "float32")
                if fused:
                    T.ascend_set_flag("V_MTE2", 0)
                    T.ascend_set_flag("V_MTE2", 1)
                    T.ascend_set_flag("V_MTE2", 2)
                    T.ascend_set_flag("MTE3_V", 0)
                for step in T.serial(T.ceildiv(bh_works, blocks)):
                    t = step * blocks + bx
                    if t < bh_works:
                        request = t // heads
                        head = t % heads
                        length = Lens[request]
                        tiles = T.ceildiv(length, tile)
                        first_page = 0
                        last_page = tiles
                        _run_pages(
                            Q, K, V, Table,
                            k_ub_a, k_ub_b, v_ub_a, v_ub_b, q_ub, acc_ub, st_ub, s_ub,
                            request, head, first_page, last_page, length)
                        if fused:
                            T.ascend_set_flag("V_S", 0)
                            T.ascend_wait_flag("V_S", 0)
                        if dim == 128:
                            for qi in T.serial(seqlen_q):
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    va, vb = T.simd.vintlv(
                                        T.simd.vld(acc_ub[qi, 0]),
                                        T.simd.vld(acc_ub[qi, 64]))
                                    T.simd.vsts(acc_ub[qi, 0], va, mask)
                                    T.simd.vsts(acc_ub[qi, 64], vb, mask)
                        for qi in T.serial(seqlen_q):
                            if st_ub[qi * 16] < T.float32(neg * 0.5):
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    zero = T.simd.vcvt(
                                        T.simd.vdup(T.float32(0.0), "float32"),
                                        dtype, mask, sat=False)
                                    T.simd.vsts(o_raw[qi, 0], zero, mask, dist="PK_B32")
                                    if dim == 128:
                                        T.simd.vsts(o_raw[qi, 64], zero, mask, dist="PK_B32")
                            else:
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    inv = T.simd.vdiv(
                                        T.simd.vdup(T.float32(1.0), "float32"),
                                        T.simd.vld(st_ub[qi * 16 + 8], dist="BRC_B32"),
                                        mask)
                                    out0 = T.simd.vcvt(
                                        T.simd.vmul(
                                            T.simd.vld(acc_ub[qi, 0]), inv, mask),
                                        dtype, mask, sat=False)
                                    T.simd.vsts(o_raw[qi, 0], out0, mask, dist="PK_B32")
                                    if dim == 128:
                                        out1 = T.simd.vcvt(
                                            T.simd.vmul(
                                                T.simd.vld(acc_ub[qi, 64]), inv, mask),
                                            dtype, mask, sat=False)
                                        T.simd.vsts(o_raw[qi, 64], out1, mask, dist="PK_B32")
                        if fused:
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                        for qi in T.serial(seqlen_q):
                            T.copy(o_raw[qi, :dim], O[request, qi, head, :])
                        if fused:
                            T.ascend_set_flag("MTE3_V", 0)
                if fused:
                    T.ascend_wait_flag("MTE3_V", 0)
                    T.ascend_wait_flag("V_MTE2", 0)
                    T.ascend_wait_flag("V_MTE2", 1)
                    T.ascend_wait_flag("V_MTE2", 2)
        if fused:
            return tilelang.compile(main, target="ascend", out_idx=[5], pass_configs={
                tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
                tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            })
        return tilelang.compile(main, target="ascend", out_idx=[5])
    else:
        @T.prim_func
        def main(
            Q: T.Tensor((batch, seqlen_q, heads, dim), dtype),
            K: T.Tensor((kv, heads, dim), dtype),
            V: T.Tensor((kv, heads, dim), dtype),
            Lens: T.Tensor((batch,), "int32"),
            Table: T.Tensor((batch, max_pages), "int32"),
            PartMax: T.Tensor((works, stat_cols), "float32"),
            PartSum: T.Tensor((works, stat_cols), "float32"),
            PartAcc: T.Tensor((works, n_splits, dim), "float32"),
            O: T.Tensor((batch, seqlen_q, heads, dim), dtype),
        ):
            with T.Kernel(blocks) as bx:
                k_ub_a = T.alloc_shared((tile, dim), dtype)
                k_ub_b = T.alloc_shared((tile, dim), dtype)
                v_ub_a = T.alloc_shared((tile, dim), dtype)
                v_ub_b = T.alloc_shared((tile, dim), dtype)
                q_ub = T.alloc_shared((seqlen_q, dim), dtype)
                acc_ub = T.alloc_shared((seqlen_q, dim), "float32")
                st_ub = T.alloc_shared((seqlen_q * 16,), "float32")
                pacc_ub = T.alloc_shared((n_splits, dim), "float32")
                pmax_ub = T.alloc_shared((stat_cols,), "float32")
                psum_ub = T.alloc_shared((stat_cols,), "float32")
                o_raw = T.alloc_shared((dim,), dtype)
                if dim == 64:
                    if fused:
                        # 32 B-spaced scalar score slots: 8 fp32 per row, one-lane
                        # aligned vsts / BRC_B32 reload; UB 8 KiB vs 64 KiB.
                        s_ub = T.alloc_shared((seqlen_q, _SIMD_SUB, 8), "float32")
                    else:
                        s_ub = T.alloc_shared((_SIMD_SUB, dim), "float32")
                if fused:
                    T.ascend_set_flag("V_MTE2", 0)
                    T.ascend_set_flag("V_MTE2", 1)
                    T.ascend_set_flag("V_MTE2", 2)
                    T.ascend_set_flag("MTE3_V", 0)
                total = bh_works * n_splits
                for step in T.serial(T.ceildiv(total, blocks)):
                    t = step * blocks + bx
                    if t < total:
                        work = t // n_splits
                        split = t % n_splits
                        request = work // heads
                        head = work % heads
                        length = Lens[request]
                        tiles = T.ceildiv(length, tile)
                        per = tiles // n_splits
                        rem = tiles % n_splits
                        first_page = split * per + T.min(split, rem)
                        last_page = first_page + per + T.Select(split < rem, 1, 0)
                        _run_pages(
                            Q, K, V, Table,
                            k_ub_a, k_ub_b, v_ub_a, v_ub_b, q_ub, acc_ub, st_ub, s_ub,
                            request, head, first_page, last_page, length)
                        if fused:
                            T.ascend_set_flag("V_S", 0)
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_S", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                        if dim == 128:
                            for qi in T.serial(seqlen_q):
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    va, vb = T.simd.vintlv(
                                        T.simd.vld(acc_ub[qi, 0]),
                                        T.simd.vld(acc_ub[qi, 64]))
                                    T.simd.vsts(acc_ub[qi, 0], va, mask)
                                    T.simd.vsts(acc_ub[qi, 64], vb, mask)
                        for qi in T.serial(seqlen_q):
                            w = (request * seqlen_q + qi) * heads + head
                            PartMax[w, split] = st_ub[qi * 16]
                            PartSum[w, split] = st_ub[qi * 16 + 8]
                        for qi in T.serial(seqlen_q):
                            w = (request * seqlen_q + qi) * heads + head
                            T.copy(acc_ub[qi, :], PartAcc[w, split, :],
                                   l2_cache_ctrl="NORMAL_FV")
                        if fused:
                            T.ascend_set_flag("MTE3_V", 0)
                if fused:
                    T.ascend_wait_flag("MTE3_V", 0)
                    T.ascend_wait_flag("V_MTE2", 0)
                    T.ascend_wait_flag("V_MTE2", 1)
                    T.ascend_wait_flag("V_MTE2", 2)
                # ---- P0 fused combine ----
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
                for cstep in T.serial(T.ceildiv(works, blocks)):
                    work_c = cstep * blocks + bx
                    if work_c < works:
                        head_c = work_c % heads
                        query_c = work_c // heads % seqlen_q
                        request_c = work_c // (heads * seqlen_q)
                        T.copy(PartMax[work_c, :], pmax_ub)
                        T.copy(PartSum[work_c, :], psum_ub)
                        T.copy(PartAcc[work_c, :, :], pacc_ub)
                        T.ascend_set_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE2_V", 0)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            mvec = T.simd.alloc_local(1, "float32")
                            a0 = T.simd.alloc_local(1, "float32")
                            a1 = T.simd.alloc_local(1, "float32")
                            sm = T.simd.alloc_local(1, "float32")
                            mvec[0] = T.simd.vld(pmax_ub[0], dist="BRC_B32")
                            for sp in T.serial(1, n_splits):
                                mvec[0] = T.simd.vmax(mvec[0], T.simd.vld(pmax_ub[sp], dist="BRC_B32"), mask)
                            a0[0] = T.simd.vdup(T.float32(0.0), "float32")
                            if dim == 128:
                                a1[0] = T.simd.vdup(T.float32(0.0), "float32")
                            sm[0] = T.simd.vdup(T.float32(0.0), "float32")
                            for sp in T.serial(n_splits):
                                w = T.simd.vexpdif(T.simd.vld(pmax_ub[sp], dist="BRC_B32"), mvec[0], mask)
                                sm[0] = T.simd.vadd(sm[0], T.simd.vmul(w, T.simd.vld(psum_ub[sp], dist="BRC_B32"), mask), mask)
                                a0[0] = T.simd.vadd(a0[0], T.simd.vmul(T.simd.vld(pacc_ub[sp, 0]), w, mask), mask)
                                if dim == 128:
                                    a1[0] = T.simd.vadd(a1[0], T.simd.vmul(T.simd.vld(pacc_ub[sp, 64]), w, mask), mask)
                            denom = T.simd.vmax(sm[0], T.simd.vdup(T.float32(1.0e-30), "float32"), mask)
                            inv = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"), denom, mask)
                            out0 = T.simd.vcvt(T.simd.vmul(a0[0], inv, mask), dtype, mask, sat=False)
                            T.simd.vsts(o_raw[0], out0, mask, dist="PK_B32")
                            if dim == 128:
                                out1 = T.simd.vcvt(T.simd.vmul(a1[0], inv, mask), dtype, mask, sat=False)
                                T.simd.vsts(o_raw[64], out1, mask, dist="PK_B32")
                        T.ascend_set_flag("V_MTE2", 0)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(o_raw[:dim], O[request_c, query_c, head_c, :])
                        T.ascend_wait_flag("V_MTE2", 0)
                        T.ascend_set_flag("MTE3_V", 0)
                        T.ascend_wait_flag("MTE3_V", 0)
        if fused:
            return tilelang.compile(main, target="ascend", out_idx=[], pass_configs={
                tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
                tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            })
        return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=64)
def _build_simd_h1_streamk(
    batch: int, seqlen_q: int, heads: int, dim: int, page_size: int,
    max_pages: int, is_causal: bool, dtype: str, blocks: int, n_splits: int,
    l2_stream: bool = False,
):
    """Single-head Stream-K decode: flat page-slot partition across all 56 blocks.

    Each block owns a contiguous range of the ``works * slots`` flat slot space.
    Every work is a single (batch, head) query and spans at most ``n_splits``
    blocks; the piece writes partial slot ``bx - b0`` and block ``b0`` fills any
    unused higher slots with dead placeholders so the regular padded ``_build_combine``
    can merge all works.  Explicit V/MTE2/MTE3 events replace auto-schedule sync so
    the main kernel has ``sync_pipe == 0``.
    """
    assert dim == 64 and page_size % _SIMD_SUB == 0 and seqlen_q == 1
    assert n_splits in (2, 3)
    works = batch * heads
    stat_cols = max(8, n_splits)
    tile = min(page_size, 128)
    subs_per_page = page_size // tile
    slots = max_pages * subs_per_page
    total = works * slots
    per = total // blocks
    rem = total % blocks
    assert per >= 1
    split_const = rem * (per + 1)
    scale = dim**-0.5
    neg = -3.0e38
    kv = T.dynamic("kv")
    l2p = "NOTALLOC_KEEP"

    def _blk_of(x):
        if rem == 0:
            return x // per
        return T.Select(
            x < split_const,
            x // (per + 1),
            rem + (x - split_const) // per,
        )

    @T.macro
    def _emit_tile(q16, acc_ub, st_ub, s_ub, kbuf, vbuf, rows):
        with T.SimdVF():
            mask = T.simd.pset(32)
            one = T.simd.pset(32, "PAT_VL1")
            qp = T.simd.vld(q16[0])
            qa, _qb = T.simd.vintlv(
                T.simd.vcvt(qp, "float32", part=0),
                T.simd.vcvt(qp, "float32", part=1),
            )
            qv = T.simd.vmuls(qa, T.float32(scale), mask)
            a0 = T.simd.alloc_local(1, "float32")
            mv = T.simd.alloc_local(1, "float32")
            lv = T.simd.alloc_local(1, "float32")
            oldm = T.simd.alloc_local(1, "float32")
            mx = T.simd.alloc_local(1, "float32")
            ps = T.simd.alloc_local(1, "float32")
            a0[0] = T.simd.vld(acc_ub[0])
            mv[0] = T.simd.vld(st_ub[0], dist="BRC_B32")
            lv[0] = T.simd.vld(st_ub[8], dist="BRC_B32")
            for sb in T.serial(T.ceildiv(rows, _SIMD_SUB)):
                base = sb * _SIMD_SUB
                valid = T.min(_SIMD_SUB, rows - base)
                oldm[0] = mv[0]
                if valid == _SIMD_SUB:
                    for r2 in T.serial(_SIMD_SUB // 2):
                        packed = T.simd.vld(kbuf[base + r2 * 2, 0])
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
                        packed = T.simd.vld(kbuf[base + r2 * 2, 0])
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
                alpha = T.simd.vexp(T.simd.vsub(oldm[0], mv[0], mask), mask)
                lv[0] = T.simd.vmul(lv[0], alpha, mask)
                a0[0] = T.simd.vmul(a0[0], alpha, mask)
                if valid == _SIMD_SUB:
                    for r2 in T.serial(_SIMD_SUB // 2):
                        sa = T.simd.vld(s_ub[r2 * 2, 0])
                        sbv = T.simd.vld(s_ub[r2 * 2 + 1, 0])
                        pa = T.simd.vexpdif(sa, mv[0], mask)
                        pb = T.simd.vexpdif(sbv, mv[0], mask)
                        ps[0] = T.simd.vadd(pa, pb, mask)
                        lv[0] = T.simd.vadd(lv[0], ps[0], mask)
                        packedv = T.simd.vld(vbuf[base + r2 * 2, 0])
                        vva, vvb = T.simd.vintlv(
                            T.simd.vcvt(packedv, "float32", part=0),
                            T.simd.vcvt(packedv, "float32", part=1),
                        )
                        T.simd.vmula(a0[0], vva, pa, mask)
                        T.simd.vmula(a0[0], vvb, pb, mask)
                else:
                    for r2 in T.serial(T.ceildiv(valid, 2)):
                        packed = T.simd.vld(kbuf[base + r2 * 2, 0])
                        va, vb = T.simd.vintlv(
                            T.simd.vcvt(packed, "float32", part=0),
                            T.simd.vcvt(packed, "float32", part=1),
                        )
                        pa = T.simd.vexpdif(
                            T.simd.vdupv(T.simd.vcadd(
                                T.simd.vmul(va, qv, mask), mask), mask),
                            mv[0], mask)
                        lv[0] = T.simd.vadd(lv[0], pa, mask)
                        packedv = T.simd.vld(vbuf[base + r2 * 2, 0])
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
            T.simd.vsts(acc_ub[0], a0[0], mask)
            T.simd.vsts(st_ub[0], mv[0], one, extent=1)
            T.simd.vsts(st_ub[8], lv[0], one, extent=1)

    @T.prim_func
    def main(
        Q: T.Tensor((batch, 1, heads, dim), dtype),
        K: T.Tensor((kv, heads, dim), dtype),
        V: T.Tensor((kv, heads, dim), dtype),
        Lens: T.Tensor((batch,), "int32"),
        Table: T.Tensor((batch, max_pages), "int32"),
        PartMax: T.Tensor((works, stat_cols), "float32"),
        PartSum: T.Tensor((works, stat_cols), "float32"),
        PartAcc: T.Tensor((works, n_splits, dim), "float32"),
        O: T.Tensor((batch, 1, heads, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            k_ub_a = T.alloc_shared((tile, dim), dtype)
            k_ub_b = T.alloc_shared((tile, dim), dtype)
            v_ub_a = T.alloc_shared((tile, dim), dtype)
            v_ub_b = T.alloc_shared((tile, dim), dtype)
            q16_a = T.alloc_shared((dim,), dtype)
            q16_b = T.alloc_shared((dim,), dtype)
            acc_ub = T.alloc_shared((dim,), "float32")
            st_ub = T.alloc_shared((16,), "float32")
            s_ub = T.alloc_shared((_SIMD_SUB, dim), "float32")
            pacc_ub = T.alloc_shared((n_splits, dim), "float32")
            pmax_ub = T.alloc_shared((stat_cols,), "float32")
            psum_ub = T.alloc_shared((stat_cols,), "float32")
            o_raw = T.alloc_shared((dim,), dtype)

            T.ascend_set_flag("V_MTE2", 0)
            T.ascend_set_flag("V_MTE2", 1)
            T.ascend_set_flag("V_MTE2", 2)
            T.ascend_set_flag("MTE3_V", 0)

            g_start = bx * per + T.min(bx, rem)
            n_slots = per + T.Select(bx < rem, 1, 0)
            g_end = g_start + n_slots
            w_lo = g_start // slots
            w_hi = (g_end - 1) // slots
            par0 = T.alloc_var("int32", init=0)
            qpar = T.alloc_var("int32", init=0)
            pref_cur = T.alloc_var("int32", init=0)
            next_par = T.alloc_var("int32", init=0)
            next_qpar = T.alloc_var("int32", init=0)
            next_pref = T.alloc_var("int32", init=0)
            for i in T.serial(w_hi - w_lo + 1):
                work = w_lo + i
                request = work // heads
                head = work % heads
                first = g_start - work * slots
                last = g_end - work * slots
                fp = T.Select(first > 0, first, 0)
                lp = T.Select(last < slots, last, slots)
                b0 = _blk_of(work * slots)
                p_slot = T.min(n_splits - 1, T.max(0, bx - b0))
                length = Lens[request]
                if is_causal:
                    length = length - 1
                tiles = T.ceildiv(length, tile)
                f0 = T.min(fp, tiles)
                l0 = T.min(lp, tiles)
                st_ub[0] = T.float32(neg)
                st_ub[8] = T.float32(0.0)
                T.ascend_set_flag("S_V", 0)
                T.ascend_wait_flag("MTE3_V", 0)
                with T.SimdVF():
                    z = T.simd.pset(32)
                    T.simd.vsts(acc_ub[0], T.simd.vdup(T.float32(0.0), "float32"), z)
                T.ascend_wait_flag("S_V", 0)
                next_par = 0
                next_qpar = qpar
                next_pref = 0
                if f0 < l0:
                    if pref_cur == 0:
                        rows_p = T.min(tile, length - f0 * tile)
                        slot_p = (Table[request, f0 // subs_per_page] * page_size
                                  + (f0 % subs_per_page) * tile)
                        T.assume(slot_p >= 0)
                        if par0 == 0:
                            T.ascend_wait_flag("V_MTE2", 0)
                            T.copy(K[slot_p : slot_p + rows_p, head, :],
                                   k_ub_a[:rows_p, :], l2_cache_ctrl=l2p)
                            T.copy(V[slot_p : slot_p + rows_p, head, :],
                                   v_ub_a[:rows_p, :], l2_cache_ctrl=l2p)
                        else:
                            T.ascend_wait_flag("V_MTE2", 1)
                            T.copy(K[slot_p : slot_p + rows_p, head, :],
                                   k_ub_b[:rows_p, :], l2_cache_ctrl=l2p)
                            T.copy(V[slot_p : slot_p + rows_p, head, :],
                                   v_ub_b[:rows_p, :], l2_cache_ctrl=l2p)
                        if qpar == 0:
                            T.copy(Q[request, 0, head, :], q16_a[:dim])
                        else:
                            T.copy(Q[request, 0, head, :], q16_b[:dim])
                        if par0 == 0:
                            T.ascend_set_flag("MTE2_V", 0)
                        else:
                            T.ascend_set_flag("MTE2_V", 1)
                    for sp in T.serial(l0 - f0):
                        page = f0 + sp
                        rows = T.min(tile, length - page * tile)
                        even = (par0 + sp) % 2
                        if sp + 1 < l0 - f0:
                            pg1 = page + 1
                            rows1 = T.min(tile, length - pg1 * tile)
                            slot1 = (Table[request, pg1 // subs_per_page] * page_size
                                     + (pg1 % subs_per_page) * tile)
                            T.assume(slot1 >= 0)
                            if even == 0:
                                T.ascend_wait_flag("V_MTE2", 1)
                                T.copy(K[slot1 : slot1 + rows1, head, :],
                                       k_ub_b[:rows1, :], l2_cache_ctrl=l2p)
                                T.copy(V[slot1 : slot1 + rows1, head, :],
                                       v_ub_b[:rows1, :], l2_cache_ctrl=l2p)
                                T.ascend_set_flag("MTE2_V", 1)
                            else:
                                T.ascend_wait_flag("V_MTE2", 0)
                                T.copy(K[slot1 : slot1 + rows1, head, :],
                                       k_ub_a[:rows1, :], l2_cache_ctrl=l2p)
                                T.copy(V[slot1 : slot1 + rows1, head, :],
                                       v_ub_a[:rows1, :], l2_cache_ctrl=l2p)
                                T.ascend_set_flag("MTE2_V", 0)
                        else:
                            if work + 1 <= w_hi:
                                nwork = work + 1
                                nrequest = nwork // heads
                                nhead = nwork % heads
                                nfirst = g_start - nwork * slots
                                nfp = T.Select(nfirst > 0, nfirst, 0)
                                nlast = g_end - nwork * slots
                                nlp = T.Select(nlast < slots, nlast, slots)
                                nlen = Lens[nrequest]
                                if is_causal:
                                    nlen = nlen - 1
                                ntiles = T.ceildiv(nlen, tile)
                                nf0 = T.min(nfp, ntiles)
                                nl0 = T.min(nlp, ntiles)
                                if nf0 < nl0:
                                    nrows = T.min(tile, nlen - nf0 * tile)
                                    nslot = (Table[nrequest, nf0 // subs_per_page] * page_size
                                             + (nf0 % subs_per_page) * tile)
                                    T.assume(nslot >= 0)
                                    if even == 0:
                                        T.ascend_wait_flag("V_MTE2", 1)
                                        T.copy(K[nslot : nslot + nrows, nhead, :],
                                               k_ub_b[:nrows, :], l2_cache_ctrl=l2p)
                                        T.copy(V[nslot : nslot + nrows, nhead, :],
                                               v_ub_b[:nrows, :], l2_cache_ctrl=l2p)
                                        if qpar == 0:
                                            T.copy(Q[nrequest, 0, nhead, :], q16_b[:dim])
                                        else:
                                            T.copy(Q[nrequest, 0, nhead, :], q16_a[:dim])
                                        T.ascend_set_flag("MTE2_V", 1)
                                        next_par = 1
                                    else:
                                        T.ascend_wait_flag("V_MTE2", 0)
                                        T.copy(K[nslot : nslot + nrows, nhead, :],
                                               k_ub_a[:nrows, :], l2_cache_ctrl=l2p)
                                        T.copy(V[nslot : nslot + nrows, nhead, :],
                                               v_ub_a[:nrows, :], l2_cache_ctrl=l2p)
                                        if qpar == 0:
                                            T.copy(Q[nrequest, 0, nhead, :], q16_b[:dim])
                                        else:
                                            T.copy(Q[nrequest, 0, nhead, :], q16_a[:dim])
                                        T.ascend_set_flag("MTE2_V", 0)
                                        next_par = 0
                                    next_qpar = 1 - qpar
                                    next_pref = 1
                        if even == 0:
                            T.ascend_wait_flag("MTE2_V", 0)
                            if qpar == 0:
                                _emit_tile(q16_a, acc_ub, st_ub, s_ub, k_ub_a, v_ub_a, rows)
                            else:
                                _emit_tile(q16_b, acc_ub, st_ub, s_ub, k_ub_a, v_ub_a, rows)
                            T.ascend_set_flag("V_MTE2", 0)
                        else:
                            T.ascend_wait_flag("MTE2_V", 1)
                            if qpar == 0:
                                _emit_tile(q16_a, acc_ub, st_ub, s_ub, k_ub_b, v_ub_b, rows)
                            else:
                                _emit_tile(q16_b, acc_ub, st_ub, s_ub, k_ub_b, v_ub_b, rows)
                            T.ascend_set_flag("V_MTE2", 1)
                T.ascend_set_flag("V_S", 0)
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_S", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                if f0 < l0:
                    PartMax[work, p_slot] = st_ub[0]
                    PartSum[work, p_slot] = st_ub[8]
                else:
                    PartMax[work, p_slot] = T.float32(neg)
                    PartSum[work, p_slot] = T.float32(0.0)
                T.copy(acc_ub[:dim], PartAcc[work, p_slot, :],
                       l2_cache_ctrl="NORMAL_FV")
                T.ascend_set_flag("MTE3_V", 0)
                pref_cur = next_pref
                par0 = next_par
                qpar = next_qpar
            T.ascend_wait_flag("MTE3_V", 0)
            T.ascend_wait_flag("V_MTE2", 0)
            T.ascend_wait_flag("V_MTE2", 1)
            T.ascend_wait_flag("V_MTE2", 2)
            # ---- P0 fused combine ----
            T.ascend_set_flag("S_MTE3", 0)
            T.ascend_wait_flag("S_MTE3", 0)
            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            if bx < works:
                work_c = bx
                head_c = work_c % heads
                request_c = work_c // heads
                b0 = _blk_of(work_c * slots)
                b1 = _blk_of(work_c * slots + slots - 1)
                pieces = b1 - b0 + 1
                T.copy(PartMax[work_c, :pieces], pmax_ub[:pieces])
                T.copy(PartSum[work_c, :pieces], psum_ub[:pieces])
                T.copy(PartAcc[work_c, :pieces, :], pacc_ub[:pieces, :])
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    mvec = T.simd.alloc_local(1, "float32")
                    a0 = T.simd.alloc_local(1, "float32")
                    sm = T.simd.alloc_local(1, "float32")
                    mvec[0] = T.simd.vld(pmax_ub[0], dist="BRC_B32")
                    for sp in T.serial(1, pieces):
                        mvec[0] = T.simd.vmax(mvec[0], T.simd.vld(pmax_ub[sp], dist="BRC_B32"), mask)
                    a0[0] = T.simd.vdup(T.float32(0.0), "float32")
                    sm[0] = T.simd.vdup(T.float32(0.0), "float32")
                    for sp in T.serial(pieces):
                        w = T.simd.vexpdif(T.simd.vld(pmax_ub[sp], dist="BRC_B32"), mvec[0], mask)
                        sm[0] = T.simd.vadd(sm[0], T.simd.vmul(w, T.simd.vld(psum_ub[sp], dist="BRC_B32"), mask), mask)
                        a0[0] = T.simd.vadd(a0[0], T.simd.vmul(T.simd.vld(pacc_ub[sp, 0]), w, mask), mask)
                    denom = T.simd.vmax(sm[0], T.simd.vdup(T.float32(1.0e-30), "float32"), mask)
                    inv = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"), denom, mask)
                    out0 = T.simd.vcvt(T.simd.vmul(a0[0], inv, mask), dtype, mask, sat=False)
                    T.simd.vsts(o_raw[0], out0, mask, dist="PK_B32")
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(o_raw[:dim], O[request_c, 0, head_c, :])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        },
    )




def build_cube_single_p(B, Sq, H, D, page_size, max_pages, kv_rows, is_causal, dtype="float16"):
    blocks = B * H
    N = max_pages * page_size
    assert max_pages == 4 and N % 64 == 0 and D in (64, 128) and 1 <= Sq <= 16
    assert page_size % 64 == 0 and kv_rows >= N
    assert (page_size == 256 and D == 64) or (page_size == 128 and D == 128)
    M = 16
    pv_k = 256 if D == 64 else 128
    assert page_size % pv_k == 0
    n_chunks = N // 64
    scale = D ** -0.5
    neg = -3.0e38
    l1_need = 2 * N * D * 2 + 2 * M * N * 2 + M * D * 2
    assert l1_need <= 512 * 1024, f"L1 budget {l1_need} exceeded"

    @T.prim_func
    def main(
        Q: T.Tensor((B, Sq, H, D), dtype),
        K: T.Tensor((kv_rows, H, D), dtype),
        V: T.Tensor((kv_rows, H, D), dtype),
        Lens: T.Tensor((B,), "int32"),
        Table: T.Tensor((B, max_pages), "int32"),
        OutO: T.Tensor((B, Sq, H, D), dtype),
        WS_S: T.Tensor((blocks, M, N), "float32"),
        WS_Ph: T.Tensor((blocks, M, N), dtype),
    ):
        with T.Kernel(blocks) as bx:
            with T.Cube():
                q_l1 = T.alloc_l1((M, D), dtype)
                k_l1_all = T.alloc_l1((max_pages, page_size, D), dtype)
                q_l0 = T.alloc_l0a((M, D), dtype)
                k_l0 = T.alloc_l0b((page_size, D), dtype)
                acc_qk = T.alloc_l0c((max_pages, M, page_size), "float32")
                p_l1_h = T.alloc_l1((M, N), dtype)
                p_l0_h = T.alloc_l0a((M, pv_k), dtype)
                v_l1_pages = T.alloc_l1((max_pages, D, page_size), dtype)
                v_l0 = T.alloc_l0b((D, pv_k), dtype)
                acc_pv = T.alloc_l0c((M, D), "float32")

                b = bx // H
                h = bx % H
                length = Lens[b]
                pages = T.ceildiv(length, page_size)
                sl0 = Table[b, 0] * page_size
                sl1 = Table[b, 1] * page_size
                sl2 = Table[b, 2] * page_size
                sl3 = Table[b, 3] * page_size
                T.assume(sl0 >= 0)
                T.assume(sl0 <= kv_rows - page_size)
                T.assume(sl1 >= 0)
                T.assume(sl1 <= kv_rows - page_size)
                T.assume(sl2 >= 0)
                T.assume(sl2 <= kv_rows - page_size)
                T.assume(sl3 >= 0)
                T.assume(sl3 <= kv_rows - page_size)

                # ---- Phase 1: Q + K loads, then V prefetch queued behind K ----
                T.fill(q_l1, T.cast(0.0, dtype))
                T.copy(Q[b, 0:Sq, h, 0:D], q_l1[0:Sq, 0:D])
                T.ascend_set_flag("MTE2_MTE1", 5)
                rows0 = T.min(page_size, length)
                rows1 = T.min(page_size, length - page_size)
                rows2 = T.min(page_size, length - 2 * page_size)
                rows3 = T.min(page_size, length - 3 * page_size)
                if length > 3 * page_size:
                    T.copy(K[sl0:sl0 + page_size, h, 0:D], k_l1_all[0, 0:page_size, 0:D])
                    T.ascend_set_flag("MTE2_MTE1", 0)
                    T.copy(K[sl1:sl1 + page_size, h, 0:D], k_l1_all[1, 0:page_size, 0:D])
                    T.ascend_set_flag("MTE2_MTE1", 1)
                    T.copy(K[sl2:sl2 + page_size, h, 0:D], k_l1_all[2, 0:page_size, 0:D])
                    T.ascend_set_flag("MTE2_MTE1", 2)
                    T.copy(K[sl3:sl3 + page_size, h, 0:D], k_l1_all[3, 0:page_size, 0:D])
                    T.ascend_set_flag("MTE2_MTE1", 3)
                    T.copy(V[sl0:sl0 + page_size, h, 0:D], v_l1_pages[0, 0:D, 0:page_size], transpose=True)
                    T.copy(V[sl1:sl1 + page_size, h, 0:D], v_l1_pages[1, 0:D, 0:page_size], transpose=True)
                    T.copy(V[sl2:sl2 + page_size, h, 0:D], v_l1_pages[2, 0:D, 0:page_size], transpose=True)
                    if length < 4 * page_size:
                        T.fill(v_l1_pages[3, 0:D, 0:page_size], T.cast(0.0, dtype))
                        T.copy(V[sl3:sl3 + rows3, h, 0:D], v_l1_pages[3, 0:D, 0:page_size], transpose=True)
                    else:
                        T.copy(V[sl3:sl3 + page_size, h, 0:D], v_l1_pages[3, 0:D, 0:page_size], transpose=True)
                else:
                    if pages > 0:
                        T.copy(K[sl0:sl0 + page_size, h, 0:D], k_l1_all[0, 0:page_size, 0:D])
                    else:
                        T.fill(k_l1_all[0, 0:page_size, 0:D], T.cast(0.0, dtype))
                    T.ascend_set_flag("MTE2_MTE1", 0)
                    if pages > 1:
                        T.copy(K[sl1:sl1 + page_size, h, 0:D], k_l1_all[1, 0:page_size, 0:D])
                    else:
                        T.fill(k_l1_all[1, 0:page_size, 0:D], T.cast(0.0, dtype))
                    T.ascend_set_flag("MTE2_MTE1", 1)
                    if pages > 2:
                        T.copy(K[sl2:sl2 + page_size, h, 0:D], k_l1_all[2, 0:page_size, 0:D])
                    else:
                        T.fill(k_l1_all[2, 0:page_size, 0:D], T.cast(0.0, dtype))
                    T.ascend_set_flag("MTE2_MTE1", 2)
                    if pages > 3:
                        T.copy(K[sl3:sl3 + page_size, h, 0:D], k_l1_all[3, 0:page_size, 0:D])
                    else:
                        T.fill(k_l1_all[3, 0:page_size, 0:D], T.cast(0.0, dtype))
                    T.ascend_set_flag("MTE2_MTE1", 3)
                    if pages > 0:
                        if rows0 < page_size:
                            T.fill(v_l1_pages[0, 0:D, 0:page_size], T.cast(0.0, dtype))
                            T.copy(V[sl0:sl0 + rows0, h, 0:D], v_l1_pages[0, 0:D, 0:page_size], transpose=True)
                        else:
                            T.copy(V[sl0:sl0 + page_size, h, 0:D], v_l1_pages[0, 0:D, 0:page_size], transpose=True)
                    else:
                        T.fill(v_l1_pages[0, 0:D, 0:page_size], T.cast(0.0, dtype))
                    if pages > 1:
                        if rows1 < page_size:
                            T.fill(v_l1_pages[1, 0:D, 0:page_size], T.cast(0.0, dtype))
                            T.copy(V[sl1:sl1 + rows1, h, 0:D], v_l1_pages[1, 0:D, 0:page_size], transpose=True)
                        else:
                            T.copy(V[sl1:sl1 + page_size, h, 0:D], v_l1_pages[1, 0:D, 0:page_size], transpose=True)
                    else:
                        T.fill(v_l1_pages[1, 0:D, 0:page_size], T.cast(0.0, dtype))
                    if pages > 2:
                        if rows2 < page_size:
                            T.fill(v_l1_pages[2, 0:D, 0:page_size], T.cast(0.0, dtype))
                            T.copy(V[sl2:sl2 + rows2, h, 0:D], v_l1_pages[2, 0:D, 0:page_size], transpose=True)
                        else:
                            T.copy(V[sl2:sl2 + page_size, h, 0:D], v_l1_pages[2, 0:D, 0:page_size], transpose=True)
                    else:
                        T.fill(v_l1_pages[2, 0:D, 0:page_size], T.cast(0.0, dtype))
                    if pages > 3:
                        if rows3 < page_size:
                            T.fill(v_l1_pages[3, 0:D, 0:page_size], T.cast(0.0, dtype))
                            T.copy(V[sl3:sl3 + rows3, h, 0:D], v_l1_pages[3, 0:D, 0:page_size], transpose=True)
                        else:
                            T.copy(V[sl3:sl3 + page_size, h, 0:D], v_l1_pages[3, 0:D, 0:page_size], transpose=True)
                    else:
                        T.fill(v_l1_pages[3, 0:D, 0:page_size], T.cast(0.0, dtype))
                T.ascend_wait_flag("MTE2_MTE1", 5)
                T.copy(q_l1, q_l0)
                # QK page pipelined with K MTE2 and V MTE2
                for p in T.unroll(max_pages, explicit=True):
                    T.ascend_wait_flag("MTE2_MTE1", p)
                    T.copy(k_l1_all[p, 0:page_size, 0:D], k_l0)
                    T.ascend_set_flag("MTE1_M", 0)
                    T.ascend_wait_flag("MTE1_M", 0)
                    T.gemm(q_l0, k_l0, acc_qk[p:p + 1, 0:M, 0:page_size], transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_MTE1", 0)
                    T.ascend_wait_flag("M_MTE1", 0)
                T.ascend_set_flag("M_FIX", 0)
                T.ascend_wait_flag("M_FIX", 0)
                T.copy(acc_qk[0, 0:Sq, 0:page_size], WS_S[bx, 0:Sq, 0:page_size])
                T.copy(acc_qk[1, 0:Sq, 0:page_size], WS_S[bx, 0:Sq, page_size:2 * page_size])
                T.copy(acc_qk[2, 0:Sq, 0:page_size], WS_S[bx, 0:Sq, 2 * page_size:3 * page_size])
                T.copy(acc_qk[3, 0:Sq, 0:page_size], WS_S[bx, 0:Sq, 3 * page_size:4 * page_size])
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)

                # ---- Phase 3: wait for P, then PV ----
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 1)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 17)
                T.copy(WS_Ph[bx, 0:Sq, 0:N], p_l1_h[0:Sq, 0:N])
                T.ascend_set_flag("MTE2_MTE1", 3)
                T.ascend_wait_flag("MTE2_MTE1", 3)
                for p in T.unroll(max_pages, explicit=True):
                    for kk in T.unroll(page_size // pv_k, explicit=True):
                        base = p * page_size + kk * pv_k
                        T.copy(p_l1_h[0:Sq, base:base + pv_k], p_l0_h[0:Sq, 0:pv_k])
                        T.copy(v_l1_pages[p, 0:D, kk * pv_k:(kk + 1) * pv_k], v_l0)
                        T.ascend_set_flag("MTE1_M", 0)
                        T.ascend_wait_flag("MTE1_M", 0)
                        T.gemm(p_l0_h, v_l0, acc_pv, transpose_B=True,
                               clear_accum=(p == 0 and kk == 0))
                        T.ascend_set_flag("M_MTE1", 0)
                        T.ascend_wait_flag("M_MTE1", 0)
                T.ascend_set_flag("M_FIX", 0)
                T.ascend_wait_flag("M_FIX", 0)
                T.copy(acc_pv, OutO[b, 0:Sq, h, 0:D])

            with T.Vector(2) as sid:
                s_ub = T.alloc_shared((2, N), "float32")
                ph_ub = T.alloc_shared((2, N), dtype)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 0)
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("MTE3_V", 0)
                b = bx // H
                if Sq == 4:
                    q0 = sid * 2
                    len_base = Lens[b]
                    len0 = T.min(T.max(((len_base - 3 + q0) if is_causal else len_base), 0), N)
                    len1 = T.min(T.max(((len_base - 3 + q0 + 1) if is_causal else len_base), 0), N)
                    T.ascend_wait_flag("V_MTE2", 0)
                    T.copy(WS_S[bx, q0:q0 + 2, 0:N], s_ub)
                    T.ascend_set_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE3_V", 0)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        mask16 = T.simd.pset(16)
                        negv = T.simd.vdup(T.float32(neg), "float32")
                        zerov = T.simd.vdup(T.float32(0.0), "float32")
                        onev = T.simd.vdup(T.float32(1.0), "float32")
                        denv = T.simd.vdup(T.float32(1.0e-30), "float32")
                        for row in T.unroll(2, explicit=True):
                            length = len0 if row == 0 else len1
                            nfull = length // 64
                            rem = length - nfull * 64
                            m = T.simd.alloc_local(1, "float32")
                            l = T.simd.alloc_local(1, "float32")
                            m[0] = negv
                            l[0] = zerov
                            for c in T.serial(0, nfull):
                                sc = T.simd.vmuls(T.simd.vld(s_ub[row, c * 64]),
                                                  T.float32(scale), full)
                                T.simd.vsts(s_ub[row, c * 64], sc, full)
                                m[0] = T.simd.vmax(m[0], sc, full)
                            if rem > 0:
                                sc = T.simd.vmuls(T.simd.vld(s_ub[row, nfull * 64]),
                                                  T.float32(scale), full)
                                z = T.simd.vsel(sc, negv, T.simd.update_mask(rem, 32))
                                T.simd.vsts(s_ub[row, nfull * 64], z, full)
                                m[0] = T.simd.vmax(m[0], z, full)
                            ms = T.simd.vdupv(T.simd.vcmax(m[0], full), full)
                            T.simd.mem_bar("VST_VLD")
                            for c in T.serial(0, nfull):
                                ev = T.simd.vexpdif(T.simd.vld(s_ub[row, c * 64]), ms, full)
                                T.simd.vsts(s_ub[row, c * 64], ev, full)
                                l[0] = T.simd.vadd(l[0], ev, full)
                            if rem > 0:
                                ev = T.simd.vexpdif(T.simd.vld(s_ub[row, nfull * 64]), ms, full)
                                ev = T.simd.vsel(ev, zerov, T.simd.update_mask(rem, 32))
                                T.simd.vsts(s_ub[row, nfull * 64], ev, full)
                                l[0] = T.simd.vadd(l[0], ev, full)
                                for c in T.serial(nfull + 1, n_chunks):
                                    T.simd.vsts(s_ub[row, c * 64], zerov, full)
                            else:
                                for c in T.serial(nfull, n_chunks):
                                    T.simd.vsts(s_ub[row, c * 64], zerov, full)
                            T.simd.mem_bar("VST_VLD")
                            tot = T.simd.vdupv(T.simd.vcadd(l[0], full), full)
                            inv = T.simd.vdiv(onev, T.simd.vmax(tot, denv, full), full,
                                              precision="ftz_true")
                            for c in T.serial(0, n_chunks):
                                pv = T.simd.vmul(T.simd.vld(s_ub[row, c * 64]), inv, full)
                                ph16 = T.simd.vcvt(pv, dtype, full, sat=False, part=0)
                                T.simd.vsts(ph_ub[row, c * 64], ph16, mask16, dist="PK_B32")
                    T.ascend_set_flag("V_MTE2", 0)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(ph_ub, WS_Ph[bx, q0:q0 + 2, 0:N])
                    T.ascend_set_flag("MTE3_V", 0)
                else:
                    s_ub_g = T.alloc_shared((1, N), "float32")
                    ph_ub_g = T.alloc_shared((1, N), dtype)
                    for qi in T.serial(Sq):
                        if qi % 2 == sid:
                            length = T.min(T.max(((Lens[b] - Sq + 1 + qi) if is_causal else Lens[b]), 0), N)
                            T.ascend_wait_flag("V_MTE2", 0)
                            T.copy(WS_S[bx, qi, 0:N], s_ub_g[0, 0:N])
                            T.ascend_set_flag("MTE2_V", 0)
                            T.ascend_wait_flag("MTE2_V", 0)
                            T.ascend_wait_flag("MTE3_V", 0)
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                mask16 = T.simd.pset(16)
                                negv = T.simd.vdup(T.float32(neg), "float32")
                                zerov = T.simd.vdup(T.float32(0.0), "float32")
                                onev = T.simd.vdup(T.float32(1.0), "float32")
                                denv = T.simd.vdup(T.float32(1.0e-30), "float32")
                                nfull = length // 64
                                rem = length - nfull * 64
                                m = T.simd.alloc_local(1, "float32")
                                l = T.simd.alloc_local(1, "float32")
                                m[0] = negv
                                l[0] = zerov
                                for c in T.serial(0, nfull):
                                    sc = T.simd.vmuls(T.simd.vld(s_ub_g[0, c * 64]),
                                                      T.float32(scale), full)
                                    T.simd.vsts(s_ub_g[0, c * 64], sc, full)
                                    m[0] = T.simd.vmax(m[0], sc, full)
                                if rem > 0:
                                    sc = T.simd.vmuls(T.simd.vld(s_ub_g[0, nfull * 64]),
                                                      T.float32(scale), full)
                                    z = T.simd.vsel(sc, negv, T.simd.update_mask(rem, 32))
                                    T.simd.vsts(s_ub_g[0, nfull * 64], z, full)
                                    m[0] = T.simd.vmax(m[0], z, full)
                                ms = T.simd.vdupv(T.simd.vcmax(m[0], full), full)
                                T.simd.mem_bar("VST_VLD")
                                for c in T.serial(0, nfull):
                                    ev = T.simd.vexpdif(T.simd.vld(s_ub_g[0, c * 64]), ms, full)
                                    T.simd.vsts(s_ub_g[0, c * 64], ev, full)
                                    l[0] = T.simd.vadd(l[0], ev, full)
                                if rem > 0:
                                    ev = T.simd.vexpdif(T.simd.vld(s_ub_g[0, nfull * 64]), ms, full)
                                    ev = T.simd.vsel(ev, zerov, T.simd.update_mask(rem, 32))
                                    T.simd.vsts(s_ub_g[0, nfull * 64], ev, full)
                                    l[0] = T.simd.vadd(l[0], ev, full)
                                    for c in T.serial(nfull + 1, n_chunks):
                                        T.simd.vsts(s_ub_g[0, c * 64], zerov, full)
                                else:
                                    for c in T.serial(nfull, n_chunks):
                                        T.simd.vsts(s_ub_g[0, c * 64], zerov, full)
                                T.simd.mem_bar("VST_VLD")
                                tot = T.simd.vdupv(T.simd.vcadd(l[0], full), full)
                                inv = T.simd.vdiv(onev, T.simd.vmax(tot, denv, full), full,
                                                  precision="ftz_true")
                                for c in T.serial(0, n_chunks):
                                    pv = T.simd.vmul(T.simd.vld(s_ub_g[0, c * 64]), inv, full)
                                    ph16 = T.simd.vcvt(pv, dtype, full, sat=False, part=0)
                                    T.simd.vsts(ph_ub_g[0, c * 64], ph16, mask16, dist="PK_B32")
                            T.ascend_set_flag("V_MTE2", 0)
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.copy(ph_ub_g[0, 0:N], WS_Ph[bx, qi, 0:N])
                            T.ascend_set_flag("MTE3_V", 0)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 1)

    return tilelang.compile(main, target="ascend", out_idx=[], pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        })




def build_cube_split_b2_p(B, Sq, H, D, page_size, max_pages, kv_rows, is_causal,
                        dtype="float16", l2_keep=True):
    """B=2 packed, n_splits=2, physical-page order with per-row masks.

    Requires B==2, D==64, page_size==256, max_pages==4, kv_rows==Ntotal,
    1<=Sq<=4 (rows=2*Sq<=8), works=H, blocks=2*H<=28.
    """
    assert B == 2 and D == 64 and page_size == 256 and max_pages == 4
    rows = B * Sq
    assert rows <= 8
    works = H
    blocks = works * 2
    assert blocks <= 28
    pps = max_pages // 2
    Nsplit = pps * page_size
    Ntotal = max_pages * page_size
    ps = page_size
    M = 16
    pv_k = 256
    n_chunks = Nsplit // 64
    scale = D ** -0.5
    neg = -3.0e38
    l2p = "NOTALLOC_KEEP" if l2_keep else None

    @T.prim_func
    def main(
        Q: T.Tensor((B, Sq, H, D), dtype),
        K: T.Tensor((kv_rows, H, D), dtype),
        V: T.Tensor((kv_rows, H, D), dtype),
        Lens: T.Tensor((B,), "int32"),
        Table: T.Tensor((B, max_pages), "int32"),
        OutO: T.Tensor((B, Sq, H, D), dtype),
        WS_S: T.Tensor((blocks, rows, Nsplit), "float32"),
        WS_Ph: T.Tensor((blocks, rows, Nsplit), dtype),
        PartStats: T.Tensor((works, 2, rows, 16), "float32"),
        WS_O: T.Tensor((works, 2, rows, D), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            with T.Cube():
                q_l1 = T.alloc_l1((M, D), dtype)
                k_l1_pages = T.alloc_l1((pps, page_size, D), dtype)
                q_l0 = T.alloc_l0a((M, D), dtype)
                k_l0 = T.alloc_l0b((page_size, D), dtype)
                acc_qk = T.alloc_l0c((pps, M, page_size), "float32")
                p_l1_h = T.alloc_l1((M, Nsplit), dtype)
                p_l0_h = T.alloc_l0a((M, pv_k), dtype)
                v_l1_pages = T.alloc_l1((pps, D, page_size), dtype)
                v_l0 = T.alloc_l0b((D, pv_k), dtype)
                acc_pv = T.alloc_l0c((M, D), "float32")

                work = bx // 2
                split = bx % 2
                h = work
                pbase = split * pps

                T.fill(q_l1, T.cast(0.0, dtype))
                T.copy(Q[0, 0:Sq, h, 0:D], q_l1[0:Sq, 0:D])
                T.copy(Q[1, 0:Sq, h, 0:D], q_l1[Sq:2 * Sq, 0:D])
                T.ascend_set_flag("MTE2_MTE1", 5)

                for lp in T.unroll(pps, explicit=True):
                    sl = (pbase + lp) * ps
                    T.copy(K[sl:sl + ps, h, 0:D], k_l1_pages[lp, 0:ps, 0:D], l2_cache_ctrl=l2p)
                    T.ascend_set_flag("MTE2_MTE1", lp)
                for lp in T.unroll(pps, explicit=True):
                    sl = (pbase + lp) * ps
                    T.copy(V[sl:sl + ps, h, 0:D], v_l1_pages[lp, 0:D, 0:ps],
                           transpose=True, l2_cache_ctrl=l2p)

                T.ascend_set_flag("MTE2_MTE1", 4)
                T.ascend_wait_flag("MTE2_MTE1", 5)
                T.copy(q_l1, q_l0)
                for lp in T.unroll(pps, explicit=True):
                    T.ascend_wait_flag("MTE2_MTE1", lp)
                    T.copy(k_l1_pages[lp, 0:ps, 0:D], k_l0)
                    T.ascend_set_flag("MTE1_M", 0)
                    T.ascend_wait_flag("MTE1_M", 0)
                    T.gemm(q_l0, k_l0, acc_qk[lp:lp + 1, 0:M, 0:ps],
                           transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_MTE1", 0)
                    T.ascend_wait_flag("M_MTE1", 0)
                T.ascend_set_flag("M_FIX", 0)
                T.ascend_wait_flag("M_FIX", 0)
                for lp in T.unroll(pps, explicit=True):
                    T.copy(acc_qk[lp, 0:rows, 0:ps],
                           WS_S[bx, 0:rows, lp * ps:(lp + 1) * ps])
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 1)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 17)
                T.copy(WS_Ph[bx, 0:rows, 0:Nsplit], p_l1_h[0:rows, 0:Nsplit])
                T.ascend_set_flag("MTE2_MTE1", 3)
                T.ascend_wait_flag("MTE2_MTE1", 3)
                T.ascend_wait_flag("MTE2_MTE1", 4)
                for lp in T.unroll(pps, explicit=True):
                    for kk in T.unroll(ps // pv_k, explicit=True):
                        base = lp * ps + kk * pv_k
                        T.copy(p_l1_h[0:rows, base:base + pv_k], p_l0_h[0:rows, 0:pv_k])
                        T.copy(v_l1_pages[lp, 0:D, kk * pv_k:(kk + 1) * pv_k], v_l0)
                        T.ascend_set_flag("MTE1_M", 0)
                        T.ascend_wait_flag("MTE1_M", 0)
                        T.gemm(p_l0_h, v_l0, acc_pv, transpose_B=True,
                               clear_accum=(lp == 0 and kk == 0))
                        T.ascend_set_flag("M_MTE1", 0)
                        T.ascend_wait_flag("M_MTE1", 0)
                T.ascend_set_flag("M_FIX", 1)
                T.ascend_wait_flag("M_FIX", 1)
                T.copy(acc_pv[0:rows, 0:D], WS_O[work, split, 0:rows, 0:D])
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 2)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 18)

            with T.Vector(2) as sid:
                s_ub = T.alloc_shared((Sq, Nsplit), "float32")
                ph_ub = T.alloc_shared((Sq, Nsplit), dtype)
                st_all = T.alloc_shared((Sq, 16), "float32")
                stats_ub = T.alloc_shared((2, Sq, 16), "float32")
                pacc_ub = T.alloc_shared((2, Sq, D), "float32")
                o_raw = T.alloc_shared((Sq, D), dtype)
                work_v = bx // 2
                split_v = bx % 2
                h_v = work_v
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 0)
                T.copy(WS_S[bx, sid * Sq:(sid + 1) * Sq, 0:Nsplit], s_ub)
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)
                for qi in T.serial(Sq):
                    b_r = sid
                    kv_len = T.min(T.max(Lens[b_r], 0), Ntotal)
                    lrow = (T.min(T.max(kv_len - Sq + 1 + qi, 0), Ntotal)
                            if is_causal else kv_len)
                    full = lrow // ps
                    rem = lrow - full * ps
                    t0 = Table[b_r, 0]
                    t1 = Table[b_r, 1]
                    t2 = Table[b_r, 2]
                    t3 = Table[b_r, 3]
                    p0 = split_v * 2
                    p1 = split_v * 2 + 1
                    v0 = (T.if_then_else((t0 == p0) and (full > 0), ps,
                          T.if_then_else((t0 == p0) and (full == 0) and (rem > 0), rem, 0))
                        + T.if_then_else((t1 == p0) and (full > 1), ps,
                          T.if_then_else((t1 == p0) and (full == 1) and (rem > 0), rem, 0))
                        + T.if_then_else((t2 == p0) and (full > 2), ps,
                          T.if_then_else((t2 == p0) and (full == 2) and (rem > 0), rem, 0))
                        + T.if_then_else((t3 == p0) and (full > 3), ps,
                          T.if_then_else((t3 == p0) and (full == 3) and (rem > 0), rem, 0)))
                    v1 = (T.if_then_else((t0 == p1) and (full > 0), ps,
                          T.if_then_else((t0 == p1) and (full == 0) and (rem > 0), rem, 0))
                        + T.if_then_else((t1 == p1) and (full > 1), ps,
                          T.if_then_else((t1 == p1) and (full == 1) and (rem > 0), rem, 0))
                        + T.if_then_else((t2 == p1) and (full > 2), ps,
                          T.if_then_else((t2 == p1) and (full == 2) and (rem > 0), rem, 0))
                        + T.if_then_else((t3 == p1) and (full > 3), ps,
                          T.if_then_else((t3 == p1) and (full == 3) and (rem > 0), rem, 0)))
                    with T.SimdVF():
                        fullm = T.simd.pset(32)
                        mask16 = T.simd.pset(16)
                        one = T.simd.pset(32, "PAT_VL1")
                        negv = T.simd.vdup(T.float32(neg), "float32")
                        zerov = T.simd.vdup(T.float32(0.0), "float32")
                        m = T.simd.alloc_local(1, "float32")
                        l = T.simd.alloc_local(1, "float32")
                        m[0] = negv
                        l[0] = zerov
                        for lp in T.unroll(2, explicit=True):
                            vv = v0 if lp == 0 else v1
                            for c in T.unroll(4, explicit=True):
                                rc = T.min(T.max(vv - c * 64, 0), 64)
                                sc = T.simd.vmuls(T.simd.vld(s_ub[qi, lp * 256 + c * 64]),
                                                  T.float32(scale), fullm)
                                z = T.simd.vsel(sc, negv, T.simd.update_mask(rc, 32))
                                T.simd.vsts(s_ub[qi, lp * 256 + c * 64], z, fullm)
                                m[0] = T.simd.vmax(m[0], z, fullm)
                        ms = T.simd.vdupv(T.simd.vcmax(m[0], fullm), fullm)
                        T.simd.mem_bar("VST_VLD")
                        for lp in T.unroll(2, explicit=True):
                            vv = v0 if lp == 0 else v1
                            for c in T.unroll(4, explicit=True):
                                rc = T.min(T.max(vv - c * 64, 0), 64)
                                ev = T.simd.vexpdif(T.simd.vld(s_ub[qi, lp * 256 + c * 64]), ms, fullm)
                                ev = T.simd.vsel(ev, zerov, T.simd.update_mask(rc, 32))
                                T.simd.vsts(s_ub[qi, lp * 256 + c * 64], ev, fullm)
                                l[0] = T.simd.vadd(l[0], ev, fullm)
                        T.simd.mem_bar("VST_VLD")
                        tot = T.simd.vdupv(T.simd.vcadd(l[0], fullm), fullm)
                        for c in T.serial(0, n_chunks):
                            pv = T.simd.vld(s_ub[qi, c * 64])
                            ph16 = T.simd.vcvt(pv, dtype, fullm, sat=False, part=0)
                            T.simd.vsts(ph_ub[qi, c * 64], ph16, mask16, dist="PK_B32")
                        T.simd.vsts(st_all[qi, 0], ms, one, extent=1)
                        T.simd.vsts(st_all[qi, 8], tot, one, extent=1)
                T.ascend_set_flag("V_S", 0)
                T.ascend_wait_flag("V_S", 0)
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(ph_ub, WS_Ph[bx, sid * Sq:(sid + 1) * Sq, 0:Nsplit])
                T.copy(st_all, PartStats[work_v, split_v, sid * Sq:(sid + 1) * Sq, 0:16])
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 1)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 2)
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
                if split_v == 0:
                    T.copy(PartStats[work_v, 0:2, sid * Sq:(sid + 1) * Sq, 0:16], stats_ub)
                    T.copy(WS_O[work_v, 0:2, sid * Sq:(sid + 1) * Sq, 0:D], pacc_ub)
                    T.ascend_set_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE2_V", 0)
                    for qi in T.serial(Sq):
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            mm = T.simd.alloc_local(1, "float32")
                            aa = T.simd.alloc_local(1, "float32")
                            ss = T.simd.alloc_local(1, "float32")
                            mm[0] = T.simd.vmax(
                                T.simd.vld(stats_ub[0, qi, 0], dist="BRC_B32"),
                                T.simd.vld(stats_ub[1, qi, 0], dist="BRC_B32"), mask)
                            aa[0] = T.simd.vdup(T.float32(0.0), "float32")
                            ss[0] = T.simd.vdup(T.float32(0.0), "float32")
                            for sp in T.unroll(2, explicit=True):
                                w = T.simd.vexpdif(
                                    T.simd.vld(stats_ub[sp, qi, 0], dist="BRC_B32"), mm[0], mask)
                                ss[0] = T.simd.vadd(ss[0], T.simd.vmul(
                                    w, T.simd.vld(stats_ub[sp, qi, 8], dist="BRC_B32"), mask), mask)
                                aa[0] = T.simd.vadd(aa[0], T.simd.vmul(
                                    T.simd.vld(pacc_ub[sp, qi, 0]), w, mask), mask)
                            inv = T.simd.vdiv(
                                T.simd.vdup(T.float32(1.0), "float32"),
                                T.simd.vmax(ss[0], T.simd.vdup(T.float32(1.0e-30), "float32"), mask),
                                mask)
                            out0 = T.simd.vcvt(T.simd.vmul(aa[0], inv, mask), dtype, mask, sat=False)
                            T.simd.vsts(o_raw[qi, 0], out0, mask, dist="PK_B32")
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    for qi in T.serial(Sq):
                        T.copy(o_raw[qi:qi + 1, 0:D], OutO[sid, qi:qi + 1, h_v, 0:D])

    return tilelang.compile(main, target="ascend", out_idx=[], pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        "tl.enable_fast_math": False,
    })


def build_cube_single_w2_p(B, Sq, H, D, page_size, max_pages, kv_rows, is_causal,
                         dtype="float16", l2_keep=False):
    """Single-block-per-(b,h) Cube kernel for page_size=256, D=64, max_pages=2, Sq==1."""
    assert Sq == 1 and D == 64 and page_size == 256 and max_pages == 2
    works = B * H
    assert works <= 28
    N = max_pages * page_size
    M = 16
    pv_k = 256
    n_chunks = N // 64
    scale = D ** -0.5
    neg = -3.0e38
    l2p = "NOTALLOC_KEEP" if l2_keep else None

    @T.prim_func
    def main(
        Q: T.Tensor((B, 1, H, D), dtype),
        K: T.Tensor((kv_rows, H, D), dtype),
        V: T.Tensor((kv_rows, H, D), dtype),
        Lens: T.Tensor((B,), "int32"),
        Table: T.Tensor((B, max_pages), "int32"),
        OutO: T.Tensor((B, 1, H, D), dtype),
        WS_S: T.Tensor((works, M, N), "float32"),
        WS_Ph: T.Tensor((works, M, N), dtype),
    ):
        with T.Kernel(works) as bx:
            with T.Cube():
                q_l1 = T.alloc_l1((M, D), dtype)
                k_l1 = T.alloc_l1((max_pages, page_size, D), dtype)
                q_l0 = T.alloc_l0a((M, D), dtype)
                k_l0 = T.alloc_l0b((page_size, D), dtype)
                acc_qk = T.alloc_l0c((max_pages, M, page_size), "float32")
                p_l1_h = T.alloc_l1((M, N), dtype)
                p_l0_h = T.alloc_l0a((M, pv_k), dtype)
                v_l1 = T.alloc_l1((max_pages, D, page_size), dtype)
                v_l0 = T.alloc_l0b((D, pv_k), dtype)
                acc_pv = T.alloc_l0c((M, D), "float32")

                b = bx // H
                h = bx % H
                length = T.min(T.max(Lens[b], 0), N)
                pages = T.ceildiv(length, page_size)
                sl0 = T.min(T.max(Table[b, 0], 0), kv_rows // page_size - 1) * page_size
                sl1 = T.min(T.max(Table[b, 1], 0), kv_rows // page_size - 1) * page_size
                T.assume(sl0 >= 0)
                T.assume(sl0 <= kv_rows - page_size)
                T.assume(sl1 >= 0)
                T.assume(sl1 <= kv_rows - page_size)
                rows0 = T.min(page_size, length)
                rows1 = T.min(page_size, length - page_size)

                T.fill(q_l1, T.cast(0.0, dtype))
                T.copy(Q[b, 0:1, h, 0:D], q_l1[0:1, 0:D])
                T.ascend_set_flag("MTE2_MTE1", 5)
                if pages > 0:
                    T.copy(K[sl0:sl0 + page_size, h, 0:D], k_l1[0, 0:page_size, 0:D], l2_cache_ctrl=l2p)
                else:
                    T.fill(k_l1[0, 0:page_size, 0:D], T.cast(0.0, dtype))
                T.ascend_set_flag("MTE2_MTE1", 0)
                if pages > 1:
                    T.copy(K[sl1:sl1 + page_size, h, 0:D], k_l1[1, 0:page_size, 0:D], l2_cache_ctrl=l2p)
                else:
                    T.fill(k_l1[1, 0:page_size, 0:D], T.cast(0.0, dtype))
                T.ascend_set_flag("MTE2_MTE1", 1)
                if pages > 0:
                    if rows0 < page_size:
                        T.fill(v_l1[0, 0:D, 0:page_size], T.cast(0.0, dtype))
                        T.copy(V[sl0:sl0 + rows0, h, 0:D], v_l1[0, 0:D, 0:page_size],
                               transpose=True, l2_cache_ctrl=l2p)
                    else:
                        T.copy(V[sl0:sl0 + page_size, h, 0:D], v_l1[0, 0:D, 0:page_size],
                               transpose=True, l2_cache_ctrl=l2p)
                else:
                    T.fill(v_l1[0, 0:D, 0:page_size], T.cast(0.0, dtype))
                if pages > 1:
                    if rows1 < page_size:
                        T.fill(v_l1[1, 0:D, 0:page_size], T.cast(0.0, dtype))
                        T.copy(V[sl1:sl1 + rows1, h, 0:D], v_l1[1, 0:D, 0:page_size],
                               transpose=True, l2_cache_ctrl=l2p)
                    else:
                        T.copy(V[sl1:sl1 + page_size, h, 0:D], v_l1[1, 0:D, 0:page_size],
                               transpose=True, l2_cache_ctrl=l2p)
                else:
                    T.fill(v_l1[1, 0:D, 0:page_size], T.cast(0.0, dtype))
                T.ascend_set_flag("MTE2_MTE1", 4)
                T.ascend_wait_flag("MTE2_MTE1", 5)
                T.copy(q_l1, q_l0)
                for p in T.unroll(max_pages, explicit=True):
                    T.ascend_wait_flag("MTE2_MTE1", p)
                    T.copy(k_l1[p, 0:page_size, 0:D], k_l0)
                    T.ascend_set_flag("MTE1_M", 0)
                    T.ascend_wait_flag("MTE1_M", 0)
                    T.gemm(q_l0, k_l0, acc_qk[p:p + 1, 0:M, 0:page_size], transpose_B=True,
                           clear_accum=True)
                    T.ascend_set_flag("M_MTE1", 0)
                    T.ascend_wait_flag("M_MTE1", 0)
                T.ascend_set_flag("M_FIX", 0)
                T.ascend_wait_flag("M_FIX", 0)
                T.copy(acc_qk[0, 0:1, 0:page_size], WS_S[bx, 0:1, 0:page_size])
                T.copy(acc_qk[1, 0:1, 0:page_size], WS_S[bx, 0:1, page_size:2 * page_size])
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 1)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 17)
                T.copy(WS_Ph[bx, 0:1, 0:N], p_l1_h[0:1, 0:N])
                T.ascend_set_flag("MTE2_MTE1", 3)
                T.ascend_wait_flag("MTE2_MTE1", 3)
                T.ascend_wait_flag("MTE2_MTE1", 4)
                for p in T.unroll(max_pages, explicit=True):
                    for kk in T.unroll(page_size // pv_k, explicit=True):
                        base = p * page_size + kk * pv_k
                        T.copy(p_l1_h[0:1, base:base + pv_k], p_l0_h[0:1, 0:pv_k])
                        T.copy(v_l1[p, 0:D, kk * pv_k:(kk + 1) * pv_k], v_l0)
                        T.ascend_set_flag("MTE1_M", 0)
                        T.ascend_wait_flag("MTE1_M", 0)
                        T.gemm(p_l0_h, v_l0, acc_pv, transpose_B=True,
                               clear_accum=(p == 0 and kk == 0))
                        T.ascend_set_flag("M_MTE1", 0)
                        T.ascend_wait_flag("M_MTE1", 0)
                T.ascend_set_flag("M_FIX", 0)
                T.ascend_wait_flag("M_FIX", 0)
                T.copy(acc_pv, OutO[b, 0:1, h, 0:D])

            with T.Vector(2) as sid:
                s_ub = T.alloc_shared((1, N), "float32")
                ph_ub = T.alloc_shared((1, N), dtype)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 0)
                if sid == 0:
                    b = bx // H
                    length = T.min(T.max(Lens[b], 0), N)
                    T.copy(WS_S[bx, 0:1, 0:N], s_ub)
                    T.ascend_set_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE2_V", 0)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        mask16 = T.simd.pset(16)
                        negv = T.simd.vdup(T.float32(neg), "float32")
                        zerov = T.simd.vdup(T.float32(0.0), "float32")
                        nfull = length // 64
                        rem = length - nfull * 64
                        m = T.simd.alloc_local(1, "float32")
                        l = T.simd.alloc_local(1, "float32")
                        m[0] = negv
                        l[0] = zerov
                        for c in T.serial(0, nfull):
                            sc = T.simd.vmuls(T.simd.vld(s_ub[0, c * 64]), T.float32(scale), full)
                            T.simd.vsts(s_ub[0, c * 64], sc, full)
                            m[0] = T.simd.vmax(m[0], sc, full)
                        if rem > 0:
                            sc = T.simd.vmuls(T.simd.vld(s_ub[0, nfull * 64]), T.float32(scale), full)
                            z = T.simd.vsel(sc, negv, T.simd.update_mask(rem, 32))
                            T.simd.vsts(s_ub[0, nfull * 64], z, full)
                            m[0] = T.simd.vmax(m[0], z, full)
                        ms = T.simd.vdupv(T.simd.vcmax(m[0], full), full)
                        T.simd.mem_bar("VST_VLD")
                        for c in T.serial(0, nfull):
                            ev = T.simd.vexpdif(T.simd.vld(s_ub[0, c * 64]), ms, full)
                            T.simd.vsts(s_ub[0, c * 64], ev, full)
                            l[0] = T.simd.vadd(l[0], ev, full)
                        if rem > 0:
                            ev = T.simd.vexpdif(T.simd.vld(s_ub[0, nfull * 64]), ms, full)
                            ev = T.simd.vsel(ev, zerov, T.simd.update_mask(rem, 32))
                            T.simd.vsts(s_ub[0, nfull * 64], ev, full)
                            l[0] = T.simd.vadd(l[0], ev, full)
                            for c in T.serial(nfull + 1, n_chunks):
                                T.simd.vsts(s_ub[0, c * 64], zerov, full)
                        else:
                            for c in T.serial(nfull, n_chunks):
                                T.simd.vsts(s_ub[0, c * 64], zerov, full)
                        T.simd.mem_bar("VST_VLD")
                        tot = T.simd.vdupv(T.simd.vcadd(l[0], full), full)
                        inv = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"),
                                          T.simd.vmax(tot, T.simd.vdup(T.float32(1.0e-30), "float32"), full),
                                          full, precision="ftz_true")
                        for c in T.serial(0, n_chunks):
                            pv = T.simd.vmul(T.simd.vld(s_ub[0, c * 64]), inv, full)
                            ph16 = T.simd.vcvt(pv, dtype, full, sat=False, part=0)
                            T.simd.vsts(ph_ub[0, c * 64], ph16, mask16, dist="PK_B32")
                    T.ascend_set_flag("V_S", 0)
                    T.ascend_wait_flag("V_S", 0)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(ph_ub, WS_Ph[bx, 0:1, 0:N])
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 1)

    return tilelang.compile(main, target="ascend", out_idx=[], pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        "tl.enable_fast_math": False,
    })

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
    l2_stream: bool = False,
):
    """Cube page-GEMM for few work items, the AIV kernel otherwise.

    A mixed (Cube+AIV) kernel serializes its vector section across work items on
    this backend: 8 items take 116 us and 16 take 223 us on the same per-item
    work. The Cube path therefore only pays off up to ``_CUBE_WORKS`` items.
    """
    if (dim in (64, 128) and page_size % _SIMD_SUB == 0
            and 4 * page_size * dim * 2 + 1024 <= 221184):
        if dim == 128:
            return _build_simd_explicit(
                batch, seqlen_q, heads, dim, page_size, max_pages, is_causal, dtype,
                blocks, l2_stream,
            )
        return _build_simd(
            batch, seqlen_q, heads, dim, page_size, max_pages, is_causal, dtype, blocks,
            l2_stream,
        )
    return _build_simt(
        batch, seqlen_q, heads, dim, page_size, max_pages, is_causal, dtype, blocks
    )


class AscendMHAPagedDecodeKernel(Kernel, MHAPagedDecodeFwdInterface):
    """Paged MHA decode, one work item per (batch, query, head)."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None
    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend_legacy"})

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
        if call.max_seqlen_q > 16:
            return "long query blocks are handled by the generic Ascend kernel"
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
        # K/V pool bytes (both tensors): stream through L2 without allocation when the
        # cache cannot hold the pool, leaving L2 for Q and partial-sum workspaces.
        l2_stream = call.seqlen_kv * call.heads * call.dim * 4 > 128 * 1024 * 1024
        # Four parity K/V buffers must fit the 216 KiB UB.  page=256,D=128
        # needs 256 KiB, so it must fall back to the two-buffer SIMT path.
        simd_ok = (call.dim in (64, 128) and call.page_size % _SIMD_SUB == 0
                   and 4 * call.page_size * call.dim * 2 + 1024 <= 221184)
        qgroup_ok = (
            simd_ok
            and 2 <= call.max_seqlen_q <= 8
            and _QGROUP_NS >= 1
        )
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
        # Single-head Stream-K: fill all 56 blocks when works < 56 and page-slot
        # space is large enough, with at most 3 partial slots per work.
        _h1_tile = min(call.page_size, 128)
        _h1_subs = call.page_size // _h1_tile
        _h1_slots = pages_req * _h1_subs
        _h1_total = works * _h1_slots
        _h1_per = _h1_total // _BLOCKS
        _h1_rem = _h1_total % _BLOCKS
        _h1_parts = -(-_h1_slots // max(1, _h1_per)) + 1 if _h1_per > 0 else 99
        h1_ok = (
            not qgroup_ok and not g2_ok and simd_ok
            and call.max_seqlen_q == 1 and call.dim == 64
            and works < _BLOCKS and _h1_total >= 256
            and _h1_per >= 1 and _h1_parts <= 3
        )
        self._streamk = False
        self._fused = False
        split_b2_ok = (
            call.dtype == torch.float16
            and call.batch == 2
            and call.max_seqlen_q == 1
            and call.dim == 64 and call.page_size == 256
            and call.max_pages_per_req == 4
            and call.seqlen_kv == call.max_pages_per_req * call.page_size
            and call.heads * 2 <= 28
        )
        cube_w2_ok = (
            not split_b2_ok
            and call.dtype == torch.float16
            and call.max_seqlen_q == 1
            and call.dim == 64 and call.page_size == 256
            and call.max_pages_per_req == 2
            and call.batch * call.heads <= 28
        )
        cube_ok = (
            not split_b2_ok and not cube_w2_ok
            and call.dtype == torch.float16
            and 1 <= call.max_seqlen_q <= 16
            and call.max_pages_per_req == 4
            and call.batch * call.heads <= 28
            and (
                (call.dim == 64 and call.page_size == 256 and call.seqlen_kv >= 1024)
                or (call.dim == 128 and call.page_size == 128 and call.seqlen_kv >= 512)
            )
        )
        self._cube_mode = cube_ok or cube_w2_ok or split_b2_ok
        self._cube_singlep = bool(cube_ok or cube_w2_ok)
        self._cube_split2 = bool(split_b2_ok)
        self._cube_ws = {}
        if split_b2_ok:
            self._ns = 2
            self.use_split = False
            self._run = self._cube_run
            self._cube_kernel = build_cube_split_b2_p(
                call.batch, call.max_seqlen_q, call.heads, call.dim,
                call.page_size, call.max_pages_per_req, call.seqlen_kv,
                bool(call.is_causal), self.dtype_to_str(call.dtype),
                l2_keep=False,
            )
        elif cube_w2_ok:
            self._ns = 1
            self.use_split = False
            self._run = self._cube_run
            self._cube_kernel = build_cube_single_w2_p(
                call.batch, call.max_seqlen_q, call.heads, call.dim,
                call.page_size, call.max_pages_per_req, call.seqlen_kv,
                bool(call.is_causal), self.dtype_to_str(call.dtype),
                l2_keep=False,
            )
        elif cube_ok:
            self._ns = 1
            self.use_split = False
            self._run = self._cube_run
            self._cube_kernel = build_cube_single_p(
                call.batch, call.max_seqlen_q, call.heads, call.dim,
                call.page_size, call.max_pages_per_req, call.seqlen_kv,
                bool(call.is_causal), self.dtype_to_str(call.dtype),
            )
        elif qgroup_ok:
            self._ns = _QGROUP_NS
            self.use_split = self._ns >= 2
            if self.use_split:
                self._split = _build_simd_qgroup(
                    call.batch, call.max_seqlen_q, call.heads, call.dim, call.page_size,
                    call.max_pages_per_req, bool(call.is_causal),
                    self.dtype_to_str(call.dtype),
                    _combine_blocks(call.batch * call.heads * self._ns, _BLOCKS), self._ns,
                )
                self._fused = True
                self._combine = None
            else:
                self._run = _build_simd_qgroup(
                    call.batch, call.max_seqlen_q, call.heads, call.dim, call.page_size,
                    call.max_pages_per_req, bool(call.is_causal),
                    self.dtype_to_str(call.dtype),
                    _combine_blocks(call.batch * call.heads, _BLOCKS), 1,
                )
        elif g2_ok:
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
                    self.dtype_to_str(call.dtype), _BLOCKS, l2_stream,
                )
                self._fused = True
                self._combine = None
            else:
                self._ns = 1
                self.use_split = False
                self._run = _build_simd_g2(
                    call.batch, call.max_seqlen_q, call.heads, call.dim, call.page_size,
                    call.max_pages_per_req, bool(call.is_causal),
                    self.dtype_to_str(call.dtype), _BLOCKS, l2_stream,
                )
        elif h1_ok:
            self._ns = _h1_parts
            self.use_split = True
            self._split = _build_simd_h1_streamk(
                call.batch, call.max_seqlen_q, call.heads, call.dim, call.page_size,
                call.max_pages_per_req, bool(call.is_causal),
                self.dtype_to_str(call.dtype), _BLOCKS, _h1_parts, l2_stream,
            )
            self._fused = True
            self._combine = None
        elif (
            call.max_seqlen_q == 1 and call.dim == 64 and call.page_size == 256
            and (
                (works == 16 and pages_req >= 4)
                or (works == 8 and pages_req <= 2)
            )
        ):
            _subsplit_ns = 3
            self._ns = _subsplit_ns
            self.use_split = True
            self._fused = True
            self._combine = None
            self._split = _build_simd_subsplit(
                call.batch, call.max_seqlen_q, call.heads, call.dim, call.page_size,
                call.max_pages_per_req, bool(call.is_causal),
                self.dtype_to_str(call.dtype), works * _subsplit_ns, _subsplit_ns,
                l2_stream, False,
            )
        else:
            self._ns = wave_split_count(
                works, _BLOCKS, pages_req, call.dim, call.page_size, bool(call.is_causal)
            )
            self.use_split = works >= _CUBE_WORKS and self._ns >= 2
            if self.use_split:
                if simd_ok:
                    self._split = _build_simd_split(
                        call.batch,
                        call.max_seqlen_q,
                        call.heads,
                        call.dim,
                        call.page_size,
                        call.max_pages_per_req,
                        bool(call.is_causal),
                        self.dtype_to_str(call.dtype),
                        _combine_blocks(works * self._ns, _BLOCKS),
                        self._ns,
                        l2_stream,
                        call.dim == 64 and call.max_seqlen_q == 1 and works <= 8,
                    )
                    self._fused = True
                    self._combine = None
                else:
                    self._split = _build_simt_split(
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
                        _combine_blocks(works, _BLOCKS),
                        self._ns,
                    )
            else:
                self._run = _build(
                    call.batch, call.max_seqlen_q, call.heads, call.dim, call.page_size,
                    call.max_pages_per_req, bool(call.is_causal),
                    self.dtype_to_str(call.dtype), _combine_blocks(works, _BLOCKS), l2_stream,
                )

    def _cube_run(self, q, k_pool, v_pool, real_seqlen_kv, block_table):
        c = self.call
        dev = q.device
        if getattr(self, "_cube_split2", False):
            key = (dev.index if dev.index is not None else -1, self.dtype, "split2")
            ws = self._cube_ws.get(key)
            rows = c.batch * c.max_seqlen_q
            works = c.heads
            blocks = works * 2
            nsplit = (c.max_pages_per_req // 2) * c.page_size
            if ws is None:
                ws_s = torch.empty((blocks, rows, nsplit), dtype=torch.float32, device=dev)
                ws_ph = torch.empty((blocks, rows, nsplit), dtype=self.dtype, device=dev)
                pstats = torch.empty((works, 2, rows, 16), dtype=torch.float32, device=dev)
                wso = torch.empty((works, 2, rows, c.dim), dtype=torch.float32, device=dev)
                ws = (ws_s, ws_ph, pstats, wso)
                self._cube_ws[key] = ws
            out = torch.empty(q.shape, dtype=self.dtype, device=dev)
            ex = getattr(self, "_cube_exec", None)
            if ex is None:
                try:
                    ex = self._cube_kernel.adapter._get_executable()
                except Exception:
                    ex = self._cube_kernel
                self._cube_exec = ex
            ex(q, k_pool, v_pool, real_seqlen_kv, block_table,
               out, ws[0], ws[1], ws[2], ws[3])
            return out
        key = (dev.index if dev.index is not None else -1, self.dtype, "sp")
        ws = self._cube_ws.get(key)
        n = c.max_pages_per_req * c.page_size
        blocks = c.batch * c.heads
        if ws is None:
            ws_s = torch.empty((blocks, 16, n), dtype=torch.float32, device=dev)
            ws_ph = torch.empty((blocks, 16, n), dtype=self.dtype, device=dev)
            ws = (ws_s, ws_ph)
            self._cube_ws[key] = ws
        out = torch.empty(q.shape, dtype=self.dtype, device=dev)
        ex = getattr(self, "_cube_exec", None)
        if ex is None:
            try:
                ex = self._cube_kernel.adapter._get_executable()
            except Exception:
                ex = self._cube_kernel
            self._cube_exec = ex
        ex(q, k_pool, v_pool, real_seqlen_kv, block_table,
           out, ws[0], ws[1])
        return out

    def forward_fast(self, q, k_pool, v_pool, real_seqlen_kv, block_table):
        """Fast replay path after the first validated call."""
        if getattr(self, "_cube_mode", False):
            return self._cube_run(q, k_pool, v_pool, real_seqlen_kv, block_table)
        if self.use_split and self._fused:
            c = self.call
            dev = q.device
            works = c.batch * c.max_seqlen_q * c.heads
            stat_cols = self._ns if self._streamk else max(8, self._ns)
            key = (dev.index if dev.index is not None else -1, works, stat_cols, self._ns, c.dim, self.dtype)
            ws = self.__dict__.get("_vector_ws")
            if ws is None:
                ws = {}
                self._vector_ws = ws
            buf = ws.get(key)
            if buf is None:
                buf = (
                    torch.empty((works, stat_cols), dtype=torch.float32, device=dev),
                    torch.empty((works, stat_cols), dtype=torch.float32, device=dev),
                    torch.empty((works, self._ns, c.dim), dtype=torch.float32, device=dev),
                )
                ws[key] = buf
            pmax, psum, pacc = buf
            out = torch.empty((c.batch, c.max_seqlen_q, c.heads, c.dim), dtype=self.dtype, device=dev)
            ex = self.__dict__.get("_split_exec")
            if ex is None or self.__dict__.get("_split_exec_src") is not self._split:
                try:
                    ex = self._split.adapter._get_executable()
                except Exception:
                    ex = self._split
                self._split_exec = ex
                self._split_exec_src = self._split
            ex(q, k_pool, v_pool, real_seqlen_kv, block_table, pmax, psum, pacc, out)
            return out
        return self.forward(q, k_pool, v_pool, real_seqlen_kv, block_table)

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
            stat_cols = self._ns if self._streamk else max(8, self._ns)
            pmax = torch.empty((works, stat_cols), dtype=torch.float32, device=q.device)
            psum = torch.empty((works, stat_cols), dtype=torch.float32, device=q.device)
            pacc = torch.empty((works, self._ns, c.dim), dtype=torch.float32, device=q.device)
            out = torch.empty(
                (c.batch, c.max_seqlen_q, c.heads, c.dim), dtype=self.dtype, device=q.device
            )
            if self._fused:
                self._split(q, k_pool, v_pool, real_seqlen_kv, block_table,
                            pmax, psum, pacc, out)
            elif self._streamk:
                self._split(q, k_pool, v_pool, real_seqlen_kv, block_table,
                            pmax, psum, pacc, out)
                self._combine(pmax, psum, pacc, out)
            else:
                self._split(q, k_pool, v_pool, real_seqlen_kv, block_table, pmax, psum, pacc)
                self._combine(pmax, psum, pacc, out)
            return out
        return self._run(q, k_pool, v_pool, real_seqlen_kv, block_table)


if T is not None:
    from tileops._kernels.ascend.attention import mha_paged_decode_legacy as _legacy  # noqa: F401
    from tileops.backend._registry import register_kernel_type

    register_kernel_type("MHAPagedFwdOp", "ascend", AscendMHAPagedDecodeKernel)
