"""Ascend DeepSeek Sparse Attention (DSA) decode on the matrix unit.

The op reads a paged cache in the FlashMLA DeepSeek-V3.2 FP8 row format and attends over the
key positions ``indices`` names. A 656-byte row holds 512 ``float8_e4m3fn`` latent values,
four float32 scales (one per 128 of them) and 64 bfloat16 rope values; an output column takes
the dequantized latent as its value.

This module replaces the scalar implementation (``dsa_paged.py``, 0.0003% of peak) with the
matrix unit, staged because each stage wants a different engine:

====================  ======  ==================================================
stage                 engine  work
====================  ======  ==================================================
``gather_keys``       Vector  index list -> dense dequantized keys
``scores``            Cube    ``scores[h, j] = q[h] . key[j] * scale``
``softmax``           Vector  masked two-pass softmax, ``rowsum`` and ``lse``
``value``             Cube    ``out[h, :] = p[h, :] @ value[:, :]``
====================  ======  ==================================================

Only the first stage exists so far. It is also the one that can be checked bit-exactly (a
widen, one float32 multiply, one rounding), so it is the foundation to settle before any GEMM.

Three compiler constraints shape it, each isolated by probe:

* the cache reaches the kernel as typed views of one byte buffer. Expressing the row through
  ``T.reinterpret`` of a ``uint8`` load makes the Ascend frontend segfault whenever the row
  index is loaded rather than affine; a tensor declared ``float8_e4m3fn`` is fine;
* the 576 output columns are written by **one** vector block with a lane-selected branch.
  Splitting the latent and rope spans into two blocks fails to compile;
* a **narrowing** store inside that block must take its operands from UB. Multiplying a
  global-loaded ``float8_e4m3fn`` by a global-loaded scale and storing ``bfloat16`` silently
  writes zeros, while the same expression reading a staged copy is bit-exact.
"""

import functools

import torch

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:  # pragma: no cover - the package imports without the runtime
    tilelang = None
    T = None

__all__ = ["gather_keys", "s01_mix", "score_tiles", "scores", "softmax_rows", "value_rows"]

_LATENT = 512
_TAIL = 64
_EMBED = _LATENT + _TAIL
_GROUP = 128
_SCALE_BYTES = 16
_ROW = 656
# The row's three typed views: float32 slots before the scales, and the rope values' offset.
_SCALES_AT = _LATENT // 4
_ROPE_AT = (_LATENT + _SCALE_BYTES) // 2
_F32_PER_ROW = _ROW // 4
_BF16_PER_ROW = _ROW // 2
# A 32-byte window holds the four scales and stays a whole MTE granule.
_SCALE_WINDOW = 8
# The scale+rope tail is 144 B: four fp32 scales at row bytes [512, 528), then
# 128 B of bf16 rope at [528, 656). It is staged as one 160 B row whose copy
# starts 16 B earlier (at byte 496), so the source window ends exactly at the
# row end and never reads past the tensor. The staged row is then
#   [16 B latent tail (unused)][16 B scales][128 B rope][16 B unused].
# One padding row absorbs the 64-lane f32 load used to reach the rope bits.
_TAIL_SRC_AT = _LATENT // 4 - 4
_TAIL_SCALE_AT = 4
_TAIL_ROPE_AT = 8
_TAIL_STRIDE = 40

_BLOCKS = 56  # 950PR vector cores
# Softmax keeps 64 lanes: its per-lane partials and the order they combine in are part
# of the bit-exact result, so the grouping cannot move.
_LANES = 64
# The gather dequant pass is elementwise, so its lane width is free. A SIMT iteration
# costs a thread barrier, and 576 columns are 9 iterations at 64 lanes, 3 at 256 and 2
# at 288; each widening cut the stage further (40-45% at 256, another third at 288).
_GATHER_LANES = 288
_UB_BUDGET = 168 * 1024
_MAX_TILE_ROWS = 32
# Softmax rows per vector region. Native SIMD works one 64-lane f32 register at a
# time; two rows keep two independent chains in flight and one stage under 42 KiB.
_SMAX_ROWS = 4
# The identity of a masked maximum, and the log-sum-exp an all-masked row keeps.
_NEGATIVE_LARGE = -3.4028234663852886e38
# Joint L2 budget for the 3-Kernel chain's intermediates (Vals + Scores + P + WS).
_L2_JOINT_THRESH = 128 * 1024 * 1024


def _cache_l2_ctrl(pages: int, page_size: int) -> int:
    return 4 if pages * page_size * _ROW > 64 * 1024 * 1024 else 0

# Cube geometry for the score stage. The output tile is (heads, keys) and the reduction
# runs over the 576-wide embedding, which is nine 64-deep MAD slices.
_CUBE_BLOCKS = 28  # 950PR cube cores
_MAD_K = 64
_SCORE_HEAD_TILE = 64
_SCORE_KEY_TILE = 128
_SCORE_DK_TILE = 192
_L1_BUDGET = 512 * 1024
_L0_BUDGET = 64 * 1024
_L0C_BUDGET = 256 * 1024


def _head_tile(heads: int) -> int:
    """Heads per Cube tile: 128 when the head extent allows it, so one K/V load
    feeds twice the query rows (and the tile count halves)."""
    return 128 if heads >= 128 else _SCORE_HEAD_TILE


def _tile_rows() -> int:
    """Rows of dequantized keys one work item stages, within the UB budget."""
    return max(1, min(_MAX_TILE_ROWS, _UB_BUDGET // (_EMBED * 2)))


def _choose_k_group(tasks: int, heads: int, topk: int, plan: tuple) -> int:
    head_tile, key_tile, dk_tile, stages, blocks = plan[:5]
    h_tiles = -(-heads // head_tile)
    k_tiles = -(-topk // key_tile)
    best_kg, best_cost = 1, None
    for kg in (1, 2, 4, 8, 16):
        if k_tiles % kg:
            continue
        waves = -(-(tasks * h_tiles * (k_tiles // kg)) // blocks)
        cost = waves * (head_tile / 128.0 + kg)
        if best_cost is None or cost < best_cost:
            best_kg, best_cost = kg, cost
    return best_kg


def _score_plan(heads: int, topk: int, tasks: int = 1):
    if _EMBED % _SCORE_DK_TILE or _SCORE_DK_TILE % _MAD_K:
        return None
    head_tile = _head_tile(heads)
    stages = 2
    if 3 * head_tile * _SCORE_DK_TILE * 2 + 2 * _SCORE_KEY_TILE * _SCORE_DK_TILE * 2 > _L1_BUDGET:
        return None
    if 4 * max(head_tile, _SCORE_KEY_TILE) * _MAD_K > _L0_BUDGET:
        return None
    if 4 * head_tile * _SCORE_KEY_TILE > _L0C_BUDGET:
        return None
    base = (head_tile, _SCORE_KEY_TILE, _SCORE_DK_TILE, stages, _CUBE_BLOCKS)
    kg = _choose_k_group(tasks, heads, topk, base)
    return base + (kg,)


@functools.lru_cache(maxsize=64)
def _scores(tasks: int, heads: int, topk: int, dtype: str, plan: tuple, blocks: int) -> object:
    head_tile, key_tile, dk_tile, stages, _, k_group = plan
    dk_tiles = _EMBED // dk_tile
    h_tiles = -(-heads // head_tile)
    k_tiles = -(-topk // key_tile)
    k_groups = k_tiles // k_group
    total = tasks * h_tiles * k_groups

    @T.prim_func
    def main(
        Q: T.Tensor((tasks, heads, _EMBED), dtype),
        Keys: T.Tensor((tasks, topk, _EMBED), dtype),
        Scores: T.Tensor((tasks, heads, topk), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            q_l1 = T.alloc_l1((dk_tiles, head_tile, dk_tile), dtype)
            k_l1 = T.alloc_l1((key_tile, dk_tile), dtype)
            q_l0 = T.alloc_l0a((head_tile, _MAD_K), dtype)
            k_l0 = T.alloc_l0b((key_tile, _MAD_K), dtype)
            acc = T.alloc_l0c((head_tile, key_tile), "float32")
            T.annotate_buffer_versions({k_l1: stages, q_l0: 2, k_l0: 2})
            tile = T.alloc_var("int32", init=bx)
            while tile < total:
                task = tile // (h_tiles * k_groups)
                h_tile = tile % (h_tiles * k_groups) // k_groups
                kg_idx = tile % k_groups
                h0 = h_tile * head_tile
                k0_base = kg_idx * k_group * key_tile
                bh = T.min(head_tile, heads - h0)
                for ko in T.serial(dk_tiles):
                    d0 = ko * dk_tile
                    T.copy(Q[task, h0 : h0 + bh, d0 : d0 + dk_tile], q_l1[ko, 0:bh, 0:dk_tile])
                for kgi in T.serial(k_group):
                    k0 = k0_base + kgi * key_tile
                    bk = T.min(key_tile, topk - k0)
                    for ko in T.Pipelined(dk_tiles, num_stages=stages):
                        d0 = ko * dk_tile
                        T.copy(Keys[task, k0 : k0 + bk, d0 : d0 + dk_tile], k_l1[0:bk, 0:dk_tile])
                        for mad in range(dk_tile // _MAD_K):
                            c0 = mad * _MAD_K
                            T.copy(q_l1[ko, 0:bh, c0 : c0 + _MAD_K], q_l0[0:bh, 0:_MAD_K])
                            T.copy(k_l1[0:bk, c0 : c0 + _MAD_K], k_l0[0:bk, 0:_MAD_K])
                            T.gemm(
                                q_l0[0:bh, 0:_MAD_K],
                                k_l0[0:bk, 0:_MAD_K],
                                acc[0:bh, 0:bk],
                                transpose_B=True,
                                clear_accum=ko == 0 and mad == 0,
                            )
                    T.copy(acc[0:bh, 0:bk], Scores[task, h0 : h0 + bh, k0 : k0 + bk])
                tile = tile + blocks

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


def score_tiles(heads: int, topk: int):
    """The Cube geometry the score stage would use, or ``None`` when it does not fit."""
    return _score_plan(heads, topk)


def scores(queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """``scores[t, h, j] = q[t, h, :] . keys[t, j, :]`` in float32, unscaled and unmasked."""
    tasks, heads, embed = queries.shape
    topk = keys.shape[1]
    if embed != _EMBED or keys.shape[2] != _EMBED:
        raise ValueError(f"the score stage reduces over {_EMBED} columns")
    plan = _score_plan(heads, topk, tasks)
    if plan is None:
        raise ValueError("no Cube tile fits this head and key extent")
    blocks = min(plan[4], tasks * -(-heads // plan[0]) * -(-topk // plan[5]))
    run = _scores(tasks, heads, topk, "bfloat16", plan, max(1, blocks))
    out = torch.empty((tasks, heads, topk), dtype=torch.float32, device=queries.device)
    run(queries, keys, out)
    return out


@functools.lru_cache(maxsize=64)
def _gather(
    batch: int,
    seq_len: int,
    topk: int,
    pages: int,
    page_size: int,
    table_width: int,
    blocks: int,
    tile_rows: int,
) -> object:
    """Dequantize the index list into dense keys, zeroing the slots that name no position.

    Two static staging parities: while tile ``s`` is dequantized on the vector engine,
    the slot pass and the two GM copies of tile ``s + 1`` are already in flight into
    the other parity. The prologue fills parity A; the loop prefetches the next tile
    before reducing the current one. Every tile's copies are issued together, so the
    DMA engine sees a whole tile of 512 B latent plus one 160 B scale+rope tail per
    row, instead of three requests per row. A closing PIPE_ALL joins the store and
    the prefetch, so the next iteration may overwrite the parity just consumed.
    """
    rows = batch * seq_len * topk
    keys_l2_ctrl = "NORMAL_FV" if rows * _EMBED * 2 <= 128 * 1024 * 1024 else None
    per_request = seq_len * topk
    cache_rows = pages * page_size
    tiles = -(-rows // tile_rows)
    steps = -(-tiles // blocks)

    @T.prim_func
    def main(
        Index: T.Tensor((batch, seq_len, topk), "int32"),
        Table: T.Tensor((batch, table_width), "int32"),
        Lens: T.Tensor((batch,), "int32"),
        CacheFP8: T.Tensor((cache_rows, _ROW), "float8_e4m3fn"),
        CacheF32: T.Tensor((cache_rows, _F32_PER_ROW), "float32"),
        CacheBf16: T.Tensor((cache_rows, _BF16_PER_ROW), "bfloat16"),
        Keys: T.Tensor((rows * _EMBED,), "bfloat16"),
    ):
        with T.Kernel(blocks) as bx:
            slots_a = T.alloc_shared((tile_rows,), "int32")
            slots_b = T.alloc_shared((tile_rows,), "int32")
            keys_a = T.alloc_shared((tile_rows * _EMBED,), "bfloat16")
            keys_b = T.alloc_shared((tile_rows * _EMBED,), "bfloat16")
            latent_a = T.alloc_shared((tile_rows, _LATENT), "float8_e4m3fn")
            latent_b = T.alloc_shared((tile_rows, _LATENT), "float8_e4m3fn")
            tail_a = T.alloc_shared((tile_rows + 1, _TAIL_STRIDE), "float32")
            tail_b = T.alloc_shared((tile_rows + 1, _TAIL_STRIDE), "float32")

            # Prologue: this block's first tile lands in parity A.
            first0 = bx * tile_rows
            req0 = first0 // per_request
            with T.SimtVF(threads=tile_rows):
                for r in T.Parallel(tile_rows):
                    row = first0 + r
                    slots_a[r] = -1
                    if row < rows:
                        position = Index[req0, row // topk % seq_len, row % topk]
                        if position >= 0 and position < Lens[req0]:
                            slots_a[r] = (
                                Table[req0, position // page_size] * page_size
                                + position % page_size
                            )

            T.ascend_pipe_barrier("PIPE_ALL")
            for r in T.serial(tile_rows):
                if slots_a[r] >= 0:
                    T.copy(CacheFP8[slots_a[r], 0:_LATENT], latent_a[r, 0:_LATENT])
                    T.copy(
                        CacheF32[slots_a[r], _TAIL_SRC_AT : _TAIL_SRC_AT + _TAIL_STRIDE],
                        tail_a[r, 0:_TAIL_STRIDE],
                    )

            T.ascend_pipe_barrier("PIPE_ALL")

            for step in T.serial(steps):
                work = step * blocks + bx
                first = work * tile_rows
                even = step % 2
                # Prefetch tile step+1 into the idle parity before reducing this one.
                if step + 1 < steps:
                    nfirst = ((step + 1) * blocks + bx) * tile_rows
                    nreq = nfirst // per_request
                    if even == 0:
                        with T.SimtVF(threads=tile_rows):
                            for r in T.Parallel(tile_rows):
                                row = nfirst + r
                                slots_b[r] = -1
                                if row < rows:
                                    position = Index[nreq, row // topk % seq_len, row % topk]
                                    if position >= 0 and position < Lens[nreq]:
                                        slots_b[r] = (
                                            Table[nreq, position // page_size] * page_size
                                            + position % page_size
                                        )

                    else:
                        with T.SimtVF(threads=tile_rows):
                            for r in T.Parallel(tile_rows):
                                row = nfirst + r
                                slots_a[r] = -1
                                if row < rows:
                                    position = Index[nreq, row // topk % seq_len, row % topk]
                                    if position >= 0 and position < Lens[nreq]:
                                        slots_a[r] = (
                                            Table[nreq, position // page_size] * page_size
                                            + position % page_size
                                        )

                    T.ascend_pipe_barrier("PIPE_ALL")
                    if even == 0:
                        for r in T.serial(tile_rows):
                            if slots_b[r] >= 0:
                                T.copy(CacheFP8[slots_b[r], 0:_LATENT], latent_b[r, 0:_LATENT])
                                T.copy(
                                    CacheF32[slots_b[r], _TAIL_SRC_AT : _TAIL_SRC_AT + _TAIL_STRIDE],
                                    tail_b[r, 0:_TAIL_STRIDE],
                                )

                    else:
                        for r in T.serial(tile_rows):
                            if slots_a[r] >= 0:
                                T.copy(CacheFP8[slots_a[r], 0:_LATENT], latent_a[r, 0:_LATENT])
                                T.copy(
                                    CacheF32[slots_a[r], _TAIL_SRC_AT : _TAIL_SRC_AT + _TAIL_STRIDE],
                                    tail_a[r, 0:_TAIL_STRIDE],
                                )

                if even == 0:
                    if first < rows:
                        count = T.min(tile_rows, rows - first)
                        with T.SimdVF():
                            full32 = T.simd.pset(32)
                            full16 = T.simd.pset(16)
                            rope16 = T.simd.pset(16, "PAT_VL64")
                            zero = T.simd.vcvt(
                                T.simd.vdup(T.float32(0.0), "float32"),
                                "bfloat16",
                                part=0,
                                sat=False,
                            )
                            for r in T.serial(tile_rows):
                                if slots_a[r] < 0:
                                    for i in T.serial(_EMBED // _LANES):
                                        T.simd.vsts(
                                            keys_a[r * _EMBED + i * _LANES],
                                            zero,
                                            full16,
                                            dist="PK_B32",
                                        )
                                else:
                                    for seg in T.serial(_LATENT // _GROUP):
                                        scale_v = T.simd.vld(tail_a[r, _TAIL_SCALE_AT + seg], dist="BRC_B32")
                                        for half in T.serial(_GROUP // _LANES):
                                            off = seg * _GROUP + half * _LANES
                                            packed = T.simd.vld(latent_a[r, off], dist="UNPK4_B8")
                                            value = T.simd.vmul(
                                                T.simd.vcvt(packed, "float32", part=0),
                                                scale_v,
                                                full32,
                                            )
                                            T.simd.vsts(
                                                keys_a[r * _EMBED + off],
                                                T.simd.vcvt(value, "bfloat16", part=0, sat=False),
                                                full16,
                                                dist="PK_B32",
                                            )
                                    rv = T.simd.vld(tail_a[r, _TAIL_ROPE_AT])
                                    T.simd.vsts(
                                        keys_a[r * _EMBED + _LATENT],
                                        T.reinterpret(rv, "bfloat16x128"),
                                        rope16,
                                        dist="NORM_B16",
                                        extent=_TAIL,
                                    )

                else:
                    if first < rows:
                        count = T.min(tile_rows, rows - first)
                        with T.SimdVF():
                            full32 = T.simd.pset(32)
                            full16 = T.simd.pset(16)
                            rope16 = T.simd.pset(16, "PAT_VL64")
                            zero = T.simd.vcvt(
                                T.simd.vdup(T.float32(0.0), "float32"),
                                "bfloat16",
                                part=0,
                                sat=False,
                            )
                            for r in T.serial(tile_rows):
                                if slots_b[r] < 0:
                                    for i in T.serial(_EMBED // _LANES):
                                        T.simd.vsts(
                                            keys_b[r * _EMBED + i * _LANES],
                                            zero,
                                            full16,
                                            dist="PK_B32",
                                        )
                                else:
                                    for seg in T.serial(_LATENT // _GROUP):
                                        scale_v = T.simd.vld(tail_b[r, _TAIL_SCALE_AT + seg], dist="BRC_B32")
                                        for half in T.serial(_GROUP // _LANES):
                                            off = seg * _GROUP + half * _LANES
                                            packed = T.simd.vld(latent_b[r, off], dist="UNPK4_B8")
                                            value = T.simd.vmul(
                                                T.simd.vcvt(packed, "float32", part=0),
                                                scale_v,
                                                full32,
                                            )
                                            T.simd.vsts(
                                                keys_b[r * _EMBED + off],
                                                T.simd.vcvt(value, "bfloat16", part=0, sat=False),
                                                full16,
                                                dist="PK_B32",
                                            )
                                    rv = T.simd.vld(tail_b[r, _TAIL_ROPE_AT])
                                    T.simd.vsts(
                                        keys_b[r * _EMBED + _LATENT],
                                        T.reinterpret(rv, "bfloat16x128"),
                                        rope16,
                                        dist="NORM_B16",
                                        extent=_TAIL,
                                    )

                # The vector pass must be visible to the MTE3 store before it reads
                # keys_a/keys_b; this also joins the prefetch copies.
                T.ascend_pipe_barrier("PIPE_ALL")
                if first < rows:
                    count = T.min(tile_rows, rows - first)
                    if even == 0:
                        T.copy(
                            keys_a[: count * _EMBED],
                            Keys[first * _EMBED : (first + count) * _EMBED],
                            l2_cache_ctrl=keys_l2_ctrl,
                        )
                    else:
                        T.copy(
                            keys_b[: count * _EMBED],
                            Keys[first * _EMBED : (first + count) * _EMBED],
                            l2_cache_ctrl=keys_l2_ctrl,
                        )
            # The next step's slot PIPE_ALL joins this store; only the epilogue syncs.
            T.ascend_pipe_barrier("PIPE_ALL")

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            # The slot pass, the per-row vector pass and the stores depend on program
            # order; the scheduler is off and the compiler's own syncs stay on.
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


def gather_keys(
    indices: torch.Tensor,
    block_table: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    blocks: int = _BLOCKS,
) -> torch.Tensor:
    """Dequantize every index list entry into a dense ``(rows, 576)`` bfloat16 key row.

    A slot is dead when its position is ``-1`` or at or past its request's
    ``cache_seqlens``; both dequantize to zero, so the score stage never sees a row
    the routing did not ask for.
    """
    batch, seq_len, topk = indices.shape
    pages, page_size, _ = kv_cache.shape
    rows = batch * seq_len * topk
    tile_rows = _tile_rows()
    blocks = max(1, min(blocks, -(-rows // tile_rows)))
    run = _gather(batch, seq_len, topk, pages, page_size, block_table.shape[1], blocks, tile_rows)
    keys = torch.empty((rows, _EMBED), dtype=torch.bfloat16, device=kv_cache.device)
    # The page axes flatten to one cache-row axis; each dtype view keeps the row's bytes.
    run(
        indices,
        block_table,
        cache_seqlens,
        kv_cache.view(torch.float8_e4m3fn).view(-1, _ROW),
        kv_cache.view(torch.float32).view(-1, _F32_PER_ROW),
        kv_cache.view(torch.bfloat16).view(-1, _BF16_PER_ROW),
        keys.view(-1),
    )
    return keys


@functools.lru_cache(maxsize=64)
def _softmax(tasks: int, heads: int, topk: int, batch: int, scale: float, blocks: int) -> object:
    """Masked softmax, continuous 2-row groups with per-task Index/Lens caching.

    Each block owns a contiguous slice of the 2-row groups (73-74 for 32k), so it
    crosses only 1-2 tasks.  Index[task] and Lens[task] are loaded only when the
    task changes; the old per-head Index copy is removed.  The 3-VF + PIPE_ALL
    structure and the 64-lane accumulation order are unchanged.
    """
    chunks = -(-topk // _LANES)
    seq_len = tasks // batch
    padded = chunks * _LANES
    rows_total = tasks * heads
    rows = _SMAX_ROWS if (heads % _SMAX_ROWS == 0 and rows_total >= _SMAX_ROWS) else 2
    groups = -(-rows_total // rows)
    per = groups // blocks
    rem = groups % blocks
    slots = 8

    @T.macro
    def compute(row_buf, p_buf, first, index_ub, lens_ub, fold_max, fold_sum, fold_lse, inverse_sum, Lse, P):
        with T.SimdVF():
            full = T.simd.pset(32)
            one = T.simd.pset(32, "PAT_VL1")
            neg = T.simd.vdup(T.float32(_NEGATIVE_LARGE), "float32")
            for r in T.serial(rows):
                acc = T.simd.alloc_local(1, "float32")
                idx0 = T.simd.vld(index_ub[0])
                valid = T.simd.pand(
                    T.simd.vcmps(idx0, T.int32(0), full, op="ge"),
                    T.simd.vcmps(idx0, lens_ub[0], full, op="lt"),
                    full,
                )
                scaled = T.simd.vmuls(T.simd.vld(row_buf[r, 0]), T.float32(scale), full)
                acc[0] = T.simd.vsel(scaled, neg, valid)
                T.simd.vsts(row_buf[r, 0], acc[0], full)
                for i in T.serial(1, chunks):
                    idx0 = T.simd.vld(index_ub[i * _LANES])
                    valid = T.simd.pand(
                        T.simd.vcmps(idx0, T.int32(0), full, op="ge"),
                        T.simd.vcmps(idx0, lens_ub[0], full, op="lt"),
                        full,
                    )
                    scaled = T.simd.vmuls(T.simd.vld(row_buf[r, i * _LANES]), T.float32(scale), full)
                    sel = T.simd.vsel(scaled, neg, valid)
                    T.simd.vsts(row_buf[r, i * _LANES], sel, full)
                    acc[0] = T.simd.vmax(acc[0], sel, full)
                T.simd.vsts(
                    fold_max[r, 0],
                    T.simd.vcmax(acc[0], full),
                    one,
                    dist="ONEPT_B32",
                )
        T.ascend_pipe_barrier("PIPE_V")
        with T.SimdVF():
            full = T.simd.pset(32)
            one = T.simd.pset(32, "PAT_VL1")
            for r in T.serial(rows):
                mx = T.simd.vld(fold_max[r, 0], dist="BRC_B32")
                acc = T.simd.alloc_local(1, "float32")
                ev = T.simd.vexp(
                    T.simd.vsub(T.simd.vld(row_buf[r, 0]), mx, full),
                    full,
                    precision="ftz_false",
                )
                T.simd.vsts(row_buf[r, 0], ev, full)
                acc[0] = ev
                for i in T.serial(1, chunks):
                    ev = T.simd.vexp(
                        T.simd.vsub(T.simd.vld(row_buf[r, i * _LANES]), mx, full),
                        full,
                        precision="ftz_false",
                    )
                    T.simd.vsts(row_buf[r, i * _LANES], ev, full)
                    acc[0] = T.simd.vadd(acc[0], ev, full)
                red = T.simd.vcadd(acc[0], full)
                T.simd.vsts(fold_sum[r, 0], red, one, dist="ONEPT_B32")
                lg = T.simd.vln(T.simd.vdupv(red, full), full)
                T.simd.vsts(fold_lse[r, 0], T.simd.vadd(mx, lg, full), one, dist="ONEPT_B32")
        # The reciprocal and the dead-row mask run on the vector pipe: `vdiv` with
        # precision="exact" is the correctly-rounded fp32 quotient, i.e. the same value
        # the scalar `1.0 / sum` produced, so `p` stays bit-identical.  No V<->S round
        # trip, and therefore no PIPE_ALL, before pass 4.
        with T.SimdVF():
            full = T.simd.pset(32)
            one_pt = T.simd.pset(32, "PAT_VL1")
            zero = T.simd.vdup(T.float32(0.0), "float32")
            onef = T.simd.vdup(T.float32(1.0), "float32")
            for r in T.serial(rows):
                s = T.simd.vld(fold_sum[r, 0], dist="BRC_B32")
                mx = T.simd.vld(fold_max[r, 0], dist="BRC_B32")
                alive = T.simd.pand(
                    T.simd.vcmps(s, T.float32(0.0), full, op="gt"),
                    T.simd.vcmps(mx, T.float32(_NEGATIVE_LARGE * 0.5), full, op="ge"),
                    full,
                )
                inv = T.simd.vdiv(onef, s, full, precision="exact")
                T.simd.vsts(inverse_sum[r, 0], T.simd.vsel(inv, zero, alive),
                            one_pt, dist="ONEPT_B32")
                # keep the "sum == 0 exactly on a dead row" contract the Lse write reads
                T.simd.vsts(fold_sum[r, 0], T.simd.vsel(s, zero, alive),
                            one_pt, dist="ONEPT_B32")
        T.ascend_wait_flag("MTE3_V", 0)
        with T.SimdVF():
            full = T.simd.pset(32)
            half = T.simd.pset(16)
            for r in T.serial(rows):
                inv = T.simd.vld(inverse_sum[r, 0], dist="BRC_B32")
                for i in T.serial(chunks):
                    scaled = T.simd.vmul(T.simd.vld(row_buf[r, i * _LANES]), inv, full)
                    T.simd.vsts(
                        p_buf[r, i * _LANES],
                        T.simd.vcvt(scaled, "bfloat16", part=0, sat=False),
                        half,
                        dist="PK_B32",
                    )
        # The compiler does not infer these two across the scalar loop, so make them
        # explicit: V has finished writing fold_sum/fold_lse (read by the scalar Lse
        # store) and p_buf (read by the MTE3 copy).  One set and one wait per step.
        T.ascend_set_flag("V_S", 0)
        T.ascend_set_flag("V_MTE3", 0)
        T.ascend_wait_flag("V_S", 0)
        T.ascend_wait_flag("V_MTE3", 0)
        for r in T.serial(rows):
            if first + r < rows_total:
                g = first + r
                Lse[g // heads, g % heads] = T.if_then_else(
                    fold_sum[r, 0] > T.float32(0.0),
                    fold_lse[r, 0],
                    T.float32(_NEGATIVE_LARGE),
                )
                if g % heads < heads:
                    T.copy(p_buf[r, 0:topk], P[g // heads, g % heads, :],
                           l2_cache_ctrl="NORMAL_FV")
        T.ascend_set_flag("MTE3_V", 0)

    @T.prim_func
    def main(
        Scores: T.Tensor((tasks, heads, topk), "float32"),
        Index: T.Tensor((tasks, topk), "int32"),
        Lens: T.Tensor((batch,), "int32"),
        P: T.Tensor((tasks, heads, topk), "bfloat16"),
        Lse: T.Tensor((tasks, heads), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            row_a = T.alloc_shared((rows, padded), "float32")
            row_b = T.alloc_shared((rows, padded), "float32")
            p_a = T.alloc_shared((rows, padded), "bfloat16")
            p_b = T.alloc_shared((rows, padded), "bfloat16")
            index_ub = T.alloc_shared((padded,), "int32")
            lens_ub = T.alloc_shared((1,), "int32")
            fold_max = T.alloc_shared((rows, slots), "float32")
            fold_sum = T.alloc_shared((rows, slots), "float32")
            fold_lse = T.alloc_shared((rows, slots), "float32")
            inverse_sum = T.alloc_shared((rows, slots), "float32")
            cached_task = T.alloc_var("int32", init=-1)
            g_start = bx * per + T.min(bx, rem)
            n_groups = per + T.if_then_else(bx < rem, 1, 0)
            if n_groups > 0:
                first = g_start * rows
                # Prologue: group 0 in parity A, plus the task's Index/Lens.
                task0 = first // heads
                T.copy(Index[task0, 0:topk], index_ub[0:topk])
                for j in T.serial(topk, padded):
                    index_ub[j] = -1
                lens_ub[0] = Lens[task0 // seq_len]
                cached_task = task0
                for r in T.serial(rows):
                    if first + r < rows_total:
                        g = first + r
                        T.copy(Scores[g // heads, g % heads, :], row_a[r, 0:topk])
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_set_flag("MTE3_V", 0)
            for step in T.serial(n_groups):
                first = (g_start + step) * rows
                even = step % 2
                # Prefetch the next group's Scores into the other parity.
                if step + 1 < n_groups:
                    nfirst = (g_start + step + 1) * rows
                    if even == 0:
                        for r in T.serial(rows):
                            if nfirst + r < rows_total:
                                g = nfirst + r
                                T.copy(Scores[g // heads, g % heads, :], row_b[r, 0:topk])
                    else:
                        for r in T.serial(rows):
                            if nfirst + r < rows_total:
                                g = nfirst + r
                                T.copy(Scores[g // heads, g % heads, :], row_a[r, 0:topk])
                # Reload Index/Lens only when the task changes.
                task = first // heads
                if task != cached_task:
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(Index[task, 0:topk], index_ub[0:topk])
                    for j in T.serial(topk, padded):
                        index_ub[j] = -1
                    lens_ub[0] = Lens[task // seq_len]
                    cached_task = task
                    T.ascend_pipe_barrier("PIPE_ALL")
                if step + 1 < n_groups:
                    T.ascend_set_flag("MTE2_V", 1 - even)
                T.ascend_wait_flag("MTE2_V", even)
                if even == 0:
                    if first < rows_total:
                        compute(row_a, p_a, first, index_ub, lens_ub, fold_max, fold_sum, fold_lse, inverse_sum, Lse, P)
                else:
                    if first < rows_total:
                        compute(row_b, p_b, first, index_ub, lens_ub, fold_max, fold_sum, fold_lse, inverse_sum, Lse, P)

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


def softmax_rows(
    score: torch.Tensor,
    indices: torch.Tensor,
    cache_seqlens: torch.Tensor,
    scale: float,
    *,
    blocks: int = _BLOCKS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked softmax over the key axis: ``(probabilities, log-sum-exp)``.

    A slot whose position is ``-1`` or at or past its request's ``cache_seqlens`` is
    dead and takes no weight, the same rule the scalar path applies.
    """
    tasks, heads, topk = score.shape
    batch = cache_seqlens.shape[0]
    if tasks % batch:
        raise ValueError("the task axis must be batch * seq_len")
    run = _softmax(tasks, heads, topk, batch, float(scale), max(1, min(blocks, tasks * heads)))
    p = torch.empty((tasks, heads, topk), dtype=torch.bfloat16, device=score.device)
    lse = torch.empty((tasks, heads), dtype=torch.float32, device=score.device)
    run(score, indices, cache_seqlens, p, lse)
    return p, lse


# Cube geometry for the value stage: the output tile is (heads, value columns) and the
# reduction runs over the key axis.
_PV_VALUE_TILE = 128
_PV_K_TILE = 128


def _value_plan(heads: int, topk: int):
    """Cube tile geometry for the value GEMM, or ``None`` when one does not fit."""
    head_tile = _head_tile(heads)
    stages = 2
    if 2 * (head_tile + _PV_VALUE_TILE) * _PV_K_TILE * stages > _L1_BUDGET:
        return None
    if 4 * max(head_tile, _PV_VALUE_TILE) * _PV_K_TILE > _L0_BUDGET:
        return None
    if 4 * head_tile * _PV_VALUE_TILE > _L0C_BUDGET:
        return None
    return head_tile, _PV_VALUE_TILE, _PV_K_TILE, stages


@functools.lru_cache(maxsize=64)
def _value(tasks: int, heads: int, topk: int, dtype: str, plan: tuple, blocks: int, width: int = _EMBED) -> object:
    """Compile the value GEMM: ``out[h, :] = p[h, :] @ keys[:, :512]`` per pair."""
    head_tile, value_tile, k_tile, stages = plan
    h_tiles = -(-heads // head_tile)
    v_tiles = -(-_LATENT // value_tile)
    k_tiles = -(-topk // k_tile)
    total = tasks * h_tiles * v_tiles

    @T.prim_func
    def main(
        P: T.Tensor((tasks, heads, topk), dtype),
        Keys: T.Tensor((tasks, topk, width), dtype),
        Out: T.Tensor((tasks, heads, _LATENT), dtype),
    ):
        with T.Kernel(blocks) as bx:
            p_l1 = T.alloc_l1((head_tile, k_tile), dtype)
            v_l1 = T.alloc_l1((value_tile, k_tile), dtype)
            p_l0 = T.alloc_l0a((head_tile, k_tile), dtype)
            v_l0 = T.alloc_l0b((value_tile, k_tile), dtype)
            acc = T.alloc_l0c((head_tile, value_tile), "float32")
            T.annotate_buffer_versions({p_l1: stages, v_l1: stages, p_l0: 2, v_l0: 2})
            tile = T.alloc_var("int32", init=bx)
            while tile < total:
                task = tile // (h_tiles * v_tiles)
                h_tile = tile % (h_tiles * v_tiles) // v_tiles
                v_tile = tile % v_tiles
                h0 = h_tile * head_tile
                v0 = v_tile * value_tile
                bh = T.min(head_tile, heads - h0)
                bv = T.min(value_tile, _LATENT - v0)
                for ko in T.Pipelined(k_tiles, num_stages=stages):
                    k0 = ko * k_tile
                    bk = T.min(k_tile, topk - k0)
                    T.copy(P[task, h0 : h0 + bh, k0 : k0 + bk], p_l1[0:bh, 0:bk])
                    # The value is the dequantized latent, the key row's first 512 columns;
                    # it is staged through L1 transposed, the layout the cube reads.
                    T.copy(
                        Keys[task, k0 : k0 + bk, v0 : v0 + bv],
                        v_l1[0:bv, 0:bk],
                        transpose=True,
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
                    T.copy(p_l1[0:bh, 0:bk], p_l0[0:bh, 0:bk])
                    T.copy(v_l1[0:bv, 0:bk], v_l0[0:bv, 0:bk])
                    T.gemm(
                        p_l0[0:bh, 0:bk],
                        v_l0[0:bv, 0:bk],
                        acc[0:bh, 0:bv],
                        transpose_B=True,
                        clear_accum=ko == 0,
                    )
                T.copy(acc[0:bh, 0:bv], Out[task, h0 : h0 + bh, v0 : v0 + bv])
                tile = tile + blocks

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


def value_rows(probabilities: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """``out[t, h, :] = p[t, h, :] @ keys[t, :, :512]`` in the operand dtype."""
    tasks, heads, topk = probabilities.shape
    width = keys.shape[2] if keys.ndim == 3 else -1
    if tuple(keys.shape) != (tasks, topk, width) or width not in (_EMBED, _LATENT):
        raise ValueError(f"the value stage takes keys/values of width {_EMBED} or {_LATENT}")
    plan = _value_plan(heads, topk)
    if plan is None:
        raise ValueError("no Cube tile fits this head and value extent")
    tiles = tasks * -(-heads // plan[0]) * -(-_LATENT // plan[1])
    run = _value(tasks, heads, topk, "bfloat16", plan, max(1, min(_CUBE_BLOCKS, tiles)), width)
    out = torch.empty((tasks, heads, _LATENT), dtype=torch.bfloat16, device=keys.device)
    run(probabilities, keys, out)
    return out


# ---------------------------------------------------------------------------
# s0 + s1 CV fusion: dequantize a 128-row key tile and score it against every
# head in one T.MixedKernel, with an 8.25 MiB L2 ping-pong workspace.
# ---------------------------------------------------------------------------
_S01_KTILE = 128
_S01_NROW = 64
_S01_BLOCKS = 28


# ---------------------------------------------------------------------------
# P1-1: 32-row sub-blocks.  Each sid still owns 64 rows of the 128-row AIC tile,
# but as two static halves with their own slots/latent/tail/keys buffers, so the
# V->MTE3 store of the first half can overlap the second half's dequant.
# The block table is staged in UB once per request and Index once per 64 rows.
# ---------------------------------------------------------------------------
_S01_SUB = 32


@T.macro
def _s01_resolve_load(CacheFlat, index_ub, table_ub, lens_ub, slots, raw,
                      base, page_size, cache_rows, cache_l2):
    limit = lens_ub[0]
    edge = cache_rows - 1
    for r0 in T.serial(0, _S01_SUB, 4):
        position = index_ub[base + r0 + 0]
        slots[r0 + 0] = -1
        if position >= 0 and position < limit:
            if page_size == 64:
                s = (table_ub[position >> 6] << 6) + (position & 63)
            else:
                s = table_ub[position // page_size] * page_size + position % page_size
            slots[r0 + 0] = s
            if s < edge:
                T.copy(CacheFlat[s * _ROW:s * _ROW + 672], raw[r0 + 0, 0:672], l2_cache_ctrl=cache_l2)
            else:
                T.copy(CacheFlat[s * _ROW:s * _ROW + _ROW], raw[r0 + 0, 0:_ROW], l2_cache_ctrl=cache_l2)
        position = index_ub[base + r0 + 1]
        slots[r0 + 1] = -1
        if position >= 0 and position < limit:
            if page_size == 64:
                s = (table_ub[position >> 6] << 6) + (position & 63)
            else:
                s = table_ub[position // page_size] * page_size + position % page_size
            slots[r0 + 1] = s
            if s < edge:
                T.copy(CacheFlat[s * _ROW:s * _ROW + 672], raw[r0 + 1, 0:672], l2_cache_ctrl=cache_l2)
            else:
                T.copy(CacheFlat[s * _ROW:s * _ROW + _ROW], raw[r0 + 1, 0:_ROW], l2_cache_ctrl=cache_l2)
        position = index_ub[base + r0 + 2]
        slots[r0 + 2] = -1
        if position >= 0 and position < limit:
            if page_size == 64:
                s = (table_ub[position >> 6] << 6) + (position & 63)
            else:
                s = table_ub[position // page_size] * page_size + position % page_size
            slots[r0 + 2] = s
            if s < edge:
                T.copy(CacheFlat[s * _ROW:s * _ROW + 672], raw[r0 + 2, 0:672], l2_cache_ctrl=cache_l2)
            else:
                T.copy(CacheFlat[s * _ROW:s * _ROW + _ROW], raw[r0 + 2, 0:_ROW], l2_cache_ctrl=cache_l2)
        position = index_ub[base + r0 + 3]
        slots[r0 + 3] = -1
        if position >= 0 and position < limit:
            if page_size == 64:
                s = (table_ub[position >> 6] << 6) + (position & 63)
            else:
                s = table_ub[position // page_size] * page_size + position % page_size
            slots[r0 + 3] = s
            if s < edge:
                T.copy(CacheFlat[s * _ROW:s * _ROW + 672], raw[r0 + 3, 0:672], l2_cache_ctrl=cache_l2)
            else:
                T.copy(CacheFlat[s * _ROW:s * _ROW + _ROW], raw[r0 + 3, 0:_ROW], l2_cache_ctrl=cache_l2)


@T.macro
def _s01_extract(slots, raw_u64, scale_u64, keys_u64):
    with T.SimtVF(threads=128):
        for idx in T.Parallel(_S01_SUB * 2):
            r = idx >> 1
            j = idx & 1
            scale_u64[r, j] = raw_u64[r, 64 + j]
        for idx in T.Parallel(_S01_SUB * 16):
            r = idx // 16
            j = idx % 16
            keys_u64[r, 128 + j] = raw_u64[r, 66 + j]


@T.macro
def _s01_dequant(slots, raw, scale_ub, keys_ub):
    with T.SimdVF():
        full32 = T.simd.pset(32)
        full16 = T.simd.pset(16)
        zero = T.simd.vcvt(
            T.simd.vdup(T.float32(0.0), "float32"), "bfloat16", part=0, sat=False
        )
        for r in T.serial(_S01_SUB):
            if slots[r] < 0:
                for i in T.serial(_EMBED // _LANES):
                    T.simd.vsts(keys_ub[r, i * _LANES], zero, full16, dist="PK_B32")
            else:
                for seg in T.serial(_LATENT // _GROUP):
                    scale_v = T.simd.vld(scale_ub[r, seg], dist="BRC_B32")
                    for half in T.serial(_GROUP // _LANES):
                        off = seg * _GROUP + half * _LANES
                        packed = T.simd.vld(raw[r, off], dist="UNPK4_B8")
                        value = T.simd.vmul(
                            T.simd.vcvt(packed, "float32", part=0), scale_v, full32
                        )
                        T.simd.vsts(
                            keys_ub[r, off],
                            T.simd.vcvt(value, "bfloat16", part=0, sat=False),
                            full16,
                            dist="PK_B32",
                        )



def s01_mix(
    indices: torch.Tensor,
    block_table: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    queries: torch.Tensor,
    *,
    out_l2: int | None = None,
):
    """Fused s0+s1: return ``(scores[tasks, heads, topk], values[tasks, topk, 512])``."""
    batch, seq_len, topk = indices.shape
    tasks = batch * seq_len
    heads = queries.shape[1]
    pages, page_size, _ = kv_cache.shape
    if heads > 128 or topk % _S01_KTILE:
        raise ValueError("s01_mix requires heads <= 128 and topk % 128 == 0")
    k_tiles = topk // _S01_KTILE
    total_tiles = tasks * k_tiles
    blocks = max(1, min(_S01_BLOCKS, total_tiles))
    steps = -(-total_tiles // blocks)
    tasks_padded = -(-(blocks * steps) // k_tiles)
    logical_vals = tasks * topk * _LATENT * 2
    cache_bytes = pages * page_size * _ROW
    reverse_l2 = logical_vals <= 96 * 1024 * 1024 and cache_bytes <= 64 * 1024 * 1024
    if out_l2 is None:
        vals_bytes = tasks_padded * topk * _LATENT * 2
        joint = (vals_bytes
                 + tasks_padded * heads * topk * 4
                 + tasks_padded * heads * topk * 2
                 + blocks * 2 * _S01_KTILE * _EMBED * 2)
        out_l2 = 0 if joint <= _L2_JOINT_THRESH or vals_bytes >= _L2_JOINT_THRESH else 4
    cache_l2 = _cache_l2_ctrl(pages, page_size)
    if reverse_l2:
        cache_l2 = 4
        out_l2 = 0
    run = _s01_kernel(
        batch, seq_len, heads, topk, pages, page_size, block_table.shape[1],
        blocks, steps, k_tiles, tasks_padded, out_l2, _S01_SUB, cache_l2,
    )
    scores = torch.empty((tasks_padded, heads, topk), dtype=torch.float32, device=queries.device)
    values = torch.empty((tasks_padded, topk, _LATENT), dtype=torch.bfloat16, device=queries.device)
    ws = torch.empty((blocks, 2, _S01_KTILE, _EMBED), dtype=torch.bfloat16, device=queries.device)
    run(
        indices,
        block_table,
        cache_seqlens,
        kv_cache.view(torch.float8_e4m3fn).view(-1),
        kv_cache.view(torch.float32).view(-1, _F32_PER_ROW),
        kv_cache.view(torch.bfloat16).view(-1, _BF16_PER_ROW),
        queries,
        scores,
        values,
        ws,
    )
    return scores[:tasks], values[:tasks]
@functools.lru_cache(maxsize=64)
def _s23_kernel_stream(batch, seq_len, heads, topk, blocks, steps, tasks_padded, scale, score_l2, vals_l2):
    heads_sub = heads
    groups = (heads_sub // 2) // 8
    tasks = batch * seq_len
    ht = _head_tile(heads)
    bh = ht if ht <= heads else heads
    k_chunks = topk // _S01_KTILE
    NEG_INF = T.float32(-float("inf"))

    @T.prim_func
    def main(
        Index: T.Tensor((batch, seq_len, topk), "int32"),
        Lens: T.Tensor((batch,), "int32"),
        Scores: T.Tensor((tasks_padded, heads, topk), "float32"),
        Vals: T.Tensor((tasks_padded, topk, _LATENT), "bfloat16"),
        OutO: T.Tensor((tasks_padded, heads, _LATENT), "bfloat16"),
        LseOut: T.Tensor((tasks_padded, heads), "float32"),
        WS_P0: T.Tensor((blocks, ht, topk), "bfloat16"),
        WS_P1: T.Tensor((blocks, ht, topk), "bfloat16"),
        WS_P2: T.Tensor((blocks, ht, topk), "bfloat16"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            index_ub = T.alloc_shared((topk,), "int32")
            lens_ub = T.alloc_shared((1,), "int32")
            srow = T.alloc_shared((8, topk), "float32")
            prow = T.alloc_shared((8, topk), "bfloat16")
            fold = T.alloc_shared((8, 8), "float32")
            p_l1 = T.alloc_l1((ht, 128), "bfloat16")
            v_l1_0 = T.alloc_l1((128, 128), "bfloat16")
            v_l1_1 = T.alloc_l1((128, 128), "bfloat16")
            v_l1_2 = T.alloc_l1((128, 128), "bfloat16")
            v_l1_3 = T.alloc_l1((128, 128), "bfloat16")
            p_l0 = T.alloc_l0a((ht, 128), "bfloat16")
            v_l0_a = T.alloc_l0b((128, 128), "bfloat16")
            v_l0_b = T.alloc_l0b((128, 128), "bfloat16")
            acc2_0 = T.alloc_l0c((ht, 128), "float32")
            acc2_1 = T.alloc_l0c((ht, 128), "float32")
            acc2_2 = T.alloc_l0c((ht, 128), "float32")
            acc2_3 = T.alloc_l0c((ht, 128), "float32")
            T.annotate_buffer_versions({
                srow: 2, prow: 1, p_l1: 2, p_l0: 2,
                v_l1_0: 2, v_l1_1: 2, v_l1_2: 2, v_l1_3: 2,
            })
            for step in T.Pipelined(steps, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0):
                    tile = bx * steps + step
                    if tile < tasks:
                        task = tile
                        rt = T.min(task, tasks - 1)
                        h0 = sid * (heads // 2)
                        T.copy(Index[rt // seq_len, rt % seq_len, 0:topk], index_ub[0:topk])
                        lens_ub[0] = Lens[rt // seq_len]
                        for g in T.Pipelined(groups, num_stages=2, annotations={"enable_offset": True}):
                            for r in T.serial(8):
                                T.copy(Scores[rt, h0 + g * 8 + r, 0:topk], srow[r, 0:topk],
                                       l2_cache_ctrl=score_l2)
                            # Pass 1: scale + index mask + true row max
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                one_pt = T.simd.pset(32, "PAT_VL1")
                                for r in T.serial(8):
                                    acc0 = T.simd.alloc_local(1, "float32")
                                    neg = T.simd.vdup(T.float32(_NEGATIVE_LARGE), "float32")
                                    acc0[0] = neg
                                    for k in T.serial(k_chunks):
                                        for j in T.serial(2):
                                            off = (k * 2 + j) * 64
                                            idx0 = T.simd.vld(index_ub[off])
                                            valid = T.simd.pand(
                                                T.simd.vcmps(idx0, T.int32(0), full, op="ge"),
                                                T.simd.vcmps(idx0, lens_ub[0], full, op="lt"), full)
                                            sel = T.simd.vsel(
                                                T.simd.vmuls(T.simd.vld(srow[r, off]),
                                                             T.float32(scale), full),
                                                neg, valid)
                                            T.simd.vsts(srow[r, off], sel, full)
                                            acc0[0] = T.simd.vmax(acc0[0], sel, full)
                                    T.simd.vsts(fold[r, 0], T.simd.vcmax(acc0[0], full), one_pt,
                                                dist="ONEPT_B32")
                            # Pass 2: fused vexpdif + sum + hardware reciprocal + lse
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                one_pt = T.simd.pset(32, "PAT_VL1")
                                onef = T.simd.vdup(T.float32(1.0), "float32")
                                for r in T.serial(8):
                                    mx = T.simd.vld(fold[r, 0], dist="BRC_B32")
                                    acc1 = T.simd.alloc_local(1, "float32")
                                    acc1[0] = T.simd.vdup(T.float32(0.0), "float32")
                                    for k in T.serial(k_chunks):
                                        for j in T.serial(2):
                                            off = (k * 2 + j) * 64
                                            ev = T.simd.vexpdif(T.simd.vld(srow[r, off]), mx, full)
                                            T.simd.vsts(srow[r, off], ev, full)
                                            acc1[0] = T.simd.vadd(acc1[0], ev, full)
                                    sm = T.simd.vcadd(acc1[0], full)
                                    T.simd.vsts(fold[r, 1], sm, one_pt, dist="ONEPT_B32")
                                    sm_b = T.simd.vdupv(sm, full, "POS_LOWEST", "MODE_ZEROING")
                                    inv = T.simd.vdiv(onef, sm_b, full, precision="ftz_true")
                                    T.simd.vsts(fold[r, 3], inv, one_pt, dist="ONEPT_B32")
                                    T.simd.vsts(fold[r, 2], T.simd.vadd(mx, T.simd.vln(sm_b, full), full),
                                                one_pt, dist="ONEPT_B32")
                            # Pass 3: normalize e * inv_sum -> bf16
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                half = T.simd.pset(16)
                                for r in T.serial(8):
                                    inv = T.simd.vld(fold[r, 3], dist="BRC_B32")
                                    for k in T.serial(k_chunks):
                                        for j in T.serial(2):
                                            off = (k * 2 + j) * 64
                                            T.simd.vsts(prow[r, off],
                                                        T.simd.vcvt(T.simd.vmul(
                                                            T.simd.vld(srow[r, off]), inv, full),
                                                            "bfloat16", part=0, sat=False),
                                                        half, dist="PK_B32")
                            for r in T.serial(8):
                                if step % 3 == 0:
                                    T.copy(prow[r, 0:topk], WS_P0[bx, h0 + g * 8 + r, 0:topk],
                                           l2_cache_ctrl="NORMAL_FV")
                                if step % 3 == 1:
                                    T.copy(prow[r, 0:topk], WS_P1[bx, h0 + g * 8 + r, 0:topk],
                                           l2_cache_ctrl="NORMAL_FV")
                                if step % 3 == 2:
                                    T.copy(prow[r, 0:topk], WS_P2[bx, h0 + g * 8 + r, 0:topk],
                                           l2_cache_ctrl="NORMAL_FV")
                                LseOut[rt, h0 + g * 8 + r] = T.if_then_else(
                                    fold[r, 0] > T.float32(-1.0e30), fold[r, 2], NEG_INF)
                        for ko in T.Pipelined(k_chunks, num_stages=2):
                            if step % 3 == 0:
                                T.copy(WS_P0[bx, 0:bh, ko * 128:(ko + 1) * 128], p_l1[0:bh, 0:128])
                            if step % 3 == 1:
                                T.copy(WS_P1[bx, 0:bh, ko * 128:(ko + 1) * 128], p_l1[0:bh, 0:128])
                            if step % 3 == 2:
                                T.copy(WS_P2[bx, 0:bh, ko * 128:(ko + 1) * 128], p_l1[0:bh, 0:128])
                            T.copy(p_l1[0:bh, 0:128], p_l0)
                            T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 0:128],
                                   v_l1_0, transpose=True, l2_cache_ctrl=vals_l2)
                            T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 128:256],
                                   v_l1_1, transpose=True, l2_cache_ctrl=vals_l2)
                            T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 256:384],
                                   v_l1_2, transpose=True, l2_cache_ctrl=vals_l2)
                            T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 384:512],
                                   v_l1_3, transpose=True, l2_cache_ctrl=vals_l2)
                            T.copy(v_l1_0, v_l0_a)
                            T.gemm(p_l0, v_l0_a, acc2_0, transpose_B=True, clear_accum=ko == 0)
                            T.copy(v_l1_1, v_l0_b)
                            T.gemm(p_l0, v_l0_b, acc2_1, transpose_B=True, clear_accum=ko == 0)
                            T.copy(v_l1_2, v_l0_a)
                            T.gemm(p_l0, v_l0_a, acc2_2, transpose_B=True, clear_accum=ko == 0)
                            T.copy(v_l1_3, v_l0_b)
                            T.gemm(p_l0, v_l0_b, acc2_3, transpose_B=True, clear_accum=ko == 0)
                        T.copy(acc2_0, OutO[rt, 0:bh, 0:128])
                        T.copy(acc2_1, OutO[rt, 0:bh, 128:256])
                        T.copy(acc2_2, OutO[rt, 0:bh, 256:384])
                        T.copy(acc2_3, OutO[rt, 0:bh, 384:512])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


@functools.lru_cache(maxsize=64)
def _s23_kernel_cached(batch, seq_len, heads, topk, blocks, steps, tasks_padded, scale, score_l2, vals_l2):
    heads_sub = heads
    groups = (heads_sub // 2) // 8
    tasks = batch * seq_len
    ht = _head_tile(heads)
    bh = ht if ht <= heads else heads
    k_chunks = topk // _S01_KTILE

    @T.prim_func
    def main(
        Index: T.Tensor((batch, seq_len, topk), "int32"),
        Lens: T.Tensor((batch,), "int32"),
        Scores: T.Tensor((tasks_padded, heads, topk), "float32"),
        Vals: T.Tensor((tasks_padded, topk, _LATENT), "bfloat16"),
        OutO: T.Tensor((tasks_padded, heads, _LATENT), "bfloat16"),
        LseOut: T.Tensor((tasks_padded, heads), "float32"),
        WS_P0: T.Tensor((blocks, ht, topk), "bfloat16"),
        WS_P1: T.Tensor((blocks, ht, topk), "bfloat16"),
        WS_P2: T.Tensor((blocks, ht, topk), "bfloat16"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            index_ub = T.alloc_shared((topk,), "int32")
            lens_ub = T.alloc_shared((1,), "int32")
            srow = T.alloc_shared((8, topk), "float32")
            prow = T.alloc_shared((8, topk), "bfloat16")
            fold = T.alloc_shared((8, 8), "float32")
            p_l1 = T.alloc_l1((ht, 128), "bfloat16")
            v_l1_0 = T.alloc_l1((128, 128), "bfloat16")
            v_l1_1 = T.alloc_l1((128, 128), "bfloat16")
            v_l1_2 = T.alloc_l1((128, 128), "bfloat16")
            v_l1_3 = T.alloc_l1((128, 128), "bfloat16")
            p_l0 = T.alloc_l0a((ht, 128), "bfloat16")
            v_l0_a = T.alloc_l0b((128, 128), "bfloat16")
            v_l0_b = T.alloc_l0b((128, 128), "bfloat16")
            acc2_0 = T.alloc_l0c((ht, 128), "float32")
            acc2_1 = T.alloc_l0c((ht, 128), "float32")
            acc2_2 = T.alloc_l0c((ht, 128), "float32")
            acc2_3 = T.alloc_l0c((ht, 128), "float32")
            T.annotate_buffer_versions({
                srow: 2, prow: 1, p_l1: 2, p_l0: 2,
                v_l1_0: 2, v_l1_1: 2, v_l1_2: 2, v_l1_3: 2,
            })
            for step in T.Pipelined(steps, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0):
                    tile = bx * steps + step
                    if tile < tasks:
                        task = tile
                        rt = T.min(task, tasks - 1)
                        h0 = sid * (heads // 2)
                        T.copy(Index[rt // seq_len, rt % seq_len, 0:topk], index_ub[0:topk])
                        lens_ub[0] = Lens[rt // seq_len]
                        for g in T.Pipelined(groups, num_stages=2, annotations={"enable_offset": True}):
                            for r in T.serial(8):
                                T.copy(Scores[rt, h0 + g * 8 + r, 0:topk], srow[r, 0:topk],
                                       l2_cache_ctrl=score_l2)
                            # Pass 1: scale + index mask + true row max
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                one_pt = T.simd.pset(32, "PAT_VL1")
                                for r in T.serial(8):
                                    acc0 = T.simd.alloc_local(1, "float32")
                                    neg = T.simd.vdup(T.float32(_NEGATIVE_LARGE), "float32")
                                    acc0[0] = neg
                                    for k in T.serial(k_chunks):
                                        for j in T.serial(2):
                                            off = (k * 2 + j) * 64
                                            idx0 = T.simd.vld(index_ub[off])
                                            valid = T.simd.pand(
                                                T.simd.vcmps(idx0, T.int32(0), full, op="ge"),
                                                T.simd.vcmps(idx0, lens_ub[0], full, op="lt"), full)
                                            sel = T.simd.vsel(
                                                T.simd.vmuls(T.simd.vld(srow[r, off]),
                                                             T.float32(scale), full),
                                                neg, valid)
                                            T.simd.vsts(srow[r, off], sel, full)
                                            acc0[0] = T.simd.vmax(acc0[0], sel, full)
                                    T.simd.vsts(fold[r, 0], T.simd.vcmax(acc0[0], full), one_pt,
                                                dist="ONEPT_B32")
                            # Pass 2: fused vexpdif + sum + hardware reciprocal + lse
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                one_pt = T.simd.pset(32, "PAT_VL1")
                                onef = T.simd.vdup(T.float32(1.0), "float32")
                                neg_inf_v = T.simd.vdup(T.float32(-float("inf")), "float32")
                                for r in T.serial(8):
                                    mx = T.simd.vld(fold[r, 0], dist="BRC_B32")
                                    acc1 = T.simd.alloc_local(1, "float32")
                                    acc1[0] = T.simd.vdup(T.float32(0.0), "float32")
                                    for k in T.serial(k_chunks):
                                        for j in T.serial(2):
                                            off = (k * 2 + j) * 64
                                            ev = T.simd.vexpdif(T.simd.vld(srow[r, off]), mx, full)
                                            T.simd.vsts(srow[r, off], ev, full)
                                            acc1[0] = T.simd.vadd(acc1[0], ev, full)
                                    sm = T.simd.vcadd(acc1[0], full)
                                    T.simd.vsts(fold[r, 1], sm, one_pt, dist="ONEPT_B32")
                                    sm_b = T.simd.vdupv(sm, full, "POS_LOWEST", "MODE_ZEROING")
                                    inv = T.simd.vdiv(onef, sm_b, full, precision="ftz_true")
                                    T.simd.vsts(fold[r, 3], inv, one_pt, dist="ONEPT_B32")
                                    lse_v = T.simd.vadd(mx, T.simd.vln(sm_b, full), full)
                                    dead = T.simd.vcmps(mx, T.float32(-1.0e30), full, op="le")
                                    lse_v = T.simd.vsel(neg_inf_v, lse_v, dead)
                                    T.simd.vsts(fold[r, 2], lse_v, one_pt, dist="ONEPT_B32")
                            # Pass 3: normalize e * inv_sum -> bf16
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                half = T.simd.pset(16)
                                for r in T.serial(8):
                                    inv = T.simd.vld(fold[r, 3], dist="BRC_B32")
                                    for k in T.serial(k_chunks):
                                        for j in T.serial(2):
                                            off = (k * 2 + j) * 64
                                            T.simd.vsts(prow[r, off],
                                                        T.simd.vcvt(T.simd.vmul(
                                                            T.simd.vld(srow[r, off]), inv, full),
                                                            "bfloat16", part=0, sat=False),
                                                        half, dist="PK_B32")
                            for r in T.serial(8):
                                if step % 3 == 0:
                                    T.copy(prow[r, 0:topk], WS_P0[bx, h0 + g * 8 + r, 0:topk],
                                           l2_cache_ctrl="NORMAL_FV")
                                if step % 3 == 1:
                                    T.copy(prow[r, 0:topk], WS_P1[bx, h0 + g * 8 + r, 0:topk],
                                           l2_cache_ctrl="NORMAL_FV")
                                if step % 3 == 2:
                                    T.copy(prow[r, 0:topk], WS_P2[bx, h0 + g * 8 + r, 0:topk],
                                           l2_cache_ctrl="NORMAL_FV")
                                LseOut[rt, h0 + g * 8 + r] = fold[r, 2]
                        for ko in T.Pipelined(k_chunks, num_stages=2):
                            if step % 3 == 0:
                                T.copy(WS_P0[bx, 0:bh, ko * 128:(ko + 1) * 128], p_l1[0:bh, 0:128])
                            if step % 3 == 1:
                                T.copy(WS_P1[bx, 0:bh, ko * 128:(ko + 1) * 128], p_l1[0:bh, 0:128])
                            if step % 3 == 2:
                                T.copy(WS_P2[bx, 0:bh, ko * 128:(ko + 1) * 128], p_l1[0:bh, 0:128])
                            T.copy(p_l1[0:bh, 0:128], p_l0)
                            T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 0:128],
                                   v_l1_0, transpose=True, l2_cache_ctrl=vals_l2)
                            T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 128:256],
                                   v_l1_1, transpose=True, l2_cache_ctrl=vals_l2)
                            T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 256:384],
                                   v_l1_2, transpose=True, l2_cache_ctrl=vals_l2)
                            T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 384:512],
                                   v_l1_3, transpose=True, l2_cache_ctrl=vals_l2)
                            T.copy(v_l1_0, v_l0_a)
                            T.gemm(p_l0, v_l0_a, acc2_0, transpose_B=True, clear_accum=ko == 0)
                            T.copy(v_l1_1, v_l0_b)
                            T.gemm(p_l0, v_l0_b, acc2_1, transpose_B=True, clear_accum=ko == 0)
                            T.copy(v_l1_2, v_l0_a)
                            T.gemm(p_l0, v_l0_a, acc2_2, transpose_B=True, clear_accum=ko == 0)
                            T.copy(v_l1_3, v_l0_b)
                            T.gemm(p_l0, v_l0_b, acc2_3, transpose_B=True, clear_accum=ko == 0)
                        T.copy(acc2_0, OutO[rt, 0:bh, 0:128])
                        T.copy(acc2_1, OutO[rt, 0:bh, 128:256])
                        T.copy(acc2_2, OutO[rt, 0:bh, 256:384])
                        T.copy(acc2_3, OutO[rt, 0:bh, 384:512])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


@functools.lru_cache(maxsize=64)
def _s23_skip_p1_kernel(batch, seq_len, heads, topk, blocks, steps, tasks_padded, scale, score_l2, vals_l2):
    heads_sub = heads
    groups = (heads_sub // 2) // 8
    tasks = batch * seq_len
    ht = _head_tile(heads)
    bh = ht if ht <= heads else heads

    @T.prim_func
    def main(
        Index: T.Tensor((batch, seq_len, topk), "int32"),
        Lens: T.Tensor((batch,), "int32"),
        ChunkCount: T.Tensor((tasks_padded, 8), "int32"),
        Scores: T.Tensor((tasks_padded, heads, topk), "float32"),
        Vals: T.Tensor((tasks_padded, topk, _LATENT), "bfloat16"),
        OutO: T.Tensor((tasks_padded, heads, _LATENT), "bfloat16"),
        LseOut: T.Tensor((tasks_padded, heads), "float32"),
        WS_P0: T.Tensor((blocks, ht, topk), "bfloat16"),
        WS_P1: T.Tensor((blocks, ht, topk), "bfloat16"),
        WS_P2: T.Tensor((blocks, ht, topk), "bfloat16"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            index_ub = T.alloc_shared((topk,), "int32")
            lens_ub = T.alloc_shared((1,), "int32")
            srow = T.alloc_shared((8, topk), "float32")
            prow = T.alloc_shared((8, topk), "bfloat16")
            fold = T.alloc_shared((8, 8), "float32")
            zrow = T.alloc_shared((_LATENT,), "bfloat16")
            p_l1 = T.alloc_l1((ht, 128), "bfloat16")
            v_l1_0 = T.alloc_l1((128, 128), "bfloat16")
            v_l1_1 = T.alloc_l1((128, 128), "bfloat16")
            v_l1_2 = T.alloc_l1((128, 128), "bfloat16")
            v_l1_3 = T.alloc_l1((128, 128), "bfloat16")
            p_l0 = T.alloc_l0a((ht, 128), "bfloat16")
            v_l0_a = T.alloc_l0b((128, 128), "bfloat16")
            v_l0_b = T.alloc_l0b((128, 128), "bfloat16")
            acc2_0 = T.alloc_l0c((ht, 128), "float32")
            acc2_1 = T.alloc_l0c((ht, 128), "float32")
            acc2_2 = T.alloc_l0c((ht, 128), "float32")
            acc2_3 = T.alloc_l0c((ht, 128), "float32")
            T.annotate_buffer_versions({
                srow: 2, prow: 1, p_l1: 2, p_l0: 2,
                v_l1_0: 2, v_l1_1: 2, v_l1_2: 2, v_l1_3: 2,
            })
            if bx == 0 and sid == 0:
                ChunkCount[0, 0] = ChunkCount[0, 0]
            for step in T.Pipelined(steps, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0):
                    tile = bx * steps + step
                    if tile < tasks:
                        task = tile
                        rt = T.min(task, tasks - 1)
                        h0 = sid * (heads // 2)
                        T.copy(Index[rt // seq_len, rt % seq_len, 0:topk], index_ub[0:topk])
                        lens_ub[0] = Lens[rt // seq_len]
                        nact = T.alloc_var("int32", init=0)
                        nact = ChunkCount[rt, 0]
                        if nact > 0:
                            for g in T.Pipelined(groups, num_stages=2, annotations={"enable_offset": True}):
                                for r in T.serial(8):
                                    T.copy(Scores[rt, h0 + g * 8 + r, 0:topk], srow[r, 0:topk],
                                           l2_cache_ctrl=score_l2)
                                # Pass 1: scale + index mask + true row max
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    one_pt = T.simd.pset(32, "PAT_VL1")
                                    for r in T.serial(8):
                                        acc0 = T.simd.alloc_local(1, "float32")
                                        neg = T.simd.vdup(T.float32(_NEGATIVE_LARGE), "float32")
                                        acc0[0] = neg
                                        for k in T.serial(nact):
                                            for j in T.serial(2):
                                                off = (k * 2 + j) * 64
                                                idx0 = T.simd.vld(index_ub[off])
                                                valid = T.simd.pand(
                                                    T.simd.vcmps(idx0, T.int32(0), full, op="ge"),
                                                    T.simd.vcmps(idx0, lens_ub[0], full, op="lt"), full)
                                                sel = T.simd.vsel(
                                                    T.simd.vmuls(T.simd.vld(srow[r, off]),
                                                                 T.float32(scale), full),
                                                    neg, valid)
                                                T.simd.vsts(srow[r, off], sel, full)
                                                acc0[0] = T.simd.vmax(acc0[0], sel, full)
                                        T.simd.vsts(fold[r, 0], T.simd.vcmax(acc0[0], full), one_pt,
                                                    dist="ONEPT_B32")
                                # Pass 2: fused vexpdif + sum + hardware reciprocal + lse
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    one_pt = T.simd.pset(32, "PAT_VL1")
                                    onef = T.simd.vdup(T.float32(1.0), "float32")
                                    neg_inf_v = T.simd.vdup(T.float32(-float("inf")), "float32")
                                    for r in T.serial(8):
                                        mx = T.simd.vld(fold[r, 0], dist="BRC_B32")
                                        acc1 = T.simd.alloc_local(1, "float32")
                                        acc1[0] = T.simd.vdup(T.float32(0.0), "float32")
                                        for k in T.serial(nact):
                                            for j in T.serial(2):
                                                off = (k * 2 + j) * 64
                                                ev = T.simd.vexpdif(T.simd.vld(srow[r, off]), mx, full)
                                                T.simd.vsts(srow[r, off], ev, full)
                                                acc1[0] = T.simd.vadd(acc1[0], ev, full)
                                        sm = T.simd.vcadd(acc1[0], full)
                                        T.simd.vsts(fold[r, 1], sm, one_pt, dist="ONEPT_B32")
                                        sm_b = T.simd.vdupv(sm, full, "POS_LOWEST", "MODE_ZEROING")
                                        inv = T.simd.vdiv(onef, sm_b, full, precision="ftz_true")
                                        T.simd.vsts(fold[r, 3], inv, one_pt, dist="ONEPT_B32")
                                        lse_v = T.simd.vadd(mx, T.simd.vln(sm_b, full), full)
                                        dead = T.simd.vcmps(mx, T.float32(-1.0e30), full, op="le")
                                        lse_v = T.simd.vsel(neg_inf_v, lse_v, dead)
                                        T.simd.vsts(fold[r, 2], lse_v, one_pt, dist="ONEPT_B32")
                                # Pass 3: normalize e * inv_sum -> bf16
                                with T.SimdVF():
                                    full = T.simd.pset(32)
                                    half = T.simd.pset(16)
                                    for r in T.serial(8):
                                        inv = T.simd.vld(fold[r, 3], dist="BRC_B32")
                                        for k in T.serial(nact):
                                            for j in T.serial(2):
                                                off = (k * 2 + j) * 64
                                                T.simd.vsts(prow[r, off],
                                                            T.simd.vcvt(T.simd.vmul(
                                                                T.simd.vld(srow[r, off]), inv, full),
                                                                "bfloat16", part=0, sat=False),
                                                            half, dist="PK_B32")
                                for r in T.serial(8):
                                    if step % 3 == 0:
                                        T.copy(prow[r, 0:topk], WS_P0[bx, h0 + g * 8 + r, 0:topk],
                                               l2_cache_ctrl="NORMAL_FV")
                                    if step % 3 == 1:
                                        T.copy(prow[r, 0:topk], WS_P1[bx, h0 + g * 8 + r, 0:topk],
                                               l2_cache_ctrl="NORMAL_FV")
                                    if step % 3 == 2:
                                        T.copy(prow[r, 0:topk], WS_P2[bx, h0 + g * 8 + r, 0:topk],
                                               l2_cache_ctrl="NORMAL_FV")
                                    LseOut[rt, h0 + g * 8 + r] = fold[r, 2]
                            for ko in T.Pipelined(nact, num_stages=2):
                                if step % 3 == 0:
                                    T.copy(WS_P0[bx, 0:bh, ko * 128:(ko + 1) * 128], p_l1[0:bh, 0:128])
                                if step % 3 == 1:
                                    T.copy(WS_P1[bx, 0:bh, ko * 128:(ko + 1) * 128], p_l1[0:bh, 0:128])
                                if step % 3 == 2:
                                    T.copy(WS_P2[bx, 0:bh, ko * 128:(ko + 1) * 128], p_l1[0:bh, 0:128])
                                T.copy(p_l1[0:bh, 0:128], p_l0)
                                T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 0:128],
                                       v_l1_0, transpose=True, l2_cache_ctrl=vals_l2)
                                T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 128:256],
                                       v_l1_1, transpose=True, l2_cache_ctrl=vals_l2)
                                T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 256:384],
                                       v_l1_2, transpose=True, l2_cache_ctrl=vals_l2)
                                T.copy(Vals[rt, ko * 128:(ko + 1) * 128, 384:512],
                                       v_l1_3, transpose=True, l2_cache_ctrl=vals_l2)
                                T.copy(v_l1_0, v_l0_a)
                                T.gemm(p_l0, v_l0_a, acc2_0, transpose_B=True, clear_accum=ko == 0)
                                T.copy(v_l1_1, v_l0_b)
                                T.gemm(p_l0, v_l0_b, acc2_1, transpose_B=True, clear_accum=ko == 0)
                                T.copy(v_l1_2, v_l0_a)
                                T.gemm(p_l0, v_l0_a, acc2_2, transpose_B=True, clear_accum=ko == 0)
                                T.copy(v_l1_3, v_l0_b)
                                T.gemm(p_l0, v_l0_b, acc2_3, transpose_B=True, clear_accum=ko == 0)
                            T.copy(acc2_0, OutO[rt, 0:bh, 0:128])
                            T.copy(acc2_1, OutO[rt, 0:bh, 128:256])
                            T.copy(acc2_2, OutO[rt, 0:bh, 256:384])
                            T.copy(acc2_3, OutO[rt, 0:bh, 384:512])

                        else:
                            with T.SimdVF():
                                half = T.simd.pset(16)
                                z = T.simd.vcvt(T.simd.vdup(T.float32(0.0), "float32"),
                                                "bfloat16", part=0, sat=False)
                                for i in T.serial(_LATENT // 64):
                                    T.simd.vsts(zrow[i * 64], z, half, dist="PK_B32")
                            for g in T.serial(groups):
                                for r in T.serial(8):
                                    T.copy(zrow[0:_LATENT],
                                           OutO[rt, h0 + g * 8 + r, 0:_LATENT])
                                    LseOut[rt, h0 + g * 8 + r] = T.float32(-float("inf"))

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


@functools.lru_cache(maxsize=64)
def _s00_count_kernel(tasks, seq_len, topk, blocks=56):
    k_chunks = topk // _S01_KTILE

    @T.prim_func
    def main(
        Index: T.Tensor((tasks // seq_len, seq_len, topk), "int32"),
        Lens: T.Tensor((tasks // seq_len,), "int32"),
        ChunkCount: T.Tensor((tasks, 8), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            idx_ub = T.alloc_shared((topk,), "int32")
            lens_ub = T.alloc_shared((1,), "int32")
            mask_ub = T.alloc_shared((k_chunks, 8), "float32")
            cnt_ub = T.alloc_shared((8,), "int32")
            for rep in T.serial(T.ceildiv(tasks, blocks)):
                task = rep * blocks + bx
                if task < tasks:
                    req = task // seq_len
                    s = task % seq_len
                    T.copy(Index[req, s, 0:topk], idx_ub[0:topk])
                    lens_ub[0] = Lens[req]
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one_pt = T.simd.pset(32, "PAT_VL1")
                        onev = T.simd.vdup(T.float32(1.0), "float32")
                        zerov = T.simd.vdup(T.float32(0.0), "float32")
                        for kk in T.serial(k_chunks):
                            accm = T.simd.alloc_local(1, "float32")
                            accm[0] = zerov
                            for jj in T.serial(2):
                                offm = kk * 128 + jj * 64
                                idxv = T.simd.vld(idx_ub[offm])
                                okv = T.simd.pand(
                                    T.simd.vcmps(idxv, T.int32(0), full, op="ge"),
                                    T.simd.vcmps(idxv, lens_ub[0], full, op="lt"), full)
                                vmask = T.simd.vsel(onev, zerov, okv)
                                accm[0] = T.simd.vmax(accm[0], vmask, full)
                            T.simd.vsts(mask_ub[kk, 0], T.simd.vcmax(accm[0], full), one_pt,
                                        dist="ONEPT_B32")
                    nact = T.alloc_var("int32", init=0)
                    for kk in T.serial(k_chunks):
                        if mask_ub[kk, 0] > T.float32(0.5):
                            nact = kk + 1
                    for j in T.serial(8):
                        cnt_ub[j] = T.int32(0)
                    cnt_ub[0] = nact
                    T.copy(cnt_ub[0:8], ChunkCount[task, 0:8])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


@functools.lru_cache(maxsize=64)
def _s00_compact_kernel(tasks, k_tiles, off_pad, active_pad):
    @T.prim_func
    def main(
        ChunkCount: T.Tensor((tasks, 8), "int32"),
        TaskOffset: T.Tensor((off_pad,), "int32"),
        ActiveTiles: T.Tensor((active_pad,), "int32"),
        TotalActiveTiles: T.Tensor((8,), "int32"),
    ):
        with T.Kernel(1) as _bx:
            cnt_ub = T.alloc_shared((tasks, 8), "int32")
            off_ub = T.alloc_shared((off_pad,), "int32")
            tiles_ub = T.alloc_shared((active_pad,), "int32")
            tot_ub = T.alloc_shared((8,), "int32")
            T.copy(ChunkCount[0:tasks, 0:8], cnt_ub[0:tasks, 0:8])
            total = T.alloc_var("int32", init=0)
            for t in T.serial(tasks):
                off_ub[t] = total
                n = T.min(T.max(cnt_ub[t, 0], T.int32(0)), T.int32(k_tiles))
                for kt in T.serial(n):
                    tiles_ub[total] = (t << 5) + kt
                    total = total + 1
            off_ub[tasks] = total
            for j in T.serial(tasks + 1, off_pad):
                off_ub[j] = T.int32(0)
            for j in T.serial(total, active_pad):
                tiles_ub[j] = T.int32(0)
            for j in T.serial(8):
                tot_ub[j] = T.int32(0)
            tot_ub[0] = total
            T.copy(off_ub[0:off_pad], TaskOffset[0:off_pad])
            T.copy(tiles_ub[0:active_pad], ActiveTiles[0:active_pad])
            T.copy(tot_ub[0:8], TotalActiveTiles[0:8])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


@functools.lru_cache(maxsize=64)
def _s01_kernel(batch, seq_len, heads, topk, pages, page_size, table_width, blocks,
                steps, k_tiles, tasks_padded, out_l2, sub=32, cache_l2=4):
    tasks = batch * seq_len
    cache_rows = pages * page_size
    ht = _head_tile(heads)
    bh = ht if ht <= heads else heads

    @T.prim_func
    def main(
        Index: T.Tensor((batch, seq_len, topk), "int32"),
        Table: T.Tensor((batch, table_width), "int32"),
        Lens: T.Tensor((batch,), "int32"),
        CacheFP8: T.Tensor((cache_rows * _ROW,), "float8_e4m3fn"),
        CacheF32: T.Tensor((cache_rows, _F32_PER_ROW), "float32"),
        CacheBf16: T.Tensor((cache_rows, _BF16_PER_ROW), "bfloat16"),
        Q: T.Tensor((tasks, heads, _EMBED), "bfloat16"),
        Scores: T.Tensor((tasks_padded, heads, topk), "float32"),
        Vals: T.Tensor((tasks_padded, topk, _LATENT), "bfloat16"),
        WS: T.Tensor((blocks, 2, _S01_KTILE, _EMBED), "bfloat16"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            index_ub = T.alloc_shared((_S01_NROW,), "int32")
            table_ub = T.alloc_shared((table_width,), "int32")
            lens_ub = T.alloc_shared((1,), "int32")
            slots_a = T.alloc_shared((_S01_SUB,), "int32")
            slots_b = T.alloc_shared((_S01_SUB,), "int32")
            raw_a = T.alloc_shared((_S01_SUB, 672), "float8_e4m3fn")
            raw_b = T.alloc_shared((_S01_SUB, 672), "float8_e4m3fn")
            scale_ub_a = T.alloc_shared((_S01_SUB, 8), "float32")
            scale_ub_b = T.alloc_shared((_S01_SUB, 8), "float32")
            raw_u64_a = T.view(raw_a, (_S01_SUB, 84), "uint64")
            raw_u64_b = T.view(raw_b, (_S01_SUB, 84), "uint64")
            scale_u64_a = T.view(scale_ub_a, (_S01_SUB, 4), "uint64")
            scale_u64_b = T.view(scale_ub_b, (_S01_SUB, 4), "uint64")
            keys_a = T.alloc_shared((_S01_SUB, _EMBED), "bfloat16")
            keys_b = T.alloc_shared((_S01_SUB, _EMBED), "bfloat16")
            keys_u64_a = T.view(keys_a, (_S01_SUB, 144), "uint64")
            keys_u64_b = T.view(keys_b, (_S01_SUB, 144), "uint64")
            q_l1 = T.alloc_l1((ht, _EMBED), "bfloat16")
            k_l1 = T.alloc_l1((_S01_KTILE, _EMBED), "bfloat16")
            q_l0 = T.alloc_l0a((ht, 64), "bfloat16")
            k_l0 = T.alloc_l0b((_S01_KTILE, 64), "bfloat16")
            acc = T.alloc_l0c((ht, _S01_KTILE), "float32")
            # P1: two static versions of the L0 operands (each 50% of L0A/L0B), so the
            # L1->L0 copy of slice ko+1 can run while MAD of slice ko is in flight.
            T.annotate_buffer_versions({q_l0: 2, k_l0: 2})
            cached_task = T.alloc_var("int32", init=-1)
            cached_req = T.alloc_var("int32", init=-1)
            for step in T.Pipelined(steps, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0):
                    tile = bx * steps + step
                    task = tile // k_tiles
                    k0 = (tile % k_tiles) * _S01_KTILE
                    rt = T.min(task, tasks - 1)
                    req = rt // seq_len
                    s = rt % seq_len
                    row0 = k0 + sid * _S01_NROW
                    if req != cached_req:
                        T.copy(Table[req, 0:table_width], table_ub)
                        lens_ub[0] = Lens[req]
                        cached_req = req
                    T.copy(Index[req, s, row0:row0 + _S01_NROW], index_ub)
                    _s01_resolve_load(CacheFP8, index_ub, table_ub, lens_ub,
                                       slots_a, raw_a, 0, page_size, cache_rows, cache_l2)
                    _s01_resolve_load(CacheFP8, index_ub, table_ub, lens_ub,
                                       slots_b, raw_b, _S01_SUB, page_size, cache_rows, cache_l2)
                    _s01_extract(slots_a, raw_u64_a, scale_u64_a, keys_u64_a)
                    _s01_dequant(slots_a, raw_a, scale_ub_a, keys_a)
                    T.copy(
                        keys_a,
                        WS[bx, step & 1, sid * _S01_NROW:sid * _S01_NROW + _S01_SUB, 0:_EMBED],
                        l2_cache_ctrl="NORMAL_FV",
                    )
                    T.copy(
                        keys_a[0:_S01_SUB, 0:_LATENT],
                        Vals[task, k0 + sid * _S01_NROW:k0 + sid * _S01_NROW + _S01_SUB, 0:_LATENT],
                        l2_cache_ctrl=out_l2,
                    )
                    _s01_extract(slots_b, raw_u64_b, scale_u64_b, keys_u64_b)
                    _s01_dequant(slots_b, raw_b, scale_ub_b, keys_b)
                    T.copy(
                        keys_b,
                        WS[bx, step & 1,
                           sid * _S01_NROW + _S01_SUB:sid * _S01_NROW + 2 * _S01_SUB, 0:_EMBED],
                        l2_cache_ctrl="NORMAL_FV",
                    )
                    T.copy(
                        keys_b[0:_S01_SUB, 0:_LATENT],
                        Vals[task,
                             k0 + sid * _S01_NROW + _S01_SUB:
                             k0 + sid * _S01_NROW + 2 * _S01_SUB, 0:_LATENT],
                        l2_cache_ctrl=out_l2,
                    )
                with T.Stage(1):
                    tile = bx * steps + step
                    task = tile // k_tiles
                    k0 = (tile % k_tiles) * _S01_KTILE
                    qt = T.min(task, tasks - 1)
                    if task != cached_task:
                        T.copy(Q[qt, 0:bh, 0:_EMBED], q_l1)
                        cached_task = task
                    T.copy(WS[bx, step & 1, 0:_S01_KTILE, 0:_EMBED], k_l1)
                    for ko in T.Pipelined(9, num_stages=2):
                        T.copy(q_l1[0:bh, ko * 64:(ko + 1) * 64], q_l0)
                        T.copy(k_l1[0:_S01_KTILE, ko * 64:(ko + 1) * 64], k_l0)
                        T.gemm(
                            q_l0[0:bh, 0:64],
                            k_l0[0:_S01_KTILE, 0:64],
                            acc,
                            transpose_B=True,
                            clear_accum=ko == 0,
                        )
                    T.copy(acc, Scores[task, 0:bh, k0:k0 + _S01_KTILE])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )



@functools.lru_cache(maxsize=64)
def _s01_active_kernel(batch, seq_len, heads, topk, pages, page_size, table_width, blocks,
                steps, k_tiles, tasks_padded, out_l2, active_pad, sub=32, cache_l2=4):
    tasks = batch * seq_len
    cache_rows = pages * page_size
    ht = _head_tile(heads)
    bh = ht if ht <= heads else heads

    @T.prim_func
    def main(
        Index: T.Tensor((batch, seq_len, topk), "int32"),
        Table: T.Tensor((batch, table_width), "int32"),
        Lens: T.Tensor((batch,), "int32"),
        CacheFP8: T.Tensor((cache_rows * _ROW,), "float8_e4m3fn"),
        CacheF32: T.Tensor((cache_rows, _F32_PER_ROW), "float32"),
        CacheBf16: T.Tensor((cache_rows, _BF16_PER_ROW), "bfloat16"),
        Q: T.Tensor((tasks, heads, _EMBED), "bfloat16"),
        Scores: T.Tensor((tasks_padded, heads, topk), "float32"),
        Vals: T.Tensor((tasks_padded, topk, _LATENT), "bfloat16"),
        ActiveTiles: T.Tensor((active_pad,), "int32"),
        TotalActiveTiles: T.Tensor((8,), "int32"),
        WS: T.Tensor((blocks, 2, _S01_KTILE, _EMBED), "bfloat16"),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            index_ub = T.alloc_shared((_S01_NROW,), "int32")
            table_ub = T.alloc_shared((table_width,), "int32")
            lens_ub = T.alloc_shared((1,), "int32")
            slots_a = T.alloc_shared((_S01_SUB,), "int32")
            slots_b = T.alloc_shared((_S01_SUB,), "int32")
            raw_a = T.alloc_shared((_S01_SUB, 672), "float8_e4m3fn")
            raw_b = T.alloc_shared((_S01_SUB, 672), "float8_e4m3fn")
            scale_ub_a = T.alloc_shared((_S01_SUB, 8), "float32")
            scale_ub_b = T.alloc_shared((_S01_SUB, 8), "float32")
            raw_u64_a = T.view(raw_a, (_S01_SUB, 84), "uint64")
            raw_u64_b = T.view(raw_b, (_S01_SUB, 84), "uint64")
            scale_u64_a = T.view(scale_ub_a, (_S01_SUB, 4), "uint64")
            scale_u64_b = T.view(scale_ub_b, (_S01_SUB, 4), "uint64")
            keys_a = T.alloc_shared((_S01_SUB, _EMBED), "bfloat16")
            keys_b = T.alloc_shared((_S01_SUB, _EMBED), "bfloat16")
            keys_u64_a = T.view(keys_a, (_S01_SUB, 144), "uint64")
            keys_u64_b = T.view(keys_b, (_S01_SUB, 144), "uint64")
            q_l1 = T.alloc_l1((ht, _EMBED), "bfloat16")
            k_l1 = T.alloc_l1((_S01_KTILE, _EMBED), "bfloat16")
            q_l0 = T.alloc_l0a((ht, 64), "bfloat16")
            k_l0 = T.alloc_l0b((_S01_KTILE, 64), "bfloat16")
            acc = T.alloc_l0c((ht, _S01_KTILE), "float32")
            # P1: two static versions of the L0 operands (each 50% of L0A/L0B), so the
            # L1->L0 copy of slice ko+1 can run while MAD of slice ko is in flight.
            T.annotate_buffer_versions({q_l0: 2, k_l0: 2})
            if bx == 0 and sid == 0:
                TotalActiveTiles[0] = TotalActiveTiles[0]
                ActiveTiles[0] = ActiveTiles[0]
            cached_task = T.alloc_var("int32", init=-1)
            cached_req = T.alloc_var("int32", init=-1)
            total_active = T.alloc_var("int32", init=0)
            total_active = TotalActiveTiles[0]
            for step in T.Pipelined(steps, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0):
                    tile_slot = bx + step * blocks
                    if tile_slot < total_active:
                        packed = ActiveTiles[tile_slot]
                        task = packed >> 5
                        kt = packed & 31
                        k0 = kt * _S01_KTILE
                        rt = task
                        req = rt // seq_len
                        s = rt % seq_len
                        row0 = k0 + sid * _S01_NROW
                        if req != cached_req:
                            T.copy(Table[req, 0:table_width], table_ub)
                            lens_ub[0] = Lens[req]
                            cached_req = req
                        T.copy(Index[req, s, row0:row0 + _S01_NROW], index_ub)
                        _s01_resolve_load(CacheFP8, index_ub, table_ub, lens_ub,
                                           slots_a, raw_a, 0, page_size, cache_rows, cache_l2)
                        _s01_resolve_load(CacheFP8, index_ub, table_ub, lens_ub,
                                           slots_b, raw_b, _S01_SUB, page_size, cache_rows, cache_l2)
                        _s01_extract(slots_a, raw_u64_a, scale_u64_a, keys_u64_a)
                        _s01_dequant(slots_a, raw_a, scale_ub_a, keys_a)
                        T.copy(
                            keys_a,
                            WS[bx, step & 1, sid * _S01_NROW:sid * _S01_NROW + _S01_SUB, 0:_EMBED],
                            l2_cache_ctrl="NORMAL_FV",
                        )
                        T.copy(
                            keys_a[0:_S01_SUB, 0:_LATENT],
                            Vals[task, k0 + sid * _S01_NROW:k0 + sid * _S01_NROW + _S01_SUB, 0:_LATENT],
                            l2_cache_ctrl=out_l2,
                        )
                        _s01_extract(slots_b, raw_u64_b, scale_u64_b, keys_u64_b)
                        _s01_dequant(slots_b, raw_b, scale_ub_b, keys_b)
                        T.copy(
                            keys_b,
                            WS[bx, step & 1,
                               sid * _S01_NROW + _S01_SUB:sid * _S01_NROW + 2 * _S01_SUB, 0:_EMBED],
                            l2_cache_ctrl="NORMAL_FV",
                        )
                        T.copy(
                            keys_b[0:_S01_SUB, 0:_LATENT],
                            Vals[task,
                                 k0 + sid * _S01_NROW + _S01_SUB:
                                 k0 + sid * _S01_NROW + 2 * _S01_SUB, 0:_LATENT],
                            l2_cache_ctrl=out_l2,
                        )
                with T.Stage(1):
                    tile_slot = bx + step * blocks
                    if tile_slot < total_active:
                        packed = ActiveTiles[tile_slot]
                        task = packed >> 5
                        kt = packed & 31
                        k0 = kt * _S01_KTILE
                        qt = task
                        if task != cached_task:
                            T.copy(Q[qt, 0:bh, 0:_EMBED], q_l1)
                            cached_task = task
                        T.copy(WS[bx, step & 1, 0:_S01_KTILE, 0:_EMBED], k_l1)
                        for ko in T.Pipelined(9, num_stages=2):
                            T.copy(q_l1[0:bh, ko * 64:(ko + 1) * 64], q_l0)
                            T.copy(k_l1[0:_S01_KTILE, ko * 64:(ko + 1) * 64], k_l0)
                            T.gemm(
                                q_l0[0:bh, 0:64],
                                k_l0[0:_S01_KTILE, 0:64],
                                acc,
                                transpose_B=True,
                                clear_accum=ko == 0,
                            )
                        T.copy(acc, Scores[task, 0:bh, k0:k0 + _S01_KTILE])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


def _s00_active_plan(indices, lens, tasks, k_tiles):
    batch, seq_len, topk = indices.shape
    blocks = 56
    ChunkCount = torch.empty((tasks, 8), dtype=torch.int32, device=indices.device)
    off_pad = ((tasks + 1 + 7) // 8) * 8
    max_tiles = tasks * k_tiles
    active_pad = ((max_tiles + 7) // 8) * 8
    TaskOffset = torch.empty((off_pad,), dtype=torch.int32, device=indices.device)
    ActiveTiles = torch.empty((active_pad,), dtype=torch.int32, device=indices.device)
    TotalActiveTiles = torch.empty((8,), dtype=torch.int32, device=indices.device)
    run_count = _s00_count_kernel(tasks, seq_len, topk, blocks)
    run_count(indices, lens, ChunkCount)
    run_compact = _s00_compact_kernel(tasks, k_tiles, off_pad, active_pad)
    run_compact(ChunkCount, TaskOffset, ActiveTiles, TotalActiveTiles)
    return ChunkCount, TaskOffset, ActiveTiles, TotalActiveTiles, active_pad

# ---------------------------------------------------------------------------
# s23_mix: fused softmax + value GEMM (s2 + s3) over the s01_mix outputs.
# ---------------------------------------------------------------------------
_S23_MIN_TASKS = 48


def _s23_plan(tasks: int) -> tuple[int, int]:
    if tasks == 32:
        return 16, 2
    if tasks % _S01_BLOCKS == 0:
        blocks = _S01_BLOCKS
    elif tasks % 24 == 0:
        blocks = 24
    else:
        blocks = max(1, min(_S01_BLOCKS, tasks))
    return blocks, -(-tasks // blocks)


def _s23_plan_sub(tasks, heads):
    blocks, steps = _s23_plan(tasks)
    return blocks, steps


def s23_mix(
    indices: torch.Tensor,
    block_table: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    queries: torch.Tensor,
    scale: float = _EMBED**-0.5,
):
    """Fused s0+s1+s2+s3 chain: ``s01_mix`` followed by a guarded softmax+PV kernel."""
    batch, seq_len, topk = indices.shape
    tasks = batch * seq_len
    heads = queries.shape[1]
    pages, page_size, _ = kv_cache.shape
    if heads not in (64, 128) or topk % _S01_KTILE:
        raise ValueError("s23_mix requires heads in (64, 128) and topk % 128 == 0")
    k_tiles = topk // _S01_KTILE
    logical_vals = tasks * topk * _LATENT * 2
    logical_scores = tasks * heads * topk * 4
    _SUB = 32
    do_split = (
        tasks > _SUB
        and tasks % _SUB == 0
        and seq_len == 1
        and (logical_vals + logical_scores) > 120 * 1024 * 1024
    )
    if do_split:
        sub = _SUB
        total_tiles_sub = sub * k_tiles
        s01_blocks_sub = max(1, min(_S01_BLOCKS, total_tiles_sub))
        s01_steps_sub = -(-total_tiles_sub // s01_blocks_sub)
        tasks_padded_sub = -(-(s01_blocks_sub * s01_steps_sub) // k_tiles)
        pad = tasks_padded_sub - sub
        out_padded = torch.empty((tasks + pad, heads, _LATENT), dtype=torch.bfloat16, device=queries.device)
        lse_padded = torch.empty((tasks + pad, heads), dtype=torch.float32, device=queries.device)
        scores = torch.empty((tasks_padded_sub, heads, topk), dtype=torch.float32, device=queries.device)
        values = torch.empty((tasks_padded_sub, topk, _LATENT), dtype=torch.bfloat16, device=queries.device)
        ws = torch.empty((s01_blocks_sub, 2, _S01_KTILE, _EMBED), dtype=torch.bfloat16, device=queries.device)
        blocks_sub, steps_sub = _s23_plan(sub)
        ws_p0 = torch.empty((blocks_sub, _head_tile(heads), topk), dtype=torch.bfloat16, device=queries.device)
        ws_p1 = torch.empty((blocks_sub, _head_tile(heads), topk), dtype=torch.bfloat16, device=queries.device)
        ws_p2 = torch.empty((blocks_sub, _head_tile(heads), topk), dtype=torch.bfloat16, device=queries.device)
        cache_l2 = _cache_l2_ctrl(pages, page_size)
        # macro sub-batch: s01 writes Vals/Scores into L2 (store 0); s23 consumes with NOTALLOC_DROP(6).
        out_l2_sub = 0
        score_l2_sub = "NORMAL_FV"
        vals_l2_sub = "NOTALLOC_DROP"
        run_s01 = _s01_kernel(
            sub // seq_len, seq_len, heads, topk, pages, page_size, block_table.shape[1],
            s01_blocks_sub, s01_steps_sub, k_tiles, tasks_padded_sub, out_l2_sub, _S01_SUB, cache_l2,
        )
        run_s23 = _s23_kernel_cached(
            sub // seq_len, seq_len, heads, topk, blocks_sub, steps_sub, tasks_padded_sub,
            float(scale), score_l2_sub, vals_l2_sub,
        )
        # sub-batches are contiguous in the flattened (B, S_q) task dimension; seq_len==1 => batch slices.
        b_sub = sub // seq_len
        for start in range(0, tasks, sub):
            b0 = start // seq_len
            b1 = b0 + b_sub
            run_s01(
                indices[b0:b1],
                block_table[b0:b1],
                cache_seqlens[b0:b1],
                kv_cache.view(torch.float8_e4m3fn).view(-1),
                kv_cache.view(torch.float32).view(-1, _F32_PER_ROW),
                kv_cache.view(torch.bfloat16).view(-1, _BF16_PER_ROW),
                queries[start:start + sub],
                scores,
                values,
                ws,
            )
            run_s23(
                indices[b0:b1],
                cache_seqlens[b0:b1],
                scores,
                values,
                out_padded[start:start + tasks_padded_sub],
                lse_padded[start:start + tasks_padded_sub],
                ws_p0,
                ws_p1,
                ws_p2,
            )
        return out_padded[:tasks], lse_padded[:tasks]

    total_tiles = tasks * k_tiles
    s01_blocks = max(1, min(_S01_BLOCKS, total_tiles))
    s01_steps = -(-total_tiles // s01_blocks)
    tasks_padded = -(-(s01_blocks * s01_steps) // k_tiles)
    if tasks_padded < tasks:
        raise ValueError("s01 padding must cover every task")
    vals_bytes = tasks_padded * topk * _LATENT * 2
    joint = (vals_bytes
             + tasks_padded * heads * topk * 4
             + tasks_padded * heads * topk * 2
             + s01_blocks * 2 * _S01_KTILE * _EMBED * 2)
    cache_bytes = pages * page_size * _ROW
    reverse_l2 = logical_vals <= 96 * 1024 * 1024 and cache_bytes <= 64 * 1024 * 1024
    out_l2 = 0 if joint <= _L2_JOINT_THRESH or vals_bytes >= _L2_JOINT_THRESH else 4
    if tasks >= _S23_MIN_TASKS and logical_vals > 96 * 1024 * 1024:
        out_l2 = 4
    cache_l2 = _cache_l2_ctrl(pages, page_size)
    vals_l2 = "NOTALLOC_KEEP"
    if reverse_l2:
        cache_l2 = 4
        out_l2 = 0
        vals_l2 = "NOTALLOC_DROP"
    run_s01 = _s01_kernel(
        batch, seq_len, heads, topk, pages, page_size, block_table.shape[1],
        s01_blocks, s01_steps, k_tiles, tasks_padded, out_l2, _S01_SUB, cache_l2,
    )
    blocks, steps = _s23_plan(tasks)
    scores_bytes = tasks_padded * heads * topk * 4
    score_l2 = "NOTALLOC_DROP" if scores_bytes >= 64 * 1024 * 1024 else "NORMAL_FV"
    use_skip = heads == 64
    if use_skip:
        # P1: plan active tiles, s01 active schedule, s23 reads ChunkCount from plan.
        ChunkCount, TaskOffset, ActiveTiles, TotalActiveTiles, active_pad = _s00_active_plan(
            indices, cache_seqlens, tasks, k_tiles
        )
        scores = torch.empty((tasks, heads, topk), dtype=torch.float32, device=queries.device)
        values = torch.empty((tasks, topk, _LATENT), dtype=torch.bfloat16, device=queries.device)
        run_s01 = _s01_active_kernel(
            batch, seq_len, heads, topk, pages, page_size, block_table.shape[1],
            s01_blocks, s01_steps, k_tiles, tasks, out_l2, active_pad, _S01_SUB, cache_l2,
        )
        ws = torch.empty((s01_blocks, 2, _S01_KTILE, _EMBED), dtype=torch.bfloat16, device=queries.device)
        run_s01(
            indices,
            block_table,
            cache_seqlens,
            kv_cache.view(torch.float8_e4m3fn).view(-1),
            kv_cache.view(torch.float32).view(-1, _F32_PER_ROW),
            kv_cache.view(torch.bfloat16).view(-1, _BF16_PER_ROW),
            queries,
            scores,
            values,
            ActiveTiles,
            TotalActiveTiles,
            ws,
        )
        run_s23 = _s23_skip_p1_kernel(
            batch, seq_len, heads, topk, blocks, steps, tasks, float(scale), score_l2, vals_l2
        )
        out = torch.empty((tasks, heads, _LATENT), dtype=torch.bfloat16, device=queries.device)
        lse = torch.empty((tasks, heads), dtype=torch.float32, device=queries.device)
        ws_p0 = torch.empty((blocks, _head_tile(heads), topk), dtype=torch.bfloat16, device=queries.device)
        ws_p1 = torch.empty((blocks, _head_tile(heads), topk), dtype=torch.bfloat16, device=queries.device)
        ws_p2 = torch.empty((blocks, _head_tile(heads), topk), dtype=torch.bfloat16, device=queries.device)
        run_s23(indices, cache_seqlens, ChunkCount, scores, values, out, lse, ws_p0, ws_p1, ws_p2)
        return out, lse
    stream_scores = scores_bytes >= 64 * 1024 * 1024
    if stream_scores:
        run_s23 = _s23_kernel_stream(
            batch, seq_len, heads, topk, blocks, steps, tasks_padded, float(scale), score_l2, vals_l2
        )
    else:
        run_s23 = _s23_kernel_cached(
            batch, seq_len, heads, topk, blocks, steps, tasks_padded, float(scale), score_l2, vals_l2
        )
    scores = torch.empty((tasks_padded, heads, topk), dtype=torch.float32, device=queries.device)
    values = torch.empty((tasks_padded, topk, _LATENT), dtype=torch.bfloat16, device=queries.device)
    ws = torch.empty((s01_blocks, 2, _S01_KTILE, _EMBED), dtype=torch.bfloat16, device=queries.device)
    run_s01(
        indices,
        block_table,
        cache_seqlens,
        kv_cache.view(torch.float8_e4m3fn).view(-1),
        kv_cache.view(torch.float32).view(-1, _F32_PER_ROW),
        kv_cache.view(torch.bfloat16).view(-1, _BF16_PER_ROW),
        queries,
        scores,
        values,
        ws,
    )
    out = torch.empty((tasks_padded, heads, _LATENT), dtype=torch.bfloat16, device=queries.device)
    lse = torch.empty((tasks_padded, heads), dtype=torch.float32, device=queries.device)
    ws_p0 = torch.empty((blocks, _head_tile(heads), topk), dtype=torch.bfloat16, device=queries.device)
    ws_p1 = torch.empty((blocks, _head_tile(heads), topk), dtype=torch.bfloat16, device=queries.device)
    ws_p2 = torch.empty((blocks, _head_tile(heads), topk), dtype=torch.bfloat16, device=queries.device)
    if use_skip:
        chunk_count = torch.empty((tasks_padded, 8), dtype=torch.int32, device=queries.device)
        run_s23(indices, cache_seqlens, chunk_count, scores, values, out, lse, ws_p0, ws_p1, ws_p2)
    else:
        run_s23(indices, cache_seqlens, scores, values, out, lse, ws_p0, ws_p1, ws_p2)
    return out[:tasks], lse[:tasks]
