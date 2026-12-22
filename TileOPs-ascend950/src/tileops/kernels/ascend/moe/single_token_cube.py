"""Direct T == 1 Cube path for the qwen3-30b decode b1 shape.

Two fused kernels replace the 56-AIV GEMV pair when enabled:

1. ``gate_up_t1``: a gated T=1 Cube kernel derived from the grouped gated
   program.  It skips pre_permute and the per-expert Sizes scan and walks the
   ``top_k * (ffn / tile_o) = 8 * 6 = 48`` tiles directly: ``r = tile // n_tiles``
   selects the route, ``eid = Ids[0, r]`` selects the expert weight, and the
   same ``Hidden[0, :]`` row is streamed for every tile.  The SimtVF epilogue
   computes ``silu(gate) * up * topk_weights[0, r]`` in fp32 and stores bf16, so
   the per-route routing weight is folded into ``Act`` (within the FusedMoE
   bf16 tolerance) and the down GEMM becomes a plain sum over routes.
2. ``down_t1``: 28 Cube blocks statically partition the ``H = 2048`` output
   columns (blocks 0..15 own 80 columns each, blocks 16..27 own 64 columns:
   ``16*80 + 12*64 = 2048``).  Each block loops ``r = 0..7`` over the active
   experts, accumulating ``Act_scaled[r] @ W2[eid_r, cols, :]^T`` into a single
   L0C accumulator (``clear_accum`` only on the first route/K slice), then
   writes its output columns directly to ``output[0, col_start:col_end]`` with
   one L0C->GM copy.  No atomics, no ``torch.zeros``, no trailing cast kernel
   and no post_permute.

Enabled only for the b1 shape via ``SINGLE_TOKEN_CUBE=1``; every other shape
keeps the 56-AIV GEMV path.
"""

import functools

import torch
import tilelang
import tilelang.ascend.language as T


def _make_gate_up_t1(
    top_k: int,
    ffn: int,
    hidden: int,
    experts: int,
    dtype: str,
    tile_m: int = 16,
    tile_o: int = 128,
    tile_k: int = 256,
    stages: int = 3,
    blocks: int = 24,
):
    mad_k = 64
    n_tiles = ffn // tile_o
    k_tiles = hidden // tile_k
    total_tiles = top_k * n_tiles
    assert total_tiles % blocks == 0
    rounds = total_tiles // blocks
    a0_versions = 2
    b0_versions = 2

    @T.prim_func
    def main(
        Hidden: T.Tensor((1, hidden), dtype),
        Ids: T.Tensor((1, top_k), "int32"),
        Wts: T.Tensor((1, top_k), "float32"),
        W1: T.Tensor((experts, 2 * ffn, hidden), dtype),
        Act: T.Tensor((top_k, ffn), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            bg_l1 = T.alloc_l1((tile_o, tile_k), dtype)
            bu_l1 = T.alloc_l1((tile_o, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            bg_l0 = T.alloc_l0b((tile_o, mad_k), dtype)
            bu_l0 = T.alloc_l0b((tile_o, mad_k), dtype)
            acc_g = T.alloc_l0c((tile_m, tile_o), "float32")
            acc_u = T.alloc_l0c((tile_m, tile_o), "float32")
            ub_g = T.alloc_shared((tile_m, tile_o // 2), "float32")
            ub_u = T.alloc_shared((tile_m, tile_o // 2), "float32")
            out_ub = T.alloc_shared((tile_m, tile_o // 2), dtype)
            w_ub = T.alloc_shared((top_k,), "float32")
            T.annotate_buffer_versions(
                {
                    a_l1: stages,
                    bg_l1: stages,
                    bu_l1: stages,
                    a_l0: a0_versions,
                    bg_l0: b0_versions,
                    bu_l0: b0_versions,
                }
            )
            T.copy(Wts[0, 0:top_k], w_ub)
            for rnd in T.serial(rounds):
                tile = rnd * blocks + bx
                r = tile // n_tiles
                nt = tile % n_tiles
                eid = Ids[0, r]
                n_start = nt * tile_o
                T.assume(r >= 0 and r < top_k)
                T.assume(eid >= 0 and eid < experts)
                T.assume(n_start >= 0 and n_start + tile_o <= ffn)
                for ki in T.Pipelined(k_tiles, num_stages=stages):
                    start = ki * tile_k
                    T.copy(
                        Hidden[0:1, start : start + tile_k],
                        a_l1[0:1, 0:tile_k],
                    )
                    T.copy(
                        W1[eid, n_start : n_start + tile_o, start : start + tile_k],
                        bg_l1[0:tile_o, 0:tile_k],
                    )
                    T.copy(
                        W1[
                            eid,
                            ffn + n_start : ffn + n_start + tile_o,
                            start : start + tile_k,
                        ],
                        bu_l1[0:tile_o, 0:tile_k],
                    )
                    for ms in range(tile_k // mad_k):
                        k_slice = ms * mad_k
                        T.copy(a_l1[0:1, k_slice : k_slice + mad_k], a_l0[0:1, 0:mad_k])
                        T.copy(
                            bg_l1[0:tile_o, k_slice : k_slice + mad_k],
                            bg_l0[0:tile_o, 0:mad_k],
                        )
                        T.copy(
                            bu_l1[0:tile_o, k_slice : k_slice + mad_k],
                            bu_l0[0:tile_o, 0:mad_k],
                        )
                        T.gemm(
                            a_l0[0:1, 0:mad_k],
                            bg_l0[0:tile_o, 0:mad_k],
                            acc_g[0:1, 0:tile_o],
                            transpose_B=True,
                            clear_accum=(ki == 0 and ms == 0),
                        )
                        T.gemm(
                            a_l0[0:1, 0:mad_k],
                            bu_l0[0:tile_o, 0:mad_k],
                            acc_u[0:1, 0:tile_o],
                            transpose_B=True,
                            clear_accum=(ki == 0 and ms == 0),
                        )
                T.dual_copy(acc_g[0:1, :], ub_g[0:1, :])
                T.dual_copy(acc_u[0:1, :], ub_u[0:1, :])
                with T.SimdVF():
                    full = T.simd.pset(32)
                    g = T.simd.vld(ub_g[0, 0])
                    u = T.simd.vld(ub_u[0, 0])
                    one = T.simd.vdup(T.float32(1.0), "float32", full)
                    w = T.simd.vld(w_ub[r], dist="BRC_B32")
                    ex = T.simd.vexp(T.simd.vmuls(g, T.float32(-1.0), full), full)
                    inv = T.simd.vdiv(
                        one,
                        T.simd.vadds(ex, T.float32(1.0), full),
                        full,
                        precision="exact",
                    )
                    val = T.simd.vmul(
                        T.simd.vmul(T.simd.vmul(g, inv, full), u, full), w, full
                    )
                    o = T.simd.vcvt(val, dtype, part=0)
                    T.simd.vsts(out_ub[0, 0], o, full, dist="PK_B32")
                T.dual_copy(
                    out_ub[0:1, :],
                    Act[r : r + 1, n_start : n_start + tile_o],
                    l2_cache_ctrl="NOTALLOC_CI",
                )

    return main


def _make_down_t1(
    top_k: int,
    ffn: int,
    hidden: int,
    experts: int,
    dtype: str,
    tile_m: int = 16,
    tile_n: int = 80,
    tile_k: int = 256,
    stages: int = 3,
    blocks: int = 28,
    split_bx: int = 16,
    big_cols: int = 80,
    small_cols: int = 64,
):
    mad_k = 64
    k_tiles = ffn // tile_k
    assert split_bx * big_cols + (blocks - split_bx) * small_cols == hidden
    assert tile_n >= big_cols

    @T.prim_func
    def main(
        Act: T.Tensor((top_k, ffn), dtype),
        Ids: T.Tensor((1, top_k), "int32"),
        W2: T.Tensor((experts, hidden, ffn), dtype),
        Out: T.Tensor((1, hidden), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            T.annotate_buffer_versions(
                {a_l1: stages, b_l1: stages, a_l0: 2, b_l0: 2}
            )
            col_start = (
                T.min(bx, split_bx) * big_cols
                + T.max(bx - split_bx, 0) * small_cols
            )
            cols = T.max(
                small_cols, big_cols - (bx // split_bx) * (big_cols - small_cols)
            )
            T.assume(col_start >= 0 and col_start + cols <= hidden)
            T.assume(cols > 0 and cols <= tile_n)
            for it in T.Pipelined(top_k * k_tiles, num_stages=stages):
                r = it // k_tiles
                ki = it % k_tiles
                eid = Ids[0, r]
                start = ki * tile_k
                T.assume(r >= 0 and r < top_k)
                T.assume(eid >= 0 and eid < experts)
                T.copy(
                    Act[r : r + 1, start : start + tile_k],
                    a_l1[0:1, 0:tile_k],
                )
                T.copy(
                    W2[eid, col_start : col_start + cols, start : start + tile_k],
                    b_l1[0:cols, 0:tile_k],
                )
                for ms in range(tile_k // mad_k):
                    k_slice = ms * mad_k
                    T.copy(a_l1[0:1, k_slice : k_slice + mad_k], a_l0[0:1, 0:mad_k])
                    T.copy(
                        b_l1[0:cols, k_slice : k_slice + mad_k],
                        b_l0[0:cols, 0:mad_k],
                    )
                    T.gemm(
                        a_l0[0:1, 0:mad_k],
                        b_l0[0:cols, 0:mad_k],
                        acc[0:1, 0:cols],
                        transpose_B=True,
                        clear_accum=(it == 0 and ms == 0),
                    )
            T.copy(
                acc[0:1, 0:cols],
                Out[0:1, col_start : col_start + cols],
                l2_cache_ctrl="WBH_FV",
            )

    return main


@functools.lru_cache(maxsize=4)
def _get_cube_kernels(top_k, ffn, hidden, experts, dtype):
    gate = tilelang.compile(
        _make_gate_up_t1(top_k, ffn, hidden, experts, dtype),
        target="ascend",
        out_idx=[],
    )
    down = tilelang.compile(
        _make_down_t1(top_k, ffn, hidden, experts, dtype),
        target="ascend",
        out_idx=[],
    )
    return gate, down


def run_single_token_cube(
    hidden_states,
    topk_ids,
    topk_weights,
    w_gate_up,
    w_down,
    output,
    scale: float,
):
    """Direct T=1 Cube path (b1 shape only)."""
    top_k = topk_ids.shape[1]
    experts, ffn2, hidden = w_gate_up.shape
    ffn = ffn2 // 2
    dtype = str(w_gate_up.dtype).split(".")[-1]
    gate, down = _get_cube_kernels(top_k, ffn, hidden, experts, dtype)
    activated = torch.empty((top_k, ffn), dtype=w_gate_up.dtype, device=hidden_states.device)
    gate(hidden_states, topk_ids, topk_weights, w_gate_up, activated)
    down(activated, topk_ids, w_down, output)
    if float(scale) != 1.0:
        raise ValueError("Direct T=1 Cube path expects routed_scaling_factor == 1.0")
    return output
