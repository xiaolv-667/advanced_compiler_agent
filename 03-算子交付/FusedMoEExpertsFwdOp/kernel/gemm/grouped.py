"""Grouped GEMM on Ascend 950: DeepGEMM's m-grouped and k-grouped tile walks.

Every group's rows are packed back to back, so a group starts on any row and holds
any number of them. One device-side walk decodes the group of each tile from the
group sizes, which keeps the schedule free of a host-side sync for a group count a
call only knows on the device.
"""

import functools
from typing import Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.carver.arch.driver import get_num_cube_cores

import tileops.backend
from tileops.kernels.gemm.grouped.call_spec import (
    GroupedGemmCall,
    GroupedGemmFwdInterface,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendGroupedGemmKernel"]

_DTYPE_NAMES = {torch.float16: "float16", torch.bfloat16: "bfloat16"}

# One row per served call, ``(numel, experts, n, k, transpose_a, transpose_b)``,
# with the tiles measured for it: ``(tile_m, tile_n, tile_k, stages, blocks)``.
# Under NT/NN the tile is the output tile and the K loop runs over ``k``; under TN
# the tile is the output tile over ``n`` and ``k`` and the K loop runs over the group.
_CONFIGS: dict[tuple[int, int, int, int, bool, bool], tuple[int, int, int, int, int]] = {
    # moe-fwd: 256 rows a group, so one M tile covers the whole group.
    (4096, 16, 4096, 4096, False, True): (256, 256, 256, 2, 32),
    # moe-dgrad: the same tile with the weights stored (k, n).
    (4096, 16, 4096, 4096, False, False): (256, 256, 256, 2, 32),
    # moe-wgrad: the group is the contraction, 256 rows deep; 64 keeps two L0
    # versions of both operands inside the 64 KiB they each own.
    (4096, 16, 4096, 4096, True, False): (256, 256, 64, 1, 32),
    # qwen3-30b: 64 rows a group at most, so a 64-row tile holds any group whole.
    (8, 16, 1536, 2048, False, True): (64, 256, 256, 2, 32),
    (1024, 16, 1536, 2048, False, True): (64, 256, 256, 2, 32),
    (257, 16, 1536, 2048, False, True): (64, 256, 256, 2, 32),
}


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).split(".")[-1]


def _mad_k_for(tile_m: int, tile_n: int, tile_k: int) -> int:
    """Largest MAD K slice whose one L0 operand version fits each 64 KiB L0 buffer."""
    for mad_k in (64, 32, 16):
        if tile_k % mad_k == 0 and 2 * max(tile_m, tile_n) * mad_k <= 64 * 1024:
            return mad_k
    raise ValueError(f"no MAD K slice fits L0 for tile_m={tile_m}, tile_n={tile_n}, tile_k={tile_k}")


def _l0_versions(extent: int, mad_k: int) -> int:
    """Double-buffer an L0 operand only when both of its versions fit 64 KiB."""
    return 2 if 4 * extent * mad_k <= 64 * 1024 else 1


def _m_grouped_program(
    numel: int,
    experts: int,
    n: int,
    k: int,
    trans_b: bool,
    dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
    cd_dtype: Optional[str] = None,
    reuse_b: bool = False,
):
    """Build the m-grouped walk: groups split the rows of ``a`` and ``d``.

    Tiles are taken group-major, so the cores in flight are on one group's weight
    tile and read it once from HBM. The M and N tails narrow the L1 copies, the L0
    stage and the MAD together: the accumulator only ever holds rows and columns the
    store writes, which the fixpipe takes the output pitch from.
    """
    mad_k = _mad_k_for(tile_m, tile_n, tile_k)
    n_tiles = -(-n // tile_n)
    packet_size = 4 if n_tiles % 4 == 0 else 1
    k_tiles = -(-k // tile_k)
    b_shape = (experts, n, k) if trans_b else (experts, k, n)
    if k % tile_k or tile_k % mad_k:
        raise ValueError(f"this schedule requires whole K tiles and MAD slices, got k={k}")
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")
    # A full tile_m that cannot hold two L0A versions (tile_m > 256 at mad_k=64)
    # is split into two half-M L0A stages so MTE1 and MAD still overlap.
    split_m = _l0_versions(tile_m, mad_k) == 1 and tile_m % 2 == 0
    sub_m = tile_m // 2 if split_m else tile_m

    @T.prim_func
    def main(
        A: T.Tensor((numel, k), dtype),
        B: T.Tensor(b_shape, dtype),
        Sizes: T.Tensor((experts,), "int32"),
        Offsets: T.Tensor((experts,), "int32"),
        # ``cd_dtype`` keeps the fp32 accumulator in fp32 when the caller applies a
        # fused activation (or asks for an fp32 result) after the GEMM: rounding to
        # the operand dtype first loses mantissa bits at the activation's
        # cancellation points (found on swigluoai, 2026-11-20).
        D: T.Tensor((numel, n), cd_dtype or dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            a_l0 = T.alloc_l0a((sub_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
            if split_m:
                # Two zero-origin accumulators instead of slices of one: the L0C
                # region must start at origin on its trailing axis.
                acc0 = T.alloc_l0c((sub_m, tile_n), "float32")
                acc1 = T.alloc_l0c((sub_m, tile_n), "float32")
            else:
                acc = T.alloc_l0c((tile_m, tile_n), "float32")
            T.annotate_buffer_versions(
                {
                    a_l1: stages,
                    b_l1: stages,
                    a_l0: _l0_versions(sub_m, mad_k),
                    b_l0: _l0_versions(tile_n, mad_k),
                }
            )
            total = T.alloc_var("int32", init=0)
            tile = T.alloc_var("int32", init=bx)
            group = T.alloc_var("int32", init=0)
            g_base = T.alloc_var("int32", init=0)
            g_tiles = T.alloc_var("int32")
            rem = T.alloc_var("int32")
            if reuse_b:
                hot = T.alloc_var("int32", init=0)
                # Start with the experts whose activations Gate/Up wrote last.
                hot_e = T.alloc_var("int32", init=experts)
                cold_e = T.alloc_var("int32", init=experts)
                hot_base = T.alloc_var("int32", init=0)
                hot_span = T.alloc_var("int32", init=0)
                cold_base = T.alloc_var("int32", init=0)
                cold_span = T.alloc_var("int32", init=0)
            for g in range(experts):
                total = total + T.ceildiv(Sizes[g], tile_m)
                if reuse_b:
                    if Sizes[g] > tile_m:
                        hot = hot + T.ceildiv(Sizes[g], tile_m)
            total = total * n_tiles
            if not reuse_b:
                g_tiles = T.ceildiv(Sizes[0], tile_m) * n_tiles
            while tile < total:
                if reuse_b:
                    # A proportional merge walks two monotonic queues. Both
                    # indices stay within their queues even with all-cold or
                    # all-hot routing, and each packet is consumed once.
                    packet = tile // packet_size
                    lane = tile % packet_size
                    row_tiles = total // n_tiles
                    before = packet * hot // row_tiles
                    after = (packet + 1) * hot // row_tiles
                    if after > before:
                        idx_h = before * packet_size + lane
                        while idx_h >= hot_base + hot_span:
                            hot_base = hot_base + hot_span
                            hot_e = hot_e - 1
                            hot_span = T.if_then_else(
                                Sizes[hot_e] > tile_m, T.ceildiv(Sizes[hot_e], tile_m) * n_tiles, 0
                            )
                        group = hot_e
                        rem = idx_h - hot_base
                    else:
                        idx_c = (packet - before) * packet_size + lane
                        while idx_c >= cold_base + cold_span:
                            cold_base = cold_base + cold_span
                            cold_e = cold_e - 1
                            cold_span = T.if_then_else(
                                Sizes[cold_e] > 0 and Sizes[cold_e] <= tile_m, n_tiles, 0
                            )
                        group = cold_e
                        rem = idx_c - cold_base
                    m_tiles = T.ceildiv(Sizes[group], tile_m)
                    m_tile = rem % m_tiles
                    n_tile = rem // m_tiles
                    stride_m = T.ceildiv(Sizes[group], 16 * m_tiles) * 16
                else:
                    while tile >= g_base + g_tiles:
                        g_base = g_base + g_tiles
                        group = group + 1
                        g_tiles = T.ceildiv(Sizes[group], tile_m) * n_tiles
                    rem = tile - g_base
                    m_tile = rem // n_tiles
                    n_tile = rem % n_tiles
                    stride_m = tile_m
                    m_tiles = 1
                row = Offsets[group] + m_tile * stride_m
                rows = T.min(Sizes[group] - m_tile * stride_m, stride_m)
                rows0 = T.min(rows, sub_m)
                rows1 = rows - rows0
                cols = tile_n if reuse_b else T.min(n - n_tile * tile_n, tile_n)
                n_start = n_tile * tile_n
                # State what the packed layout guarantees, so the copies are not padded.
                T.assume(group >= 0 and group < experts)
                T.assume(rows > 0)
                T.assume(rows <= tile_m)
                T.assume(row >= 0)
                T.assume(row + rows <= numel)
                T.assume(n_start >= 0 and n_start + cols <= n)
                for ki in T.Pipelined(k_tiles, num_stages=stages):
                    start = ki * tile_k
                    # Tail lanes hold whatever the previous tile left; the L0 stage below
                    # narrows the MAD to the live region, and the store uses the same one.
                    T.copy(A[row : row + rows, start : start + tile_k], a_l1[0:rows, 0:tile_k])
                    if m_tiles > 1:
                        T.copy(
                            B[group, n_start : n_start + cols, start : start + tile_k],
                            b_l1[0:cols, 0:tile_k],
                        )
                    elif trans_b:
                        T.copy(
                            B[group, n_start : n_start + cols, start : start + tile_k],
                            b_l1[0:cols, 0:tile_k],
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    else:
                        T.copy(
                            B[group, start : start + tile_k, n_start : n_start + cols],
                            b_l1[0:cols, 0:tile_k],
                            transpose=True,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    # One L1 stage feeds tile_k // mad_k MAD steps, so the MTE1 traffic
                    # and the MAD issue overlap inside a stage.
                    for m_slice in range(tile_k // mad_k):
                        k_slice = m_slice * mad_k
                        T.copy(b_l1[0:cols, k_slice : k_slice + mad_k], b_l0[0:cols, 0:mad_k])
                        if split_m:
                            # Half-M L0A stages: two 160-row versions fit 64 KiB where
                            # one 320-row tile would not, letting MTE1 and MAD overlap.
                            T.copy(a_l1[0:rows0, k_slice : k_slice + mad_k], a_l0[0:rows0, 0:mad_k])
                            T.gemm(
                                a_l0[0:rows0, 0:mad_k],
                                b_l0[0:cols, 0:mad_k],
                                acc0[0:rows0, 0:cols],
                                transpose_B=True,
                                clear_accum=ki == 0 and m_slice == 0,
                            )
                            if rows1 > 0:
                                T.copy(
                                    a_l1[sub_m : sub_m + rows1, k_slice : k_slice + mad_k],
                                    a_l0[0:rows1, 0:mad_k],
                                )
                                T.gemm(
                                    a_l0[0:rows1, 0:mad_k],
                                    b_l0[0:cols, 0:mad_k],
                                    acc1[0:rows1, 0:cols],
                                    transpose_B=True,
                                    clear_accum=ki == 0 and m_slice == 0,
                                )
                        else:
                            T.copy(a_l1[0:rows, k_slice : k_slice + mad_k], a_l0[0:rows, 0:mad_k])
                            T.gemm(
                                a_l0[0:rows, 0:mad_k],
                                b_l0[0:cols, 0:mad_k],
                                acc[0:rows, 0:cols],
                                transpose_B=True,
                                clear_accum=ki == 0 and m_slice == 0,
                            )
                if split_m:
                    T.copy(
                        acc0[0:rows0, 0:cols],
                        D[row : row + rows0, n_start : n_start + cols],
                        l2_cache_ctrl="WBH_FV",
                    )
                    if rows1 > 0:
                        T.copy(
                            acc1[0:rows1, 0:cols],
                            D[row + sub_m : row + sub_m + rows1, n_start : n_start + cols],
                            l2_cache_ctrl="WBH_FV",
                        )
                else:
                    T.copy(
                        acc[0:rows, 0:cols],
                        D[row : row + rows, n_start : n_start + cols],
                        l2_cache_ctrl="WBH_FV",
                    )
                tile = tile + blocks

    return main



def _m_grouped_program_ends(
    numel: int,
    experts: int,
    n: int,
    k: int,
    trans_b: bool,
    dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
    cd_dtype: Optional[str] = None,
    l2_b=None,
    l2_d=None,
    nmajor: bool = False,
):
    """Build the m-grouped walk: groups split the rows of ``a`` and ``d``.

    Tiles are taken group-major, so the cores in flight are on one group's weight
    tile and read it once from HBM. The M and N tails narrow the L1 copies, the L0
    stage and the MAD together: the accumulator only ever holds rows and columns the
    store writes, which the fixpipe takes the output pitch from.
    """
    mad_k = 64  # one MAD step: two L0 versions of a 256-row operand take 32 KiB each
    n_tiles = -(-n // tile_n)
    k_tiles = -(-k // tile_k)
    b_shape = (experts, n, k) if trans_b else (experts, k, n)
    if k % tile_k or tile_k % mad_k:
        raise ValueError(f"this schedule requires whole K tiles and MAD slices, got k={k}")
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")

    @T.prim_func
    def main(
        A: T.Tensor((numel, k), dtype),
        B: T.Tensor(b_shape, dtype),
        Ends: T.Tensor((experts,), "int32"),
        D: T.Tensor((numel, n), cd_dtype or dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            T.annotate_buffer_versions(
                {
                    a_l1: stages,
                    b_l1: stages,
                    a_l0: _l0_versions(tile_m, mad_k),
                    b_l0: _l0_versions(tile_n, mad_k),
                }
            )
            group = T.alloc_var("int32", init=0)
            rem = T.alloc_var("int32", init=bx)
            prev_end = T.alloc_var("int32", init=0)
            while group < experts:
                g_end = Ends[group]
                rows_total = g_end - prev_end
                tiles_g = T.ceildiv(rows_total, tile_m) * n_tiles
                if rem >= tiles_g:
                    rem = rem - tiles_g
                    prev_end = g_end
                    group = group + 1
                else:
                    if nmajor:
                        # N-major walk: the m-tiles of one expert run adjacent and
                        # share their weight tile through L2 on multi-pass experts.
                        m_tiles = T.ceildiv(rows_total, tile_m)
                        n_tile = rem // m_tiles
                        m_tile = rem % m_tiles
                    else:
                        m_tile = rem // n_tiles
                        n_tile = rem % n_tiles
                    row = prev_end + m_tile * tile_m
                    rows = T.min(rows_total - m_tile * tile_m, tile_m)
                    cols = T.min(n - n_tile * tile_n, tile_n)
                    n_start = n_tile * tile_n
                    # State what the packed layout guarantees, so the copies are not padded.
                    T.assume(group >= 0 and group < experts)
                    T.assume(rows > 0 and rows <= tile_m)
                    T.assume(row >= 0 and row + rows <= numel)
                    T.assume(n_start >= 0 and n_start + cols <= n)
                    if rows_total <= tile_m:
                        for ki in T.Pipelined(k_tiles, num_stages=stages):
                            start = ki * tile_k
                            # Tail lanes hold whatever the previous tile left; the L0 stage below
                            # narrows the MAD to the live region, and the store uses the same one.
                            T.copy(A[row : row + rows, start : start + tile_k], a_l1[0:rows, 0:tile_k])
                            if trans_b:
                                T.copy(
                                    B[group, n_start : n_start + cols, start : start + tile_k],
                                    b_l1[0:cols, 0:tile_k],
                                    l2_cache_ctrl=l2_b,
                                )
                            else:
                                T.copy(
                                    B[group, start : start + tile_k, n_start : n_start + cols],
                                    b_l1[0:cols, 0:tile_k],
                                    transpose=True,
                                    l2_cache_ctrl=l2_b,
                                )
                            # One L1 stage feeds tile_k // mad_k MAD steps, so the MTE1 traffic
                            # and the MAD issue overlap inside a stage.
                            for m_slice in range(tile_k // mad_k):
                                k_slice = m_slice * mad_k
                                T.copy(a_l1[0:rows, k_slice : k_slice + mad_k], a_l0[0:rows, 0:mad_k])
                                T.copy(b_l1[0:cols, k_slice : k_slice + mad_k], b_l0[0:cols, 0:mad_k])
                                T.gemm(
                                    a_l0[0:rows, 0:mad_k],
                                    b_l0[0:cols, 0:mad_k],
                                    acc[0:rows, 0:cols],
                                    transpose_B=True,
                                    clear_accum=ki == 0 and m_slice == 0,
                                )
                    else:
                        for ki in T.Pipelined(k_tiles, num_stages=stages):
                            start = ki * tile_k
                            # Tail lanes hold whatever the previous tile left; the L0 stage below
                            # narrows the MAD to the live region, and the store uses the same one.
                            T.copy(A[row : row + rows, start : start + tile_k], a_l1[0:rows, 0:tile_k])
                            if trans_b:
                                T.copy(
                                    B[group, n_start : n_start + cols, start : start + tile_k],
                                    b_l1[0:cols, 0:tile_k],
                                )
                            else:
                                T.copy(
                                    B[group, start : start + tile_k, n_start : n_start + cols],
                                    b_l1[0:cols, 0:tile_k],
                                    transpose=True,
                                )
                            # One L1 stage feeds tile_k // mad_k MAD steps, so the MTE1 traffic
                            # and the MAD issue overlap inside a stage.
                            for m_slice in range(tile_k // mad_k):
                                k_slice = m_slice * mad_k
                                T.copy(a_l1[0:rows, k_slice : k_slice + mad_k], a_l0[0:rows, 0:mad_k])
                                T.copy(b_l1[0:cols, k_slice : k_slice + mad_k], b_l0[0:cols, 0:mad_k])
                                T.gemm(
                                    a_l0[0:rows, 0:mad_k],
                                    b_l0[0:cols, 0:mad_k],
                                    acc[0:rows, 0:cols],
                                    transpose_B=True,
                                    clear_accum=ki == 0 and m_slice == 0,
                                )
                    T.copy(
                        acc[0:rows, 0:cols],
                        D[row : row + rows, n_start : n_start + cols],
                        l2_cache_ctrl=l2_d,
                    )
                    rem = rem + blocks

    return main


def _m_grouped_program_bias_full(
    numel: int,
    experts: int,
    n: int,
    k: int,
    trans_b: bool,
    dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
    cd_dtype: Optional[str] = None,
):
    """M-grouped walk with the expert bias added before the output store.

    This variant is selected only when every group holds exactly ``tile_m`` rows,
    so the M-split dual copy can move a whole tile and no row tail is possible.
    The FP32 accumulator is copied to UB, bias is added in FP32, and the result
    is cast and stored by the same kernel.
    """
    mad_k = _mad_k_for(tile_m, tile_n, tile_k)
    n_tiles = -(-n // tile_n)
    k_tiles = -(-k // tile_k)
    b_shape = (experts, n, k) if trans_b else (experts, k, n)
    out_dtype = cd_dtype or dtype
    if k % tile_k or tile_k % mad_k:
        raise ValueError(f"this schedule requires whole K tiles and MAD slices, got k={k}")
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")

    @T.prim_func
    def main(
        A: T.Tensor((numel, k), dtype),
        B: T.Tensor(b_shape, dtype),
        Sizes: T.Tensor((experts,), "int32"),
        Offsets: T.Tensor((experts,), "int32"),
        Bias: T.Tensor((experts, n), dtype),
        D: T.Tensor((numel, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            c_ub = T.alloc_shared((tile_m // 2, tile_n), "float32")
            d_ub = T.alloc_shared((tile_m // 2, tile_n), out_dtype)
            bias_ub = T.alloc_shared((tile_n,), dtype)
            T.annotate_buffer_versions(
                {
                    a_l1: stages,
                    b_l1: stages,
                    a_l0: _l0_versions(tile_m, mad_k),
                    b_l0: _l0_versions(tile_n, mad_k),
                }
            )
            total = T.alloc_var("int32", init=0)
            tile = T.alloc_var("int32", init=bx)
            group = T.alloc_var("int32", init=0)
            g_base = T.alloc_var("int32", init=0)
            g_tiles = T.alloc_var("int32")
            rem = T.alloc_var("int32")
            for g in range(experts):
                total = total + T.ceildiv(Sizes[g], tile_m)
            total = total * n_tiles
            # Monotonic group cursor (same as _m_grouped_program): avoid an
            # experts-wide Sizes scan from global memory on every tile.
            g_tiles = T.ceildiv(Sizes[0], tile_m) * n_tiles
            while tile < total:
                while tile >= g_base + g_tiles:
                    g_base = g_base + g_tiles
                    group = group + 1
                    g_tiles = T.ceildiv(Sizes[group], tile_m) * n_tiles
                rem = tile - g_base
                m_tile = rem // n_tiles
                n_tile = rem % n_tiles
                row = Offsets[group] + m_tile * tile_m
                n_start = n_tile * tile_n
                T.assume(group >= 0 and group < experts)
                T.assume(row >= 0 and row + tile_m <= numel)
                T.assume(n_start >= 0 and n_start + tile_n <= n)
                for ki in T.Pipelined(k_tiles, num_stages=stages):
                    start = ki * tile_k
                    T.copy(A[row : row + tile_m, start : start + tile_k], a_l1)
                    if trans_b:
                        T.copy(
                            B[group, n_start : n_start + tile_n, start : start + tile_k],
                            b_l1,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    else:
                        T.copy(
                            B[group, start : start + tile_k, n_start : n_start + tile_n],
                            b_l1,
                            transpose=True,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    for m_slice in range(tile_k // mad_k):
                        k_slice = m_slice * mad_k
                        T.copy(a_l1[0:tile_m, k_slice : k_slice + mad_k], a_l0)
                        T.copy(b_l1[0:tile_n, k_slice : k_slice + mad_k], b_l0)
                        T.gemm(
                            a_l0,
                            b_l0,
                            acc,
                            transpose_B=True,
                            clear_accum=ki == 0 and m_slice == 0,
                        )
                T.dual_copy(acc, c_ub)
                T.copy(Bias[group, n_start : n_start + tile_n], bias_ub)
                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    chunks = (tile_n + 63) // 64
                    for i in T.serial(tile_m // 2):
                        for chunk in T.serial(chunks):
                            j0 = chunk * 64
                            valid_cols = T.min(64, tile_n - j0)
                            mask = T.simd.update_mask(valid_cols, 32)
                            cv = T.simd.vld(c_ub[i, j0])
                            if dtype == "float32":
                                bv = T.simd.vld(bias_ub[j0])
                            else:
                                bv = T.simd.vcvt(
                                    T.simd.vld(bias_ub[j0], dist="UNPK_B16"),
                                    "float32",
                                    part=0,
                                )
                            sv = T.simd.vadd(cv, bv, mask)
                            if out_dtype == "float32":
                                T.simd.vsts(d_ub[i, j0], sv, mask)
                            else:
                                T.simd.vsts(
                                    d_ub[i, j0], T.simd.vcvt(sv, out_dtype), mask,
                                    dist="PK_B32", extent=64,
                                )
                T.dual_copy(d_ub, D[row : row + tile_m, n_start : n_start + tile_n])
                tile = tile + blocks

    return main

def _m_grouped_program_swigluoai_full(
    numel: int,
    experts: int,
    n: int,
    k: int,
    trans_b: bool,
    dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
):
    """M-grouped walk with bias + swigluoai fused into the output epilogue.

    Requires every group to hold exactly ``tile_m`` rows and an even ``tile_n``
    so each N tile carries complete interleaved gate/up pairs.  The FP32
    accumulator goes to UB; bias is added and the activation is computed by a
    64-lane SIMD VF, and only the bf16 result is written out (no fp32 plane).
    """
    mad_k = _mad_k_for(tile_m, tile_n, tile_k)
    if n % 2 or tile_n % 2:
        raise ValueError("swigluoai epilogue requires even n and tile_n")
    n_out = n // 2
    tile_out = tile_n // 2
    if n_out % tile_out:
        raise ValueError("tile_out must divide n_out")
    n_tiles = n // tile_n
    k_tiles = -(-k // tile_k)
    b_shape = (experts, n, k) if trans_b else (experts, k, n)
    if k % tile_k or tile_k % mad_k:
        raise ValueError(f"this schedule requires whole K tiles and MAD slices, got k={k}")
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")

    @T.prim_func
    def main(
        A: T.Tensor((numel, k), dtype),
        B: T.Tensor(b_shape, dtype),
        Sizes: T.Tensor((experts,), "int32"),
        Offsets: T.Tensor((experts,), "int32"),
        Bias: T.Tensor((experts, n), dtype),
        D: T.Tensor((numel, n_out), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            c_ub = T.alloc_shared((tile_m // 2, tile_n + 64), "float32")
            d_ub = T.alloc_shared((tile_m // 2, tile_out + 64), dtype)
            bias_ub = T.alloc_shared((tile_n + 64,), dtype)
            T.annotate_buffer_versions(
                {
                    a_l1: stages,
                    b_l1: stages,
                    a_l0: _l0_versions(tile_m, mad_k),
                    b_l0: _l0_versions(tile_n, mad_k),
                }
            )
            total = T.alloc_var("int32", init=0)
            tile = T.alloc_var("int32", init=bx)
            group = T.alloc_var("int32", init=0)
            g_base = T.alloc_var("int32", init=0)
            g_tiles = T.alloc_var("int32")
            rem = T.alloc_var("int32")
            for g in range(experts):
                total = total + T.ceildiv(Sizes[g], tile_m)
            total = total * n_tiles
            # Monotonic group cursor (same as _m_grouped_program): avoid an
            # experts-wide Sizes scan from global memory on every tile.
            g_tiles = T.ceildiv(Sizes[0], tile_m) * n_tiles
            while tile < total:
                while tile >= g_base + g_tiles:
                    g_base = g_base + g_tiles
                    group = group + 1
                    g_tiles = T.ceildiv(Sizes[group], tile_m) * n_tiles
                rem = tile - g_base
                m_tile = rem // n_tiles
                n_tile = rem % n_tiles
                row = Offsets[group] + m_tile * tile_m
                n_start = n_tile * tile_n
                out_start = n_tile * tile_out
                T.assume(group >= 0 and group < experts)
                T.assume(row >= 0 and row + tile_m <= numel)
                T.assume(n_start >= 0 and n_start + tile_n <= n)
                T.assume(out_start >= 0 and out_start + tile_out <= n_out)
                for ki in T.Pipelined(k_tiles, num_stages=stages):
                    start = ki * tile_k
                    T.copy(A[row : row + tile_m, start : start + tile_k], a_l1)
                    if trans_b:
                        T.copy(
                            B[group, n_start : n_start + tile_n, start : start + tile_k],
                            b_l1,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    else:
                        T.copy(
                            B[group, start : start + tile_k, n_start : n_start + tile_n],
                            b_l1,
                            transpose=True,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    for m_slice in range(tile_k // mad_k):
                        k_slice = m_slice * mad_k
                        T.copy(a_l1[0:tile_m, k_slice : k_slice + mad_k], a_l0)
                        T.copy(b_l1[0:tile_n, k_slice : k_slice + mad_k], b_l0)
                        T.gemm(
                            a_l0,
                            b_l0,
                            acc,
                            transpose_B=True,
                            clear_accum=ki == 0 and m_slice == 0,
                        )
                T.dual_copy(acc, c_ub[:, 0:tile_n])
                T.copy(Bias[group, n_start : n_start + tile_n], bias_ub[0:tile_n])
                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    one = T.simd.vdup(T.float32(1.0), "float32", full)
                    chunks = (tile_out + 63) // 64
                    for i in T.serial(tile_m // 2):
                        for chunk in T.serial(chunks):
                            j0 = chunk * 64
                            r0 = T.min(64, tile_out - j0)
                            mask = T.simd.update_mask(r0, 32)
                            gate, up = T.simd.vld2(c_ub[i, 2 * j0], dist="DINTLV_B32")
                            bpack = T.simd.vld(bias_ub[2 * j0])
                            bg = T.simd.vcvt(bpack, "float32", part=0)
                            bu = T.simd.vcvt(bpack, "float32", part=1)
                            gate = T.simd.vadd(gate, bg, mask)
                            up = T.simd.vadd(up, bu, mask)
                            gc = T.simd.vmins(gate, T.float32(7.0), mask)
                            uc = T.simd.vadds(
                                T.simd.vmaxs(
                                    T.simd.vmins(up, T.float32(7.0), mask),
                                    T.float32(-7.0),
                                    mask,
                                ),
                                T.float32(1.0),
                                mask,
                            )
                            ex = T.simd.vexp(T.simd.vmuls(gc, T.float32(-1.702), mask), mask)
                            den = T.simd.vadds(ex, T.float32(1.0), mask)
                            sig = T.simd.vdiv(one, den, mask, precision="exact")
                            val = T.simd.vmul(T.simd.vmul(gc, sig, mask), uc, mask)
                            val16 = T.simd.vcvt(val, dtype)
                            T.simd.vsts(d_ub[i, j0], val16, mask, dist="PK_B32", extent=64)
                T.dual_copy(
                    d_ub[:, 0:tile_out],
                    D[row : row + tile_m, out_start : out_start + tile_out],
                )
                tile = tile + blocks

    return main


def _m_grouped_program_swigluoai_tail(
    numel: int,
    experts: int,
    n: int,
    k: int,
    trans_b: bool,
    dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
):
    """Ragged-row M-grouped walk with bias + swigluoai fused into the tail.

    Groups may end at any row count ``rows <= tile_m``.  The L0C tile is
    N-split across the two AIVs so each vector core owns half the columns for
    every live row; the bias is loaded with the same split and the output UB
    region is stored with a runtime row extent, so only the live rows are
    written.  Only the activation result is written to HBM (no fp32 plane).
    """
    mad_k = _mad_k_for(tile_m, tile_n, tile_k)
    if n % 2 or tile_n % 4:
        raise ValueError("swigluoai tail requires even n and tile_n divisible by 4")
    n_out = n // 2
    tile_out = tile_n // 2
    if n_out % tile_out:
        raise ValueError("tile_out must divide n_out")
    n_tiles = n // tile_n
    k_tiles = -(-k // tile_k)
    b_shape = (experts, n, k) if trans_b else (experts, k, n)
    if k % tile_k or tile_k % mad_k:
        raise ValueError(f"this schedule requires whole K tiles and MAD slices, got k={k}")
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")

    prefill = (dtype == "bfloat16" and experts in (32, 128) and numel == 128 * experts
               and (n, k, tile_m, tile_n, tile_k) == (5760, 2880, 160, 384, 192))
    # Split the L0B tile into disjoint 32 and 16 KiB allocations.
    n0 = 256 if prefill else tile_n
    triple = prefill and stages == 2
    # Finish the first two 28-expert down-projection groups last.
    # Only gate traversal changes. All route offsets and accumulation orders stay intact.
    pivot = 56 if triple and experts == 128 else 0
    balance = triple and experts == 32 and blocks == 28
    # 256 would be inferred as twice the 128-column tail by dual_copy.
    pad = 80 if prefill else 64

    @T.prim_func
    def main(
        A: T.Tensor((numel, k), dtype),
        B: T.Tensor(b_shape, dtype),
        Ends: T.Tensor((experts,), "int32"),
        Bias: T.Tensor((experts, n), dtype),
        D: T.Tensor((numel, n_out), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            # One 576-wide A burst serves three consecutive 192-wide B blocks.
            a_l1 = T.alloc_l1((tile_m, 3 * tile_k if triple else tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((n0, mad_k), dtype)
            acc = T.alloc_l0c((tile_m, n0), "float32")
            if prefill:
                b_tail = T.alloc_l0b((128, mad_k), dtype)
                acc_tail = T.alloc_l0c((tile_m, 128), "float32")
                T.annotate_buffer_versions({b_tail: 1})
            half_n = tile_n // 2
            local_out = tile_n // 4
            c_ub = T.alloc_shared((tile_m, half_n + pad), "float32")
            d_ub = T.alloc_shared((tile_m, local_out + 64), dtype)
            bias_ub = T.alloc_shared((1, half_n + pad), dtype)
            T.annotate_buffer_versions(
                {
                    a_l1: 1 if triple else stages,
                    b_l1: stages,
                    a_l0: _l0_versions(tile_m, mad_k),
                    b_l0: _l0_versions(tile_n, mad_k),
                }
            )
            total = T.alloc_var("int32", init=0)
            tile = T.alloc_var("int32", init=bx)
            group = T.alloc_var("int32", init=pivot)
            g_base = T.alloc_var("int32", init=0)
            g_tiles = T.alloc_var("int32")
            rem = T.alloc_var("int32")
            for g in range(experts):
                g_start = T.if_then_else(g == 0, T.int32(0), Ends[g - 1])
                total = total + T.ceildiv(Ends[g] - g_start, tile_m)
            total = total * n_tiles
            if pivot:
                g_tiles = T.ceildiv(Ends[pivot] - Ends[pivot - 1], tile_m) * n_tiles
            else:
                g_tiles = T.ceildiv(Ends[0], tile_m) * n_tiles
            # Four 15-tile groups leave only four cores in the last wave.
            # Per group 3 x 384 + 18 x 256 = 5760, with 84 tasks over 28 cores.
            cut = total - 4 * n_tiles
            while tile < total + (24 if balance else 0):
                if balance:
                    ordinal = T.if_then_else(tile < cut, tile, cut + ((tile - cut) // 21) * n_tiles)
                else:
                    ordinal = tile
                while ordinal >= g_base + g_tiles:
                    g_base = g_base + g_tiles
                    if pivot:
                        group = (group + 1) % experts
                    else:
                        group = group + 1
                    prev_g = T.if_then_else(group == 0, T.int32(0), Ends[group - 1])
                    g_tiles = T.ceildiv(Ends[group] - prev_g, tile_m) * n_tiles
                rem = ordinal - g_base
                m_tile = rem // n_tiles
                n_tile = rem % n_tiles
                start_g = T.if_then_else(group == 0, T.int32(0), Ends[group - 1])
                row = start_g + m_tile * tile_m
                rows = T.min(Ends[group] - row, tile_m)
                if balance:
                    lane = (tile - cut) % 21
                    n_start = T.if_then_else(tile < cut, n_tile * tile_n, lane * 256 + T.min(lane, 3) * 128)
                    wide = (tile < cut) | (lane < 3)
                    width = T.if_then_else(wide, 384, 256)
                    out_start = n_start // 2
                else:
                    n_start = n_tile * tile_n
                    out_start = n_tile * tile_out
                    wide = True
                    width = tile_n
                T.assume(group >= 0 and group < experts)
                # Keep the DMA bounds separate so the Ascend padding pass proves each one.
                T.assume(rows > 0)
                T.assume(row >= 0)
                T.assume(rows <= tile_m)
                T.assume(row + rows <= numel)
                T.assume(n_start >= 0 and n_start + width <= n)
                T.assume(out_start >= 0 and out_start + width // 2 <= n_out)
                for ki in T.Pipelined(k_tiles, num_stages=stages):
                    start = ki * tile_k
                    if triple:
                        if ki % 3 == 0:
                            T.assume(start + 3 * tile_k <= k)
                            T.copy(A[row : row + rows, start : start + 3 * tile_k], a_l1[0:rows, :])
                    else:
                        T.copy(A[row : row + rows, start : start + tile_k], a_l1[0:rows, 0:tile_k])
                    if balance and trans_b:
                        if wide:
                            T.assume(n_start >= 0 and n_start + 384 <= n)
                            T.copy(B[group, n_start:n_start+384, start:start+tile_k], b_l1, l2_cache_ctrl="NOTALLOC_KEEP")
                        else:
                            T.assume(n_start >= 0 and n_start + 256 <= n)
                            T.copy(B[group, n_start:n_start+256, start:start+tile_k], b_l1[:256, :], l2_cache_ctrl="NOTALLOC_KEEP")
                    elif trans_b:
                        T.copy(
                            B[group, n_start : n_start + width, start : start + tile_k],
                            b_l1[0:width, 0:tile_k],
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    else:
                        T.copy(
                            B[group, start : start + tile_k, n_start : n_start + width],
                            b_l1[0:width, 0:tile_k],
                            transpose=True,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    for m_slice in range(tile_k // mad_k):
                        k_slice = m_slice * mad_k
                        pos = ki % 3 * tile_k + k_slice if triple else k_slice
                        T.copy(a_l1[0:rows, pos : pos + mad_k], a_l0[0:rows, 0:mad_k])
                        T.copy(b_l1[0:n0, k_slice : k_slice + mad_k], b_l0[0:n0, 0:mad_k])
                        T.gemm(
                            a_l0[0:rows, 0:mad_k],
                            b_l0[0:n0, 0:mad_k],
                            acc[0:rows, 0:n0],
                            transpose_B=True,
                            clear_accum=ki == 0 and m_slice == 0,
                        )
                        if prefill and wide:
                            T.copy(b_l1[n0:tile_n, k_slice : k_slice + mad_k], b_tail)
                            T.gemm(
                                a_l0[0:rows, 0:mad_k], b_tail, acc_tail[0:rows, :],
                                transpose_B=True, clear_accum=ki == 0 and m_slice == 0,
                            )
                # Each AIV receives 128 columns from the first accumulator and
                # 64 from the second. Split bias and output at the same seam.
                T.dual_copy(acc[0:rows, :], c_ub[0:rows, 0:n0//2])
                T.dual_copy(Bias[group : group + 1, n_start : n_start + n0], bias_ub[0:1, 0:n0//2])
                if prefill and wide:
                    T.dual_copy(acc_tail[0:rows, :], c_ub[0:rows, 128:192])
                    T.dual_copy(Bias[group : group + 1, n_start + n0 : n_start + tile_n], bias_ub[0:1, 128:192])
                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    one = T.simd.vdup(T.float32(1.0), "float32", full)
                    chunks = (width // 4 + 63) // 64
                    for i in T.serial(rows):
                        for chunk in T.serial(chunks):
                            j0 = chunk * 64
                            r0 = T.min(64, width // 4 - j0)
                            mask = T.simd.update_mask(r0, 32)
                            gate, up = T.simd.vld2(c_ub[i, 2 * j0], dist="DINTLV_B32")
                            bpack = T.simd.vld(bias_ub[0, 2 * j0])
                            bg = T.simd.vcvt(bpack, "float32", part=0)
                            bu = T.simd.vcvt(bpack, "float32", part=1)
                            gate = T.simd.vadd(gate, bg, mask)
                            up = T.simd.vadd(up, bu, mask)
                            gc = T.simd.vmins(gate, T.float32(7.0), mask)
                            uc = T.simd.vadds(
                                T.simd.vmaxs(
                                    T.simd.vmins(up, T.float32(7.0), mask),
                                    T.float32(-7.0),
                                    mask,
                                ),
                                T.float32(1.0),
                                mask,
                            )
                            ex = T.simd.vexp(T.simd.vmuls(gc, T.float32(-1.702), mask), mask)
                            den = T.simd.vadds(ex, T.float32(1.0), mask)
                            sig = T.simd.vdiv(one, den, mask, precision="exact")
                            val = T.simd.vmul(T.simd.vmul(gc, sig, mask), uc, mask)
                            val16 = T.simd.vcvt(val, dtype)
                            T.simd.vsts(d_ub[i, j0], val16, mask, dist="PK_B32", extent=64)
                T.dual_copy(
                    d_ub[0:rows, 0:n0//4],
                    D[row : row + rows, out_start : out_start + n0//2],
                    l2_cache_ctrl="WBH_FV",
                )
                if prefill and wide:
                    T.dual_copy(
                        d_ub[0:rows, 64:96],
                        D[row : row + rows, out_start + 128 : out_start + tile_out],
                        l2_cache_ctrl="WBH_FV",
                    )
                tile = tile + blocks

    return main


def _m_grouped_program_bias_tail(
    numel: int,
    experts: int,
    n: int,
    k: int,
    trans_b: bool,
    dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
    cd_dtype: Optional[str] = None,
):
    """Ragged-row M-grouped walk with the expert bias fused into the tail."""
    mad_k = _mad_k_for(tile_m, tile_n, tile_k)
    n_tiles = -(-n // tile_n)
    k_tiles = -(-k // tile_k)
    b_shape = (experts, n, k) if trans_b else (experts, k, n)
    out_dtype = cd_dtype or dtype
    if k % tile_k or tile_k % mad_k:
        raise ValueError(f"this schedule requires whole K tiles and MAD slices, got k={k}")
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")

    @T.prim_func
    def main(
        A: T.Tensor((numel, k), dtype),
        B: T.Tensor(b_shape, dtype),
        Sizes: T.Tensor((experts,), "int32"),
        Offsets: T.Tensor((experts,), "int32"),
        Bias: T.Tensor((experts, n), dtype),
        D: T.Tensor((numel, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            half_n = tile_n // 2
            c_ub = T.alloc_shared((tile_m, half_n + 64), "float32")
            d_ub = T.alloc_shared((tile_m, half_n + 64), out_dtype)
            bias_ub = T.alloc_shared((1, half_n + 64), dtype)
            T.annotate_buffer_versions(
                {
                    a_l1: stages,
                    b_l1: stages,
                    a_l0: _l0_versions(tile_m, mad_k),
                    b_l0: _l0_versions(tile_n, mad_k),
                }
            )
            total = T.alloc_var("int32", init=0)
            tile = T.alloc_var("int32", init=bx)
            group = T.alloc_var("int32", init=0)
            g_base = T.alloc_var("int32", init=0)
            g_tiles = T.alloc_var("int32")
            rem = T.alloc_var("int32")
            for g in range(experts):
                total = total + T.ceildiv(Sizes[g], tile_m)
            total = total * n_tiles
            # Monotonic group cursor (same as _m_grouped_program): avoid an
            # experts-wide Sizes scan from global memory on every tile.
            g_tiles = T.ceildiv(Sizes[0], tile_m) * n_tiles
            while tile < total:
                while tile >= g_base + g_tiles:
                    g_base = g_base + g_tiles
                    group = group + 1
                    g_tiles = T.ceildiv(Sizes[group], tile_m) * n_tiles
                rem = tile - g_base
                m_tile = rem // n_tiles
                n_tile = rem % n_tiles
                row = Offsets[group] + m_tile * tile_m
                rows = T.min(Sizes[group] - m_tile * tile_m, tile_m)
                n_start = n_tile * tile_n
                T.assume(group >= 0 and group < experts)
                T.assume(rows > 0 and row >= 0 and row + rows <= numel)
                T.assume(n_start >= 0 and n_start + tile_n <= n)
                for ki in T.Pipelined(k_tiles, num_stages=stages):
                    start = ki * tile_k
                    T.copy(A[row : row + rows, start : start + tile_k], a_l1[0:rows, 0:tile_k])
                    if trans_b:
                        T.copy(
                            B[group, n_start : n_start + tile_n, start : start + tile_k],
                            b_l1[0:tile_n, 0:tile_k],
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    else:
                        T.copy(
                            B[group, start : start + tile_k, n_start : n_start + tile_n],
                            b_l1[0:tile_n, 0:tile_k],
                            transpose=True,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    for m_slice in range(tile_k // mad_k):
                        k_slice = m_slice * mad_k
                        T.copy(a_l1[0:rows, k_slice : k_slice + mad_k], a_l0[0:rows, 0:mad_k])
                        T.copy(b_l1[0:tile_n, k_slice : k_slice + mad_k], b_l0[0:tile_n, 0:mad_k])
                        T.gemm(
                            a_l0[0:rows, 0:mad_k],
                            b_l0[0:tile_n, 0:mad_k],
                            acc[0:rows, 0:tile_n],
                            transpose_B=True,
                            clear_accum=ki == 0 and m_slice == 0,
                        )
                T.dual_copy(acc[0:rows, 0:tile_n], c_ub[0:rows, 0:half_n])
                T.dual_copy(Bias[group : group + 1, n_start : n_start + tile_n], bias_ub[0:1, 0:half_n])
                with T.SimdVF():
                    full = T.simd.pset(32, "PAT_ALL")
                    chunks = (half_n + 63) // 64
                    for i in T.serial(rows):
                        for chunk in T.serial(chunks):
                            j0 = chunk * 64
                            valid_cols = T.min(64, half_n - j0)
                            mask = T.simd.update_mask(valid_cols, 32)
                            cv = T.simd.vld(c_ub[i, j0])
                            if dtype == "float32":
                                bv = T.simd.vld(bias_ub[0, j0])
                            else:
                                bv = T.simd.vcvt(
                                    T.simd.vld(bias_ub[0, j0], dist="UNPK_B16"),
                                    "float32",
                                    part=0,
                                )
                            sv = T.simd.vadd(cv, bv, mask)
                            if out_dtype == "float32":
                                T.simd.vsts(d_ub[i, j0], sv, mask)
                            else:
                                T.simd.vsts(
                                    d_ub[i, j0], T.simd.vcvt(sv, out_dtype), mask,
                                    dist="PK_B32", extent=64,
                                )
                T.dual_copy(
                    d_ub[0:rows, 0:half_n],
                    D[row : row + rows, n_start : n_start + tile_n],
                )
                tile = tile + blocks

    return main


def _m_grouped_program_silu_tail(
    numel: int,
    experts: int,
    n: int,
    k: int,
    trans_b: bool,
    dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
    reuse_b: bool = False,
):
    """Ragged-row grouped GEMM with stacked-gate silu_and_mul fused in the tail.

    ``B`` holds the gate and up rows stacked (``n = 2 * n_out``).  Each output
    tile computes gate and up accumulators for ``tile_o`` columns (two L0C
    tiles), splits each N-wise across the two AIVs, stages the gate in bf16/fp16
    so one UB fp32 buffer can be reused for the up half, and writes only
    ``silu(gate) * up`` in operand dtype.  ``tile_o <= 128`` and
    ``8 * tile_m * tile_o <= 256 KiB`` keep both L0C tiles and UB inside limits.
    """
    mad_k = _mad_k_for(tile_m, tile_n, tile_k)
    if n % 2:
        raise ValueError("silu_and_mul requires even n")
    n_out = n // 2
    tile_o = next(
        (
            t
            for t in (128, 96, 64, 32)
            if t <= tile_n
            and n_out % t == 0
            and 8 * tile_m * t <= 256 * 1024
            and 2 * (tile_m + 2 * t) * tile_k * stages <= 512 * 1024
        ),
        None,
    )
    if tile_o is None:
        raise ValueError("no tile_o fits silu tail")
    local_out = tile_o // 2
    if local_out > 64 or local_out % 16:
        raise ValueError("silu tail requires local_out <= 64 and multiple of 16")
    n_tiles = n_out // tile_o
    # Mix bandwidth-limited single-pass experts with compute-heavy experts.
    # Packet boundaries must divide each M tile's full width.
    packet_size = 8 if n_tiles % 8 == 0 else 1
    k_tiles = -(-k // tile_k)
    b_shape = (experts, n, k) if trans_b else (experts, k, n)
    if k % tile_k or tile_k % mad_k:
        raise ValueError(f"this schedule requires whole K tiles and MAD slices, got k={k}")
    if 4 * tile_m * tile_o * 2 > 256 * 1024:
        raise ValueError("two FP32 accumulators exceed the 256 KiB L0C capacity")
    if 2 * (tile_m + 2 * tile_o) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    # Half-M L0A split: four zero-origin accumulators (gate/up x two M halves)
    # use the same L0C bytes as two full-height ones and let L0A double-buffer
    # when tile_m=320 (two 160-row versions fit 64 KiB).
    split_m = _l0_versions(tile_m, mad_k) == 1 and tile_m % 2 == 0
    sub_m = tile_m // 2 if split_m else tile_m

    @T.prim_func
    def main(
        A: T.Tensor((numel, k), dtype),
        B: T.Tensor(b_shape, dtype),
        Sizes: T.Tensor((experts,), "int32"),
        Offsets: T.Tensor((experts,), "int32"),
        D: T.Tensor((numel, n_out), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            bg_l1 = T.alloc_l1((tile_o, tile_k), dtype)
            bu_l1 = T.alloc_l1((tile_o, tile_k), dtype)
            a_l0 = T.alloc_l0a((sub_m, mad_k), dtype)
            bg_l0 = T.alloc_l0b((tile_o, mad_k), dtype)
            bu_l0 = T.alloc_l0b((tile_o, mad_k), dtype)
            if split_m:
                acc_g0 = T.alloc_l0c((sub_m, tile_o), "float32")
                acc_u0 = T.alloc_l0c((sub_m, tile_o), "float32")
                acc_g1 = T.alloc_l0c((sub_m, tile_o), "float32")
                acc_u1 = T.alloc_l0c((sub_m, tile_o), "float32")
            else:
                acc_g = T.alloc_l0c((tile_m, tile_o), "float32")
                acc_u = T.alloc_l0c((tile_m, tile_o), "float32")
            c_ub = T.alloc_shared((tile_m, 128), "float32")
            g_ub = T.alloc_shared((tile_m, 64), dtype)
            d_ub = T.alloc_shared((tile_m, 64), dtype)
            T.annotate_buffer_versions(
                {
                    a_l1: stages,
                    bg_l1: stages,
                    bu_l1: stages,
                    a_l0: _l0_versions(sub_m, mad_k),
                    bg_l0: _l0_versions(tile_o, mad_k),
                    bu_l0: _l0_versions(tile_o, mad_k),
                }
            )
            total = T.alloc_var("int32", init=0)
            tile = T.alloc_var("int32", init=bx)
            group = T.alloc_var("int32", init=0)
            g_base = T.alloc_var("int32", init=0)
            g_tiles = T.alloc_var("int32")
            rem = T.alloc_var("int32")
            if reuse_b:
                hot = T.alloc_var("int32", init=0)
                hot_e = T.alloc_var("int32", init=-1)
                cold_e = T.alloc_var("int32", init=-1)
                hot_base = T.alloc_var("int32", init=0)
                hot_span = T.alloc_var("int32", init=0)
                cold_base = T.alloc_var("int32", init=0)
                cold_span = T.alloc_var("int32", init=0)
            for g in range(experts):
                total = total + T.ceildiv(Sizes[g], tile_m)
                if reuse_b:
                    if Sizes[g] > tile_m:
                        hot = hot + T.ceildiv(Sizes[g], tile_m)
            total = total * n_tiles
            if not reuse_b:
                g_tiles = T.ceildiv(Sizes[0], tile_m) * n_tiles
            while tile < total:
                if reuse_b:
                    # A proportional merge walks two monotonic queues. Both
                    # indices stay within their queues even with all-cold or
                    # all-hot routing, and each packet is consumed once.
                    packet = tile // packet_size
                    lane = tile % packet_size
                    row_tiles = total // n_tiles
                    before = packet * hot // row_tiles
                    after = (packet + 1) * hot // row_tiles
                    if after > before:
                        idx_h = before * packet_size + lane
                        while idx_h >= hot_base + hot_span:
                            hot_base = hot_base + hot_span
                            hot_e = hot_e + 1
                            hot_span = T.if_then_else(
                                Sizes[hot_e] > tile_m, T.ceildiv(Sizes[hot_e], tile_m) * n_tiles, 0
                            )
                        group = hot_e
                        rem = idx_h - hot_base
                    else:
                        idx_c = (packet - before) * packet_size + lane
                        while idx_c >= cold_base + cold_span:
                            cold_base = cold_base + cold_span
                            cold_e = cold_e + 1
                            cold_span = T.if_then_else(
                                Sizes[cold_e] > 0 and Sizes[cold_e] <= tile_m, n_tiles, 0
                            )
                        group = cold_e
                        rem = idx_c - cold_base
                    m_tiles = T.ceildiv(Sizes[group], tile_m)
                    m_tile = rem % m_tiles
                    n_tile = rem // m_tiles
                    stride_m = T.ceildiv(Sizes[group], 16 * m_tiles) * 16
                else:
                    while tile >= g_base + g_tiles:
                        g_base = g_base + g_tiles
                        group = group + 1
                        g_tiles = T.ceildiv(Sizes[group], tile_m) * n_tiles
                    rem = tile - g_base
                    m_tile = rem // n_tiles
                    n_tile = rem % n_tiles
                    stride_m = tile_m
                    m_tiles = 1
                row = Offsets[group] + m_tile * stride_m
                rows = T.min(Sizes[group] - m_tile * stride_m, stride_m)
                rows0 = T.min(rows, sub_m)
                rows1 = rows - rows0
                col_start = n_tile * tile_o
                T.assume(group >= 0 and group < experts)
                T.assume(rows > 0)
                T.assume(rows <= tile_m)
                T.assume(row >= 0)
                T.assume(row + rows <= numel)
                T.assume(col_start >= 0 and col_start + tile_o <= n_out)
                for ki in T.Pipelined(k_tiles, num_stages=stages):
                    start = ki * tile_k
                    T.copy(A[row : row + rows, start : start + tile_k], a_l1[0:rows, 0:tile_k])
                    if trans_b:
                        # m_tiles is already computed outside the K pipeline.
                        if m_tiles > 1:
                            T.copy(
                                B[group, col_start : col_start + tile_o, start : start + tile_k],
                                bg_l1[0:tile_o, 0:tile_k],
                            )
                            T.copy(
                                B[
                                    group,
                                    n_out + col_start : n_out + col_start + tile_o,
                                    start : start + tile_k,
                                ],
                                bu_l1[0:tile_o, 0:tile_k],
                            )
                        else:
                            T.copy(
                                B[group, col_start : col_start + tile_o, start : start + tile_k],
                                bg_l1[0:tile_o, 0:tile_k],
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                            T.copy(
                                B[
                                    group,
                                    n_out + col_start : n_out + col_start + tile_o,
                                    start : start + tile_k,
                                ],
                                bu_l1[0:tile_o, 0:tile_k],
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                    else:
                        T.copy(
                            B[group, start : start + tile_k, col_start : col_start + tile_o],
                            bg_l1[0:tile_o, 0:tile_k],
                            transpose=True,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                        T.copy(
                            B[
                                group,
                                start : start + tile_k,
                                n_out + col_start : n_out + col_start + tile_o,
                            ],
                            bu_l1[0:tile_o, 0:tile_k],
                            transpose=True,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    for m_slice in range(tile_k // mad_k):
                        k_slice = m_slice * mad_k
                        T.copy(bg_l1[0:tile_o, k_slice : k_slice + mad_k], bg_l0[0:tile_o, 0:mad_k])
                        T.copy(bu_l1[0:tile_o, k_slice : k_slice + mad_k], bu_l0[0:tile_o, 0:mad_k])
                        if split_m:
                            T.copy(
                                a_l1[0:rows0, k_slice : k_slice + mad_k],
                                a_l0[0:rows0, 0:mad_k],
                            )
                            T.gemm(
                                a_l0[0:rows0, 0:mad_k],
                                bg_l0[0:tile_o, 0:mad_k],
                                acc_g0[0:rows0, 0:tile_o],
                                transpose_B=True,
                                clear_accum=ki == 0 and m_slice == 0,
                            )
                            T.gemm(
                                a_l0[0:rows0, 0:mad_k],
                                bu_l0[0:tile_o, 0:mad_k],
                                acc_u0[0:rows0, 0:tile_o],
                                transpose_B=True,
                                clear_accum=ki == 0 and m_slice == 0,
                            )
                            if rows1 > 0:
                                T.copy(
                                    a_l1[sub_m : sub_m + rows1, k_slice : k_slice + mad_k],
                                    a_l0[0:rows1, 0:mad_k],
                                )
                                T.gemm(
                                    a_l0[0:rows1, 0:mad_k],
                                    bg_l0[0:tile_o, 0:mad_k],
                                    acc_g1[0:rows1, 0:tile_o],
                                    transpose_B=True,
                                    clear_accum=ki == 0 and m_slice == 0,
                                )
                                T.gemm(
                                    a_l0[0:rows1, 0:mad_k],
                                    bu_l0[0:tile_o, 0:mad_k],
                                    acc_u1[0:rows1, 0:tile_o],
                                    transpose_B=True,
                                    clear_accum=ki == 0 and m_slice == 0,
                                )
                        else:
                            T.copy(a_l1[0:rows, k_slice : k_slice + mad_k], a_l0[0:rows, 0:mad_k])
                            T.gemm(
                                a_l0[0:rows, 0:mad_k],
                                bg_l0[0:tile_o, 0:mad_k],
                                acc_g[0:rows, 0:tile_o],
                                transpose_B=True,
                                clear_accum=ki == 0 and m_slice == 0,
                            )
                            T.gemm(
                                a_l0[0:rows, 0:mad_k],
                                bu_l0[0:tile_o, 0:mad_k],
                                acc_u[0:rows, 0:tile_o],
                                transpose_B=True,
                                clear_accum=ki == 0 and m_slice == 0,
                            )
                if split_m:
                    T.dual_copy(acc_g0[0:rows0, 0:tile_o], c_ub[0:rows0, 0:local_out])
                    with T.SimdVF():
                        mask = T.simd.update_mask(local_out, 32)
                        for i in T.serial(rows0):
                            gv = T.simd.vld(c_ub[i, 0])
                            g16 = T.simd.vcvt(gv, dtype)
                            T.simd.vsts(g_ub[i, 0], g16, mask, dist="PK_B32", extent=64)
                    T.dual_copy(acc_u0[0:rows0, 0:tile_o], c_ub[0:rows0, 0:local_out])
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        one = T.simd.vdup(T.float32(1.0), "float32", full)
                        mask = T.simd.update_mask(local_out, 32)
                        for i in T.serial(rows0):
                            gate = T.simd.vcvt(
                                T.simd.vld(g_ub[i, 0], dist="UNPK_B16"),
                                "float32",
                                part=0,
                            )
                            up = T.simd.vld(c_ub[i, 0])
                            ex = T.simd.vexp(T.simd.vmuls(gate, T.float32(-1.0), mask), mask)
                            den = T.simd.vadds(ex, T.float32(1.0), mask)
                            inv = T.simd.vdiv(one, den, mask, precision="exact")
                            val = T.simd.vmul(T.simd.vmul(gate, inv, mask), up, mask)
                            val16 = T.simd.vcvt(val, dtype)
                            T.simd.vsts(d_ub[i, 0], val16, mask, dist="PK_B32", extent=64)
                    T.dual_copy(
                        d_ub[0:rows0, 0:local_out],
                        D[row : row + rows0, col_start : col_start + tile_o],
                        l2_cache_ctrl="WBH_FV",
                    )
                    if rows1 > 0:
                        T.dual_copy(acc_g1[0:rows1, 0:tile_o], c_ub[0:rows1, 0:local_out])
                        with T.SimdVF():
                            mask = T.simd.update_mask(local_out, 32)
                            for i in T.serial(rows1):
                                gv = T.simd.vld(c_ub[i, 0])
                                g16 = T.simd.vcvt(gv, dtype)
                                T.simd.vsts(g_ub[i, 0], g16, mask, dist="PK_B32", extent=64)
                        T.dual_copy(acc_u1[0:rows1, 0:tile_o], c_ub[0:rows1, 0:local_out])
                        with T.SimdVF():
                            full = T.simd.pset(32, "PAT_ALL")
                            one = T.simd.vdup(T.float32(1.0), "float32", full)
                            mask = T.simd.update_mask(local_out, 32)
                            for i in T.serial(rows1):
                                gate = T.simd.vcvt(
                                    T.simd.vld(g_ub[i, 0], dist="UNPK_B16"),
                                    "float32",
                                    part=0,
                                )
                                up = T.simd.vld(c_ub[i, 0])
                                ex = T.simd.vexp(T.simd.vmuls(gate, T.float32(-1.0), mask), mask)
                                den = T.simd.vadds(ex, T.float32(1.0), mask)
                                inv = T.simd.vdiv(one, den, mask, precision="exact")
                                val = T.simd.vmul(T.simd.vmul(gate, inv, mask), up, mask)
                                val16 = T.simd.vcvt(val, dtype)
                                T.simd.vsts(d_ub[i, 0], val16, mask, dist="PK_B32", extent=64)
                        T.dual_copy(
                            d_ub[0:rows1, 0:local_out],
                            D[row + sub_m : row + sub_m + rows1, col_start : col_start + tile_o],
                            l2_cache_ctrl="WBH_FV",
                        )
                else:
                    T.dual_copy(acc_g[0:rows, 0:tile_o], c_ub[0:rows, 0:local_out])
                    with T.SimdVF():
                        mask = T.simd.update_mask(local_out, 32)
                        for i in T.serial(rows):
                            gv = T.simd.vld(c_ub[i, 0])
                            g16 = T.simd.vcvt(gv, dtype)
                            T.simd.vsts(g_ub[i, 0], g16, mask, dist="PK_B32", extent=64)
                    T.dual_copy(acc_u[0:rows, 0:tile_o], c_ub[0:rows, 0:local_out])
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        one = T.simd.vdup(T.float32(1.0), "float32", full)
                        mask = T.simd.update_mask(local_out, 32)
                        for i in T.serial(rows):
                            gate = T.simd.vcvt(
                                T.simd.vld(g_ub[i, 0], dist="UNPK_B16"),
                                "float32",
                                part=0,
                            )
                            up = T.simd.vld(c_ub[i, 0])
                            ex = T.simd.vexp(T.simd.vmuls(gate, T.float32(-1.0), mask), mask)
                            den = T.simd.vadds(ex, T.float32(1.0), mask)
                            inv = T.simd.vdiv(one, den, mask, precision="exact")
                            val = T.simd.vmul(T.simd.vmul(gate, inv, mask), up, mask)
                            val16 = T.simd.vcvt(val, dtype)
                            T.simd.vsts(d_ub[i, 0], val16, mask, dist="PK_B32", extent=64)
                    T.dual_copy(
                        d_ub[0:rows, 0:local_out],
                        D[row : row + rows, col_start : col_start + tile_o],
                        l2_cache_ctrl="WBH_FV",
                    )
                tile = tile + blocks

    return main

def _k_grouped_program(
    numel: int,
    experts: int,
    n: int,
    k: int,
    dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
):
    """Build the k-grouped walk: the groups split the contraction, the output keeps a group axis.

    Every group owns the whole ``n x k`` output, so all groups share one tile space
    and only the contraction they read differs; that contraction is a row count, so
    each step shrinks the copies and the L0 tiles to the group's own tail. A group
    the routing leaves empty writes zeros: it is a zero tile times a zero tile.
    """
    zero_k = 16  # one MAD step of the 16-bit cube; the shortest legal contraction
    n_tiles = -(-n // tile_m)
    k_tiles = -(-k // tile_n)
    if 4 * max(tile_m, tile_n) * tile_k > 64 * 1024:
        raise ValueError("two 16-bit L0 versions exceed the 64 KiB per-operand capacity")
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")

    @T.prim_func
    def main(
        A: T.Tensor((numel, n), dtype),
        B: T.Tensor((numel, k), dtype),
        Sizes: T.Tensor((experts,), "int32"),
        Offsets: T.Tensor((experts,), "int32"),
        ZeroA: T.Tensor((tile_m, zero_k), dtype),
        ZeroB: T.Tensor((tile_n, zero_k), dtype),
        D: T.Tensor((experts, n, k), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            # The group axis is the contraction, so both operands are staged in their
            # GM orientation and transposed on the way into L0.
            a_l1 = T.alloc_l1((tile_k, tile_m), dtype)
            b_l1 = T.alloc_l1((tile_k, tile_n), dtype)
            a_l0 = T.alloc_l0a((tile_m, tile_k), dtype)
            b_l0 = T.alloc_l0b((tile_n, tile_k), dtype)
            z_a = T.alloc_l1((tile_m, zero_k), dtype)
            z_b = T.alloc_l1((tile_n, zero_k), dtype)
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            T.annotate_buffer_versions({a_l1: stages, b_l1: stages, a_l0: 2, b_l0: 2})
            T.copy(ZeroA, z_a)
            T.copy(ZeroB, z_b)
            total = experts * n_tiles * k_tiles
            # The decoded tile state is named scalars, read as loads inside the copies
            # the walk nests below it.
            tile = T.alloc_var("int32", init=bx)
            group = T.alloc_var("int32")
            m_tile = T.alloc_var("int32")
            n_tile = T.alloc_var("int32")
            rows = T.alloc_var("int32")
            cols = T.alloc_var("int32")
            start = T.alloc_var("int32")
            depth = T.alloc_var("int32")
            while tile < total:
                group = tile // (n_tiles * k_tiles)
                m_tile = tile % (n_tiles * k_tiles) // k_tiles
                n_tile = tile % k_tiles
                rows = T.min(n - m_tile * tile_m, tile_m)
                cols = T.min(k - n_tile * tile_n, tile_n)
                # State what the packed layout guarantees, so the copies are not padded.
                T.assume(group >= 0 and group < experts)
                T.assume(m_tile >= 0 and m_tile < n_tiles)
                T.assume(n_tile >= 0 and n_tile < k_tiles)
                T.assume(rows > 0 and rows <= tile_m)
                T.assume(cols > 0 and cols <= tile_n)
                T.assume(m_tile * tile_m + rows <= n)
                T.assume(n_tile * tile_n + cols <= k)
                # Open every tile with a zero contraction, so a group the routing left
                # empty stores zeros through the same path as any other tile.
                T.copy(z_a, a_l0[0:tile_m, 0:zero_k])
                T.copy(z_b, b_l0[0:tile_n, 0:zero_k])
                T.gemm(
                    a_l0[0:tile_m, 0:zero_k],
                    b_l0[0:tile_n, 0:zero_k],
                    acc,
                    transpose_B=True,
                    clear_accum=True,
                )
                for step in range(T.ceildiv(Sizes[group], tile_k)):
                    start = Offsets[group] + step * tile_k
                    depth = T.min(Sizes[group] - step * tile_k, tile_k)
                    T.assume(depth > 0 and depth <= tile_k)
                    T.assume(start >= 0 and start + depth <= numel)
                    T.copy(
                        A[start : start + depth, m_tile * tile_m : m_tile * tile_m + rows],
                        a_l1[0:depth, 0:rows],
                    )
                    T.copy(
                        B[start : start + depth, n_tile * tile_n : n_tile * tile_n + cols],
                        b_l1[0:depth, 0:cols],
                    )
                    T.copy(a_l1[0:depth, 0:rows], a_l0[0:rows, 0:depth], transpose=True)
                    T.copy(b_l1[0:depth, 0:cols], b_l0[0:cols, 0:depth], transpose=True)
                    T.gemm(
                        a_l0[0:rows, 0:depth],
                        b_l0[0:cols, 0:depth],
                        acc[0:rows, 0:cols],
                        transpose_B=True,
                        clear_accum=False,
                    )
                T.copy(
                    acc[0:rows, 0:cols],
                    D[
                        group,
                        m_tile * tile_m : m_tile * tile_m + rows,
                        n_tile * tile_n : n_tile * tile_n + cols,
                    ],
                )
                tile = tile + blocks

    return main


@functools.lru_cache(maxsize=32)
def _make_grouped_kernel(
    numel: int,
    experts: int,
    n: int,
    k: int,
    transpose_a: bool,
    transpose_b: bool,
    dtype: str,
    blocks: int,
):
    """Compile the schedule serving ``(numel, experts, n, k)``, its layouts and ``dtype``."""
    tile_m, tile_n, tile_k, stages, configured_blocks = _CONFIGS[
        numel, experts, n, k, transpose_a, transpose_b
    ]
    # The fixed grid cannot use more blocks than the device has Cube cores: a
    # larger grid leaves a second wave of only ``blocks - cores`` blocks on every
    # iteration. Smaller devices therefore cap the grid; larger ones keep it.
    blocks = min(configured_blocks, blocks)
    if transpose_a:
        program = _k_grouped_program(
            numel, experts, n, k, dtype, tile_m, tile_n, tile_k, stages, blocks
        )
    else:
        program = _m_grouped_program(
            numel, experts, n, k, transpose_b, dtype, tile_m, tile_n, tile_k, stages, blocks
        )
    return tilelang.compile(
        program,
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


class AscendGroupedGemmKernel(Kernel, GroupedGemmFwdInterface):
    """One GEMM per group on the Ascend 950 matrix unit, rows packed without padding.

    Each group's rows are the contiguous slice ``[batch_offsets[g],
    batch_offsets[g] + batch_sizes[g])`` of ``a``; a group may hold no rows. The
    contraction accumulates in float32 and is written in the operand dtype.
    """

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: GroupedGemmCall) -> Optional[str]:
        if call.dtype not in _DTYPE_NAMES:
            return "requires float16 or bfloat16 operands"
        if call.transpose_a and call.transpose_b:
            return "no schedule serves transpose_a=True with transpose_b=True"
        shape = (call.numel, call.num_experts, call.n, call.k, call.transpose_a, call.transpose_b)
        if shape not in _CONFIGS:
            return (
                f"no schedule for numel={call.numel}, experts={call.num_experts}, "
                f"n={call.n}, k={call.k}, transpose_a={call.transpose_a}, "
                f"transpose_b={call.transpose_b}"
            )
        return super().refusal(call)

    def __init__(self, call: GroupedGemmCall):
        device_index = call.device.index
        super().__init__(device_index=device_index)
        name = torch.npu.get_device_name(device_index)
        if "Ascend950" not in name:
            raise RuntimeError(f"These grouped GEMM schedules require Ascend 950, got {name}")
        # The schedules launch a grid of at most 32 blocks. Larger devices can run
        # that grid unchanged; smaller ones cap it at their Cube core count so the
        # grid does not leave a partial second wave, and no grid is enlarged.
        cube_cores = get_num_cube_cores(device_id=device_index or 0)
        if cube_cores < 32:
            print("These grouped GEMM schedules require at least 32 Cube cores")
        dtype = _dtype_name(call.dtype)
        self._compiled_fn = _make_grouped_kernel(
            call.numel,
            call.num_experts,
            call.n,
            call.k,
            call.transpose_a,
            call.transpose_b,
            dtype,
            cube_cores,
        )
        # The k-grouped walk opens every tile by multiplying these two zero tiles.
        self._zero_tiles = ()
        if call.transpose_a:
            tile_m, tile_n = _CONFIGS[
                call.numel, call.num_experts, call.n, call.k, call.transpose_a, call.transpose_b
            ][:2]
            self._zero_tiles = (
                torch.zeros((tile_m, 16), dtype=call.dtype, device=call.device),
                torch.zeros((tile_n, 16), dtype=call.dtype, device=call.device),
            )

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        batch_sizes: torch.Tensor,
        batch_offsets: torch.Tensor,
    ) -> torch.Tensor:
        return self._compiled_fn(a, b, batch_sizes, batch_offsets, *self._zero_tiles)


tileops.backend.register_kernel_type("GroupedGemmFwdOp", "ascend", AscendGroupedGemmKernel)
