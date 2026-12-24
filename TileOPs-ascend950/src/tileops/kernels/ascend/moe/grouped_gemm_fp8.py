"""Masked MoE grouped GEMM with FP8 block scales on Ascend 950.

Every expert owns one ``max_m``-row slab, and ``layout_metadata`` gives its valid
row count. ``a`` carries one float32 scale per row and 128 K columns, ``b`` one
per 128x128 block; the output is bfloat16 and shaped ``[E, max_m, N]``. Rows past
an expert's valid count have undefined values.
"""

import functools
import math
from typing import Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from tileops.backend.registry import register_kernel_type
from tileops.kernels.buffer_utils import tensors_overlap
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe.call_spec import MGroupedGemmFP8Call, MGroupedGemmFP8FwdInterface

__all__ = ["AscendMoEGroupedGemmFP8Kernel"]

# One fp32 scale per 128 K columns of A and per 128x128 block of B.
_SCALE_BLOCK = 128
# fp32 SIMD lanes in one vector register.
_VL = 64
# Scale blocks per K tile.
_K_GROUP = 4
# The persistent grid size.
_NUM_BLOCKS = 28
# The M tile choices, tallest first.
_TILE_M_CHOICES = (128, 64)
_NUM_STAGES = 2


def tile_m_for(max_m: int) -> Optional[int]:
    """The M tile this kernel uses for a slab of *max_m* rows, or ``None`` if none fits."""
    for tile_m in _TILE_M_CHOICES:
        if max_m >= tile_m and max_m % tile_m == 0:
            return tile_m
    return None


def make_grouped_gemm_fp8(num_groups: int, max_m: int, n: int, k: int, num_blocks: int):
    """Build the masked FP8 grouped GEMM over ``[E, max_m, ...]`` slabs."""
    tile_m = tile_m_for(max_m)
    if tile_m is not None and num_groups >= 16:
        # E=16 keeps a 32-row tile only when the slab can hold >64 rows;
        # otherwise every manifest slab fits one 16-row tile and the smaller
        # tile halves padded vector/output work.
        tile_m = 32 if num_groups < 32 and max_m > 64 else 16
    if tile_m is None:
        raise ValueError(f"needs max_m divisible by one of {_TILE_M_CHOICES}, got {max_m}")
    scale_k = k // _SCALE_BLOCK
    scale_k_pad = (scale_k + 7) // 8 * 8
    # Short K runs (few K tiles) and the prefill E=8 slabs gain from a deeper
    # pipeline; the 14-tile K=7168 decode shapes are HBM-bound at 2 stages.
    num_stages = 3 if (num_groups < 16 or k <= 2048) else _NUM_STAGES
    tile_n = _SCALE_BLOCK
    if n % 256 == 0:
        wide_k_group = 2 if num_groups < 16 else _K_GROUP
        rows = tile_m // 2
        # Include partials, accumulator, output and both scale buffers in UB.
        wide_ub_bytes = rows * 256 * (4 * (wide_k_group + 1) + 2)
        wide_ub_bytes += (rows + 2) * scale_k_pad * 4
        if wide_ub_bytes <= 248 * 1024:
            tile_n = 256
    k_group = 2 if num_groups < 16 and tile_n == 256 else _K_GROUP
    if k % _SCALE_BLOCK or n % tile_n:
        raise ValueError(f"needs K and N multiples of {_SCALE_BLOCK}, got K={k}, N={n}")
    scale_n = n // _SCALE_BLOCK
    k_group = math.gcd(scale_k, k_group)
    n_tiles = n // tile_n
    rows_per_aiv = tile_m // 2
    assert tile_n % _VL == 0

    @T.prim_func
    def main(
        A: T.Tensor((num_groups, max_m, k), "float8_e4m3fn"),
        A_scale: T.Tensor((num_groups, max_m, scale_k), "float32"),
        B: T.Tensor((num_groups, n, k), "float8_e4m3fn"),
        B_scale: T.Tensor((num_groups, scale_n, scale_k), "float32"),
        sizes: T.Tensor((num_groups,), "int32"),
        C: T.Tensor((num_groups, max_m, n), "bfloat16"),
    ):
        with T.MixedKernel(num_blocks, sids=2) as (block_idx, _sub_id):
            a_l1 = T.alloc_l1((tile_m, k_group * _SCALE_BLOCK), "float8_e4m3fn")
            b_l1 = T.alloc_l1((tile_n, k_group * _SCALE_BLOCK), "float8_e4m3fn")
            a_l0 = T.alloc_l0a((tile_m, _SCALE_BLOCK), "float8_e4m3fn")
            b_l0 = T.alloc_l0b((tile_n, _SCALE_BLOCK), "float8_e4m3fn")
            l0c = [T.alloc_l0c((tile_m, tile_n), "float32") for _ in range(2)]
            part_ub = [T.alloc_shared((rows_per_aiv, tile_n), "float32") for _ in range(k_group)]
            acc_ub = T.alloc_shared((rows_per_aiv, tile_n), "float32")
            sfa_ub = T.alloc_shared((rows_per_aiv, scale_k_pad), "float32")
            sfb_ub = T.alloc_shared((tile_n // _SCALE_BLOCK, scale_k_pad), "float32")
            out_ub = T.alloc_shared((rows_per_aiv, tile_n), "bfloat16")
            versions = {
                a_l1: num_stages,
                b_l1: num_stages,
                acc_ub: 1,
                sfa_ub: 1,
                sfb_ub: 1,
                out_ub: 1,
            }
            for buf in part_ub:
                versions[buf] = 1
            for buf in l0c:
                versions[buf] = 1
            T.annotate_buffer_versions(versions)

            # A valid row count is clamped to [0, max_m], so an expert's tiles stay inside
            # its slab and empty ones are skipped.
            total = T.alloc_var("int32", init=0)
            tile = T.alloc_var("int32", init=block_idx)
            group = T.alloc_var("int32")
            rem = T.alloc_var("int32")
            found = T.alloc_var("int32")
            m_tile = T.alloc_var("int32")
            n_tile = T.alloc_var("int32")
            m_start = T.alloc_var("int32")
            actual_m = T.alloc_var("int32")
            n_start = T.alloc_var("int32")
            for g in range(num_groups):
                total = total + T.ceildiv(T.max(T.min(sizes[g], max_m), 0), tile_m)
            total = total * n_tiles
            while tile < total:
                group = 0
                rem = tile
                found = 0
                for g in range(num_groups):
                    if found == 0:
                        if rem >= T.ceildiv(T.max(T.min(sizes[g], max_m), 0), tile_m) * n_tiles:
                            rem = (
                                rem - T.ceildiv(T.max(T.min(sizes[g], max_m), 0), tile_m) * n_tiles
                            )
                            group = group + 1
                        else:
                            found = 1
                m_tile = rem // n_tiles
                n_tile = rem % n_tiles
                m_start = m_tile * tile_m
                n_start = n_tile * tile_n
                T.assume(group >= 0 and group < num_groups)
                T.assume(m_start >= 0 and m_start + tile_m <= max_m)
                T.assume(n_start >= 0 and n_start + tile_n <= n)
                actual_m = T.min(sizes[group] - m_start, tile_m)
                T.assume(actual_m >= 1 and actual_m <= tile_m)
                n_block = n_start // _SCALE_BLOCK
                T.dual_copy(
                    A_scale[group, m_start : m_start + tile_m, 0:scale_k],
                    sfa_ub[0:rows_per_aiv, 0:scale_k],
                )
                T.copy(
                    B_scale[group, n_block : n_block + tile_n // _SCALE_BLOCK, 0:scale_k],
                    sfb_ub[0 : tile_n // _SCALE_BLOCK, 0:scale_k],
                )
                with T.SimdVF():
                    T.fill(acc_ub, T.float32(0.0))
                for kg in T.Pipelined(scale_k // k_group, num_stages=num_stages):
                    T.copy(
                        A[
                            group,
                            m_start : m_start + actual_m,
                            kg * k_group * _SCALE_BLOCK : (kg + 1) * k_group * _SCALE_BLOCK,
                        ],
                        a_l1[0:actual_m, 0 : k_group * _SCALE_BLOCK],
                    )
                    T.copy(
                        B[
                            group,
                            n_start : n_start + tile_n,
                            kg * k_group * _SCALE_BLOCK : (kg + 1) * k_group * _SCALE_BLOCK,
                        ],
                        b_l1,
                        # Streaming expert weights: each 128-K block is consumed once;
                        # keep L2 for A/scales and avoid caching large slabs.
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
                    for j in tuple(range(k_group)):
                        kk = kg * k_group + j
                        T.copy(a_l1[0:tile_m, j * _SCALE_BLOCK : (j + 1) * _SCALE_BLOCK], a_l0)
                        T.copy(b_l1[0:tile_n, j * _SCALE_BLOCK : (j + 1) * _SCALE_BLOCK], b_l0)
                        T.gemm(a_l0, b_l0, l0c[j % 2], transpose_B=True, clear_accum=True)
                        T.dual_copy(l0c[j % 2], part_ub[j])
                        for nb in tuple(range(tile_n // _SCALE_BLOCK)):
                            with T.SimdVF():
                                fold_mask = S.pset(32, "PAT_ALL")
                                b_scale = S.vld(sfb_ub[nb, kk], "BRC_B32")
                                for r in range(rows_per_aiv):
                                    scale = S.vmul(
                                        S.vld(sfa_ub[r, kk], "BRC_B32"), b_scale, fold_mask
                                    )
                                    for c in range(0, _SCALE_BLOCK, _VL):
                                        part = S.vld(part_ub[j][r, nb * _SCALE_BLOCK + c], "NORM")
                                        prev = S.vld(acc_ub[r, nb * _SCALE_BLOCK + c], "NORM")
                                        S.vsts(
                                            acc_ub[r, nb * _SCALE_BLOCK + c],
                                            S.vadd(prev, S.vmul(part, scale, fold_mask), fold_mask),
                                            fold_mask,
                                            "NORM_B32",
                                        )
                with T.SimdVF():
                    cast_mask = S.pset(32, "PAT_ALL")
                    for r in range(rows_per_aiv):
                        for c in range(0, tile_n, _VL):
                            S.vsts(
                                out_ub[r, c],
                                S.vcvt(S.vld(acc_ub[r, c], "NORM"), "bfloat16", cast_mask),
                                cast_mask,
                                "PK_B32",
                            )
                T.dual_copy(
                    out_ub, C[group, m_start : m_start + tile_m, n_start : n_start + tile_n]
                )
                tile = tile + num_blocks

    return main


@functools.lru_cache(maxsize=None)
def _compile(num_groups: int, max_m: int, n: int, k: int, num_blocks: int):
    return tilelang.compile(
        make_grouped_gemm_fp8(num_groups, max_m, n, k, num_blocks),
        target="ascend",
        out_idx=[],
    )


class AscendMoEGroupedGemmFP8Kernel(Kernel, MGroupedGemmFP8FwdInterface):
    """C12 block-scaled FP8 kernel with the public masked-layout interface."""

    devices = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: MGroupedGemmFP8Call) -> Optional[str]:
        if call.kind != "masked":
            return "requires a masked layout"
        if call.ab_dtype is not torch.float8_e4m3fn:
            return "requires float8_e4m3fn operands"
        if not call.max_m or call.max_m < 0 or call.num_groups <= 0:
            return "requires positive slab capacity and expert count"
        if call.k <= 0 or call.n <= 0 or call.k % 128 or call.n % 128:
            return "requires positive K and N divisible by 128"
        scale_k = call.k // 128
        if tuple(call.a_scale_shape) != (call.num_groups, call.max_m, scale_k):
            return "requires one A scale per row and 128 K columns"
        if tuple(call.b_scale_shape) != (call.num_groups, call.n // 128, scale_k):
            return "requires one B scale per 128 by 128 block"
        return super().refusal(call)

    def __init__(self, call: MGroupedGemmFP8Call) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        # The 14 manifest cases use this path without padding. Ragged slabs
        # use a private aligned buffer so C12's full-tile stores stay in bounds.
        self.padded_m = (call.max_m + 63) // 64 * 64
        self._compiled = _compile(call.num_groups, self.padded_m, call.n, call.k, _NUM_BLOCKS)

    def forward(self, a, a_scale, b, b_scale, layout_metadata, out=None):
        call = self.call
        if out is None:
            out = torch.empty(
                (call.num_groups, call.max_m, call.n), dtype=torch.bfloat16, device=a.device
            )
        else:
            for name, tensor in (
                ("a", a),
                ("a_scale", a_scale),
                ("b", b),
                ("b_scale", b_scale),
                ("layout_metadata", layout_metadata),
            ):
                if tensors_overlap(out, tensor):
                    raise ValueError(f"out must not overlap {name} in memory")
        if self.padded_m == call.max_m:
            self._compiled(a, a_scale, b, b_scale, layout_metadata, out)
            return out
        padded_a = torch.empty(
            (call.num_groups, self.padded_m, call.k), dtype=a.dtype, device=a.device
        )
        padded_scale = torch.empty(
            (call.num_groups, self.padded_m, call.k // 128),
            dtype=a_scale.dtype,
            device=a.device,
        )
        padded_out = torch.empty(
            (call.num_groups, self.padded_m, call.n), dtype=out.dtype, device=a.device
        )
        padded_a[:, : call.max_m].copy_(a)
        padded_scale[:, : call.max_m].copy_(a_scale)
        counts = layout_metadata.clamp(0, call.max_m)
        self._compiled(padded_a, padded_scale, b, b_scale, counts, padded_out)
        out.copy_(padded_out[:, : call.max_m])
        return out


register_kernel_type("MoEGroupedGemmFP8FwdOp", "ascend", AscendMoEGroupedGemmFP8Kernel)
