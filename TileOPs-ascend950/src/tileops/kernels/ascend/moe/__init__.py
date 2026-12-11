"""Ascend implementations of the MoE routing boundaries and experts."""

from tileops.kernels.ascend.moe.fused_topk import AscendFusedTopKKernel
from tileops.kernels.ascend.moe.fused_topk_tuned import AscendFusedTopKTunedKernel
from tileops.kernels.ascend.moe.indexed_expert import (
    AscendIndexedExpertDownKernel,
    AscendIndexedExpertGateUpKernel,
    AscendIndexedRouteStatsKernel,
    AscendIndexedWeightedReduceKernel,
)
from tileops.kernels.ascend.moe.permute_align import AscendMoEPermuteAlignKernel
from tileops.kernels.ascend.moe.pre_permute import AscendMoEPrePermuteKernel
from tileops.kernels.ascend.moe.shared_expert import AscendSharedExpertMLPKernel

try:  # tilelang is unavailable in CPU-only environments
    from tileops.kernels.ascend.moe.grouped_gemm import AscendMoEGroupedGemmKernel
    from tileops.kernels.ascend.moe.grouped_gemm_fp8 import AscendMoEGroupedGemmFP8Kernel
    from tileops.kernels.ascend.moe.post_permute import AscendMoEPostPermuteKernel
except ImportError:  # pragma: no cover
    AscendMoEGroupedGemmKernel = None
    AscendMoEGroupedGemmFP8Kernel = None
    AscendMoEPostPermuteKernel = None

__all__ = [
    "AscendFusedTopKKernel",
    "AscendFusedTopKTunedKernel",
    "AscendIndexedExpertDownKernel",
    "AscendIndexedExpertGateUpKernel",
    "AscendIndexedRouteStatsKernel",
    "AscendIndexedWeightedReduceKernel",
    "AscendMoEGroupedGemmFP8Kernel",
    "AscendMoEGroupedGemmKernel",
    "AscendMoEPermuteAlignKernel",
    "AscendMoEPostPermuteKernel",
    "AscendMoEPrePermuteKernel",
    "AscendSharedExpertMLPKernel",
]
