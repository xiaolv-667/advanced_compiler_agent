"""Ascend 950 kernels, registered through the backend entry point."""

from tileops.kernels.ascend import (
    attention,
    convolution,
    elementwise,
    gemm,
    linear_attention,
    mamba,
    moe,
    norm,
    pool,
    quantization,
    reduction,
    rope,
    sampling,
    sequence_modeling,
    spectral,
    transform,
)

__all__ = [
    "attention",
    "convolution",
    "elementwise",
    "gemm",
    "linear_attention",
    "mamba",
    "moe",
    "pool",
    "quantization",
    "reduction",
    "rope",
    "sampling",
    "sequence_modeling",
    "spectral",
    "transform",
]
