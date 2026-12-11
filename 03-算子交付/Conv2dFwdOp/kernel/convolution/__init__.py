"""Ascend Conv2d backend."""

from tileops.kernels.ascend.convolution.conv2d import AscendConv2dKernel

__all__ = ["AscendConv2dKernel"]
