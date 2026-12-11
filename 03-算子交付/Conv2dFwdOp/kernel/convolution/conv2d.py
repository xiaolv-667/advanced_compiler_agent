"""Retained Ascend 950 Conv2d implementation through the public call interface."""

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.convolution.conv2d_kernel.perf_opt.forward import _AscendConv
from tileops.kernels.convolution.call_spec import Conv2dCall, Conv2dFwdInterface
from tileops.kernels.kernel_base import Entry, Kernel

__all__ = ["AscendConv2dKernel"]


class AscendConv2dKernel(Kernel, Conv2dFwdInterface):
    """NCHW convolution with FP32 accumulation and live weight packing."""

    devices = frozenset({"npu"})
    implementation = _AscendConv

    @classmethod
    def entry_for(cls, call: Conv2dCall) -> Entry:
        return call, lambda: cls(call)

    def __init__(self, call: Conv2dCall):
        super().__init__(device_index=call.device.index)
        self.dtype = call.dtype
        self.impl = self.implementation(call)

    def forward(self, x, weight, bias=None):
        return self.impl(x, weight, bias)


register_kernel_type("Conv2dFwdOp", "ascend", AscendConv2dKernel)
