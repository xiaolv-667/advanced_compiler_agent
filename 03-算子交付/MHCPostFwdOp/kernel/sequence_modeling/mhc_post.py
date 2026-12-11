"""Ascend mHC post-layer kernel: ``out = h_post * x_layer_out + x_res``."""

import functools
from typing import ClassVar

import torch

from tileops.kernels.kernel_base import Entry, Kernel
from tileops.kernels.sequence_modeling.mhc.call_spec import (
    MHCPostCall,
    MHCPostFwdInterface,
)

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    T = None


if T is not None:

    @functools.lru_cache(maxsize=128)
    def _build(batch: int, n_expand: int, c_x: int, dtype: str):
        pad = (c_x + 63) // 64 * 64
        tiles = pad // 64

        @T.prim_func
        def main(
            x_layer_out: T.Tensor((batch * c_x,), dtype),
            h_post: T.Tensor((batch * n_expand,), "float32"),
            x_res: T.Tensor((batch * n_expand * c_x,), dtype),
            x_out: T.Tensor((batch * n_expand * c_x,), dtype),
        ):
            with T.Kernel(batch * n_expand) as bx:
                a = T.alloc_shared((pad,), dtype)
                r = T.alloc_shared((pad,), dtype)
                o = T.alloc_shared((pad,), dtype)
                hs = T.alloc_shared((1,), "float32")
                base_x = (bx // n_expand) * c_x
                base_r = bx * c_x
                T.copy(x_layer_out[base_x : base_x + c_x], a[0:c_x])
                T.copy(x_res[base_r : base_r + c_x], r[0:c_x])
                T.copy(h_post[bx : bx + 1], hs)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    hv = T.simd.vld(hs[0], dist="BRC_B32")
                    for t in range(tiles):
                        av = T.simd.vcvt(T.simd.vld(a[t * 64], dist="UNPK_B16"), "float32", part=0)
                        rv = T.simd.vcvt(T.simd.vld(r[t * 64], dist="UNPK_B16"), "float32", part=0)
                        cv = T.simd.vadd(T.simd.vmul(av, hv, mask), rv, mask)
                        T.simd.vsts(o[t * 64], T.simd.vcvt(cv, dtype), mask, dist="PK_B32")
                T.copy(o[0:c_x], x_out[base_r : base_r + c_x])

        return tilelang.compile(main, target="ascend", out_idx=-1)


class AscendMHCPostKernel(Kernel, MHCPostFwdInterface):
    """Elementwise mHC post-layer mix, one AIV block per expanded copy."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def entry_for(cls, call: MHCPostCall) -> Entry:
        return call, lambda: cls(call)

    @classmethod
    def refusal(cls, call: MHCPostCall):
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "MHC post requires float16 or bfloat16"
        if call.batch <= 0 or call.n_expand <= 0 or call.c_x <= 0:
            return "MHC post requires positive batch, expansion and channel dims"
        return super().refusal(call)

    def __init__(self, call: MHCPostCall):
        """Specialize one AIV block per expanded copy at these dims."""
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.dtype = call.dtype
        self._run = _build(call.batch, call.n_expand, call.c_x, self.dtype_to_str(call.dtype))

    def forward(self, x_layer_out, h_post, x_res):
        """Return ``h_post * x_layer_out + x_res`` for every expanded copy."""
        batch, c_x = x_layer_out.shape
        n_expand = h_post.shape[1]
        out = self._run(x_layer_out.reshape(-1), h_post.reshape(-1), x_res.reshape(-1))
        return out.view(batch, n_expand * c_x)


if T is not None:
    from tileops.backend import register_kernel_type

    register_kernel_type("MHCPostFwdOp", "ascend", AscendMHCPostKernel)
