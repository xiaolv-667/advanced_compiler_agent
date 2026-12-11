"""C13b dispatch: chunked prefill, shared tiled decode and general recurrence."""

from typing import ClassVar

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.linear_attention._kda_recurrent import recurrent
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import KDACall, KDAFwdInterface


class AscendKDAFwdKernel(Kernel, KDAFwdInterface):
    """C13b prefill and the existing short-sequence/general recurrence paths."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: KDACall):
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        if call.dim_k * call.dim_v * 4 > 128 * 1024:
            return "FP32 state exceeds the 128 KiB per-core recurrence budget"
        return super().refusal(call)

    def __init__(self, call: KDACall):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype

    def forward(
        self,
        q,
        k,
        v,
        g,
        beta,
        initial_state=None,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        A_log=None,
        dt_bias=None,
    ):
        c = self.call
        state_shape = (
            (c.sequences, c.value_heads, c.dim_v, c.dim_k)
            if c.state_v_first
            else (c.sequences, c.value_heads, c.dim_k, c.dim_v)
        )
        h0 = (
            initial_state
            if initial_state is not None
            else torch.empty(state_shape, device=q.device, dtype=torch.float32)
        )
        a = (
            A_log
            if A_log is not None
            else torch.empty((c.value_heads,), device=q.device, dtype=torch.float32)
        )
        bias = (
            dt_bias
            if dt_bias is not None
            else torch.empty((c.value_heads * c.dim_k,), device=q.device, dtype=torch.float32)
        )
        # Keep the tiled path within the profiled layout and parameter range.
        if (
            0 < c.seq_len < 2**31
            and (c.seq_len < 16 or (c.varlen and c.sequences > 32))
            and c.sequences > 0
            and c.dim_k == c.dim_v == 128
            and c.heads == c.value_heads
            and c.dtype in (torch.float16, torch.bfloat16)
            and (c.seq_len > 1 or c.dtype == torch.bfloat16)
            and c.l2norm
            and c.scale == c.dim_k**-0.5
            and c.lower_bound in (None, -5.0)
            and not c.state_v_first
            and not c.beta_sigmoid
            and not c.allow_neg_eigval
        ):
            from tileops.kernels.ascend.linear_attention._kda_tiled import run as run_tiled

            return run_tiled(c, q, k, v, g, beta, h0, a, bias, cu_seqlens)

        offsets = (
            tuple((cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.cpu()).tolist())
            if c.varlen
            else ()
        )
        if (
            c.seq_len >= 16
            and (not c.varlen or 1 <= len(offsets) - 1 <= 32)
            and not c.state_v_first
            and c.dim_k in (64, 128)
            and c.dim_v in (64, 128)
            and c.dim_k == c.dim_v
        ):
            from tileops.kernels.ascend.linear_attention._kda_chunked import run

            return run(c, q, k, v, g, beta, h0, a, bias, offsets)
        fn = recurrent(
            c.batch,
            c.seq_len,
            c.heads,
            c.value_heads,
            c.dim_k,
            c.dim_v,
            str(c.dtype).removeprefix("torch."),
            c.scale,
            c.has_initial_state,
            c.l2norm,
            c.gate_in_kernel,
            c.beta_sigmoid,
            c.allow_neg_eigval,
            c.state_v_first,
            offsets,
            c.lower_bound,
            c.has_dt_bias,
        )
        return fn(q, k, v, g, beta, h0, a, bias)


register_kernel_type("KDAFwdOp", "ascend", AscendKDAFwdKernel)
