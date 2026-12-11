"""Ascend Gated Linear Attention (GLA) inference forward.

Thin adapter over the tuned five-launch prefill pipeline in ``gla_fwd_kernel.py``.  The
interface and ``GLACall`` are the delivery repo's; the arithmetic is the task artifact's.
The pipeline is one equal-length prefill call, run as five launches in this order: the
in-chunk gate cumsum, each 1024-token partition's state and decay summary, the affine scan
over partitions, the gate-scaled causal intra-chunk product, and each partition replayed
from its state.
"""

import functools
from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.linear_attention.gla_fwd_kernel import _pipeline, run_pipeline
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.gla.call_spec import GLACall, GLAFwdInterface

__all__ = ["AscendGLAFwdKernel"]

# The pipeline's fixed decomposition: 64-token chunks and 16-chunk (1024-token) partitions.
_CHUNK = 64
_PARTITION_CHUNKS = 16
_PARTITION_TOKENS = _CHUNK * _PARTITION_CHUNKS
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)


@functools.lru_cache(maxsize=8)
def _compiled_pipeline(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    dtype: torch.dtype,
    scale: float,
    has_initial_state: bool,
) -> tuple:
    """Build (once) the five compiled launches for one call shape and dtype."""
    build = _pipeline(dtype, scale, has_initial_state)
    return build(batch, seq_len, heads, dim_k, dim_v)


class AscendGLAFwdKernel(Kernel, GLAFwdInterface):
    """GLA equal-length prefill: gate -> summaries/scan -> A -> replay, five launches."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: GLACall) -> Optional[str]:
        if call.dtype not in _SUPPORTED_DTYPES:
            return f"requires float16 or bfloat16, got {call.dtype}"
        if call.varlen:
            return "serves an equal-length call, not a packed one"
        if call.batch <= 0 or call.seq_len <= 0 or call.heads <= 0:
            return "requires positive batch, sequence and head counts"
        if call.dim_k != call.dim_v or call.dim_k not in (64, 128):
            return f"requires K = V in (64, 128), got {call.dim_k} and {call.dim_v}"
        if call.seq_len % _PARTITION_TOKENS:
            return (
                f"requires a whole number of {_PARTITION_TOKENS}-token partitions, "
                f"got {call.seq_len}"
            )
        return super().refusal(call)

    def __init__(self, call: GLACall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        # A non-positive scale means ``dim_k ** -0.5``, as the op documents.
        self.scale = call.scale if call.scale > 0 else call.dim_k**-0.5
        self._build = _compiled_pipeline(
            call.batch,
            call.seq_len,
            call.heads,
            call.dim_k,
            call.dim_v,
            call.dtype,
            self.scale,
            call.has_initial_state,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._require_devices(q=q, k=k, v=v, g=g, initial_state=initial_state)
        if cu_seqlens is not None or cu_seqlens_cpu is not None:
            raise ValueError(
                "AscendGLAFwdKernel serves an equal-length call; packed cu_seqlens is refused"
            )
        return run_pipeline(self._build, q, k, v, g, initial_state)


register_kernel_type("GLAFwdOp", "ascend", AscendGLAFwdKernel)
