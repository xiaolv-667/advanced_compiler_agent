"""Ascend packed-varlen MLA prefill: thin adapter over the tuned Stage-4 kernel body.

The interface and ``MLAVarlenCall`` are the delivery repo's; the arithmetic is the task
artifact's (``mla_varlen_fwd_kernel.py``, a verbatim copy of ``perf_opt/MLAVarlenFwdOp.py``).
The tuned body already exports a TileOPs-shaped holder, ``MLAVarlenKernel``, whose
constructor takes the call's head geometry and whose ``forward`` takes the five packed
tensors; this adapter only maps the interface's call onto it -- it adds no tiling and no
fixed shape.

The packed request lengths are *not* part of the call spec, by design: the kernel reads
them from the ``cu_seqlens`` it is handed (cumulative offsets, so the lengths are their
differences), picks between the Cube tile path and the vector fallback from the shortest
request, and caches one compiled program per ``(total_q, head geometry, seqs)``. That is
the "seq_lens bucketing" the op's call spec delegates to the kernel, and it is why one
built entry serves every packing of the same head geometry.

``is_causal`` and ``sm_scale`` come from the op state through ``MLAVarlenCall``; ``None``
means ``(dim_nope + dim_pe) ** -0.5``, the manifest default the tuned body also uses.
"""

from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.mla_varlen_fwd_kernel import MLAVarlenKernel
from tileops.kernels.attention.call_spec import MLAVarlenCall, MLAVarlenFwdInterface
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendMLAVarlenFwdKernel"]

_INPUT_DTYPES = (torch.float16, torch.bfloat16)


class AscendMLAVarlenFwdKernel(Kernel, MLAVarlenFwdInterface):
    """Ascend packed-varlen MLA prefill: the tuned Cube+Vector program, bf16 via fp16."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: MLAVarlenCall) -> Optional[str]:
        """The calls this implementation serves.

        Every 16-bit packed-varlen prefill whose head widths are whole 16-wide MMA steps,
        which is what all three programs of the tuned body contract over. Whether a call
        is causal and its score scale are ordinary parameters, not limits; a request
        shorter than one query tile is served by the body's vector fallback.
        """
        if call.dtype not in _INPUT_DTYPES:
            return "requires float16 or bfloat16"
        if call.dim_nope <= 0 or call.dim_pe <= 0 or call.dim_v <= 0:
            return "requires positive head widths"
        if call.dim_nope % 16 or call.dim_pe % 16 or call.dim_v % 16:
            return "requires head widths that are multiples of 16"
        if call.heads <= 0 or call.batch <= 0:
            return "requires positive head count and batch"
        return super().refusal(call)

    def __init__(self, call: MLAVarlenCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        # The tuned body compiles lazily, per packed call shape: importing it must not
        # build a program, and neither must constructing this adapter.
        self._kernel = None

    def _program(self) -> "MLAVarlenKernel":
        """Build (once) the tuned body's callable over the five packed tensors."""
        if self._kernel is None:
            c = self.call
            self._kernel = MLAVarlenKernel(
                c.batch,
                c.heads,
                c.dim_nope,
                c.dim_pe,
                c.dim_v,
                bool(c.is_causal),
                self.dtype,
                c.sm_scale,
                device_index=self.device_index,
            )
        return self._kernel

    def forward(
        self,
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        self._require_devices(q=q, k_nope=k_nope, k_pe=k_pe, v=v, cu_seqlens=cu_seqlens)
        c = self.call
        total = q.shape[0]
        if tuple(q.shape) != (total, c.heads, c.dim_nope + c.dim_pe):
            raise ValueError(
                f"q must be (total_tokens, heads={c.heads}, "
                f"dim_nope+dim_pe={c.dim_nope + c.dim_pe}), got {tuple(q.shape)}"
            )
        if tuple(k_nope.shape) != (total, c.heads, c.dim_nope):
            raise ValueError(
                f"k_nope must be (total_tokens, heads={c.heads}, dim_nope={c.dim_nope}), "
                f"got {tuple(k_nope.shape)}"
            )
        if tuple(k_pe.shape) != (total, c.dim_pe):
            raise ValueError(
                f"k_pe must be (total_tokens, dim_pe={c.dim_pe}), got {tuple(k_pe.shape)}"
            )
        if tuple(v.shape) != (total, c.heads, c.dim_v):
            raise ValueError(
                f"v must be (total_tokens, heads={c.heads}, dim_v={c.dim_v}), got {tuple(v.shape)}"
            )
        if cu_seqlens.dtype is not torch.int32 or tuple(cu_seqlens.shape) != (c.batch + 1,):
            raise ValueError(
                f"cu_seqlens must be int32 ({c.batch + 1},), got "
                f"{cu_seqlens.dtype} {tuple(cu_seqlens.shape)}"
            )
        # The tuned body allocates ``o`` and ``lse`` (out_idx) and reads the five tensors.
        return self._program()(q, k_nope, k_pe, v, cu_seqlens)


register_kernel_type("MLAVarlenFwdOp", "ascend", AscendMLAVarlenFwdKernel)
