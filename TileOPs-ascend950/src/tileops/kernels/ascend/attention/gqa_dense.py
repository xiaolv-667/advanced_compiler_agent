"""Ascend dense GQA forward: thin adapter over the tuned Stage-4 kernel body.

The interface and ``AttentionCall`` are the delivery repo's; the arithmetic is the task
artifact's (``gqa_dense_kernel.py``, a verbatim copy of ``perf_opt/GQADenseFwdOp.py``).
The tuned body's dense entry point ``_gqa_dense_ws_kernel`` already builds and compiles
the BSHD dense program for one call shape and returns a callable over ``(q, k, v)``, so
this adapter only maps the interface's call onto it -- it adds no tiling and no fixed
shape.

Scope of this landing: the dense / sliding-window-free, non-RoPE and non-FP8 region.
``_gqa_dense_ws_kernel`` computes causal (or non-causal) dense attention with an optional
logit softcap over rectangular BSHD shapes, which is exactly the llama-8b-4k call the
four-item acceptance exercises. FP8 is out of scope per the task; fused RoPE and sliding
windows are separate programs in the aggregate module that are not composed into this
single-interface forward here, so ``refusal`` declines them loudly instead of guessing
their semantics.
"""

from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.gqa_dense_kernel import _gqa_dense_ws_kernel
from tileops.kernels.attention.call_spec import AttentionCall, GQADenseFwdInterface
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendGQADenseKernel"]

_INPUT_DTYPES = (torch.float16, torch.bfloat16)


class AscendGQADenseKernel(Kernel, GQADenseFwdInterface):
    """Ascend dense GQA over BSHD Q/K/V: the tuned one/row-per-head SIMD/cube program."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: AttentionCall) -> Optional[str]:
        """The calls this implementation serves.

        Dense 16-bit BSHD attention, optionally causal and optionally softcapped. FP8 is
        out of scope; fused RoPE and sliding windows are separate programs that this
        single-interface landing does not compose, so they are declined rather than run
        with guessed semantics.
        """
        if call.is_fp8:
            return "does not serve FP8"
        if call.fuse_rope:
            return "does not serve fused RoPE"
        if call.uses_sliding_window:
            return "does not serve sliding windows"
        if call.dtype not in _INPUT_DTYPES:
            return "requires float16 or bfloat16"
        if call.dim <= 0 or call.dim % 16 != 0:
            return "requires a head dimension that is a positive multiple of 16"
        if call.heads_kv <= 0 or call.heads % call.heads_kv != 0:
            return "requires H_kv > 0 and H divisible by H_kv"
        if call.batch <= 0 or call.max_seqlen_q <= 0 or call.seqlen_kv <= 0:
            return "requires positive shapes"
        return super().refusal(call)

    def __init__(self, call: AttentionCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        # The tuned body compiles lazily: importing it must not build a program.
        self._kernel = None

    def _program(self):
        """Build (once) the factory's callable over ``(q, k, v)`` for this call shape."""
        if self._kernel is None:
            c = self.call
            self._kernel = _gqa_dense_ws_kernel(
                c.batch,
                c.heads,
                c.heads_kv,
                c.dim,
                c.max_seqlen_q,
                c.seqlen_kv,
                bool(c.is_causal),
                c.sm_scale,
                c.softcap,
                self.dtype,
            )
        return self._kernel

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_scale: Optional[torch.Tensor] = None,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._require_devices(q=q, k=k, v=v)
        c = self.call
        if q_scale is not None or k_scale is not None or v_scale is not None:
            raise ValueError("AscendGQADenseKernel does not serve FP8 scales")
        if rope_cos is not None or rope_sin is not None:
            raise ValueError("AscendGQADenseKernel does not serve fused RoPE")
        expected = (c.batch, c.max_seqlen_q, c.heads, c.dim)
        if tuple(q.shape) != expected:
            raise ValueError(f"q must be {expected}, got {tuple(q.shape)}")
        if tuple(k.shape) != (c.batch, c.seqlen_kv, c.heads_kv, c.dim):
            raise ValueError(
                f"k must be {(c.batch, c.seqlen_kv, c.heads_kv, c.dim)}, got {tuple(k.shape)}"
            )
        if tuple(v.shape) != tuple(k.shape):
            raise ValueError(f"v must be shaped like k, got {tuple(v.shape)}")
        # The tuned body allocates the output (out_idx) and reads q/k/v only.
        return self._program()(q, k, v)


register_kernel_type("GQADenseFwdOp", "ascend", AscendGQADenseKernel)
