"""Ascend shared expert MLP: the dense gated MLP of an MoE layer, over every token.

Thin adapter over the landed ascend kernel bodies in ``shared_expert_kernel.py`` (both
factories copied verbatim from the verified ascend artifacts of this same op: the dense
``_gemm_basic_kernel`` that serves both matrix stages and the Vector
``_silu_mul_fused_kernel`` that serves the gated activation). The interface and
``SharedExpertMLPCall`` are the delivery repo's; this adapter only maps one call onto the
three stages and adds no tiling of its own.

The operand contract is the one ``SharedExpertMLPFwdInterface.forward`` states::

    gate_up = (hidden @ w_gate_up.T)                  # [T, 2S], fp32 accumulate -> dtype
    act     = silu(gate_up[:, :S]) * gate_up[:, S:]   # fp32 math        -> dtype
    out     = act @ w_down.T                          # [T, H], fp32 accumulate -> dtype
"""

from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.moe import shared_expert_kernel as _body
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe.call_spec import SharedExpertMLPCall, SharedExpertMLPFwdInterface

__all__ = ["AscendSharedExpertMLPKernel"]

_INPUT_DTYPES = (torch.float16, torch.bfloat16)
# The two dense GEMMs of the op: (n, k) of each contraction with ``trans_b=True``.
# gate/up: [T, H] x [2S, H].T -> [T, 2S]; down: [T, S] x [H, S].T -> [T, H].
_GEMM_KEYS = ("block_m", "block_n", "block_k", "num_stages")
_MIN_GEMM_N = 64  # the landed GEMM's N window is end-aligned, so n >= block_n >= 64


class AscendSharedExpertMLPKernel(Kernel, SharedExpertMLPFwdInterface):
    """Both matmuls on the Ascend cube unit, the gated activation on the vector unit."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: SharedExpertMLPCall) -> Optional[str]:
        if call.dtype not in _INPUT_DTYPES:
            return "serves float16 and bfloat16 tokens and weights"
        if call.num_tokens < 1:
            return "requires at least one token"
        # gate/up is [T, H] x [2S, H].T (n = 2S, k = H); down is [T, S] x [H, S].T (n = H, k = S).
        if call.hidden_size < _MIN_GEMM_N:
            return f"requires hidden_size >= {_MIN_GEMM_N} (down-projection N extent)"
        if 2 * call.ffn_size < _MIN_GEMM_N:
            return f"requires ffn_size >= {_MIN_GEMM_N // 2} (gate/up N extent is 2 * ffn_size)"
        return super().refusal(call)

    def __init__(self, call: SharedExpertMLPCall, config: Optional[dict] = None) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self.num_tokens = call.num_tokens
        self.hidden_size = call.hidden_size
        self.ffn_size = call.ffn_size
        self.config = self.default_config if config is None else {**self.default_config, **config}
        dtype = _body._dtype_name(self.dtype)

        # One build per call identity (the default ``entry_for`` keys on the call spec).
        self._gate_up = _body._gemm_basic_kernel(
            self.num_tokens, 2 * self.ffn_size, self.hidden_size, False, True, dtype
        )
        self._down = _body._gemm_basic_kernel(
            self.num_tokens, self.hidden_size, self.ffn_size, False, True, dtype
        )
        self._silu_mul = _body._silu_mul_fused_kernel(self.num_tokens, self.ffn_size, dtype)
        # Compile now: both factories cache per shape, so this is paid once per entry, and a
        # toolchain refusal surfaces at construction rather than inside the first call.
        self._gate_up_kernel = self._gate_up(**self.gemm_config)
        self._down_kernel = self._down(**self.gemm_config)
        self._silu_mul_kernel = self._silu_mul(**self.act_config)

    @property
    def default_config(self) -> dict:
        """Dense-GEMM tiles of the landed factory plus the activation tiles of the wrapper."""
        return {**_body.DEFAULT_GEMM_CONFIG, "act_block_m": 128, "act_block_n": 256}

    @property
    def gemm_config(self) -> dict:
        """Tiling passed to both dense-GEMM stages."""
        return {key: self.config[key] for key in _GEMM_KEYS}

    @property
    def act_config(self) -> dict:
        """Tiling passed to the gated activation, in the activation factory's own names."""
        return {"block_m": self.config["act_block_m"], "block_n": self.config["act_block_n"]}

    def forward(
        self, hidden: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor
    ) -> torch.Tensor:
        """Apply ``down(silu(hidden @ gate.T) * (hidden @ up.T))`` to every token.

        Args:
            hidden: ``(num_tokens, hidden_size)`` contiguous, ``dtype``; read only.
            w_gate_up: ``(2 * ffn_size, hidden_size)`` contiguous, ``dtype``; the gate rows
                first, then the up rows.
            w_down: ``(hidden_size, ffn_size)`` contiguous, ``dtype``.

        Returns:
            A new ``(num_tokens, hidden_size)`` tensor in ``dtype``.
        """
        self._require_devices(hidden=hidden, w_gate_up=w_gate_up, w_down=w_down)
        tokens, hidden_size, ffn_size = self.num_tokens, self.hidden_size, self.ffn_size
        if tuple(hidden.shape) != (tokens, hidden_size):
            raise ValueError(f"hidden must be ({tokens}, {hidden_size}), got {tuple(hidden.shape)}")
        if tuple(w_gate_up.shape) != (2 * ffn_size, hidden_size):
            raise ValueError(
                f"w_gate_up must be ({2 * ffn_size}, {hidden_size}), got {tuple(w_gate_up.shape)}"
            )
        if tuple(w_down.shape) != (hidden_size, ffn_size):
            raise ValueError(
                f"w_down must be ({hidden_size}, {ffn_size}), got {tuple(w_down.shape)}"
            )
        if hidden.dtype is not self.dtype or w_gate_up.dtype is not self.dtype:
            raise TypeError("hidden, w_gate_up and w_down must match the kernel dtype")

        gate_up = self._gate_up_kernel(hidden, w_gate_up)  # [T, 2S] in dtype
        activated = self._silu_mul_kernel(gate_up)  # [T, S] in dtype
        return self._down_kernel(activated, w_down)  # [T, H] in dtype


register_kernel_type("SharedExpertMLPFwdOp", "ascend", AscendSharedExpertMLPKernel)
