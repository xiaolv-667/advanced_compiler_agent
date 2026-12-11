"""Ascend 950 windowed top-k selection.

v1 delegates the selection itself to the device's ``torch.topk`` (CANN operator),
masking scores outside each row's window; the result matches the reference's
set/uniqueness/padding contract (indices are unsorted by design).
"""

from __future__ import annotations

from typing import ClassVar

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.attention.topk_select import (
    TopKSelectCall,
    TopKSelectFwdInterface,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendTopKSelectFwdKernel"]

# 单趟 SIMD 选择 kernel 的接线阈值：行数×行宽太小时 torch.topk 反而更快
# （smoke 1024x1024 = 1.05M 走原快路；wide 8192x4096 = 33.5M / b32-s2k 65536x8192
# = 537M 走 SIMD）。实测：SIMD 在 wide64k 0.36 ms vs torch.topk 2.3 ms，b32-s2k
# 2.65 ms vs 6.6 ms；smoke 形状 torch.topk ~0.03 ms 内核开销，SIMD 无优势。
_SIMD_MIN_ELEMS = 4_000_000
_SIMD_KERNELS: dict = {}


def _simd_kernel_for(call: TopKSelectCall):
    """按形状缓存 AscendTopKSelectSimdKernel（编译一次，重复用）。"""
    key = (call.batch, call.seq_len, call.seq_len_kv, call.topk)
    kern = _SIMD_KERNELS.get(key)
    if kern is None:
        from tileops.kernels.ascend.attention.topk_select_simd import (
            AscendTopKSelectSimdKernel,
        )

        kern = AscendTopKSelectSimdKernel(call)
        _SIMD_KERNELS[key] = kern
    return kern


class AscendTopKSelectFwdKernel(Kernel, TopKSelectFwdInterface):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if call.topk <= 0:
            return "requires a positive topk"
        if call.dtype != torch.float32:
            return f"requires float32 scores, got {call.dtype}"
        return None

    def __init__(self, call: TopKSelectCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call

    def forward(
        self, index_score: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
    ) -> torch.Tensor:
        call = self.call
        seq_len_kv = index_score.shape[2]
        out_dtype = call.out_dtype
        # Fast path: when every window covers the whole key axis there is nothing to mask
        # and nothing to pad. The reference's masked_fill + in-window gather + where then
        # reduce to a plain top-k, which removes two full passes over the score tensor
        # (2*B*S*kv_group*seq_len_kv*4 bytes, 4.3 GB for the b32-s2k case).
        covered = torch.all(starts == 0) & torch.all(ends >= seq_len_kv)
        if bool(covered.item()):
            batch, seq, _, groups = index_score.shape
            if groups == 1:
                # 单趟 SIMD 选择 kernel（Ascend 950 SimdVF）：全窗 + k<=64 + fp32 时可用。
                # 只在行数×行宽足够大时接（小形状 torch.topk 更快），失败一律回退。
                if batch * seq * seq_len_kv >= _SIMD_MIN_ELEMS:
                    try:
                        from tileops.kernels.ascend.attention.topk_select_simd import (
                            supports as _simd_supports,
                        )

                        if _simd_supports(call):
                            return _simd_kernel_for(call).forward(
                                index_score, starts, ends
                            )
                    except Exception:
                        pass
                # 把 kv 轴放到最后一维再 topk：CANN 在 (rows, Skv) 上的 topk 比
                # dim=2 的 (B,S,Skv,1) 快 1.5x（950 实测 6.36 vs 9.48 ms）。G==1 时
                # reshape 只是 view，不产生拷贝。
                flat = index_score.view(batch * seq, seq_len_kv)
                picked = torch.topk(flat, call.topk, dim=-1, sorted=False).indices
                # 契约输出是 (B, S, G, topk)，picked 的 [b*s][k] 展平后正好是 [b][s][0][k]
                return picked.view(batch, seq, 1, call.topk).to(out_dtype).contiguous()
            indexes = torch.topk(index_score, call.topk, dim=2, sorted=False).indices  # [B, S, topk, G]
            return indexes.permute(0, 1, 3, 2).to(out_dtype).contiguous()
        positions = torch.arange(seq_len_kv, device=index_score.device)
        valid = (positions.view(1, 1, -1, 1) >= starts[:, :, None, None]) & (
            positions.view(1, 1, -1, 1) < ends[:, :, None, None]
        )
        masked = index_score.masked_fill(~valid, float("-inf"))
        indexes = torch.topk(masked, call.topk, dim=2, sorted=False).indices  # [B, S, topk, G]
        indexes = indexes.permute(0, 1, 3, 2)
        in_window = (
            valid.expand(-1, -1, -1, index_score.shape[3])
            .permute(0, 1, 3, 2)
            .gather(-1, indexes)
        )
        padded = torch.where(
            in_window,
            indexes.to(out_dtype),
            torch.full(indexes.shape, seq_len_kv, dtype=out_dtype, device=index_score.device),
        )
        return padded.contiguous()


register_kernel_type("TopKSelectFwdOp", "ascend", AscendTopKSelectFwdKernel)

# v2 serves the wide-row / large-k shapes this file falls back to torch.topk for
# (`topk_select_simd` needs k<=64 and 2n<=65535, so `prefill-k2048` = 32768x65536 k=2048
# never reached it: 60.4 ms / MBU 9.3%).  v2 is a single-pass HBM read (bf16-domain coarse
# filter -> candidate pool -> host topk on the small pool); it registers itself under
# "ascend-v2" with preferred_over={"ascend"} and refuses every shape it does not serve, so
# small shapes keep this file's path unchanged.
from tileops.kernels.ascend.attention import topk_select_v2  # noqa: E402, F401
