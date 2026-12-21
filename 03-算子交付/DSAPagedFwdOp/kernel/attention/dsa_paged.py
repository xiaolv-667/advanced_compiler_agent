"""Ascend sparse MLA decode over the FlashMLA DeepSeek-V3.2 FP8 paged cache.

One work item per ``(batch, query, head)``. Each item resolves its selected positions
through the block table, decodes the FP8 rows it lands on, and reduces them with an
online max/sum so the log-sum-exp falls out in the same pass.

Cache rows are read through three typed views of one buffer 閳?``uint8`` for the FP8 codes,
``float32`` for the per-128 scales, ``bfloat16`` for the rope suffix 閳?so no pass has to
reinterpret the whole 656-byte row across dtypes. Every stage runs on the scalar engine:
a scalar read of DMA-loaded buffers is the form that reproduces the reference here, while
mixing compute engines lost whole blocks (see ``docs/ascend950/development.md``).

The value pass re-decodes each row per latent channel instead of staging the selected
value matrix, which keeps UB flat but repeats the decode; this is a correctness-first
schedule, and 鎼侾erformance in the report quantifies the gap to the roofline.
"""

import functools
from typing import ClassVar

import torch

from tileops.kernels.ascend.attention.dsa_cube import (
    _score_plan,
    _value_plan,
    gather_keys,
    s01_mix,
    s23_mix,
    scores,
    softmax_rows,
    value_rows,
)
from tileops.kernels.attention.call_spec import DSAPagedCall, DSAPagedFwdInterface
from tileops.kernels.kernel_base import Entry, Kernel

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    T = None

_LATENT = 512
_TAIL = 64
_GROUP = 128
_SCALE_BYTES = 16
_ROW = 656
_EMBED = _LATENT + _TAIL
_LANES = 64
_BLOCKS = 56  # 950PR vector cores (scalar fallback)
_NEG = -3.0e38


@functools.lru_cache(maxsize=32)
def _build(
    batch: int,
    seq_len: int,
    heads: int,
    topk: int,
    page_size: int,
    pages: int,
    table_width: int,
    scale: float,
    blocks: int,
):
    works = batch * seq_len * heads
    per_query = seq_len * heads

    @T.prim_func
    def main(
        Q: T.Tensor((batch, seq_len, heads, _EMBED), "bfloat16"),
        CacheU8: T.Tensor((pages * page_size, _ROW), "uint8"),
        CacheF32: T.Tensor((pages * page_size, _ROW // 4), "float32"),
        CacheBf16: T.Tensor((pages * page_size, _ROW // 2), "bfloat16"),
        Table: T.Tensor((batch, table_width), "int32"),
        Lens: T.Tensor((batch,), "int32"),
        Index: T.Tensor((batch, seq_len, topk), "int32"),
        O: T.Tensor((batch, seq_len, heads, _LATENT), "bfloat16"),
        Lse: T.Tensor((batch, seq_len, heads), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            score = T.alloc_shared((topk,), "float32")
            prob = T.alloc_shared((topk,), "float32")
            stats = T.alloc_shared((2,), "float32")
            out_row = T.alloc_shared((_LATENT,), "bfloat16")
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    b = work // per_query
                    s = (work // heads) % seq_len
                    head = work % heads
                    with T.SimtVF(threads=_LANES):
                        # Scores: each selected position's 576-wide dot, with dead slots
                        # (-1 pads, and positions at or past cache_seqlens) as -inf.
                        for _ in T.Parallel(1):
                            stats[0] = T.float32(_NEG)
                            for kk in T.serial(topk):
                                position = Index[b, s, kk]
                                dot = T.alloc_local((1,), "float32")
                                dot[0] = T.float32(0.0)
                                if position >= 0 and position < Lens[b]:
                                    page = position // page_size
                                    row = Table[b, page] * page_size + position % page_size
                                    for j in T.serial(_LATENT):
                                        code = T.reinterpret(CacheU8[row, j], "float8_e4m3fn")
                                        dot[0] = (
                                            dot[0]
                                            + T.cast(Q[b, s, head, j], "float32")
                                            * T.cast(code, "float32")
                                            * CacheF32[row, _LATENT // 4 + j // _GROUP]
                                        )
                                    for j in T.serial(_TAIL):
                                        dot[0] = dot[0] + T.cast(
                                            Q[b, s, head, _LATENT + j], "float32"
                                        ) * T.cast(
                                            CacheBf16[row, (_LATENT + _SCALE_BYTES) // 2 + j],
                                            "float32",
                                        )
                                    score[kk] = dot[0] * T.float32(scale)
                                    stats[0] = T.max(stats[0], score[kk])
                                else:
                                    score[kk] = T.float32(_NEG)
                            stats[1] = T.float32(0.0)
                            for kk in T.serial(topk):
                                prob[kk] = T.exp(score[kk] - stats[0])
                                stats[1] = stats[1] + prob[kk]
                            Lse[b, s, head] = T.log(stats[1]) + stats[0]
                        # Values: one lane per latent channel, rows re-decoded in place.
                        for j in T.Parallel(_LATENT):
                            total = T.alloc_local((1,), "float32")
                            total[0] = T.float32(0.0)
                            for kk in T.serial(topk):
                                position = Index[b, s, kk]
                                if position >= 0 and position < Lens[b]:
                                    page = position // page_size
                                    row = Table[b, page] * page_size + position % page_size
                                    code = T.reinterpret(CacheU8[row, j], "float8_e4m3fn")
                                    total[0] = (
                                        total[0]
                                        + prob[kk]
                                        * T.cast(code, "float32")
                                        * CacheF32[row, _LATENT // 4 + j // _GROUP]
                                    )
                            out_row[j] = T.cast(total[0] / stats[1], "bfloat16")
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(out_row[:_LATENT], O[b, s, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


class AscendDSAPagedKernel(Kernel, DSAPagedFwdInterface):
    """Sparse MLA decode: FP8 paged cache, block-table resolution, log-sum-exp."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def entry_for(cls, call: DSAPagedCall) -> Entry:
        return call, lambda: cls(call)

    @classmethod
    def refusal(cls, call: DSAPagedCall):
        if call.batch <= 0 or call.seq_len <= 0 or call.heads <= 0:
            return "requires positive batch, query and head extents"
        if call.topk <= 0:
            return "requires at least one selected position"
        if call.page_size <= 0:
            return "requires a positive page size"
        if call.sm_scale is not None and call.sm_scale != call.sm_scale:
            return "requires a finite sm_scale"
        return super().refusal(call)

    def __init__(self, call: DSAPagedCall):
        """Specialize the call's extents, page geometry and scale."""
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.scale = _EMBED**-0.5 if call.sm_scale is None else float(call.sm_scale)

    def forward(self, q, kv_cache, block_table, cache_seqlens, indices):
        """Attend each query row to its selected positions; return the output and its LSE."""
        c = self.call
        if tuple(q.shape) != (c.batch, c.seq_len, c.heads, _EMBED) or q.dtype != torch.bfloat16:
            raise ValueError("q must be bfloat16 (batch, seq_len, heads, 576)")
        if kv_cache.dtype != torch.uint8 or kv_cache.shape[-1] != _ROW:
            raise ValueError("kv_cache must be uint8 rows of 656 bytes")
        if tuple(block_table.shape) != (c.batch, int(block_table.shape[1])):
            raise ValueError("block_table must be (batch, table_width)")
        if tuple(cache_seqlens.shape) != (c.batch,):
            raise ValueError("cache_seqlens must be (batch,)")
        if tuple(indices.shape) != (c.batch, c.seq_len, c.topk):
            raise ValueError("indices must be (batch, seq_len, topk)")
        tasks = c.batch * c.seq_len
        if _score_plan(c.heads, c.topk) is not None and _value_plan(c.heads, c.topk) is not None:
            if c.heads <= 128 and c.topk % 128 == 0:
                if (
                    tasks >= 32
                    and c.heads in (64, 128)
                    and c.topk <= 2048
                ):
                    # Large task counts amortize a fused softmax + value MixedKernel;
                    # it reads the s01_mix outputs directly in their padded layout.
                    out, flat_lse = s23_mix(
                        indices, block_table, kv_cache, cache_seqlens,
                        q.view(tasks, c.heads, _EMBED), self.scale,
                    )
                else:
                    # Fused s0+s1: one MixedKernel dequantizes 128-row tiles and scores
                    # them; the score and the 512-wide latent value both stay on-chip.
                    score, values = s01_mix(
                        indices, block_table, kv_cache, cache_seqlens,
                        q.view(tasks, c.heads, _EMBED),
                    )
                    probs, flat_lse = softmax_rows(
                        score, indices.view(tasks, c.topk), cache_seqlens, self.scale
                    )
                    out = value_rows(probs, values)
            else:
                # The matrix-unit pipeline: dequantize the selected keys once, score them
                # all against each head, run the masked softmax, then contract with values.
                keys = gather_keys(indices, block_table, kv_cache, cache_seqlens)
                flat_keys = keys.view(tasks, c.topk, _EMBED)
                score = scores(q.view(tasks, c.heads, _EMBED), flat_keys)
                probs, flat_lse = softmax_rows(
                    score, indices.view(tasks, c.topk), cache_seqlens, self.scale
                )
                out = value_rows(probs, flat_keys)
            return (
                out.view(c.batch, c.seq_len, c.heads, _LATENT),
                flat_lse.view(c.batch, c.seq_len, c.heads),
            )
        return self._scalar(q, kv_cache, block_table, cache_seqlens, indices)

    def _scalar(self, q, kv_cache, block_table, cache_seqlens, indices):
        """One lane per key row, for a call no Cube tile covers."""
        c = self.call
        rows = kv_cache.reshape(-1, _ROW)
        pages = kv_cache.shape[0]
        table_width = int(block_table.shape[1])
        program = _build(
            c.batch,
            c.seq_len,
            c.heads,
            c.topk,
            c.page_size,
            pages,
            table_width,
            self.scale,
            min(_BLOCKS, c.batch * c.seq_len * c.heads),
        )
        out = torch.empty(
            (c.batch, c.seq_len, c.heads, _LATENT), dtype=torch.bfloat16, device=q.device
        )
        lse = torch.empty((c.batch, c.seq_len, c.heads), dtype=torch.float32, device=q.device)
        program(
            q,
            rows,
            rows.view(torch.float32),
            rows.view(torch.bfloat16),
            block_table,
            cache_seqlens,
            indices,
            out,
            lse,
        )
        return out, lse


if T is not None:
    from tileops.backend import register_kernel_type

    register_kernel_type("DSAPagedFwdOp", "ascend", AscendDSAPagedKernel)
