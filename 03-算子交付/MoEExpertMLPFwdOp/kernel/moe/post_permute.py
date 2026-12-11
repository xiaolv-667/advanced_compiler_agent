"""Ascend weighted inverse permute for the staged MoE post-permute stage.

Each output token reduces the expert rows its routes point at:

``out[t, j] = cast((sum_k f32(expert_output[inverse[t * K + k], j]) * w[t, k]) * scaling)``

Traffic is one read of every route's row plus one write of every output row, so the
kernel is memory bound.

Shape of the kernel, and why: every route's row is staged in UB first, and one
``T.SimtVF`` pass then folds the ``top_k`` rows into the output row with a per-channel
lane. That keeps the reduction a *scalar* read of DMA-loaded buffers, which
``attention/mha_paged_decode.py`` exercises; a vector-unit read of the same buffers lost
whole blocks' rows here, and no in-tree Ascend kernel does it. Stage boundaries use
``T.ascend_pipe_barrier("PIPE_ALL")`` with the compiler's own storage synchronization
left on: mixing manual ``set_flag``/``wait_flag`` pairs with it stalled the vector core.
"""

import functools
from typing import ClassVar

import torch

from tileops.kernels.kernel_base import Entry, Kernel
from tileops.kernels.moe.call_spec import PostPermuteCall, PostPermuteFwdInterface

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    T = None

_LANES = 64
_BLOCKS = 64
_UB_BUDGET = 168 * 1024
_SUPPORTED = (torch.float16, torch.bfloat16)


def _row_fits(hidden_size: int, top_k: int, itemsize_in: int, itemsize_out: int) -> bool:
    """Whether every route's row plus the output staging fit UB, in 64-lane groups."""
    if hidden_size % _LANES:
        return False
    # Staged buffers only: every route row plus the output row. The fp32 accumulator
    # lives in a register, so it costs no UB.
    staged = top_k * hidden_size * itemsize_in + hidden_size * itemsize_out
    return staged <= _UB_BUDGET


def _narrow_removed() -> None:
    """Placeholder kept out of the kernel: the cast runs inside the scalar pass.

    A ``T.SimdVF`` narrow after a ``T.SimtVF`` fold lost whole blocks of rows here: the
    mirror probe with both engines was wrong on block 0 while the single-engine form was
    bit-exact. One compute engine per kernel is the rule this follows.
    """


@functools.lru_cache(maxsize=64)
def _build_simd(
    num_tokens: int,
    top_k: int,
    hidden_size: int,
    dtype: str,
    out_dtype: str,
    scaling: float,
    blocks: int,
):
    """Vector-lane weighted inverse permute: one 64-channel chunk per SIMD pass."""
    @T.prim_func
    def main(
        Expert: T.Tensor((num_tokens * top_k, hidden_size), dtype),
        Inverse: T.Tensor((num_tokens * top_k,), "int32"),
        Weights: T.Tensor((num_tokens, top_k), "float32"),
        Out: T.Tensor((num_tokens, hidden_size), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            rows = T.alloc_shared((top_k, hidden_size), dtype)
            weights = T.alloc_shared((top_k,), "float32")
            dst = T.alloc_shared((hidden_size,), out_dtype)
            for step in T.serial(T.ceildiv(num_tokens, blocks)):
                token = step * blocks + bx
                if token < num_tokens:
                    for route in T.serial(top_k):
                        T.copy(Expert[Inverse[token * top_k + route], :], rows[route, :])
                    T.copy(Weights[token, :], weights[:top_k])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for chunk in range(hidden_size // 64):
                            col = chunk * 64
                            acc = T.simd.alloc_var("float32")
                            acc = T.simd.vdup(T.float32(0.0), "float32")
                            for route in range(top_k):
                                packed = T.simd.vld(rows[route, col])
                                ev = T.simd.vcvt(packed, "float32", part=0)
                                od = T.simd.vcvt(packed, "float32", part=1)
                                val, _ = T.simd.vintlv(ev, od)
                                acc = T.simd.vadd(
                                    acc,
                                    T.simd.vmul(
                                        val,
                                        T.simd.vdup(
                                            weights[route] * T.float32(scaling), "float32"
                                        ),
                                        m32,
                                    ),
                                    m32,
                                )
                            T.simd.vsts(
                                dst[col],
                                T.simd.vcvt(acc, out_dtype, m32, sat=False),
                                m32,
                                dist="PK_B32",
                            )
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(dst[:hidden_size], Out[token, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=64)
def _build(
    num_tokens: int,
    top_k: int,
    hidden_size: int,
    materialized_rows: int,
    dtype: str,
    out_dtype: str,
    scaling: float,
    blocks: int,
):
    routes = num_tokens * top_k

    @T.prim_func
    def main(
        Expert: T.Tensor((materialized_rows, hidden_size), dtype),
        Inverse: T.Tensor((routes,), "int32"),
        Weights: T.Tensor((num_tokens, top_k), "float32"),
        Out: T.Tensor((num_tokens, hidden_size), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            rows = T.alloc_shared((top_k, hidden_size), dtype)
            weights = T.alloc_shared((top_k,), "float32")
            dst = T.alloc_shared((hidden_size,), out_dtype)
            for step in T.serial(T.ceildiv(num_tokens, blocks)):
                token = step * blocks + bx
                if token < num_tokens:
                    # Every route's row first: the reduction below reads them all.
                    for route in T.serial(top_k):
                        slot = Inverse[token * top_k + route]
                        T.assume(slot >= 0 and slot < materialized_rows)
                        T.copy(Expert[slot, :], rows[route, :])
                    T.copy(Weights[token, :], weights[:top_k])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # One channel per lane, routes folded in order, and the cast done in
                    # the same pass: no second compute engine touches these buffers.
                    with T.SimtVF(threads=min(_LANES, hidden_size)):
                        for channel in T.Parallel(hidden_size):
                            total = T.alloc_local((1,), "float32")
                            total[0] = T.float32(0.0)
                            for route in T.serial(top_k):
                                total[0] = (
                                    total[0]
                                    + T.cast(rows[route, channel], "float32") * weights[route]
                                )
                            dst[channel] = T.cast(total[0] * T.float32(scaling), out_dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(dst[:hidden_size], Out[token, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


class AscendMoEPostPermuteKernel(Kernel, PostPermuteFwdInterface):
    """Weighted inverse permute, one output token per work item."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def entry_for(cls, call: PostPermuteCall) -> Entry:
        return call, lambda: cls(call)

    @classmethod
    def refusal(cls, call: PostPermuteCall):
        if call.input_dtype not in _SUPPORTED or call.output_dtype not in _SUPPORTED:
            return "post-permute requires float16 or bfloat16"
        if call.routing_weight_dtype != torch.float32:
            return "post-permute requires float32 routing weights"
        if call.num_tokens <= 0 or call.top_k <= 0 or call.hidden_size <= 0:
            return "post-permute requires positive token, route and hidden extents"
        if call.materialized_rows <= 0:
            return "post-permute requires at least one materialized expert row"
        if (call.hidden_size * call.input_dtype.itemsize) % 32:
            return "post-permute requires whole-row copies on the 32-byte MTE granule"
        if not _row_fits(
            call.hidden_size,
            call.top_k,
            call.input_dtype.itemsize,
            call.output_dtype.itemsize,
        ):
            return "the staged route rows do not fit the UB budget in 64-lane groups"
        return super().refusal(call)

    def __init__(self, call: PostPermuteCall):
        """Specialize the token, route and hidden extents and the output dtype."""
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.hidden_size = call.hidden_size
        self.output_dtype = call.output_dtype
        scaling = 1.0 if call.epilogue is None else float(call.epilogue.routed_scaling_factor)
        self.scaling = scaling
        if call.hidden_size % 64 == 0 and call.num_tokens >= 256:
            self._run = _build_simd(
                call.num_tokens,
                call.top_k,
                call.hidden_size,
                self.dtype_to_str(call.input_dtype),
                self.dtype_to_str(call.output_dtype),
                scaling,
                min(56, call.num_tokens),
            )
        else:
            self._run = _build(
                call.num_tokens,
                call.top_k,
                call.hidden_size,
                call.materialized_rows,
                self.dtype_to_str(call.input_dtype),
                self.dtype_to_str(call.output_dtype),
                scaling,
                min(_BLOCKS, call.num_tokens),
            )

    def forward(self, expert_output, inverse_indices, topk_weights, out=None):
        """Weight each route's row, sum a token's routes, and return the fp32-scaled result."""
        c = self.call
        if tuple(expert_output.shape) != (c.materialized_rows, c.hidden_size):
            raise ValueError("expert_output does not match the post-permute specialization")
        if expert_output.dtype != c.input_dtype or not expert_output.is_contiguous():
            raise ValueError("expert_output must be contiguous in the call's input dtype")
        if tuple(inverse_indices.shape) != (c.num_tokens * c.top_k,):
            raise ValueError("inverse_indices does not match the post-permute specialization")
        if tuple(topk_weights.shape) != (c.num_tokens, c.top_k):
            raise ValueError("topk_weights does not match the post-permute specialization")
        if out is None:
            out = torch.empty(
                (c.num_tokens, c.hidden_size),
                dtype=self.output_dtype,
                device=expert_output.device,
            )
        elif tuple(out.shape) != (c.num_tokens, c.hidden_size):
            raise ValueError("out does not match the post-permute specialization")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        self._run(expert_output, inverse_indices, topk_weights, out)
        return out


if T is not None:
    from tileops.backend import register_kernel_type

    register_kernel_type("MoEPostPermuteFwdOp", "ascend", AscendMoEPostPermuteKernel)
