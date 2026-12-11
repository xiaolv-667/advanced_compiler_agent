"""Stable, tight MoE routing for Ascend 950, using TileLang's Ascend dialect."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.moe.call_spec import PrePermuteCall, PrePermuteFwdInterface
from tileops.backend._registry import register_kernel_type

__all__ = ["AscendMoEPrePermuteKernel"]


def route_pass_configs():
    """Keep the explicit DMA/vector/scalar dependencies and separate UB buffers."""
    return {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    }


def _floor_pow2(n: int) -> int:
    """Largest power of two ``<= n`` (``n >= 1``)."""
    p = 1
    while p * 2 <= n:
        p *= 2
    return p


@functools.lru_cache(maxsize=1)
def _grid_blocks(fallback: int = 64) -> int:
    """One block per vector core, floored to a power of two.

    Every block recounts the whole routing table so that none waits on another; a grid
    wider than one AIV wave therefore duplicates that table in a partial second wave for
    no extra scatter parallelism. This SKU reports 56 vector cores
    (``get_num_vector_cores``), so the floor is 32 instead of a fixed 64; on the canonical
    64/72-core SKUs it stays 64. Falls back to ``fallback`` if the live query raises,
    rather than failing the build. Lazy, because the query touches the device.
    """
    try:
        from tilelang.carver.arch.driver import get_num_vector_cores

        queried = get_num_vector_cores(device_id=0)
    except Exception:
        queried = None
    if not queried:
        return fallback
    return _floor_pow2(int(queried))


def make_route_fused(
    num_tokens: int,
    hidden_size: int,
    top_k: int,
    num_experts: int,
    dtype: str,
    grid_blocks: int,
):
    """Compute stable route destinations locally, then read each token only once.

    Each block counts all routes, avoiding a global barrier or a second launch.
    Only block zero writes the shared metadata outputs. Other blocks use their
    own UB inverse indices to scatter disjoint tokens' routes. The grid is capped at
    *grid_blocks*, the width of one vector-core wave (:func:`_grid_blocks`).
    """
    num_routes = num_tokens * top_k
    padded_routes = (num_routes + 63) // 64 * 64
    # Route ids are copied as the [tokens, top_k] tensor the call already holds, so the
    # caller passes no flattened view (a host-side ~0.7 us per call, on the critical path
    # before the launch). The extra rows pad the buffer the 64-lane loads read past the
    # last route, as the flattened buffer used to.
    pad_rows = (64 + top_k - 1) // top_k
    # Small rows make the scatter's read-before-write chain DMA-latency bound: a 128-wide
    # row is 256 B and each token paid a full round trip. Read whole groups of tokens with
    # one 2-D DMA instead (prefill-t512 H=128: kernel 6.0 -> 2.6 us). Wide rows are
    # bandwidth bound and already amortize the trip, so they keep one row per read.
    rows_per_read = max(1, min(8, 16384 // (hidden_size * 2)))
    # One block per vector core, at most, and never more blocks than whole groups so the
    # grouped path covers every token (decode-t32 H=128: 32 -> 4 blocks, 1.8 -> 1.5 us).
    blocks = min(num_tokens, grid_blocks, max(1, num_tokens // rows_per_read))

    @T.prim_func
    def main(
        x: T.Tensor((num_tokens, hidden_size), dtype),
        ids: T.Tensor((num_tokens, top_k), "int32"),
        y: T.Tensor((num_routes, hidden_size), dtype),
        ends: T.Tensor((num_experts,), "int32"),
        inverse: T.Tensor((num_routes,), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            ids_ub = T.alloc_shared((num_tokens + pad_rows, top_k), "int32")
            inverse_ub = T.alloc_shared((padded_routes,), "int32")
            ends_ub = T.alloc_shared((num_experts,), "int32")
            row_ub = T.alloc_shared((rows_per_read, hidden_size), dtype)
            T.copy(ids, ids_ub[:num_tokens, :])
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                full = T.simd.pset(32)
                offset = T.simd.alloc_var("int32")
                offset = T.simd.vdup(0, "int32", full)
                for expert in T.serial(num_experts):
                    for chunk in T.serial(padded_routes // 64):
                        valid = T.simd.update_mask(T.min(64, num_routes - chunk * 64), 32)
                        start = chunk * 64
                        values = T.simd.vld(ids_ub[start // top_k, start % top_k])
                        selected = T.simd.vcmps(values, expert, valid, "eq")
                        prefix = T.simd.vusqz(selected, "int32")
                        rank = T.simd.vadd(prefix, offset, full)
                        T.simd.vsts(inverse_ub[chunk * 64], rank, selected)
                        flags = T.simd.vdup(1, "int32", selected)
                        count = T.simd.vcadd(flags, full)
                        offset = T.simd.vadd(offset, T.simd.vdupv(count, full), full)
                    T.simd.vsts(ends_ub[expert], offset, full, dist="ONEPT_B32")
            # Scalar destination loads must observe the vector prefix results.
            T.ascend_set_flag("V_S", 0)
            T.ascend_wait_flag("V_S", 0)
            if bx == 0:
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(ends_ub, ends)
                T.copy(inverse_ub[:num_routes], inverse)
            if rows_per_read > 1:
                # One read per group; each block takes a contiguous run of the group.
                group_tokens = blocks * rows_per_read
                full_groups = num_tokens // group_tokens
                remainder = num_tokens - full_groups * group_tokens
                if full_groups > 0:
                    for step in T.serial(full_groups):
                        base = step * group_tokens + bx * rows_per_read
                        T.ascend_set_flag("MTE3_MTE2", 0)
                        T.ascend_wait_flag("MTE3_MTE2", 0)
                        T.copy(x[base : base + rows_per_read, :], row_ub)
                        T.ascend_set_flag("MTE2_MTE3", 0)
                        T.ascend_wait_flag("MTE2_MTE3", 0)
                        for r in T.serial(rows_per_read):
                            for route in T.serial(top_k):
                                dest = inverse_ub[(base + r) * top_k + route]
                                T.copy(row_ub[r, :], y[dest, :])
                if remainder > 0:
                    for step in T.serial(T.ceildiv(remainder, blocks)):
                        token = full_groups * group_tokens + step * blocks + bx
                        if token < num_tokens:
                            T.ascend_set_flag("MTE3_MTE2", 0)
                            T.ascend_wait_flag("MTE3_MTE2", 0)
                            T.copy(x[token, :], row_ub[0, :])
                            T.ascend_set_flag("MTE2_MTE3", 0)
                            T.ascend_wait_flag("MTE2_MTE3", 0)
                            for route in T.serial(top_k):
                                dest = inverse_ub[token * top_k + route]
                                T.copy(row_ub[0, :], y[dest, :])
            else:
                for step in T.serial(T.ceildiv(num_tokens, blocks)):
                    token = step * blocks + bx
                    if token < num_tokens:
                        # Finish all K writes before reusing the row buffer.
                        T.ascend_set_flag("MTE3_MTE2", 0)
                        T.ascend_wait_flag("MTE3_MTE2", 0)
                        T.copy(x[token, :], row_ub[0, :])
                        T.ascend_set_flag("MTE2_MTE3", 0)
                        T.ascend_wait_flag("MTE2_MTE3", 0)
                        for route in T.serial(top_k):
                            dest = inverse_ub[token * top_k + route]
                            T.copy(row_ub[0, :], y[dest, :])
            T.ascend_set_flag("MTE3_S", 0)
            T.ascend_wait_flag("MTE3_S", 0)

    return main


@functools.lru_cache(maxsize=None)
def _compile(
    num_tokens: int,
    hidden_size: int,
    top_k: int,
    num_experts: int,
    dtype: str,
    grid_blocks: int,
):
    return tilelang.compile(
        make_route_fused(num_tokens, hidden_size, top_k, num_experts, dtype, grid_blocks),
        target="ascend",
        out_idx=[],
        pass_configs=route_pass_configs(),
    )


class AscendMoEPrePermuteKernel(Kernel, PrePermuteFwdInterface):
    """Tight physical-psum routing; equal expert IDs retain input route order."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: PrePermuteCall) -> str | None:
        if getattr(call.layout, "selection_key", None) != "tight_physical_psum":
            return "requires tight_physical_psum layout"
        if call.input_dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        if min(call.num_tokens, call.top_k, call.num_experts, call.hidden_size) <= 0:
            return "requires positive token, route, expert and hidden dimensions"
        if call.num_tokens * call.top_k > 1024 or call.num_experts > 1024:
            return "supports at most 1024 routes and 1024 experts"
        if call.hidden_size % 16 or call.hidden_size > 16384:
            return "requires hidden_size divisible by 16 and at most 16384"
        return super().refusal(call)

    def __init__(self, call: PrePermuteCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.input_dtype
        self._route = _compile(
            call.num_tokens,
            call.hidden_size,
            call.top_k,
            call.num_experts,
            self.dtype_str,
            _grid_blocks(),
        )

    def forward(self, hidden_states: torch.Tensor, local_expert_ids: torch.Tensor):
        self._require_devices(hidden_states=hidden_states, local_expert_ids=local_expert_ids)
        c = self.call
        if (
            hidden_states.shape != (c.num_tokens, c.hidden_size)
            or hidden_states.dtype != c.input_dtype
        ):
            raise ValueError("hidden_states does not match the pre-permute specialization")
        if (
            local_expert_ids.shape != (c.num_tokens, c.top_k)
            or local_expert_ids.dtype != torch.int32
        ):
            raise ValueError("local_expert_ids must match the specialization and have dtype int32")
        if not hidden_states.is_contiguous() or not local_expert_ids.is_contiguous():
            raise ValueError("pre-permute inputs must be contiguous")
        device = hidden_states.device
        routes = c.num_tokens * c.top_k
        output = torch.empty((routes, c.hidden_size), dtype=self.dtype, device=device)
        ends = torch.empty((c.num_experts,), dtype=torch.int32, device=device)
        inverse = torch.empty((routes,), dtype=torch.int32, device=device)
        self._route(hidden_states, local_expert_ids, output, ends, inverse)
        return output, ends, inverse


register_kernel_type("MoEPrePermuteFwdOp", "ascend", AscendMoEPrePermuteKernel)
