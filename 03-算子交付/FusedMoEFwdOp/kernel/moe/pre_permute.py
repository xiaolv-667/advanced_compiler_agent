"""Stable, tight MoE routing for Ascend 950, using TileLang's Ascend dialect."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe.call_spec import PrePermuteCall, PrePermuteFwdInterface

__all__ = ["AscendMoEPrePermuteKernel"]

# The tiled route pass keeps every route's ids and ranks in UB, so it serves the
# extents that fit 192 KiB. Larger calls take the torch path, which keeps the same
# order and writes the same layout.
_TILE_ROUTES = 4096
_TILE_EXPERTS = 1024
# Each block scans every expert across all routes, so the route pass only pays
# while ``routes * num_experts`` stays small; wide expert counts (decode with
# 128-256 experts and 4096 routes) run faster on the torch path (measured
# 2026-12-21: gpt-oss-20b prefill pre 58.8 -> 47.2 us, while qwen3/ds decode
# pre 64 -> 92 us and 70 -> 174 us).
_TILE_WORK = 1 << 17


def route_pass_configs():
    """Keep the explicit DMA/vector/scalar dependencies and separate UB buffers."""
    return {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    }


def make_route_fused(num_tokens: int, hidden_size: int, top_k: int, num_experts: int, dtype: str):
    """Compute stable route destinations locally, then read each token only once.

    Each block counts all routes, avoiding a global barrier or a second launch.
    Only block zero writes the shared metadata outputs. Other blocks use their
    own UB inverse indices to scatter disjoint tokens' routes.
    """
    num_routes = num_tokens * top_k
    padded_routes = (num_routes + 63) // 64 * 64
    blocks = min(num_tokens, 64)

    @T.prim_func
    def main(
        x: T.Tensor((num_tokens, hidden_size), dtype),
        ids: T.Tensor((num_routes,), "int32"),
        y: T.Tensor((num_routes, hidden_size), dtype),
        ends: T.Tensor((num_experts,), "int32"),
        inverse: T.Tensor((num_routes,), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            ids_ub = T.alloc_shared((padded_routes,), "int32")
            inverse_ub = T.alloc_shared((padded_routes,), "int32")
            ends_ub = T.alloc_shared((num_experts,), "int32")
            row_ub = T.alloc_shared((hidden_size,), dtype)
            T.copy(ids, ids_ub[:num_routes])
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                full = T.simd.pset(32)
                offset = T.simd.alloc_var("int32")
                offset = T.simd.vdup(0, "int32", full)
                for expert in T.serial(num_experts):
                    for chunk in T.serial(padded_routes // 64):
                        valid = T.simd.update_mask(T.min(64, num_routes - chunk * 64), 32)
                        values = T.simd.vld(ids_ub[chunk * 64])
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
            for step in T.serial(T.ceildiv(num_tokens, blocks)):
                token = step * blocks + bx
                if token < num_tokens:
                    # Finish all K writes before reusing the row buffer.
                    T.ascend_set_flag("MTE3_MTE2", 0)
                    T.ascend_wait_flag("MTE3_MTE2", 0)
                    T.copy(x[token, :], row_ub)
                    T.ascend_set_flag("MTE2_MTE3", 0)
                    T.ascend_wait_flag("MTE2_MTE3", 0)
                    for route in T.serial(top_k):
                        dest = inverse_ub[token * top_k + route]
                        T.copy(row_ub, y[dest, :])
            T.ascend_set_flag("MTE3_S", 0)
            T.ascend_wait_flag("MTE3_S", 0)

    return main


def _wide_blocks(num_tokens: int, hidden_size: int, top_k: int, num_experts: int) -> int:
    """Block count for the three-pass wide routing when its UB budget fits, else 0.

    The prefix kernel stages ``counts`` and ``base`` entirely in UB, so both
    workspace copies share a 160 KiB budget; the scatter kernel stages one
    chunk's ids/inverse plus a hidden row.  Only multiples of 64 experts keep
    the SIMD total/prefix loops full-width.
    """
    if num_experts % 64:
        return 0
    budget = (160 * 1024) // (8 * num_experts)
    if budget < 1:
        return 0
    blocks = min(56, num_tokens, budget)
    chunk_tokens = (num_tokens + blocks - 1) // blocks
    max_routes = chunk_tokens * top_k
    if 2 * blocks * num_experts * 4 + 4 * num_experts * 4 > 200 * 1024:
        return 0
    if max_routes * 4 * 2 + 2 * num_experts * 4 + hidden_size * 2 > 200 * 1024:
        return 0
    return blocks


def make_route_wide(num_tokens: int, hidden_size: int, top_k: int, num_experts: int, dtype: str):
    """Three-pass stable routing for extents too wide for the single-pass fused route.

    Pass 1 (hist): every block histograms its contiguous token chunk into a
    ``[blocks, E]`` count table instead of every block rescanning all routes
    across all experts.  Pass 2 (prefix): one block turns the counts into the
    cumulative ``ends``, the per-expert offsets, and each block's starting row
    ``base[bx, e]`` via SIMD column-wise accumulation.  Pass 3 (scatter): each
    block derives its chunk's ``inverse`` ranks from its own ``base`` row, reads
    every token's hidden row once, and scatters its K destination rows.
    """
    routes = num_tokens * top_k
    blocks = _wide_blocks(num_tokens, hidden_size, top_k, num_experts)
    if blocks <= 0:
        raise ValueError("wide route requires a supported UB budget and 64-aligned experts")
    chunk_tokens = (num_tokens + blocks - 1) // blocks
    max_chunk_routes = chunk_tokens * top_k
    e_chunks = num_experts // 64
    total_counts = blocks * num_experts

    @T.prim_func
    def hist(ids: T.Tensor((routes,), "int32"), counts: T.Tensor((total_counts,), "int32")):
        with T.Kernel(blocks) as bx:
            ids_ub = T.alloc_shared((max_chunk_routes,), "int32")
            cnt_ub = T.alloc_shared((num_experts,), "int32")
            t0 = bx * chunk_tokens
            for e in T.serial(num_experts):
                cnt_ub[e] = 0
            if t0 < num_tokens:
                n_tok = T.min(chunk_tokens, num_tokens - t0)
                n_routes = n_tok * top_k
                r0 = t0 * top_k
                T.copy(ids[r0 : r0 + n_routes], ids_ub[0:n_routes])
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                for i in T.serial(n_routes):
                    e = ids_ub[i]
                    cnt_ub[e] = cnt_ub[e] + 1
            T.ascend_set_flag("S_MTE3", 0)
            T.ascend_wait_flag("S_MTE3", 0)
            T.copy(cnt_ub, counts[bx * num_experts : bx * num_experts + num_experts])

    @T.prim_func
    def prefix(
        counts: T.Tensor((total_counts,), "int32"),
        base: T.Tensor((total_counts,), "int32"),
        ends: T.Tensor((num_experts,), "int32"),
        offsets: T.Tensor((num_experts,), "int32"),
    ):
        with T.Kernel(1) as bx:
            cnt_all = T.alloc_shared((total_counts,), "int32")
            base_all = T.alloc_shared((total_counts,), "int32")
            tot_ub = T.alloc_shared((num_experts,), "int32")
            offs_ub = T.alloc_shared((num_experts,), "int32")
            ends_ub = T.alloc_shared((num_experts,), "int32")
            cur_ub = T.alloc_shared((num_experts,), "int32")
            T.copy(counts, cnt_all)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                full = T.simd.pset(32)
                for c in range(e_chunks):
                    acc = T.simd.alloc_local(1, "int32")
                    acc[0] = T.simd.vdup(0, "int32", full)
                    for b in T.serial(blocks):
                        acc[0] = T.simd.vadd(
                            acc[0], T.simd.vld(cnt_all[b * num_experts + c * 64]), full
                        )
                    T.simd.vsts(tot_ub[c * 64], acc[0], full)
            T.ascend_set_flag("V_S", 0)
            T.ascend_wait_flag("V_S", 0)
            run = T.alloc_var("int32", init=0)
            for e in T.serial(num_experts):
                offs_ub[e] = run
                cur_ub[e] = run
                run = run + tot_ub[e]
                ends_ub[e] = run
            T.ascend_set_flag("S_MTE3", 0)
            T.ascend_wait_flag("S_MTE3", 0)
            T.copy(offs_ub, offsets)
            T.copy(ends_ub, ends)
            T.ascend_set_flag("S_V", 0)
            T.ascend_wait_flag("S_V", 0)
            with T.SimdVF():
                full = T.simd.pset(32)
                for c in range(e_chunks):
                    cur = T.simd.alloc_local(1, "int32")
                    cur[0] = T.simd.vld(cur_ub[c * 64])
                    for b in T.serial(blocks):
                        T.simd.vsts(base_all[b * num_experts + c * 64], cur[0], full)
                        cur[0] = T.simd.vadd(
                            cur[0], T.simd.vld(cnt_all[b * num_experts + c * 64]), full
                        )
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(base_all, base)

    @T.prim_func
    def scatter(
        x: T.Tensor((num_tokens, hidden_size), dtype),
        ids: T.Tensor((routes,), "int32"),
        y: T.Tensor((routes, hidden_size), dtype),
        inverse: T.Tensor((routes,), "int32"),
        base: T.Tensor((total_counts,), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            base_ub = T.alloc_shared((num_experts,), "int32")
            cnt_ub = T.alloc_shared((num_experts,), "int32")
            ids_ub = T.alloc_shared((max_chunk_routes,), "int32")
            inv_ub = T.alloc_shared((max_chunk_routes,), "int32")
            row0 = T.alloc_shared((hidden_size,), dtype)
            row1 = T.alloc_shared((hidden_size,), dtype)
            t0 = bx * chunk_tokens
            if t0 < num_tokens:
                n_tok = T.min(chunk_tokens, num_tokens - t0)
                n_routes = n_tok * top_k
                r0 = t0 * top_k
                T.copy(ids[r0 : r0 + n_routes], ids_ub[0:n_routes])
                T.copy(
                    base[bx * num_experts : bx * num_experts + num_experts],
                    base_ub,
                )
                for e in T.serial(num_experts):
                    cnt_ub[e] = 0
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                for i in T.serial(n_routes):
                    e = ids_ub[i]
                    rank = cnt_ub[e]
                    inv_ub[i] = base_ub[e] + rank
                    cnt_ub[e] = rank + 1
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
                T.copy(inv_ub[0:n_routes], inverse[r0 : r0 + n_routes])
                # Both row slots start free; prime slot0 and prefetch token0.
                T.ascend_set_flag("MTE3_MTE2", 0)
                T.ascend_set_flag("MTE3_MTE2", 1)
                T.ascend_wait_flag("MTE3_MTE2", 0)
                T.copy(x[t0, :], row0, l2_cache_ctrl="NOTALLOC_KEEP")
                T.ascend_set_flag("MTE2_MTE3", 0)
                for step in T.serial(chunk_tokens):
                    tt = t0 + step
                    if tt < num_tokens:
                        cur = step % 2
                        if step + 1 < chunk_tokens:
                            tnext = tt + 1
                            if tnext < num_tokens:
                                nxt = 1 - cur
                                T.ascend_wait_flag("MTE3_MTE2", nxt)
                                if nxt == 0:
                                    T.copy(x[tnext, :], row0, l2_cache_ctrl="NOTALLOC_KEEP")
                                else:
                                    T.copy(x[tnext, :], row1, l2_cache_ctrl="NOTALLOC_KEEP")
                                T.ascend_set_flag("MTE2_MTE3", nxt)
                        T.ascend_wait_flag("MTE2_MTE3", cur)
                        for k in T.serial(top_k):
                            dest = inv_ub[step * top_k + k]
                            if cur == 0:
                                T.copy(row0, y[dest, :])
                            else:
                                T.copy(row1, y[dest, :])
                        T.ascend_set_flag("MTE3_MTE2", cur)
                # Drain both slot-free notifications before exit.
                T.ascend_wait_flag("MTE3_MTE2", 0)
                T.ascend_wait_flag("MTE3_MTE2", 1)
                T.ascend_set_flag("MTE3_S", 0)
                T.ascend_wait_flag("MTE3_S", 0)

    return hist, prefix, scatter


@functools.lru_cache(maxsize=None)
def _compile(num_tokens: int, hidden_size: int, top_k: int, num_experts: int, dtype: str):
    return tilelang.compile(
        make_route_fused(num_tokens, hidden_size, top_k, num_experts, dtype),
        target="ascend",
        out_idx=[],
        pass_configs=route_pass_configs(),
    )


@functools.lru_cache(maxsize=None)
def _compile_wide(
    num_tokens: int, hidden_size: int, top_k: int, num_experts: int, dtype: str
):
    return tuple(
        tilelang.compile(fn, target="ascend", out_idx=[], pass_configs=route_pass_configs())
        for fn in make_route_wide(num_tokens, hidden_size, top_k, num_experts, dtype)
    )


@functools.lru_cache(maxsize=32)
def _compile_ends(num_experts: int):
    """Exclusive prefix sum of per-expert route counts into ``ends`` (int32).

    Round-7: a one-block TileLang kernel replaces ``torch.cumsum`` on the wide
    route path.  torch_npu's Histogram/Cumsum/reduce ops wait for a kernel
    running on another stream, while this kernel stays concurrent with the
    shared-expert stream.
    """

    @T.prim_func
    def main(
        counts: T.Tensor((num_experts,), "float32"),
        ends: T.Tensor((num_experts,), "int32"),
    ):
        with T.Kernel(1) as bx:
            c = T.alloc_shared((num_experts,), "float32")
            e = T.alloc_shared((num_experts,), "int32")
            T.copy(counts, c)
            T.ascend_set_flag("MTE2_S", 0)
            T.ascend_wait_flag("MTE2_S", 0)
            acc = T.alloc_var("float32", init=0.0)
            for i in T.serial(num_experts):
                acc = acc + c[i]
                e[i] = T.cast(acc, "int32")
            T.ascend_set_flag("S_MTE3", 0)
            T.ascend_wait_flag("S_MTE3", 0)
            T.copy(e, ends)

    return tilelang.compile(main, target="ascend", out_idx=[])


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
        self._route = (
            _compile(
                call.num_tokens, call.hidden_size, call.top_k, call.num_experts, self.dtype_str
            )
            if self._tiled
            else None
        )
        self._wide = (
            _compile_wide(
                call.num_tokens, call.hidden_size, call.top_k, call.num_experts, self.dtype_str
            )
            if not self._tiled
            and _wide_blocks(
                call.num_tokens, call.hidden_size, call.top_k, call.num_experts
            )
            else None
        )

    @property
    def _tiled(self) -> bool:
        """Whether the compiled route pass serves this call's extents."""
        c = self.call
        routes = c.num_tokens * c.top_k
        return (
            routes <= _TILE_ROUTES
            and c.num_experts <= _TILE_EXPERTS
            and routes * c.num_experts <= _TILE_WORK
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
        if self._route is not None and not (routes >= 512 and c.num_experts >= 256):
            self._route(hidden_states, local_expert_ids.view(-1), output, ends, inverse)
        elif self._wide is not None:
            self._route_wide_compiled(hidden_states, local_expert_ids, output, ends, inverse)
        else:
            self._route_wide(hidden_states, local_expert_ids, output, ends, inverse)
        return output, ends, inverse

    def _route_wide_compiled(self, hidden_states, local_expert_ids, output, ends, inverse):
        """Run the three-pass wide routing: histogram, prefix, scatter."""
        c = self.call
        blocks = _wide_blocks(c.num_tokens, c.hidden_size, c.top_k, c.num_experts)
        device = hidden_states.device
        counts = torch.empty((blocks * c.num_experts,), dtype=torch.int32, device=device)
        base = torch.empty((blocks * c.num_experts,), dtype=torch.int32, device=device)
        offsets = torch.empty((c.num_experts,), dtype=torch.int32, device=device)
        ids = local_expert_ids.reshape(-1)
        hist, prefix, scatter = self._wide
        hist(ids, counts)
        prefix(counts, base, ends, offsets)
        scatter(hidden_states, ids, output, inverse, base)

    def _route_wide(self, hidden_states, local_expert_ids, output, ends, inverse):
        """The same tight physical-psum routing as torch expressions.

        The route order stays stable: a stable sort by expert keeps equal ids in
        input route order, so a route's destination row is its position in that
        order, and the experts occupy consecutive rows because the sort is by id.
        """
        c = self.call
        ids = local_expert_ids.reshape(-1)
        # Round-7: every step uses an op that stays concurrent with a kernel on
        # another stream (cast, stable sort, index_add, scatter, index_select and
        # the one-block _compile_ends prefix-sum kernel).  torch.histc /
        # torch.cumsum / reduce ops wait for the other stream to drain on this
        # CANN stack, which blocked overlapping the shared expert with routing.
        idsf = ids.float()
        _, order = torch.sort(idsf, stable=True)
        if (
            getattr(self, "_ones", None) is None
            or self._ones.numel() != ids.numel()
            or self._ones.device != ids.device
        ):
            self._ones = torch.ones(ids.numel(), dtype=torch.float32, device=ids.device)
        counts = torch.zeros(c.num_experts, dtype=torch.float32, device=ids.device)
        counts.index_add_(0, ids.to(torch.int64), self._ones)
        _compile_ends(c.num_experts)(counts, ends)
        if (
            getattr(self, "_arange", None) is None
            or self._arange.numel() != ids.numel()
            or self._arange.device != ids.device
        ):
            self._arange = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
        inverse[order] = self._arange
        # Destination row j is route order[j], which belongs to token order[j] // K.
        torch.index_select(
            hidden_states, 0, torch.div(order, c.top_k, rounding_mode="floor"), out=output
        )


register_kernel_type("MoEPrePermuteFwdOp", "ascend", AscendMoEPrePermuteKernel)
