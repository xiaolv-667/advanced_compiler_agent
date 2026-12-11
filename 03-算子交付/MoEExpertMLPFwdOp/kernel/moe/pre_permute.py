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

# The route buffers stage one int32 per route twice, the expert ends once and one hidden
# row once, so the capacity the kernel can serve is what UB holds.
_UB_BUDGET = 168 * 1024
_ROUTES_MAX = 65536
_LAYOUT_KEYS = frozenset(("tight_physical_psum", "aligned_per_row"))


def route_pass_configs():
    """Keep the explicit DMA/vector/scalar dependencies and separate UB buffers."""
    return {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    }


def aligned_pass_configs():
    """Order the aligned pair's scalar walk and its DMA exactly as written.

    The scan updates a running cursor in UB once per route, and the gather resolves each
    destination from ``Inverse``; both depend on program order, so the scheduler is off.
    Unlike ``route_pass_configs`` the compiler's own storage synchronization stays on: these
    kernels stage one row at a time and the pass-inserted syncs are what separate the
    stages, since they carry no hand-written flags.
    """
    return {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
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


@functools.lru_cache(maxsize=None)
def _compile(num_tokens: int, hidden_size: int, top_k: int, num_experts: int, dtype: str):
    return tilelang.compile(
        make_route_fused(num_tokens, hidden_size, top_k, num_experts, dtype),
        target="ascend",
        out_idx=[],
        pass_configs=route_pass_configs(),
    )


def make_tight_count(num_routes: int, num_experts: int, epad: int, blocks: int):
    chunk = -(-num_routes // blocks)
    @T.prim_func
    def main(Ids: T.Tensor((num_routes,), "int32"),
             Counts: T.Tensor((blocks * epad,), "int32")):
        with T.Kernel(blocks) as bx:
            ids_ub = T.alloc_shared((chunk,), "int32")
            cnt = T.alloc_shared((epad,), "int32")
            start = bx * chunk
            n = T.min(chunk, num_routes - start)
            if 0 < n:
                T.copy(Ids[start : start + n], ids_ub[:n])
            for e in T.serial(epad):
                cnt[e] = 0
            T.ascend_pipe_barrier("PIPE_ALL")
            for r in T.serial(chunk):
                if r < n:
                    expert = ids_ub[r]
                    cnt[expert] = cnt[expert] + 1
            T.ascend_pipe_barrier("PIPE_ALL")
            T.copy(cnt, Counts[bx * epad : (bx + 1) * epad])
    return main


def make_tight_assign(num_routes: int, num_experts: int, epad: int, blocks: int):
    chunk = -(-num_routes // blocks)
    @T.prim_func
    def main(Ids: T.Tensor((num_routes,), "int32"),
             Counts: T.Tensor((blocks * epad,), "int32"),
             Ends: T.Tensor((num_experts,), "int32"),
             Inverse: T.Tensor((num_routes,), "int32")):
        with T.Kernel(blocks) as bx:
            ids_ub = T.alloc_shared((chunk,), "int32")
            counts_ub = T.alloc_shared((blocks * epad,), "int32")
            total_ub = T.alloc_shared((epad,), "int32")
            cursor = T.alloc_shared((epad,), "int32")
            inv_ub = T.alloc_shared((chunk,), "int32")
            start = bx * chunk
            n = T.min(chunk, num_routes - start)
            if 0 < n:
                T.copy(Ids[start : start + n], ids_ub[:n])
            T.copy(Counts, counts_ub)
            T.ascend_pipe_barrier("PIPE_ALL")
            with T.SimdVF():
                full = T.simd.pset(32)
                for c in range(epad // 64):
                    run = T.simd.alloc_var("int32")
                    prev = T.simd.alloc_var("int32")
                    run = T.simd.vdup(0, "int32", full)
                    prev = T.simd.vdup(0, "int32", full)
                    for b in range(blocks):
                        v = T.simd.vld(counts_ub[b * epad + c * 64])
                        run = T.simd.vadd(run, v, full)
                        if b < bx:
                            prev = T.simd.vadd(prev, v, full)
                    T.simd.vsts(total_ub[c * 64], run, full)
                    T.simd.vsts(cursor[c * 64], prev, full)
            T.ascend_pipe_barrier("PIPE_ALL")
            off = T.alloc_var("int32")
            total = T.alloc_var("int32")
            off = 0
            for e in T.serial(num_experts):
                total = total_ub[e]
                cursor[e] = cursor[e] + off
                off = off + total
                if bx == 0:
                    Ends[e] = off
            T.ascend_pipe_barrier("PIPE_ALL")
            for r in T.serial(chunk):
                if r < n:
                    expert = ids_ub[r]
                    inv_ub[r] = cursor[expert]
                    cursor[expert] = cursor[expert] + 1
            T.ascend_pipe_barrier("PIPE_ALL")
            if 0 < n:
                T.copy(inv_ub[:n], Inverse[start : start + n])
    return main

def make_tight_gather(num_tokens: int, top_k: int, hidden_size: int, dtype: str, blocks: int):
    @T.prim_func
    def main(
        X: T.Tensor((num_tokens, hidden_size), dtype),
        Inverse: T.Tensor((num_tokens * top_k,), "int32"),
        Y: T.Tensor((num_tokens * top_k, hidden_size), dtype),
    ):
        with T.Kernel(blocks) as bx:
            row_ub = T.alloc_shared((hidden_size,), dtype)
            for step in T.serial(T.ceildiv(num_tokens, blocks)):
                token = step * blocks + bx
                if token < num_tokens:
                    T.copy(X[token, :], row_ub)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    for route in T.serial(top_k):
                        T.copy(row_ub, Y[Inverse[token * top_k + route], :])
                    T.ascend_pipe_barrier("PIPE_ALL")
    return main


@functools.lru_cache(maxsize=None)
def _compile_tight_split(num_tokens: int, hidden_size: int, top_k: int,
                         num_experts: int, dtype: str):
    blocks = 56
    routes = num_tokens * top_k
    epad = -(-num_experts // 64) * 64
    count = tilelang.compile(make_tight_count(routes, num_experts, epad, blocks),
                             target="ascend", out_idx=[],
                             pass_configs=route_pass_configs())
    assign = tilelang.compile(make_tight_assign(routes, num_experts, epad, blocks),
                              target="ascend", out_idx=[],
                              pass_configs=route_pass_configs())
    gather = tilelang.compile(make_tight_gather(num_tokens, top_k, hidden_size, dtype, blocks),
                              target="ascend", out_idx=[],
                              pass_configs=route_pass_configs())
    return count, assign, gather


def make_aligned_scan(num_routes: int, num_experts: int, alignment: int, capacity: int):
    """Assign aligned slots: one expert owns ``ceil(count / alignment)`` aligned rows.

    The scan is a single work item. Its data is a few integers per route and expert, so the
    sequential walk costs less than distributing it would, and it keeps the padded offsets
    exact: each expert's segment starts where its predecessor's aligned segment ended. Rows
    past the last expert are unassigned and their id is ``num_experts``, which is what the
    per-row grouped GEMM reads as "no group here".
    """
    search_steps = max(1, num_experts.bit_length())

    @T.prim_func
    def main(
        Ids: T.Tensor((num_routes,), "int32"),
        RowIds: T.Tensor((capacity,), "int32"),
        Inverse: T.Tensor((num_routes,), "int32"),
    ):
        with T.Kernel(1) as _:
            counts = T.alloc_shared((num_experts,), "int32")
            offsets = T.alloc_shared((num_experts + 1,), "int32")
            expert = T.alloc_var("int32")
            slot = T.alloc_var("int32")
            lo = T.alloc_var("int32")
            hi = T.alloc_var("int32")
            mid = T.alloc_var("int32")
            for e in T.serial(num_experts):
                counts[e] = 0
            T.ascend_pipe_barrier("PIPE_ALL")
            for r in T.serial(num_routes):
                expert = Ids[r]
                counts[expert] = counts[expert] + 1
            T.ascend_pipe_barrier("PIPE_ALL")
            offsets[0] = 0
            for e in T.serial(num_experts):
                offsets[e + 1] = offsets[e] + T.ceildiv(counts[e], alignment) * alignment
                # Reuse the counts as each expert's running write cursor.
                counts[e] = offsets[e]
            T.ascend_pipe_barrier("PIPE_ALL")
            for r in T.serial(num_routes):
                expert = Ids[r]
                slot = counts[expert]
                counts[expert] = slot + 1
                Inverse[r] = slot
            T.ascend_pipe_barrier("PIPE_ALL")
            for row in T.serial(capacity):
                # Unassigned past the last expert, else the owner of the aligned segment.
                expert = num_experts
                if row < offsets[num_experts]:
                    lo = 0
                    hi = num_experts
                    for _ in T.serial(search_steps):
                        if lo < hi:
                            mid = (lo + hi) // 2
                            if row < offsets[mid + 1]:
                                hi = mid
                            else:
                                lo = mid + 1
                    expert = lo
                RowIds[row] = expert

    return main


def make_aligned_gather(num_tokens: int, top_k: int, hidden_size: int, capacity: int, dtype: str):
    """Gather each token's row into every route slot the aligned scan assigned it."""
    num_routes = num_tokens * top_k
    blocks = min(num_tokens, 64)

    @T.prim_func
    def main(
        X: T.Tensor((num_tokens, hidden_size), dtype),
        Inverse: T.Tensor((num_routes,), "int32"),
        Y: T.Tensor((capacity, hidden_size), dtype),
    ):
        with T.Kernel(blocks) as bx:
            row_ub = T.alloc_shared((hidden_size,), dtype)
            for step in T.serial(T.ceildiv(num_tokens, blocks)):
                token = step * blocks + bx
                if token < num_tokens:
                    # One row's stores must finish before the next token's load reuses the
                    # buffer, and the load before the stores read it: the same two explicit
                    # dependencies the tight route kernel carries.
                    T.ascend_set_flag("MTE3_MTE2", 0)
                    T.ascend_wait_flag("MTE3_MTE2", 0)
                    T.copy(X[token, :], row_ub)
                    T.ascend_set_flag("MTE2_MTE3", 0)
                    T.ascend_wait_flag("MTE2_MTE3", 0)
                    for route in T.serial(top_k):
                        T.copy(row_ub, Y[Inverse[token * top_k + route], :])
            T.ascend_set_flag("MTE3_S", 0)
            T.ascend_wait_flag("MTE3_S", 0)

    return main


@functools.lru_cache(maxsize=None)
def _compile_aligned(
    num_tokens: int,
    hidden_size: int,
    top_k: int,
    num_experts: int,
    alignment: int,
    capacity: int,
    dtype: str,
):
    return (
        tilelang.compile(
            make_aligned_scan(num_tokens * top_k, num_experts, alignment, capacity),
            target="ascend",
            out_idx=[],
            pass_configs=aligned_pass_configs(),
        ),
        tilelang.compile(
            make_aligned_gather(num_tokens, top_k, hidden_size, capacity, dtype),
            target="ascend",
            out_idx=[],
            pass_configs=route_pass_configs(),
        ),
    )


class AscendMoEPrePermuteKernel(Kernel, PrePermuteFwdInterface):
    """Tight physical-psum routing; equal expert IDs retain input route order."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: PrePermuteCall) -> str | None:
        key = getattr(call.layout, "selection_key", None)
        if key not in _LAYOUT_KEYS:
            return f"serves only {sorted(_LAYOUT_KEYS)}"
        if call.input_dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        if min(call.num_tokens, call.top_k, call.num_experts, call.hidden_size) <= 0:
            return "requires positive token, route, expert and hidden dimensions"
        routes = call.num_tokens * call.top_k
        if key == "aligned_per_row":
            # The aligned path stages its expert ends and one hidden row, not the routes.
            alignment = call.layout.alignment
            staged = 8 * call.num_experts + 8 + call.input_dtype.itemsize * call.hidden_size
            if alignment < 1 or alignment & (alignment - 1):
                return "needs a power-of-two alignment"
            if routes > _ROUTES_MAX or staged > _UB_BUDGET:
                return "the expert and hidden staging does not fit the UB budget"
        else:
            padded_routes = -(-routes // 64) * 64
            staged = 8 * call.num_experts + 16 + 2 * call.hidden_size
            if routes > _ROUTES_MAX or staged > _UB_BUDGET:
                return "the expert and hidden staging does not fit the UB budget"
        if call.hidden_size % 16 or call.hidden_size > 16384:
            return "requires hidden_size divisible by 16 and at most 16384"
        return super().refusal(call)
        if call.hidden_size % 16 or call.hidden_size > 16384:
            return "requires hidden_size divisible by 16 and at most 16384"
        return super().refusal(call)

    def __init__(self, call: PrePermuteCall) -> None:
        """Specialize the layout, extents and element type, compiling the pair it needs."""
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.input_dtype
        self.layout_key = call.layout.selection_key
        self.aligned = self.layout_key == "aligned_per_row"
        self._route = None
        self._scan = None
        self._gather = None
        if self.aligned:
            alignment = call.layout.alignment
            capacity = (
                -(-(call.num_tokens * call.top_k + call.num_experts * (alignment - 1)) // alignment)
                * alignment
            )
            self.capacity = capacity
            self._scan, self._gather = _compile_aligned(
                call.num_tokens,
                call.hidden_size,
                call.top_k,
                call.num_experts,
                alignment,
                capacity,
                self.dtype_str,
            )
        else:
            self.capacity = call.num_tokens * call.top_k
            self._use_split = self.capacity >= 4096 and call.num_tokens >= 1024
            if not self._use_split:
                self._route = _compile(
                    call.num_tokens,
                    call.hidden_size,
                    call.top_k,
                    call.num_experts,
                    self.dtype_str,
                )
            else:
                self._count_tight, self._assign_tight, self._gather_tight = _compile_tight_split(
                    call.num_tokens,
                    call.hidden_size,
                    call.top_k,
                    call.num_experts,
                    self.dtype_str,
                )

    def forward(self, hidden_states: torch.Tensor, local_expert_ids: torch.Tensor):
        """Gather each route's token row into its expert's segment and return the triple."""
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
        inverse = torch.empty((routes,), dtype=torch.int32, device=device)
        if self.aligned:
            # Rows an aligned layout pads with are zero, so the output starts zeroed: the
            # gather only writes the rows a route landed on.
            output = torch.zeros((self.capacity, c.hidden_size), dtype=self.dtype, device=device)
            row_ids = torch.empty((self.capacity,), dtype=torch.int32, device=device)
            self._scan(local_expert_ids.view(-1), row_ids, inverse)
            self._gather(hidden_states, inverse, output)
            return output, row_ids, inverse
        output = torch.empty((routes, c.hidden_size), dtype=self.dtype, device=device)
        ends = torch.empty((c.num_experts,), dtype=torch.int32, device=device)
        flat_ids = local_expert_ids.view(-1)
        if not self._use_split:
            self._route(hidden_states, flat_ids, output, ends, inverse)
        else:
            blocks = 56
            epad = -(-c.num_experts // 64) * 64
            counts = torch.empty((blocks * epad,), dtype=torch.int32, device=device)
            self._count_tight(flat_ids, counts)
            self._assign_tight(flat_ids, counts, ends, inverse)
            self._gather_tight(hidden_states, inverse, output)
        return output, ends, inverse


register_kernel_type("MoEPrePermuteFwdOp", "ascend", AscendMoEPrePermuteKernel)
