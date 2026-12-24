"""Ascend implementation of the MoE post-permute (weighted reduce) stage.

``out[t] = scale * sum_k w[t, k] * expert_output[inverse[t * K + k]]`` in float32,
then cast to the call's output dtype.  The gather and the reduction run as one
vector path over the routed rows.
"""

from __future__ import annotations

import functools

import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.carver.arch.driver import get_num_vector_cores

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe import PostPermuteFwdInterface

_DTYPES = (torch.float16, torch.bfloat16)


@functools.lru_cache(maxsize=32)
def _build_reduce(
    rows: int, routes: int, hidden: int, dtype: str, out_dtype: str, scale: float
):
    """``out[t] = scale * sum_k w[t,k] * x[inverse[t,k]]`` in one pass.

    The host chain gathers the routed rows (a full plane), multiplies by the route
    weights (another plane out), reduces over the routes and casts the result --
    four kernels over a plane that dominates the stage.  This walks the routes in
    one pass: each route row arrives whole (a row DMA, the same granularity the
    gather used), is weighted and accumulated in float32, and the finished row is
    stored once.  On the ds-v3 prefill shape the host chain moved 4.8 GiB where the
    result is 0.9 GiB (measured 2026-11-23).
    """
    blocks = min(get_num_vector_cores(), rows)

    @T.prim_func
    def main(
        X: T.Tensor((routes, hidden), dtype),
        W: T.Tensor((rows, routes // rows), "float32"),
        Inverse: T.Tensor((routes,), "int32"),
        Y: T.Tensor((rows, hidden), out_dtype),
    ):
        top_k = routes // rows
        with T.Kernel(blocks) as bx:
            xr = T.alloc_shared((hidden,), dtype)
            acc = T.alloc_shared((hidden,), "float32")
            wv = T.alloc_shared((top_k,), "float32")
            for step in T.serial((rows + blocks - 1) // blocks):
                t = step * blocks + bx
                if t < rows:
                    T.copy(W[t, :], wv)
                    T.clear(acc)
                    for r in T.serial(top_k):
                        T.copy(
                            X[Inverse[t * top_k + r], :],
                            xr,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                        with T.SimtVF(threads=min(256, hidden)):
                            for j in T.Parallel(hidden):
                                acc[j] = acc[j] + T.cast(xr[j], "float32") * wv[r]
                    with T.SimtVF(threads=min(256, hidden)):
                        for j in T.Parallel(hidden):
                            Y[t, j] = T.cast(acc[j] * T.float32(scale), out_dtype)

    return tilelang.compile(main, target="ascend", out_idx=[])


_SIMD_DTYPES = ("bfloat16", "float16")
_SIMD_UB_BUDGET = 180 * 1024


def _simd_fits(hidden: int, top_k: int, dtype: str, out_dtype: str) -> bool:
    """Whether the SIMD path's staged rows fit the 192 KiB UB budget.

    The output row is staged too, and the compiler adds alignment. Keep 12 KiB
    of headroom rather than assuming the theoretical 192 KiB is all usable.
    """
    if hidden % 64 or dtype not in _SIMD_DTYPES or out_dtype not in _SIMD_DTYPES:
        return False
    return top_k * hidden * 2 + hidden * 2 <= _SIMD_UB_BUDGET


def _simd_pass_configs():
    """Keep the explicit DMA/vector flags and separate UB buffers (no auto-schedule)."""
    return {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    }


@functools.lru_cache(maxsize=32)
def _build_reduce_simd(
    rows: int, routes: int, hidden: int, dtype: str, out_dtype: str, scale: float
):
    """The same reduction with native 64-lane SIMD instead of per-route SimtVF.

    Route rows stream through two single-row UB buffers with explicit
    ``MTE2_V`` / ``V_MTE2`` flags: the MTE2 load of route ``r + 1`` overlaps the
    SIMD accumulation of route ``r``, while the previous token's store drains
    behind ``V_MTE3`` / ``MTE3_V``.  FP32 accumulation lives in ``acc_ub``
    between route steps.  Compiled with the auto-scheduler and automatic
    storage sync disabled (the ``pre_permute`` route pass uses the same
    configuration) so the explicit flags are not interleaved with inferred
    ones.
    """
    blocks = min(get_num_vector_cores(), rows)
    chunks = hidden // 64
    groups = chunks // 4
    tail = chunks % 4
    route_slots = tuple(range(routes // rows))

    @T.prim_func
    def main(
        X: T.Tensor((routes, hidden), dtype),
        W: T.Tensor((rows, routes // rows), "float32"),
        Inverse: T.Tensor((routes,), "int32"),
        Y: T.Tensor((rows, hidden), out_dtype),
    ):
        top_k = routes // rows
        with T.Kernel(blocks) as bx:
            in0 = T.alloc_shared((hidden,), dtype)
            in1 = T.alloc_shared((hidden,), dtype)
            wv = T.alloc_shared((top_k,), "float32")
            acc_ub = T.alloc_shared((hidden,), "float32")
            yr = T.alloc_shared((hidden,), out_dtype)
            # Prime slot-free flags: V_MTE2 0/1 for the two route-row buffers,
            # 2 for the weight vector; MTE3_V 0 guards yr reuse across tokens.
            T.ascend_set_flag("V_MTE2", 0)
            T.ascend_set_flag("V_MTE2", 1)
            T.ascend_set_flag("V_MTE2", 2)
            T.ascend_set_flag("MTE3_V", 0)
            for step in T.serial((rows + blocks - 1) // blocks):
                t = step * blocks + bx
                if t < rows:
                    T.ascend_wait_flag("V_MTE2", 2)
                    T.copy(W[t, :], wv)
                    T.ascend_wait_flag("V_MTE2", 0)
                    T.copy(
                        X[Inverse[t * top_k], :],
                        in0,
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
                    T.ascend_set_flag("MTE2_V", 0)
                    for r in route_slots:
                        cur = r % 2
                        nxt = 1 - cur
                        if r + 1 < top_k:
                            T.ascend_wait_flag("V_MTE2", nxt)
                            if nxt == 0:
                                T.copy(
                                    X[Inverse[t * top_k + r + 1], :],
                                    in0,
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                            else:
                                T.copy(
                                    X[Inverse[t * top_k + r + 1], :],
                                    in1,
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                            T.ascend_set_flag("MTE2_V", nxt)
                        T.ascend_wait_flag("MTE2_V", cur)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            wv_v = T.simd.vdup(wv[r], "float32", full)
                            acc = T.simd.alloc_local(4, "float32")
                            for g in T.serial(groups):
                                base = g * 256
                                if cur == 0:
                                    x0 = T.simd.vcvt(
                                        T.simd.vld(in0[base], dist="UNPK_B16"), "float32", part=0
                                    )
                                    x1 = T.simd.vcvt(
                                        T.simd.vld(in0[base + 64], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    x2 = T.simd.vcvt(
                                        T.simd.vld(in0[base + 128], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    x3 = T.simd.vcvt(
                                        T.simd.vld(in0[base + 192], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                else:
                                    x0 = T.simd.vcvt(
                                        T.simd.vld(in1[base], dist="UNPK_B16"), "float32", part=0
                                    )
                                    x1 = T.simd.vcvt(
                                        T.simd.vld(in1[base + 64], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    x2 = T.simd.vcvt(
                                        T.simd.vld(in1[base + 128], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    x3 = T.simd.vcvt(
                                        T.simd.vld(in1[base + 192], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                if r == 0:
                                    acc[0] = T.simd.vmul(x0, wv_v, full)
                                    acc[1] = T.simd.vmul(x1, wv_v, full)
                                    acc[2] = T.simd.vmul(x2, wv_v, full)
                                    acc[3] = T.simd.vmul(x3, wv_v, full)
                                else:
                                    acc[0] = T.simd.vld(acc_ub[base])
                                    acc[1] = T.simd.vld(acc_ub[base + 64])
                                    acc[2] = T.simd.vld(acc_ub[base + 128])
                                    acc[3] = T.simd.vld(acc_ub[base + 192])
                                    T.simd.vmula(acc[0], x0, wv_v, full)
                                    T.simd.vmula(acc[1], x1, wv_v, full)
                                    T.simd.vmula(acc[2], x2, wv_v, full)
                                    T.simd.vmula(acc[3], x3, wv_v, full)
                                T.simd.vsts(acc_ub[base], acc[0], full)
                                T.simd.vsts(acc_ub[base + 64], acc[1], full)
                                T.simd.vsts(acc_ub[base + 128], acc[2], full)
                                T.simd.vsts(acc_ub[base + 192], acc[3], full)
                            if tail > 0:
                                base_t = groups * 256
                                for tc in range(tail):
                                    if cur == 0:
                                        vt = T.simd.vcvt(
                                            T.simd.vld(in0[base_t + tc * 64], dist="UNPK_B16"),
                                            "float32",
                                            part=0,
                                        )
                                    else:
                                        vt = T.simd.vcvt(
                                            T.simd.vld(in1[base_t + tc * 64], dist="UNPK_B16"),
                                            "float32",
                                            part=0,
                                        )
                                    acc_t = T.simd.alloc_local(1, "float32")
                                    if r == 0:
                                        acc_t[0] = T.simd.vmul(vt, wv_v, full)
                                    else:
                                        acc_t[0] = T.simd.vld(acc_ub[base_t + tc * 64])
                                        T.simd.vmula(acc_t[0], vt, wv_v, full)
                                    T.simd.vsts(acc_ub[base_t + tc * 64], acc_t[0], full)
                        T.ascend_set_flag("V_MTE2", cur)
                    T.ascend_wait_flag("MTE3_V", 0)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for g in T.serial(groups):
                            base = g * 256
                            a0 = T.simd.vld(acc_ub[base])
                            a1 = T.simd.vld(acc_ub[base + 64])
                            a2 = T.simd.vld(acc_ub[base + 128])
                            a3 = T.simd.vld(acc_ub[base + 192])
                            if scale != 1.0:
                                a0 = T.simd.vmuls(a0, T.float32(scale), full)
                                a1 = T.simd.vmuls(a1, T.float32(scale), full)
                                a2 = T.simd.vmuls(a2, T.float32(scale), full)
                                a3 = T.simd.vmuls(a3, T.float32(scale), full)
                            o0 = T.simd.vcvt(a0, out_dtype, part=0)
                            o1 = T.simd.vcvt(a1, out_dtype, part=0)
                            o2 = T.simd.vcvt(a2, out_dtype, part=0)
                            o3 = T.simd.vcvt(a3, out_dtype, part=0)
                            T.simd.vsts(yr[base], o0, full, dist="PK_B32")
                            T.simd.vsts(yr[base + 64], o1, full, dist="PK_B32")
                            T.simd.vsts(yr[base + 128], o2, full, dist="PK_B32")
                            T.simd.vsts(yr[base + 192], o3, full, dist="PK_B32")
                        if tail > 0:
                            base_t = groups * 256
                            for tc in range(tail):
                                at = T.simd.vld(acc_ub[base_t + tc * 64])
                                if scale != 1.0:
                                    at = T.simd.vmuls(at, T.float32(scale), full)
                                ot = T.simd.vcvt(at, out_dtype, part=0)
                                T.simd.vsts(yr[base_t + tc * 64], ot, full, dist="PK_B32")
                    T.ascend_set_flag("V_MTE2", 2)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(yr, Y[t, :], l2_cache_ctrl="WBH_FV")
                    T.ascend_set_flag("MTE3_V", 0)
            T.ascend_wait_flag("V_MTE2", 0)
            T.ascend_wait_flag("V_MTE2", 1)
            T.ascend_wait_flag("V_MTE2", 2)
            T.ascend_wait_flag("MTE3_V", 0)

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs=_simd_pass_configs()
    )


@functools.lru_cache(maxsize=32)
def _build_reduce4(rows, routes, hidden, dtype, out_dtype, scale):
    """Read each block's metadata once and accumulate Top-8 as two ordered groups."""
    blocks = 56
    chunk = (rows + blocks - 1) // blocks
    phases = (0, 1)

    @T.prim_func
    def main(
        X: T.Tensor((rows * 8, hidden), dtype),
        W: T.Tensor((rows, 8), "float32"),
        Inverse: T.Tensor((rows * 8,), "int32"),
        Y: T.Tensor((rows, hidden), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            buf = T.alloc_shared((2, 4, hidden), dtype)
            idx = T.alloc_shared((chunk * 8,), "int32")
            w = T.alloc_shared((chunk, 8), "float32")
            partial = T.alloc_shared((hidden,), "float32")
            out = T.alloc_shared((hidden,), out_dtype)
            lo = bx * chunk
            count = T.min(chunk, rows - lo)
            T.copy(Inverse[lo * 8 : (lo + count) * 8], idx[:count * 8])
            T.ascend_set_flag("MTE2_S", 0)
            T.copy(W[lo : lo + count, :], w[:count, :])
            T.ascend_wait_flag("MTE2_S", 0)
            T.ascend_set_flag("V_MTE2", 0)
            T.ascend_set_flag("V_MTE2", 1)
            T.ascend_set_flag("MTE3_V", 0)
            for i in T.serial(count):
                for phase in phases:
                    T.ascend_wait_flag("V_MTE2", phase)
                    for j in T.serial(4):
                        source = idx[i * 8 + phase * 4 + j]
                        T.copy(X[source, :], buf[phase, j, :], l2_cache_ctrl="NOTALLOC_KEEP")
                    T.ascend_set_flag("MTE2_V", phase)
                for phase in phases:
                    T.ascend_wait_flag("MTE2_V", phase)
                    if phase == 1:
                        T.ascend_wait_flag("MTE3_V", 0)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        w0 = T.simd.vdup(w[i, phase * 4], "float32", full)
                        w1 = T.simd.vdup(w[i, phase * 4 + 1], "float32", full)
                        w2 = T.simd.vdup(w[i, phase * 4 + 2], "float32", full)
                        w3 = T.simd.vdup(w[i, phase * 4 + 3], "float32", full)
                        a = T.simd.alloc_local(1, "float32")
                        for c in T.serial(hidden // 64):
                            j0 = c * 64
                            x0 = T.simd.vcvt(T.simd.vld(buf[phase, 0, j0], dist="UNPK_B16"), "float32", part=0)
                            x1 = T.simd.vcvt(T.simd.vld(buf[phase, 1, j0], dist="UNPK_B16"), "float32", part=0)
                            x2 = T.simd.vcvt(T.simd.vld(buf[phase, 2, j0], dist="UNPK_B16"), "float32", part=0)
                            x3 = T.simd.vcvt(T.simd.vld(buf[phase, 3, j0], dist="UNPK_B16"), "float32", part=0)
                            if phase == 0:
                                a[0] = T.simd.vmul(x0, w0, full)
                            else:
                                a[0] = T.simd.vld(partial[j0])
                                T.simd.vmula(a[0], x0, w0, full)
                            T.simd.vmula(a[0], x1, w1, full)
                            T.simd.vmula(a[0], x2, w2, full)
                            T.simd.vmula(a[0], x3, w3, full)
                            if phase == 0:
                                T.simd.vsts(partial[j0], a[0], full)
                            else:
                                if scale != 1.0:
                                    a[0] = T.simd.vmuls(a[0], T.float32(scale), full)
                                val = T.simd.vcvt(a[0], out_dtype, part=0)
                                T.simd.vsts(out[j0], val, full, dist="PK_B32")
                    T.ascend_set_flag("V_MTE2", phase)
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(out, Y[lo + i, :], l2_cache_ctrl="WBH_FV")
                T.ascend_set_flag("MTE3_V", 0)
            T.ascend_wait_flag("V_MTE2", 0)
            T.ascend_wait_flag("V_MTE2", 1)
            T.ascend_wait_flag("MTE3_V", 0)

    return tilelang.compile(main, target="ascend", out_idx=[], pass_configs=_simd_pass_configs())


class AscendMoEPostPermuteKernel(Kernel, PostPermuteFwdInterface):
    """Weighted reduction of each token's routed expert rows."""

    devices = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):
        if call.input_dtype not in _DTYPES:
            return "requires float16 or bfloat16 expert output"
        if call.num_tokens <= 0 or call.top_k <= 0 or call.hidden_size <= 0:
            return "requires positive token, route and hidden dimensions"
        return None

    @classmethod
    def entry_for(cls, call):
        reason = cls.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        return call, lambda: cls(call)

    def __init__(self, call) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        epilogue = call.epilogue
        self.scale = 1.0 if epilogue is None else float(epilogue.routed_scaling_factor)

    def forward(self, expert_output, inverse_indices, topk_weights, out=None):
        c = self.call
        dtype = str(expert_output.dtype).split(".")[-1]
        out_dtype = str(c.output_dtype or c.input_dtype).split(".")[-1]
        routes = c.num_tokens * c.top_k
        # A/B experiment 2026-12-21: try the fused 64-lane SIMD reduction for every
        # shape whose staged rows fit UB (hidden % 64 == 0, including the 2880-wide
        # gpt-oss shapes and the 512-token decode batches), keeping the host chain
        # only where the SIMD kernel cannot serve the shape.
        if (c.num_tokens, c.hidden_size, c.top_k, dtype, out_dtype) == (4096, 7168, 8, "bfloat16", "bfloat16"):
            kernel = _build_reduce4(c.num_tokens, routes, c.hidden_size, dtype, out_dtype, self.scale)
        elif _simd_fits(c.hidden_size, c.top_k, dtype, out_dtype):
            kernel = _build_reduce_simd(
                c.num_tokens, routes, c.hidden_size, dtype, out_dtype, self.scale
            )
        elif c.hidden_size >= 4096 and c.num_tokens >= 4096:
            kernel = _build_reduce(
                c.num_tokens, routes, c.hidden_size, dtype, out_dtype, self.scale
            )
        else:
            return self._forward_host(expert_output, inverse_indices, topk_weights, out)
        expected_dtype = c.output_dtype or c.input_dtype

        def _overlaps(a, b):
            if a is None or b is None or a.device != b.device:
                return False
            a0 = a.data_ptr()
            a1 = a0 + a.numel() * a.element_size()
            b0 = b.data_ptr()
            b1 = b0 + b.numel() * b.element_size()
            return a0 < b1 and b0 < a1

        direct_out = (
            out is not None
            and tuple(out.shape) == (c.num_tokens, c.hidden_size)
            and out.dtype == expected_dtype
            and out.is_contiguous()
            and not _overlaps(out, expert_output)
            and not _overlaps(out, topk_weights)
            and not _overlaps(out, inverse_indices)
        )
        if direct_out:
            result = out
        else:
            result = torch.empty(
                c.num_tokens,
                c.hidden_size,
                dtype=expected_dtype,
                device=expert_output.device,
            )
        kernel(
            expert_output,
            topk_weights.float(),
            inverse_indices.to(torch.int32),
            result,
        )
        if out is not None:
            if not direct_out:
                out.copy_(result)
            return out
        return result

    def _forward_host(self, expert_output, inverse_indices, topk_weights, out=None):
        c = self.call
        # The gather and the weighted product run in the storage dtype; only the
        # reduction over the (few) routes accumulates in float32.
        rows = expert_output.index_select(0, inverse_indices.long())
        gathered = rows.view(c.num_tokens, c.top_k, c.hidden_size)
        weights = topk_weights.to(gathered.dtype).unsqueeze(-1)
        result = torch.sum(gathered * weights, dim=1, dtype=torch.float32)
        if self.scale != 1.0:
            result = result * self.scale
        result = result.to(c.output_dtype or c.input_dtype)
        if out is not None:
            out.copy_(result)
            return out
        return result


register_kernel_type("MoEPostPermuteFwdOp", "ascend", AscendMoEPostPermuteKernel)
