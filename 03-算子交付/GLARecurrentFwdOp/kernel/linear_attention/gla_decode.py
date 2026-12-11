"""Ascend GLA single-token decode: one work item per (batch, head).

The recurrence per head, matching ``kernels/linear_attention/gla/recurrent.py``:

    S_new = diag(exp(gk)) @ S + outer(k, v)
    o     = scale * q^T @ S_new

Staging buffers keep the input dtype and every widening cast happens inside a vector
block: a ``T.copy`` between two different dtypes does not convert, so declaring a bf16
source buffer as float32 silently copies raw halfwords. That is what made the first
version of this kernel wrong.

Stage 5 integration
-------------------
The active body is the Stage-4 winner ``tasks/gla-recurrent-fwd/perf_opt/
GLARecurrentFwdOp.py`` (sha256 e6dc0119...). Against that task's baseline it carries
exactly two tuned changes:

* O-1 readout ILP: the ``o`` reduction is split over ``_READOUT_ACC`` independent fp32
  accumulators instead of one dependent FMA chain.
* O-2 typed new state: the new state is carried only in the input dtype (``ns_out``);
  the fp32 ``next_ub`` tile and the separate narrowing pass are gone.

This module was an older snapshot than the task baseline, so the port also brings the
Stage-3 refinements the task baseline already had: the shared ``decay`` row with its own
barrier, tiles padded to a 32-element row width, one block per (b, h), the 32-lane
thread floor, and the 221184 B UB budget. Those are not new tuning; they are part of the
kernel that was measured.

The pre-Stage-5 implementation is kept verbatim as ``_decode_baseline`` and is selected
at import time with ``TILEOPS_GLA_DECODE_IMPL=baseline``.

Native-SIMD default
-------------------
For the manifest shape (DK = DV = 128, bfloat16 / float16) the default body is the
native-SIMD kernel in ``gla_decode_simd``: no ``T.SimtVF``, one 256 B state row per
DK index, and a 56-block three-slot ring when B * H > 56.  The SimtVF body below
remains selectable with ``TILEOPS_GLA_DECODE_IMPL=perf_opt`` and serves every other
shape and float32.  The SIMD body's output differs from the SimtVF body only by
rounding (bf16 max |d| <= 9.8e-4, fp16 <= 1.3e-4, both inside the manifest
tolerances); the other paths keep their previous bit behaviour.
"""

import functools
import os

import torch

from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import (
    GLADecodeCall,
    GLADecodeFwdInterface,
    head_count_refusal,
)

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    tilelang = None
    T = None

__all__ = ["AscendGLADecodeKernel"]

_LOG2E = 1.4426950408889634
_LANES = 128
# The state passes are elementwise over (dim_k, dim_v); their lane width is free.
_STATE_LANES = 256
# Tuned readout width: the accumulation statements below are hand-unrolled to this many
# independent accumulator lanes.
_READOUT_ACC = 8
# Shared-memory budget for a kernel that contains T.SimtVF: the SIMT_VF thread context
# takes 32 KiB of the 248 KiB Unified Buffer.
_UB_BUDGET = 248 * 1024 - 32 * 1024

# Pre-Stage-5 fallback path (see the module docstring).
_BASELINE_UB_BUDGET = 168 * 1024
_BLOCKS = 56  # 950PR vector cores (rollback baseline path)

_IMPL = os.environ.get("TILEOPS_GLA_DECODE_IMPL", "simd").strip().lower()
if _IMPL not in ("simd", "perf_opt", "baseline"):
    raise ValueError(
        "TILEOPS_GLA_DECODE_IMPL must be 'simd', 'perf_opt' or 'baseline', "
        f"got {_IMPL!r}"
    )


def _align_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def _threads(dim_k, dim_v):
    return max(32, min(_LANES, _align_up(max(dim_k, dim_v), 32)))


def _ub_bytes(dim_k, dim_v, dtype):
    """Peak shared-memory footprint of one block, in bytes."""
    dv_pad = _align_up(dim_v, 32)
    width = 4 if dtype == "float32" else 2
    total = dim_k * dv_pad * width  # state_ub
    total += dim_k * dv_pad * width  # ns_out (the new state, input dtype)
    total += dim_k * 4  # decay (float32)
    total += 3 * dim_k * width  # q_raw, k_raw, g_raw
    total += 2 * dv_pad * width  # v_raw, o_raw
    return total


def _fits(dim_k: int, dim_v: int, dtype: str) -> bool:
    """Whether one head's state, staged plus fp32, fits UB as a single tile."""
    width = 4 if dtype == "float32" else 2
    need = dim_k * dim_v * (width + 4) + (4 * dim_k + 2 * dim_v) * width
    return need <= _BASELINE_UB_BUDGET


def _simd_supported(dim_k: int, dim_v: int, dtype: str) -> bool:
    """The native-SIMD body is specialised to one 256 B state row per DK index."""
    return dim_k == 128 and dim_v == 128 and dtype in ("bfloat16", "float16")


@functools.lru_cache(maxsize=64)
def _decode(
    batch: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    scale: float,
    dtype: str,
    nv: int = 1,
):
    """Stage 4 winner plus a value-column split when the head grid is under 56."""
    dv = dim_v // nv
    dv_pad = _align_up(dv, 32)
    threads = _threads(dim_k, dv)
    works = batch * heads * nv

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, dim_k), dtype),
        K: T.Tensor((batch, heads, dim_k), dtype),
        V: T.Tensor((batch, heads, dim_v), dtype),
        Gk: T.Tensor((batch, heads, dim_k), dtype),
        State: T.Tensor((batch, heads, dim_k, dim_v), dtype),
        O: T.Tensor((batch, heads, dim_v), dtype),
        NewState: T.Tensor((batch, heads, dim_k, dim_v), dtype),
    ):
        with T.Kernel(works) as bx:
            work = bx // nv
            vb = bx % nv
            v0 = vb * dv
            head = work % heads
            request = work // heads
            state_ub = T.alloc_shared((dim_k, dv_pad), dtype)
            decay = T.alloc_shared((dim_k,), "float32")
            q_raw = T.alloc_shared((dim_k,), dtype)
            k_raw = T.alloc_shared((dim_k,), dtype)
            g_raw = T.alloc_shared((dim_k,), dtype)
            v_raw = T.alloc_shared((dv_pad,), dtype)
            o_raw = T.alloc_shared((dv_pad,), dtype)
            ns_out = T.alloc_shared((dim_k, dv_pad), dtype)

            T.copy(Q[request, head, :], q_raw)
            T.copy(K[request, head, :], k_raw)
            T.copy(Gk[request, head, :], g_raw)
            T.copy(V[request, head, v0 : v0 + dv], v_raw[0:dv])
            T.copy(
                State[request, head, 0:dim_k, v0 : v0 + dv],
                state_ub[0:dim_k, 0:dv],
            )
            T.ascend_pipe_barrier("PIPE_ALL")

            # Region 1a: the shared decay row, one exp2 per key index.
            with T.SimtVF(threads=threads):
                for dk in T.Parallel(dim_k):
                    decay[dk] = T.exp2(T.cast(g_raw[dk], "float32") * T.float32(_LOG2E))
            T.ascend_pipe_barrier("PIPE_ALL")

            # Region 1b (typed): decay plus the rank-one update, stored straight into the
            # input-dtype tile, so the new state is written once.
            with T.SimtVF(threads=_STATE_LANES):
                for dk, dx in T.Parallel(dim_k, dv):
                    ns_out[dk, dx] = T.cast(
                        decay[dk] * T.cast(state_ub[dk, dx], "float32")
                        + T.cast(k_raw[dk], "float32") * T.cast(v_raw[dx], "float32"),
                        dtype,
                    )
            T.ascend_pipe_barrier("PIPE_ALL")

            # Region 2: o[dv] = scale * sum_dk q[dk] * S_new[dk, dv], one lane per output.
            # The inner loop only reads ns_out, which is shared memory (UB) and not a
            # fragment, so a per-lane value is never taken from another lane. The chain is
            # split into _READOUT_ACC accumulators.
            with T.SimtVF(threads=threads):
                for dx in T.Parallel(dv):
                    part = T.alloc_local((_READOUT_ACC,), "float32")
                    part[0] = T.float32(0.0)
                    part[1] = T.float32(0.0)
                    part[2] = T.float32(0.0)
                    part[3] = T.float32(0.0)
                    part[4] = T.float32(0.0)
                    part[5] = T.float32(0.0)
                    part[6] = T.float32(0.0)
                    part[7] = T.float32(0.0)
                    for dk in T.serial(dim_k // _READOUT_ACC):
                        part[0] = part[0] + T.cast(q_raw[dk * 8 + 0], "float32") * T.cast(
                            ns_out[dk * 8 + 0, dx], "float32"
                        )
                        part[1] = part[1] + T.cast(q_raw[dk * 8 + 1], "float32") * T.cast(
                            ns_out[dk * 8 + 1, dx], "float32"
                        )
                        part[2] = part[2] + T.cast(q_raw[dk * 8 + 2], "float32") * T.cast(
                            ns_out[dk * 8 + 2, dx], "float32"
                        )
                        part[3] = part[3] + T.cast(q_raw[dk * 8 + 3], "float32") * T.cast(
                            ns_out[dk * 8 + 3, dx], "float32"
                        )
                        part[4] = part[4] + T.cast(q_raw[dk * 8 + 4], "float32") * T.cast(
                            ns_out[dk * 8 + 4, dx], "float32"
                        )
                        part[5] = part[5] + T.cast(q_raw[dk * 8 + 5], "float32") * T.cast(
                            ns_out[dk * 8 + 5, dx], "float32"
                        )
                        part[6] = part[6] + T.cast(q_raw[dk * 8 + 6], "float32") * T.cast(
                            ns_out[dk * 8 + 6, dx], "float32"
                        )
                        part[7] = part[7] + T.cast(q_raw[dk * 8 + 7], "float32") * T.cast(
                            ns_out[dk * 8 + 7, dx], "float32"
                        )
                    for dk in T.serial(dim_k - (dim_k // _READOUT_ACC) * _READOUT_ACC):
                        u0 = (dim_k // 8) * 8 + dk
                        part[0] = part[0] + T.cast(q_raw[u0], "float32") * T.cast(
                            ns_out[u0, dx], "float32"
                        )
                    o_raw[dx] = T.cast(
                        (
                            part[0]
                            + part[1]
                            + part[2]
                            + part[3]
                            + part[4]
                            + part[5]
                            + part[6]
                            + part[7]
                        )
                        * T.float32(scale),
                        dtype,
                    )

            T.ascend_pipe_barrier("PIPE_ALL")
            T.copy(o_raw[0:dv], O[request, head, v0 : v0 + dv])
            T.copy(
                ns_out[0:dim_k, 0:dv],
                NewState[request, head, 0:dim_k, v0 : v0 + dv],
            )

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


@functools.lru_cache(maxsize=64)
def _decode_baseline(
    batch: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    scale: float,
    dtype: str,
    blocks: int,
):
    """Pre-Stage-5 body, kept unchanged as the rollback path."""
    works = batch * heads
    threads = min(_LANES, max(dim_k, dim_v))

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, dim_k), dtype),
        K: T.Tensor((batch, heads, dim_k), dtype),
        V: T.Tensor((batch, heads, dim_v), dtype),
        Gk: T.Tensor((batch, heads, dim_k), dtype),
        State: T.Tensor((batch, heads, dim_k, dim_v), dtype),
        O: T.Tensor((batch, heads, dim_v), dtype),
        NewState: T.Tensor((batch, heads, dim_k, dim_v), dtype),
    ):
        with T.Kernel(blocks) as bx:
            state_ub = T.alloc_shared((dim_k, dim_v), dtype)
            next_ub = T.alloc_shared((dim_k, dim_v), "float32")
            q_raw = T.alloc_shared((dim_k,), dtype)
            k_raw = T.alloc_shared((dim_k,), dtype)
            g_raw = T.alloc_shared((dim_k,), dtype)
            v_raw = T.alloc_shared((dim_v,), dtype)
            o_raw = T.alloc_shared((dim_v,), dtype)
            ns_out = T.alloc_shared((dim_k, dim_v), dtype)
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    head = work % heads
                    request = work // heads
                    T.copy(Q[request, head, :], q_raw)
                    T.copy(K[request, head, :], k_raw)
                    T.copy(V[request, head, :], v_raw)
                    T.copy(Gk[request, head, :], g_raw)
                    T.copy(State[request, head, :, :], state_ub)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # Decay and rank-one update in one pass: every lane owns one state
                    # element, so the whole state is rewritten in a single block entry.
                    with T.SimtVF(threads=_STATE_LANES):
                        for dk, dv in T.Parallel(dim_k, dim_v):
                            next_ub[dk, dv] = T.exp2(
                                T.cast(g_raw[dk], "float32") * T.float32(_LOG2E)
                            ) * T.cast(state_ub[dk, dv], "float32") + T.cast(
                                k_raw[dk], "float32"
                            ) * T.cast(v_raw[dv], "float32")
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # o[dv] = scale * sum_dk q[dk] * S_new[dk, dv]; one lane per output.
                    with T.SimtVF(threads=threads):
                        for dv in T.Parallel(dim_v):
                            part = T.alloc_local((1,), "float32")
                            part[0] = T.float32(0.0)
                            for dk in T.serial(dim_k):
                                part[0] = part[0] + T.cast(q_raw[dk], "float32") * next_ub[dk, dv]
                            o_raw[dv] = T.cast(part[0] * T.float32(scale), dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # A DMA copy cannot cast, so the narrowing happens here in a VF block
                    # and the global copies below move identical dtypes only.
                    if dtype != "float32":
                        with T.SimtVF(threads=_STATE_LANES):
                            for dk, dv in T.Parallel(dim_k, dim_v):
                                ns_out[dk, dv] = T.cast(next_ub[dk, dv], dtype)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(o_raw, O[request, head, :])
                        T.copy(ns_out, NewState[request, head, :, :])
                    else:
                        T.copy(o_raw, O[request, head, :])
                        T.copy(next_ub, NewState[request, head, :, :])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            "tl.enable_fast_math": False,
        },
    )


def _v_split(batch, heads, dim_v):
    """Largest value split whose product stays within the 56 vector cores."""
    works = batch * heads
    best = 1
    for nv in (8, 4, 2):
        if dim_v % nv or (dim_v // nv) % 16:
            continue
        if works * nv <= 56:
            best = nv
            break
    return best


class AscendGLADecodeKernel(Kernel, GLADecodeFwdInterface):
    """Serve one GLA decode step on the vector engine."""

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: GLADecodeCall) -> str | None:
        """Why this kernel does not serve *call*, or ``None`` when it does.

        An odd head count above one is the contract every in-tree linear-attention
        kernel states: those models split the state into an even number of heads, or
        into a single one, so such a count is declined rather than compiled.
        """
        return head_count_refusal(call.heads) or super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        dtype = self.dtype_to_str(call.dtype)
        # A non-positive scale means "dk ** -0.5"; resolve it here exactly as the CUDA
        # implementation does, since the call carries the manifest default of -1.
        scale = call.scale if call.scale > 0 else call.dim_k**-0.5
        seq_len = int(getattr(call, "seq_len", 0) or 0)
        refusal = (getattr(call, "seq_refusal", None)
                   or getattr(call, "pregate_refusal", None))
        if refusal:
            raise ValueError(refusal)
        pregate = bool(getattr(call, "pregate", False))
        if _IMPL == "baseline":
            if not _fits(call.dim_k, call.dim_v, dtype):
                raise ValueError(
                    f"a {call.dim_k}x{call.dim_v} GLA state does not fit UB as one tile"
                )
            self._run = _decode_baseline(
                call.batch,
                call.heads,
                call.dim_k,
                call.dim_v,
                scale,
                dtype,
                _BLOCKS,
            )
        elif seq_len > 1 and _simd_supported(call.dim_k, call.dim_v, dtype):
            from tileops.kernels.ascend.linear_attention.gla_decode_multistep_simd import (
                build as build_multistep,
            )
            from tileops.kernels.ascend.linear_attention.gla_decode_multistep_simd import (
                ub_bytes as multistep_ub_bytes,
            )

            need = multistep_ub_bytes(
                call.dim_k, call.dim_v, dtype, call.batch * call.heads, seq_len
            )
            if need > _UB_BUDGET:
                raise ValueError(
                    f"a T={seq_len} {call.dim_k}x{call.dim_v} SIMD GLA state needs "
                    f"{need} B of UB, over the {_UB_BUDGET} B budget"
                )
            self._run = build_multistep(
                call.batch,
                call.heads,
                call.dim_k,
                call.dim_v,
                seq_len,
                scale,
                dtype,
                pregate=pregate,
            )
        elif _IMPL == "simd" and _simd_supported(call.dim_k, call.dim_v, dtype):
            from tileops.kernels.ascend.linear_attention.gla_decode_simd import (
                build as build_simd,
            )
            from tileops.kernels.ascend.linear_attention.gla_decode_simd import (
                ub_bytes as simd_ub_bytes,
            )

            need = simd_ub_bytes(call.dim_k, call.dim_v, dtype, call.batch * call.heads)
            if need > _UB_BUDGET:
                raise ValueError(
                    f"a {call.dim_k}x{call.dim_v} SIMD GLA state needs {need} B of UB, "
                    f"over the {_UB_BUDGET} B budget"
                )
            self._run = build_simd(
                call.batch,
                call.heads,
                call.dim_k,
                call.dim_v,
                scale,
                dtype,
            )
        else:
            need = _ub_bytes(call.dim_k, call.dim_v, dtype)
            if need > _UB_BUDGET:
                raise ValueError(
                    f"a {call.dim_k}x{call.dim_v} GLA state needs {need} B of UB, "
                    f"over the {_UB_BUDGET} B budget"
                )
            self._v_split = _v_split(call.batch, call.heads, call.dim_v)
            self._run = _decode(
                call.batch,
                call.heads,
                call.dim_k,
                call.dim_v,
                scale,
                dtype,
                self._v_split,
            )
        self._seq_len = seq_len if seq_len > 1 else 1
        self._shape = (call.batch, call.heads, call.dim_k, call.dim_v)
        if self._seq_len > 1:
            self._out_shape = (call.batch, self._seq_len, call.heads, call.dim_v)
        else:
            self._out_shape = (call.batch, call.heads, call.dim_v)
        self._state_shape = (call.batch, call.heads, call.dim_k, call.dim_v)

    def forward(self, q, k, v, gk, state, *, out=None, new_state=None):
        """Run the kernel, allocating each output only when the caller did not pass one.

        ``new_state`` may alias ``state``: every body loads a whole state tile into UB
        and barriers on that load before it writes the new tile, and one work item
        never reads another work item's state, so the in-place update has no race.
        """
        if out is None:
            out = torch.empty(self._out_shape, dtype=q.dtype, device=q.device)
        if new_state is None:
            new_state = torch.empty(self._state_shape, dtype=q.dtype, device=q.device)
        self._run(q, k, v, gk, state, out, new_state)
        return out, new_state

    def forward_into(self, q, k, v, gk, state, out, new_state):
        """Run the kernel into two required buffers; no output allocation."""
        self._run(q, k, v, gk, state, out, new_state)
        return out, new_state


if T is not None:
    from tileops.backend import register_kernel_type

    register_kernel_type("GLARecurrentFwdOp", "ascend", AscendGLADecodeKernel)
    register_kernel_type("GLARecurrentMultiStepFwdOp", "ascend", AscendGLADecodeKernel)
    register_kernel_type("GLARecurrentGatedMultiStepFwdOp", "ascend",
                         AscendGLADecodeKernel)
