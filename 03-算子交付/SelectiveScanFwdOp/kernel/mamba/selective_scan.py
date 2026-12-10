"""Ascend selective State Space Model (SSM) recurrence with packed-sequence resets."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import SelectiveScanFwdInterface

__all__ = ["AscendSelectiveScanKernel"]


@functools.lru_cache(maxsize=64)
def _scan(dim, length, states, groups, dtype, skip, gate, bias, segmented, initial, softplus):
    batch = T.dynamic("batch")
    # Each lane owns a channel's state, avoiding global intermediate state histories.
    blocks = 64

    @T.prim_func
    def main(
        U: T.Tensor((batch, dim, length), dtype),
        Delta: T.Tensor((batch, dim, length), dtype),
        A: T.Tensor((dim, states), "float32"),
        B: T.Tensor((batch, groups, states, length), dtype),
        C: T.Tensor((batch, groups, states, length), dtype),
        D: T.Tensor((dim,), "float32"),
        Z: T.Tensor((batch, dim, length), dtype),
        Bias: T.Tensor((dim,), "float32"),
        Seq: T.Tensor((batch, length), "int32"),
        Init: T.Tensor((batch, dim, states), "float32"),
        Y: T.Tensor((batch, dim, length), dtype),
        Final: T.Tensor((batch, dim, states), "float32"),
    ):
        with T.Kernel(blocks) as bx, T.SimtVF(threads=256):
            for step in T.serial(T.ceildiv(batch * dim, blocks * 256)):
                for j in T.Parallel(256, coalesced_width=T.int32(1)):
                    channel = (step * blocks + bx) * 256 + j
                    if channel < batch * dim:
                        b, d = channel // dim, channel % dim
                        g = d // (dim // groups)
                        state = T.alloc_local((states,), "float32")
                        decay = T.alloc_local((states,), "float32")
                        for n in T.unroll(states):
                            state[n] = 0
                            if initial:
                                state[n] = Init[b, d, n]
                            decay[n] = A[d, n]
                        for t in T.serial(length):
                            if segmented and t > 0 and Seq[b, t] != Seq[b, T.max(0, t - 1)]:
                                for n in T.unroll(states):
                                    state[n] = 0
                            dt = T.cast(Delta[b, d, t], "float32")
                            if bias:
                                dt = dt + Bias[d]
                            if softplus:
                                dt = T.if_then_else(dt > 20, dt, T.log(1 + T.exp(T.min(dt, 20))))
                            u = T.cast(U[b, d, t], "float32")
                            acc = T.alloc_local((1,), "float32")
                            acc[0] = 0
                            for n in T.unroll(states):
                                state[n] = T.exp(dt * decay[n]) * state[n] + dt * u * T.cast(
                                    B[b, g, n, t], "float32"
                                )
                                acc[0] = acc[0] + state[n] * T.cast(C[b, g, n, t], "float32")
                            if skip:
                                acc[0] = acc[0] + D[d] * u
                            if gate:
                                z = T.cast(Z[b, d, t], "float32")
                                acc[0] = acc[0] * z / (1 + T.exp(-z))
                            Y[b, d, t] = T.cast(acc[0], dtype)
                        for n in T.unroll(states):
                            Final[b, d, n] = state[n]

    return tilelang.compile(main, target="ascend", out_idx=[10, 11])


class AscendSelectiveScanKernel(Kernel, SelectiveScanFwdInterface):
    """Scan recurrent state without materializing an entire time-by-state tensor."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self._run = _scan(
            call.dim,
            call.seqlen,
            call.dstate,
            call.groups,
            self.dtype_to_str(call.dtype),
            call.has_skip,
            call.has_gate,
            call.has_bias,
            call.has_seq_idx,
            call.has_init,
            call.softplus,
        )
        self._dim, self._states = call.dim, call.dstate
        self._float = torch.empty(call.dim, dtype=torch.float32, device=call.device)

    def forward(
        self,
        u,
        delta,
        A,
        B_in,
        C_in,
        D_in=None,
        z=None,
        delta_bias=None,
        seq_idx=None,
        initial_states=None,
    ):
        if seq_idx is None:
            seq_idx = torch.empty((u.shape[0], u.shape[2]), dtype=torch.int32, device=u.device)
        if initial_states is None:
            initial_states = torch.empty(
                (u.shape[0], self._dim, self._states), dtype=torch.float32, device=u.device
            )
        return self._run(
            u,
            delta,
            A,
            B_in,
            C_in,
            self._float if D_in is None else D_in,
            u if z is None else z,
            self._float if delta_bias is None else delta_bias,
            seq_idx,
            initial_states,
        )


register_kernel_type("SelectiveScanFwdOp", "ascend", AscendSelectiveScanKernel)

# The v2 rewrite (token-major gating tensors, two-token step) takes the dispatch wherever
# its own refusal lets it, and leaves the calls it declines to the kernel above.
from tileops.kernels.ascend.mamba import selective_scan_v2  # noqa: E402,F401

# v4 is the real-vector-unit rewrite (64 lanes of float32 per instruction, state in vector
# registers across a DMA window).  It registers `ascend-v4` and prefers itself over both
# shipped paths, so importing it here is what puts it in charge; its own refusal keeps the
# shapes its 64-channel tile cannot serve on v2.  `TILEOPS_SS_LEGACY=1` makes it refuse
# every call, which is how the A/B/A measurements keep the old path reachable.
from tileops.kernels.ascend.mamba import selective_scan_v4  # noqa: E402,F401

# v4b (state in the lane dimension) is kept on disk but NOT imported: it measured 3.6966 ms
# (1.42x over v4) but fails `pytest tests/ops/test_selective_scan.py` inside the full suite
# with 72% of `y` wrong (the state itself looks right, so the vcpadd readout tree is the
# suspect: the four 16-lane group sums do not land in lanes 0..3 as assumed), so it must not
# serve any call until that is understood.  Its registration is `ascend-v4b` and it carries no ``preferred_over``.
from tileops.kernels.ascend.mamba import selective_scan_v4b  # noqa: E402,F401

# v4c (two independent channel groups per block, for ILP) prefers itself over v4b.
# v4c (two channel groups per block, for ILP) is kept on disk but NOT imported: its generated
# code loses the B_in/C_in staging entirely (grep the .cce for B_in -> 0 hits), so it is wrong
# at every shape.  Registration key `ascend-v4c`, no preferred_over.
# from tileops.kernels.ascend.mamba import selective_scan_v4c  # noqa: E402,F401

# v4e (readout reduction moved into the per-window SimtVF pass) prefers itself over v4b.
# v4e (readout reduction in a per-window SimtVF pass) is kept on disk but NOT imported: it
# measured 5.8152 ms, worse than v4b's 2.93, because each SimtVF thread walks a 16-element
# run 64 elements apart (bank-conflicted); the vector-side vcgadd+vcpadd is cheaper.
# from tileops.kernels.ascend.mamba import selective_scan_v4e  # noqa: E402,F401

# v4f (token-major gate + skip staging, no per-token gather for them) prefers v4b.
# v4f (token-major gate/skip staging) is kept on disk but NOT imported: it measured 3.0632 ms,
# 4% worse than v4b's 2.9346 -- the two 32 KiB staging tiles cost more than the two gathers
# (7 cycles each) they replaced.
# from tileops.kernels.ascend.mamba import selective_scan_v4f  # noqa: E402,F401

# v4g (B/C replicated by vselr on a register instead of a per-token gather) prefers v4b.
from tileops.kernels.ascend.mamba import selective_scan_v4g  # noqa: E402,F401

# v4j (adversarial review 12-03): removes 3 dead-code sites found by dumping the generated
# code (an overwritten vgather2+vcvt, a written-but-never-read dtp, and bias_c never filled);
# token body shrinks from 33 vector instr / 4 gathers to 15 / 2 -> measured 1.6323 ms (1.584x).
from tileops.kernels.ascend.mamba import selective_scan_v4j  # noqa: E402,F401

# v4h (dt staged replicated token-major, read by vld; softplus off the critical path) prefers v4g.
# v4h (dt staged replicated token-major) is kept on disk but NOT imported: the SimtVF staging
# stores cost ~48 cycles/token (8192 scattered stores/window), so it measured 5.3168 ms -- 2x
# worse than v4g.  Third confirmation that SimtVF bulk replication loses to vgather2.
# from tileops.kernels.ascend.mamba import selective_scan_v4h  # noqa: E402,F401

# v3 (state-in-lane rewrite) is kept on disk but NOT wired into the dispatch: it was still
# unverified when the machine's NPU subsystem went unstable on 2026-12-10 23:00 (device
# property queries and even a 256x256 matmul hang on idle cards), and its measured latency
# was not better than v2.  Re-enable this import only after test_selective_scan.py passes on
# a clean window.  Its registration is `ascend-v3` and it carries NO preferred_over on
# purpose, so restoring this import alone cannot take the dispatch from v2; taking it needs
# preferred_over added back too.
# from tileops.kernels.ascend.mamba import selective_scan_v3  # noqa: E402,F401
