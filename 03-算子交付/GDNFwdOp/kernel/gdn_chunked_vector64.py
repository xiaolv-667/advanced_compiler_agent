"""Compose qualified fused inverse and SIMD state; direct bounded output."""

import functools

import tilelang
import torch

from tileops._kernels.ascend.linear_attention.gdn_inverse64_gram import inverse
from tileops._kernels.ascend.linear_attention.gdn_inverse64_gram_compact import (
    inverse as compact_inverse,
)
from tileops._kernels.ascend.linear_attention.gdn_pack_compact64 import pack as compact_pack
from tileops._kernels.ascend.linear_attention.gdn_pack_group_reuse64 import pack as group_pack
from tileops._kernels.ascend.linear_attention.gdn_pack_vector64 import pack
from tileops._kernels.ascend.linear_attention.gdn_sequential_vector_output import prim
from tileops._kernels.ascend.linear_attention.gdn_weighted_wu_vector64 import weighted_wu


@functools.lru_cache(maxsize=1)
def _vector_cores():
    """Blocks this kernel may occupy: one per vector core, not one per Cube core."""
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        return max(1, int(getattr(props, "vector_core_num", 0)) or 32)
    except Exception:  # CPU-only import or no torch_npu
        return 32


@functools.lru_cache(maxsize=96)
def output_state(B, N, H, K, V, dtype, initial, VT, tokens, exact, grid):
    return tilelang.compile(
        prim(
            B, N, H, K, V, dtype, initial, VT=VT, C=64, tokens=tokens, exact=exact, grid_=grid
        ),
        target="ascend",
        out_idx=[9],
    )


class ChunkedGDNVector64:
    state_vt = 128

    def __init__(
        self, B, S, H, HV, K, V, dtype, scale, initial, norm, raw_gate, beta_sigmoid, negative
    ):
        self.length = S
        N = (S + 63) // 64
        J = B * N * HV
        grid = _vector_cores()
        # VT=128 wins once there are enough jobs to fill the cores; below that the
        # doubled GEMM width costs more parallelism than it buys (measured at HV=8).
        self.state_vt = 128 if B * HV >= 16 else 64
        pack_builder = pack
        group = 1
        if not norm and HV > H:
            assert HV % H == 0
            group = HV // H
            pack_builder = group_pack if B * N * H >= 64 else compact_pack
        self.pack = tilelang.compile(
            pack_builder(
                B, S, H, HV, K, V, dtype, scale, initial, norm, raw_gate, beta_sigmoid,
                negative, grid_=grid,
            ),
            target="ascend",
        )
        inverse_prim = (
            inverse(J, K, dtype, grid_=grid)
            if group == 1
            else compact_inverse(J, K, dtype, group=group, grid_=grid)
        )
        self.inverse = tilelang.compile(inverse_prim, target="ascend")
        self.wu = weighted_wu(64, K, V, dtype, grid_=grid, allocate=False)
        self.state_args = (B, N, HV, K, V, dtype, initial)
        self.state_grid = grid
        # Shapes of the pack/inverse/wu intermediates. They live only inside one
        # call, so they are allocated once and reused; a call on another stream
        # gets its own set (a same-stream call cannot overlap by construction).
        self.intermediate = (B * N * (H if group > 1 else HV), J, 64, K, V)
        self._workspaces = {}

    def _workspace(self, q, v):
        stream = torch.npu.current_stream()
        ws = self._workspaces.get(stream)
        if ws is None:
            pk_j, J, C, K, V = self.intermediate
            dev, f32 = q.device, torch.float32

            def buf(*shape, dtype):
                return torch.empty(shape, dtype=dtype, device=dev)

            ws = {
                "QP": buf(pk_j, C, K, dtype=q.dtype),
                "KP": buf(pk_j, C, K, dtype=q.dtype),
                "VP": buf(J, C, V, dtype=v.dtype),
                "BP": buf(J, C, dtype=f32),
                "GP": buf(J, C, dtype=f32),
                "QG": buf(J, C, K, dtype=q.dtype),
                "KG": buf(J, C, K, dtype=q.dtype),
                "KE": buf(J, C, K, dtype=q.dtype),
                "B": buf(J, C, C, dtype=q.dtype),
                "Att": buf(J, C, C, dtype=q.dtype),
                "W": buf(J, C, K, dtype=q.dtype),
                "U": buf(J, C, V, dtype=v.dtype),
            }
            self._workspaces[stream] = ws
        return ws

    def __call__(self, q, k, v, g, beta, h0, A_log, dt_bias, output=None, offset=0):
        ws = self._workspace(q, v)
        self.pack(
            q, k, v, g, beta, h0, A_log, dt_bias,
            ws["QP"], ws["KP"], ws["VP"], ws["BP"], ws["GP"],
            ws["QG"], ws["KG"], ws["KE"],
        )
        self.inverse(ws["QP"], ws["KP"], ws["BP"], ws["GP"], ws["B"], ws["Att"])
        self.wu(ws["B"], ws["KG"], ws["VP"], ws["BP"], ws["W"], ws["U"])
        if output is None:
            output = torch.empty(
                (q.shape[0], self.length, v.shape[2], v.shape[3]), device=v.device, dtype=v.dtype
            )
        self.states = output_state(
            *self.state_args,
            min(self.state_vt, v.shape[3]),
            self.length,
            output.shape[1] == self.length and offset == 0,
            self.state_grid,
        )
        final = self.states(
            ws["W"], ws["U"], ws["KE"], ws["GP"], h0, ws["QG"], ws["Att"], output, offset
        )
        return output, final

    def get_kernel_source(self):
        return "\n".join(
            x.get_kernel_source() for x in vars(self).values() if hasattr(x, "get_kernel_source")
        )


build = functools.lru_cache(maxsize=96)(ChunkedGDNVector64)
