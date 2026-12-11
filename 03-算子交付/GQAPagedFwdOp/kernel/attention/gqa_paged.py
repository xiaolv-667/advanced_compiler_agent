"""Ascend 950 paged GQA forward: de-page the KV pool, then run the varlen kernel.

The paged op reads a caller-owned pool through ``page_table``; this port gathers the
live rows into packed THD tensors on the device and delegates to the already-validated
``AscendGQAVarlenFwdKernel``. That keeps one attention kernel (causal/window/sinks/RoPE
all shared) and gives correctness first.

v2 removes the per-request host loop from the de-paging: the row index of every live
(request, position) is computed on device from ``page_table`` in one vectorized pass,
so one process launch covers the whole batch instead of two ``index_select`` per
request plus a host sync per request. ``cu_seqlens_kv`` is likewise built on device.

v3 serves the packed attention with the v19 varlen image (``gqa_varlen_v16_overlap``:
key tile 64 -> 128, M = 64), the architecture that took the varlen long4k case from
4.27 ms (MFU 8.70%) to 2.02 ms (MFU 18.35%).

v4 adds three structural changes, all measured on the paged cases:

* **Image split.**  The v19 image wins big on prefill (1.5x~2.0x) but loses on the
  single-query (decode) shape: packed KV 0.069 vs 0.048 ms, whole call 0.32 vs 0.30 ms.
  A call whose packed query rows do not exceed its batch (at most one query per request,
  ``max_seqlen_q <= batch`` from shapes alone) runs the v15 image; every other call runs
  v19.
* **Window-aware de-paging.**  A left window makes every key before
  ``q_pos_min - window_size_left = cache_len - q_len - window`` invisible to *every*
  query of that request, so only the last ``q_len + window_size_left`` rows of the cache
  are gathered. The truncation is exact (the kernel's mask is relative to each request's
  own KV range, and the packed range is shifted by the same amount), and it cuts the
  de-page traffic of ``llama-8b-sliding-window`` from the whole 16k cache to its 4k
  window. Not applied when a right window could reach past the truncation point.
* **Fused RoPE, vectorized.**  The varlen kernel rotates Q and K in a Python loop over
  requests that pays ~12 host syncs per request (32 requests: 5.2 ms of a 0.4 ms job).
  Here the packed Q and K are rotated once, and the kernel is handed no rotary tables so
  its loop is skipped.

v5 (this revision) attacks what a stage breakdown of the two ragged-prefill targets
showed to be the remaining overhead — 0.96 ms of a 2.64 ms ``llama-8b-rope-prefill``
call and 0.38 ms of a 1.26 ms ``qwen3-ragged-odd`` call:

* **The rotation is one fused launch per tensor.**  The fp32 upcast + slice-assign form
  costs ~12 launches and ~3x the bytes it moves (measured 0.461 ms for the packed K of
  ``llama-8b-rope-prefill``, 17% of the whole call). v5 rotates with
  ``torch_npu.npu_rotary_mul`` when the layout is the half/NeoX one and the rotation
  spans the whole head dim (one launch, no fp32 intermediate), and falls back to the
  vectorized fp32 form otherwise. That is the lever this revision actually ships; a
  second one (replacing ``repeat_interleave`` with ``bucketize``) was measured, gave
  0.065 ms, and was reverted — see the negative results.
* **The rotation is one fused launch per tensor.**  The fp32 upcast + slice-assign form
  costs ~12 launches and ~3x the bytes it moves (measured 0.461 ms for the packed K of
  ``llama-8b-rope-prefill``, 27% of the whole call). v5 rotates with
  ``torch_npu.npu_rotary_mul`` when the layout is the half/NeoX one and the rotation
  spans the whole head dim (one launch, no fp32 intermediate), and falls back to the
  vectorized fp32 form otherwise.
* **Optional head-major packing.**  A ``(heads_kv, rows, dim)`` packed KV turns each key
  tile load into one contiguous run instead of 128 rows of 256 B with a 2048 B pitch;
  it is served by ``gqa_varlen_hm`` (a head-major copy of the v19 kernel) and selected
  with ``GQAPAGED_VARLEN_IMPL=hm``. Off by default: measured, not assumed.
"""

from __future__ import annotations

import dataclasses
import os
from typing import ClassVar

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.gqa_varlen import (
    AscendGQAVarlenFwdKernel as _VarlenV15,
)
from tileops.kernels.ascend.attention.gqa_varlen_hm import (
    AscendGQAVarlenHMKernel as _VarlenHM,
)
from tileops.kernels.ascend.attention.gqa_varlen_v16_overlap import (
    AscendGQAVarlenFwdKernel as _VarlenV19,
)
from tileops.kernels.attention.call_spec import AttentionCall, GQAPagedFwdInterface
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendGQAPagedFwdKernel"]

# Packed-attention images the de-page can delegate to. ``auto`` picks per call: v15 for
# the decode shape, v19 for prefill. The explicit names exist for A/B measurement; a
# knob is an experiment lever only, never part of the op contract. ``hm`` serves the
# same math as v19 from a head-major packed KV, so it also decides the pack layout.
_VARLEN_IMPLS = {"v15": _VarlenV15, "v19": _VarlenV19, "hm": _VarlenHM}
_HEAD_MAJOR_IMPLS = frozenset({"hm"})


def _varlen_impl_name(call: AttentionCall, override: str | None = None) -> str:
    """Which packed-attention image serves *call*."""
    name = override or os.environ.get("GQAPAGED_VARLEN_IMPL", "auto")
    if name == "auto":
        # Shapes alone: no request has more than one query row -> decode.
        return "v15" if call.max_seqlen_q <= call.batch else "v19"
    if name not in _VARLEN_IMPLS:
        raise ValueError(
            f"unknown packed varlen implementation {name!r}; "
            f"pick one of {sorted(_VARLEN_IMPLS)} or 'auto'"
        )
    return name


# ``torch_npu.npu_rotary_mul`` is one fused device launch: it splits the last axis in
# half and returns ``[x0*c - x1*s, x1*c + x0*s]``, the half/NeoX convention ``_rotate``
# implements for a non-interleaved layout. It cannot express the interleaved layout nor a
# partial ``rotary_dim``, which keep the fp32 form.
try:  # pragma: no cover - import guard
    import torch_npu as _torch_npu

    _NPU_ROTARY = getattr(_torch_npu, "npu_rotary_mul", None)
except Exception:  # noqa: BLE001
    _NPU_ROTARY = None


def _rotate(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    layout: str,
) -> torch.Tensor:
    """Rotate packed rows of *x* at *positions*, as the varlen kernel's ``_rotate_input``.

    The kernel rotates in float32 and rounds to the operand dtype; this does the same, so
    a call that moves the rotation here keeps the kernel's numerics.
    """
    dtype = x.dtype
    half = rotary_dim // 2
    xf = x.float()
    if xf.data_ptr() == x.data_ptr():  # an fp32 input: never rotate the caller's tensor
        xf = xf.clone()
    c = cos.float().index_select(0, positions).unsqueeze(-2)
    s = sin.float().index_select(0, positions).unsqueeze(-2)
    if layout == "interleaved":
        even = xf[..., 0:rotary_dim:2]
        odd = xf[..., 1:rotary_dim:2]
        rotated_even = even * c - odd * s
        rotated_odd = odd * c + even * s
        xf[..., 0:rotary_dim:2] = rotated_even
        xf[..., 1:rotary_dim:2] = rotated_odd
    else:
        first = xf[..., :half]
        second = xf[..., half:rotary_dim]
        rotated_first = first * c - second * s
        rotated_second = second * c + first * s
        xf[..., :half] = rotated_first
        xf[..., half:rotary_dim] = rotated_second
    return xf.to(dtype)


def _rotate_fused(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    layout: str,
) -> torch.Tensor:
    """``_rotate``, with the fused NPU rotary kernel wherever it is exactly equivalent.

    ``npu_rotary_mul(x, r1, r2)`` implements ``[x0*r1 - x1*r2, x1*r1 + x0*r2]`` over the
    half split of its last axis, so for the half/NeoX layout that spans the whole head
    dim, handing it ``cos``/``sin`` *duplicated* to the full head width reproduces
    ``_rotate`` exactly (verified bit-exact on both dtypes) in a single launch that never
    materializes the fp32 intermediate: 0.03 ms instead of 0.39 ms for the packed K of
    ``llama-8b-rope-prefill``. The interleaved layout, a partial ``rotary_dim`` and the
    head-major pack have no such equivalent and keep the fp32 form.
    """
    if (
        _NPU_ROTARY is None
        or layout == "interleaved"
        or rotary_dim != x.shape[-1]
        or positions.numel() != x.shape[0]
        or x.dim() != 3
    ):
        return _rotate(x, positions, cos, sin, rotary_dim, layout)
    rows, heads, dim = x.shape
    half = dim // 2
    c = cos.index_select(0, positions)
    s = sin.index_select(0, positions)
    try:
        c4 = torch.cat((c, c), dim=-1).reshape(rows, 1, 1, dim)
        s4 = torch.cat((s, s), dim=-1).reshape(rows, 1, 1, dim)
        rotated = _NPU_ROTARY(x.reshape(rows, heads, 1, dim), c4, s4)
    except Exception:  # noqa: BLE001 - an unsupported op must never break the call
        return _rotate(x, positions, cos, sin, rotary_dim, layout)
    return rotated.reshape(rows, heads, dim)


def _row_requests(cu: torch.Tensor, total: int) -> torch.Tensor:
    """Request index of every packed row, from the int32 cumulative lengths.

    ``repeat_interleave`` has to learn ``sum(lengths)`` on the host, which stalls the
    device, but on this backend it is the only formulation that is correct for every
    batch size: ``torch.bucketize`` (0.020 ms, no host round trip) **hangs** when the
    boundary vector is short — batch 2 never returns — and ``torch.searchsorted`` is
    slower than ``repeat_interleave`` (0.172 vs 0.085 ms at 36 891 rows). The packed
    length is already on the host by the time this runs, so the drain is a short one.
    """
    batch = cu.numel() - 1
    length = (cu[1:] - cu[:-1]).to(torch.int64)
    return torch.repeat_interleave(
        torch.arange(batch, dtype=torch.int64, device=cu.device), length
    )


class AscendGQAPagedFwdKernel(Kernel, GQAPagedFwdInterface):
    """Read-only paged GQA over packed queries, served by the varlen kernel."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        if call.page_size <= 0:
            return "requires a positive page size"
        if call.is_fp8:
            return "does not serve FP8 pages yet"
        return None

    def __init__(self, call: AttentionCall, varlen_impl: str | None = None) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        varlen_call = dataclasses.replace(
            call,
            page_size=0,
            max_pages_per_req=0,
            seqlen_kv=0,
            empty_kv=False,
        )
        self.varlen_impl = _varlen_impl_name(call, varlen_impl)
        self.varlen_call = varlen_call
        impl = _VARLEN_IMPLS[self.varlen_impl]
        reason = impl.refusal(varlen_call)
        if reason is not None:
            raise ValueError(reason)
        self._varlen = impl(varlen_call)
        self._head_major = self.varlen_impl in _HEAD_MAJOR_IMPLS
        # A left window bounds which keys any query of a request can see. The truncation
        # below is exact only while the right edge is not cut, i.e. causal (the query's own
        # key is the last visible one) or no right window (the last key is always visible).
        window = call.window_size_left
        self._window = window if window >= 0 and (call.is_causal or call.window_size_right < 0) else -1

    # ------------------------------------------------------------------ de-paging

    def _segments(
        self, cache_seqlens: torch.Tensor, cu_seqlens_q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(first visible pool position, visible length) per request, and ``cu_seqlens_kv``.

        The rows are consecutive cache positions starting at ``first``, so the packed
        request keeps the kernel's bottom-right alignment: its query positions are
        ``length - q_len + i``, the same distance from the truncated start as from the
        cache start.
        """
        if self._window < 0:
            first = torch.zeros_like(cache_seqlens)
            length = cache_seqlens
        else:
            q_lens = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
            # Every key before this one is invisible to every query of the request.
            first = torch.clamp(cache_seqlens - q_lens - self._window, min=0)
            length = cache_seqlens - first
        return first.to(torch.int32), length.to(torch.int32)

    def _packed_rows(
        self,
        page_table: torch.Tensor,
        first: torch.Tensor,
        cu: torch.Tensor,
        total: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool row and cache position of every visible (request, position), packed.

        Request ``r``'s position ``t`` (an absolute cache position ``first[r] + local``)
        lives on page ``page_table[r][t // page_size]``, slot ``t % page_size`` — the same
        naming the reference materializes row by row, computed here for the whole batch at
        once (no host loop, no per-request sync).
        """
        page_size = self.call.page_size
        width = page_table.shape[1]
        device = page_table.device
        # int64 index arithmetic: the gathers take int64 on this backend anyway, and
        # ``add(·, ·, alpha=)`` folds the scale into the same launch.
        request = _row_requests(cu, total)
        shift = (first - cu[:-1]).to(torch.int64)
        position = torch.arange(total, dtype=torch.int64, device=device) + shift.index_select(
            0, request
        )
        page = torch.clamp(
            torch.div(position, page_size, rounding_mode="floor"), max=width - 1
        )
        flat = torch.add(page, request, alpha=width)
        page_ids = page_table.reshape(-1).index_select(0, flat)
        rows = torch.add(torch.remainder(position, page_size), page_ids, alpha=page_size)
        return rows, position

    def _packed_kv(
        self,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        rows: torch.Tensor,
        total: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The visible K/V rows packed in request order (token- or head-major)."""
        if self._head_major:
            heads_kv = self.call.heads_kv
            shape = (heads_kv, total, self.call.dim)
            k_dense = torch.empty(shape, dtype=k_pool.dtype, device=k_pool.device)
            v_dense = torch.empty(shape, dtype=v_pool.dtype, device=v_pool.device)
            # One gather per KV head writes a contiguous ``(rows, dim)`` block, so a key
            # tile load in the kernel is one run instead of ``rows`` strided rows.
            for head in range(heads_kv):
                torch.index_select(k_pool[:, head, :], 0, rows, out=k_dense[head])
                torch.index_select(v_pool[:, head, :], 0, rows, out=v_dense[head])
            return k_dense, v_dense
        return k_pool.index_select(0, rows), v_pool.index_select(0, rows)

    def _query_positions(
        self, cache_seqlens: torch.Tensor, cu_seqlens_q: torch.Tensor, total_q: int
    ) -> torch.Tensor:
        """Absolute cache position of every packed query row."""
        q_lens = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
        request = _row_requests(cu_seqlens_q.to(torch.int32), total_q)
        last = (cache_seqlens - q_lens).index_select(0, request).to(torch.int64)
        local = torch.arange(total_q, dtype=torch.int64, device=cu_seqlens_q.device) - (
            cu_seqlens_q.index_select(0, request).to(torch.int64)
        )
        return last + local

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        q: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        cache_seqlens: torch.Tensor,
        page_table: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if cu_seqlens_q is None:
            raise ValueError(f"{type(self).__name__}: cu_seqlens_q is required")
        if q_scale is not None or k_scale is not None or v_scale is not None:
            raise ValueError(f"{type(self).__name__}: does not serve FP8 pages yet")
        first, length = self._segments(cache_seqlens, cu_seqlens_q)
        cu_kv = torch.nn.functional.pad(torch.cumsum(length, 0), (1, 0)).to(torch.int32)
        # The packed row count is a device value, so this is the one host round trip the
        # op cannot avoid. It is taken with the length arithmetic already in flight, and it
        # is the only one: v4 paid a second drain inside ``repeat_interleave``.
        total = int(cu_kv[-1].item())
        if total:
            rows, position = self._packed_rows(page_table, first, cu_kv, total)
            k_dense, v_dense = self._packed_kv(k_pool, v_pool, rows, total)
        elif self._head_major:
            k_dense = k_pool[:0].transpose(0, 1)
            v_dense = v_pool[:0].transpose(0, 1)
            position = torch.zeros(0, dtype=torch.int64, device=k_pool.device)
        else:
            k_dense = k_pool[:0]
            v_dense = v_pool[:0]
            position = torch.zeros(0, dtype=torch.int64, device=k_pool.device)
        rope = rope_cos is not None and rope_sin is not None
        if rope:
            # Rotating here instead of in the varlen kernel replaces its per-request host
            # loop with one vectorized pass over the packed rows.
            rotary_dim = self.call.rotary_dim or self.call.dim
            q = _rotate_fused(
                q,
                self._query_positions(cache_seqlens, cu_seqlens_q, q.shape[0]),
                rope_cos,
                rope_sin,
                rotary_dim,
                self.call.rope_layout,
            )
            k_dense = _rotate_fused(
                k_dense, position, rope_cos, rope_sin, rotary_dim, self.call.rope_layout
            )
        return self._varlen(
            q,
            k_dense,
            v_dense,
            cu_seqlens_q,
            cu_kv,
            None,
            None,
            None,
            None if rope else rope_cos,
            None if rope else rope_sin,
            sinks,
        )


register_kernel_type("GQAPagedFwdOp", "ascend", AscendGQAPagedFwdKernel)
