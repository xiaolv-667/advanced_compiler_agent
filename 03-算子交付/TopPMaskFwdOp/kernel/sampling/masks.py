"""Streaming radix selection and logit masks with bounded unified-buffer storage."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.sampling.radix_reduce import (
    _mass_cache_tile,
    _mass_tile,
    _mass_ws4_tile,
    _mass_ws_tile,
    _max_tile,
    _prob_mask_tile,
    _rank_tile,
)
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.sampling.call_spec import (
    TopKMaskFwdInterface,
    TopKTopPMaskFwdInterface,
    TopPMaskFwdInterface,
)

__all__ = [
    "AscendTopKMaskKernel",
    "AscendTopKTopPMaskKernel",
    "AscendTopPMaskKernel",
]


def _key(value, shift):
    value = T.cast(value, "float32")
    bits = T.reinterpret(T.if_then_else(value == 0, T.float32(0), value), "uint32")
    return (
        T.if_then_else(
            T.isnan(value),
            T.uint32(0xFFFFFFFF),
            T.if_then_else(bits >> 31 != 0, ~bits, bits ^ T.uint32(0x80000000)),
        )
        >> shift
    )


def _value_from_key(key, shift):
    full = key << shift
    full = T.if_then_else(full >> 31 == 0, full | T.uint32((1 << shift) - 1), full)
    raw = T.if_then_else(full >> 31 == 0, ~full, full ^ T.uint32(0x80000000))
    return T.reinterpret(raw, "float32")


def _sub_sat(k, d):
    """Unsigned saturated subtraction ``max(k - d, 0)`` for the key anchors."""
    return T.if_then_else(k > T.uint32(d), k - T.uint32(d), T.uint32(0))


@functools.lru_cache(maxsize=256)
def _build(batch, vocab, dtype, mode):
    # Two row tiles plus reduction scratch fit in UB for every supported dtype.
    width = min(16384, max(64, tilelang.next_power_of_2(vocab)))
    chunks = (vocab + width - 1) // width
    padded = chunks * width
    blocks = min(batch, 56)
    shift = 16 if dtype == "bfloat16" else 13 if dtype == "float16" else 0
    bits = 32 - shift
    # Adaptive anchors.  Low p keeps a nucleus close to the row maximum, so a
    # dense positive bracket (4/5 passes) is enough.  High p can reach across
    # zero; use the cross-zero anchors and fall back only in the narrow gap.
    # All dtypes have a cross-zero configuration now (fp32 included).
    P_SPLIT = 0.82
    if dtype == "bfloat16":
        P3, PB3 = 255, 8
        P2, PB2 = 511, 8
        P1, PB1 = 1535, 10
        D3, B3 = 1023, 10
        K2, K1 = 0x4380, 0x3F80
        B1C = 10
    elif dtype == "float16":
        P3, PB3 = 1023, 10
        P2, PB2 = 2047, 10
        P1, PB1 = 6143, 12
        D3, B3 = 16383, 14
        K2, K1 = 0x233FE, 0x1F3FF
        B1C = 14
    else:
        P3, PB3 = 4194303, 22
        P2, PB2 = 8388607, 22
        P1, PB1 = 25165823, 24
        D3, B3 = 1073741823, 30
        K2, K1 = 0x7FFFFFFF, 0x40000000
        B1C = 30
    has_k = mode in ("top_k", "top_k_top_p")
    has_p = mode in ("top_p", "top_k_top_p")
    w_in_ub = has_p and dtype != "float32" and chunks <= 2

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        K: T.Tensor((batch,), "int32"),
        P: T.Tensor((batch,), "float32"),
        W: T.Tensor((T.dynamic("ws"),), "float32"),
        Y: T.Tensor((batch, vocab), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((width,), dtype)
            y = T.alloc_shared((width,), dtype)
            if has_p:
                w_ub = T.alloc_shared(
                    (chunks * width if w_in_ub else width,), "float32"
                )
            stats = T.alloc_shared((64,), "float32")
            above_ub = T.alloc_shared((32,), "float32")
            param = T.alloc_shared((8,), "float32")
            kval = T.alloc_shared((8,), "int32")
            count_out = T.alloc_shared((8,), "int32")
            for r in T.serial(T.ceildiv(batch, blocks)):
                row = r * blocks + bx
                if row < batch:
                    if mode != "top_k":
                        T.copy(P[row : row + 1], param[:1])
                    if has_k:
                        T.copy(K[row : row + 1], kval[:1])
                    maximum = T.alloc_var("float32", init=-T.infinity("float32"))
                    nan_seen = T.alloc_var("float32", init=0)
                    if has_p:
                        for chunk in T.serial(chunks):
                            start = chunk * width
                            count = T.min(width, vocab - start)
                            T.copy(X[row, start : start + count], x[:count])
                            _max_tile(x, stats, count, dtype)
                            maximum = T.max(maximum, stats[0])
                            nan_seen = nan_seen + stats[8]
                    cutoff = T.alloc_var("uint32", init=0)
                    if has_k:  # noqa: SIM102 -- compile-time mode removes unused parameter reads
                        if kval[0] < vocab:
                            for step in T.serial(bits):
                                pivot = cutoff | (T.uint32(1) << (bits - 1 - step))
                                rank = T.alloc_var("int32", init=0)
                                for chunk in T.serial(chunks):
                                    start = chunk * width
                                    count = T.min(width, vocab - start)
                                    T.copy(X[row, start : start + count], x[:count])
                                    _rank_tile(x, count_out, count, pivot, shift, dtype)
                                    rank = rank + count_out[0]
                                if rank >= kval[0]:
                                    cutoff = pivot
                    if has_k:  # noqa: SIM102 -- compile-time mode removes unused parameter reads
                        if kval[0] < vocab:
                            nan_seen = T.float32(0)
                    nucleus = T.alloc_var("uint32", init=0)
                    mass = T.alloc_var("float32", init=0)
                    k_max = T.alloc_var("uint32", init=0)
                    a1 = T.alloc_var("uint32", init=0)
                    a2 = T.alloc_var("uint32", init=0)
                    a3 = T.alloc_var("uint32", init=0)
                    ab1 = T.alloc_var("float32", init=0)
                    ab2 = T.alloc_var("float32", init=0)
                    ab3 = T.alloc_var("float32", init=0)
                    search_bits = T.alloc_var("int32", init=bits)
                    dense_mode = T.alloc_var("int32", init=0)
                    if has_p:  # noqa: SIM102 -- compile-time mode removes unused parameter reads
                        if (
                            param[0] > 0
                            and param[0] < 1
                            and nan_seen == 0
                            and (
                                maximum != T.infinity("float32")
                                and maximum != -T.infinity("float32")
                            )
                        ):
                            if not has_k and param[0] < 1:
                                k_max = _key(maximum, shift)
                                if param[0] <= T.float32(P_SPLIT):
                                    dense_mode = T.int32(1)
                                    a3 = _sub_sat(k_max, P3)
                                    a2 = _sub_sat(k_max, P2)
                                    a1 = _sub_sat(k_max, P1)
                                else:
                                    dense_mode = T.int32(0)
                                    a3 = _sub_sat(k_max, D3)
                                    a2 = T.uint32(K2)
                                    a1 = T.uint32(K1)
                                ab1 = _value_from_key(a1, shift)
                                ab2 = _value_from_key(a2, shift)
                                ab3 = _value_from_key(a3, shift)
                                above_ub[8] = T.float32(0)
                                above_ub[16] = T.float32(0)
                                above_ub[24] = T.float32(0)
                            for chunk in T.serial(chunks):
                                start = chunk * width
                                count = T.min(width, vocab - start)
                                T.copy(X[row, start : start + count], x[:count])
                                if param[0] < 1:
                                    if has_k:
                                        _mass_cache_tile(
                                            x,
                                            W,
                                            bx * padded + start,
                                            w_ub,
                                            stats,
                                            count,
                                            cutoff,
                                            maximum,
                                            shift,
                                            dtype,
                                            True,
                                            T.float32(0),
                                            T.float32(0),
                                            T.float32(0),
                                            not w_in_ub,
                                            chunk * width if w_in_ub else 0,
                                        )
                                    else:
                                        _mass_cache_tile(
                                            x,
                                            W,
                                            bx * padded + start,
                                            w_ub,
                                            stats,
                                            count,
                                            cutoff,
                                            maximum,
                                            shift,
                                            dtype,
                                            False,
                                            ab1,
                                            ab2,
                                            ab3,
                                            not w_in_ub,
                                            chunk * width if w_in_ub else 0,
                                        )
                                        above_ub[8] = above_ub[8] + stats[8]
                                        above_ub[16] = above_ub[16] + stats[16]
                                        above_ub[24] = above_ub[24] + stats[24]
                                else:
                                    _mass_tile(x, stats, count, cutoff, maximum, shift, dtype, has_k)
                                mass = mass + stats[0]
                            target = T.max(mass * param[0], T.float32(2.0**-126))
                            if param[0] < 1:
                                if not has_k:
                                    if above_ub[24] >= target:
                                        nucleus = a3
                                        search_bits = T.if_then_else(
                                            dense_mode != 0, T.int32(PB3), T.int32(B3)
                                        )
                                    else:
                                        if above_ub[16] >= target:
                                            if dense_mode != 0:
                                                nucleus = a2
                                                search_bits = PB2
                                            else:
                                                # (a2, a3) is the narrow cross-zero gap;
                                                # no 10/14/30-bit bracket covers it.
                                                nucleus = T.uint32(0)
                                                search_bits = bits
                                        else:
                                            if above_ub[8] >= target:
                                                nucleus = a1
                                                search_bits = T.if_then_else(
                                                    dense_mode != 0, T.int32(PB1), T.int32(B1C)
                                                )
                                            else:
                                                nucleus = T.uint32(0)
                                                search_bits = bits
                                if has_k:
                                    for step in T.serial(bits):
                                        pivot = nucleus | (T.uint32(1) << (bits - 1 - step))
                                        above = T.alloc_var("float32", init=0)
                                        for chunk in T.serial(chunks):
                                            start = chunk * width
                                            count = T.min(width, vocab - start)
                                            if not w_in_ub:
                                                T.copy(
                                                    W[
                                                        bx * padded + start : bx * padded
                                                        + start
                                                        + count
                                                    ],
                                                    w_ub[:count],
                                                )
                                            _mass_ws_tile(
                                                w_ub,
                                                stats,
                                                count,
                                                _value_from_key(T.max(pivot, cutoff), shift),
                                                maximum,
                                                chunk * width if w_in_ub else 0,
                                            )
                                            above = above + stats[0]
                                        if above >= target:
                                            nucleus = pivot
                                else:
                                    n_psteps = (search_bits + 1) // 2
                                    for pstep in T.serial(n_psteps):
                                        rem = search_bits - 2 * pstep
                                        step = T.uint32(1) << T.cast(T.max(rem - 2, 0), "uint32")
                                        ng = T.if_then_else(rem >= 2, T.int32(3), T.int32(1))
                                        b1 = _value_from_key(T.max(nucleus + step, cutoff), shift)
                                        b2 = _value_from_key(
                                            T.max(nucleus + T.uint32(2) * step, cutoff), shift
                                        )
                                        b3 = _value_from_key(
                                            T.max(nucleus + T.uint32(3) * step, cutoff), shift
                                        )
                                        for j in T.serial(4):
                                            above_ub[j * 8] = T.float32(0)
                                        for chunk in T.serial(chunks):
                                            start = chunk * width
                                            count = T.min(width, vocab - start)
                                            if not w_in_ub:
                                                T.copy(
                                                    W[
                                                        bx * padded + start : bx * padded
                                                        + start
                                                        + count
                                                    ],
                                                    w_ub[:count],
                                                )
                                            _mass_ws4_tile(
                                                w_ub,
                                                stats,
                                                count,
                                                b1,
                                                b2,
                                                b3,
                                                maximum,
                                                chunk * width if w_in_ub else 0,
                                            )
                                            for j in T.Unroll(3, explicit=True):
                                                above_ub[(j + 1) * 8] = (
                                                    above_ub[(j + 1) * 8] + stats[(j + 1) * 8]
                                                )
                                        best = T.alloc_var("uint32", init=0)
                                        for j in T.Unroll(3, explicit=True):
                                            if j < ng and above_ub[(j + 1) * 8] >= target:
                                                best = T.uint32(j + 1)
                                        nucleus = nucleus + best * step
                    for chunk in T.serial(chunks):
                        start = chunk * width
                        count = T.min(width, vocab - start)
                        T.copy(X[row, start : start + count], x[:count])
                        if has_p:
                            if not has_k:
                                if (
                                    nan_seen == 0
                                    and maximum != T.infinity("float32")
                                    and maximum != -T.infinity("float32")
                                ):
                                    if param[0] > 0 and param[0] < 1:
                                        _prob_mask_tile(
                                            x,
                                            y,
                                            count,
                                            maximum,
                                            _value_from_key(nucleus, shift),
                                            cutoff,
                                            shift,
                                            dtype,
                                            param,
                                            kval,
                                            vocab,
                                            nan_seen,
                                            has_p,
                                            has_k,
                                            0,
                                        )
                                    elif param[0] == 1:
                                        _prob_mask_tile(
                                            x,
                                            y,
                                            count,
                                            maximum,
                                            _value_from_key(nucleus, shift),
                                            cutoff,
                                            shift,
                                            dtype,
                                            param,
                                            kval,
                                            vocab,
                                            nan_seen,
                                            has_p,
                                            has_k,
                                            1,
                                        )
                                    else:
                                        _prob_mask_tile(
                                            x,
                                            y,
                                            count,
                                            maximum,
                                            _value_from_key(nucleus, shift),
                                            cutoff,
                                            shift,
                                            dtype,
                                            param,
                                            kval,
                                            vocab,
                                            nan_seen,
                                            has_p,
                                            has_k,
                                            2,
                                        )
                                else:
                                    _prob_mask_tile(
                                        x,
                                        y,
                                        count,
                                        maximum,
                                        _value_from_key(nucleus, shift),
                                        cutoff,
                                        shift,
                                        dtype,
                                        param,
                                        kval,
                                        vocab,
                                        nan_seen,
                                        has_p,
                                        has_k,
                                        2,
                                    )
                            else:
                                _prob_mask_tile(
                                    x,
                                    y,
                                    count,
                                    maximum,
                                    _value_from_key(nucleus, shift),
                                    cutoff,
                                    shift,
                                    dtype,
                                    param,
                                    kval,
                                    vocab,
                                    nan_seen,
                                    has_p,
                                    has_k,
                                    2,
                                )
                        else:
                            _prob_mask_tile(
                                x,
                                y,
                                count,
                                maximum,
                                _value_from_key(nucleus, shift),
                                cutoff,
                                shift,
                                dtype,
                                param,
                                kval,
                                vocab,
                                nan_seen,
                                has_p,
                                has_k,
                                2,
                            )
                        T.copy(y[:count], Y[row, start : start + count])

    return tilelang.compile(main, target="ascend", out_idx=[4])


class _MaskKernel(Kernel):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    mode: ClassVar[str]

    @classmethod
    def refusal(cls, call):
        if call.batch * call.vocab > 2**31 - 1:
            return "logit offsets require B * V <= 2**31 - 1"
        return None

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call
        self.kernel = (
            _build(call.batch, call.vocab, str(call.dtype).split(".")[-1], self.mode)
            if call.batch and call.vocab
            else None
        )
        width = min(16384, max(64, tilelang.next_power_of_2(call.vocab)))
        self.padded = ((call.vocab + width - 1) // width) * width
        self.blocks = min(call.batch, 56)
        self.has_p = self.mode in ("top_p", "top_k_top_p")
        self.w_in_ub = (
            self.has_p
            and call.dtype != torch.float32
            and self.padded // width <= 2
        )

    def _run(self, logits, k=None, p=None):
        if self.kernel is None:
            return torch.empty_like(logits)
        # Unused arguments remain device buffers and never influence the selected mode.
        if k is None:
            k = torch.empty((self.call.batch,), dtype=torch.int32, device=logits.device)
        if p is None:
            p = torch.empty((self.call.batch,), dtype=torch.float32, device=logits.device)
        # The row's unnormalised weights, one tile-padded row per vector block. A
        # top-k-only call never reads it, so it passes a single dummy element.
        if self.has_p and not self.w_in_ub:
            w = torch.empty((self.blocks * self.padded,), dtype=torch.float32, device=logits.device)
        else:
            w = torch.empty((1,), dtype=torch.float32, device=logits.device)
        return self.kernel(logits, k, p, w)


class AscendTopKMaskKernel(_MaskKernel, TopKMaskFwdInterface):
    mode = "top_k"

    def forward(self, logits, k):
        return self._run(logits, k=k)


class AscendTopPMaskKernel(_MaskKernel, TopPMaskFwdInterface):
    mode = "top_p"

    def forward(self, logits, p):
        return self._run(logits, p=p)


class AscendTopKTopPMaskKernel(_MaskKernel, TopKTopPMaskFwdInterface):
    mode = "top_k_top_p"

    def forward(self, logits, k, p):
        return self._run(logits, k=k, p=p)


register_kernel_type("TopKMaskFwdOp", "ascend", AscendTopKMaskKernel)
register_kernel_type("TopPMaskFwdOp", "ascend", AscendTopPMaskKernel)
register_kernel_type("TopKTopPMaskFwdOp", "ascend", AscendTopKTopPMaskKernel)
