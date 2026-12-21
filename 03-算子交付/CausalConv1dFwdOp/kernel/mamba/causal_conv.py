"""Ascend causal depthwise convolution over packed sequences and decode states."""

import functools
import weakref
from collections import OrderedDict

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import CausalConv1dFwdInterface, CausalConv1dUpdateFwdInterface

__all__ = ["AscendCausalConv1dKernel", "AscendCausalConv1dUpdateKernel"]


@functools.lru_cache(maxsize=64)
def _prefill_gather(dim, width, dtype, bias, initial, silu):
    total, batch = T.dynamic("total"), T.dynamic("batch")
    # Bound the per-core output tile; sequences and their offsets stay on the device.
    tile = 2048
    blocks = 56

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        W: T.Tensor((dim, width), dtype),
        State: T.Tensor((batch, dim, width - 1), dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        Bias: T.Tensor((dim,), dtype),
        Initial: T.Tensor((batch,), "bool"),
        Y: T.Tensor((total * dim,), dtype),
    ):
        with T.Kernel(blocks) as bx:
            out = T.alloc_shared((tile,), dtype)
            for step in T.serial(T.ceildiv(total * dim, blocks * tile)):
                start = (step * blocks + bx) * tile
                if start < total * dim:
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(tile, coalesced_width=T.int32(1)):
                            index = start + j
                            if index < total * dim:
                                t, d = index // dim, index % dim
                                sequence = T.alloc_local((1,), "int32")
                                sequence[0] = 0
                                for s in T.serial(batch):
                                    if t >= Offsets[s] and t < Offsets[s + 1]:
                                        sequence[0] = s
                                begin = Offsets[sequence[0]]
                                acc = T.alloc_local((1,), "float32")
                                acc[0] = 0
                                for k in T.unroll(width):
                                    pos = t - width + 1 + k
                                    value = T.alloc_local((1,), "float32")
                                    value[0] = 0
                                    if pos >= begin:
                                        value[0] = T.cast(X[pos, d], "float32")
                                    elif initial and Initial[sequence[0]]:
                                        value[0] = T.cast(
                                            State[sequence[0], d, width - 1 + pos - begin],
                                            "float32",
                                        )
                                    acc[0] = acc[0] + value[0] * T.cast(W[d, k], "float32")
                                if bias:
                                    acc[0] = acc[0] + T.cast(Bias[d], "float32")
                                if silu:
                                    acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                out[j] = T.cast(acc[0], dtype)
                    count = T.min(tile, total * dim - start)
                    T.copy(out[:count], Y[start : start + count])

    return tilelang.compile(main, target="ascend", out_idx=[6])


@functools.lru_cache(maxsize=64)
def _prefill_simt(dim, width, dtype, bias, initial, silu):
    """Scalar fallback for channel counts that are only 16-byte aligned."""
    total, batch = T.dynamic("total"), T.dynamic("batch")
    # Reuse each input halo and weight tile in UB instead of issuing scalar GM
    # reads for every tap of every output. Thirty-two tokens amortize DMA and VF setup.
    tokens, channels = 32, 256
    channel_tiles = (dim + channels - 1) // channels
    # One block per vector core. At 64 equal blocks a 56-core device runs them as a
    # 56+8 second wave, doubling the wall time of every prefill case; 56 blocks keep a
    # single wave. Bit-exact: the grid only decides which block owns which output tile.
    blocks = 56

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        W: T.Tensor((dim, width), dtype),
        State: T.Tensor((batch, dim, width - 1), dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        Bias: T.Tensor((dim,), dtype),
        Initial: T.Tensor((batch,), "bool"),
        Y: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            data = T.alloc_shared((tokens + width - 1, channels), dtype)
            weights = T.alloc_shared((channels, width), dtype)
            out = T.alloc_shared((tokens, channels), dtype)
            metadata = T.alloc_shared((tokens, 3), "int32")
            bias_values = T.alloc_shared((channels,), dtype)
            for step in T.serial(T.ceildiv(T.ceildiv(total, tokens) * channel_tiles, blocks)):
                work = step * blocks + bx
                if work < T.ceildiv(total, tokens) * channel_tiles:
                    first = work // channel_tiles * tokens
                    channel = work % channel_tiles * channels
                    input_first = T.max(0, first - width + 1)
                    input_count = T.min(total, first + tokens) - input_first
                    channel_count = T.min(channels, dim - channel)
                    # Every channel of a token shares its sequence boundary.
                    with T.SimtVF(threads=32):
                        for i in T.Parallel(tokens):
                            # Initialize every lane, including the unused tail, so shared
                            # metadata synchronization never sits in a divergent branch.
                            t = T.min(first + i, total - 1)
                            sequence = T.alloc_local((1,), "int32")
                            lo = T.alloc_local((1,), "int32")
                            hi = T.alloc_local((1,), "int32")
                            mid = T.alloc_local((1,), "int32")
                            sequence[0] = 0
                            if batch <= 16:
                                for s in T.serial(batch):
                                    if t >= Offsets[s] and t < Offsets[s + 1]:
                                        sequence[0] = s
                            else:
                                lo[0] = 0
                                hi[0] = batch - 1
                                for _step in T.serial(12):
                                    if lo[0] < hi[0]:
                                        mid[0] = (lo[0] + hi[0]) // 2
                                        if Offsets[mid[0] + 1] > t:
                                            hi[0] = mid[0]
                                        else:
                                            lo[0] = mid[0] + 1
                                sequence[0] = lo[0]
                            metadata[i, 0] = sequence[0]
                            metadata[i, 1] = Offsets[sequence[0]]
                            metadata[i, 2] = T.cast(Initial[sequence[0]], "int32") if initial else 0
                    if bias:
                        T.copy(Bias[channel : channel + channel_count], bias_values[:channel_count])
                    T.copy(
                        X[
                            input_first : input_first + input_count,
                            channel : channel + channel_count,
                        ],
                        data[:input_count, :channel_count],
                    )
                    T.copy(W[channel : channel + channel_count, :], weights[:channel_count, :])
                    with T.SimtVF(threads=256):
                        for i, j in T.Parallel(tokens, channels, coalesced_width=T.int32(1)):
                            t, d = first + i, channel + j
                            if t < total and d < dim:
                                sequence = metadata[i, 0]
                                begin = metadata[i, 1]
                                acc = T.alloc_local((1,), "float32")
                                acc[0] = 0
                                for k in T.unroll(width):
                                    pos = t - width + 1 + k
                                    value = T.alloc_local((1,), "float32")
                                    value[0] = 0
                                    if pos >= begin:
                                        value[0] = T.cast(data[pos - input_first, j], "float32")
                                    elif initial and metadata[i, 2] != 0:
                                        value[0] = T.cast(
                                            State[sequence, d, width - 1 + pos - begin],
                                            "float32",
                                        )
                                    acc[0] = acc[0] + value[0] * T.cast(weights[j, k], "float32")
                                if bias:
                                    acc[0] = acc[0] + T.cast(bias_values[j], "float32")
                                if silu:
                                    acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                out[i, j] = T.cast(acc[0], dtype)
                    count = T.min(tokens, total - first)
                    T.copy(
                        out[:count, :channel_count],
                        Y[first : first + count, channel : channel + channel_count],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[6])


@functools.lru_cache(maxsize=64)
def _prefill_simd(dim, width, dtype, bias, initial, silu):
    """Full-width SIMD convolution over 256-channel slices.

    A work item owns one token tile of ``tokens`` rows and one aligned 256-channel
    slice. The four taps, the bias and SiLU stay in float32 vector registers. Only
    the first ``W - 1`` tokens of each sequence touch ``conv_state``; those rows are
    left to :func:`_finish_state`, so the interior path has no per-tap branch.
    """
    total, batch = T.dynamic("total"), T.dynamic("batch")
    tokens, channels = 128, 256
    channel_tiles = dim // channels
    blocks = 56
    assert dim % channels == 0
    # One float32 vector register covers 64 lanes; a 128-lane bf16/fp16 vector
    # widens into the even and odd lane groups of two registers.
    regs = channels // 64

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        W: T.Tensor((dim, width), dtype),
        State: T.Tensor((batch, dim, width - 1), dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        Bias: T.Tensor((dim,), dtype),
        Initial: T.Tensor((batch,), "bool"),
        Y: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            data = T.alloc_shared((tokens + width - 1, channels), dtype)
            out = T.alloc_shared((tokens, channels), dtype)
            weights = T.alloc_shared((width, channels), "float32")
            bias_values = T.alloc_shared((channels,), "float32")
            begins = T.alloc_shared((tokens,), "int32")
            token_tiles = T.ceildiv(total, tokens)
            work_items = token_tiles * channel_tiles
            # Contiguous ownership keeps successive items in one channel slice, so
            # the resident weights change at most a couple of times a core.
            per_core = T.ceildiv(work_items, blocks)
            for step in T.serial(per_core):
                work = bx * per_core + step
                if work < work_items:
                    channel_tile = work // token_tiles
                    token_tile = work % token_tiles
                    first = token_tile * tokens
                    channel = channel_tile * channels
                    input_first = T.max(0, first - width + 1)
                    input_count = T.min(total, first + tokens) - input_first
                    # Only the sequence begin of each token is needed here; the
                    # boundary rows themselves are written by _finish_state.
                    with T.SimtVF(threads=tokens):
                        for i in T.Parallel(tokens):
                            t = T.min(first + i, total - 1)
                            sequence = T.alloc_local((1,), "int32")
                            lo = T.alloc_local((1,), "int32")
                            hi = T.alloc_local((1,), "int32")
                            mid = T.alloc_local((1,), "int32")
                            sequence[0] = 0
                            if batch <= 16:
                                for s in T.serial(batch):
                                    if t >= Offsets[s] and t < Offsets[s + 1]:
                                        sequence[0] = s
                            else:
                                lo[0] = 0
                                hi[0] = batch - 1
                                for _step in T.serial(12):
                                    if lo[0] < hi[0]:
                                        mid[0] = (lo[0] + hi[0]) // 2
                                        if Offsets[mid[0] + 1] > t:
                                            hi[0] = mid[0]
                                        else:
                                            lo[0] = mid[0] + 1
                                sequence[0] = lo[0]
                            begins[i] = Offsets[sequence[0]]
                    # Widen the resident filter once per work item. Widening
                    # deinterleaves even and odd lanes, so both the filter and the
                    # bias are stored in that order to line up with the registers.
                    with T.SimtVF(threads=channels):
                        for j in T.Parallel(channels):
                            slot = (j // 128) * 128 + (j % 64) * 2 + (j // 64) % 2
                            if bias:
                                bias_values[j] = T.cast(Bias[channel + slot], "float32")
                            for k in T.unroll(width):
                                weights[k, j] = T.cast(W[channel + slot, k], "float32")
                    T.copy(
                        X[
                            input_first : input_first + input_count,
                            channel : channel + channels,
                        ],
                        data[:input_count, :channels],
                    )
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        narrow = T.simd.pset(16)
                        one = T.float32(1.0)
                        # Keep the four taps and the bias in registers for the whole
                        # token tile: the UB tile is one flat pointer, so a load left
                        # inside the token loop would be reissued for every row.
                        wregs = T.simd.alloc_local(width * regs, "float32")
                        bregs = T.simd.alloc_local(regs, "float32")
                        for k in T.unroll(width):
                            for q in T.unroll(regs):
                                wregs[k * regs + q] = T.simd.vld(weights[k, q * 64])
                        if bias:
                            for q in T.unroll(regs):
                                bregs[q] = T.simd.vld(bias_values[q * 64])
                        # Local row of the first tap: tiles past the halo start at
                        # first - (W - 1); the first tile is clamped at zero.
                        halo = T.min(first, width - 1) - (width - 1)
                        for i in T.serial(tokens):
                            t = first + i
                            if t < total and t - begins[i] >= width - 1:
                                acc = T.simd.alloc_local(regs, "float32")
                                for q in T.unroll(regs):
                                    acc[q] = bregs[q] if bias else T.simd.vdup(
                                        T.float32(0), "float32"
                                    )
                                for k in T.unroll(width):
                                    row = i + k + halo
                                    for q in T.unroll(regs // 2):
                                        packed = T.simd.vld(data[row, q * 128])
                                        even = T.simd.vcvt(packed, "float32", part=0)
                                        odd = T.simd.vcvt(packed, "float32", part=1)
                                        T.simd.vmula(
                                            acc[q * 2], even, wregs[k * regs + q * 2], full
                                        )
                                        T.simd.vmula(
                                            acc[q * 2 + 1],
                                            odd,
                                            wregs[k * regs + q * 2 + 1],
                                            full,
                                        )
                                if silu:
                                    for q in T.unroll(regs):
                                        den = T.simd.vadds(
                                            T.simd.vexp(T.simd.vneg(acc[q]), full), one, full
                                        )
                                        acc[q] = T.simd.vdiv(
                                            acc[q], den, full, precision="ftz_true"
                                        )
                                # Narrow once and interleave the even/odd register
                                # pairs back into contiguous channel order.
                                for h in T.unroll(regs // 2):
                                    lo = T.simd.vcvt(
                                        acc[h * 2], dtype, narrow, sat=False, part=0
                                    )
                                    hi = T.simd.vcvt(
                                        acc[h * 2 + 1], dtype, narrow, sat=False, part=1
                                    )
                                    merged = T.simd.vor(
                                        T.reinterpret(lo, "uint16x128"),
                                        T.reinterpret(hi, "uint16x128"),
                                        narrow,
                                    )
                                    T.simd.vsts(
                                        out[i, h * 128],
                                        T.reinterpret(merged, dtype + "x128"),
                                        narrow,
                                    )
                    count = T.min(tokens, total - first)
                    T.copy(
                        out[:count, :channels],
                        Y[first : first + count, channel : channel + channels],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[6])


@functools.lru_cache(maxsize=64)
def _prefill_simd_double(dim, width, dtype, bias, initial, silu):
    total, batch = T.dynamic("total"), T.dynamic("batch")
    tokens = 128
    channels = 256
    channel_tiles = dim // channels
    blocks = 56
    assert dim % channels == 0
    regs = channels // 64

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        W: T.Tensor((dim, width), dtype),
        State: T.Tensor((batch, dim, width - 1), dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        Bias: T.Tensor((dim,), dtype),
        Initial: T.Tensor((batch,), "bool"),
        Y: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            data0 = T.alloc_shared((tokens + width - 1, channels), dtype)
            data1 = T.alloc_shared((tokens + width - 1, channels), dtype)
            weights = T.alloc_shared((width, channels), "float32")
            bias_values = T.alloc_shared((channels,), "float32")
            begins0 = T.alloc_shared((tokens,), "int32")
            begins1 = T.alloc_shared((tokens,), "int32")
            token_tiles = T.ceildiv(total, tokens)
            pairs_per_channel = token_tiles // 2
            pairs_total = channel_tiles * pairs_per_channel
            per_core_pairs = T.ceildiv(pairs_total, blocks)
            n_pairs = T.max(0, T.min(per_core_pairs, pairs_total - bx * per_core_pairs))
            for p in T.serial(n_pairs):
                pair_index = bx * per_core_pairs + p
                channel_tile = pair_index // pairs_per_channel
                pair_in_channel = pair_index % pairs_per_channel
                first0 = pair_in_channel * 2 * tokens
                first1 = first0 + tokens
                channel = channel_tile * channels
                count0 = T.min(tokens, total - first0)
                count1 = T.min(tokens, total - first1)
                for b, f in [(begins0, first0), (begins1, first1)]:
                    with T.SimtVF(threads=tokens):
                        for i in T.Parallel(tokens):
                            t = T.min(f + i, total - 1)
                            sequence = T.alloc_local((1,), "int32")
                            lo = T.alloc_local((1,), "int32")
                            hi = T.alloc_local((1,), "int32")
                            mid = T.alloc_local((1,), "int32")
                            sequence[0] = 0
                            if batch <= 16:
                                for s in T.serial(batch):
                                    if t >= Offsets[s] and t < Offsets[s + 1]:
                                        sequence[0] = s
                            else:
                                lo[0] = 0
                                hi[0] = batch - 1
                                for _step in T.serial(12):
                                    if lo[0] < hi[0]:
                                        mid[0] = (lo[0] + hi[0]) // 2
                                        if Offsets[mid[0] + 1] > t:
                                            hi[0] = mid[0]
                                        else:
                                            lo[0] = mid[0] + 1
                                sequence[0] = lo[0]
                            b[i] = Offsets[sequence[0]]
                with T.SimtVF(threads=channels):
                    for j in T.Parallel(channels):
                        slot = (j // 128) * 128 + (j % 64) * 2 + (j // 64) % 2
                        if bias:
                            bias_values[j] = T.cast(Bias[channel + slot], "float32")
                        for k in T.unroll(width):
                            weights[k, j] = T.cast(W[channel + slot, k], "float32")
                for d, f, c in [(data0, first0, count0), (data1, first1, count1)]:
                    if f == 0:
                        T.fill(d[: width - 1, :], T.cast(0, dtype))
                        T.copy(
                            X[0:c, channel : channel + channels],
                            d[width - 1 : width - 1 + c, :channels],
                        )
                    else:
                        input_first = f - (width - 1)
                        input_count = T.min(total, f + tokens) - input_first
                        T.copy(
                            X[input_first : input_first + input_count, channel : channel + channels],
                            d[:input_count, :channels],
                        )
                for d, b, f, c in [
                    (data0, begins0, first0, count0),
                    (data1, begins1, first1, count1),
                ]:
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        narrow = T.simd.pset(16)
                        one = T.float32(1.0)
                        wregs = T.simd.alloc_local(width * regs, "float32")
                        bregs = T.simd.alloc_local(regs, "float32")
                        for k in T.unroll(width):
                            for q in T.unroll(regs):
                                wregs[k * regs + q] = T.simd.vld(weights[k, q * 64])
                        if bias:
                            for q in T.unroll(regs):
                                bregs[q] = T.simd.vld(bias_values[q * 64])
                        for i in T.serial(tokens):
                            t = f + i
                            if t < total and t - b[i] >= width - 1:
                                acc = T.simd.alloc_local(regs, "float32")
                                for q in T.unroll(regs):
                                    acc[q] = bregs[q] if bias else T.simd.vdup(
                                        T.float32(0), "float32"
                                    )
                                for k in T.unroll(width):
                                    row = i + k
                                    for q in T.unroll(regs // 2):
                                        packed = T.simd.vld(d[row, q * 128])
                                        even = T.simd.vcvt(packed, "float32", part=0)
                                        odd = T.simd.vcvt(packed, "float32", part=1)
                                        T.simd.vmula(
                                            acc[q * 2], even, wregs[k * regs + q * 2], full
                                        )
                                        T.simd.vmula(
                                            acc[q * 2 + 1],
                                            odd,
                                            wregs[k * regs + q * 2 + 1],
                                            full,
                                        )
                                if silu:
                                    for q in T.unroll(regs):
                                        den = T.simd.vadds(
                                            T.simd.vexp(T.simd.vneg(acc[q]), full), one, full
                                        )
                                        acc[q] = T.simd.vdiv(
                                            acc[q], den, full, precision="ftz_true"
                                        )
                                for h in T.unroll(regs // 2):
                                    lo = T.simd.vcvt(
                                        acc[h * 2], dtype, narrow, sat=False, part=0
                                    )
                                    hi = T.simd.vcvt(
                                        acc[h * 2 + 1], dtype, narrow, sat=False, part=1
                                    )
                                    merged = T.simd.vor(
                                        T.reinterpret(lo, "uint16x128"),
                                        T.reinterpret(hi, "uint16x128"),
                                        narrow,
                                    )
                                    T.simd.vsts(
                                        d[i, h * 128],
                                        T.reinterpret(merged, dtype + "x128"),
                                        narrow,
                                    )
                    T.copy(
                        d[:c, :channels],
                        Y[f : f + c, channel : channel + channels],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[6])


@functools.lru_cache(maxsize=64)
def _prefill_simd_tail(dim, width, dtype, bias, initial, silu):
    """Full-width SIMD convolution over 256-channel slices, with a tail slice.

    A work item owns one token tile of ``tokens`` rows and one 256-channel slice;
    the last slice may be narrower when ``dim % 256 != 0``. The four taps, the bias and SiLU stay in float32 vector registers. Only
    the first ``W - 1`` tokens of each sequence touch ``conv_state``; those rows are
    left to :func:`_finish_state`, so the interior path has no per-tap branch.
    """
    total, batch = T.dynamic("total"), T.dynamic("batch")
    tokens, channels = 128, 256
    channel_tiles = (dim + channels - 1) // channels
    c0_tail = (channel_tiles - 1) * channels
    c_valid_tail = dim - c0_tail
    blocks = 56
    assert dim % 16 == 0
    # One float32 vector register covers 64 lanes; a 128-lane bf16/fp16 vector
    # widens into the even and odd lane groups of two registers.
    regs = channels // 64

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        W: T.Tensor((dim, width), dtype),
        State: T.Tensor((batch, dim, width - 1), dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        Bias: T.Tensor((dim,), dtype),
        Initial: T.Tensor((batch,), "bool"),
        Y: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            data = T.alloc_shared((tokens + width - 1, channels), dtype)
            out = T.alloc_shared((tokens, channels), dtype)
            weights = T.alloc_shared((width, channels), "float32")
            bias_values = T.alloc_shared((channels,), "float32")
            begins = T.alloc_shared((tokens,), "int32")
            token_tiles = T.ceildiv(total, tokens)
            work_items = token_tiles * channel_tiles
            # Contiguous ownership keeps successive items in one channel slice, so
            # the resident weights change at most a couple of times a core.
            per_core = T.ceildiv(work_items, blocks)
            for step in T.serial(per_core):
                work = bx * per_core + step
                if work < work_items:
                    channel_tile = work // token_tiles
                    token_tile = work % token_tiles
                    first = token_tile * tokens
                    channel = channel_tile * channels
                    input_first = T.max(0, first - width + 1)
                    input_count = T.min(total, first + tokens) - input_first
                    # Only the sequence begin of each token is needed here; the
                    # boundary rows themselves are written by _finish_state.
                    with T.SimtVF(threads=tokens):
                        for i in T.Parallel(tokens):
                            t = T.min(first + i, total - 1)
                            sequence = T.alloc_local((1,), "int32")
                            lo = T.alloc_local((1,), "int32")
                            hi = T.alloc_local((1,), "int32")
                            mid = T.alloc_local((1,), "int32")
                            sequence[0] = 0
                            if batch <= 16:
                                for s in T.serial(batch):
                                    if t >= Offsets[s] and t < Offsets[s + 1]:
                                        sequence[0] = s
                            else:
                                lo[0] = 0
                                hi[0] = batch - 1
                                for _step in T.serial(12):
                                    if lo[0] < hi[0]:
                                        mid[0] = (lo[0] + hi[0]) // 2
                                        if Offsets[mid[0] + 1] > t:
                                            hi[0] = mid[0]
                                        else:
                                            lo[0] = mid[0] + 1
                                sequence[0] = lo[0]
                            begins[i] = Offsets[sequence[0]]
                    # Widen the resident filter once per work item. Widening
                    # deinterleaves even and odd lanes, so both the filter and the
                    # bias are stored in that order to line up with the registers.
                    if channel_tile == channel_tiles - 1:
                        with T.SimtVF(threads=channels):
                            for j in T.Parallel(channels):
                                slot = (j // 128) * 128 + (j % 64) * 2 + (j // 64) % 2
                                if slot < c_valid_tail:
                                    if bias:
                                        bias_values[j] = T.cast(
                                            Bias[c0_tail + slot], "float32"
                                        )
                                    for k in T.unroll(width):
                                        weights[k, j] = T.cast(
                                            W[c0_tail + slot, k], "float32"
                                        )
                                else:
                                    if bias:
                                        bias_values[j] = T.float32(0)
                                    for k in T.unroll(width):
                                        weights[k, j] = T.float32(0)
                    else:
                        with T.SimtVF(threads=channels):
                            for j in T.Parallel(channels):
                                slot = (j // 128) * 128 + (j % 64) * 2 + (j // 64) % 2
                                if bias:
                                    bias_values[j] = T.cast(
                                        Bias[channel + slot], "float32"
                                    )
                                for k in T.unroll(width):
                                    weights[k, j] = T.cast(
                                        W[channel + slot, k], "float32"
                                    )
                    if channel_tile == channel_tiles - 1:
                        T.copy(
                            X[
                                input_first : input_first + input_count,
                                c0_tail : c0_tail + c_valid_tail,
                            ],
                            data[:input_count, :c_valid_tail],
                        )
                    else:
                        T.copy(
                            X[
                                input_first : input_first + input_count,
                                channel : channel + channels,
                            ],
                            data[:input_count, :channels],
                        )
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        narrow = T.simd.pset(16)
                        one = T.float32(1.0)
                        # Keep the four taps and the bias in registers for the whole
                        # token tile: the UB tile is one flat pointer, so a load left
                        # inside the token loop would be reissued for every row.
                        wregs = T.simd.alloc_local(width * regs, "float32")
                        bregs = T.simd.alloc_local(regs, "float32")
                        for k in T.unroll(width):
                            for q in T.unroll(regs):
                                wregs[k * regs + q] = T.simd.vld(weights[k, q * 64])
                        if bias:
                            for q in T.unroll(regs):
                                bregs[q] = T.simd.vld(bias_values[q * 64])
                        # Local row of the first tap: tiles past the halo start at
                        # first - (W - 1); the first tile is clamped at zero.
                        halo = T.min(first, width - 1) - (width - 1)
                        for i in T.serial(tokens):
                            t = first + i
                            if t < total and t - begins[i] >= width - 1:
                                acc = T.simd.alloc_local(regs, "float32")
                                for q in T.unroll(regs):
                                    acc[q] = bregs[q] if bias else T.simd.vdup(
                                        T.float32(0), "float32"
                                    )
                                for k in T.unroll(width):
                                    row = i + k + halo
                                    for q in T.unroll(regs // 2):
                                        packed = T.simd.vld(data[row, q * 128])
                                        even = T.simd.vcvt(packed, "float32", part=0)
                                        odd = T.simd.vcvt(packed, "float32", part=1)
                                        T.simd.vmula(
                                            acc[q * 2], even, wregs[k * regs + q * 2], full
                                        )
                                        T.simd.vmula(
                                            acc[q * 2 + 1],
                                            odd,
                                            wregs[k * regs + q * 2 + 1],
                                            full,
                                        )
                                if silu:
                                    for q in T.unroll(regs):
                                        den = T.simd.vadds(
                                            T.simd.vexp(T.simd.vneg(acc[q]), full), one, full
                                        )
                                        acc[q] = T.simd.vdiv(
                                            acc[q], den, full, precision="ftz_true"
                                        )
                                # Narrow once and interleave the even/odd register
                                # pairs back into contiguous channel order.
                                for h in T.unroll(regs // 2):
                                    lo = T.simd.vcvt(
                                        acc[h * 2], dtype, narrow, sat=False, part=0
                                    )
                                    hi = T.simd.vcvt(
                                        acc[h * 2 + 1], dtype, narrow, sat=False, part=1
                                    )
                                    merged = T.simd.vor(
                                        T.reinterpret(lo, "uint16x128"),
                                        T.reinterpret(hi, "uint16x128"),
                                        narrow,
                                    )
                                    T.simd.vsts(
                                        out[i, h * 128],
                                        T.reinterpret(merged, dtype + "x128"),
                                        narrow,
                                    )
                    count = T.min(tokens, total - first)
                    if channel_tile == channel_tiles - 1:
                        T.copy(
                            out[:count, :c_valid_tail],
                            Y[
                                first : first + count,
                                c0_tail : c0_tail + c_valid_tail,
                            ],
                        )
                    else:
                        T.copy(
                            out[:count, :channels],
                            Y[first : first + count, channel : channel + channels],
                        )

    return tilelang.compile(main, target="ascend", out_idx=[6])


@functools.lru_cache(maxsize=64)
def _prefill_simd_tail_double(dim, width, dtype, bias, initial, silu):
    total, batch = T.dynamic("total"), T.dynamic("batch")
    tokens = 128
    channels = 256
    channel_tiles = (dim + channels - 1) // channels
    c0_tail = (channel_tiles - 1) * channels
    c_valid_tail = dim - c0_tail
    blocks = 56
    assert dim % 16 == 0
    regs = channels // 64

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        W: T.Tensor((dim, width), dtype),
        State: T.Tensor((batch, dim, width - 1), dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        Bias: T.Tensor((dim,), dtype),
        Initial: T.Tensor((batch,), "bool"),
        Y: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            data0 = T.alloc_shared((tokens + width - 1, channels), dtype)
            data1 = T.alloc_shared((tokens + width - 1, channels), dtype)
            weights = T.alloc_shared((width, channels), "float32")
            bias_values = T.alloc_shared((channels,), "float32")
            begins0 = T.alloc_shared((tokens,), "int32")
            begins1 = T.alloc_shared((tokens,), "int32")
            token_tiles = T.ceildiv(total, tokens)
            pairs_per_channel = token_tiles // 2
            pairs_total = channel_tiles * pairs_per_channel
            per_core_pairs = T.ceildiv(pairs_total, blocks)
            n_pairs = T.max(0, T.min(per_core_pairs, pairs_total - bx * per_core_pairs))
            for p in T.serial(n_pairs):
                pair_index = bx * per_core_pairs + p
                channel_tile = pair_index // pairs_per_channel
                pair_in_channel = pair_index % pairs_per_channel
                first0 = pair_in_channel * 2 * tokens
                first1 = first0 + tokens
                channel = channel_tile * channels
                count0 = T.min(tokens, total - first0)
                count1 = T.min(tokens, total - first1)
                for b, f in [(begins0, first0), (begins1, first1)]:
                    with T.SimtVF(threads=tokens):
                        for i in T.Parallel(tokens):
                            t = T.min(f + i, total - 1)
                            sequence = T.alloc_local((1,), "int32")
                            lo = T.alloc_local((1,), "int32")
                            hi = T.alloc_local((1,), "int32")
                            mid = T.alloc_local((1,), "int32")
                            sequence[0] = 0
                            if batch <= 16:
                                for s in T.serial(batch):
                                    if t >= Offsets[s] and t < Offsets[s + 1]:
                                        sequence[0] = s
                            else:
                                lo[0] = 0
                                hi[0] = batch - 1
                                for _step in T.serial(12):
                                    if lo[0] < hi[0]:
                                        mid[0] = (lo[0] + hi[0]) // 2
                                        if Offsets[mid[0] + 1] > t:
                                            hi[0] = mid[0]
                                        else:
                                            lo[0] = mid[0] + 1
                                sequence[0] = lo[0]
                            b[i] = Offsets[sequence[0]]
                if channel_tile == channel_tiles - 1:
                    with T.SimtVF(threads=channels):
                        for j in T.Parallel(channels):
                            slot = (j // 128) * 128 + (j % 64) * 2 + (j // 64) % 2
                            if slot < c_valid_tail:
                                if bias:
                                    bias_values[j] = T.cast(Bias[c0_tail + slot], "float32")
                                for k in T.unroll(width):
                                    weights[k, j] = T.cast(W[c0_tail + slot, k], "float32")
                            else:
                                if bias:
                                    bias_values[j] = T.float32(0)
                                for k in T.unroll(width):
                                    weights[k, j] = T.float32(0)
                else:
                    with T.SimtVF(threads=channels):
                        for j in T.Parallel(channels):
                            slot = (j // 128) * 128 + (j % 64) * 2 + (j // 64) % 2
                            if bias:
                                bias_values[j] = T.cast(Bias[channel + slot], "float32")
                            for k in T.unroll(width):
                                weights[k, j] = T.cast(W[channel + slot, k], "float32")
                for d, f, c in [(data0, first0, count0), (data1, first1, count1)]:
                    if channel_tile == channel_tiles - 1:
                        if f == 0:
                            T.fill(d[: width - 1, :c_valid_tail], T.cast(0, dtype))
                            T.copy(
                                X[0:c, c0_tail : c0_tail + c_valid_tail],
                                d[width - 1 : width - 1 + c, :c_valid_tail],
                            )
                        else:
                            input_first = f - (width - 1)
                            input_count = T.min(total, f + tokens) - input_first
                            T.copy(
                                X[input_first : input_first + input_count, c0_tail : c0_tail + c_valid_tail],
                                d[:input_count, :c_valid_tail],
                            )
                    else:
                        if f == 0:
                            T.fill(d[: width - 1, :], T.cast(0, dtype))
                            T.copy(
                                X[0:c, channel : channel + channels],
                                d[width - 1 : width - 1 + c, :channels],
                            )
                        else:
                            input_first = f - (width - 1)
                            input_count = T.min(total, f + tokens) - input_first
                            T.copy(
                                X[input_first : input_first + input_count, channel : channel + channels],
                                d[:input_count, :channels],
                            )
                for d, b, f, c in [
                    (data0, begins0, first0, count0),
                    (data1, begins1, first1, count1),
                ]:
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        narrow = T.simd.pset(16)
                        one = T.float32(1.0)
                        wregs = T.simd.alloc_local(width * regs, "float32")
                        bregs = T.simd.alloc_local(regs, "float32")
                        for k in T.unroll(width):
                            for q in T.unroll(regs):
                                wregs[k * regs + q] = T.simd.vld(weights[k, q * 64])
                        if bias:
                            for q in T.unroll(regs):
                                bregs[q] = T.simd.vld(bias_values[q * 64])
                        for i in T.serial(tokens):
                            t = f + i
                            if t < total and t - b[i] >= width - 1:
                                acc = T.simd.alloc_local(regs, "float32")
                                for q in T.unroll(regs):
                                    acc[q] = bregs[q] if bias else T.simd.vdup(
                                        T.float32(0), "float32"
                                    )
                                for k in T.unroll(width):
                                    row = i + k
                                    for q in T.unroll(regs // 2):
                                        packed = T.simd.vld(d[row, q * 128])
                                        even = T.simd.vcvt(packed, "float32", part=0)
                                        odd = T.simd.vcvt(packed, "float32", part=1)
                                        T.simd.vmula(
                                            acc[q * 2], even, wregs[k * regs + q * 2], full
                                        )
                                        T.simd.vmula(
                                            acc[q * 2 + 1],
                                            odd,
                                            wregs[k * regs + q * 2 + 1],
                                            full,
                                        )
                                if silu:
                                    for q in T.unroll(regs):
                                        den = T.simd.vadds(
                                            T.simd.vexp(T.simd.vneg(acc[q]), full), one, full
                                        )
                                        acc[q] = T.simd.vdiv(
                                            acc[q], den, full, precision="ftz_true"
                                        )
                                for h in T.unroll(regs // 2):
                                    lo = T.simd.vcvt(
                                        acc[h * 2], dtype, narrow, sat=False, part=0
                                    )
                                    hi = T.simd.vcvt(
                                        acc[h * 2 + 1], dtype, narrow, sat=False, part=1
                                    )
                                    merged = T.simd.vor(
                                        T.reinterpret(lo, "uint16x128"),
                                        T.reinterpret(hi, "uint16x128"),
                                        narrow,
                                    )
                                    T.simd.vsts(
                                        d[i, h * 128],
                                        T.reinterpret(merged, dtype + "x128"),
                                        narrow,
                                    )
                    if channel_tile == channel_tiles - 1:
                        T.copy(
                            d[:c, :c_valid_tail],
                            Y[f : f + c, c0_tail : c0_tail + c_valid_tail],
                        )
                    else:
                        T.copy(
                            d[:c, :channels],
                            Y[f : f + c, channel : channel + channels],
                        )

    return tilelang.compile(main, target="ascend", out_idx=[6])


@functools.lru_cache(maxsize=64)
def _finish_state(dim, width, dtype, bias, initial, silu):
    total, batch = T.dynamic("total"), T.dynamic("batch")

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        W: T.Tensor((dim, width), dtype),
        State: T.Tensor((batch, dim, width - 1), dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        Bias: T.Tensor((dim,), dtype),
        Initial: T.Tensor((batch,), "bool"),
        Y: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(56) as bx, T.SimtVF(threads=256):
            for step in T.serial(T.ceildiv(batch * dim, 56 * 256)):
                for j in T.Parallel(256, coalesced_width=T.int32(1)):
                    i = (step * 56 + bx) * 256 + j
                    if i < batch * dim:
                        s, d = i // dim, i % dim
                        begin, end = Offsets[s], Offsets[s + 1]
                        if end > begin:
                            history = T.alloc_local((width - 1,), dtype)
                            for k in T.unroll(width - 1):
                                pos = end - width + 1 + k
                                value = T.alloc_local((1,), dtype)
                                value[0] = T.cast(0, dtype)
                                if pos >= begin:
                                    value[0] = X[pos, d]
                                elif initial and Initial[s]:
                                    value[0] = State[s, d, width - 1 + pos - begin]
                                history[k] = value[0]
                            # The SIMD path skips the first W - 1 tokens of every
                            # sequence; produce them here with the state halo.
                            for b in T.unroll(width - 1):
                                t = begin + b
                                if t < end:
                                    acc = T.alloc_local((1,), "float32")
                                    acc[0] = 0
                                    for k in T.unroll(width):
                                        pos = t - width + 1 + k
                                        value = T.alloc_local((1,), dtype)
                                        value[0] = T.cast(0, dtype)
                                        if pos >= begin:
                                            value[0] = X[pos, d]
                                        elif initial and Initial[s]:
                                            value[0] = State[s, d, width - 1 + pos - begin]
                                        acc[0] = acc[0] + T.cast(value[0], "float32") * T.cast(
                                            W[d, k], "float32"
                                        )
                                    if bias:
                                        acc[0] = acc[0] + T.cast(Bias[d], "float32")
                                    if silu:
                                        acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                    Y[t, d] = T.cast(acc[0], dtype)
                            for k in T.unroll(width - 1):
                                State[s, d, k] = history[k]

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=64)
def _update(dim, width, dtype, bias, silu):
    batch = T.dynamic("batch")

    @T.prim_func
    def main(
        X: T.Tensor((batch, dim), dtype),
        W: T.Tensor((dim, width), dtype),
        State: T.Tensor((batch, dim, width - 1), dtype),
        Bias: T.Tensor((dim,), dtype),
        Y: T.Tensor((batch, dim), dtype),
    ):
        with T.Kernel(64) as bx, T.SimtVF(threads=256):
            for step in T.serial(T.ceildiv(batch * dim, 64 * 256)):
                for j in T.Parallel(256, coalesced_width=T.int32(1)):
                    i = (step * 64 + bx) * 256 + j
                    if i < batch * dim:
                        b, d = i // dim, i % dim
                        history = T.alloc_local((width,), dtype)
                        acc = T.alloc_local((1,), "float32")
                        acc[0] = 0
                        for k in T.unroll(width - 1):
                            history[k] = State[b, d, k]
                        history[width - 1] = X[b, d]
                        for k in T.unroll(width):
                            acc[0] = acc[0] + T.cast(history[k], "float32") * T.cast(
                                W[d, k], "float32"
                            )
                        if bias:
                            acc[0] = acc[0] + T.cast(Bias[d], "float32")
                        if silu:
                            acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                        Y[b, d] = T.cast(acc[0], dtype)
                        for k in T.unroll(width - 1):
                            State[b, d, k] = history[k + 1]

    return tilelang.compile(main, target="ascend", out_idx=[4])




_CV_PRELUDE = r'''
static __aicore__ inline void tl_l1_to_l0a_bf16(__ca__ bfloat16_t* dst, __cbuf__ bfloat16_t* src, int row_off, int co_base, int mstep, int kstep, int src_stride) {
  asc_copy_l12l0a(dst, src + row_off * 16 + co_base * src_stride * 256, 0, 0, mstep, kstep, src_stride, mstep);
}
static __aicore__ inline void tl_l1_to_l0a_fp16(__ca__ half* dst, __cbuf__ half* src, int row_off, int co_base, int mstep, int kstep, int src_stride) {
  asc_copy_l12l0a(dst, src + row_off * 16 + co_base * src_stride * 256, 0, 0, mstep, kstep, src_stride, mstep);
}

static __aicore__ inline void tl_sync_all_full() {
  if ASC_IS_AIC {
    wait_intra_block(PIPE_S, 12);
    wait_intra_block(PIPE_S, 28);
    ffts_cross_core_sync(PIPE_FIX, (0x1u | (0x0u << 4) | (11u << 8)));
    wait_flag_dev(PIPE_S, 11);
    set_intra_block(PIPE_S, 13);
    set_intra_block(PIPE_S, 29);
  } else {
    set_intra_block(PIPE_MTE3, 12);
    wait_intra_block(PIPE_S, 13);
  }
}
'''


@functools.lru_cache(maxsize=32)
def _prefill_cv_cube(dim, dtype, has_bias, silu, blocks=28, l2_x=4, slots=3, initial=False, has_tail_t=False, has_tail_c=False):
    """Diagonal-weight Cube prefill for W == 4 (D % 256 == 0 or TP tail D % 32 == 0).

    Production boundaries:
    1. The diagonal construction relies on zeros in the 32-channel groups. It
       assumes finite inputs: with Inf/NaN in X, zero-multiplied lanes can
       produce NaN and propagate across the 32-channel group.
    2. The host wrapper isolates the WS workspace and cached Wd2 diagonal
       weights per NPU stream (bounded per-instance stream cache), so multiple
       streams may invoke the same kernel instance concurrently; the compiled
       kernel itself is read-only shared state.
    3. has_tail_t computes the total % 256 tail rows on AIV after the aligned
       main loop (zero new UB); has_tail_c handles a sub-256 last channel tile
       at D % 32 == 0 by computing c_pad64 64-lane vectors and truncating every
       GM store and State slice to c_rem columns. Both compile to inert code
       when disabled, keeping the aligned manifest binary unchanged.
    """
    M, Ng = 256, 32
    G = 256 // Ng
    H = 2
    Gh = G // H
    if has_tail_c:
        assert dim >= 256 and dim % 32 == 0 and dim % 256 != 0
    Ctot_full = dim // 256
    Ctot = (Ctot_full + 1) if has_tail_c else Ctot_full
    c_rem = (dim - Ctot_full * 256) if has_tail_c else 256
    c_pad64 = ((c_rem + 63) // 64) * 64 if has_tail_c else 256
    q_groups = c_pad64 // 64
    g_rem = (c_rem // Ng) if has_tail_c else 0
    gh0 = min(Gh, g_rem) if has_tail_c else Gh
    gh1 = max(0, g_rem - Gh) if has_tail_c else 0
    Gtot = dim // Ng
    SLOTS = slots
    src_stride = (SLOTS * M) // 16
    mstep = M // 16
    kstep = Ng // 16
    helper = "tl_l1_to_l0a_bf16" if dtype == "bfloat16" else "tl_l1_to_l0a_fp16"
    AIV_ROWS = M // 2
    CHUNK = 64
    ROUNDS = AIV_ROWS // CHUNK
    MTE1_MTE2_FLAGS = tuple(range(SLOTS))

    total = T.dynamic("total")
    batch = T.dynamic("batch")
    Tok = total // M
    total_tiles = Ctot * Tok
    use_chunk_state = (not has_tail_c) and (Ctot >= 32)
    chunk_tiles = min(14, max(1, (Ctot + 5) // 11)) if use_chunk_state else 1
    chunk_w = 256 * chunk_tiles
    flat_state = has_tail_c
    state_shape = (batch, dim * 3) if flat_state else (batch, dim, 3)
    late_state_shift = 0 if (((initial or has_tail_c) and not use_chunk_state)) else 1073741824

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        W: T.Tensor((dim, 4), dtype),
        Bias: T.Tensor((dim,), dtype),
        WS: T.Tensor((blocks, 2, M, 256), "float32"),
        Wd2: T.Tensor((4 * dim, Ng), dtype),
        Y: T.Tensor((total, dim), dtype),
        State: T.Tensor(state_shape, dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        HasInit: T.Tensor((batch,), "bool"),
    ):
        with T.MixedKernel(blocks, sids=2, prelude=_CV_PRELUDE) as (bx, sid):
            a1 = T.alloc_l1((SLOTS * M, 256), dtype)
            w1 = T.alloc_l1((G * 4 * Ng, Ng), dtype)
            a0 = T.alloc_l0a((2, M, Ng), dtype)
            w0 = T.alloc_l0b((2, Ng, Ng), dtype)
            c0 = T.alloc_l0c((2, Gh, M, Ng), "float32")
            in_ub = T.alloc_shared((2, CHUNK, 256), "float32")
            out_ub = T.alloc_shared((2, CHUNK, 256), dtype)
            bias_ub = T.alloc_shared((256,), "float32")
            bias_dt = T.alloc_shared((256,), dtype)
            s_x = T.alloc_shared((6, 256), dtype)
            s_w = T.alloc_shared((256, 4), dtype)
            s_st = T.alloc_shared((256, 3), dtype)
            s_y = T.alloc_shared((3, 256), dtype)
            s_f = T.alloc_shared((10, 256), "float32")
            tail_st = T.alloc_shared((256, 3), dtype)
            s_st_v = T.view(s_st, (6, 128), dtype)
            s_y_st = T.view(s_y, (256, 3), dtype)
            s_w256 = T.view(s_w, (4, 256), dtype)
            out_tail = T.view(out_ub, (128, 256), dtype)
            out_flat = T.view(out_ub, (32768,), dtype)
            s_st_flat = T.view(s_st, (768,), dtype)
            tail_st_flat = T.view(tail_st, (768,), dtype)
            s_y_flat = T.view(s_y, (768,), dtype)

            T.assume(total >= M)
            if not has_tail_t:
                T.assume(total % M == 0)
            base = total_tiles // blocks
            rem = total_tiles % blocks
            lo = bx * base + T.min(bx, rem)
            count = base + T.min(bx + 1, rem) - T.min(bx, rem)
            hi = lo + count

            with T.Cube():
                T.ascend_set_flag("M_MTE1", 0)
                T.ascend_set_flag("M_MTE1", 1)
                T.ascend_set_flag("MTE1_MTE2", 0)
                T.ascend_set_flag("MTE1_MTE2", 1)
                T.ascend_set_flag("MTE1_MTE2", 2)
                T.ascend_set_flag("MTE1_MTE2", 4)
                T.ascend_set_flag("FIX_M", 0)
                T.ascend_set_flag("FIX_M", 1)

                for c in T.serial(Ctot):
                    s0 = c * Tok
                    t_lo = T.max(lo, s0) - s0
                    t_hi = T.min(hi, s0 + Tok) - s0
                    if t_lo < t_hi:
                        T.ascend_wait_flag("MTE1_MTE2", 4)
                        # prefetch first token tile (256 aligned rows)
                        T.ascend_wait_flag("MTE1_MTE2", 0)
                        if has_tail_c:
                            if c == Ctot - 1:
                                T.copy(
                                    X[t_lo * M : t_lo * M + M, c * 256 : c * 256 + c_rem],
                                    a1[0:M, 0:c_rem], l2_cache_ctrl=l2_x,
                                )
                            else:
                                T.copy(
                                    X[t_lo * M : t_lo * M + M, c * 256 : (c + 1) * 256],
                                    a1[0:M, :], l2_cache_ctrl=l2_x,
                                )
                        else:
                            T.copy(
                                X[t_lo * M : t_lo * M + M, c * 256 : (c + 1) * 256],
                                a1[0:M, :], l2_cache_ctrl=l2_x,
                            )
                        T.ascend_set_flag("MTE2_MTE1", 0)
                        if has_tail_c:
                            if c == Ctot - 1:
                                T.copy(
                                    Wd2[c * 1024 : c * 1024 + g_rem * 128, 0:Ng],
                                    w1[0 : g_rem * 128, :],
                                    l2_cache_ctrl=0,
                                )
                            else:
                                T.copy(
                                    Wd2[c * 1024 : (c + 1) * 1024, 0:Ng],
                                    w1,
                                    l2_cache_ctrl=0,
                                )
                        else:
                            T.copy(
                                Wd2[c * 1024 : (c + 1) * 1024, 0:Ng],
                                w1,
                                l2_cache_ctrl=0,
                            )
                        T.ascend_set_flag("MTE2_MTE1", 3)
                        T.ascend_wait_flag("MTE2_MTE1", 3)
                        for tt in T.serial(t_lo, t_hi):
                            g = c * Tok + tt - lo
                            stage = g % 2
                            idx = tt - t_lo
                            slot = idx % SLOTS
                            nslot = (idx + 1) % SLOTS
                            row0 = T.if_then_else(idx % SLOTS == 0, T.int32(0), slot * M - 3)
                            if tt + 1 < t_hi:
                                T.ascend_wait_flag("MTE1_MTE2", nslot)
                                if has_tail_c:
                                    if c == Ctot - 1:
                                        T.copy(
                                            X[(tt + 1) * M : (tt + 1) * M + M,
                                              c * 256 : c * 256 + c_rem],
                                            a1[nslot * M : (nslot + 1) * M, 0:c_rem],
                                            l2_cache_ctrl=l2_x,
                                        )
                                    else:
                                        T.copy(
                                            X[(tt + 1) * M : (tt + 1) * M + M,
                                              c * 256 : (c + 1) * 256],
                                            a1[nslot * M : (nslot + 1) * M, :],
                                            l2_cache_ctrl=l2_x,
                                        )
                                else:
                                    T.copy(
                                        X[(tt + 1) * M : (tt + 1) * M + M,
                                          c * 256 : (c + 1) * 256],
                                        a1[nslot * M : (nslot + 1) * M, :],
                                        l2_cache_ctrl=l2_x,
                                    )
                                T.ascend_set_flag("MTE2_MTE1", nslot)
                            T.ascend_wait_flag("MTE2_MTE1", slot)
                            if has_tail_c:
                                if c == Ctot - 1:
                                    T.ascend_wait_flag("FIX_M", 0)
                                    for k in range(4):
                                        for gi in T.serial(gh0):
                                            gs = gi % 2
                                            T.ascend_wait_flag("M_MTE1", gs)
                                            T.call_extern(
                                                "void", helper,
                                                T.address_of(a0[gs, 0, 0]),
                                                T.address_of(a1[0, 0]),
                                                row0 + k, gi * kstep, mstep, kstep, src_stride,
                                            )
                                            T.copy(
                                                w1[((gi * 4 + k) * Ng) : ((gi * 4 + k + 1) * Ng), :],
                                                w0[gs, :, :],
                                            )
                                            T.ascend_set_flag("MTE1_M", gs)
                                            T.ascend_wait_flag("MTE1_M", gs)
                                            T.gemm(
                                                a0[gs, :, :], w0[gs, :, :], c0[0, gi, :, :],
                                                transpose_B=True, clear_accum=(k == 0),
                                            )
                                            T.ascend_set_flag("M_MTE1", gs)
                                    T.ascend_set_flag("M_FIX", 0)
                                    T.ascend_wait_flag("M_FIX", 0)
                                    if g >= 2:
                                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 2 + stage)
                                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 18 + stage)
                                    for gi in T.serial(gh0):
                                        T.copy(c0[0, gi, :, :], WS[bx, stage, :, gi * Ng : (gi + 1) * Ng])
                                    T.ascend_set_flag("FIX_M", 0)
                                    if g_rem > Gh:
                                        T.ascend_wait_flag("FIX_M", 1)
                                        for k in range(4):
                                            for gi in T.serial(gh1):
                                                gs = gi % 2
                                                gg = Gh + gi
                                                T.ascend_wait_flag("M_MTE1", gs)
                                                T.call_extern(
                                                    "void", helper,
                                                    T.address_of(a0[gs, 0, 0]),
                                                    T.address_of(a1[0, 0]),
                                                    row0 + k, gg * kstep, mstep, kstep, src_stride,
                                                )
                                                T.copy(
                                                    w1[((gg * 4 + k) * Ng) : ((gg * 4 + k + 1) * Ng), :],
                                                    w0[gs, :, :],
                                                )
                                                T.ascend_set_flag("MTE1_M", gs)
                                                T.ascend_wait_flag("MTE1_M", gs)
                                                T.gemm(
                                                    a0[gs, :, :], w0[gs, :, :], c0[1, gi, :, :],
                                                    transpose_B=True, clear_accum=(k == 0),
                                                )
                                                T.ascend_set_flag("M_MTE1", gs)
                                        T.ascend_set_flag("M_FIX", 1)
                                        T.ascend_wait_flag("M_FIX", 1)
                                        for gi in T.serial(gh1):
                                            gg = Gh + gi
                                            T.copy(c0[1, gi, :, :], WS[bx, stage, :, gg * Ng : (gg + 1) * Ng])
                                        T.ascend_set_flag("FIX_M", 1)
                                else:
                                    for h in range(H):
                                        T.ascend_wait_flag("FIX_M", h)
                                        for k in range(4):
                                            for gi in T.serial(Gh):
                                                gg = h * Gh + gi
                                                gs = ((h * 4 + k) * Gh + gi) % 2
                                                T.ascend_wait_flag("M_MTE1", gs)
                                                T.call_extern(
                                                    "void", helper,
                                                    T.address_of(a0[gs, 0, 0]),
                                                    T.address_of(a1[0, 0]),
                                                    row0 + k, gg * kstep, mstep, kstep, src_stride,
                                                )
                                                T.copy(
                                                    w1[((gg * 4 + k) * Ng) : ((gg * 4 + k + 1) * Ng), :],
                                                    w0[gs, :, :],
                                                )
                                                T.ascend_set_flag("MTE1_M", gs)
                                                T.ascend_wait_flag("MTE1_M", gs)
                                                T.gemm(
                                                    a0[gs, :, :], w0[gs, :, :], c0[h, gi, :, :],
                                                    transpose_B=True, clear_accum=(k == 0),
                                                )
                                                T.ascend_set_flag("M_MTE1", gs)
                                        T.ascend_set_flag("M_FIX", h)
                                        T.ascend_wait_flag("M_FIX", h)
                                        if h == 0:
                                            if g >= 2:
                                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 2 + stage)
                                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 18 + stage)
                                        for gi in T.serial(Gh):
                                            gg = h * Gh + gi
                                            T.copy(c0[h, gi, :, :], WS[bx, stage, :, gg * Ng : (gg + 1) * Ng])
                                        T.ascend_set_flag("FIX_M", h)
                            else:
                                for h in range(H):
                                    T.ascend_wait_flag("FIX_M", h)
                                    for k in range(4):
                                        for gi in T.serial(Gh):
                                            gg = h * Gh + gi
                                            gs = ((h * 4 + k) * Gh + gi) % 2
                                            T.ascend_wait_flag("M_MTE1", gs)
                                            T.call_extern(
                                                "void", helper,
                                                T.address_of(a0[gs, 0, 0]),
                                                T.address_of(a1[0, 0]),
                                                row0 + k, gg * kstep, mstep, kstep, src_stride,
                                            )
                                            T.copy(
                                                w1[((gg * 4 + k) * Ng) : ((gg * 4 + k + 1) * Ng), :],
                                                w0[gs, :, :],
                                            )
                                            T.ascend_set_flag("MTE1_M", gs)
                                            T.ascend_wait_flag("MTE1_M", gs)
                                            T.gemm(
                                                a0[gs, :, :], w0[gs, :, :], c0[h, gi, :, :],
                                                transpose_B=True, clear_accum=(k == 0),
                                            )
                                            T.ascend_set_flag("M_MTE1", gs)
                                    T.ascend_set_flag("M_FIX", h)
                                    T.ascend_wait_flag("M_FIX", h)
                                    if h == 0:
                                        if g >= 2:
                                            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 2 + stage)
                                            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 18 + stage)
                                    for gi in T.serial(Gh):
                                        gg = h * Gh + gi
                                        T.copy(c0[h, gi, :, :], WS[bx, stage, :, gg * Ng : (gg + 1) * Ng])
                                    T.ascend_set_flag("FIX_M", h)
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", stage)
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + stage)
                            T.ascend_set_flag("MTE1_MTE2", slot)
                        T.ascend_set_flag("MTE1_MTE2", 4)

                T.ascend_wait_flag("M_MTE1", 0)
                T.ascend_wait_flag("M_MTE1", 1)
                T.ascend_wait_flag("MTE1_MTE2", 0)
                T.ascend_wait_flag("MTE1_MTE2", 1)
                T.ascend_wait_flag("MTE1_MTE2", 2)
                T.ascend_wait_flag("MTE1_MTE2", 4)
                T.ascend_wait_flag("FIX_M", 0)
                T.ascend_wait_flag("FIX_M", 1)
                if count >= 1:
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 2 + ((count - 1) % 2))
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 18 + ((count - 1) % 2))
                if count >= 2:
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 2 + ((count - 2) % 2))
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 18 + ((count - 2) % 2))
                if initial:
                    T.call_extern("void", "tl_sync_all_full")

            with T.Vector():
                T.ascend_set_flag("MTE3_V", 0)
                T.ascend_set_flag("MTE3_V", 1)
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("V_MTE2", 1)
                T.ascend_set_flag("V_MTE2", 2)
                T.ascend_set_flag("MTE3_V", 2)
                T.ascend_set_flag("V_MTE2", 3)
                T.ascend_set_flag("MTE3_V", 3)
                off_loc = T.alloc_local((17,), "int32")
                cur_s = T.alloc_var("int32", init=0)
                next_cur = T.alloc_var("int32", init=0)
                if batch <= 16:
                    for si in T.serial(batch + 1):
                        off_loc[si] = Offsets[si]

                if (not initial) and (not has_tail_c) and (not use_chunk_state):
                    # ---- R8 early State update (initial=False): hide under AIC prologue ----
                    work_e = T.alloc_var("int32", init=0)
                    s_e = T.alloc_var("int32", init=0)
                    c_e = T.alloc_var("int32", init=0)
                    beg_e = T.alloc_var("int32", init=0)
                    end_e = T.alloc_var("int32", init=0)
                    len_e = T.alloc_var("int32", init=0)
                    s_e2 = T.alloc_var("int32", init=0)
                    c_e2 = T.alloc_var("int32", init=0)
                    beg_e2 = T.alloc_var("int32", init=0)
                    end_e2 = T.alloc_var("int32", init=0)
                    len_e2 = T.alloc_var("int32", init=0)
                    s_e3 = T.alloc_var("int32", init=0)
                    c_e3 = T.alloc_var("int32", init=0)
                    beg_e3 = T.alloc_var("int32", init=0)
                    end_e3 = T.alloc_var("int32", init=0)
                    len_e3 = T.alloc_var("int32", init=0)
                    work2_e = T.alloc_var("int32", init=0)
                    work3_e = T.alloc_var("int32", init=0)
                    pair_e = T.alloc_var("int32", init=0)
                    trip_e = T.alloc_var("int32", init=0)
                    work_e = bx * 2 + sid
                    while work_e < batch * Ctot:
                        s_e = work_e // Ctot
                        c_e = work_e % Ctot
                        if batch <= 16:
                            beg_e = off_loc[s_e]
                            end_e = off_loc[s_e + 1]
                        else:
                            beg_e = Offsets[s_e]
                            end_e = Offsets[s_e + 1]
                        len_e = end_e - beg_e
                        pair_e = 0
                        trip_e = 0
                        if len_e >= 3 and work_e + 56 < batch * Ctot:
                            work2_e = work_e + 56
                            s_e2 = work2_e // Ctot
                            c_e2 = work2_e % Ctot
                            if batch <= 16:
                                beg_e2 = off_loc[s_e2]
                                end_e2 = off_loc[s_e2 + 1]
                            else:
                                beg_e2 = Offsets[s_e2]
                                end_e2 = Offsets[s_e2 + 1]
                            len_e2 = end_e2 - beg_e2
                            if len_e2 >= 3:
                                pair_e = 1
                                if work_e + 112 < batch * Ctot:
                                    work3_e = work_e + 112
                                    s_e3 = work3_e // Ctot
                                    c_e3 = work3_e % Ctot
                                    if batch <= 16:
                                        beg_e3 = off_loc[s_e3]
                                        end_e3 = off_loc[s_e3 + 1]
                                    else:
                                        beg_e3 = Offsets[s_e3]
                                        end_e3 = Offsets[s_e3 + 1]
                                    len_e3 = end_e3 - beg_e3
                                    if len_e3 >= 3:
                                        trip_e = 1
                        if trip_e == 1:
                            ch_e = c_e * 256
                            ch_e2 = c_e2 * 256
                            ch_e3 = c_e3 * 256
                            T.ascend_wait_flag("V_MTE2", 3)
                            T.copy(X[end_e - 3 : end_e, ch_e : ch_e + 256], s_x[0:3, :], l2_cache_ctrl=0)
                            T.copy(X[end_e2 - 3 : end_e2, ch_e2 : ch_e2 + 256], s_x[3:6, :], l2_cache_ctrl=0)
                            T.copy(X[end_e3 - 3 : end_e3, ch_e3 : ch_e3 + 256], s_w256[0:3, :], l2_cache_ctrl=0)
                            T.ascend_set_flag("MTE2_V", 3)
                            T.ascend_wait_flag("MTE2_V", 3)
                            T.ascend_wait_flag("MTE3_V", 3)
                            with T.SimdVF():
                                m16t = T.simd.pset(16)
                                idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                for r in T.serial(3):
                                    idxr = T.reinterpret(
                                        T.simd.vadds(idx3t, T.cast(r, "int16"), m16t),
                                        "uint16x128",
                                    )
                                    for hfh in T.serial(2):
                                        sv0 = T.simd.vld(s_x[r, hfh * 128])
                                        T.simd.vscatter(sv0, tail_st[hfh * 128, 0], idxr, m16t)
                                        sv1 = T.simd.vld(s_x[3 + r, hfh * 128])
                                        T.simd.vscatter(sv1, s_y_st[hfh * 128, 0], idxr, m16t)
                                        sv2 = T.simd.vld(s_w256[r, hfh * 128])
                                        T.simd.vscatter(sv2, s_st[hfh * 128, 0], idxr, m16t)
                            T.ascend_set_flag("V_MTE2", 3)
                            T.ascend_set_flag("V_MTE3", 3)
                            T.ascend_wait_flag("V_MTE3", 3)
                            T.copy(tail_st, State[s_e, ch_e : ch_e + 256, 0:3], l2_cache_ctrl=0)
                            T.copy(s_y_st, State[s_e2, ch_e2 : ch_e2 + 256, 0:3], l2_cache_ctrl=0)
                            T.copy(s_st, State[s_e3, ch_e3 : ch_e3 + 256, 0:3], l2_cache_ctrl=0)
                            T.ascend_set_flag("MTE3_V", 3)
                            work_e = work_e + 168
                        elif pair_e == 1:
                            ch_e = c_e * 256
                            ch_e2 = c_e2 * 256
                            T.ascend_wait_flag("V_MTE2", 3)
                            T.copy(X[end_e - 3 : end_e, ch_e : ch_e + 256], s_x[0:3, :], l2_cache_ctrl=0)
                            T.copy(X[end_e2 - 3 : end_e2, ch_e2 : ch_e2 + 256], s_x[3:6, :], l2_cache_ctrl=0)
                            T.ascend_set_flag("MTE2_V", 3)
                            T.ascend_wait_flag("MTE2_V", 3)
                            T.ascend_wait_flag("MTE3_V", 3)
                            with T.SimdVF():
                                m16t = T.simd.pset(16)
                                idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                for r in T.serial(3):
                                    idxr = T.reinterpret(
                                        T.simd.vadds(idx3t, T.cast(r, "int16"), m16t),
                                        "uint16x128",
                                    )
                                    for hfh in T.serial(2):
                                        sv0 = T.simd.vld(s_x[r, hfh * 128])
                                        T.simd.vscatter(sv0, tail_st[hfh * 128, 0], idxr, m16t)
                                        sv1 = T.simd.vld(s_x[3 + r, hfh * 128])
                                        T.simd.vscatter(sv1, s_y_st[hfh * 128, 0], idxr, m16t)
                            T.ascend_set_flag("V_MTE2", 3)
                            T.ascend_set_flag("V_MTE3", 3)
                            T.ascend_wait_flag("V_MTE3", 3)
                            T.copy(tail_st, State[s_e, ch_e : ch_e + 256, 0:3], l2_cache_ctrl=0)
                            T.copy(s_y_st, State[s_e2, ch_e2 : ch_e2 + 256, 0:3], l2_cache_ctrl=0)
                            T.ascend_set_flag("MTE3_V", 3)
                            work_e = work_e + 112
                        else:
                            if len_e > 0:
                                ch_e = c_e * 256
                                T.ascend_wait_flag("V_MTE2", 3)
                                if len_e >= 3:
                                    T.copy(X[end_e - 3 : end_e, ch_e : ch_e + 256], s_x[0:3, :], l2_cache_ctrl=0)
                                elif len_e == 2:
                                    T.copy(X[beg_e : beg_e + 2, ch_e : ch_e + 256], s_x[0:2, :], l2_cache_ctrl=0)
                                else:
                                    T.copy(X[beg_e : beg_e + 1, ch_e : ch_e + 256], s_x[0:1, :], l2_cache_ctrl=0)
                                T.ascend_set_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE3_V", 3)
                                if len_e >= 3:
                                    with T.SimdVF():
                                        m16t = T.simd.pset(16)
                                        idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                        for r in T.serial(3):
                                            idxr = T.reinterpret(
                                                T.simd.vadds(idx3t, T.cast(r, "int16"), m16t),
                                                "uint16x128",
                                            )
                                            for hfh in T.serial(2):
                                                sv = T.simd.vld(s_x[r, hfh * 128])
                                                T.simd.vscatter(sv, tail_st[hfh * 128, 0], idxr, m16t)
                                elif len_e == 2:
                                    with T.SimdVF():
                                        m16t = T.simd.pset(16)
                                        idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                        idxr0 = T.reinterpret(T.simd.vadds(idx3t, T.int16(0), m16t), "uint16x128")
                                        idxr1 = T.reinterpret(T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128")
                                        idxr2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128")
                                        zold = T.simd.vdup(T.cast(0, dtype), dtype, m16t)
                                        for hfh in T.serial(2):
                                            T.simd.vscatter(zold, tail_st[hfh * 128, 0], idxr0, m16t)
                                            sv0 = T.simd.vld(s_x[0, hfh * 128])
                                            T.simd.vscatter(sv0, tail_st[hfh * 128, 0], idxr1, m16t)
                                            sv1 = T.simd.vld(s_x[1, hfh * 128])
                                            T.simd.vscatter(sv1, tail_st[hfh * 128, 0], idxr2, m16t)
                                else:
                                    with T.SimdVF():
                                        m16t = T.simd.pset(16)
                                        idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                        idxr0 = T.reinterpret(T.simd.vadds(idx3t, T.int16(0), m16t), "uint16x128")
                                        idxr1 = T.reinterpret(T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128")
                                        idxr2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128")
                                        zold = T.simd.vdup(T.cast(0, dtype), dtype, m16t)
                                        for hfh in T.serial(2):
                                            T.simd.vscatter(zold, tail_st[hfh * 128, 0], idxr0, m16t)
                                            T.simd.vscatter(zold, tail_st[hfh * 128, 0], idxr1, m16t)
                                            sv0 = T.simd.vld(s_x[0, hfh * 128])
                                            T.simd.vscatter(sv0, tail_st[hfh * 128, 0], idxr2, m16t)
                                T.ascend_set_flag("V_MTE2", 3)
                                T.ascend_set_flag("V_MTE3", 3)
                                T.ascend_wait_flag("V_MTE3", 3)
                                T.copy(tail_st, State[s_e, ch_e : ch_e + 256, 0:3], l2_cache_ctrl=0)
                                T.ascend_set_flag("MTE3_V", 3)
                            work_e = work_e + 56
                    T.ascend_wait_flag("V_MTE2", 3)
                    T.ascend_wait_flag("MTE3_V", 3)
                    T.ascend_pipe_barrier("PIPE_ALL")
                for c in T.serial(Ctot):
                    s0 = c * Tok
                    t_lo = T.max(lo, s0) - s0
                    t_hi = T.min(hi, s0 + Tok) - s0
                    if t_lo < t_hi:
                        cur_s = 0
                        if has_tail_c:
                            qb_c = T.if_then_else(
                                c == Ctot - 1, T.int32(q_groups), T.int32(4)
                            )
                        else:
                            qb_c = 4
                        if has_bias:
                            if has_tail_c:
                                if c == Ctot - 1:
                                    T.copy(
                                        Bias[c * 256 : c * 256 + c_rem],
                                        bias_dt[0:c_rem],
                                        l2_cache_ctrl=0,
                                    )
                                else:
                                    T.copy(
                                        Bias[c * 256 : (c + 1) * 256],
                                        bias_dt,
                                        l2_cache_ctrl=0,
                                    )
                            else:
                                T.copy(
                                    Bias[c * 256 : (c + 1) * 256],
                                    bias_dt,
                                    l2_cache_ctrl=0,
                                )
                            T.ascend_set_flag("MTE2_V", 5)
                            T.ascend_wait_flag("MTE2_V", 5)
                            with T.SimdVF():
                                full32b = T.simd.pset(32)
                                for q in T.serial(2):
                                    packed = T.simd.vld(bias_dt[q * 128])
                                    ev = T.simd.vcvt(packed, "float32", part=0)
                                    od = T.simd.vcvt(packed, "float32", part=1)
                                    blo, bhi = T.simd.vintlv(ev, od)
                                    T.simd.vsts(bias_ub[q * 128], blo, full32b)
                                    T.simd.vsts(bias_ub[q * 128 + 64], bhi, full32b)
                        for tt in T.serial(t_lo, t_hi):
                            g = c * Tok + tt - lo
                            stage = g % 2
                            base_row = sid * AIV_ROWS
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", stage)
                            for r in range(ROUNDS):
                                T.ascend_wait_flag("V_MTE2", r)
                                if has_tail_c:
                                    if c == Ctot - 1:
                                        T.copy(
                                            WS[bx, stage, base_row + r * CHUNK : base_row + (r + 1) * CHUNK, 0:c_rem],
                                            in_ub[r, :, 0:c_rem],
                                            l2_cache_ctrl=0,
                                        )
                                    else:
                                        T.copy(
                                            WS[bx, stage, base_row + r * CHUNK : base_row + (r + 1) * CHUNK, :],
                                            in_ub[r, :, :],
                                            l2_cache_ctrl=0,
                                        )
                                else:
                                    T.copy(
                                        WS[bx, stage, base_row + r * CHUNK : base_row + (r + 1) * CHUNK, :],
                                        in_ub[r, :, :],
                                        l2_cache_ctrl=0,
                                    )
                                T.ascend_set_flag("MTE2_V", r)
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 2 + stage)
                            for r in range(ROUNDS):
                                T.ascend_wait_flag("MTE2_V", r)
                                T.ascend_wait_flag("MTE3_V", r)
                                if has_tail_c:
                                    if c == Ctot - 1:
                                        with T.SimdVF():
                                            m32 = T.simd.pset(32)
                                            one = T.float32(1.0)
                                            for rr in T.serial(CHUNK):
                                                v0 = T.simd.vld(in_ub[r, rr, 0])
                                                if has_bias:
                                                    v0 = T.simd.vadd(v0, T.simd.vld(bias_ub[0]), m32)
                                                if silu:
                                                    d0 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v0, m32), m32), one, m32)
                                                    v0 = T.simd.vdiv(v0, d0, m32, precision="ftz_true")
                                                o0 = T.simd.vcvt(v0, dtype, part=0, sat=False)
                                                T.simd.vsts(out_ub[r, rr, 0], o0, m32, dist="PK_B32", extent=64)
                                                if q_groups >= 2:
                                                    v1 = T.simd.vld(in_ub[r, rr, 64])
                                                    if has_bias:
                                                        v1 = T.simd.vadd(v1, T.simd.vld(bias_ub[64]), m32)
                                                    if silu:
                                                        d1 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v1, m32), m32), one, m32)
                                                        v1 = T.simd.vdiv(v1, d1, m32, precision="ftz_true")
                                                    o1 = T.simd.vcvt(v1, dtype, part=0, sat=False)
                                                    T.simd.vsts(out_ub[r, rr, 64], o1, m32, dist="PK_B32", extent=64)
                                                if q_groups >= 3:
                                                    v2 = T.simd.vld(in_ub[r, rr, 128])
                                                    if has_bias:
                                                        v2 = T.simd.vadd(v2, T.simd.vld(bias_ub[128]), m32)
                                                    if silu:
                                                        d2 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v2, m32), m32), one, m32)
                                                        v2 = T.simd.vdiv(v2, d2, m32, precision="ftz_true")
                                                    o2 = T.simd.vcvt(v2, dtype, part=0, sat=False)
                                                    T.simd.vsts(out_ub[r, rr, 128], o2, m32, dist="PK_B32", extent=64)
                                                if q_groups >= 4:
                                                    v3 = T.simd.vld(in_ub[r, rr, 192])
                                                    if has_bias:
                                                        v3 = T.simd.vadd(v3, T.simd.vld(bias_ub[192]), m32)
                                                    if silu:
                                                        d3 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v3, m32), m32), one, m32)
                                                        v3 = T.simd.vdiv(v3, d3, m32, precision="ftz_true")
                                                    o3 = T.simd.vcvt(v3, dtype, part=0, sat=False)
                                                    T.simd.vsts(out_ub[r, rr, 192], o3, m32, dist="PK_B32", extent=64)
                                    else:
                                        with T.SimdVF():
                                            m32 = T.simd.pset(32)
                                            one = T.float32(1.0)
                                            for rr in T.serial(CHUNK):
                                                v0 = T.simd.vld(in_ub[r, rr, 0])
                                                v1 = T.simd.vld(in_ub[r, rr, 64])
                                                v2 = T.simd.vld(in_ub[r, rr, 128])
                                                v3 = T.simd.vld(in_ub[r, rr, 192])
                                                if has_bias:
                                                    v0 = T.simd.vadd(v0, T.simd.vld(bias_ub[0]), m32)
                                                    v1 = T.simd.vadd(v1, T.simd.vld(bias_ub[64]), m32)
                                                    v2 = T.simd.vadd(v2, T.simd.vld(bias_ub[128]), m32)
                                                    v3 = T.simd.vadd(v3, T.simd.vld(bias_ub[192]), m32)
                                                if silu:
                                                    d0 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v0, m32), m32), one, m32)
                                                    d1 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v1, m32), m32), one, m32)
                                                    d2 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v2, m32), m32), one, m32)
                                                    d3 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v3, m32), m32), one, m32)
                                                    v0 = T.simd.vdiv(v0, d0, m32, precision="ftz_true")
                                                    v1 = T.simd.vdiv(v1, d1, m32, precision="ftz_true")
                                                    v2 = T.simd.vdiv(v2, d2, m32, precision="ftz_true")
                                                    v3 = T.simd.vdiv(v3, d3, m32, precision="ftz_true")
                                                o0 = T.simd.vcvt(v0, dtype, part=0, sat=False)
                                                o1 = T.simd.vcvt(v1, dtype, part=0, sat=False)
                                                o2 = T.simd.vcvt(v2, dtype, part=0, sat=False)
                                                o3 = T.simd.vcvt(v3, dtype, part=0, sat=False)
                                                T.simd.vsts(out_ub[r, rr, 0], o0, m32, dist="PK_B32", extent=64)
                                                T.simd.vsts(out_ub[r, rr, 64], o1, m32, dist="PK_B32", extent=64)
                                                T.simd.vsts(out_ub[r, rr, 128], o2, m32, dist="PK_B32", extent=64)
                                                T.simd.vsts(out_ub[r, rr, 192], o3, m32, dist="PK_B32", extent=64)
                                else:
                                    with T.SimdVF():
                                        m32 = T.simd.pset(32)
                                        one = T.float32(1.0)
                                        for rr in T.serial(CHUNK):
                                            v0 = T.simd.vld(in_ub[r, rr, 0])
                                            v1 = T.simd.vld(in_ub[r, rr, 64])
                                            v2 = T.simd.vld(in_ub[r, rr, 128])
                                            v3 = T.simd.vld(in_ub[r, rr, 192])
                                            if has_bias:
                                                v0 = T.simd.vadd(v0, T.simd.vld(bias_ub[0]), m32)
                                                v1 = T.simd.vadd(v1, T.simd.vld(bias_ub[64]), m32)
                                                v2 = T.simd.vadd(v2, T.simd.vld(bias_ub[128]), m32)
                                                v3 = T.simd.vadd(v3, T.simd.vld(bias_ub[192]), m32)
                                            if silu:
                                                d0 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v0, m32), m32), one, m32)
                                                d1 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v1, m32), m32), one, m32)
                                                d2 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v2, m32), m32), one, m32)
                                                d3 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v3, m32), m32), one, m32)
                                                v0 = T.simd.vdiv(v0, d0, m32, precision="ftz_true")
                                                v1 = T.simd.vdiv(v1, d1, m32, precision="ftz_true")
                                                v2 = T.simd.vdiv(v2, d2, m32, precision="ftz_true")
                                                v3 = T.simd.vdiv(v3, d3, m32, precision="ftz_true")
                                            o0 = T.simd.vcvt(v0, dtype, part=0, sat=False)
                                            o1 = T.simd.vcvt(v1, dtype, part=0, sat=False)
                                            o2 = T.simd.vcvt(v2, dtype, part=0, sat=False)
                                            o3 = T.simd.vcvt(v3, dtype, part=0, sat=False)
                                            T.simd.vsts(out_ub[r, rr, 0], o0, m32, dist="PK_B32", extent=64)
                                            T.simd.vsts(out_ub[r, rr, 64], o1, m32, dist="PK_B32", extent=64)
                                            T.simd.vsts(out_ub[r, rr, 128], o2, m32, dist="PK_B32", extent=64)
                                            T.simd.vsts(out_ub[r, rr, 192], o3, m32, dist="PK_B32", extent=64)
                                T.ascend_set_flag("V_MTE2", r)
                                T.ascend_set_flag("V_MTE3", r)
                                T.ascend_wait_flag("V_MTE3", r)
                                if has_tail_c:
                                    if c == Ctot - 1:
                                        if (tt - t_lo) % SLOTS == 0:
                                            out_row = tt * M + base_row + r * CHUNK + 3
                                            if sid == 1 and r == 1:
                                                T.copy(
                                                    out_ub[r, 0:61, :c_rem],
                                                    Y[tt * M + 195 : tt * M + 256, c * 256 : c * 256 + c_rem],
                                                    l2_cache_ctrl=4,
                                                )
                                            else:
                                                T.copy(
                                                    out_ub[r, :, :c_rem],
                                                    Y[out_row : out_row + CHUNK, c * 256 : c * 256 + c_rem],
                                                    l2_cache_ctrl=4,
                                                )
                                        else:
                                            out_row = tt * M + base_row + r * CHUNK
                                            T.copy(
                                                out_ub[r, :, :c_rem],
                                                Y[out_row : out_row + CHUNK, c * 256 : c * 256 + c_rem],
                                                l2_cache_ctrl=4,
                                            )
                                    else:
                                        if (tt - t_lo) % SLOTS == 0:
                                            out_row = tt * M + base_row + r * CHUNK + 3
                                            if sid == 1 and r == 1:
                                                T.copy(
                                                    out_ub[r, 0:61, :],
                                                    Y[tt * M + 195 : tt * M + 256, c * 256 : (c + 1) * 256],
                                                    l2_cache_ctrl=4,
                                                )
                                            else:
                                                T.copy(
                                                    out_ub[r, :, :],
                                                    Y[out_row : out_row + CHUNK, c * 256 : (c + 1) * 256],
                                                    l2_cache_ctrl=4,
                                                )
                                        else:
                                            out_row = tt * M + base_row + r * CHUNK
                                            T.copy(
                                                out_ub[r, :, :],
                                                Y[out_row : out_row + CHUNK, c * 256 : (c + 1) * 256],
                                                l2_cache_ctrl=4,
                                            )
                                else:
                                    if (tt - t_lo) % SLOTS == 0:
                                        out_row = tt * M + base_row + r * CHUNK + 3
                                        if sid == 1 and r == 1:
                                            T.copy(
                                                out_ub[r, 0:61, :],
                                                Y[tt * M + 195 : tt * M + 256, c * 256 : (c + 1) * 256],
                                                l2_cache_ctrl=4,
                                            )
                                        else:
                                            T.copy(
                                                out_ub[r, :, :],
                                                Y[out_row : out_row + CHUNK, c * 256 : (c + 1) * 256],
                                                l2_cache_ctrl=4,
                                            )
                                    else:
                                        out_row = tt * M + base_row + r * CHUNK
                                        T.copy(
                                            out_ub[r, :, :],
                                            Y[out_row : out_row + CHUNK, c * 256 : (c + 1) * 256],
                                            l2_cache_ctrl=4,
                                        )
                                T.ascend_set_flag("MTE3_V", r)
                            if (tt - t_lo) % SLOTS == 0 and tt > 0 and sid == 0:
                                T.ascend_wait_flag("V_MTE2", 2)
                                if has_tail_c:
                                    if c == Ctot - 1:
                                        T.copy(
                                            X[tt * M - 3 : tt * M + 3,
                                              c * 256 : c * 256 + c_rem],
                                            s_x[0:6, 0:c_rem],
                                            l2_cache_ctrl=0,
                                        )
                                        T.copy(
                                            W[c * 256 : c * 256 + c_rem, 0:4],
                                            s_w[0:c_rem, :],
                                            l2_cache_ctrl=0,
                                        )
                                    else:
                                        T.copy(
                                            X[tt * M - 3 : tt * M + 3,
                                              c * 256 : (c + 1) * 256],
                                            s_x[0:6, :],
                                            l2_cache_ctrl=0,
                                        )
                                        T.copy(
                                            W[c * 256 : (c + 1) * 256, 0:4],
                                            s_w[0:256, :],
                                            l2_cache_ctrl=0,
                                        )
                                else:
                                    T.copy(
                                        X[tt * M - 3 : tt * M + 3,
                                          c * 256 : (c + 1) * 256],
                                        s_x[0:6, :],
                                        l2_cache_ctrl=0,
                                    )
                                    T.copy(
                                        W[c * 256 : (c + 1) * 256, 0:4],
                                        s_w[0:256, :],
                                        l2_cache_ctrl=0,
                                    )
                                T.ascend_set_flag("MTE2_V", 2)
                                T.ascend_wait_flag("MTE2_V", 2)
                                T.ascend_wait_flag("MTE3_V", 2)
                                with T.SimdVF():
                                    m16w = T.simd.pset(16)
                                    m32w = T.simd.pset(32)
                                    lane_w = T.simd.vci(0, "int16")
                                    widx = T.simd.vmuls(lane_w, T.int16(4), m16w)
                                    for kk in T.serial(4):
                                        idxk = T.reinterpret(
                                            T.simd.vadds(widx, T.cast(kk, "int16"), m16w),
                                            "uint16x128",
                                        )
                                        g0 = T.simd.vgather2(s_w[0, 0], idxk, m16w)
                                        g1 = T.simd.vgather2(s_w[128, 0], idxk, m16w)
                                        lo0, hi0 = T.simd.vintlv(
                                            T.simd.vcvt(g0, "float32", part=0),
                                            T.simd.vcvt(g0, "float32", part=1),
                                        )
                                        lo1, hi1 = T.simd.vintlv(
                                            T.simd.vcvt(g1, "float32", part=0),
                                            T.simd.vcvt(g1, "float32", part=1),
                                        )
                                        T.simd.vsts(s_f[kk, 0], lo0, m32w)
                                        T.simd.vsts(s_f[kk, 64], hi0, m32w)
                                        T.simd.vsts(s_f[kk, 128], lo1, m32w)
                                        T.simd.vsts(s_f[kk, 192], hi1, m32w)
                                    for row in T.serial(6):
                                        for hfh in T.serial(2):
                                            pk = T.simd.vld(s_x[row, hfh * 128])
                                            lo, hi = T.simd.vintlv(
                                                T.simd.vcvt(pk, "float32", part=0),
                                                T.simd.vcvt(pk, "float32", part=1),
                                            )
                                            T.simd.vsts(s_f[4 + row, hfh * 128], lo, m32w)
                                            T.simd.vsts(s_f[4 + row, hfh * 128 + 64], hi, m32w)
                                    T.simd.mem_bar("VST_VLD")
                                    for q in T.serial(qb_c):
                                        w0q = T.simd.vld(s_f[0, q * 64])
                                        w1q = T.simd.vld(s_f[1, q * 64])
                                        w2q = T.simd.vld(s_f[2, q * 64])
                                        w3q = T.simd.vld(s_f[3, q * 64])
                                        if has_bias:
                                            bvq = T.simd.vld(bias_ub[q * 64])
                                        for rr in range(3):
                                            a = T.simd.vmul(
                                                T.simd.vld(s_f[4 + rr, q * 64]),
                                                w0q, m32w,
                                            )
                                            a = T.simd.vadd(
                                                a,
                                                T.simd.vmul(
                                                    T.simd.vld(s_f[5 + rr, q * 64]),
                                                    w1q, m32w,
                                                ),
                                                m32w,
                                            )
                                            a = T.simd.vadd(
                                                a,
                                                T.simd.vmul(
                                                    T.simd.vld(s_f[6 + rr, q * 64]),
                                                    w2q, m32w,
                                                ),
                                                m32w,
                                            )
                                            a = T.simd.vadd(
                                                a,
                                                T.simd.vmul(
                                                    T.simd.vld(s_f[7 + rr, q * 64]),
                                                    w3q, m32w,
                                                ),
                                                m32w,
                                            )
                                            if has_bias:
                                                a = T.simd.vadd(a, bvq, m32w)
                                            if silu:
                                                den = T.simd.vadds(
                                                    T.simd.vexp(T.simd.vneg(a, m32w), m32w),
                                                    T.float32(1.0),
                                                    m32w,
                                                )
                                                a = T.simd.vdiv(a, den, m32w, precision="ftz_true")
                                            T.simd.vsts(
                                                s_y[rr, q * 64],
                                                T.simd.vcvt(a, dtype, part=0, sat=False),
                                                m32w,
                                                dist="PK_B32",
                                                extent=64,
                                            )
                                T.ascend_set_flag("V_MTE2", 2)
                                T.ascend_set_flag("V_MTE3", 2)
                                T.ascend_wait_flag("V_MTE3", 2)
                                if has_tail_c:
                                    if c == Ctot - 1:
                                        T.copy(
                                            s_y[:, :c_rem],
                                            Y[tt * M : tt * M + 3,
                                              c * 256 : c * 256 + c_rem],
                                            l2_cache_ctrl=4,
                                        )
                                    else:
                                        T.copy(
                                            s_y,
                                            Y[tt * M : tt * M + 3,
                                              c * 256 : (c + 1) * 256],
                                            l2_cache_ctrl=4,
                                        )
                                else:
                                    T.copy(
                                        s_y,
                                        Y[tt * M : tt * M + 3,
                                          c * 256 : (c + 1) * 256],
                                        l2_cache_ctrl=4,
                                    )
                                T.ascend_set_flag("MTE3_V", 2)
                            # ---- R5-A boundary outputs (sequence first <=3 tokens) ----
                            row_lo = T.if_then_else(
                                (tt - t_lo) % SLOTS == 0,
                                tt * M + T.if_then_else(sid == 0, T.int32(0), T.int32(131)),
                                tt * M + sid * AIV_ROWS,
                            )
                            row_hi = T.if_then_else(
                                (tt - t_lo) % SLOTS == 0,
                                tt * M + T.if_then_else(sid == 0, T.int32(131), T.int32(M)),
                                tt * M + (sid + 1) * AIV_ROWS,
                            )
                            lo_s = T.alloc_var("int32", init=0)
                            hi_s = T.alloc_var("int32", init=0)
                            mid_s = T.alloc_var("int32", init=0)
                            s_cur = T.alloc_var("int32", init=0)
                            bv_b = T.alloc_var("int32", init=0)
                            ev_b = T.alloc_var("int32", init=0)
                            cnt_b = T.alloc_var("int32", init=0)
                            init_f_b = T.alloc_var("float32", init=0.0)
                            next_cur = batch
                            if batch > 16:
                                lo_s = 0
                                hi_s = batch
                                while lo_s < hi_s:
                                    mid_s = (lo_s + hi_s) // 2
                                    if Offsets[mid_s] < row_lo - 2:
                                        lo_s = mid_s + 1
                                    else:
                                        hi_s = mid_s
                                s_cur = lo_s
                            else:
                                while cur_s < batch and off_loc[cur_s] + 2 < row_lo:
                                    cur_s = cur_s + 1
                                s_cur = cur_s
                            while s_cur < batch:
                                if batch <= 16:
                                    bv_b = off_loc[s_cur]
                                else:
                                    bv_b = Offsets[s_cur]
                                if bv_b >= row_hi:
                                    next_cur = s_cur
                                    s_cur = batch
                                else:
                                    if batch <= 16:
                                        ev_b = off_loc[s_cur + 1]
                                    else:
                                        ev_b = Offsets[s_cur + 1]
                                    if ev_b > bv_b:
                                        cnt_b = T.min(3, ev_b - bv_b)
                                        if bv_b + cnt_b > row_lo:
                                            T.ascend_pipe_barrier("PIPE_ALL")
                                            if initial:
                                                init_f_b = T.if_then_else(
                                                    HasInit[s_cur], T.float32(1.0), T.float32(0.0)
                                                )
                                            T.ascend_wait_flag("V_MTE2", 2)
                                            if has_tail_c:
                                                if c == Ctot - 1:
                                                    T.copy(
                                                        W[c * 256 : c * 256 + c_rem, 0:4],
                                                        s_w[0:c_rem, :],
                                                        l2_cache_ctrl=0,
                                                    )
                                                    T.copy(
                                                        X[bv_b : bv_b + cnt_b,
                                                          c * 256 : c * 256 + c_rem],
                                                        s_x[0:cnt_b, 0:c_rem],
                                                        l2_cache_ctrl=0,
                                                    )
                                                else:
                                                    T.copy(
                                                        W[c * 256 : (c + 1) * 256, 0:4],
                                                        s_w[0:256, :],
                                                        l2_cache_ctrl=0,
                                                    )
                                                    T.copy(
                                                        X[bv_b : bv_b + cnt_b,
                                                          c * 256 : (c + 1) * 256],
                                                        s_x[0:cnt_b, :],
                                                        l2_cache_ctrl=0,
                                                    )
                                            else:
                                                T.copy(
                                                    W[c * 256 : (c + 1) * 256, 0:4],
                                                    s_w[0:256, :],
                                                    l2_cache_ctrl=0,
                                                )
                                                T.copy(
                                                    X[bv_b : bv_b + cnt_b,
                                                      c * 256 : (c + 1) * 256],
                                                    s_x[0:cnt_b, :],
                                                    l2_cache_ctrl=0,
                                                )
                                            if initial:
                                                if has_tail_c:
                                                    if c == Ctot - 1:
                                                        T.copy(
                                                            State[s_cur,
                                                              c * 768 : c * 768 + c_rem * 3],
                                                            s_st_flat[0 : c_rem * 3],
                                                            l2_cache_ctrl=0,
                                                        )
                                                    else:
                                                        T.copy(
                                                            State[s_cur,
                                                              c * 768 : (c + 1) * 768],
                                                            s_st_flat[0:768],
                                                            l2_cache_ctrl=0,
                                                        )
                                                else:
                                                    T.copy(
                                                        State[s_cur,
                                                          c * 256 : (c + 1) * 256, 0:3],
                                                        s_st,
                                                        l2_cache_ctrl=0,
                                                    )
                                            T.ascend_set_flag("MTE2_V", 2)
                                            T.ascend_wait_flag("MTE2_V", 2)
                                            T.ascend_wait_flag("MTE3_V", 2)
                                            with T.SimdVF():
                                                m16b = T.simd.pset(16)
                                                m32b = T.simd.pset(32)
                                                lane_b = T.simd.vci(0, "int16")
                                                widx_b = T.simd.vmuls(lane_b, T.int16(4), m16b)
                                                for kk in T.serial(4):
                                                    idxk = T.reinterpret(
                                                        T.simd.vadds(widx_b, T.cast(kk, "int16"), m16b),
                                                        "uint16x128",
                                                    )
                                                    g0 = T.simd.vgather2(s_w[0, 0], idxk, m16b)
                                                    g1 = T.simd.vgather2(s_w[128, 0], idxk, m16b)
                                                    lo0, hi0 = T.simd.vintlv(
                                                        T.simd.vcvt(g0, "float32", part=0),
                                                        T.simd.vcvt(g0, "float32", part=1),
                                                    )
                                                    lo1, hi1 = T.simd.vintlv(
                                                        T.simd.vcvt(g1, "float32", part=0),
                                                        T.simd.vcvt(g1, "float32", part=1),
                                                    )
                                                    T.simd.vsts(s_f[kk, 0], lo0, m32b)
                                                    T.simd.vsts(s_f[kk, 64], hi0, m32b)
                                                    T.simd.vsts(s_f[kk, 128], lo1, m32b)
                                                    T.simd.vsts(s_f[kk, 192], hi1, m32b)
                                                for row in T.serial(3):
                                                    for hfh in T.serial(2):
                                                        pk = T.simd.vld(s_x[row, hfh * 128])
                                                        lo, hi = T.simd.vintlv(
                                                            T.simd.vcvt(pk, "float32", part=0),
                                                            T.simd.vcvt(pk, "float32", part=1),
                                                        )
                                                        T.simd.vsts(s_f[4 + row, hfh * 128], lo, m32b)
                                                        T.simd.vsts(s_f[4 + row, hfh * 128 + 64], hi, m32b)
                                                if initial:
                                                    idx3b = T.simd.vmuls(lane_b, T.int16(3), m16b)
                                                    for col in T.serial(3):
                                                        idxc = T.reinterpret(
                                                            T.simd.vadds(idx3b, T.cast(col, "int16"), m16b),
                                                            "uint16x128",
                                                        )
                                                        g0 = T.simd.vgather2(s_st[0, 0], idxc, m16b)
                                                        g1 = T.simd.vgather2(s_st[128, 0], idxc, m16b)
                                                        lo0, hi0 = T.simd.vintlv(
                                                            T.simd.vcvt(g0, "float32", part=0),
                                                            T.simd.vcvt(g0, "float32", part=1),
                                                        )
                                                        lo1, hi1 = T.simd.vintlv(
                                                            T.simd.vcvt(g1, "float32", part=0),
                                                            T.simd.vcvt(g1, "float32", part=1),
                                                        )
                                                        T.simd.vsts(
                                                            s_f[7 + col, 0],
                                                            T.simd.vmuls(lo0, init_f_b, m32b),
                                                            m32b,
                                                        )
                                                        T.simd.vsts(
                                                            s_f[7 + col, 64],
                                                            T.simd.vmuls(hi0, init_f_b, m32b),
                                                            m32b,
                                                        )
                                                        T.simd.vsts(
                                                            s_f[7 + col, 128],
                                                            T.simd.vmuls(lo1, init_f_b, m32b),
                                                            m32b,
                                                        )
                                                        T.simd.vsts(
                                                            s_f[7 + col, 192],
                                                            T.simd.vmuls(hi1, init_f_b, m32b),
                                                            m32b,
                                                        )
                                                else:
                                                    z32b = T.simd.vdup(T.float32(0.0), "float32", m32b)
                                                    for col in T.serial(3):
                                                        for q2 in T.serial(4):
                                                            T.simd.vsts(s_f[7 + col, q2 * 64], z32b, m32b)
                                                T.simd.mem_bar("VST_VLD")
                                                for q in T.serial(qb_c):
                                                    p0 = T.simd.vld(s_f[7, q * 64])
                                                    p1 = T.simd.vld(s_f[8, q * 64])
                                                    p2 = T.simd.vld(s_f[9, q * 64])
                                                    x0 = T.simd.vld(s_f[4, q * 64])
                                                    x1 = T.simd.vld(s_f[5, q * 64])
                                                    x2 = T.simd.vld(s_f[6, q * 64])
                                                    w0 = T.simd.vld(s_f[0, q * 64])
                                                    w1 = T.simd.vld(s_f[1, q * 64])
                                                    w2 = T.simd.vld(s_f[2, q * 64])
                                                    w3 = T.simd.vld(s_f[3, q * 64])
                                                    if has_bias:
                                                        bias_v = T.simd.vld(bias_ub[q * 64])
                                                    else:
                                                        bias_v = T.simd.vdup(T.float32(0.0), "float32", m32b)
                                                    a0 = T.simd.vadd(bias_v, T.simd.vmul(p0, w0, m32b), m32b)
                                                    a0 = T.simd.vadd(a0, T.simd.vmul(p1, w1, m32b), m32b)
                                                    a0 = T.simd.vadd(a0, T.simd.vmul(p2, w2, m32b), m32b)
                                                    a0 = T.simd.vadd(a0, T.simd.vmul(x0, w3, m32b), m32b)
                                                    a1 = T.simd.vadd(bias_v, T.simd.vmul(p1, w0, m32b), m32b)
                                                    a1 = T.simd.vadd(a1, T.simd.vmul(p2, w1, m32b), m32b)
                                                    a1 = T.simd.vadd(a1, T.simd.vmul(x0, w2, m32b), m32b)
                                                    a1 = T.simd.vadd(a1, T.simd.vmul(x1, w3, m32b), m32b)
                                                    a2 = T.simd.vadd(bias_v, T.simd.vmul(p2, w0, m32b), m32b)
                                                    a2 = T.simd.vadd(a2, T.simd.vmul(x0, w1, m32b), m32b)
                                                    a2 = T.simd.vadd(a2, T.simd.vmul(x1, w2, m32b), m32b)
                                                    a2 = T.simd.vadd(a2, T.simd.vmul(x2, w3, m32b), m32b)
                                                    if silu:
                                                        d0 = T.simd.vadds(
                                                            T.simd.vexp(T.simd.vneg(a0, m32b), m32b),
                                                            T.float32(1.0),
                                                            m32b,
                                                        )
                                                        a0 = T.simd.vdiv(a0, d0, m32b, precision="ftz_true")
                                                        d1 = T.simd.vadds(
                                                            T.simd.vexp(T.simd.vneg(a1, m32b), m32b),
                                                            T.float32(1.0),
                                                            m32b,
                                                        )
                                                        a1 = T.simd.vdiv(a1, d1, m32b, precision="ftz_true")
                                                        d2 = T.simd.vadds(
                                                            T.simd.vexp(T.simd.vneg(a2, m32b), m32b),
                                                            T.float32(1.0),
                                                            m32b,
                                                        )
                                                        a2 = T.simd.vdiv(a2, d2, m32b, precision="ftz_true")
                                                    T.simd.vsts(
                                                        s_y[0, q * 64],
                                                        T.simd.vcvt(a0, dtype, part=0, sat=False),
                                                        m32b,
                                                        dist="PK_B32",
                                                        extent=64,
                                                    )
                                                    T.simd.vsts(
                                                        s_y[1, q * 64],
                                                        T.simd.vcvt(a1, dtype, part=0, sat=False),
                                                        m32b,
                                                        dist="PK_B32",
                                                        extent=64,
                                                    )
                                                    T.simd.vsts(
                                                        s_y[2, q * 64],
                                                        T.simd.vcvt(a2, dtype, part=0, sat=False),
                                                        m32b,
                                                        dist="PK_B32",
                                                        extent=64,
                                                    )
                                            T.ascend_set_flag("V_MTE2", 2)
                                            T.ascend_set_flag("V_MTE3", 2)
                                            T.ascend_wait_flag("V_MTE3", 2)
                                            for rr in range(3):
                                                if (
                                                    rr < cnt_b
                                                    and bv_b + rr >= row_lo
                                                    and bv_b + rr < row_hi
                                                ):
                                                    if has_tail_c:
                                                        if c == Ctot - 1:
                                                            T.copy(
                                                                s_y[rr : rr + 1, :c_rem],
                                                                Y[bv_b + rr : bv_b + rr + 1,
                                                                  c * 256 : c * 256 + c_rem],
                                                                l2_cache_ctrl=4,
                                                            )
                                                        else:
                                                            T.copy(
                                                                s_y[rr : rr + 1, :],
                                                                Y[bv_b + rr : bv_b + rr + 1,
                                                                  c * 256 : (c + 1) * 256],
                                                                l2_cache_ctrl=4,
                                                            )
                                                    else:
                                                        T.copy(
                                                            s_y[rr : rr + 1, :],
                                                            Y[bv_b + rr : bv_b + rr + 1,
                                                              c * 256 : (c + 1) * 256],
                                                            l2_cache_ctrl=4,
                                                        )
                                            T.ascend_set_flag("MTE3_V", 2)
                                    s_cur = s_cur + 1
                            if batch <= 16:
                                cur_s = next_cur

                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("V_MTE2", 1)
                T.ascend_wait_flag("V_MTE2", 2)
                T.ascend_wait_flag("MTE3_V", 2)
                T.ascend_pipe_barrier("PIPE_ALL")
                if has_tail_t:
                    # ---- R7 tail rows for total % 256 != 0 (0 B new UB; reuses out_ub/s_f) ----
                    work_tr = T.alloc_var("int32", init=0)
                    tq_tr = T.alloc_var("int32", init=0)
                    tc_tr = T.alloc_var("int32", init=0)
                    tr0_tr = T.alloc_var("int32", init=0)
                    tlen_tr = T.alloc_var("int32", init=0)
                    tc0_tr = T.alloc_var("int32", init=0)
                    ntc_tr = T.alloc_var("int32", init=0)
                    tlo_tr = T.alloc_var("int32", init=0)
                    thi_tr = T.alloc_var("int32", init=0)
                    tmid_tr = T.alloc_var("int32", init=0)
                    ts_tr = T.alloc_var("int32", init=0)
                    tbv_tr = T.alloc_var("int32", init=0)
                    tev_tr = T.alloc_var("int32", init=0)
                    tcnt_tr = T.alloc_var("int32", init=0)
                    trowhi_tr = T.alloc_var("int32", init=0)
                    tinit_tr = T.alloc_var("float32", init=0.0)
                    ntc_tr = (total - Tok * M + CHUNK - 1) // CHUNK
                    work_tr = bx * 2 + sid
                    while work_tr < Ctot * ntc_tr:
                        tq_tr = work_tr % ntc_tr
                        tc_tr = work_tr // ntc_tr
                        tr0_tr = Tok * M + tq_tr * CHUNK
                        tlen_tr = T.min(CHUNK, total - tr0_tr)
                        tc0_tr = tc_tr * 256
                        if has_tail_c:
                            q_lim_tr = T.if_then_else(
                                tc_tr == Ctot - 1, T.int32(q_groups), T.int32(4)
                            )
                        else:
                            q_lim_tr = 4
                        T.ascend_pipe_barrier("PIPE_ALL")
                        if has_tail_c:
                            if tc_tr == Ctot - 1:
                                T.copy(
                                    X[tr0_tr - 3 : tr0_tr + tlen_tr, tc0_tr : tc0_tr + c_rem],
                                    out_tail[0 : tlen_tr + 3, 0:c_rem],
                                    l2_cache_ctrl=0,
                                )
                                T.copy(
                                    W[tc0_tr : tc0_tr + c_rem, 0:4],
                                    s_w[0:c_rem, :],
                                    l2_cache_ctrl=0,
                                )
                                if has_bias:
                                    T.copy(
                                        Bias[tc0_tr : tc0_tr + c_rem],
                                        bias_dt[0:c_rem],
                                        l2_cache_ctrl=0,
                                    )
                            else:
                                T.copy(
                                    X[tr0_tr - 3 : tr0_tr + tlen_tr, tc0_tr : tc0_tr + 256],
                                    out_tail[0 : tlen_tr + 3, :],
                                    l2_cache_ctrl=0,
                                )
                                T.copy(
                                    W[tc0_tr : tc0_tr + 256, 0:4],
                                    s_w[0:256, :],
                                    l2_cache_ctrl=0,
                                )
                                if has_bias:
                                    T.copy(
                                        Bias[tc0_tr : tc0_tr + 256],
                                        bias_dt,
                                        l2_cache_ctrl=0,
                                    )
                        else:
                            T.copy(
                                X[tr0_tr - 3 : tr0_tr + tlen_tr, tc0_tr : tc0_tr + 256],
                                out_tail[0 : tlen_tr + 3, :],
                                l2_cache_ctrl=0,
                            )
                            T.copy(
                                W[tc0_tr : tc0_tr + 256, 0:4],
                                s_w[0:256, :],
                                l2_cache_ctrl=0,
                            )
                            if has_bias:
                                T.copy(
                                    Bias[tc0_tr : tc0_tr + 256],
                                    bias_dt,
                                    l2_cache_ctrl=0,
                                )
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimdVF():
                            m16tr = T.simd.pset(16)
                            m32tr = T.simd.pset(32)
                            lane_tr = T.simd.vci(0, "int16")
                            widx_tr = T.simd.vmuls(lane_tr, T.int16(4), m16tr)
                            for kk_tr in T.serial(4):
                                idxk_tr = T.reinterpret(
                                    T.simd.vadds(widx_tr, T.cast(kk_tr, "int16"), m16tr),
                                    "uint16x128",
                                )
                                gw0_tr = T.simd.vgather2(s_w[0, 0], idxk_tr, m16tr)
                                gw1_tr = T.simd.vgather2(s_w[128, 0], idxk_tr, m16tr)
                                lw0_tr, hw0_tr = T.simd.vintlv(
                                    T.simd.vcvt(gw0_tr, "float32", part=0),
                                    T.simd.vcvt(gw0_tr, "float32", part=1),
                                )
                                lw1_tr, hw1_tr = T.simd.vintlv(
                                    T.simd.vcvt(gw1_tr, "float32", part=0),
                                    T.simd.vcvt(gw1_tr, "float32", part=1),
                                )
                                T.simd.vsts(s_f[kk_tr, 0], lw0_tr, m32tr)
                                T.simd.vsts(s_f[kk_tr, 64], hw0_tr, m32tr)
                                T.simd.vsts(s_f[kk_tr, 128], lw1_tr, m32tr)
                                T.simd.vsts(s_f[kk_tr, 192], hw1_tr, m32tr)
                            if has_bias:
                                for qb_tr in T.serial(2):
                                    pkb_tr = T.simd.vld(bias_dt[qb_tr * 128])
                                    blo_tr, bhi_tr = T.simd.vintlv(
                                        T.simd.vcvt(pkb_tr, "float32", part=0),
                                        T.simd.vcvt(pkb_tr, "float32", part=1),
                                    )
                                    T.simd.vsts(bias_ub[qb_tr * 128], blo_tr, m32tr)
                                    T.simd.vsts(bias_ub[qb_tr * 128 + 64], bhi_tr, m32tr)
                            T.simd.mem_bar("VST_VLD")
                            for blk_tr in T.serial(22):
                                if blk_tr * 3 < tlen_tr:
                                    for ir_tr in T.serial(6):
                                        for hfh_tr in T.serial(2):
                                            pk_tr = T.simd.vld(out_tail[blk_tr * 3 + ir_tr, hfh_tr * 128])
                                            lo_tr, hi_tr = T.simd.vintlv(
                                                T.simd.vcvt(pk_tr, "float32", part=0),
                                                T.simd.vcvt(pk_tr, "float32", part=1),
                                            )
                                            T.simd.vsts(s_f[4 + ir_tr, hfh_tr * 128], lo_tr, m32tr)
                                            T.simd.vsts(s_f[4 + ir_tr, hfh_tr * 128 + 64], hi_tr, m32tr)
                                    T.simd.mem_bar("VST_VLD")
                                    for rr_tr in T.serial(3):
                                        if blk_tr * 3 + rr_tr < tlen_tr:
                                            for q_tr in T.serial(q_lim_tr):
                                                a_tr = T.simd.vmul(
                                                    T.simd.vld(s_f[4 + rr_tr, q_tr * 64]),
                                                    T.simd.vld(s_f[0, q_tr * 64]),
                                                    m32tr,
                                                )
                                                a_tr = T.simd.vadd(
                                                    a_tr,
                                                    T.simd.vmul(
                                                        T.simd.vld(s_f[5 + rr_tr, q_tr * 64]),
                                                        T.simd.vld(s_f[1, q_tr * 64]),
                                                        m32tr,
                                                    ),
                                                    m32tr,
                                                )
                                                a_tr = T.simd.vadd(
                                                    a_tr,
                                                    T.simd.vmul(
                                                        T.simd.vld(s_f[6 + rr_tr, q_tr * 64]),
                                                        T.simd.vld(s_f[2, q_tr * 64]),
                                                        m32tr,
                                                    ),
                                                    m32tr,
                                                )
                                                a_tr = T.simd.vadd(
                                                    a_tr,
                                                    T.simd.vmul(
                                                        T.simd.vld(s_f[7 + rr_tr, q_tr * 64]),
                                                        T.simd.vld(s_f[3, q_tr * 64]),
                                                        m32tr,
                                                    ),
                                                    m32tr,
                                                )
                                                if has_bias:
                                                    a_tr = T.simd.vadd(
                                                        a_tr,
                                                        T.simd.vld(bias_ub[q_tr * 64]),
                                                        m32tr,
                                                    )
                                                if silu:
                                                    den_tr = T.simd.vadds(
                                                        T.simd.vexp(T.simd.vneg(a_tr, m32tr), m32tr),
                                                        T.float32(1.0),
                                                        m32tr,
                                                    )
                                                    a_tr = T.simd.vdiv(a_tr, den_tr, m32tr, precision="ftz_true")
                                                T.simd.vsts(
                                                    out_tail[blk_tr * 3 + rr_tr, q_tr * 64],
                                                    T.simd.vcvt(a_tr, dtype, part=0, sat=False),
                                                    m32tr,
                                                    dist="PK_B32",
                                                    extent=64,
                                                )
                                    T.simd.mem_bar("VLD_VST")
                        T.ascend_pipe_barrier("PIPE_ALL")
                        if has_tail_c:
                            if tc_tr == Ctot - 1:
                                T.copy(
                                    out_tail[0:tlen_tr, :c_rem],
                                    Y[tr0_tr : tr0_tr + tlen_tr, tc0_tr : tc0_tr + c_rem],
                                    l2_cache_ctrl=4,
                                )
                            else:
                                T.copy(
                                    out_tail[0:tlen_tr, :],
                                    Y[tr0_tr : tr0_tr + tlen_tr, tc0_tr : tc0_tr + 256],
                                    l2_cache_ctrl=4,
                                )
                        else:
                            T.copy(
                                out_tail[0:tlen_tr, :],
                                Y[tr0_tr : tr0_tr + tlen_tr, tc0_tr : tc0_tr + 256],
                                l2_cache_ctrl=4,
                            )
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # sequence-start boundary override for rows in this tail chunk
                        trowhi_tr = tr0_tr + tlen_tr
                        tlo_tr = 0
                        thi_tr = batch
                        while tlo_tr < thi_tr:
                            tmid_tr = (tlo_tr + thi_tr) // 2
                            if Offsets[tmid_tr] + 2 < tr0_tr:
                                tlo_tr = tmid_tr + 1
                            else:
                                thi_tr = tmid_tr
                        ts_tr = tlo_tr
                        while ts_tr < batch:
                            tbv_tr = Offsets[ts_tr]
                            if tbv_tr >= trowhi_tr:
                                ts_tr = batch
                            else:
                                tev_tr = Offsets[ts_tr + 1]
                                if tev_tr > tbv_tr:
                                    tcnt_tr = T.min(3, tev_tr - tbv_tr)
                                    if tbv_tr + tcnt_tr > tr0_tr:
                                        if initial:
                                            tinit_tr = T.if_then_else(
                                                HasInit[ts_tr], T.float32(1.0), T.float32(0.0)
                                            )
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                        if has_tail_c:
                                            if tc_tr == Ctot - 1:
                                                T.copy(
                                                    X[tbv_tr : tbv_tr + tcnt_tr,
                                                      tc0_tr : tc0_tr + c_rem],
                                                    s_x[0:tcnt_tr, 0:c_rem],
                                                    l2_cache_ctrl=0,
                                                )
                                            else:
                                                T.copy(
                                                    X[tbv_tr : tbv_tr + tcnt_tr,
                                                      tc0_tr : tc0_tr + 256],
                                                    s_x[0:tcnt_tr, :],
                                                    l2_cache_ctrl=0,
                                                )
                                        else:
                                            T.copy(
                                                X[tbv_tr : tbv_tr + tcnt_tr,
                                                  tc0_tr : tc0_tr + 256],
                                                s_x[0:tcnt_tr, :],
                                                l2_cache_ctrl=0,
                                            )
                                        if initial:
                                            if has_tail_c:
                                                if tc_tr == Ctot - 1:
                                                    T.copy(
                                                        State[ts_tr,
                                                          tc0_tr * 3 : tc0_tr * 3 + c_rem * 3],
                                                        s_st_flat[0 : c_rem * 3],
                                                        l2_cache_ctrl=0,
                                                    )
                                                else:
                                                    T.copy(
                                                        State[ts_tr,
                                                          tc0_tr * 3 : (tc0_tr + 256) * 3],
                                                        s_st_flat[0:768],
                                                        l2_cache_ctrl=0,
                                                    )
                                            else:
                                                T.copy(
                                                    State[ts_tr,
                                                      tc0_tr : tc0_tr + 256, 0:3],
                                                    s_st,
                                                    l2_cache_ctrl=0,
                                                )
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                        with T.SimdVF():
                                            m16tb = T.simd.pset(16)
                                            m32tb = T.simd.pset(32)
                                            for row_tb in T.serial(3):
                                                for hfh_tb in T.serial(2):
                                                    pk_tb = T.simd.vld(s_x[row_tb, hfh_tb * 128])
                                                    lo_tb, hi_tb = T.simd.vintlv(
                                                        T.simd.vcvt(pk_tb, "float32", part=0),
                                                        T.simd.vcvt(pk_tb, "float32", part=1),
                                                    )
                                                    T.simd.vsts(s_f[4 + row_tb, hfh_tb * 128], lo_tb, m32tb)
                                                    T.simd.vsts(s_f[4 + row_tb, hfh_tb * 128 + 64], hi_tb, m32tb)
                                            if initial:
                                                idx3tb = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16tb)
                                                for col_tb in T.serial(3):
                                                    idxc_tb = T.reinterpret(
                                                        T.simd.vadds(idx3tb, T.cast(col_tb, "int16"), m16tb),
                                                        "uint16x128",
                                                    )
                                                    ga_tb = T.simd.vgather2(s_st[0, 0], idxc_tb, m16tb)
                                                    gb_tb = T.simd.vgather2(s_st[128, 0], idxc_tb, m16tb)
                                                    lo0_tb, hi0_tb = T.simd.vintlv(
                                                        T.simd.vcvt(ga_tb, "float32", part=0),
                                                        T.simd.vcvt(ga_tb, "float32", part=1),
                                                    )
                                                    lo1_tb, hi1_tb = T.simd.vintlv(
                                                        T.simd.vcvt(gb_tb, "float32", part=0),
                                                        T.simd.vcvt(gb_tb, "float32", part=1),
                                                    )
                                                    T.simd.vsts(
                                                        s_f[7 + col_tb, 0],
                                                        T.simd.vmuls(lo0_tb, tinit_tr, m32tb),
                                                        m32tb,
                                                    )
                                                    T.simd.vsts(
                                                        s_f[7 + col_tb, 64],
                                                        T.simd.vmuls(hi0_tb, tinit_tr, m32tb),
                                                        m32tb,
                                                    )
                                                    T.simd.vsts(
                                                        s_f[7 + col_tb, 128],
                                                        T.simd.vmuls(lo1_tb, tinit_tr, m32tb),
                                                        m32tb,
                                                    )
                                                    T.simd.vsts(
                                                        s_f[7 + col_tb, 192],
                                                        T.simd.vmuls(hi1_tb, tinit_tr, m32tb),
                                                        m32tb,
                                                    )
                                            else:
                                                z32tb = T.simd.vdup(T.float32(0.0), "float32", m32tb)
                                                for col_tb in T.serial(3):
                                                    for q2_tb in T.serial(4):
                                                        T.simd.vsts(s_f[7 + col_tb, q2_tb * 64], z32tb, m32tb)
                                            T.simd.mem_bar("VST_VLD")
                                            for q_tb in T.serial(q_lim_tr):
                                                p0_tb = T.simd.vld(s_f[7, q_tb * 64])
                                                p1_tb = T.simd.vld(s_f[8, q_tb * 64])
                                                p2_tb = T.simd.vld(s_f[9, q_tb * 64])
                                                x0_tb = T.simd.vld(s_f[4, q_tb * 64])
                                                x1_tb = T.simd.vld(s_f[5, q_tb * 64])
                                                x2_tb = T.simd.vld(s_f[6, q_tb * 64])
                                                w0_tb = T.simd.vld(s_f[0, q_tb * 64])
                                                w1_tb = T.simd.vld(s_f[1, q_tb * 64])
                                                w2_tb = T.simd.vld(s_f[2, q_tb * 64])
                                                w3_tb = T.simd.vld(s_f[3, q_tb * 64])
                                                if has_bias:
                                                    bias_tb = T.simd.vld(bias_ub[q_tb * 64])
                                                else:
                                                    bias_tb = T.simd.vdup(T.float32(0.0), "float32", m32tb)
                                                a0_tb = T.simd.vadd(bias_tb, T.simd.vmul(p0_tb, w0_tb, m32tb), m32tb)
                                                a0_tb = T.simd.vadd(a0_tb, T.simd.vmul(p1_tb, w1_tb, m32tb), m32tb)
                                                a0_tb = T.simd.vadd(a0_tb, T.simd.vmul(p2_tb, w2_tb, m32tb), m32tb)
                                                a0_tb = T.simd.vadd(a0_tb, T.simd.vmul(x0_tb, w3_tb, m32tb), m32tb)
                                                a1_tb = T.simd.vadd(bias_tb, T.simd.vmul(p1_tb, w0_tb, m32tb), m32tb)
                                                a1_tb = T.simd.vadd(a1_tb, T.simd.vmul(p2_tb, w1_tb, m32tb), m32tb)
                                                a1_tb = T.simd.vadd(a1_tb, T.simd.vmul(x0_tb, w2_tb, m32tb), m32tb)
                                                a1_tb = T.simd.vadd(a1_tb, T.simd.vmul(x1_tb, w3_tb, m32tb), m32tb)
                                                a2_tb = T.simd.vadd(bias_tb, T.simd.vmul(p2_tb, w0_tb, m32tb), m32tb)
                                                a2_tb = T.simd.vadd(a2_tb, T.simd.vmul(x0_tb, w1_tb, m32tb), m32tb)
                                                a2_tb = T.simd.vadd(a2_tb, T.simd.vmul(x1_tb, w2_tb, m32tb), m32tb)
                                                a2_tb = T.simd.vadd(a2_tb, T.simd.vmul(x2_tb, w3_tb, m32tb), m32tb)
                                                if silu:
                                                    d0_tb = T.simd.vadds(
                                                        T.simd.vexp(T.simd.vneg(a0_tb, m32tb), m32tb),
                                                        T.float32(1.0),
                                                        m32tb,
                                                    )
                                                    a0_tb = T.simd.vdiv(a0_tb, d0_tb, m32tb, precision="ftz_true")
                                                    d1_tb = T.simd.vadds(
                                                        T.simd.vexp(T.simd.vneg(a1_tb, m32tb), m32tb),
                                                        T.float32(1.0),
                                                        m32tb,
                                                    )
                                                    a1_tb = T.simd.vdiv(a1_tb, d1_tb, m32tb, precision="ftz_true")
                                                    d2_tb = T.simd.vadds(
                                                        T.simd.vexp(T.simd.vneg(a2_tb, m32tb), m32tb),
                                                        T.float32(1.0),
                                                        m32tb,
                                                    )
                                                    a2_tb = T.simd.vdiv(a2_tb, d2_tb, m32tb, precision="ftz_true")
                                                T.simd.vsts(
                                                    s_y[0, q_tb * 64],
                                                    T.simd.vcvt(a0_tb, dtype, part=0, sat=False),
                                                    m32tb,
                                                    dist="PK_B32",
                                                    extent=64,
                                                )
                                                T.simd.vsts(
                                                    s_y[1, q_tb * 64],
                                                    T.simd.vcvt(a1_tb, dtype, part=0, sat=False),
                                                    m32tb,
                                                    dist="PK_B32",
                                                    extent=64,
                                                )
                                                T.simd.vsts(
                                                    s_y[2, q_tb * 64],
                                                    T.simd.vcvt(a2_tb, dtype, part=0, sat=False),
                                                    m32tb,
                                                    dist="PK_B32",
                                                    extent=64,
                                                )
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                        for rr_tb in range(3):
                                            if (
                                                rr_tb < tcnt_tr
                                                and tbv_tr + rr_tb >= tr0_tr
                                                and tbv_tr + rr_tb < trowhi_tr
                                            ):
                                                if has_tail_c:
                                                    if tc_tr == Ctot - 1:
                                                        T.copy(
                                                            s_y[rr_tb : rr_tb + 1, :c_rem],
                                                            Y[tbv_tr + rr_tb : tbv_tr + rr_tb + 1,
                                                              tc0_tr : tc0_tr + c_rem],
                                                            l2_cache_ctrl=4,
                                                        )
                                                    else:
                                                        T.copy(
                                                            s_y[rr_tb : rr_tb + 1, :],
                                                            Y[tbv_tr + rr_tb : tbv_tr + rr_tb + 1,
                                                              tc0_tr : tc0_tr + 256],
                                                            l2_cache_ctrl=4,
                                                        )
                                                else:
                                                    T.copy(
                                                        s_y[rr_tb : rr_tb + 1, :],
                                                        Y[tbv_tr + rr_tb : tbv_tr + rr_tb + 1,
                                                          tc0_tr : tc0_tr + 256],
                                                        l2_cache_ctrl=4,
                                                    )
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                ts_tr = ts_tr + 1
                        work_tr = work_tr + 56
                    T.ascend_pipe_barrier("PIPE_ALL")
                if initial:
                    T.call_extern("void", "tl_sync_all_full")
                if use_chunk_state:
                    # ---- R8 chunked State update (flat State, out_ub scratch) ----
                    n_chunks = (dim + chunk_w - 1) // chunk_w
                    work_s = T.alloc_var("int32", init=0)
                    s_s = T.alloc_var("int32", init=0)
                    kch_s = T.alloc_var("int32", init=0)
                    c0_s = T.alloc_var("int32", init=0)
                    wlen_s = T.alloc_var("int32", init=0)
                    beg_s = T.alloc_var("int32", init=0)
                    end_s = T.alloc_var("int32", init=0)
                    len_s = T.alloc_var("int32", init=0)
                    need_z = T.alloc_var("int32", init=0)
                    ng_s = T.alloc_var("int32", init=0)
                    IN_OFF = chunk_w
                    OUT_OFF = 3 * chunk_w
                    OLD_OFF = 6 * chunk_w
                    work_s = bx * 2 + sid
                    while work_s < batch * n_chunks:
                        s_s = work_s // n_chunks
                        kch_s = work_s % n_chunks
                        c0_s = kch_s * chunk_w
                        wlen_s = T.min(chunk_w, dim - c0_s)
                        if batch <= 16:
                            beg_s = off_loc[s_s]
                            end_s = off_loc[s_s + 1]
                        else:
                            beg_s = Offsets[s_s]
                            end_s = Offsets[s_s + 1]
                        len_s = end_s - beg_s
                        if len_s > 0:
                            ng_s = wlen_s // 128
                            T.ascend_wait_flag("V_MTE2", 3)
                            if len_s >= 3:
                                for rr_s in T.serial(3):
                                    T.copy(
                                        X[end_s - 3 + rr_s, c0_s : c0_s + wlen_s],
                                        out_flat[rr_s * IN_OFF : rr_s * IN_OFF + wlen_s],
                                        l2_cache_ctrl=0,
                                    )
                                T.ascend_set_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE3_V", 3)
                                with T.SimdVF():
                                    m16s = T.simd.pset(16)
                                    idx3s = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16s)
                                    for g_s in T.serial(ng_s):
                                        for rr_s in T.serial(3):
                                            idxr_s = T.reinterpret(
                                                T.simd.vadds(idx3s, T.cast(rr_s, "int16"), m16s),
                                                "uint16x128",
                                            )
                                            sv_s = T.simd.vld(out_flat[rr_s * IN_OFF + g_s * 128])
                                            T.simd.vscatter(
                                                sv_s,
                                                out_flat[OUT_OFF + g_s * 384],
                                                idxr_s,
                                                m16s,
                                            )
                                T.ascend_set_flag("V_MTE2", 3)
                                T.ascend_set_flag("V_MTE3", 3)
                                T.ascend_wait_flag("V_MTE3", 3)
                                T.copy(
                                    out_flat[OUT_OFF : OUT_OFF + wlen_s * 3],
                                    State[s_s, c0_s : c0_s + wlen_s, 0:3],
                                    l2_cache_ctrl=0,
                                )
                                T.ascend_set_flag("MTE3_V", 3)
                            else:
                                need_z = 1
                                if initial:
                                    if HasInit[s_s]:
                                        T.copy(
                                            State[s_s, c0_s : c0_s + wlen_s, 0:3],
                                            out_flat[OLD_OFF : OLD_OFF + wlen_s * 3],
                                            l2_cache_ctrl=0,
                                        )
                                        need_z = 0
                                if len_s == 2:
                                    T.copy(
                                        X[beg_s : beg_s + 1, c0_s : c0_s + wlen_s],
                                        out_flat[IN_OFF : IN_OFF + wlen_s],
                                        l2_cache_ctrl=0,
                                    )
                                    T.copy(
                                        X[beg_s + 1 : beg_s + 2, c0_s : c0_s + wlen_s],
                                        out_flat[2 * IN_OFF : 2 * IN_OFF + wlen_s],
                                        l2_cache_ctrl=0,
                                    )
                                else:
                                    T.copy(
                                        X[beg_s : beg_s + 1, c0_s : c0_s + wlen_s],
                                        out_flat[2 * IN_OFF : 2 * IN_OFF + wlen_s],
                                        l2_cache_ctrl=0,
                                    )
                                T.ascend_set_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE3_V", 3)
                                if need_z == 1:
                                    with T.SimdVF():
                                        m16z = T.simd.pset(16)
                                        zold_s = T.simd.vdup(T.cast(0, dtype), dtype, m16z)
                                        for zz_s in T.serial(ng_s * 3):
                                            T.simd.vsts(
                                                out_flat[OLD_OFF + zz_s * 128], zold_s, m16z
                                            )
                                if len_s == 2:
                                    with T.SimdVF():
                                        m16s = T.simd.pset(16)
                                        idx3s = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16s)
                                        idxr0 = T.reinterpret(T.simd.vadds(idx3s, T.int16(0), m16s), "uint16x128")
                                        idxr1 = T.reinterpret(T.simd.vadds(idx3s, T.int16(1), m16s), "uint16x128")
                                        idxr2 = T.reinterpret(T.simd.vadds(idx3s, T.int16(2), m16s), "uint16x128")
                                        idxc2 = T.reinterpret(T.simd.vadds(idx3s, T.int16(2), m16s), "uint16x128")
                                        T.simd.mem_bar("VST_VLD")
                                        for g_s in T.serial(ng_s):
                                            gv_s = T.simd.vgather2(out_flat[OLD_OFF + g_s * 384], idxc2, m16s)
                                            T.simd.vscatter(gv_s, out_flat[OUT_OFF + g_s * 384], idxr0, m16s)
                                            sv0_s = T.simd.vld(out_flat[IN_OFF + g_s * 128])
                                            T.simd.vscatter(sv0_s, out_flat[OUT_OFF + g_s * 384], idxr1, m16s)
                                            sv1_s = T.simd.vld(out_flat[2 * IN_OFF + g_s * 128])
                                            T.simd.vscatter(sv1_s, out_flat[OUT_OFF + g_s * 384], idxr2, m16s)
                                else:
                                    with T.SimdVF():
                                        m16s = T.simd.pset(16)
                                        idx3s = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16s)
                                        idxr0 = T.reinterpret(T.simd.vadds(idx3s, T.int16(0), m16s), "uint16x128")
                                        idxr1 = T.reinterpret(T.simd.vadds(idx3s, T.int16(1), m16s), "uint16x128")
                                        idxr2 = T.reinterpret(T.simd.vadds(idx3s, T.int16(2), m16s), "uint16x128")
                                        idxc1 = T.reinterpret(T.simd.vadds(idx3s, T.int16(1), m16s), "uint16x128")
                                        idxc2 = T.reinterpret(T.simd.vadds(idx3s, T.int16(2), m16s), "uint16x128")
                                        T.simd.mem_bar("VST_VLD")
                                        for g_s in T.serial(ng_s):
                                            gv1 = T.simd.vgather2(out_flat[OLD_OFF + g_s * 384], idxc1, m16s)
                                            T.simd.vscatter(gv1, out_flat[OUT_OFF + g_s * 384], idxr0, m16s)
                                            gv2 = T.simd.vgather2(out_flat[OLD_OFF + g_s * 384], idxc2, m16s)
                                            T.simd.vscatter(gv2, out_flat[OUT_OFF + g_s * 384], idxr1, m16s)
                                            sv0_s = T.simd.vld(out_flat[2 * IN_OFF + g_s * 128])
                                            T.simd.vscatter(sv0_s, out_flat[OUT_OFF + g_s * 384], idxr2, m16s)
                                T.ascend_set_flag("V_MTE2", 3)
                                T.ascend_set_flag("V_MTE3", 3)
                                T.ascend_wait_flag("V_MTE3", 3)
                                T.copy(
                                    out_flat[OUT_OFF : OUT_OFF + wlen_s * 3],
                                    State[s_s, c0_s : c0_s + wlen_s, 0:3],
                                    l2_cache_ctrl=0,
                                )
                                T.ascend_set_flag("MTE3_V", 3)
                        work_s = work_s + 56
                    T.ascend_wait_flag("V_MTE2", 3)
                    T.ascend_wait_flag("MTE3_V", 3)
                    T.ascend_pipe_barrier("PIPE_ALL")
                # ---- tail State update: all 56 AIVs, tripled/pair fast path ----
                work = T.alloc_var("int32", init=0)
                s_t = T.alloc_var("int32", init=0)
                c_t = T.alloc_var("int32", init=0)
                beg_t = T.alloc_var("int32", init=0)
                end_t = T.alloc_var("int32", init=0)
                len_t = T.alloc_var("int32", init=0)
                s_t2 = T.alloc_var("int32", init=0)
                c_t2 = T.alloc_var("int32", init=0)
                beg_t2 = T.alloc_var("int32", init=0)
                end_t2 = T.alloc_var("int32", init=0)
                len_t2 = T.alloc_var("int32", init=0)
                s_t3 = T.alloc_var("int32", init=0)
                c_t3 = T.alloc_var("int32", init=0)
                beg_t3 = T.alloc_var("int32", init=0)
                end_t3 = T.alloc_var("int32", init=0)
                len_t3 = T.alloc_var("int32", init=0)
                work2 = T.alloc_var("int32", init=0)
                work3 = T.alloc_var("int32", init=0)
                pair_ok = T.alloc_var("int32", init=0)
                trip_ok = T.alloc_var("int32", init=0)
                work = bx * 2 + sid + late_state_shift
                while work < batch * Ctot:
                    s_t = work // Ctot
                    c_t = work % Ctot
                    if batch <= 16:
                        beg_t = off_loc[s_t]
                        end_t = off_loc[s_t + 1]
                    else:
                        beg_t = Offsets[s_t]
                        end_t = Offsets[s_t + 1]
                    len_t = end_t - beg_t
                    pair_ok = 0
                    trip_ok = 0
                    if has_tail_c:
                        if len_t >= 3 and work + 56 < batch * Ctot and c_t != Ctot - 1:
                            work2 = work + 56
                            s_t2 = work2 // Ctot
                            c_t2 = work2 % Ctot
                            if batch <= 16:
                                beg_t2 = off_loc[s_t2]
                                end_t2 = off_loc[s_t2 + 1]
                            else:
                                beg_t2 = Offsets[s_t2]
                                end_t2 = Offsets[s_t2 + 1]
                            len_t2 = end_t2 - beg_t2
                            if len_t2 >= 3 and c_t2 != Ctot - 1:
                                pair_ok = 1
                                if work + 112 < batch * Ctot:
                                    work3 = work + 112
                                    s_t3 = work3 // Ctot
                                    c_t3 = work3 % Ctot
                                    if batch <= 16:
                                        beg_t3 = off_loc[s_t3]
                                        end_t3 = off_loc[s_t3 + 1]
                                    else:
                                        beg_t3 = Offsets[s_t3]
                                        end_t3 = Offsets[s_t3 + 1]
                                    len_t3 = end_t3 - beg_t3
                                    if len_t3 >= 3 and c_t3 != Ctot - 1:
                                        trip_ok = 1
                    else:
                        if len_t >= 3 and work + 56 < batch * Ctot:
                            work2 = work + 56
                            s_t2 = work2 // Ctot
                            c_t2 = work2 % Ctot
                            if batch <= 16:
                                beg_t2 = off_loc[s_t2]
                                end_t2 = off_loc[s_t2 + 1]
                            else:
                                beg_t2 = Offsets[s_t2]
                                end_t2 = Offsets[s_t2 + 1]
                            len_t2 = end_t2 - beg_t2
                            if len_t2 >= 3:
                                pair_ok = 1
                                if work + 112 < batch * Ctot:
                                    work3 = work + 112
                                    s_t3 = work3 // Ctot
                                    c_t3 = work3 % Ctot
                                    if batch <= 16:
                                        beg_t3 = off_loc[s_t3]
                                        end_t3 = off_loc[s_t3 + 1]
                                    else:
                                        beg_t3 = Offsets[s_t3]
                                        end_t3 = Offsets[s_t3 + 1]
                                    len_t3 = end_t3 - beg_t3
                                    if len_t3 >= 3:
                                        trip_ok = 1
                    if trip_ok == 1:
                        ch_t = c_t * 256
                        ch_t2 = c_t2 * 256
                        ch_t3 = c_t3 * 256
                        T.ascend_wait_flag("V_MTE2", 3)
                        T.copy(X[end_t - 3 : end_t, ch_t : ch_t + 256], s_x[0:3, :], l2_cache_ctrl=0)
                        T.copy(X[end_t2 - 3 : end_t2, ch_t2 : ch_t2 + 256], s_x[3:6, :], l2_cache_ctrl=0)
                        T.copy(X[end_t3 - 3 : end_t3, ch_t3 : ch_t3 + 256], s_w256[0:3, :], l2_cache_ctrl=0)
                        T.ascend_set_flag("MTE2_V", 3)
                        T.ascend_wait_flag("MTE2_V", 3)
                        T.ascend_wait_flag("MTE3_V", 3)
                        with T.SimdVF():
                            m16t = T.simd.pset(16)
                            idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                            for r in T.serial(3):
                                idxr = T.reinterpret(
                                    T.simd.vadds(idx3t, T.cast(r, "int16"), m16t),
                                    "uint16x128",
                                )
                                for hfh in T.serial(2):
                                    sv0 = T.simd.vld(s_x[r, hfh * 128])
                                    T.simd.vscatter(sv0, tail_st[hfh * 128, 0], idxr, m16t)
                                    sv1 = T.simd.vld(s_x[3 + r, hfh * 128])
                                    T.simd.vscatter(sv1, s_y_st[hfh * 128, 0], idxr, m16t)
                                    sv2 = T.simd.vld(s_w256[r, hfh * 128])
                                    T.simd.vscatter(sv2, s_st[hfh * 128, 0], idxr, m16t)
                        T.ascend_set_flag("V_MTE2", 3)
                        T.ascend_set_flag("V_MTE3", 3)
                        T.ascend_wait_flag("V_MTE3", 3)
                        if has_tail_c:
                            T.copy(tail_st_flat[0:768], State[s_t, c_t * 768 : (c_t + 1) * 768], l2_cache_ctrl=0)
                            T.copy(s_y_flat[0:768], State[s_t2, c_t2 * 768 : (c_t2 + 1) * 768], l2_cache_ctrl=0)
                            T.copy(s_st_flat[0:768], State[s_t3, c_t3 * 768 : (c_t3 + 1) * 768], l2_cache_ctrl=0)
                        else:
                            T.copy(tail_st, State[s_t, ch_t : ch_t + 256, 0:3], l2_cache_ctrl=0)
                            T.copy(s_y_st, State[s_t2, ch_t2 : ch_t2 + 256, 0:3], l2_cache_ctrl=0)
                            T.copy(s_st, State[s_t3, ch_t3 : ch_t3 + 256, 0:3], l2_cache_ctrl=0)
                        T.ascend_set_flag("MTE3_V", 3)
                        work = work + 168
                    elif pair_ok == 1:
                        ch_t = c_t * 256
                        ch_t2 = c_t2 * 256
                        T.ascend_wait_flag("V_MTE2", 3)
                        T.copy(X[end_t - 3 : end_t, ch_t : ch_t + 256], s_x[0:3, :], l2_cache_ctrl=0)
                        T.copy(X[end_t2 - 3 : end_t2, ch_t2 : ch_t2 + 256], s_x[3:6, :], l2_cache_ctrl=0)
                        T.ascend_set_flag("MTE2_V", 3)
                        T.ascend_wait_flag("MTE2_V", 3)
                        T.ascend_wait_flag("MTE3_V", 3)
                        with T.SimdVF():
                            m16t = T.simd.pset(16)
                            idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                            for r in T.serial(3):
                                idxr = T.reinterpret(
                                    T.simd.vadds(idx3t, T.cast(r, "int16"), m16t),
                                    "uint16x128",
                                )
                                for hfh in T.serial(2):
                                    sv0 = T.simd.vld(s_x[r, hfh * 128])
                                    T.simd.vscatter(sv0, tail_st[hfh * 128, 0], idxr, m16t)
                                    sv1 = T.simd.vld(s_x[3 + r, hfh * 128])
                                    T.simd.vscatter(sv1, s_y_st[hfh * 128, 0], idxr, m16t)
                        T.ascend_set_flag("V_MTE2", 3)
                        T.ascend_set_flag("V_MTE3", 3)
                        T.ascend_wait_flag("V_MTE3", 3)
                        if has_tail_c:
                            T.copy(tail_st_flat[0:768], State[s_t, c_t * 768 : (c_t + 1) * 768], l2_cache_ctrl=0)
                            T.copy(s_y_flat[0:768], State[s_t2, c_t2 * 768 : (c_t2 + 1) * 768], l2_cache_ctrl=0)
                        else:
                            T.copy(tail_st, State[s_t, ch_t : ch_t + 256, 0:3], l2_cache_ctrl=0)
                            T.copy(s_y_st, State[s_t2, ch_t2 : ch_t2 + 256, 0:3], l2_cache_ctrl=0)
                        T.ascend_set_flag("MTE3_V", 3)
                        work = work + 112
                    else:
                        if len_t > 0:
                            ch_t = c_t * 256
                            T.ascend_wait_flag("V_MTE2", 3)
                            if len_t >= 3:
                                if has_tail_c:
                                    if c_t == Ctot - 1:
                                        T.copy(
                                            X[end_t - 3 : end_t, ch_t : ch_t + c_rem],
                                            s_x[0:3, 0:c_rem],
                                            l2_cache_ctrl=0,
                                        )
                                    else:
                                        T.copy(
                                            X[end_t - 3 : end_t, ch_t : ch_t + 256],
                                            s_x[0:3, :],
                                            l2_cache_ctrl=0,
                                        )
                                else:
                                    T.copy(
                                        X[end_t - 3 : end_t, ch_t : ch_t + 256],
                                        s_x[0:3, :],
                                        l2_cache_ctrl=0,
                                    )
                                T.ascend_set_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE3_V", 3)
                                with T.SimdVF():
                                    m16t = T.simd.pset(16)
                                    idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                    for r in T.serial(3):
                                        idxr = T.reinterpret(
                                            T.simd.vadds(idx3t, T.cast(r, "int16"), m16t),
                                            "uint16x128",
                                        )
                                        for hfh in T.serial(2):
                                            sv = T.simd.vld(s_x[r, hfh * 128])
                                            T.simd.vscatter(sv, tail_st[hfh * 128, 0], idxr, m16t)
                            else:
                                if has_tail_c:
                                    if c_t == Ctot - 1:
                                        if len_t == 2:
                                            T.copy(X[beg_t : beg_t + 2, ch_t : ch_t + c_rem], s_x[0:2, 0:c_rem], l2_cache_ctrl=0)
                                        else:
                                            T.copy(X[beg_t : beg_t + 1, ch_t : ch_t + c_rem], s_x[0:1, 0:c_rem], l2_cache_ctrl=0)
                                    else:
                                        if len_t == 2:
                                            T.copy(X[beg_t : beg_t + 2, ch_t : ch_t + 256], s_x[0:2, :], l2_cache_ctrl=0)
                                        else:
                                            T.copy(X[beg_t : beg_t + 1, ch_t : ch_t + 256], s_x[0:1, :], l2_cache_ctrl=0)
                                else:
                                    if len_t == 2:
                                        T.copy(X[beg_t : beg_t + 2, ch_t : ch_t + 256], s_x[0:2, :], l2_cache_ctrl=0)
                                    else:
                                        T.copy(X[beg_t : beg_t + 1, ch_t : ch_t + 256], s_x[0:1, :], l2_cache_ctrl=0)
                                if initial:
                                    if HasInit[s_t]:
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                        if has_tail_c:
                                            if c_t == Ctot - 1:
                                                T.copy(
                                                    State[s_t, c_t * 768 : c_t * 768 + c_rem * 3],
                                                    s_st_flat[0 : c_rem * 3],
                                                    l2_cache_ctrl=0,
                                                )
                                            else:
                                                T.copy(
                                                    State[s_t, c_t * 768 : (c_t + 1) * 768],
                                                    s_st_flat[0:768],
                                                    l2_cache_ctrl=0,
                                                )
                                        else:
                                            T.copy(
                                                State[s_t, ch_t : ch_t + 256, 0:3],
                                                s_st,
                                                l2_cache_ctrl=0,
                                            )
                                    else:
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                        with T.SimdVF():
                                            m16z = T.simd.pset(16)
                                            zold = T.simd.vdup(T.cast(0, dtype), dtype, m16z)
                                            for zi in T.serial(6):
                                                T.simd.vsts(s_st_v[zi, 0], zold, m16z)
                                T.ascend_set_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE3_V", 3)
                                if len_t == 2:
                                    with T.SimdVF():
                                        m16t = T.simd.pset(16)
                                        idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                        # dest col0: old col2 if initial else zero
                                        idxr0 = T.reinterpret(
                                            T.simd.vadds(idx3t, T.int16(0), m16t), "uint16x128"
                                        )
                                        idxr1 = T.reinterpret(
                                            T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128"
                                        )
                                        idxr2 = T.reinterpret(
                                            T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128"
                                        )
                                        if initial:
                                            idxc2 = T.reinterpret(
                                                T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128"
                                            )
                                            for hfh in T.serial(2):
                                                gv = T.simd.vgather2(
                                                    s_st[hfh * 128, 0], idxc2, m16t
                                                )
                                                T.simd.vscatter(gv, tail_st[hfh * 128, 0], idxr0, m16t)
                                        else:
                                            zold = T.simd.vdup(T.cast(0, dtype), dtype, m16t)
                                            for hfh in T.serial(2):
                                                T.simd.vscatter(zold, tail_st[hfh * 128, 0], idxr0, m16t)
                                        for hfh in T.serial(2):
                                            sv0 = T.simd.vld(s_x[0, hfh * 128])
                                            T.simd.vscatter(sv0, tail_st[hfh * 128, 0], idxr1, m16t)
                                            sv1 = T.simd.vld(s_x[1, hfh * 128])
                                            T.simd.vscatter(sv1, tail_st[hfh * 128, 0], idxr2, m16t)
                                else:
                                    with T.SimdVF():
                                        m16t = T.simd.pset(16)
                                        idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                        idxr0 = T.reinterpret(
                                            T.simd.vadds(idx3t, T.int16(0), m16t), "uint16x128"
                                        )
                                        idxr1 = T.reinterpret(
                                            T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128"
                                        )
                                        idxr2 = T.reinterpret(
                                            T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128"
                                        )
                                        if initial:
                                            idxc1 = T.reinterpret(
                                                T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128"
                                            )
                                            idxc2 = T.reinterpret(
                                                T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128"
                                            )
                                            for hfh in T.serial(2):
                                                gv1 = T.simd.vgather2(
                                                    s_st[hfh * 128, 0], idxc1, m16t
                                                )
                                                T.simd.vscatter(gv1, tail_st[hfh * 128, 0], idxr0, m16t)
                                                gv2 = T.simd.vgather2(
                                                    s_st[hfh * 128, 0], idxc2, m16t
                                                )
                                                T.simd.vscatter(gv2, tail_st[hfh * 128, 0], idxr1, m16t)
                                        else:
                                            zold = T.simd.vdup(T.cast(0, dtype), dtype, m16t)
                                            for hfh in T.serial(2):
                                                T.simd.vscatter(zold, tail_st[hfh * 128, 0], idxr0, m16t)
                                                T.simd.vscatter(zold, tail_st[hfh * 128, 0], idxr1, m16t)
                                        for hfh in T.serial(2):
                                            sv0 = T.simd.vld(s_x[0, hfh * 128])
                                            T.simd.vscatter(sv0, tail_st[hfh * 128, 0], idxr2, m16t)
                            T.ascend_set_flag("V_MTE2", 3)
                            T.ascend_set_flag("V_MTE3", 3)
                            T.ascend_wait_flag("V_MTE3", 3)
                            if has_tail_c:
                                if c_t == Ctot - 1:
                                    T.copy(
                                        tail_st_flat[0 : c_rem * 3],
                                        State[s_t, c_t * 768 : c_t * 768 + c_rem * 3],
                                        l2_cache_ctrl=0,
                                    )
                                else:
                                    T.copy(
                                        tail_st_flat[0:768],
                                        State[s_t, c_t * 768 : (c_t + 1) * 768],
                                        l2_cache_ctrl=0,
                                    )
                            else:
                                T.copy(tail_st, State[s_t, ch_t : ch_t + 256, 0:3], l2_cache_ctrl=0)
                            T.ascend_set_flag("MTE3_V", 3)
                        work = work + 56
                if (initial or has_tail_c) and (not use_chunk_state):
                    T.ascend_wait_flag("V_MTE2", 3)
                    T.ascend_wait_flag("MTE3_V", 3)
                    T.ascend_pipe_barrier("PIPE_ALL")

            T.ascend_pipe_barrier("PIPE_ALL")

    return tilelang.compile(
        main, target="ascend", out_idx=[5],
        pass_configs={"tl.enable_auto_schedule": False},
    )


_SYNC_AIV_PRELUDE = """
static __aicore__ inline void tl_sync_all_aiv() {
  if ASC_IS_AIV {
    ffts_cross_core_sync(PIPE_MTE3, (0x1u | (0x0u << 4) | (11u << 8)));
    wait_flag_dev(PIPE_S, 11);
  }
}
"""

@functools.lru_cache(maxsize=32)
def _prefill_cv_cube_c128(dim, dtype, has_bias, initial, silu, blocks=28, l2_x=4):
    assert dim % 128 == 0
    M, Ng = 256, 32
    CTILE = 128
    G = CTILE // Ng
    Ctot = dim // CTILE
    SLOTS = 4
    state_c256 = (dim % 256 == 0)
    ST_C = 256 if state_c256 else 128
    ST_ELEMS = ST_C * 3
    NST = dim // ST_C
    ST_CAP = 20
    src_stride = (SLOTS * M) // 16
    mstep = M // 16
    kstep = Ng // 16
    helper = "tl_l1_to_l0a_bf16" if dtype == "bfloat16" else "tl_l1_to_l0a_fp16"
    AIV_ROWS = M // 2
    CHUNK = 64
    ROUNDS = AIV_ROWS // CHUNK

    total = T.dynamic("total")
    batch = T.dynamic("batch")
    Tok = total // M
    total_tiles = Ctot * Tok

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        W: T.Tensor((dim, 4), dtype),
        Bias: T.Tensor((dim,), dtype),
        WS: T.Tensor((blocks, 2, M, CTILE), "float32"),
        Wd2: T.Tensor((4 * dim, Ng), dtype),
        Y: T.Tensor((total, dim), dtype),
        State: T.Tensor((batch, dim * 3), dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        HasInit: T.Tensor((batch,), "bool"),
    ):
        with T.MixedKernel(blocks, sids=2, prelude=_CV_PRELUDE + _SYNC_AIV_PRELUDE) as (bx, sid):
            a1 = T.alloc_l1((SLOTS * M, CTILE), dtype)
            w1 = T.alloc_l1((2 * G * 4 * Ng, Ng), dtype)
            a0 = T.alloc_l0a((2, M, Ng), dtype)
            w0 = T.alloc_l0b((2, Ng, Ng), dtype)
            c0 = T.alloc_l0c((2, G, M, Ng), "float32")
            in_ub = T.alloc_shared((2, CHUNK, CTILE), "float32")
            out_ub = T.alloc_shared((2, CHUNK, CTILE), dtype)
            bias_ub = T.alloc_shared((CTILE,), "float32")
            bias_dt = T.alloc_shared((CTILE,), dtype)
            # boundary / E4.1 scratch (128-wide)
            s_x = T.alloc_shared((6, CTILE), dtype)
            s_w = T.alloc_shared((CTILE, 4), dtype)
            s_st = T.alloc_shared((CTILE * 3,), dtype)
            st_out = T.alloc_shared((CTILE * 3,), dtype)
            s_f = T.alloc_shared((10, CTILE), "float32")
            s_y = T.alloc_shared((3, CTILE), dtype)
            # tail State-update scratch (legacy allocations retained for UB parity/fallback)
            t_x = T.alloc_shared((9, CTILE), dtype)
            t_out = T.alloc_shared((3, CTILE * 3), dtype)
            t_old = T.alloc_shared((CTILE * 3,), dtype)
            # R10-A persistent State prepack buffer + out_ub zero-copy views
            st_pack_ub = T.alloc_shared((ST_CAP, ST_ELEMS), dtype)
            out_ub_flat = T.view(out_ub, (2 * CHUNK * CTILE,), dtype)
            pack_in = T.view(out_ub, ((2 * CHUNK * CTILE) // ST_C, ST_C), dtype)

            T.assume(total >= M)
            T.assume(total % M == 0)
            base = total_tiles // blocks
            rem = total_tiles % blocks
            lo = bx * base + T.min(bx, rem)
            count = base + T.min(bx + 1, rem) - T.min(bx, rem)
            hi = lo + count

            with T.Cube():
                T.ascend_set_flag("M_MTE1", 0)
                T.ascend_set_flag("M_MTE1", 1)
                T.ascend_set_flag("MTE1_MTE2", 0)
                T.ascend_set_flag("MTE1_MTE2", 1)
                T.ascend_set_flag("MTE1_MTE2", 2)
                T.ascend_set_flag("MTE1_MTE2", 3)
                T.ascend_set_flag("MTE1_MTE2", 6)
                T.ascend_set_flag("MTE1_MTE2", 7)
                T.ascend_set_flag("FIX_M", 0)
                T.ascend_set_flag("FIX_M", 1)

                c_first = lo // Tok
                c_last = (hi - 1) // Tok
                if count > 0:
                    T.ascend_wait_flag("MTE1_MTE2", 6)
                    T.copy(
                        Wd2[c_first * 512 : (c_first + 1) * 512, 0:Ng],
                        w1[0:512, :], l2_cache_ctrl=0,
                    )
                    T.ascend_set_flag("MTE2_MTE1", 6)

                for c in T.serial(Ctot):
                    s0 = c * Tok
                    t_lo = T.max(lo, s0) - s0
                    t_hi = T.min(hi, s0 + Tok) - s0
                    if t_lo < t_hi:
                        wsl = (c - c_first) % 2
                        if wsl == 0:
                            T.ascend_wait_flag("MTE2_MTE1", 6)
                        else:
                            T.ascend_wait_flag("MTE2_MTE1", 7)
                        T.ascend_wait_flag("MTE1_MTE2", 0)
                        T.copy(
                            X[t_lo * M : t_lo * M + M, c * CTILE : (c + 1) * CTILE],
                            a1[0:M, :], l2_cache_ctrl=l2_x,
                        )
                        T.ascend_set_flag("MTE2_MTE1", 0)
                        if t_lo + 1 < t_hi:
                            T.ascend_wait_flag("MTE1_MTE2", 1)
                            T.copy(
                                X[(t_lo + 1) * M : (t_lo + 2) * M,
                                  c * CTILE : (c + 1) * CTILE],
                                a1[M:2 * M, :], l2_cache_ctrl=l2_x,
                            )
                            T.ascend_set_flag("MTE2_MTE1", 1)
                        if c < c_last:
                            if wsl == 0:
                                T.ascend_wait_flag("MTE1_MTE2", 7)
                                T.copy(
                                    Wd2[(c + 1) * 512 : (c + 2) * 512, 0:Ng],
                                    w1[512:1024, :], l2_cache_ctrl=0,
                                )
                                T.ascend_set_flag("MTE2_MTE1", 7)
                            else:
                                T.ascend_wait_flag("MTE1_MTE2", 6)
                                T.copy(
                                    Wd2[(c + 1) * 512 : (c + 2) * 512, 0:Ng],
                                    w1[0:512, :], l2_cache_ctrl=0,
                                )
                                T.ascend_set_flag("MTE2_MTE1", 6)
                        for tt in T.serial(t_lo, t_hi):
                            g = c * Tok + tt - lo
                            stage = g % 2
                            idx = tt - t_lo
                            slot = idx % SLOTS
                            nslot = (idx + 1) % SLOTS
                            row0 = T.if_then_else(idx % SLOTS == 0, T.int32(0), slot * M - 3)
                            if tt + 2 < t_hi:
                                pslot = (idx + 2) % SLOTS
                                T.ascend_wait_flag("MTE1_MTE2", pslot)
                                T.copy(
                                    X[(tt + 2) * M : (tt + 2) * M + M,
                                      c * CTILE : (c + 1) * CTILE],
                                    a1[pslot * M : (pslot + 1) * M, :],
                                    l2_cache_ctrl=l2_x,
                                )
                                T.ascend_set_flag("MTE2_MTE1", pslot)
                            T.ascend_wait_flag("MTE2_MTE1", slot)
                            buf = idx % 2
                            T.ascend_wait_flag("FIX_M", buf)
                            for k in range(4):
                                for gi in T.serial(G):
                                    gg = gi
                                    gs = (k * G + gi) % 2
                                    T.ascend_wait_flag("M_MTE1", gs)
                                    T.call_extern(
                                        "void", helper,
                                        T.address_of(a0[gs, 0, 0]),
                                        T.address_of(a1[0, 0]),
                                        row0 + k, gg * kstep, mstep, kstep, src_stride,
                                    )
                                    if wsl == 0:
                                        T.copy(
                                            w1[((gg * 4 + k) * Ng) : ((gg * 4 + k + 1) * Ng), :],
                                            w0[gs, :, :],
                                        )
                                    else:
                                        T.copy(
                                            w1[512 + ((gg * 4 + k) * Ng) : 512 + ((gg * 4 + k + 1) * Ng), :],
                                            w0[gs, :, :],
                                        )
                                    T.ascend_set_flag("MTE1_M", gs)
                                    T.ascend_wait_flag("MTE1_M", gs)
                                    T.gemm(
                                        a0[gs, :, :], w0[gs, :, :], c0[buf, gi, :, :],
                                        transpose_B=True, clear_accum=(k == 0),
                                    )
                                    T.ascend_set_flag("M_MTE1", gs)
                            T.ascend_set_flag("M_FIX", buf)
                            T.ascend_wait_flag("M_FIX", buf)
                            if g >= 2:
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 2 + stage)
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 18 + stage)
                            for gi in T.serial(G):
                                T.copy(
                                    c0[buf, gi, :, :],
                                    WS[bx, stage, :, gi * Ng : (gi + 1) * Ng],
                                )
                            T.ascend_set_flag("FIX_M", buf)
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", stage)
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + stage)
                            T.ascend_set_flag("MTE1_MTE2", slot)
                        if wsl == 0:
                            T.ascend_set_flag("MTE1_MTE2", 6)
                        else:
                            T.ascend_set_flag("MTE1_MTE2", 7)

                T.ascend_wait_flag("M_MTE1", 0)
                T.ascend_wait_flag("M_MTE1", 1)
                T.ascend_wait_flag("MTE1_MTE2", 0)
                T.ascend_wait_flag("MTE1_MTE2", 1)
                T.ascend_wait_flag("MTE1_MTE2", 2)
                T.ascend_wait_flag("MTE1_MTE2", 3)
                T.ascend_wait_flag("MTE1_MTE2", 6)
                T.ascend_wait_flag("MTE1_MTE2", 7)
                T.ascend_wait_flag("FIX_M", 0)
                T.ascend_wait_flag("FIX_M", 1)
                if count >= 1:
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 2 + ((count - 1) % 2))
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 18 + ((count - 1) % 2))
                if count >= 2:
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 2 + ((count - 2) % 2))
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 18 + ((count - 2) % 2))
            with T.Vector():
                T.ascend_set_flag("MTE3_V", 0)
                T.ascend_set_flag("MTE3_V", 1)
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("V_MTE2", 1)
                T.ascend_set_flag("V_MTE2", 2)
                T.ascend_set_flag("MTE3_V", 2)
                T.ascend_set_flag("V_MTE2", 3)
                T.ascend_set_flag("MTE3_V", 3)
                T.ascend_set_flag("V_MTE2", 5)
                off_loc = T.alloc_local((17,), "int32")
                cur_s = T.alloc_var("int32", init=0)
                next_cur = T.alloc_var("int32", init=0)
                skip_e4 = T.alloc_var("int32", init=0)
                run_e4 = T.alloc_var("int32", init=0)
                if batch <= 16:
                    for si in T.serial(batch + 1):
                        off_loc[si] = Offsets[si]
                cross_flag = T.alloc_var("int32", init=0)
                if initial:
                    for cs_i in T.serial(batch):
                        cs_beg = T.alloc_var("int32", init=0)
                        cs_len = T.alloc_var("int32", init=0)
                        if batch <= 16:
                            cs_beg = off_loc[cs_i]
                            cs_len = off_loc[cs_i + 1] - cs_beg
                        else:
                            cs_beg = Offsets[cs_i]
                            cs_len = Offsets[cs_i + 1] - cs_beg
                        if cs_len >= 2:
                            if cs_beg % 256 >= 254:
                                cross_flag = 1
                            if cs_beg % 128 == 126:
                                cross_flag = 1
                            if cs_beg % 128 == 127:
                                cross_flag = 1
                            if cs_beg % 256 == 129:
                                cross_flag = 1
                            if cs_beg % 256 == 130:
                                cross_flag = 1

                # R10-A: reverse AIV mapping + early State update (initial=False) / prepack (initial=True)
                rev_aiv = T.alloc_var("int32", init=0)
                st_total = T.alloc_var("int32", init=0)
                st_work = T.alloc_var("int32", init=0)
                st_s = T.alloc_var("int32", init=0)
                st_ct = T.alloc_var("int32", init=0)
                st_beg = T.alloc_var("int32", init=0)
                st_end = T.alloc_var("int32", init=0)
                st_len = T.alloc_var("int32", init=0)
                st_ch = T.alloc_var("int32", init=0)
                rev_aiv = 55 - (bx * 2 + sid)
                st_total = batch * NST
                if not initial:
                    st_work = rev_aiv
                    while st_work < st_total:
                        st_s = st_work // NST
                        st_ct = st_work % NST
                        if batch <= 16:
                            st_beg = off_loc[st_s]
                            st_end = off_loc[st_s + 1]
                        else:
                            st_beg = Offsets[st_s]
                            st_end = Offsets[st_s + 1]
                        st_len = st_end - st_beg
                        if st_len > 0:
                            st_ch = st_ct * ST_C
                            T.ascend_wait_flag("V_MTE2", 3)
                            if st_len >= 3:
                                T.copy(X[st_end - 3 : st_end, st_ch : st_ch + ST_C], pack_in[0:3, :], l2_cache_ctrl=0)
                            elif st_len == 2:
                                T.copy(X[st_beg : st_beg + 2, st_ch : st_ch + ST_C], pack_in[0:2, :], l2_cache_ctrl=0)
                            else:
                                T.copy(X[st_beg : st_beg + 1, st_ch : st_ch + ST_C], pack_in[0:1, :], l2_cache_ctrl=0)
                            T.ascend_set_flag("MTE2_V", 3)
                            T.ascend_wait_flag("MTE2_V", 3)
                            T.ascend_wait_flag("MTE3_V", 3)
                            with T.SimdVF():
                                m16t = T.simd.pset(16)
                                idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                if st_len >= 3:
                                    for r in T.serial(3):
                                        idxr = T.reinterpret(T.simd.vadds(idx3t, T.cast(r, "int16"), m16t), "uint16x128")
                                        if state_c256:
                                            sv0 = T.simd.vld(pack_in[r, 0])
                                            sv1 = T.simd.vld(pack_in[r, 128])
                                            T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr, m16t)
                                            T.simd.vscatter(sv1, out_ub_flat[8 * ST_C + 384], idxr, m16t)
                                        else:
                                            sv0 = T.simd.vld(pack_in[r, 0])
                                            T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr, m16t)
                                elif st_len == 2:
                                    idxr0 = T.reinterpret(T.simd.vadds(idx3t, T.int16(0), m16t), "uint16x128")
                                    idxr1 = T.reinterpret(T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128")
                                    idxr2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128")
                                    zold = T.simd.vdup(T.cast(0, dtype), dtype, m16t)
                                    if state_c256:
                                        T.simd.vscatter(zold, out_ub_flat[8 * ST_C], idxr0, m16t)
                                        T.simd.vscatter(zold, out_ub_flat[8 * ST_C + 384], idxr0, m16t)
                                        sv0 = T.simd.vld(pack_in[0, 0])
                                        sv1 = T.simd.vld(pack_in[0, 128])
                                        sv2 = T.simd.vld(pack_in[1, 0])
                                        sv3 = T.simd.vld(pack_in[1, 128])
                                        T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr1, m16t)
                                        T.simd.vscatter(sv1, out_ub_flat[8 * ST_C + 384], idxr1, m16t)
                                        T.simd.vscatter(sv2, out_ub_flat[8 * ST_C], idxr2, m16t)
                                        T.simd.vscatter(sv3, out_ub_flat[8 * ST_C + 384], idxr2, m16t)
                                    else:
                                        T.simd.vscatter(zold, out_ub_flat[8 * ST_C], idxr0, m16t)
                                        sv0 = T.simd.vld(pack_in[0, 0])
                                        sv1 = T.simd.vld(pack_in[1, 0])
                                        T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr1, m16t)
                                        T.simd.vscatter(sv1, out_ub_flat[8 * ST_C], idxr2, m16t)
                                else:
                                    idxr0 = T.reinterpret(T.simd.vadds(idx3t, T.int16(0), m16t), "uint16x128")
                                    idxr1 = T.reinterpret(T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128")
                                    idxr2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128")
                                    zold = T.simd.vdup(T.cast(0, dtype), dtype, m16t)
                                    if state_c256:
                                        T.simd.vscatter(zold, out_ub_flat[8 * ST_C], idxr0, m16t)
                                        T.simd.vscatter(zold, out_ub_flat[8 * ST_C + 384], idxr0, m16t)
                                        T.simd.vscatter(zold, out_ub_flat[8 * ST_C], idxr1, m16t)
                                        T.simd.vscatter(zold, out_ub_flat[8 * ST_C + 384], idxr1, m16t)
                                        sv0 = T.simd.vld(pack_in[0, 0])
                                        sv1 = T.simd.vld(pack_in[0, 128])
                                        T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr2, m16t)
                                        T.simd.vscatter(sv1, out_ub_flat[8 * ST_C + 384], idxr2, m16t)
                                    else:
                                        T.simd.vscatter(zold, out_ub_flat[8 * ST_C], idxr0, m16t)
                                        T.simd.vscatter(zold, out_ub_flat[8 * ST_C], idxr1, m16t)
                                        sv0 = T.simd.vld(pack_in[0, 0])
                                        T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr2, m16t)
                            T.ascend_set_flag("V_MTE2", 3)
                            T.ascend_set_flag("V_MTE3", 3)
                            T.ascend_wait_flag("V_MTE3", 3)
                            T.copy(out_ub_flat[8 * ST_C : 8 * ST_C + ST_ELEMS], State[st_s, st_ct * ST_ELEMS : (st_ct + 1) * ST_ELEMS], l2_cache_ctrl=4)
                            T.ascend_set_flag("MTE3_V", 3)
                        st_work = st_work + 56
                    T.ascend_pipe_barrier("PIPE_ALL")
                if initial and cross_flag > 0:
                    for st_kp in T.serial(ST_CAP):
                        st_work = rev_aiv + 56 * st_kp
                        if st_work < st_total:
                            st_s = st_work // NST
                            st_ct = st_work % NST
                            if batch <= 16:
                                st_beg = off_loc[st_s]
                                st_end = off_loc[st_s + 1]
                            else:
                                st_beg = Offsets[st_s]
                                st_end = Offsets[st_s + 1]
                            st_len = st_end - st_beg
                            if st_len > 0:
                                st_ch = st_ct * ST_C
                                T.ascend_wait_flag("V_MTE2", 3)
                                if st_len >= 3:
                                    T.copy(X[st_end - 3 : st_end, st_ch : st_ch + ST_C], pack_in[0:3, :], l2_cache_ctrl=0)
                                elif st_len == 2:
                                    T.copy(X[st_beg : st_beg + 2, st_ch : st_ch + ST_C], pack_in[0:2, :], l2_cache_ctrl=0)
                                    if HasInit[st_s]:
                                        T.copy(State[st_s, st_ct * ST_ELEMS : (st_ct + 1) * ST_ELEMS], out_ub_flat[3 * ST_C : 3 * ST_C + ST_ELEMS], l2_cache_ctrl=0)
                                    else:
                                        with T.SimdVF():
                                            m16z = T.simd.pset(16)
                                            zold = T.simd.vdup(T.cast(0, dtype), dtype, m16z)
                                            for zi in T.serial(ST_ELEMS // 128):
                                                T.simd.vsts(out_ub_flat[3 * ST_C + zi * 128], zold, m16z)
                                else:
                                    T.copy(X[st_beg : st_beg + 1, st_ch : st_ch + ST_C], pack_in[0:1, :], l2_cache_ctrl=0)
                                    if HasInit[st_s]:
                                        T.copy(State[st_s, st_ct * ST_ELEMS : (st_ct + 1) * ST_ELEMS], out_ub_flat[3 * ST_C : 3 * ST_C + ST_ELEMS], l2_cache_ctrl=0)
                                    else:
                                        with T.SimdVF():
                                            m16z = T.simd.pset(16)
                                            zold = T.simd.vdup(T.cast(0, dtype), dtype, m16z)
                                            for zi in T.serial(ST_ELEMS // 128):
                                                T.simd.vsts(out_ub_flat[3 * ST_C + zi * 128], zold, m16z)
                                T.ascend_set_flag("MTE2_V", 3)
                                T.ascend_wait_flag("MTE2_V", 3)
                                T.ascend_set_flag("V_S", 4)
                                T.ascend_wait_flag("V_S", 4)
                                with T.SimdVF():
                                    m16t = T.simd.pset(16)
                                    idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                    if st_len >= 3:
                                        for r in T.serial(3):
                                            idxr = T.reinterpret(T.simd.vadds(idx3t, T.cast(st_kp * ST_ELEMS + r, "int16"), m16t), "uint16x128")
                                            if state_c256:
                                                sv0 = T.simd.vld(pack_in[r, 0])
                                                sv1 = T.simd.vld(pack_in[r, 128])
                                                T.simd.vscatter(sv0, st_pack_ub[0, 0], idxr, m16t)
                                                T.simd.vscatter(sv1, st_pack_ub[0, 384], idxr, m16t)
                                            else:
                                                sv0 = T.simd.vld(pack_in[r, 0])
                                                T.simd.vscatter(sv0, st_pack_ub[0, 0], idxr, m16t)
                                    elif st_len == 2:
                                        idxr0 = T.reinterpret(T.simd.vadds(idx3t, T.int16(st_kp * ST_ELEMS), m16t), "uint16x128")
                                        idxr1 = T.reinterpret(T.simd.vadds(idx3t, T.int16(st_kp * ST_ELEMS + 1), m16t), "uint16x128")
                                        idxr2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(st_kp * ST_ELEMS + 2), m16t), "uint16x128")
                                        idxc2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128")
                                        if state_c256:
                                            gv0 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc2, m16t)
                                            gv1 = T.simd.vgather2(out_ub_flat[3 * ST_C + 384], idxc2, m16t)
                                            T.simd.vscatter(gv0, st_pack_ub[0, 0], idxr0, m16t)
                                            T.simd.vscatter(gv1, st_pack_ub[0, 384], idxr0, m16t)
                                            sv0 = T.simd.vld(pack_in[0, 0])
                                            sv1 = T.simd.vld(pack_in[0, 128])
                                            sv2 = T.simd.vld(pack_in[1, 0])
                                            sv3 = T.simd.vld(pack_in[1, 128])
                                            T.simd.vscatter(sv0, st_pack_ub[0, 0], idxr1, m16t)
                                            T.simd.vscatter(sv1, st_pack_ub[0, 384], idxr1, m16t)
                                            T.simd.vscatter(sv2, st_pack_ub[0, 0], idxr2, m16t)
                                            T.simd.vscatter(sv3, st_pack_ub[0, 384], idxr2, m16t)
                                        else:
                                            gv0 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc2, m16t)
                                            T.simd.vscatter(gv0, st_pack_ub[0, 0], idxr0, m16t)
                                            sv0 = T.simd.vld(pack_in[0, 0])
                                            sv1 = T.simd.vld(pack_in[1, 0])
                                            T.simd.vscatter(sv0, st_pack_ub[0, 0], idxr1, m16t)
                                            T.simd.vscatter(sv1, st_pack_ub[0, 0], idxr2, m16t)
                                    else:
                                        idxr0 = T.reinterpret(T.simd.vadds(idx3t, T.int16(st_kp * ST_ELEMS), m16t), "uint16x128")
                                        idxr1 = T.reinterpret(T.simd.vadds(idx3t, T.int16(st_kp * ST_ELEMS + 1), m16t), "uint16x128")
                                        idxr2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(st_kp * ST_ELEMS + 2), m16t), "uint16x128")
                                        idxc1 = T.reinterpret(T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128")
                                        idxc2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128")
                                        if state_c256:
                                            gv0 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc1, m16t)
                                            gv1 = T.simd.vgather2(out_ub_flat[3 * ST_C + 384], idxc1, m16t)
                                            gv2 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc2, m16t)
                                            gv3 = T.simd.vgather2(out_ub_flat[3 * ST_C + 384], idxc2, m16t)
                                            T.simd.vscatter(gv0, st_pack_ub[0, 0], idxr0, m16t)
                                            T.simd.vscatter(gv1, st_pack_ub[0, 384], idxr0, m16t)
                                            T.simd.vscatter(gv2, st_pack_ub[0, 0], idxr1, m16t)
                                            T.simd.vscatter(gv3, st_pack_ub[0, 384], idxr1, m16t)
                                            sv0 = T.simd.vld(pack_in[0, 0])
                                            sv1 = T.simd.vld(pack_in[0, 128])
                                            T.simd.vscatter(sv0, st_pack_ub[0, 0], idxr2, m16t)
                                            T.simd.vscatter(sv1, st_pack_ub[0, 384], idxr2, m16t)
                                        else:
                                            gv0 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc1, m16t)
                                            gv2 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc2, m16t)
                                            T.simd.vscatter(gv0, st_pack_ub[0, 0], idxr0, m16t)
                                            T.simd.vscatter(gv2, st_pack_ub[0, 0], idxr1, m16t)
                                            sv0 = T.simd.vld(pack_in[0, 0])
                                            T.simd.vscatter(sv0, st_pack_ub[0, 0], idxr2, m16t)
                                T.ascend_set_flag("V_MTE2", 3)
                    T.ascend_pipe_barrier("PIPE_ALL")

                for c in T.serial(Ctot):
                    s0 = c * Tok
                    t_lo = T.max(lo, s0) - s0
                    t_hi = T.min(hi, s0 + Tok) - s0
                    if t_lo < t_hi:
                        cur_s = 0
                        if has_bias:
                            T.ascend_wait_flag("V_MTE2", 5)
                            T.copy(
                                Bias[c * CTILE : (c + 1) * CTILE],
                                bias_dt, l2_cache_ctrl=0,
                            )
                            T.ascend_set_flag("MTE2_V", 5)
                            T.ascend_wait_flag("MTE2_V", 5)
                            with T.SimdVF():
                                full32b = T.simd.pset(32)
                                packed = T.simd.vld(bias_dt[0])
                                ev = T.simd.vcvt(packed, "float32", part=0)
                                od = T.simd.vcvt(packed, "float32", part=1)
                                blo, bhi = T.simd.vintlv(ev, od)
                                T.simd.vsts(bias_ub[0], blo, full32b)
                                T.simd.vsts(bias_ub[64], bhi, full32b)
                                T.simd.mem_bar("VST_VLD")
                            T.ascend_set_flag("V_MTE2", 5)
                        for tt in T.serial(t_lo, t_hi):
                            g = c * Tok + tt - lo
                            stage = g % 2
                            base_row = sid * AIV_ROWS
                            skip_e4 = 0
                            if batch <= 16:
                                if cur_s < batch:
                                    if off_loc[cur_s] == tt * M:
                                        if off_loc[cur_s + 1] - off_loc[cur_s] >= 3:
                                            skip_e4 = 1
                            run_e4 = 0
                            if (tt - t_lo) % SLOTS == 0 and tt > 0 and sid == 0 and skip_e4 == 0:
                                run_e4 = 1
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", stage)
                            for r in range(ROUNDS):
                                T.ascend_wait_flag("V_MTE2", r)
                                T.copy(
                                    WS[bx, stage, base_row + r * CHUNK : base_row + (r + 1) * CHUNK, :],
                                    in_ub[r, :, :], l2_cache_ctrl=0,
                                )
                                T.ascend_set_flag("MTE2_V", r)
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 2 + stage)
                            for r in range(ROUNDS):
                                T.ascend_wait_flag("MTE2_V", r)
                                T.ascend_wait_flag("MTE3_V", r)
                                with T.SimdVF():
                                    m32 = T.simd.pset(32)
                                    one = T.float32(1.0)
                                    for rr in T.serial(CHUNK):
                                        v0 = T.simd.vld(in_ub[r, rr, 0])
                                        v1 = T.simd.vld(in_ub[r, rr, 64])
                                        if has_bias:
                                            v0 = T.simd.vadd(v0, T.simd.vld(bias_ub[0]), m32)
                                            v1 = T.simd.vadd(v1, T.simd.vld(bias_ub[64]), m32)
                                        if silu:
                                            d0 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v0, m32), m32), one, m32)
                                            d1 = T.simd.vadds(T.simd.vexp(T.simd.vneg(v1, m32), m32), one, m32)
                                            v0 = T.simd.vdiv(v0, d0, m32, precision="ftz_true")
                                            v1 = T.simd.vdiv(v1, d1, m32, precision="ftz_true")
                                        o0 = T.simd.vcvt(v0, dtype, part=0, sat=False)
                                        o1 = T.simd.vcvt(v1, dtype, part=0, sat=False)
                                        T.simd.vsts(out_ub[r, rr, 0], o0, m32, dist="PK_B32", extent=64)
                                        T.simd.vsts(out_ub[r, rr, 64], o1, m32, dist="PK_B32", extent=64)
                                T.ascend_set_flag("V_MTE2", r)
                                T.ascend_set_flag("V_MTE3", r)
                                T.ascend_wait_flag("V_MTE3", r)
                                if (tt - t_lo) % SLOTS == 0:
                                    out_row = tt * M + base_row + r * CHUNK + 3
                                    if sid == 1 and r == 1:
                                        T.copy(
                                            out_ub[r, 0:61, :],
                                            Y[tt * M + 195 : tt * M + 256,
                                              c * CTILE : (c + 1) * CTILE],
                                            l2_cache_ctrl=4,
                                        )
                                    else:
                                        T.copy(
                                            out_ub[r, :, :],
                                            Y[out_row : out_row + CHUNK,
                                              c * CTILE : (c + 1) * CTILE],
                                            l2_cache_ctrl=4,
                                        )
                                else:
                                    out_row = tt * M + base_row + r * CHUNK
                                    T.copy(
                                        out_ub[r, :, :],
                                        Y[out_row : out_row + CHUNK,
                                          c * CTILE : (c + 1) * CTILE],
                                        l2_cache_ctrl=4,
                                    )
                                T.ascend_set_flag("MTE3_V", r)
                                if run_e4 == 1:
                                    T.ascend_set_flag("MTE3_V", 4 + r)
                            # E4.1 wrap: sid0 recomputes all 128 cols (race-free vs boundary)
                            if run_e4 == 1:
                                T.ascend_wait_flag("MTE3_V", 4)
                                T.ascend_wait_flag("MTE3_V", 5)
                                T.ascend_wait_flag("V_MTE2", 2)
                                T.copy(
                                    X[tt * M - 3 : tt * M + 3,
                                      c * CTILE : (c + 1) * CTILE],
                                    s_x, l2_cache_ctrl=0,
                                )
                                T.copy(
                                    W[c * CTILE : (c + 1) * CTILE, 0:4],
                                    s_w, l2_cache_ctrl=0,
                                )
                                T.ascend_set_flag("MTE2_V", 2)
                                T.ascend_wait_flag("MTE2_V", 2)
                                T.ascend_wait_flag("MTE3_V", 2)
                                with T.SimdVF():
                                    m16w = T.simd.pset(16)
                                    m32w = T.simd.pset(32)
                                    lane_w = T.simd.vci(0, "int16")
                                    widx = T.simd.vmuls(lane_w, T.int16(4), m16w)
                                    for kk in T.serial(4):
                                        idxk = T.reinterpret(
                                            T.simd.vadds(widx, T.cast(kk, "int16"), m16w),
                                            "uint16x128",
                                        )
                                        g0 = T.simd.vgather2(s_w[0, 0], idxk, m16w)
                                        lo0, hi0 = T.simd.vintlv(
                                            T.simd.vcvt(g0, "float32", part=0),
                                            T.simd.vcvt(g0, "float32", part=1),
                                        )
                                        T.simd.vsts(s_f[kk, 0], lo0, m32w)
                                        T.simd.vsts(s_f[kk, 64], hi0, m32w)
                                    for row in T.serial(6):
                                        pk = T.simd.vld(s_x[row, 0])
                                        lo, hi = T.simd.vintlv(
                                            T.simd.vcvt(pk, "float32", part=0),
                                            T.simd.vcvt(pk, "float32", part=1),
                                        )
                                        T.simd.vsts(s_f[4 + row, 0], lo, m32w)
                                        T.simd.vsts(s_f[4 + row, 64], hi, m32w)
                                    T.simd.mem_bar("VST_VLD")
                                    for q in T.serial(2):
                                        for rr in T.serial(3):
                                            a = T.simd.vmul(
                                                T.simd.vld(s_f[4 + rr, q * 64]),
                                                T.simd.vld(s_f[0, q * 64]),
                                                m32w,
                                            )
                                            a = T.simd.vadd(
                                                a,
                                                T.simd.vmul(
                                                    T.simd.vld(s_f[5 + rr, q * 64]),
                                                    T.simd.vld(s_f[1, q * 64]),
                                                    m32w,
                                                ),
                                                m32w,
                                            )
                                            a = T.simd.vadd(
                                                a,
                                                T.simd.vmul(
                                                    T.simd.vld(s_f[6 + rr, q * 64]),
                                                    T.simd.vld(s_f[2, q * 64]),
                                                    m32w,
                                                ),
                                                m32w,
                                            )
                                            a = T.simd.vadd(
                                                a,
                                                T.simd.vmul(
                                                    T.simd.vld(s_f[7 + rr, q * 64]),
                                                    T.simd.vld(s_f[3, q * 64]),
                                                    m32w,
                                                ),
                                                m32w,
                                            )
                                            if has_bias:
                                                a = T.simd.vadd(
                                                    a, T.simd.vld(bias_ub[q * 64]), m32w
                                                )
                                            if silu:
                                                den = T.simd.vadds(
                                                    T.simd.vexp(T.simd.vneg(a, m32w), m32w),
                                                    T.float32(1.0), m32w,
                                                )
                                                a = T.simd.vdiv(a, den, m32w, precision="ftz_true")
                                            T.simd.vsts(
                                                s_y[rr, q * 64],
                                                T.simd.vcvt(a, dtype, part=0, sat=False),
                                                m32w, dist="PK_B32", extent=64,
                                            )
                                T.ascend_set_flag("V_MTE2", 2)
                                T.ascend_set_flag("V_MTE3", 2)
                                T.ascend_wait_flag("V_MTE3", 2)
                                T.copy(
                                    s_y,
                                    Y[tt * M : tt * M + 3,
                                      c * CTILE : (c + 1) * CTILE],
                                    l2_cache_ctrl=4,
                                )
                                T.ascend_set_flag("MTE3_V", 2)
                            # ---- R5-A boundary outputs (sequence first <=3 tokens) ----
                            row_lo = T.if_then_else(
                                (tt - t_lo) % SLOTS == 0,
                                tt * M + T.if_then_else(sid == 0, T.int32(0), T.int32(131)),
                                tt * M + sid * AIV_ROWS,
                            )
                            row_hi = T.if_then_else(
                                (tt - t_lo) % SLOTS == 0,
                                tt * M + T.if_then_else(sid == 0, T.int32(131), T.int32(M)),
                                tt * M + (sid + 1) * AIV_ROWS,
                            )
                            lo_s = T.alloc_var("int32", init=0)
                            hi_s = T.alloc_var("int32", init=0)
                            mid_s = T.alloc_var("int32", init=0)
                            s_cur = T.alloc_var("int32", init=0)
                            bv_b = T.alloc_var("int32", init=0)
                            ev_b = T.alloc_var("int32", init=0)
                            cnt_b = T.alloc_var("int32", init=0)
                            init_f_b = T.alloc_var("float32", init=0.0)
                            init_use_state = T.alloc_var("int32", init=0)
                            next_cur = batch
                            if batch > 16:
                                lo_s = 0
                                hi_s = batch
                                while lo_s < hi_s:
                                    mid_s = (lo_s + hi_s) // 2
                                    if Offsets[mid_s] < row_lo - 2:
                                        lo_s = mid_s + 1
                                    else:
                                        hi_s = mid_s
                                s_cur = lo_s
                            else:
                                while cur_s < batch and off_loc[cur_s] + 2 < row_lo:
                                    cur_s = cur_s + 1
                                s_cur = cur_s
                            while s_cur < batch:
                                if batch <= 16:
                                    bv_b = off_loc[s_cur]
                                else:
                                    bv_b = Offsets[s_cur]
                                if bv_b >= row_hi:
                                    next_cur = s_cur
                                    s_cur = batch
                                else:
                                    if batch <= 16:
                                        ev_b = off_loc[s_cur + 1]
                                    else:
                                        ev_b = Offsets[s_cur + 1]
                                    if ev_b > bv_b:
                                        cnt_b = T.min(3, ev_b - bv_b)
                                        if bv_b + cnt_b > row_lo:
                                            T.ascend_pipe_barrier("PIPE_ALL")
                                            if initial:
                                                init_f_b = T.if_then_else(
                                                    HasInit[s_cur], T.float32(1.0), T.float32(0.0)
                                                )
                                                init_use_state = T.if_then_else(
                                                    HasInit[s_cur], T.int32(1), T.int32(0)
                                                )
                                            T.ascend_wait_flag("V_MTE2", 2)
                                            T.copy(
                                                W[c * CTILE : (c + 1) * CTILE, 0:4],
                                                s_w[0:CTILE, :], l2_cache_ctrl=0,
                                            )
                                            T.copy(
                                                X[bv_b : bv_b + cnt_b,
                                                  c * CTILE : (c + 1) * CTILE],
                                                s_x[0:cnt_b, :], l2_cache_ctrl=0,
                                            )
                                            if initial:
                                                if HasInit[s_cur]:
                                                    T.copy(
                                                        State[s_cur, c * CTILE * 3 : (c + 1) * CTILE * 3],
                                                        s_st, l2_cache_ctrl=0,
                                                    )
                                                if ev_b - bv_b >= 3:
                                                    T.copy(
                                                        X[ev_b - 3 : ev_b,
                                                          c * CTILE : (c + 1) * CTILE],
                                                        s_x[3:6, :], l2_cache_ctrl=0,
                                                    )
                                            T.ascend_set_flag("MTE2_V", 2)
                                            T.ascend_wait_flag("MTE2_V", 2)
                                            T.ascend_wait_flag("MTE3_V", 2)
                                            with T.SimdVF():
                                                m16b = T.simd.pset(16)
                                                m32b = T.simd.pset(32)
                                                lane_b = T.simd.vci(0, "int16")
                                                widx_b = T.simd.vmuls(lane_b, T.int16(4), m16b)
                                                for kk in T.serial(4):
                                                    idxk = T.reinterpret(
                                                        T.simd.vadds(widx_b, T.cast(kk, "int16"), m16b),
                                                        "uint16x128",
                                                    )
                                                    g0 = T.simd.vgather2(s_w[0, 0], idxk, m16b)
                                                    lo0, hi0 = T.simd.vintlv(
                                                        T.simd.vcvt(g0, "float32", part=0),
                                                        T.simd.vcvt(g0, "float32", part=1),
                                                    )
                                                    T.simd.vsts(s_f[kk, 0], lo0, m32b)
                                                    T.simd.vsts(s_f[kk, 64], hi0, m32b)
                                                for row in T.serial(3):
                                                    pk = T.simd.vld(s_x[row, 0])
                                                    lo, hi = T.simd.vintlv(
                                                        T.simd.vcvt(pk, "float32", part=0),
                                                        T.simd.vcvt(pk, "float32", part=1),
                                                    )
                                                    T.simd.vsts(s_f[4 + row, 0], lo, m32b)
                                                    T.simd.vsts(s_f[4 + row, 64], hi, m32b)
                                                z32b = T.simd.vdup(T.float32(0.0), "float32", m32b)
                                                flag32 = T.simd.vdup(
                                                    T.cast(init_use_state, "float32"),
                                                    "float32", m32b,
                                                )
                                                mask32 = T.simd.vcmps(
                                                    flag32, T.float32(0.5), m32b, op="gt"
                                                )
                                                idx3b = T.simd.vmuls(lane_b, T.int16(3), m16b)
                                                for col in T.serial(3):
                                                    idxc = T.reinterpret(
                                                        T.simd.vadds(idx3b, T.cast(col, "int16"), m16b),
                                                        "uint16x128",
                                                    )
                                                    g0 = T.simd.vgather2(s_st[0], idxc, m16b)
                                                    lo0, hi0 = T.simd.vintlv(
                                                        T.simd.vcvt(g0, "float32", part=0),
                                                        T.simd.vcvt(g0, "float32", part=1),
                                                    )
                                                    T.simd.vsts(
                                                        s_f[7 + col, 0],
                                                        T.simd.vsel(lo0, z32b, mask32), m32b,
                                                    )
                                                    T.simd.vsts(
                                                        s_f[7 + col, 64],
                                                        T.simd.vsel(hi0, z32b, mask32), m32b,
                                                    )
                                                T.simd.mem_bar("VST_VLD")
                                                for q in T.serial(2):
                                                    p0 = T.simd.vld(s_f[7, q * 64])
                                                    p1 = T.simd.vld(s_f[8, q * 64])
                                                    p2 = T.simd.vld(s_f[9, q * 64])
                                                    x0 = T.simd.vld(s_f[4, q * 64])
                                                    x1 = T.simd.vld(s_f[5, q * 64])
                                                    x2 = T.simd.vld(s_f[6, q * 64])
                                                    w0 = T.simd.vld(s_f[0, q * 64])
                                                    w1 = T.simd.vld(s_f[1, q * 64])
                                                    w2 = T.simd.vld(s_f[2, q * 64])
                                                    w3 = T.simd.vld(s_f[3, q * 64])
                                                    if has_bias:
                                                        bias_v = T.simd.vld(bias_ub[q * 64])
                                                    else:
                                                        bias_v = T.simd.vdup(T.float32(0.0), "float32", m32b)
                                                    a0 = T.simd.vadd(bias_v, T.simd.vmul(p0, w0, m32b), m32b)
                                                    a0 = T.simd.vadd(a0, T.simd.vmul(p1, w1, m32b), m32b)
                                                    a0 = T.simd.vadd(a0, T.simd.vmul(p2, w2, m32b), m32b)
                                                    a0 = T.simd.vadd(a0, T.simd.vmul(x0, w3, m32b), m32b)
                                                    a1 = T.simd.vadd(bias_v, T.simd.vmul(p1, w0, m32b), m32b)
                                                    a1 = T.simd.vadd(a1, T.simd.vmul(p2, w1, m32b), m32b)
                                                    a1 = T.simd.vadd(a1, T.simd.vmul(x0, w2, m32b), m32b)
                                                    a1 = T.simd.vadd(a1, T.simd.vmul(x1, w3, m32b), m32b)
                                                    a2 = T.simd.vadd(bias_v, T.simd.vmul(p2, w0, m32b), m32b)
                                                    a2 = T.simd.vadd(a2, T.simd.vmul(x0, w1, m32b), m32b)
                                                    a2 = T.simd.vadd(a2, T.simd.vmul(x1, w2, m32b), m32b)
                                                    a2 = T.simd.vadd(a2, T.simd.vmul(x2, w3, m32b), m32b)
                                                    if silu:
                                                        d0 = T.simd.vadds(
                                                            T.simd.vexp(T.simd.vneg(a0, m32b), m32b),
                                                            T.float32(1.0), m32b,
                                                        )
                                                        a0 = T.simd.vdiv(a0, d0, m32b, precision="ftz_true")
                                                        d1 = T.simd.vadds(
                                                            T.simd.vexp(T.simd.vneg(a1, m32b), m32b),
                                                            T.float32(1.0), m32b,
                                                        )
                                                        a1 = T.simd.vdiv(a1, d1, m32b, precision="ftz_true")
                                                        d2 = T.simd.vadds(
                                                            T.simd.vexp(T.simd.vneg(a2, m32b), m32b),
                                                            T.float32(1.0), m32b,
                                                        )
                                                        a2 = T.simd.vdiv(a2, d2, m32b, precision="ftz_true")
                                                    T.simd.vsts(
                                                        s_y[0, q * 64],
                                                        T.simd.vcvt(a0, dtype, part=0, sat=False),
                                                        m32b, dist="PK_B32", extent=64,
                                                    )
                                                    T.simd.vsts(
                                                        s_y[1, q * 64],
                                                        T.simd.vcvt(a1, dtype, part=0, sat=False),
                                                        m32b, dist="PK_B32", extent=64,
                                                    )
                                                    T.simd.vsts(
                                                        s_y[2, q * 64],
                                                        T.simd.vcvt(a2, dtype, part=0, sat=False),
                                                        m32b, dist="PK_B32", extent=64,
                                                    )
                                            if initial and cross_flag == 0 and bv_b >= row_lo and bv_b < row_hi:
                                                if ev_b - bv_b >= 3:
                                                    with T.SimdVF():
                                                        m16s = T.simd.pset(16)
                                                        idx3s = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16s)
                                                        for r in T.serial(3):
                                                            idxr = T.reinterpret(
                                                                T.simd.vadds(idx3s, T.cast(r, "int16"), m16s),
                                                                "uint16x128",
                                                            )
                                                            sv = T.simd.vld(s_x[3 + r, 0])
                                                            T.simd.vscatter(sv, st_out[0], idxr, m16s)
                                                elif ev_b - bv_b == 2:
                                                    with T.SimdVF():
                                                        m16s = T.simd.pset(16)
                                                        idx3s = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16s)
                                                        idxr0 = T.reinterpret(T.simd.vadds(idx3s, T.int16(0), m16s), "uint16x128")
                                                        idxr1 = T.reinterpret(T.simd.vadds(idx3s, T.int16(1), m16s), "uint16x128")
                                                        idxr2 = T.reinterpret(T.simd.vadds(idx3s, T.int16(2), m16s), "uint16x128")
                                                        idxc2 = T.reinterpret(T.simd.vadds(idx3s, T.int16(2), m16s), "uint16x128")
                                                        zold = T.simd.vdup(T.cast(0, dtype), dtype, m16s)
                                                        flag16 = T.simd.vdup(
                                                            T.cast(init_use_state, "int16"),
                                                            "int16", m16s,
                                                        )
                                                        mask16 = T.simd.vcmps(
                                                            flag16, T.int16(0), m16s, op="gt"
                                                        )
                                                        gv0 = T.simd.vgather2(s_st[0], idxc2, m16s)
                                                        T.simd.vscatter(
                                                            T.simd.vsel(gv0, zold, mask16),
                                                            st_out[0], idxr0, m16s,
                                                        )
                                                        sv0 = T.simd.vld(s_x[0, 0])
                                                        sv1 = T.simd.vld(s_x[1, 0])
                                                        T.simd.vscatter(sv0, st_out[0], idxr1, m16s)
                                                        T.simd.vscatter(sv1, st_out[0], idxr2, m16s)
                                                else:
                                                    with T.SimdVF():
                                                        m16s = T.simd.pset(16)
                                                        idx3s = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16s)
                                                        idxr0 = T.reinterpret(T.simd.vadds(idx3s, T.int16(0), m16s), "uint16x128")
                                                        idxr1 = T.reinterpret(T.simd.vadds(idx3s, T.int16(1), m16s), "uint16x128")
                                                        idxr2 = T.reinterpret(T.simd.vadds(idx3s, T.int16(2), m16s), "uint16x128")
                                                        idxc1 = T.reinterpret(T.simd.vadds(idx3s, T.int16(1), m16s), "uint16x128")
                                                        idxc2 = T.reinterpret(T.simd.vadds(idx3s, T.int16(2), m16s), "uint16x128")
                                                        zold = T.simd.vdup(T.cast(0, dtype), dtype, m16s)
                                                        flag16 = T.simd.vdup(
                                                            T.cast(init_use_state, "int16"),
                                                            "int16", m16s,
                                                        )
                                                        mask16 = T.simd.vcmps(
                                                            flag16, T.int16(0), m16s, op="gt"
                                                        )
                                                        gv0 = T.simd.vgather2(s_st[0], idxc1, m16s)
                                                        gv2 = T.simd.vgather2(s_st[0], idxc2, m16s)
                                                        T.simd.vscatter(
                                                            T.simd.vsel(gv0, zold, mask16),
                                                            st_out[0], idxr0, m16s,
                                                        )
                                                        T.simd.vscatter(
                                                            T.simd.vsel(gv2, zold, mask16),
                                                            st_out[0], idxr1, m16s,
                                                        )
                                                        sv0 = T.simd.vld(s_x[0, 0])
                                                        T.simd.vscatter(sv0, st_out[0], idxr2, m16s)
                                            T.ascend_set_flag("V_MTE2", 2)
                                            T.ascend_set_flag("V_MTE3", 2)
                                            T.ascend_wait_flag("V_MTE3", 2)
                                            for rr in range(3):
                                                if (
                                                    rr < cnt_b
                                                    and bv_b + rr >= row_lo
                                                    and bv_b + rr < row_hi
                                                ):
                                                    T.copy(
                                                        s_y[rr : rr + 1, :],
                                                        Y[bv_b + rr : bv_b + rr + 1,
                                                          c * CTILE : (c + 1) * CTILE],
                                                        l2_cache_ctrl=4,
                                                    )
                                            if initial and cross_flag == 0 and bv_b >= row_lo and bv_b < row_hi:
                                                T.copy(
                                                    st_out,
                                                    State[s_cur, c * CTILE * 3 : (c + 1) * CTILE * 3],
                                                    l2_cache_ctrl=4,
                                                )
                                            T.ascend_set_flag("MTE3_V", 2)
                                    s_cur = s_cur + 1
                            if batch <= 16:
                                cur_s = next_cur

                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("V_MTE2", 1)
                T.ascend_wait_flag("V_MTE2", 2)
                T.ascend_wait_flag("V_MTE2", 5)
                T.ascend_wait_flag("MTE3_V", 2)
                T.ascend_pipe_barrier("PIPE_ALL")
                # R10-A: post-main State writeback (initial=True: UB->GM only after global barrier)
                if initial and cross_flag > 0:
                    T.call_extern("void", "tl_sync_all_aiv")
                    for st_kw in T.serial(ST_CAP):
                        st_work = rev_aiv + 56 * st_kw
                        if st_work < st_total:
                            st_s = st_work // NST
                            st_ct = st_work % NST
                            if batch <= 16:
                                st_beg = off_loc[st_s]
                                st_end = off_loc[st_s + 1]
                            else:
                                st_beg = Offsets[st_s]
                                st_end = Offsets[st_s + 1]
                            st_len = st_end - st_beg
                            if st_len > 0:
                                T.ascend_wait_flag("MTE3_V", 3)
                                T.copy(st_pack_ub[st_kw, :], State[st_s, st_ct * ST_ELEMS : (st_ct + 1) * ST_ELEMS], l2_cache_ctrl=4)
                                T.ascend_set_flag("MTE3_V", 3)
                    # overflow k >= ST_CAP fallback (safe conventional pack after barrier)
                    st_work = rev_aiv + 56 * ST_CAP
                    while st_work < st_total:
                        st_s = st_work // NST
                        st_ct = st_work % NST
                        if batch <= 16:
                            st_beg = off_loc[st_s]
                            st_end = off_loc[st_s + 1]
                        else:
                            st_beg = Offsets[st_s]
                            st_end = Offsets[st_s + 1]
                        st_len = st_end - st_beg
                        if st_len > 0:
                            st_ch = st_ct * ST_C
                            T.ascend_wait_flag("V_MTE2", 3)
                            if st_len >= 3:
                                T.copy(X[st_end - 3 : st_end, st_ch : st_ch + ST_C], pack_in[0:3, :], l2_cache_ctrl=0)
                            elif st_len == 2:
                                T.copy(X[st_beg : st_beg + 2, st_ch : st_ch + ST_C], pack_in[0:2, :], l2_cache_ctrl=0)
                                if HasInit[st_s]:
                                    T.copy(State[st_s, st_ct * ST_ELEMS : (st_ct + 1) * ST_ELEMS], out_ub_flat[3 * ST_C : 3 * ST_C + ST_ELEMS], l2_cache_ctrl=0)
                                else:
                                    with T.SimdVF():
                                        m16z = T.simd.pset(16)
                                        zold = T.simd.vdup(T.cast(0, dtype), dtype, m16z)
                                        for zi in T.serial(ST_ELEMS // 128):
                                            T.simd.vsts(out_ub_flat[3 * ST_C + zi * 128], zold, m16z)
                                        T.simd.mem_bar("VST_VLD")
                            else:
                                T.copy(X[st_beg : st_beg + 1, st_ch : st_ch + ST_C], pack_in[0:1, :], l2_cache_ctrl=0)
                                if HasInit[st_s]:
                                    T.copy(State[st_s, st_ct * ST_ELEMS : (st_ct + 1) * ST_ELEMS], out_ub_flat[3 * ST_C : 3 * ST_C + ST_ELEMS], l2_cache_ctrl=0)
                                else:
                                    with T.SimdVF():
                                        m16z = T.simd.pset(16)
                                        zold = T.simd.vdup(T.cast(0, dtype), dtype, m16z)
                                        for zi in T.serial(ST_ELEMS // 128):
                                            T.simd.vsts(out_ub_flat[3 * ST_C + zi * 128], zold, m16z)
                                        T.simd.mem_bar("VST_VLD")
                            T.ascend_set_flag("MTE2_V", 3)
                            T.ascend_wait_flag("MTE2_V", 3)
                            T.ascend_wait_flag("MTE3_V", 3)
                            with T.SimdVF():
                                m16t = T.simd.pset(16)
                                idx3t = T.simd.vmuls(T.simd.vci(0, "int16"), T.int16(3), m16t)
                                if st_len >= 3:
                                    for r in T.serial(3):
                                        idxr = T.reinterpret(T.simd.vadds(idx3t, T.cast(r, "int16"), m16t), "uint16x128")
                                        if state_c256:
                                            sv0 = T.simd.vld(pack_in[r, 0])
                                            sv1 = T.simd.vld(pack_in[r, 128])
                                            T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr, m16t)
                                            T.simd.vscatter(sv1, out_ub_flat[8 * ST_C + 384], idxr, m16t)
                                        else:
                                            sv0 = T.simd.vld(pack_in[r, 0])
                                            T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr, m16t)
                                elif st_len == 2:
                                    idxr0 = T.reinterpret(T.simd.vadds(idx3t, T.int16(0), m16t), "uint16x128")
                                    idxr1 = T.reinterpret(T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128")
                                    idxr2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128")
                                    idxc2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128")
                                    if state_c256:
                                        gv0 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc2, m16t)
                                        gv1 = T.simd.vgather2(out_ub_flat[3 * ST_C + 384], idxc2, m16t)
                                        T.simd.vscatter(gv0, out_ub_flat[8 * ST_C], idxr0, m16t)
                                        T.simd.vscatter(gv1, out_ub_flat[8 * ST_C + 384], idxr0, m16t)
                                        sv0 = T.simd.vld(pack_in[0, 0])
                                        sv1 = T.simd.vld(pack_in[0, 128])
                                        sv2 = T.simd.vld(pack_in[1, 0])
                                        sv3 = T.simd.vld(pack_in[1, 128])
                                        T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr1, m16t)
                                        T.simd.vscatter(sv1, out_ub_flat[8 * ST_C + 384], idxr1, m16t)
                                        T.simd.vscatter(sv2, out_ub_flat[8 * ST_C], idxr2, m16t)
                                        T.simd.vscatter(sv3, out_ub_flat[8 * ST_C + 384], idxr2, m16t)
                                    else:
                                        gv0 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc2, m16t)
                                        T.simd.vscatter(gv0, out_ub_flat[8 * ST_C], idxr0, m16t)
                                        sv0 = T.simd.vld(pack_in[0, 0])
                                        sv1 = T.simd.vld(pack_in[1, 0])
                                        T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr1, m16t)
                                        T.simd.vscatter(sv1, out_ub_flat[8 * ST_C], idxr2, m16t)
                                else:
                                    idxr0 = T.reinterpret(T.simd.vadds(idx3t, T.int16(0), m16t), "uint16x128")
                                    idxr1 = T.reinterpret(T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128")
                                    idxr2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128")
                                    idxc1 = T.reinterpret(T.simd.vadds(idx3t, T.int16(1), m16t), "uint16x128")
                                    idxc2 = T.reinterpret(T.simd.vadds(idx3t, T.int16(2), m16t), "uint16x128")
                                    if state_c256:
                                        gv0 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc1, m16t)
                                        gv1 = T.simd.vgather2(out_ub_flat[3 * ST_C + 384], idxc1, m16t)
                                        gv2 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc2, m16t)
                                        gv3 = T.simd.vgather2(out_ub_flat[3 * ST_C + 384], idxc2, m16t)
                                        T.simd.vscatter(gv0, out_ub_flat[8 * ST_C], idxr0, m16t)
                                        T.simd.vscatter(gv1, out_ub_flat[8 * ST_C + 384], idxr0, m16t)
                                        T.simd.vscatter(gv2, out_ub_flat[8 * ST_C], idxr1, m16t)
                                        T.simd.vscatter(gv3, out_ub_flat[8 * ST_C + 384], idxr1, m16t)
                                        sv0 = T.simd.vld(pack_in[0, 0])
                                        sv1 = T.simd.vld(pack_in[0, 128])
                                        T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr2, m16t)
                                        T.simd.vscatter(sv1, out_ub_flat[8 * ST_C + 384], idxr2, m16t)
                                    else:
                                        gv0 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc1, m16t)
                                        gv2 = T.simd.vgather2(out_ub_flat[3 * ST_C], idxc2, m16t)
                                        T.simd.vscatter(gv0, out_ub_flat[8 * ST_C], idxr0, m16t)
                                        T.simd.vscatter(gv2, out_ub_flat[8 * ST_C], idxr1, m16t)
                                        sv0 = T.simd.vld(pack_in[0, 0])
                                        T.simd.vscatter(sv0, out_ub_flat[8 * ST_C], idxr2, m16t)
                            T.ascend_set_flag("V_MTE2", 3)
                            T.ascend_set_flag("V_MTE3", 3)
                            T.ascend_wait_flag("V_MTE3", 3)
                            T.copy(out_ub_flat[8 * ST_C : 8 * ST_C + ST_ELEMS], State[st_s, st_ct * ST_ELEMS : (st_ct + 1) * ST_ELEMS], l2_cache_ctrl=4)
                            T.ascend_set_flag("MTE3_V", 3)
                        st_work = st_work + 56
                T.ascend_wait_flag("V_MTE2", 3)
                T.ascend_wait_flag("MTE3_V", 3)
                T.ascend_pipe_barrier("PIPE_ALL")

            T.ascend_pipe_barrier("PIPE_ALL")

    return tilelang.compile(
        main, target="ascend", out_idx=[5],
        pass_configs={"tl.enable_auto_schedule": False},
    )


@functools.lru_cache(maxsize=32)
def _build_w_diag_simd(dim, dtype, blocks=56):
    Gtot = dim // 32
    MAXG = (Gtot + blocks - 1) // blocks

    @T.prim_func
    def main(
        W: T.Tensor((dim, 4), dtype),
        Wd2: T.Tensor((4 * dim, 32), dtype),
    ):
        with T.Kernel(blocks) as bx:
            w_small = T.alloc_shared((MAXG * 32, 4), dtype)
            w_diag = T.alloc_shared((MAXG * 128, 32), dtype)
            z_view = T.view(w_diag, (MAXG * 32, 128), dtype)
            base = Gtot // blocks
            rem = Gtot % blocks
            lo = bx * base + T.min(bx, rem)
            count = base + T.min(bx + 1, rem) - T.min(bx, rem)
            T.copy(
                W[lo * 32 : (lo + count) * 32, 0:4],
                w_small[0 : count * 32, 0:4],
                l2_cache_ctrl=0,
            )
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                m16z = T.simd.pset(16)
                zvec = T.simd.vdup(T.cast(0, dtype), dtype, m16z)
                for zi in T.serial(MAXG * 32):
                    T.simd.vsts(z_view[zi, 0], zvec, m16z)
            with T.SimdVF():
                m16g = T.simd.pset(16)
                lanes = T.simd.vci(0, "int16")
                kk_i = T.simd.vshrs(lanes, T.int16(5), m16g)
                ii_i = T.simd.vsub(
                    lanes, T.simd.vshls(kk_i, T.int16(5), m16g), m16g
                )
                src_base = T.simd.vmuls(ii_i, T.int16(4), m16g)
                gidx = T.reinterpret(
                    T.simd.vadd(src_base, kk_i, m16g), "uint16x128"
                )
                dst = T.simd.vadd(
                    T.simd.vmuls(kk_i, T.int16(1024), m16g),
                    T.simd.vmuls(ii_i, T.int16(33), m16g),
                    m16g,
                )
                sidx = T.reinterpret(dst, "uint16x128")
                for step in T.serial(MAXG):
                    gv = T.simd.vgather2(w_small[step * 32, 0], gidx, m16g)
                    T.simd.vscatter(gv, w_diag[step * 128, 0], sidx, m16g)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(
                w_diag[0 : count * 128, 0:32],
                Wd2[lo * 128 : (lo + count) * 128, 0:32],
                l2_cache_ctrl=0,
            )
            T.ascend_pipe_barrier("PIPE_ALL")

    return tilelang.compile(
        main, target="ascend", out_idx=[],
        pass_configs={"tl.enable_auto_schedule": False},
    )


@functools.lru_cache(maxsize=32)
def _finish_state_simd(dim, dtype, has_bias, initial, silu, blocks=56):
    Ctot = dim // 256
    total = T.dynamic("total")
    batch = T.dynamic("batch")
    total_items = batch * Ctot

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        W: T.Tensor((dim, 4), dtype),
        State: T.Tensor((batch, dim, 3), dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        Bias: T.Tensor((dim,), dtype),
        Initial: T.Tensor((batch,), "bool"),
        Y: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(blocks) as bx:
            w_dt = T.alloc_shared((256, 4), dtype)
            w_f32 = T.alloc_shared((4, 256), "float32")
            bias_dt = T.alloc_shared((256,), dtype)
            bias_f32 = T.alloc_shared((256,), "float32")
            state_dt = T.alloc_shared((256, 3), dtype)
            h_f32 = T.alloc_shared((3, 256), "float32")
            xf_dt = T.alloc_shared((3, 256), dtype)
            xf_f32 = T.alloc_shared((3, 256), "float32")
            xl_dt = T.alloc_shared((3, 256), dtype)
            y_dt = T.alloc_shared((3, 256), dtype)
            st_row_dt = T.alloc_shared((3, 256), dtype)
            st_out_dt = T.alloc_shared((256, 3), dtype)

            base = total_items // blocks
            rem = total_items % blocks
            lo = bx * base + T.min(bx, rem)
            count = base + T.min(bx + 1, rem) - T.min(bx, rem)
            cached_c = T.alloc_var("int32", init=-1)
            c_v = T.alloc_var("int32")
            s_v = T.alloc_var("int32")
            begin_v = T.alloc_var("int32")
            end_v = T.alloc_var("int32")
            len_v = T.alloc_var("int32")

            T.assume(batch > 0)
            T.assume(total > 0)
            T.ascend_set_flag("V_MTE2", 0)
            T.ascend_set_flag("V_MTE2", 3)
            T.ascend_set_flag("MTE3_V", 0)

            for step in T.serial(count):
                item = lo + step
                c_v = item // batch
                s_v = item % batch
                T.assume(c_v >= 0)
                T.assume(c_v < Ctot)
                T.assume(s_v >= 0)
                T.assume(s_v < batch)
                if c_v != cached_c:
                    T.ascend_wait_flag("V_MTE2", 3)
                    T.copy(W[c_v * 256 : (c_v + 1) * 256, 0:4], w_dt, l2_cache_ctrl=0)
                    if has_bias:
                        T.copy(Bias[c_v * 256 : (c_v + 1) * 256], bias_dt, l2_cache_ctrl=0)
                    T.ascend_set_flag("MTE2_V", 1)
                    T.ascend_wait_flag("MTE2_V", 1)
                    with T.SimdVF():
                        m16w = T.simd.pset(16)
                        m32w = T.simd.pset(32)
                        lane_w = T.simd.vci(0, "int16")
                        widx = T.simd.vmuls(lane_w, T.int16(4), m16w)
                        for kk in T.serial(4):
                            idxk = T.reinterpret(
                                T.simd.vadds(widx, T.cast(kk, "int16"), m16w),
                                "uint16x128",
                            )
                            g0 = T.simd.vgather2(w_dt[0, 0], idxk, m16w)
                            g1 = T.simd.vgather2(w_dt[128, 0], idxk, m16w)
                            lo0, hi0 = T.simd.vintlv(
                                T.simd.vcvt(g0, "float32", part=0),
                                T.simd.vcvt(g0, "float32", part=1),
                            )
                            lo1, hi1 = T.simd.vintlv(
                                T.simd.vcvt(g1, "float32", part=0),
                                T.simd.vcvt(g1, "float32", part=1),
                            )
                            T.simd.vsts(w_f32[kk, 0], lo0, m32w)
                            T.simd.vsts(w_f32[kk, 64], hi0, m32w)
                            T.simd.vsts(w_f32[kk, 128], lo1, m32w)
                            T.simd.vsts(w_f32[kk, 192], hi1, m32w)
                        if has_bias:
                            for q in T.serial(2):
                                packed = T.simd.vld(bias_dt[q * 128])
                                blo, bhi = T.simd.vintlv(
                                    T.simd.vcvt(packed, "float32", part=0),
                                    T.simd.vcvt(packed, "float32", part=1),
                                )
                                T.simd.vsts(bias_f32[q * 128], blo, m32w)
                                T.simd.vsts(bias_f32[q * 128 + 64], bhi, m32w)
                    T.ascend_set_flag("V_MTE2", 3)
                    cached_c = c_v

                begin_v = Offsets[s_v]
                end_v = Offsets[s_v + 1]
                len_v = end_v - begin_v
                if len_v > 0:
                    init_f = T.float32(0.0)
                    if initial:
                        init_f = T.if_then_else(Initial[s_v], T.float32(1.0), T.float32(0.0))
                    cnt = T.min(3, len_v)
                    T.ascend_wait_flag("V_MTE2", 0)
                    if initial:
                        T.copy(State[s_v, c_v * 256 : (c_v + 1) * 256, 0:3], state_dt, l2_cache_ctrl=0)
                    T.copy(X[begin_v : begin_v + cnt, c_v * 256 : (c_v + 1) * 256], xf_dt[0:cnt, :], l2_cache_ctrl=0)
                    T.copy(X[end_v - cnt : end_v, c_v * 256 : (c_v + 1) * 256], xl_dt[0:cnt, :], l2_cache_ctrl=0)
                    T.ascend_set_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE3_V", 0)
                    with T.SimdVF():
                        m16 = T.simd.pset(16)
                        m32 = T.simd.pset(32)
                        zero32 = T.simd.vdup(T.float32(0.0), "float32", m32)
                        one32 = T.float32(1.0)
                        lane = T.simd.vci(0, "int16")
                        idx3 = T.simd.vmuls(lane, T.int16(3), m16)
                        # history h_f32 [3, 256]
                        if initial:
                            for col in T.serial(3):
                                idxc = T.reinterpret(
                                    T.simd.vadds(idx3, T.cast(col, "int16"), m16),
                                    "uint16x128",
                                )
                                g0 = T.simd.vgather2(state_dt[0, 0], idxc, m16)
                                g1 = T.simd.vgather2(state_dt[128, 0], idxc, m16)
                                lo0, hi0 = T.simd.vintlv(
                                    T.simd.vcvt(g0, "float32", part=0),
                                    T.simd.vcvt(g0, "float32", part=1),
                                )
                                lo1, hi1 = T.simd.vintlv(
                                    T.simd.vcvt(g1, "float32", part=0),
                                    T.simd.vcvt(g1, "float32", part=1),
                                )
                                T.simd.vsts(h_f32[col, 0], T.simd.vmuls(lo0, init_f, m32), m32)
                                T.simd.vsts(h_f32[col, 64], T.simd.vmuls(hi0, init_f, m32), m32)
                                T.simd.vsts(h_f32[col, 128], T.simd.vmuls(lo1, init_f, m32), m32)
                                T.simd.vsts(h_f32[col, 192], T.simd.vmuls(hi1, init_f, m32), m32)
                        else:
                            for col in T.serial(3):
                                for q in T.serial(4):
                                    T.simd.vsts(h_f32[col, q * 64], zero32, m32)
                        # widen X first rows
                        for row in T.serial(3):
                            for hfh in T.serial(2):
                                pk = T.simd.vld(xf_dt[row, hfh * 128])
                                lo, hi = T.simd.vintlv(
                                    T.simd.vcvt(pk, "float32", part=0),
                                    T.simd.vcvt(pk, "float32", part=1),
                                )
                                T.simd.vsts(xf_f32[row, hfh * 128], lo, m32)
                                T.simd.vsts(xf_f32[row, hfh * 128 + 64], hi, m32)
                        T.simd.mem_bar("VST_VLD")
                        # boundary outputs b=0..2
                        for q in T.serial(4):
                            w0 = T.simd.vld(w_f32[0, q * 64])
                            w1 = T.simd.vld(w_f32[1, q * 64])
                            w2 = T.simd.vld(w_f32[2, q * 64])
                            w3 = T.simd.vld(w_f32[3, q * 64])
                            p0 = T.simd.vld(h_f32[0, q * 64])
                            p1 = T.simd.vld(h_f32[1, q * 64])
                            p2 = T.simd.vld(h_f32[2, q * 64])
                            p3 = T.simd.vld(xf_f32[0, q * 64])
                            p4 = T.simd.vld(xf_f32[1, q * 64])
                            p5 = T.simd.vld(xf_f32[2, q * 64])
                            if has_bias:
                                bv = T.simd.vld(bias_f32[q * 64])
                            else:
                                bv = zero32
                            a0 = T.simd.vadd(bv, T.simd.vmul(p0, w0, m32), m32)
                            a0 = T.simd.vadd(a0, T.simd.vmul(p1, w1, m32), m32)
                            a0 = T.simd.vadd(a0, T.simd.vmul(p2, w2, m32), m32)
                            a0 = T.simd.vadd(a0, T.simd.vmul(p3, w3, m32), m32)
                            a1 = T.simd.vadd(bv, T.simd.vmul(p1, w0, m32), m32)
                            a1 = T.simd.vadd(a1, T.simd.vmul(p2, w1, m32), m32)
                            a1 = T.simd.vadd(a1, T.simd.vmul(p3, w2, m32), m32)
                            a1 = T.simd.vadd(a1, T.simd.vmul(p4, w3, m32), m32)
                            a2 = T.simd.vadd(bv, T.simd.vmul(p2, w0, m32), m32)
                            a2 = T.simd.vadd(a2, T.simd.vmul(p3, w1, m32), m32)
                            a2 = T.simd.vadd(a2, T.simd.vmul(p4, w2, m32), m32)
                            a2 = T.simd.vadd(a2, T.simd.vmul(p5, w3, m32), m32)
                            if silu:
                                d0 = T.simd.vadds(T.simd.vexp(T.simd.vneg(a0, m32), m32), one32, m32)
                                a0 = T.simd.vdiv(a0, d0, m32, precision="ftz_true")
                                d1 = T.simd.vadds(T.simd.vexp(T.simd.vneg(a1, m32), m32), one32, m32)
                                a1 = T.simd.vdiv(a1, d1, m32, precision="ftz_true")
                                d2 = T.simd.vadds(T.simd.vexp(T.simd.vneg(a2, m32), m32), one32, m32)
                                a2 = T.simd.vdiv(a2, d2, m32, precision="ftz_true")
                            T.simd.vsts(y_dt[0, q * 64], T.simd.vcvt(a0, dtype, part=0, sat=False), m32, dist="PK_B32", extent=64)
                            T.simd.vsts(y_dt[1, q * 64], T.simd.vcvt(a1, dtype, part=0, sat=False), m32, dist="PK_B32", extent=64)
                            T.simd.vsts(y_dt[2, q * 64], T.simd.vcvt(a2, dtype, part=0, sat=False), m32, dist="PK_B32", extent=64)
                        # new state rows -> st_out_dt [256, 3]
                        if len_v >= 3:
                            for r in T.serial(3):
                                idxr = T.reinterpret(
                                    T.simd.vadds(idx3, T.cast(r, "int16"), m16),
                                    "uint16x128",
                                )
                                for hfh in T.serial(2):
                                    sv = T.simd.vld(xl_dt[r, hfh * 128])
                                    T.simd.vscatter(sv, st_out_dt[hfh * 128, 0], idxr, m16)
                        else:
                            for q in T.serial(4):
                                r0 = T.simd.alloc_local((1,), "float32")
                                r1 = T.simd.alloc_local((1,), "float32")
                                r2 = T.simd.alloc_local((1,), "float32")
                                if len_v == 2:
                                    r0[0] = T.simd.vld(h_f32[2, q * 64])
                                    r1[0] = T.simd.vld(xf_f32[0, q * 64])
                                    r2[0] = T.simd.vld(xf_f32[1, q * 64])
                                else:
                                    r0[0] = T.simd.vld(h_f32[1, q * 64])
                                    r1[0] = T.simd.vld(h_f32[2, q * 64])
                                    r2[0] = T.simd.vld(xf_f32[0, q * 64])
                                T.simd.vsts(st_row_dt[0, q * 64], T.simd.vcvt(r0[0], dtype, part=0, sat=False), m32, dist="PK_B32", extent=64)
                                T.simd.vsts(st_row_dt[1, q * 64], T.simd.vcvt(r1[0], dtype, part=0, sat=False), m32, dist="PK_B32", extent=64)
                                T.simd.vsts(st_row_dt[2, q * 64], T.simd.vcvt(r2[0], dtype, part=0, sat=False), m32, dist="PK_B32", extent=64)
                            T.simd.mem_bar("VST_VLD")
                            for r in T.serial(3):
                                idxr = T.reinterpret(
                                    T.simd.vadds(idx3, T.cast(r, "int16"), m16),
                                    "uint16x128",
                                )
                                for hfh in T.serial(2):
                                    sv = T.simd.vld(st_row_dt[r, hfh * 128])
                                    T.simd.vscatter(sv, st_out_dt[hfh * 128, 0], idxr, m16)
                    T.ascend_set_flag("V_MTE2", 0)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(y_dt[0:cnt, :], Y[begin_v : begin_v + cnt, c_v * 256 : (c_v + 1) * 256], l2_cache_ctrl=4)
                    T.copy(st_out_dt, State[s_v, c_v * 256 : (c_v + 1) * 256, 0:3], l2_cache_ctrl=4)
                    T.ascend_set_flag("MTE3_V", 0)

            T.ascend_wait_flag("V_MTE2", 0)
            T.ascend_wait_flag("V_MTE2", 3)
            T.ascend_wait_flag("MTE3_V", 0)
            T.ascend_pipe_barrier("PIPE_ALL")

    return tilelang.compile(
        main, target="ascend", out_idx=[],
        pass_configs={"tl.enable_auto_schedule": False},
    )


MAX_CV_STREAMS = 8
CV_TAIL_C_MIN_TILES = 48
_CV_RAW_STREAM_GETTER = None


def _current_npu_stream_key(device_index):
    """Return the lightweight integer identity of the active NPU stream."""
    global _CV_RAW_STREAM_GETTER
    getter = _CV_RAW_STREAM_GETTER
    if getter is None:
        import torch_npu

        getter = torch_npu._C._npu_getCurrentRawStream
        _CV_RAW_STREAM_GETTER = getter
    return int(getter(device_index))


class AscendCausalConv1dKernel(Kernel, CausalConv1dFwdInterface):
    """Convolve packed sequences before advancing their caller-owned states."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        dtype = self.dtype_to_str(call.dtype)
        # Full-width SIMD needs 256-channel slices; the scalar SIMT path covers the
        # other 16-byte-aligned widths, and DMA rows need aligned half-precision
        # strides, so irregular channel counts retain scalar gathers.
        long_prefill = None
        long_min_total = 0
        if call.dim % 256 == 0:
            prefill = _prefill_simd
            long_prefill = _prefill_simd_double
            long_min_total = 4096
        elif call.dim >= 256 and call.dim % 16 == 0:
            prefill = _prefill_simd_tail
            long_prefill = _prefill_simd_tail_double
            # The paired prologue needs enough channel tiles to fill the 56-block
            # grid: at 4k tokens D=672 has only 3 tiles (48 pairs) and the single
            # buffer wins, while the wider TP slices amortize it from 4k.
            long_min_total = 4096 if (call.dim + 255) // 256 >= 4 else 8192
        elif call.dim % 16 == 0:
            prefill = _prefill_simt
        else:
            prefill = _prefill_gather
        self._run = prefill(call.dim, call.width, dtype, call.has_bias, call.has_init, call.silu)
        # Long, 256-aligned prefill uses the two-tile static double buffer; short
        # sequences stay on the 128-token baseline because the pair prologue is not
        # amortized there (cold/warm A/B: double buffer is 5-8% faster from 4k tokens,
        # neutral-to-slower at 1-3k).
        self._long_min_total = long_min_total
        self._run_long = (
            long_prefill(call.dim, call.width, dtype, call.has_bias, call.has_init, call.silu)
            if long_prefill is not None
            else None
        )
        self._finish = _finish_state(
            call.dim, call.width, dtype, call.has_bias, call.has_init, call.silu
        )
        self._finish_simd = None
        self._cv_enabled = bool(
            call.width == 4
            and (
                call.dim % 256 == 0
                or (call.dim >= 256 and call.dim % 32 == 0)
            )
        )
        if self._cv_enabled and call.dim % 256 == 0:
            self._finish_simd = _finish_state_simd(
                call.dim, dtype, call.has_bias, call.has_init, call.silu
            )
        self._cv_is_256 = call.dim % 256 == 0
        self._cv_dev_index = call.device.index if call.device.index is not None else 0
        self._cv_dim = call.dim
        self._cv_dtype = dtype
        self._cv_torch_dtype = call.dtype
        self._cv_has_bias = call.has_bias
        self._cv_has_init = call.has_init
        self._cv_silu = call.silu
        self._cv_kernel = None
        self._cv_kernel_c128 = None
        self._cv_kernel_tail_t = None
        self._cv_kernels_extra = {}
        self._cv_stream_ctx = OrderedDict()
        self._last_stream_key = None
        self._last_stream_device = None
        self._last_stream_ctx = None
        self._cv_stream_getter = None
        if self._cv_enabled:
            try:
                import torch_npu

                self._cv_stream_getter = torch_npu._C._npu_getCurrentRawStream
            except Exception:
                self._cv_stream_getter = None
        self._cv_w_builder = None
        self._bias = torch.empty(call.dim, dtype=call.dtype, device=call.device)
        self._empty_flags = torch.zeros(1024, dtype=torch.bool, device=call.device)

    def forward(self, x, weight, conv_state, cu_seqlens, bias=None, has_initial_state=None):
        if has_initial_state is None:
            flags = self._empty_flags
            batch = conv_state.shape[0]
            if flags is None or flags.numel() < batch:
                flags = torch.zeros(batch, dtype=torch.bool, device=x.device)
                self._empty_flags = flags
            flags = flags[:batch]
        else:
            flags = has_initial_state
        chosen_bias = self._bias if bias is None else bias
        total = x.shape[0]
        if self._cv_enabled and total >= 4096:
            cv_kernel = None
            cv_tail_c = False
            cv_c128 = False
            if (
                total % 256 == 0
                and self._cv_dim % 128 == 0
                and conv_state.shape[0] <= 32
                and (total < 8192 or self._cv_dim % 256 == 0)
            ):
                cv_c128 = True
                cv_kernel = self._cv_kernel_c128
                if cv_kernel is None:
                    cv_kernel = _prefill_cv_cube_c128(
                        self._cv_dim, self._cv_dtype, self._cv_has_bias,
                        self._cv_has_init, self._cv_silu,
                    )
                    self._cv_kernel_c128 = cv_kernel
            elif self._cv_is_256 and total % 256 == 0:
                cv_kernel = self._cv_kernel
                if cv_kernel is None:
                    cv_kernel = _prefill_cv_cube(
                        self._cv_dim, self._cv_dtype, self._cv_has_bias, self._cv_silu,
                        initial=self._cv_has_init,
                    )
                    self._cv_kernel = cv_kernel
            elif self._cv_is_256:
                cv_kernel = self._cv_kernel_tail_t
                if cv_kernel is None:
                    cv_kernel = _prefill_cv_cube(
                        self._cv_dim, self._cv_dtype, self._cv_has_bias, self._cv_silu,
                        initial=self._cv_has_init, has_tail_t=True,
                    )
                    self._cv_kernel_tail_t = cv_kernel
            else:
                cv_tiles = (total // 256) * ((self._cv_dim + 255) // 256)
                if cv_tiles >= CV_TAIL_C_MIN_TILES:
                    cv_tail_c = True
                    tail_t_flag = total % 256 != 0
                    extra = self._cv_kernels_extra
                    cv_kernel = extra.get(tail_t_flag)
                    if cv_kernel is None:
                        cv_kernel = _prefill_cv_cube(
                            self._cv_dim, self._cv_dtype, self._cv_has_bias, self._cv_silu,
                            initial=self._cv_has_init,
                            has_tail_t=tail_t_flag, has_tail_c=True,
                        )
                        extra[tail_t_flag] = cv_kernel
            if cv_kernel is not None:
                getter = self._cv_stream_getter
                if getter is None:
                    import torch_npu

                    getter = torch_npu._C._npu_getCurrentRawStream
                    self._cv_stream_getter = getter
                stream_key = getter(self._cv_dev_index)
                if stream_key == self._last_stream_key:
                    ctx = self._last_stream_ctx
                else:
                    ctx_map = self._cv_stream_ctx
                    map_key = (self._cv_dev_index, stream_key)
                    ctx = ctx_map.get(map_key)
                    if ctx is None:
                        while len(ctx_map) >= MAX_CV_STREAMS:
                            ctx_map.popitem(last=False)
                        ws = torch.empty(
                            (28, 2, 256, 256), dtype=torch.float32, device=x.device
                        )
                        ctx = [ws, None, None, None]
                        ctx_map[map_key] = ctx
                    else:
                        ctx_map.move_to_end(map_key)
                    self._last_stream_key = stream_key
                    self._last_stream_ctx = ctx
                ws = ctx[0]
                if cv_c128:
                    ws_c128 = ctx[4] if len(ctx) > 4 else None
                    if ws_c128 is None:
                        ws_c128 = ws.view(-1)[: 28 * 2 * 256 * 128].view(
                            28, 2, 256, 128
                        )
                        if len(ctx) == 4:
                            ctx.append(ws_c128)
                        else:
                            ctx[4] = ws_c128
                    ws_arg = ws_c128
                else:
                    ws_arg = ws
                wd2 = ctx[1]
                w = weight
                w_key = (w.data_ptr(), w._version, w.shape, w.dtype)
                ref = ctx[3]
                if wd2 is None or ctx[2] != w_key or ref is None or ref() is not w:
                    if wd2 is None:
                        wd2 = torch.empty(
                            (4 * self._cv_dim, 32),
                            dtype=self._cv_torch_dtype,
                            device=x.device,
                        )
                        ctx[1] = wd2
                    builder = self._cv_w_builder
                    if builder is None:
                        builder = _build_w_diag_simd(self._cv_dim, self._cv_dtype)
                        self._cv_w_builder = builder
                    builder(w, wd2)
                    ctx[2] = w_key
                    ctx[3] = weakref.ref(w)
                if cv_c128 or cv_tail_c:
                    state_arg = conv_state.view(conv_state.shape[0], self._cv_dim * 3)
                else:
                    state_arg = conv_state
                y = cv_kernel(
                    x, w, chosen_bias, ws_arg, wd2,
                    state_arg, cu_seqlens, flags,
                )
                return y
        run = self._run
        if (
            self._run_long is not None
            and total >= self._long_min_total
            and total % 256 == 0
        ):
            run = self._run_long
        y = run(x, weight, conv_state, cu_seqlens, chosen_bias, flags)
        finish = self._finish_simd
        if finish is None:
            finish = self._finish
        if y.shape != x.shape:
            y = y.view_as(x)
        finish(x, weight, conv_state, cu_seqlens, chosen_bias, flags, y)
        return y


class AscendCausalConv1dUpdateKernel(Kernel, CausalConv1dUpdateFwdInterface):
    """Advance one causal convolution token per sequence in place."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self._run = _update(
            call.dim, call.width, self.dtype_to_str(call.dtype), call.has_bias, call.silu
        )
        self._bias = torch.empty(call.dim, dtype=call.dtype, device=call.device)
        self._empty_flags = None

    def forward(self, x, weight, conv_state, bias=None):
        return self._run(x, weight, conv_state, self._bias if bias is None else bias)


register_kernel_type("CausalConv1dFwdOp", "ascend", AscendCausalConv1dKernel)
register_kernel_type("CausalConv1dUpdateFwdOp", "ascend", AscendCausalConv1dUpdateKernel)
