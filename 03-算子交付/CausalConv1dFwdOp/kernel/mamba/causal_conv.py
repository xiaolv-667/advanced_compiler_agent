"""Ascend causal depthwise convolution over packed sequences and decode states."""

import functools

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
                            sequence[0] = 0
                            for s in T.serial(batch):
                                if t >= Offsets[s] and t < Offsets[s + 1]:
                                    sequence[0] = s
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
                            sequence[0] = 0
                            for s in T.serial(batch):
                                if t >= Offsets[s] and t < Offsets[s + 1]:
                                    sequence[0] = s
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
                            sequence[0] = 0
                            for s in T.serial(batch):
                                if t >= Offsets[s] and t < Offsets[s + 1]:
                                    sequence[0] = s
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


class AscendCausalConv1dKernel(Kernel, CausalConv1dFwdInterface):
    """Convolve packed sequences before advancing their caller-owned states."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        dtype = self.dtype_to_str(call.dtype)
        # Full-width SIMD needs 256-channel slices; the scalar SIMT path covers the
        # other 16-byte-aligned widths, and DMA rows need aligned half-precision
        # strides, so irregular channel counts retain scalar gathers.
        if call.dim % 256 == 0:
            prefill = _prefill_simd
        elif call.dim >= 256 and call.dim % 16 == 0:
            prefill = _prefill_simd_tail
        elif call.dim % 16 == 0:
            prefill = _prefill_simt
        else:
            prefill = _prefill_gather
        self._run = prefill(call.dim, call.width, dtype, call.has_bias, call.has_init, call.silu)
        self._finish = _finish_state(
            call.dim, call.width, dtype, call.has_bias, call.has_init, call.silu
        )
        self._bias = torch.empty(call.dim, dtype=call.dtype, device=call.device)

    def forward(self, x, weight, conv_state, cu_seqlens, bias=None, has_initial_state=None):
        flags = has_initial_state
        if flags is None:
            flags = torch.empty(conv_state.shape[0], dtype=torch.bool, device=x.device)
        chosen_bias = self._bias if bias is None else bias
        y = self._run(x, weight, conv_state, cu_seqlens, chosen_bias, flags)
        self._finish(x, weight, conv_state, cu_seqlens, chosen_bias, flags, y.view_as(x))
        return y.view_as(x)


class AscendCausalConv1dUpdateKernel(Kernel, CausalConv1dUpdateFwdInterface):
    """Advance one causal convolution token per sequence in place."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self._run = _update(
            call.dim, call.width, self.dtype_to_str(call.dtype), call.has_bias, call.silu
        )
        self._bias = torch.empty(call.dim, dtype=call.dtype, device=call.device)

    def forward(self, x, weight, conv_state, bias=None):
        return self._run(x, weight, conv_state, self._bias if bias is None else bias)


register_kernel_type("CausalConv1dFwdOp", "ascend", AscendCausalConv1dKernel)
register_kernel_type("CausalConv1dUpdateFwdOp", "ascend", AscendCausalConv1dUpdateKernel)
