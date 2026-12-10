"""Ascend causal depthwise convolution over packed sequences and decode states."""

import functools
import os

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
    blocks = 64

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
def _prefill(dim, width, dtype, bias, initial, silu):
    total, batch = T.dynamic("total"), T.dynamic("batch")
    # Reuse each input halo and weight tile in UB instead of issuing scalar GM
    # reads for every tap of every output. Thirty-two tokens amortize DMA and VF setup.
    tokens, channels = 32, 256
    channel_tiles = (dim + channels - 1) // channels
    blocks = 64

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
def _finish_state(dim, width, dtype, initial):
    total, batch = T.dynamic("total"), T.dynamic("batch")

    @T.prim_func
    def main(
        X: T.Tensor((total, dim), dtype),
        State: T.Tensor((batch, dim, width - 1), dtype),
        Offsets: T.Tensor((batch + 1,), "int32"),
        Initial: T.Tensor((batch,), "bool"),
    ):
        with T.Kernel(64) as bx, T.SimtVF(threads=256):
            for step in T.serial(T.ceildiv(batch * dim, 64 * 256)):
                for j in T.Parallel(256, coalesced_width=T.int32(1)):
                    i = (step * 64 + bx) * 256 + j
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


# Channels one persistent step stages per block. The update moves 2 B of x and 2*(W-1) B of
# state per channel in each direction, so a tile is pure bandwidth: 1792 channels carry
# 10.5 KB of state in one transfer, and the flat (batch, channel) space is walked by
# consecutive work items, which keeps every transfer contiguous.
_UPDATE_TILE = 1792
# One block per vector core. A core's share of the 22 MB the b256 manifest case moves is a
# plain slice of HBM bandwidth; more blocks than cores only queues the surplus.
_UPDATE_BLOCKS = 56
# Lanes of the elementwise pass; 1792 channels are seven channels a lane.
_UPDATE_THREADS = 256
# Pipeline depth: the state's load and its store are 12 KB of the 16 B/channel the tile
# moves, so the next tile's loads have to overlap this tile's stores.
_UPDATE_STAGES = 2
# 32-byte DMA block. `dim % 16 == 0` starts every tile's x, state and weight runs on one, and
# is the gate the tiled program is chosen by; every other width keeps the scalar gather.
_DMA_ELEMS_16BIT = 16
# Bytes one MTE transfer must start on: a buffer that begins mid-block reads its state
# through the scalar gather, because an unaligned DMA raises instead of falling back.
_DMA_ALIGN_BYTES = 32
# Set to "v1" to run the previous scalar-gather program instead (same-kernel A/B switch).
_UPDATE_IMPL_ENV = "TILEOPS_VECA_CAUSALCONV"
# Rows one SimtVF pass region walks. The step and the pass have opposite optima: the
# transfer wants the step as tall as UB allows (fewer round trips), the pass wants its rows
# short enough to stay in registers (6.1 us at four rows, 8.8 at eight, 14.0 at sixteen on
# the b256 case), so the pass walks a tall step in regions of this many rows.
_UPDATE_PASS_ROWS = 4

# --- the column-blocked program ----------------------------------------------------------
# A block owns one channel band for the whole call, so the band's weight rows are staged in
# UB once instead of once per row: the manifest's b256 case used to re-read all 43 KB of
# weights 256 times, which was as much traffic as the state itself. Bands are combined with
# row bands so the grid is still one block per vector core.
_UPDATE_BAND_CHANNELS = 768
_UPDATE_BAND_CHANNEL_GROUPS = 7
_UPDATE_BAND_ROW_BLOCKS = 8
# Rows one step stages. A block's work is a whole number of steps and each step pays one
# round trip for its transfers, so a taller step is cheaper on the transfer side alone:
# measured with the elementwise pass traced out on the b256 case, four rows (eight steps a
# block, 24 KB a step) cost 0.0191 ms and eight rows 0.0167, i.e. ~0.6 us a step on top of
# the ~14.3 us the 22 MB take at this card's read peak, and the step can go to 16 rows in the
# 216 KB of UB a core has if the result and the shifted state reuse their inputs' buffers.
# The elementwise pass does not follow, though: on the same element count it measured 6.1 us
# with four rows a step, 8.8 with eight and 14.0 with sixteen, so the transfer gain is spent
# again -- 0.0252 ms at four rows against 0.0255 at eight. The step is therefore kept at four
# rows, where the pass is at its optimum.
_UPDATE_BAND_ROWS = 4
# The UB a step may use: the four buffers, both of their versions, the band's taps and bias,
# and a little slack. A step is capped by this rather than by the constant above, so a wider
# band (dim is a runtime constant of the op, so a band can be widened to keep the grid at one
# block a core) stages fewer rows instead of failing to launch.
_UPDATE_UB_BUDGET = 200 * 1024
# Rows one step stages in the pair-packed pass (impl "v13"). Its state, token and result are
# one 32-bit word a pair, so a step costs half the UB the scalar program spends and the step
# can double: sixteen rows is two steps a block instead of four, which measured 0.0144 ms
# (MBU 97.8%) against 0.0153 at eight and 0.0172 at four on the b256 case (card 4, one
# window). The UB budget still caps it for a widened band.
_UPDATE_PAIR_ROWS = 16


@functools.lru_cache(maxsize=64)
def _update_tiled(dim, width, dtype, bias, silu, tile, blocks, threads, stages):
    """Stage whole channel tiles of x, state and weights in UB, then write both back.

    One work item is *tile* consecutive channels of one batch row: ``x`` is a contiguous
    ``tile``-element run, the state of those channels is the contiguous ``tile * (W - 1)``
    run at ``history_len`` times that offset (the state is ``[batch, dim, W - 1]``, so the
    flat state index of channel ``d`` is ``(batch * dim + d) * (W - 1)``), and the weight
    rows of those channels are a contiguous ``tile * W`` run. Every direction is therefore
    one DMA transfer instead of the per-element scalar gathers the previous program issued,
    and the shift that advances the state happens in UB.

    Args:
        dim: Channels per row (``call.dim``); a compile-time constant here.
        width: Convolution width ``W``, 2..4.
        dtype: Storage dtype, as a TileLang dtype string.
        bias: Whether a bias row is added.
        silu: Whether SiLU is applied to the result.
        tile: Channels per work item.
        blocks: Persistent grid size.
        threads: Lanes of the elementwise pass.
        stages: Pipeline depth of the work-item loop.

    Returns:
        The compiled program: flat ``(X, W, State, Bias)`` in, flat ``Y`` out; *State* is
        advanced in place.
    """
    total = T.dynamic("total")
    history_len = width - 1
    tiles_per_row = (dim + tile - 1) // tile

    @T.prim_func
    def main(
        X: T.Tensor((total,), dtype),
        W: T.Tensor((dim * width,), dtype),
        State: T.Tensor((total * history_len,), dtype),
        Bias: T.Tensor((dim,), dtype),
        Y: T.Tensor((total,), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x_ub = T.alloc_shared((tile,), dtype)
            st_ub = T.alloc_shared((tile * history_len,), dtype)
            w_ub = T.alloc_shared((tile * width,), dtype)
            b_ub = T.alloc_shared((tile,), dtype)
            y_ub = T.alloc_shared((tile,), dtype)
            so_ub = T.alloc_shared((tile * history_len,), dtype)
            T.annotate_buffer_versions(
                {
                    x_ub: stages,
                    st_ub: stages,
                    w_ub: stages,
                    y_ub: stages,
                    so_ub: stages,
                    b_ub: stages if bias else 1,
                }
            )
            # The channel-tile count is set by `dim`, so the trip count comes from the
            # dynamic row count.
            for step in T.Pipelined(
                T.ceildiv(tiles_per_row * T.ceildiv(total, dim), blocks), num_stages=stages
            ):
                work = step * blocks + bx
                if work < tiles_per_row * T.ceildiv(total, dim):
                    row = work // tiles_per_row
                    channel = work % tiles_per_row * tile
                    # A width that is no multiple of the tile ends in a short work item.
                    count = T.min(tile, dim - channel)
                    begin = row * dim + channel
                    state_begin = begin * history_len
                    T.copy(X[begin : begin + count], x_ub[:count])
                    T.copy(
                        State[state_begin : state_begin + count * history_len],
                        st_ub[: count * history_len],
                    )
                    T.copy(W[channel * width : (channel + count) * width], w_ub[: count * width])
                    if bias:
                        T.copy(Bias[channel : channel + count], b_ub[:count])
                    with T.SimtVF(threads=threads):
                        for j in T.Parallel(tile, coalesced_width=T.int32(1)):
                            if j < count:
                                # The state advances by one token: out[k] = in[k + 1], and the
                                # new token enters at the end. Both stay in float32 until the
                                # store, as the reference evaluates them.
                                held = T.alloc_local((history_len,), dtype)
                                acc = T.alloc_local((1,), "float32")
                                acc[0] = T.cast(0, "float32")
                                for k in T.unroll(history_len):
                                    held[k] = st_ub[j * history_len + k]
                                    acc[0] = acc[0] + T.cast(held[k], "float32") * T.cast(
                                        w_ub[j * width + k], "float32"
                                    )
                                acc[0] = acc[0] + T.cast(x_ub[j], "float32") * T.cast(
                                    w_ub[j * width + history_len], "float32"
                                )
                                if bias:
                                    acc[0] = acc[0] + T.cast(b_ub[j], "float32")
                                if silu:
                                    acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                y_ub[j] = T.cast(acc[0], dtype)
                                if history_len > 1:
                                    for k in T.unroll(history_len - 1):
                                        so_ub[j * history_len + k] = held[k + 1]
                                so_ub[j * history_len + history_len - 1] = x_ub[j]
                    T.copy(y_ub[:count], Y[begin : begin + count])
                    T.copy(
                        so_ub[: count * history_len],
                        State[state_begin : state_begin + count * history_len],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=64)
def _update_banded(
    dim,
    width,
    dtype,
    bias,
    silu,
    channels,
    channel_groups,
    row_blocks,
    rows_per_step,
    threads,
    stages,
    ablate=False,
    coalesced_width=1,
):
    """Band the channels across the grid, stage a band's weights once, then walk the rows.

    A block owns the channel band ``[group * channels, +channels)`` for the whole call and a
    row band ``band, band + row_blocks, ...``, so its weight rows are staged in UB once
    rather than once per row, and its step is a two-dimensional transfer: *rows_per_step*
    rows of ``channels`` x values (one contiguous run an aligned 32-byte boundary starts) and
    the same rows of ``state``, which is ``[rows, dim, W - 1]`` read as ``[rows, dim * (W-1)]``
    so a row's band is ``channels * (W - 1)`` contiguous elements. Both directions are
    therefore four DMA instructions a step rather than one an element, and the state shift
    that advances the convolution happens in UB.

    Args:
        dim: Channels per row (``call.dim``), a compile-time constant.
        width: Convolution width ``W``, 2..4.
        dtype: Storage dtype, as a TileLang dtype string.
        bias: Whether a bias row is added.
        silu: Whether SiLU is applied to the result.
        channels: Channels one block owns (the last group may be shorter).
        channel_groups: How many channel groups the grid is split into.
        row_blocks: How many blocks share a channel band's rows.
        rows_per_step: Rows one step stages.
        threads: Lanes of the elementwise pass.
        stages: Pipeline depth of the row loop.

    Returns:
        The compiled program: ``X [rows, dim]``, flat ``W``, ``State [rows, dim*(W-1)]`` and
        ``Bias`` in, ``Y [rows, dim]`` out; *State* is advanced in place.
    """
    rows = T.dynamic("rows")
    history_len = width - 1

    @T.prim_func
    def main(
        X: T.Tensor((rows, dim), dtype),
        W: T.Tensor((dim * width,), dtype),
        State: T.Tensor((rows, dim * history_len), dtype),
        Bias: T.Tensor((dim,), dtype),
        Y: T.Tensor((rows, dim), dtype),
    ):
        with T.Kernel(channel_groups * row_blocks) as bx:
            x_ub = T.alloc_shared((rows_per_step, channels), dtype)
            st_ub = T.alloc_shared((rows_per_step, channels * history_len), dtype)
            y_ub = T.alloc_shared((rows_per_step, channels), dtype)
            so_ub = T.alloc_shared((rows_per_step, channels * history_len), dtype)
            w_ub = T.alloc_shared((channels * width,), dtype)
            b_ub = T.alloc_shared((channels,), dtype)
            T.annotate_buffer_versions(
                {x_ub: stages, st_ub: stages, y_ub: stages, so_ub: stages}
            )
            group = bx % channel_groups
            band = bx // channel_groups
            channel = group * channels
            count = T.min(channels, dim - channel)
            if channel < dim:
                T.copy(W[channel * width : (channel + count) * width], w_ub[: count * width])
                if bias:
                    T.copy(Bias[channel : channel + count], b_ub[:count])
            row_groups = T.ceildiv(rows, rows_per_step)
            for step in T.Pipelined(T.ceildiv(row_groups, row_blocks), num_stages=stages):
                first_group = step * row_blocks + band
                if first_group < row_groups and channel < dim:
                    first = first_group * rows_per_step
                    count_rows = T.min(rows_per_step, rows - first)
                    T.copy(
                        X[first : first + count_rows, channel : channel + count],
                        x_ub[:count_rows, :count],
                    )
                    T.copy(
                        State[
                            first : first + count_rows,
                            channel * history_len : (channel + count) * history_len,
                        ],
                        st_ub[:count_rows, : count * history_len],
                    )
                    if not ablate:
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(
                                rows_per_step,
                                channels,
                                coalesced_width=(
                                    None
                                    if coalesced_width == 0
                                    else T.int32(coalesced_width)
                                ),
                            ):
                                if i < count_rows and j < count:
                                    # out[k] = in[k + 1] with the new token last, in float32
                                    # until the store, as the reference evaluates it.
                                    held = T.alloc_local((history_len,), dtype)
                                    acc = T.alloc_local((1,), "float32")
                                    acc[0] = T.cast(0, "float32")
                                    for k in T.unroll(history_len):
                                        held[k] = st_ub[i, j * history_len + k]
                                        acc[0] = acc[0] + T.cast(held[k], "float32") * T.cast(
                                            w_ub[j * width + k], "float32"
                                        )
                                    acc[0] = acc[0] + T.cast(x_ub[i, j], "float32") * T.cast(
                                        w_ub[j * width + history_len], "float32"
                                    )
                                    if bias:
                                        acc[0] = acc[0] + T.cast(b_ub[j], "float32")
                                    if silu:
                                        acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                    y_ub[i, j] = T.cast(acc[0], dtype)
                                    if history_len > 1:
                                        for k in T.unroll(history_len - 1):
                                            so_ub[i, j * history_len + k] = held[k + 1]
                                    so_ub[i, j * history_len + history_len - 1] = x_ub[i, j]
                    T.copy(
                        y_ub[:count_rows, :count],
                        Y[first : first + count_rows, channel : channel + count],
                    )
                    T.copy(
                        so_ub[:count_rows, : count * history_len],
                        State[
                            first : first + count_rows,
                            channel * history_len : (channel + count) * history_len,
                        ],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=64)
def _update_banded_ch(
    dim,
    width,
    dtype,
    bias,
    silu,
    channels,
    channel_groups,
    row_blocks,
    rows_per_step,
    threads,
    stages,
    ablate=False,
    row_unroll=True,
    fuse=False,
    chunk=0,
):
    """The banded program with one channel a lane in the elementwise pass.

    The per-element pass re-reads the band's four tap weights and its bias for every
    *element* it touches, so a step of ``rows_per_step * channels`` elements pays five
    extra scalar UB reads an element on top of the three state taps, the new token and
    the four stores. A scalar UB read is the expensive operation on this unit (12.7
    cycles against 0.3~0.6 for an arithmetic instruction), so those five are pulled into
    registers once per channel and the pass walks the staged rows with them: five reads
    a channel instead of five a row. That is the whole change against ``_update_banded``:
    the three tap reads, the token read and the four writes stay, because the state's
    ``[rows, dim, W-1]`` layout puts a channel's taps three elements apart and the shift
    that advances them has to happen in UB.

    Args:
        dim: Channels per row (``call.dim``), a compile-time constant.
        width: Convolution width ``W``, 2..4.
        dtype: Storage dtype, as a TileLang dtype string.
        bias: Whether a bias row is added.
        silu: Whether SiLU is applied to the result.
        channels: Channels one block owns (the last group may be shorter).
        channel_groups: How many channel groups the grid is split into.
        row_blocks: How many blocks share a channel band's rows.
        rows_per_step: Rows one step stages.
        threads: Lanes of the elementwise pass.
        stages: Pipeline depth of the row loop.
        ablate: Trace the elementwise pass out, to time the transfers alone.
        row_unroll: Emit the step's rows as a straight-line block (True) or as a device
            loop (False). Eight rows unrolled is ~170 statements of straight line code
            for the lanes a core runs and measured 44% slower than the loop form on the
            same element count, so the loop form is the one that scales with rows.
        chunk: Rows one SimtVF region walks, or 0 for the whole step in one region.
        fuse: Keep the shifted state in ``st_ub`` and the result in ``x_ub`` instead of
            staging ``so_ub``/``y_ub``, which halves the UB a step costs and so allows
            twice the rows a step. In place is safe here: a lane reads its own channel's
            three taps into registers before writing them, and it reads the token before
            the result overwrites it.

    Returns:
        The compiled program: ``X [rows, dim]``, flat ``W``, ``State [rows, dim*(W-1)]`` and
        ``Bias`` in, ``Y [rows, dim]`` out; *State* is advanced in place.
    """
    rows = T.dynamic("rows")
    history_len = width - 1
    step_rows = tuple(range(rows_per_step))

    @T.prim_func
    def main(
        X: T.Tensor((rows, dim), dtype),
        W: T.Tensor((dim * width,), dtype),
        State: T.Tensor((rows, dim * history_len), dtype),
        Bias: T.Tensor((dim,), dtype),
        Y: T.Tensor((rows, dim), dtype),
    ):
        with T.Kernel(channel_groups * row_blocks) as bx:
            x_ub = T.alloc_shared((rows_per_step, channels), dtype)
            st_ub = T.alloc_shared((rows_per_step, channels * history_len), dtype)
            # `fuse` is a mask: bit 0 aliases the result onto `x_ub`, bit 1 aliases the
            # advanced state onto `st_ub` (bit 0 and 1 together is the fully fused step,
            # two buffers; 0 is the four-buffer step). Each alias a step drops is one
            # buffer less to version, which is what the transfer side pays for -- but the
            # *result* alias also makes the pass read its token from the word it is about
            # to overwrite, and that measures 5~6% slower end to end (card 0, 15-repeat
            # medians 0.0269 / 0.0269 against 0.0253 / 0.0254, vector cycles 2.39e6
            # against 2.24e6), so only bit 1 -- the state alias -- is shipped.
            alias_y = int(fuse) & 1
            alias_s = int(fuse) & 2
            if alias_y:
                y_ub = x_ub
            else:
                y_ub = T.alloc_shared((rows_per_step, channels), dtype)
            if alias_s:
                so_ub = st_ub
            else:
                so_ub = T.alloc_shared((rows_per_step, channels * history_len), dtype)
            versions = {x_ub: stages, st_ub: stages}
            if not alias_y:
                versions[y_ub] = stages
            if not alias_s:
                versions[so_ub] = stages
            T.annotate_buffer_versions(versions)
            w_ub = T.alloc_shared((channels * width,), dtype)
            b_ub = T.alloc_shared((channels,), dtype)
            group = bx % channel_groups
            band = bx // channel_groups
            channel = group * channels
            count = T.min(channels, dim - channel)
            if channel < dim:
                T.copy(W[channel * width : (channel + count) * width], w_ub[: count * width])
                if bias:
                    T.copy(Bias[channel : channel + count], b_ub[:count])
            row_groups = T.ceildiv(rows, rows_per_step)
            for step in T.Pipelined(T.ceildiv(row_groups, row_blocks), num_stages=stages):
                first_group = step * row_blocks + band
                if first_group < row_groups and channel < dim:
                    first = first_group * rows_per_step
                    count_rows = T.min(rows_per_step, rows - first)
                    T.copy(
                        X[first : first + count_rows, channel : channel + count],
                        x_ub[:count_rows, :count],
                    )
                    T.copy(
                        State[
                            first : first + count_rows,
                            channel * history_len : (channel + count) * history_len,
                        ],
                        st_ub[:count_rows, : count * history_len],
                    )
                    if not ablate:
                        # A pass region is entered once a step, and the rows inside it are
                        # straight-line code so the taps and the bias stay in registers.
                        # How many rows one region takes is the pass's own knob: the whole
                        # step in one region measured 6.1 us at four rows, 8.8 at eight and
                        # 14.0 at sixteen (spills), so a tall step is walked in chunks of
                        # `chunk` rows instead -- the transfer keeps its size and the pass
                        # keeps the register form.
                        passes = (
                            tuple(range(rows_per_step // chunk))
                            if chunk and rows_per_step % chunk == 0
                            else (0,)
                        )
                        for c in passes:
                            # The rows are a Python container so the builder expands them:
                            # a `T.serial` row loop puts the pass's registers in UB and
                            # measured 14% slower than this form at the same element count.
                            rows_iter = (
                                tuple(range(c * chunk, (c + 1) * chunk))
                                if chunk
                                else step_rows
                            )
                            with T.SimtVF(threads=threads):
                                for j in T.Parallel(channels):
                                    if j < count:
                                        # The band's taps and its bias never change over the
                                        # rows, so they are read once, into registers.
                                        wv = T.alloc_local((width,), "float32")
                                        bv = T.alloc_local((1,), "float32")
                                        held = T.alloc_local((history_len,), dtype)
                                        token = T.alloc_local((1,), dtype)
                                        acc = T.alloc_local((1,), "float32")
                                        for k in T.unroll(width):
                                            wv[k] = T.cast(w_ub[j * width + k], "float32")
                                        bv[0] = T.cast(b_ub[j], "float32") if bias else T.cast(
                                            0, "float32"
                                        )
                                        for i in rows_iter:
                                            if i < count_rows:
                                                # out[k] = in[k + 1] with the new token last,
                                                # in float32 until the store, as the
                                                # reference evaluates it.
                                                token[0] = x_ub[i, j]
                                                acc[0] = T.cast(0, "float32")
                                                for k in T.unroll(history_len):
                                                    held[k] = st_ub[i, j * history_len + k]
                                                    acc[0] = acc[0] + T.cast(
                                                        held[k], "float32"
                                                    ) * wv[k]
                                                acc[0] = acc[0] + T.cast(
                                                    token[0], "float32"
                                                ) * wv[history_len]
                                                if bias:
                                                    acc[0] = acc[0] + bv[0]
                                                if silu:
                                                    acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                                y_ub[i, j] = T.cast(acc[0], dtype)
                                                if history_len > 1:
                                                    for k in T.unroll(history_len - 1):
                                                        so_ub[i, j * history_len + k] = held[
                                                            k + 1
                                                        ]
                                                so_ub[
                                                    i, j * history_len + history_len - 1
                                                ] = token[0]
                    T.copy(
                        y_ub[:count_rows, :count],
                        Y[first : first + count_rows, channel : channel + count],
                    )
                    T.copy(
                        so_ub[:count_rows, : count * history_len],
                        State[
                            first : first + count_rows,
                            channel * history_len : (channel + count) * history_len,
                        ],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=64)
def _update_banded_pair(
    dim,
    width,
    dtype,
    bias,
    silu,
    channels,
    channel_groups,
    row_blocks,
    rows_per_step,
    threads,
    stages,
    ablate=False,
):
    """The banded program with two channels a lane and the *state* read as 32-bit words.

    Every other program here reads the state one bfloat16 at a time. The state is
    ``[rows, dim, W-1]``, so a lane's three taps are six contiguous bytes but the next lane's
    are six bytes further on: a scalar access across the lanes is a 6 B stride, and the
    measured cost of the pass is almost all in those six accesses (``work/perf/ops/full/
    09-CausalConv1dUpdateFwdOp.md`` §4.1/§4.8: same access count, tap-major addresses, pass
    14.1 -> 5.1 us).

    This program keeps the same layout -- the caller's tensor is the contract -- but reads
    the state through an ``int32`` view: a lane owns the *pair* of channels ``2j, 2j+1``,
    whose six taps start at element ``6j`` = byte ``12j``, so the three words at
    ``[3j, 3j+1, 3j+2]`` are 4-byte aligned for every lane and the six taps cost three
    accesses instead of six. The tokens and the result stay scalar (they address contiguous
    elements already), and the weight row of the pair is eight contiguous elements.

    Unpacking is free of type games: a bfloat16 is the top half of its float32, so
    ``word << 16`` and ``word & 0xFFFF0000`` *are* the two float32 values, and the packed
    words are rebuilt from the float32 bit patterns with one shift/mask/or each. The state
    stays bit-identical: the taps come back exactly and the new tail is the token's own
    bits. ``conv_state`` is staged as an ``int32`` view of the same storage, so the kernel
    still advances the caller's tensor in place.

    Args:
        dim: Channels per row (``call.dim``), a compile-time constant.
        width: Convolution width, must be 4 (two taps pair to one word).
        dtype: Storage dtype of ``x``, ``y``, the weights and the bias.
        bias: Whether a bias row is added.
        silu: Whether SiLU is applied to the result.
        channels: Channels one block owns (must be even).
        channel_groups: How many channel groups the grid is split into.
        row_blocks: How many blocks share a channel band's rows.
        rows_per_step: Rows one step stages.
        threads: Lanes of the elementwise pass.
        stages: Pipeline depth of the row loop.
        ablate: Trace the elementwise pass out, to time the transfers alone.

    Returns:
        The compiled program: ``X [rows, dim]``, flat ``W``, ``State [rows, dim * 3 // 2]``
        as int32 and ``Bias`` in, ``Y [rows, dim]`` out; *State* is advanced in place.
    """
    rows = T.dynamic("rows")
    half = channels // 2
    step_rows = tuple(range(rows_per_step))
    high = T.uint32(4294901760)  # 0xFFFF0000: the odd element of a packed word

    @T.prim_func
    def main(
        X: T.Tensor((rows, dim // 2), "int32"),
        W: T.Tensor((dim * width // 2,), "int32"),
        State: T.Tensor((rows, dim * (width - 1) // 2), "int32"),
        Bias: T.Tensor((dim // 2,), "int32"),
        Y: T.Tensor((rows, dim // 2), "int32"),
    ):
        with T.Kernel(channel_groups * row_blocks) as bx:
            x_ub = T.alloc_shared((rows_per_step, channels // 2), "int32")
            y_ub = x_ub
            st_ub = T.alloc_shared((rows_per_step, half * (width - 1)), "int32")
            so_ub = st_ub
            T.annotate_buffer_versions({x_ub: stages, st_ub: stages})
            w_ub = T.alloc_shared((channels * width // 2,), "int32")
            b_ub = T.alloc_shared((channels // 2,), "int32")
            group = bx % channel_groups
            band = bx // channel_groups
            channel = group * channels
            count = T.min(channels, dim - channel)
            if channel < dim:
                T.copy(
                    W[channel * width // 2 : (channel + count) * width // 2],
                    w_ub[: count * width // 2],
                )
                if bias:
                    T.copy(Bias[channel // 2 : (channel + count) // 2], b_ub[: count // 2])
            row_groups = T.ceildiv(rows, rows_per_step)
            for step in T.Pipelined(T.ceildiv(row_groups, row_blocks), num_stages=stages):
                first_group = step * row_blocks + band
                if first_group < row_groups and channel < dim:
                    first = first_group * rows_per_step
                    count_rows = T.min(rows_per_step, rows - first)
                    T.copy(
                        X[first : first + count_rows, channel // 2 : (channel + count) // 2],
                        x_ub[:count_rows, : count // 2],
                    )
                    T.copy(
                        State[
                            first : first + count_rows,
                            channel * (width - 1) // 2 : (channel + count) * (width - 1) // 2,
                        ],
                        st_ub[:count_rows, : count * (width - 1) // 2],
                    )
                    if not ablate:
                        with T.SimtVF(threads=threads):
                            for j in T.Parallel(half):
                                if j < count // 2:
                                    wv = T.alloc_local((2 * width,), "float32")
                                    bv = T.alloc_local((2,), "float32")
                                    ww = T.alloc_local((2 * width // 2,), "uint32")
                                    bb = T.alloc_local((1,), "uint32")
                                    tok = T.alloc_local((2,), "float32")
                                    tap = T.alloc_local((2 * (width - 1),), "float32")
                                    acc = T.alloc_local((2,), "float32")
                                    xw = T.alloc_local((1,), "uint32")
                                    sw = T.alloc_local((width - 1,), "uint32")
                                    # Two taps a word. A bfloat16 is the top half of its
                                    # float32, so `word << 16` and `word & 0xFFFF0000` are the
                                    # two values and no conversion is needed.
                                    for m in range(2 * width // 2):
                                        ww[m] = T.reinterpret(
                                            w_ub[j * (2 * width // 2) + m], "uint32"
                                        )
                                    for k in range(2 * width):
                                        wv[k] = T.reinterpret(
                                            (ww[k // 2] << 16)
                                            if k % 2 == 0
                                            else (ww[k // 2] & high),
                                            "float32",
                                        )
                                    if bias:
                                        bb[0] = T.reinterpret(b_ub[j], "uint32")
                                        bv[0] = T.reinterpret(bb[0] << 16, "float32")
                                        bv[1] = T.reinterpret(bb[0] & high, "float32")
                                    else:
                                        bv[0] = T.cast(0, "float32")
                                        bv[1] = T.cast(0, "float32")
                                    for i in step_rows:
                                        if i < count_rows:
                                            xw[0] = T.reinterpret(x_ub[i, j], "uint32")
                                            tok[0] = T.reinterpret(xw[0] << 16, "float32")
                                            tok[1] = T.reinterpret(xw[0] & high, "float32")
                                            # Three words hold the pair's six taps:
                                            # (s0, s1) (s2, t0) (t1, t2) from element 6j.
                                            for k in T.unroll(width - 1):
                                                sw[k] = T.reinterpret(
                                                    st_ub[i, j * (width - 1) + k], "uint32"
                                                )
                                            for k in T.unroll(width - 1):
                                                tap[2 * k] = T.reinterpret(
                                                    sw[k] << 16, "float32"
                                                )
                                                tap[2 * k + 1] = T.reinterpret(
                                                    sw[k] & high, "float32"
                                                )
                                            acc[0] = bv[0]
                                            acc[1] = bv[1]
                                            for k in T.unroll(width - 1):
                                                acc[0] = acc[0] + tap[k] * wv[k]
                                                acc[1] = (
                                                    acc[1] + tap[width - 1 + k] * wv[width + k]
                                                )
                                            acc[0] = acc[0] + tok[0] * wv[width - 1]
                                            acc[1] = acc[1] + tok[1] * wv[2 * width - 1]
                                            if silu:
                                                acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                                acc[1] = acc[1] / (1 + T.exp(-acc[1]))
                                            # One 32-bit result word: the two rounded
                                            # bfloat16 words are the top halves of the two
                                            # float32 accumulators, so the store is one move.
                                            y_ub[i, j] = T.reinterpret(
                                                T.reinterpret(
                                                    T.cast(T.cast(acc[0], dtype), "float32"),
                                                    "uint32",
                                                )
                                                >> 16
                                                | (
                                                    T.reinterpret(
                                                        T.cast(
                                                            T.cast(acc[1], dtype), "float32"
                                                        ),
                                                        "uint32",
                                                    )
                                                    & high
                                                ),
                                                "int32",
                                            )
                                            # (s1, s2) (token0, t1) (t2, token1): the new
                                            # tail of each channel is the token, and the odd
                                            # channel's word drops the tap that shifted out.
                                            sw[0] = T.reinterpret(tap[1], "uint32") >> 16 | (
                                                T.reinterpret(tap[2], "uint32") & high
                                            )
                                            sw[1] = T.reinterpret(tok[0], "uint32") >> 16 | (
                                                T.reinterpret(tap[width], "uint32") & high
                                            )
                                            sw[width - 2] = T.reinterpret(
                                                tap[width + 1], "uint32"
                                            ) >> 16 | (T.reinterpret(tok[1], "uint32") & high)
                                            for k in T.unroll(width - 1):
                                                so_ub[i, j * (width - 1) + k] = T.reinterpret(
                                                    sw[k], "int32"
                                                )
                    T.copy(
                        y_ub[:count_rows, : count // 2],
                        Y[first : first + count_rows, channel // 2 : (channel + count) // 2],
                    )
                    T.copy(
                        so_ub[:count_rows, : count * (width - 1) // 2],
                        State[
                            first : first + count_rows,
                            channel * (width - 1) // 2 : (channel + count) * (width - 1) // 2,
                        ],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=64)
def _update_banded_pf(
    dim,
    width,
    dtype,
    bias,
    silu,
    channels,
    channel_groups,
    row_blocks,
    rows_per_step,
    threads,
    stages,
    ablate=False,
    chunk=0,
    prefetch=True,
):
    """The banded program with the step's transfers hand multi-buffered.

    The shipped program (`_update_banded_ch`) lets ``T.Pipelined`` version its four
    buffers, but the auto-scheduler then emits the step as one serial unit: the
    loads of a step are issued and waited on in the same iteration they are
    consumed, so a step's transfer latency is fully exposed and the elementwise
    pass never overlaps the MTE2 engine. The pass is only ~7 us of the 25.5, and
    the transfers alone measure 14.2 us at the same band width, so the whole
    remaining gap is that exposure.

    This program writes the version index itself -- ``x_ub[step % 2]`` -- into
    every access and tells the scheduler with ``T.annotate_manual_multi_buffer``
    that the ring is already there, which is the documented way to let it emit
    per-version flags for hand-rolled ping-pong (the same pattern as
    ``pool/mean_fullwidth_stream.py``). With ``prefetch`` the next step's two
    loads are also emitted *before* this step's pass, inside their own control
    flow node, so the MTE2 engine has a whole step of work queued when the pass
    starts.

    Args:
        dim: Channels per row (``call.dim``), a compile-time constant.
        width: Convolution width ``W``, 2..4.
        dtype: Storage dtype, as a TileLang dtype string.
        bias: Whether a bias row is added.
        silu: Whether SiLU is applied to the result.
        channels: Channels one block owns (the last group may be shorter).
        channel_groups: How many channel groups the grid is split into.
        row_blocks: How many blocks share a channel band's rows.
        rows_per_step: Rows one step stages.
        threads: Lanes of the elementwise pass.
        stages: Ring depth; only 2 fits the four step buffers in UB.
        ablate: Trace the elementwise pass out, to time the transfers alone.
        chunk: Rows one SimtVF region walks, or 0 for the whole step in one region.
        prefetch: Emit the next step's loads before this step's pass (True) or keep
            the shipped load/consume/store order and let the scheduler rotate (False).

    Returns:
        The compiled program: ``X [rows, dim]``, flat ``W``, ``State [rows, dim*(W-1)]``
        and ``Bias`` in, ``Y [rows, dim]`` out; *State* is advanced in place.
    """
    rows = T.dynamic("rows")
    history_len = width - 1
    step_rows = tuple(range(rows_per_step))

    @T.prim_func
    def main(
        X: T.Tensor((rows, dim), dtype),
        W: T.Tensor((dim * width,), dtype),
        State: T.Tensor((rows, dim * history_len), dtype),
        Bias: T.Tensor((dim,), dtype),
        Y: T.Tensor((rows, dim), dtype),
    ):
        with T.Kernel(channel_groups * row_blocks) as bx:
            x_ub = T.alloc_shared((stages, rows_per_step, channels), dtype)
            st_ub = T.alloc_shared((stages, rows_per_step, channels * history_len), dtype)
            y_ub = T.alloc_shared((stages, rows_per_step, channels), dtype)
            so_ub = T.alloc_shared((stages, rows_per_step, channels * history_len), dtype)
            T.annotate_manual_multi_buffer(x_ub, st_ub, y_ub, so_ub)
            w_ub = T.alloc_shared((channels * width,), dtype)
            b_ub = T.alloc_shared((channels,), dtype)
            group = bx % channel_groups
            band = bx // channel_groups
            channel = group * channels
            count = T.min(channels, dim - channel)
            row_groups = T.ceildiv(rows, rows_per_step)
            if channel < dim:
                T.copy(W[channel * width : (channel + count) * width], w_ub[: count * width])
                if bias:
                    T.copy(Bias[channel : channel + count], b_ub[:count])
            if prefetch:
                # Prologue: the first step's two loads, so the loop can consume one
                # version while the engine fills the other.
                first_group = band
                if first_group < row_groups:
                    first = first_group * rows_per_step
                    count_rows = T.min(rows_per_step, rows - first)
                    T.copy(
                        X[first : first + count_rows, channel : channel + count],
                        x_ub[0, :count_rows, :count],
                    )
                    T.copy(
                        State[
                            first : first + count_rows,
                            channel * history_len : (channel + count) * history_len,
                        ],
                        st_ub[0, :count_rows, : count * history_len],
                    )
            for step in T.serial(T.ceildiv(row_groups, row_blocks)):
                if prefetch:
                    # Next step's transfers first: an `if` node keeps them from being
                    # folded into the pass's guard, and the MTE2 engine runs them while
                    # the vector unit works on the current version.
                    next_group = (step + 1) * row_blocks + band
                    if next_group < row_groups:
                        nfirst = next_group * rows_per_step
                        nrows = T.min(rows_per_step, rows - nfirst)
                        T.copy(
                            X[nfirst : nfirst + nrows, channel : channel + count],
                            x_ub[(step + 1) % stages, :nrows, :count],
                        )
                        T.copy(
                            State[
                                nfirst : nfirst + nrows,
                                channel * history_len : (channel + count) * history_len,
                            ],
                            st_ub[(step + 1) % stages, :nrows, : count * history_len],
                        )
                first_group = step * row_blocks + band
                if first_group < row_groups:
                    first = first_group * rows_per_step
                    count_rows = T.min(rows_per_step, rows - first)
                    if not prefetch:
                        T.copy(
                            X[first : first + count_rows, channel : channel + count],
                            x_ub[step % stages, :count_rows, :count],
                        )
                        T.copy(
                            State[
                                first : first + count_rows,
                                channel * history_len : (channel + count) * history_len,
                            ],
                            st_ub[step % stages, :count_rows, : count * history_len],
                        )
                    if not ablate:
                        passes = (
                            tuple(range(rows_per_step // chunk))
                            if chunk and rows_per_step % chunk == 0
                            else (0,)
                        )
                        for c in passes:
                            rows_iter = (
                                tuple(range(c * chunk, (c + 1) * chunk))
                                if chunk
                                else step_rows
                            )
                            with T.SimtVF(threads=threads):
                                for j in T.Parallel(channels):
                                    if j < count:
                                        wv = T.alloc_local((width,), "float32")
                                        bv = T.alloc_local((1,), "float32")
                                        held = T.alloc_local((history_len,), dtype)
                                        token = T.alloc_local((1,), dtype)
                                        acc = T.alloc_local((1,), "float32")
                                        for k in T.unroll(width):
                                            wv[k] = T.cast(w_ub[j * width + k], "float32")
                                        bv[0] = (
                                            T.cast(b_ub[j], "float32")
                                            if bias
                                            else T.cast(0, "float32")
                                        )
                                        for i in rows_iter:
                                            if i < count_rows:
                                                token[0] = x_ub[step % stages, i, j]
                                                acc[0] = T.cast(0, "float32")
                                                for k in T.unroll(history_len):
                                                    held[k] = st_ub[
                                                        step % stages, i, j * history_len + k
                                                    ]
                                                    acc[0] = acc[0] + T.cast(
                                                        held[k], "float32"
                                                    ) * wv[k]
                                                acc[0] = acc[0] + T.cast(
                                                    token[0], "float32"
                                                ) * wv[history_len]
                                                if bias:
                                                    acc[0] = acc[0] + bv[0]
                                                if silu:
                                                    acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                                y_ub[step % stages, i, j] = T.cast(acc[0], dtype)
                                                if history_len > 1:
                                                    for k in T.unroll(history_len - 1):
                                                        so_ub[
                                                            step % stages, i, j * history_len + k
                                                        ] = held[k + 1]
                                                so_ub[
                                                    step % stages,
                                                    i,
                                                    j * history_len + history_len - 1,
                                                ] = token[0]
                    T.copy(
                        y_ub[step % stages, :count_rows, :count],
                        Y[first : first + count_rows, channel : channel + count],
                    )
                    T.copy(
                        so_ub[step % stages, :count_rows, : count * history_len],
                        State[
                            first : first + count_rows,
                            channel * history_len : (channel + count) * history_len,
                        ],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=64)
def _update_banded_pp(
    dim,
    width,
    dtype,
    bias,
    silu,
    channels,
    channel_groups,
    row_blocks,
    rows_per_step,
    threads,
    ablate=False,
    chunk=0,
):
    """The banded program with two physical step buffers, stepped in A/B pairs.

    The shipped program lets ``T.Pipelined`` version the four step buffers, but the
    auto-scheduler then emits one step as a single serial unit: the step's two loads
    are issued *and waited on* in the iteration that consumes them, so the transfer
    latency is fully exposed and the elementwise pass never overlaps the MTE2 engine.
    A step-alone measurement puts the transfers at 14.2 us and the pass at ~6.6, so
    that exposure is the entire remaining gap.

    ``T.annotate_manual_multi_buffer`` on a single ring buffer does not lift it: the
    pass's buffer accesses are invisible to the dependency analysis, so it cannot
    relate a version to a version and falls back to one flag for all of them (dumped
    and confirmed -- the pass is moved above the prefetch and a ``wait(V->MTE2)`` is
    put between them).

    So this program gives each half of the ping-pong its own *buffer objects* instead
    of two versions of one buffer. There is then no version to disambiguate: a load
    into set B shares no buffer with the pass that reads set A, so the analysis has
    no reason to order them, and the emitted order is the source order --
    ``load B(next) / pass A(now) / load A(next) / pass B(now)`` -- which is a step of
    transfer queued in front of every pass.

    Returns:
        The compiled program: ``X [rows, dim]``, flat ``W``, ``State [rows, dim*(W-1)]``
        and ``Bias`` in, ``Y [rows, dim]`` out; *State* is advanced in place.
    """
    rows = T.dynamic("rows")
    history_len = width - 1
    step_rows = tuple(range(rows_per_step))

    @T.prim_func
    def main(
        X: T.Tensor((rows, dim), dtype),
        W: T.Tensor((dim * width,), dtype),
        State: T.Tensor((rows, dim * history_len), dtype),
        Bias: T.Tensor((dim,), dtype),
        Y: T.Tensor((rows, dim), dtype),
    ):
        with T.Kernel(channel_groups * row_blocks) as bx:
            xa_ub = T.alloc_shared((rows_per_step, channels), dtype)
            sta_ub = T.alloc_shared((rows_per_step, channels * history_len), dtype)
            ya_ub = T.alloc_shared((rows_per_step, channels), dtype)
            soa_ub = T.alloc_shared((rows_per_step, channels * history_len), dtype)
            xb_ub = T.alloc_shared((rows_per_step, channels), dtype)
            stb_ub = T.alloc_shared((rows_per_step, channels * history_len), dtype)
            yb_ub = T.alloc_shared((rows_per_step, channels), dtype)
            sob_ub = T.alloc_shared((rows_per_step, channels * history_len), dtype)
            w_ub = T.alloc_shared((channels * width,), dtype)
            b_ub = T.alloc_shared((channels,), dtype)
            group = bx % channel_groups
            band = bx // channel_groups
            channel = group * channels
            count = T.min(channels, dim - channel)
            row_groups = T.ceildiv(rows, rows_per_step)
            steps = T.ceildiv(row_groups, row_blocks)
            if channel < dim:
                T.copy(W[channel * width : (channel + count) * width], w_ub[: count * width])
                if bias:
                    T.copy(Bias[channel : channel + count], b_ub[:count])
            # Prologue: the first step into set A, so the pair loop has a step to
            # consume while it fills the other set.
            first = band * rows_per_step
            count_rows = T.min(rows_per_step, rows - first)
            if band < row_groups:
                T.copy(
                    X[first : first + count_rows, channel : channel + count],
                    xa_ub[:count_rows, :count],
                )
                T.copy(
                    State[
                        first : first + count_rows,
                        channel * history_len : (channel + count) * history_len,
                    ],
                    sta_ub[:count_rows, : count * history_len],
                )
            for pair in T.serial(T.ceildiv(steps, 2)):
                for half in (0, 1):
                    # Which physical set this half consumes, and which one it fills.
                    other = 1 - half
                    if half == 0:
                        xc, stc, yc, soc = xa_ub, sta_ub, ya_ub, soa_ub
                        xp, stp = xb_ub, stb_ub
                    else:
                        xc, stc, yc, soc = xb_ub, stb_ub, yb_ub, sob_ub
                        xp, stp = xa_ub, sta_ub
                    cur = 2 * pair + half
                    pre = cur + 1
                    # Fill the other set one step ahead: this is the transfer that runs
                    # while the pass below works on `cur`.
                    pfirst = pre * row_blocks + band
                    if pre < steps and pfirst < row_groups:
                        pcnt = T.min(rows_per_step, rows - pfirst * rows_per_step)
                        if channel < dim:
                            T.copy(
                                X[
                                    pfirst * rows_per_step : pfirst * rows_per_step + pcnt,
                                    channel : channel + count,
                                ],
                                xp[:pcnt, :count],
                            )
                            T.copy(
                                State[
                                    pfirst * rows_per_step : pfirst * rows_per_step + pcnt,
                                    channel * history_len : (channel + count) * history_len,
                                ],
                                stp[:pcnt, : count * history_len],
                            )
                    first_group = cur * row_blocks + band
                    if first_group < row_groups:
                        first = first_group * rows_per_step
                        count_rows = T.min(rows_per_step, rows - first)
                        if not ablate:
                            passes = (
                                tuple(range(rows_per_step // chunk))
                                if chunk and rows_per_step % chunk == 0
                                else (0,)
                            )
                            for c in passes:
                                rows_iter = (
                                    tuple(range(c * chunk, (c + 1) * chunk))
                                    if chunk
                                    else step_rows
                                )
                                with T.SimtVF(threads=threads):
                                    for j in T.Parallel(channels):
                                        if j < count:
                                            wv = T.alloc_local((width,), "float32")
                                            bv = T.alloc_local((1,), "float32")
                                            held = T.alloc_local((history_len,), dtype)
                                            token = T.alloc_local((1,), dtype)
                                            acc = T.alloc_local((1,), "float32")
                                            for k in T.unroll(width):
                                                wv[k] = T.cast(
                                                    w_ub[j * width + k], "float32"
                                                )
                                            bv[0] = (
                                                T.cast(b_ub[j], "float32")
                                                if bias
                                                else T.cast(0, "float32")
                                            )
                                            for i in rows_iter:
                                                if i < count_rows:
                                                    token[0] = xc[i, j]
                                                    acc[0] = T.cast(0, "float32")
                                                    for k in T.unroll(history_len):
                                                        held[k] = stc[i, j * history_len + k]
                                                        acc[0] = acc[0] + T.cast(
                                                            held[k], "float32"
                                                        ) * wv[k]
                                                    acc[0] = acc[0] + T.cast(
                                                        token[0], "float32"
                                                    ) * wv[history_len]
                                                    if bias:
                                                        acc[0] = acc[0] + bv[0]
                                                    if silu:
                                                        acc[0] = acc[0] / (
                                                            1 + T.exp(-acc[0])
                                                        )
                                                    yc[i, j] = T.cast(acc[0], dtype)
                                                    if history_len > 1:
                                                        for k in T.unroll(history_len - 1):
                                                            soc[i, j * history_len + k] = held[
                                                                k + 1
                                                            ]
                                                    soc[
                                                        i, j * history_len + history_len - 1
                                                    ] = token[0]
                        T.copy(
                            yc[:count_rows, :count],
                            Y[first : first + count_rows, channel : channel + count],
                        )
                        T.copy(
                            soc[:count_rows, : count * history_len],
                            State[
                                first : first + count_rows,
                                channel * history_len : (channel + count) * history_len,
                            ],
                        )

    return tilelang.compile(main, target="ascend", out_idx=[4])


@functools.lru_cache(maxsize=64)
def _update_banded_flat(
    dim,
    width,
    dtype,
    bias,
    silu,
    channels,
    channel_groups,
    row_blocks,
    rows_per_step,
    threads,
    stages,
    ablate=False,
):
    """Walk the band's state as one flat run, so no pass reads a channel's taps one by one.

    The state is ``[rows, dim, W - 1]``, so channel ``d``'s taps are three consecutive
    elements and a pass that gives lane ``d`` one channel reads with a stride of three, which
    the vector unit turns into one serialized access a lane. Every pass here instead gives a
    lane one *element* of the flat ``rows * channels * (W - 1)`` run: the shift, the tap
    products and their three-term sum all read and write consecutive addresses, and only the
    final pick of a channel's sum (one element in three) is strided.

    The tap weights are expanded once per block into the same flat shape
    (``wexp[d * (W - 1) + k] = W[d, k]``), so the product pass reads them coalesced too. The
    new token enters the state by a masked write of one element in three, and the three-fold
    sum is built with two shifted adds, which keeps both operands consecutive.

    Args:
        dim: Channels per row (``call.dim``), a compile-time constant.
        width: Convolution width ``W``, 2..4.
        dtype: Storage dtype, as a TileLang dtype string.
        bias: Whether a bias row is added.
        silu: Whether SiLU is applied to the result.
        channels: Channels one block owns (the last group may be shorter).
        channel_groups: How many channel groups the grid is split into.
        row_blocks: How many blocks share a channel band's rows.
        rows_per_step: Rows one step stages.
        threads: Lanes of the elementwise pass.
        stages: Pipeline depth of the row loop.
        ablate: Trace every elementwise pass out, to time the transfers alone.

    Returns:
        The compiled program: ``X [rows, dim]``, flat ``W``, ``State [rows, dim*(W-1)]`` and
        ``Bias`` in, ``Y [rows, dim]`` out; *State* is advanced in place.
    """
    rows = T.dynamic("rows")
    history_len = width - 1
    band_state = channels * history_len

    @T.prim_func
    def main(
        X: T.Tensor((rows, dim), dtype),
        W: T.Tensor((dim * width,), dtype),
        State: T.Tensor((rows, dim * history_len), dtype),
        Bias: T.Tensor((dim,), dtype),
        Y: T.Tensor((rows, dim), dtype),
    ):
        with T.Kernel(channel_groups * row_blocks) as bx:
            x_ub = T.alloc_shared((rows_per_step, channels), dtype)
            st_ub = T.alloc_shared((rows_per_step, band_state), dtype)
            so_ub = T.alloc_shared((rows_per_step, band_state), dtype)
            y_ub = T.alloc_shared((rows_per_step, channels), dtype)
            weights = T.alloc_shared((channels * width,), dtype)
            wexp = T.alloc_shared((band_state,), dtype)
            wlast = T.alloc_shared((channels,), dtype)
            b_ub = T.alloc_shared((channels,), dtype)
            acc_ub = T.alloc_shared((rows_per_step, band_state), "float32")
            T.annotate_buffer_versions(
                {x_ub: stages, st_ub: stages, so_ub: stages, y_ub: stages}
            )
            group = bx % channel_groups
            band = bx // channel_groups
            channel = group * channels
            count = T.min(channels, dim - channel)
            if channel < dim:
                T.copy(W[channel * width : (channel + count) * width], weights[: count * width])
                if bias:
                    T.copy(Bias[channel : channel + count], b_ub[:count])
                # The band never changes, so its taps are expanded once for the whole call.
                with T.SimtVF(threads=threads):
                    for t in T.Parallel(band_state):
                        wexp[t] = weights[(t // history_len) * width + t % history_len]
                with T.SimtVF(threads=threads):
                    for c in T.Parallel(channels):
                        wlast[c] = weights[c * width + history_len]
            row_groups = T.ceildiv(rows, rows_per_step)
            for step in T.Pipelined(T.ceildiv(row_groups, row_blocks), num_stages=stages):
                first_group = step * row_blocks + band
                if first_group < row_groups and channel < dim:
                    first = first_group * rows_per_step
                    count_rows = T.min(rows_per_step, rows - first)
                    T.copy(
                        X[first : first + count_rows, channel : channel + count],
                        x_ub[:count_rows, :count],
                    )
                    T.copy(
                        State[
                            first : first + count_rows,
                            channel * history_len : (channel + count) * history_len,
                        ],
                        st_ub[:count_rows, : count * history_len],
                    )
                    if not ablate:
                        # The shift of the state by one token is one flat run: element t
                        # becomes element t - 1's value, which is what reads st_ub[t + 1].
                        # The first tap product of the flat element shares that read, and
                        # its partner is the same element one tap later.
                        with T.SimtVF(threads=threads):
                            for i, t in T.Parallel(rows_per_step, band_state):
                                if i < count_rows and t + 1 < band_state:
                                    so_ub[i, t] = st_ub[i, t + 1]
                                    acc_ub[i, t] = T.cast(st_ub[i, t], "float32") * T.cast(
                                        wexp[t], "float32"
                                    ) + T.cast(st_ub[i, t + 1], "float32") * T.cast(
                                        wexp[t + 1], "float32"
                                    )
                        with T.SimtVF(threads=threads):
                            for i, t in T.Parallel(rows_per_step, band_state):
                                if i < count_rows and t + 2 < band_state:
                                    acc_ub[i, t] = acc_ub[i, t] + T.cast(
                                        st_ub[i, t + 2], "float32"
                                    ) * T.cast(wexp[t + 2], "float32")
                        # The token just read becomes the last tap of its channel.
                        with T.SimtVF(threads=threads):
                            for i, c in T.Parallel(rows_per_step, channels):
                                if i < count_rows and c < count:
                                    so_ub[i, c * history_len + history_len - 1] = x_ub[i, c]
                        with T.SimtVF(threads=threads):
                            for i, c in T.Parallel(rows_per_step, channels):
                                if i < count_rows and c < count:
                                    total = T.alloc_local((1,), "float32")
                                    total[0] = acc_ub[i, c * history_len] + T.cast(
                                        x_ub[i, c], "float32"
                                    ) * T.cast(wlast[c], "float32")
                                    if bias:
                                        total[0] = total[0] + T.cast(b_ub[c], "float32")
                                    if silu:
                                        total[0] = total[0] / (1 + T.exp(-total[0]))
                                    y_ub[i, c] = T.cast(total[0], dtype)
                    T.copy(
                        y_ub[:count_rows, :count],
                        Y[first : first + count_rows, channel : channel + count],
                    )
                    T.copy(
                        so_ub[:count_rows, : count * history_len],
                        State[
                            first : first + count_rows,
                            channel * history_len : (channel + count) * history_len,
                        ],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[4])


class AscendCausalConv1dKernel(Kernel, CausalConv1dFwdInterface):
    """Convolve packed sequences before advancing their caller-owned states."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        dtype = self.dtype_to_str(call.dtype)
        # DMA rows require aligned half-precision strides; retain scalar gathers
        # for irregular channel counts covered by the public contract.
        prefill = _prefill if call.dim % 16 == 0 else _prefill_gather
        self._run = prefill(call.dim, call.width, dtype, call.has_bias, call.has_init, call.silu)
        self._finish = _finish_state(call.dim, call.width, dtype, call.has_init)
        self._bias = torch.empty(call.dim, dtype=call.dtype, device=call.device)

    def forward(self, x, weight, conv_state, cu_seqlens, bias=None, has_initial_state=None):
        flags = has_initial_state
        if flags is None:
            flags = torch.empty(conv_state.shape[0], dtype=torch.bool, device=x.device)
        y = self._run(
            x, weight, conv_state, cu_seqlens, self._bias if bias is None else bias, flags
        )
        self._finish(x, conv_state, cu_seqlens, flags)
        return y.view_as(x)


class AscendCausalConv1dUpdateKernel(Kernel, CausalConv1dUpdateFwdInterface):
    """Advance one causal convolution token per sequence in place."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        dtype = self.dtype_to_str(call.dtype)
        # The banded program moves every direction as one two-dimensional transfer, which
        # needs an aligned start: `dim % 16 == 0` gives it for the x run, the state run
        # (whose offset is `3/2` of it in elements) and the weight rows alike. Any other
        # width keeps the scalar gather, and the environment switch selects which of the
        # three programs runs so two of them can be compared on one card in one build.
        # v9 (fused step buffers) is the measured default: on the b256 manifest case it
        # is 0.0252 ms against 0.0260 for the four-buffer v5 at the same step shape
        # (interleaved 15-repeat medians on card 1, and 2.21e6 against 2.29e6 vector
        # cycles). The fusion is what buys it -- the pass and the transfers are
        # unchanged -- and it keeps the step at four rows, where the pass is cheapest.
        impl = os.environ.get(_UPDATE_IMPL_ENV, "v13")
        if call.dim % _DMA_ELEMS_16BIT:
            impl = "v1"
        # The pair-packed pass (v13) reads the state through an int32 view and unpacks the
        # two halves as bfloat16 words -- a bfloat16 *is* the top half of its float32, which
        # is what makes the unpack two shifts instead of two conversions. float16 has its own
        # bit layout, so it keeps the scalar program.
        if impl == "v13" and (call.width != 4 or call.dim % 2 or dtype != "bfloat16"):
            impl = "v9"
        # The 128-lane SimdVF pass lived here as impl "v12" for two rounds. It is archived
        # in `causal_conv_simd.py` (not wired): measured 0.0353 ms against this program's
        # 0.0254, and the hardware fp32 divide that would have made its activation cheap is
        # not numerically usable. See the note for the per-primitive breakdown.
        self._impl = impl
        # The state of one row, flattened: `[rows, dim, W - 1]` is `[rows, dim * (W - 1)]`.
        self._history_width = call.dim * (call.width - 1)
        # Ablation switch (default off): run the banded program's copies with its elementwise
        # pass traced out, so DMA time and vector time can be attributed on one card.
        self._ablate = os.environ.get("TILEOPS_VECA_CC_ABLATE", "") == "1"
        threads = int(os.environ.get("TILEOPS_VECA_CC_THREADS", _UPDATE_THREADS))
        coalesced = int(os.environ.get("TILEOPS_VECA_CC_CW", "1"))
        stages = int(os.environ.get("TILEOPS_VECA_CC_STAGES", _UPDATE_STAGES))
        band_rows = int(os.environ.get("TILEOPS_VECA_CC_ROWS", _UPDATE_BAND_ROWS))
        # Kept for the misaligned-buffer path, which is built on first use: a call can arrive
        # with any buffer offset while the banded program needs an aligned one.
        self.dim = call.dim
        self.width = call.width
        self.has_bias = call.has_bias
        self.silu = call.silu
        self._dtype = dtype
        self._scalar_run = None
        if impl == "v1":
            self._run = _update(call.dim, call.width, dtype, call.has_bias, call.silu)
        elif impl == "v2":
            self._run = _update_tiled(
                call.dim,
                call.width,
                dtype,
                call.has_bias,
                call.silu,
                _UPDATE_TILE,
                _UPDATE_BLOCKS,
                _UPDATE_THREADS,
                _UPDATE_STAGES,
            )
        else:
            # One band per block has to cover the width: a band as wide as the whole grid can
            # divide it would leave whole groups with no columns to write, so widen the band
            # to a keep the groups covering `dim` (rounded up to the 32-byte DMA block).
            # The band width and the row-block split are the two knobs of the transfer
            # pattern (bytes a DMA instruction moves, and how many blocks share a band), so
            # both take an environment override for whole-card scans; unset keeps the
            # constants above, which is the shipped configuration.
            channel_override = os.environ.get("TILEOPS_VECA_CC_CHANNELS", "")
            if channel_override:
                channels = int(channel_override)
                channel_groups = -(-call.dim // channels)
            else:
                channels = _UPDATE_BAND_CHANNELS
                needed = -(-call.dim // _UPDATE_BAND_CHANNEL_GROUPS)
                if needed > channels:
                    channels = -(-needed // _DMA_ELEMS_16BIT) * _DMA_ELEMS_16BIT
                channel_groups = _UPDATE_BAND_CHANNEL_GROUPS
            row_blocks = int(os.environ.get("TILEOPS_VECA_CC_RB", _UPDATE_BAND_ROW_BLOCKS))
            # The pair-packed pass halves the pass's scalar accesses, so it pays for a
            # taller step than the scalar one: eight rows amortize the band's taps and bias
            # over twice the elements, and it measured 0.0161 ms against 0.0172 at four on
            # the b256 case. Unset keeps that; the scalar program keeps its own four.
            if impl == "v13" and not os.environ.get("TILEOPS_VECA_CC_ROWS"):
                band_rows = _UPDATE_PAIR_ROWS
            # A step's x, state, result and shifted state are UB-resident and double
            # buffered, so the rows one step can stage follow from the band width: keep the
            # step inside the budget rather than let a widened band fail to launch.
            # UB one step costs per channel, in elements: two buffers a version pair when
            # both the result and the advanced state alias their inputs, four when neither
            # does, three for either single alias.
            if impl in ("v7", "v8", "v13"):
                # Two buffers a version pair: the result aliases its input and the advanced
                # state aliases the state, so a step costs width * 2 / 2 = width a channel.
                staged = call.width
            elif impl == "v9":
                _nbuf = {0: 4, 1: 2, 2: 3, 3: 3}.get(
                    int(os.environ.get("TILEOPS_VECA_CC_FUSE", "3")), 4
                )
                staged = call.width * _nbuf // 2
            else:
                staged = 2 * call.width
            band_rows = max(
                1,
                min(
                    band_rows,
                    (_UPDATE_UB_BUDGET - channels * (call.width + 1) * 2)
                    // (channels * 2 * staged * stages),
                ),
            )
            if impl == "v4":
                # Same transfers as v3, every elementwise pass on the flat run.
                self._run = _update_banded_flat(
                    call.dim,
                    call.width,
                    dtype,
                    call.has_bias,
                    call.silu,
                    channels,
                    channel_groups,
                    row_blocks,
                    band_rows,
                    threads,
                    stages,
                    self._ablate,
                )
            elif impl == "v10":
                # Two physical sets of the step buffers stepped in A/B pairs: the
                # transfer of one set is queued while the pass walks the other.
                self._run = _update_banded_pp(
                    call.dim,
                    call.width,
                    dtype,
                    call.has_bias,
                    call.silu,
                    channels,
                    channel_groups,
                    row_blocks,
                    band_rows,
                    threads,
                    self._ablate,
                    int(os.environ.get("TILEOPS_VECA_CC_CHUNK", "0")),
                )
            elif impl == "v11":
                # Same idea on one hand-indexed ring (manual multi-buffer).
                self._run = _update_banded_pf(
                    call.dim,
                    call.width,
                    dtype,
                    call.has_bias,
                    call.silu,
                    channels,
                    channel_groups,
                    row_blocks,
                    band_rows,
                    threads,
                    stages,
                    self._ablate,
                    int(os.environ.get("TILEOPS_VECA_CC_CHUNK", "0")),
                    os.environ.get("TILEOPS_VECA_CC_PF", "1") == "1",
                )
            elif impl == "v13":
                # Two channels a lane, the state read and written as packed 32-bit words.
                # A lane per channel *pair* is one round of lanes, so the band's taps and
                # bias are read into registers once a step rather than once a round.
                self._run = _update_banded_pair(
                    call.dim,
                    call.width,
                    dtype,
                    call.has_bias,
                    call.silu,
                    channels,
                    channel_groups,
                    row_blocks,
                    band_rows,
                    min(1024, -(-(channels // 2) // 32) * 32),
                    stages,
                    self._ablate,
                )
            elif impl in ("v5", "v6", "v7", "v8", "v9"):
                # Same transfers as v3, one channel a lane in the elementwise pass. The
                # digits select the pass's shape knobs: 5 row-unrolled over separate output
                # buffers, 6 a row loop, 7 a row loop with the fused buffers, 8 row-unrolled
                # and fused, 9 row-unrolled in `chunk`-row regions (the shipped form).
                if impl == "v9":
                    chunk = int(os.environ.get("TILEOPS_VECA_CC_CHUNK", _UPDATE_PASS_ROWS))
                    fused = int(os.environ.get("TILEOPS_VECA_CC_FUSE", "3"))
                else:
                    chunk = 0
                    fused = 1 if impl in ("v7", "v8") else 0
                self._run = _update_banded_ch(
                    call.dim,
                    call.width,
                    dtype,
                    call.has_bias,
                    call.silu,
                    channels,
                    channel_groups,
                    row_blocks,
                    band_rows,
                    threads,
                    stages,
                    self._ablate,
                    True,
                    fused,
                    chunk,
                )
            else:
                self._run = _update_banded(
                    call.dim,
                    call.width,
                    dtype,
                    call.has_bias,
                    call.silu,
                    channels,
                    channel_groups,
                    row_blocks,
                    band_rows,
                    threads,
                    stages,
                    self._ablate,
                    coalesced,
                )
        self._bias = torch.empty(call.dim, dtype=call.dtype, device=call.device)

    def forward(self, x, weight, conv_state, bias=None):
        bias = self._bias if bias is None else bias
        if self._impl == "v1":
            return self._run(x, weight, conv_state, bias)
        # v2 reads the call as one flat run; v3 keeps the [rows, dim] shape so a band's state
        # rows stay two-dimensional.
        rows = conv_state.shape[0]
        if self._impl == "v2":
            y = self._run(
                x.view(-1), weight.view(-1), conv_state.view(-1), bias
            )
            return y.view_as(x)
        # The banded program starts every transfer on a 32-byte boundary, so a call whose
        # buffers begin mid-block (a caller's sliced view is legal and contiguous) runs the
        # scalar program instead of an unaligned DMA.
        if (
            x.data_ptr() % _DMA_ALIGN_BYTES
            or conv_state.data_ptr() % _DMA_ALIGN_BYTES
            or weight.data_ptr() % _DMA_ALIGN_BYTES
            or bias.data_ptr() % _DMA_ALIGN_BYTES
        ):
            if getattr(self, "_scalar_run", None) is None:
                self._scalar_run = _update(
                    self.dim, self.width, self._dtype, self.has_bias, self.silu
                )
            return self._scalar_run(x, weight, conv_state, bias)
        if self._impl == "v13":
            # The state, the token and the result are staged as int32 views of the caller's
            # storage: a lane owns two neighbouring channels, so every one of its words holds
            # a bfloat16 pair.
            return (
                self._run(
                    x.view(torch.int32),
                    weight.view(-1).view(torch.int32),
                    conv_state.view(rows, self._history_width).view(torch.int32),
                    bias.view(torch.int32),
                )
                .view(torch.bfloat16)
                .view_as(x)
            )
        return self._run(
            x,
            weight.view(-1),
            conv_state.view(rows, self._history_width),
            bias,
        ).view_as(x)


register_kernel_type("CausalConv1dFwdOp", "ascend", AscendCausalConv1dKernel)
register_kernel_type("CausalConv1dUpdateFwdOp", "ascend", AscendCausalConv1dUpdateKernel)
