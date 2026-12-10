"""Ascend 950 MLA latent cache write: stage a step's rows in UB and scatter them by slot.

A block stages a few tokens' whole rows in UB — ``kv_c`` beside ``k_pe``, which is the row the
cache stores — and then stores each row once, at the slot its token names, so the loads never
wait on a slot and a token costs one scatter store. A geometry whose row addresses are 32-byte
aligned moves both ways by DMA; any other moves them one lane at a time, because the scatter
store's DMA needs an aligned address and a cache row is not always one. Fused RoPE rotates the
staged rope columns in float32 and rounds them once to the payload dtype. An FP8 cache divides
each value by the scale in float32, saturates it at the E4M3FN maximum and encodes it with the
vector converter's round-to-nearest-even; a NaN is written as its own code, which the
hardware's saturating conversion does not do.
"""

import functools
import os
from typing import Callable, ClassVar, Optional

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.attention.call_spec import (
    MLAKVCacheWriteCall,
    MLAKVCacheWriteFwdInterface,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendMLAKVCacheWriteKernel"]

# Values one float32 vector instruction covers. The encoding pass runs unmasked, so the
# staged quotient is read a whole number of these at a time.
_LANES = 64
# The greatest finite E4M3FN magnitude: the stored quotient saturates here, as the reference
# clamps before its cast.
_FP8_MAX = 448.0
# Bytes one MTE transfer must start on: an unaligned scatter store raises a vector-core
# error, so a cache row that is not a whole number of these moves element by element.
_MTE_ALIGNMENT = 32
# Tokens one block stages per step. The scatter store is one DMA a token whatever the batch,
# so a step only reaches the memory system's throughput if it has enough stores in flight;
# the environment switch exists to measure that without rebuilding the batching in place.
# 64 rows is the 16-bit path's best measured step; an FP8 cache stages its quotient and its
# codes beside the row (about 111 KB more at 64 rows) and keeps 32 so the block stays inside
# the vector unit's memory.
_ROWS = int(os.environ.get("TILEOPS_VECA_MLA_ROWS", "0"))
_ROWS_16BIT = 64
_ROWS_FP8 = 32
# Threads one block runs its element-wise passes with.
_THREADS = 256
# A step's positions are usually consecutive, so the cos/sin rows they name form one
# two-dimensional run that a single transfer can stage (the previous program issued a gather a
# token). That path needs a transfer whose base is read from shared memory, which was never
# compiled on this round's cards, so it is off by default and enabled by the environment
# switch once it has passed the gate on a working device.
_ROPE_RUN_ENV = "TILEOPS_VECA_MLA_ROPE_RUN"
# Bytes of one element of each dtype the kernel stages or stores.
_ELEM_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float8_e4m3fn": 1}


# The launch count can be pinned instead of queried: the driver's property call blocks on a
# card whose device info cannot be read (4 on this machine never returns), and a card that
# cannot report its core count still runs the kernel.
_BLOCKS_ENV = "TILEOPS_VECA_MLA_BLOCKS"

# How the scatter store is issued. The program the original form generated drained the store
# pipe (``asc_sync_pipe(PIPE_MTE3)``) before every single row, because the store's
# destination is the slot the token names and the scheduler cannot prove that two of them
# miss each other; it also read each slot with a scalar load from global memory. Both cost
# the store loop its throughput: the rows went out one at a time instead of as a stream.
# The op's contract makes distinct non-negative slots the caller's obligation, so the
# disjointness is declarable, and a step's slots can be staged once like its payload. The
# switch picks which repairs a build carries so they can be measured apart; the default is
# the form that has passed the gate.
_STORE_ENV = "TILEOPS_W4_MLA_STORE"
_STORE_BASE = "base"
_STORE_SLOT = "slot"
_STORE_NOCONF = "noconf"
_STORE_BOTH = "both"
# Measurement only, and it stores the WRONG rows on purpose: ignore the slots and store row i
# to cache row base + i, so the run moves the same bytes in the same shapes through a
# sequential address pattern. Isolates how much of the remaining time is the scatter itself
# rather than the kernel's issue rate. Never use it for a correctness result.
_STORE_SEQ = "seq-timing-only"
_STORE_MODES = (_STORE_BASE, _STORE_SLOT, _STORE_NOCONF, _STORE_BOTH, _STORE_SEQ)
_DEFAULT_STORE_MODE = _STORE_BOTH

# How tokens are handed out to blocks. The flat form gives every block the same slice of a
# round, so the last round is thin: with 16384 tokens, 56 blocks and 32 rows a round it is
# 256 tokens wide, and 8 of the 56 blocks carry it while the rest idle. The balanced form
# fixes each block to the same number of rows first and then walks them in rows-sized
# steps, so every block has the same total and the last round still uses them all; the
# difference is the whole tail round's lost parallelism.
_SPLIT_ENV = "TILEOPS_W4_MLA_SPLIT"
_SPLIT_FLAT = "flat"
_SPLIT_BALANCED = "balanced"
_DEFAULT_SPLIT = _SPLIT_BALANCED

# Versions of the staged payload. One version makes a step's loads wait for the previous
# step's stores to finish reading the row buffer, so a block's read and write directions
# alternate; with two the next step's loads are issued while the previous step's stores are
# still draining, which is the last few percent between the current time and the memory
# system's copy speed.
_VERS_ENV = "TILEOPS_W4_MLA_VERS"
_DEFAULT_VERS = 1

# L2 cache policy of the two directions, for the same reason as the causal-conv update: the
# compiler's UB->GM default (`NOTALLOC_KEEP`, copy.h `kStoreDefaultL2CacheCtrl = 4`) sends the
# 18.9 MB the prefill case writes straight to HBM. This cache is 150 MB, so the write cannot
# all be absorbed, but the 1 GiB flush that precedes the timed window leaves L2 full of clean
# lines: a write that allocates (`WBH_FV` = 8) lands in L2 and evicts a clean line for free,
# so the HBM side of the kernel is the read. The payload loads are streaming and never
# re-read, so they are told not to allocate (`NOTALLOC_KEEP` = 4). 0 keeps the default.
_STORE_L2_ENV = "TILEOPS_W4_MLA_STORE_L2"
_LOAD_L2_ENV = "TILEOPS_W4_MLA_LOAD_L2"
_STORE_L2_WRITE_BACK = 8
_LOAD_L2_NOTALLOC = 4


@functools.lru_cache(maxsize=1)
def _vector_blocks(fallback: int = 56) -> int:
    """The SKU's live vector-core count, or *fallback* when the driver cannot report one."""
    forced = os.environ.get(_BLOCKS_ENV, "")
    if forced:
        return int(forced)
    from tilelang.carver.arch.driver import get_num_vector_cores

    try:
        queried = get_num_vector_cores(device_id=0)
    except Exception:
        queried = None
    return int(queried) if queried else fallback


def _row_aligned(*widths: int) -> bool:
    """Whether every named row width in bytes starts an MTE transfer on its alignment."""
    return all(width % _MTE_ALIGNMENT == 0 for width in widths)


@functools.lru_cache(maxsize=64)
def _mla_cache_write_kernel(
    latent_dim: int,
    rope_dim: int,
    physical_tokens: int,
    in_dtype: str,
    cache_dtype: str,
    rope_layout: Optional[str],
    cos_sin_dtype: Optional[str],
    max_position: int,
    rows: int,
    threads: int,
    blocks: int,
    ablate: str = "",
    rope_run: bool = False,
    store_mode: str = _STORE_BASE,
    split: str = _SPLIT_FLAT,
    vers: int = _DEFAULT_VERS,
    store_l2: int = 0,
    load_l2: int = 0,
) -> Callable:
    tokens = T.dynamic("tokens")
    width = latent_dim + rope_dim
    half = rope_dim // 2
    quantized = cache_dtype == "float8_e4m3fn"
    # A zero-column half writes nothing and has no extent to build a rotation loop on.
    rope = rope_layout is not None and rope_dim > 0
    neox = rope_layout == "neox"
    # A staged slot removes the store loop's scalar load from global memory; the conflict
    # hint removes the pipe drain the scheduler places before every store.
    stage_slots = store_mode in (_STORE_SLOT, _STORE_BOTH, _STORE_SEQ)
    no_store_conflict = store_mode in (_STORE_NOCONF, _STORE_BOTH, _STORE_SEQ)
    # The cache holds one byte per value when it is FP8 whatever the payload dtype, and the
    # kernel writes it through a uint8 view, so every staged tile has one stored dtype.
    stored_dtype = "uint8" if quantized else in_dtype
    payload_elems = rows * width
    groups = (payload_elems + _LANES - 1) // _LANES
    # Resolved here, not inside the traced body: the eager builder rewrites a Python `or` into
    # a TIR `Or`, which collapses `8 or None` to the boolean 1 and silently changes the policy
    # (probe: work/perf/probe_l2_ctrl.py).
    store_ctrl = store_l2 if store_l2 else None
    load_ctrl = load_l2 if load_l2 else None
    # Both directions of a row move by DMA only where each of them starts a 32-byte-aligned
    # transfer: the token's rows of the payload and of the cos/sin table, and the cache row
    # its slot names.
    vectorized = _row_aligned(
        latent_dim * _ELEM_BYTES[in_dtype],
        rope_dim * _ELEM_BYTES[in_dtype],
        width * _ELEM_BYTES[cache_dtype],
        rope_dim * _ELEM_BYTES[cos_sin_dtype] if rope else _MTE_ALIGNMENT,
    )

    @T.macro
    def _write(KvC, KPe, Cache, Slots, Scale, Positions, CosSin):
        with T.Kernel(blocks) as bx:
            # One staged row: the latent columns, then the rope columns the rotation replaces.
            staged = T.alloc_shared((rows, width), in_dtype)
            if stage_slots:
                # One step's slots, moved by a single transfer instead of a scalar load a row.
                slots_ub = T.alloc_shared((rows,), "int64")
            if rope:
                rotated = T.alloc_shared((rows, rope_dim), in_dtype)
                cos_sin = T.alloc_shared((rows, rope_dim), cos_sin_dtype)
                if rope_run:
                    # A step's positions are usually consecutive, so the rows they name are
                    # one two-dimensional run the transfer engine moves in a single
                    # instruction; staging that run and picking a row out of it in shared
                    # memory replaces a gather instruction a token.
                    positions_ub = T.alloc_shared((rows,), "int64")
                    cos_sin_run = T.alloc_shared((rows, rope_dim), cos_sin_dtype)
            if quantized:
                # A whole number of vectors, so the encoder reads no lane of a shorter tile.
                quotient = T.alloc_shared((payload_elems + _LANES,), "float32")
                codes = T.alloc_shared((payload_elems + _LANES,), "uint8")
                factor = T.alloc_shared((1,), "float32")
                T.copy(Scale, factor)
            if vers > 1:
                # Let a step's loads be issued while the previous step's stores still drain.
                versioned = {staged: vers}
                if stage_slots:
                    versioned[slots_ub] = vers
                T.annotate_buffer_versions(versioned)
            for step in T.serial(
                T.ceildiv(T.ceildiv(tokens, blocks), rows)
                if split == _SPLIT_BALANCED
                else T.ceildiv(tokens, blocks * rows)
            ):
                if split == _SPLIT_BALANCED:
                    # Every block owns the same number of rows, so the rows still left for
                    # it enter the step's count and no block is idle in the last step.
                    owned = T.ceildiv(tokens, blocks)
                    base = bx * owned + step * rows
                    count = T.min(T.min(rows, owned - step * rows), tokens - base)
                else:
                    base = (step * blocks + bx) * rows
                    count = T.min(rows, tokens - base)
                if count > 0:
                    if vectorized:
                        if latent_dim > 0:
                            T.copy(
                                KvC[base : base + count, :],
                                staged[:count, 0:latent_dim],
                                l2_cache_ctrl=load_ctrl,
                            )
                        if rope_dim > 0:
                            T.copy(
                                KPe[base : base + count, :],
                                staged[:count, latent_dim:width],
                                l2_cache_ctrl=load_ctrl,
                            )
                            if rope:
                                if rope_run:
                                    T.copy(Positions[base : base + count], positions_ub[:count])
                                    if (
                                        positions_ub[0] >= 0
                                        and positions_ub[0] + count <= max_position
                                    ):
                                        T.copy(
                                            CosSin[
                                                positions_ub[0] : positions_ub[0] + count,
                                                :,
                                            ],
                                            cos_sin_run[:count, :],
                                        )
                                        with T.SimtVF(threads=threads):
                                            for i, j in T.Parallel(rows, rope_dim):
                                                if (
                                                    i < count
                                                    and T.cast(positions_ub[i], "int32")
                                                    >= T.cast(positions_ub[0], "int32")
                                                    and T.cast(positions_ub[i], "int32")
                                                    < T.cast(positions_ub[0], "int32") + count
                                                ):
                                                    cos_sin[i, j] = cos_sin_run[
                                                        T.cast(positions_ub[i], "int32")
                                                        - T.cast(positions_ub[0], "int32"),
                                                        j,
                                                    ]
                                        for i in T.serial(rows):
                                            if i < count:
                                                if (
                                                    T.cast(positions_ub[i], "int32")
                                                    < T.cast(positions_ub[0], "int32")
                                                    or T.cast(positions_ub[i], "int32")
                                                    >= T.cast(positions_ub[0], "int32") + count
                                                ):
                                                    T.copy(
                                                        CosSin[Positions[base + i], :],
                                                        cos_sin[i, :],
                                                    )
                                    else:
                                        for i in T.serial(rows):
                                            if i < count:
                                                T.copy(
                                                    CosSin[Positions[base + i], :],
                                                    cos_sin[i, :],
                                                )
                                else:
                                    for i in T.serial(rows):
                                        if i < count:
                                            T.copy(
                                                CosSin[Positions[base + i], :],
                                                cos_sin[i, :],
                                            )
                    else:
                        with T.SimtVF(threads=threads):
                            if latent_dim > 0:
                                for i, c in T.Parallel(
                                    rows, latent_dim, coalesced_width=T.int32(1)
                                ):
                                    if i < count:
                                        staged[i, c] = KvC[base + i, c]
                            if rope_dim > 0:
                                for i, c in T.Parallel(rows, rope_dim, coalesced_width=T.int32(1)):
                                    if i < count:
                                        staged[i, latent_dim + c] = KPe[base + i, c]
                                        if rope:
                                            cos_sin[i, c] = CosSin[Positions[base + i], c]
                    if rope:
                        # Each product and the sum round once in float32, and the pair's
                        # result rounds once to the payload dtype, as the reference evaluates
                        # it. The rotation reads the staged row, so k_pe is left alone.
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(rows, half, coalesced_width=T.int32(1)):
                                if i < count:
                                    if neox:
                                        left = T.cast(staged[i, latent_dim + j], "float32")
                                        right = T.cast(staged[i, latent_dim + half + j], "float32")
                                        cosine = T.cast(cos_sin[i, j], "float32")
                                        sine = T.cast(cos_sin[i, half + j], "float32")
                                        rotated[i, j] = T.cast(
                                            left * cosine - right * sine, in_dtype
                                        )
                                        rotated[i, half + j] = T.cast(
                                            right * cosine + left * sine, in_dtype
                                        )
                                    else:
                                        left = T.cast(staged[i, latent_dim + 2 * j], "float32")
                                        right = T.cast(staged[i, latent_dim + 2 * j + 1], "float32")
                                        cosine = T.cast(cos_sin[i, j], "float32")
                                        sine = T.cast(cos_sin[i, half + j], "float32")
                                        rotated[i, 2 * j] = T.cast(
                                            left * cosine - right * sine, in_dtype
                                        )
                                        rotated[i, 2 * j + 1] = T.cast(
                                            right * cosine + left * sine, in_dtype
                                        )
                        if not quantized:
                            # The stored row carries the rotated rope values, so one scatter
                            # store moves the token's whole row.
                            with T.SimtVF(threads=threads):
                                for i, c in T.Parallel(rows, rope_dim, coalesced_width=T.int32(1)):
                                    if i < count:
                                        staged[i, latent_dim + c] = rotated[i, c]
                    if quantized:
                        # Division, not a multiply by the reciprocal: the two round
                        # differently before the E4M3FN encode, and the stored code must be
                        # the one of value / scale.
                        with T.SimtVF(threads=threads):
                            if latent_dim > 0:
                                for i, c in T.Parallel(
                                    rows, latent_dim, coalesced_width=T.int32(1)
                                ):
                                    quotient[i * width + c] = T.min(
                                        T.max(
                                            T.cast(staged[i, c], "float32") / factor[0],
                                            T.float32(-_FP8_MAX),
                                        ),
                                        T.float32(_FP8_MAX),
                                    )
                            if rope_dim > 0:
                                for i, c in T.Parallel(rows, rope_dim, coalesced_width=T.int32(1)):
                                    if rope:
                                        held = T.cast(rotated[i, c], "float32")
                                    else:
                                        held = T.cast(staged[i, latent_dim + c], "float32")
                                    quotient[i * width + latent_dim + c] = T.min(
                                        T.max(held / factor[0], T.float32(-_FP8_MAX)),
                                        T.float32(_FP8_MAX),
                                    )
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for group in T.serial(groups):
                                encoded = T.simd.vcvt(
                                    T.simd.vld(quotient[group * _LANES]),
                                    "float8_e4m3fn",
                                    full,
                                    round="ROUND_R",
                                    sat=True,
                                    part=0,
                                )
                                T.simd.vsts(
                                    codes[group * _LANES],
                                    T.reinterpret(encoded, "uint8x256"),
                                    full,
                                    "PK4_B32",
                                )
                        # The saturating conversion encodes an overflow as the NaN code, so a
                        # NaN keeps its own code only where it is written back from the value.
                        with T.SimtVF(threads=threads):
                            if latent_dim > 0:
                                for i, c in T.Parallel(
                                    rows, latent_dim, coalesced_width=T.int32(1)
                                ):
                                    value = T.cast(staged[i, c], "float32")
                                    if T.isnan(value):
                                        bits = T.reinterpret(value, "uint32")
                                        codes[i * width + c] = T.cast(
                                            ((bits >> 24) & T.uint32(128)) | T.uint32(127),
                                            "uint8",
                                        )
                            if rope_dim > 0:
                                for i, c in T.Parallel(rows, rope_dim, coalesced_width=T.int32(1)):
                                    if rope:
                                        value = T.cast(rotated[i, c], "float32")
                                    else:
                                        value = T.cast(staged[i, latent_dim + c], "float32")
                                    if T.isnan(value):
                                        bits = T.reinterpret(value, "uint32")
                                        codes[i * width + latent_dim + c] = T.cast(
                                            ((bits >> 24) & T.uint32(128)) | T.uint32(127),
                                            "uint8",
                                        )
                    if vectorized:
                        if stage_slots:
                            # One transfer for the whole step's slots, issued with the loads
                            # so its latency overlaps the payload's rather than stalling a
                            # row at a time inside the store loop.
                            T.copy(Slots[base : base + count], slots_ub[:count])
                        for i in T.serial(rows):
                            if i < count:
                                if store_mode == _STORE_SEQ:
                                    slot = base + i
                                elif stage_slots:
                                    slot = slots_ub[i]
                                else:
                                    slot = Slots[base + i]
                                if slot >= 0:
                                    if no_store_conflict:
                                        # The caller owes distinct non-negative slots, so no
                                        # two stores of this call write the same cache row;
                                        # saying so lets them be issued back to back instead of
                                        # draining the store pipe one row at a time. Stated on
                                        # the buffer rather than on the region, because the
                                        # dependency analysis compares a region's symbolic
                                        # bounds and the row index here is a value read at
                                        # run time.
                                        T.assume_no_conflict(Cache)
                                    if quantized:
                                        T.copy(
                                            codes[i * width : (i + 1) * width],
                                            Cache[slot, 0:width],
                                            l2_cache_ctrl=store_ctrl,
                                        )
                                    else:
                                        T.copy(
                                            staged[i, :],
                                            Cache[slot, 0:width],
                                            l2_cache_ctrl=store_ctrl,
                                        )
                    else:
                        with T.SimtVF(threads=threads):
                            for i, c in T.Parallel(rows, width, coalesced_width=T.int32(1)):
                                if i < count:
                                    slot = Slots[base + i]
                                    if slot >= 0:
                                        if quantized:
                                            Cache[slot, c] = codes[i * width + c]
                                        else:
                                            Cache[slot, c] = staged[i, c]

    if rope and quantized:

        @T.prim_func
        def _mla_cache_write_fp8_rope(
            KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
            KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
            Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
            Slots: T.Tensor((tokens,), "int64"),  # type: ignore
            Scale: T.Tensor((1,), "float32"),  # type: ignore
            Positions: T.Tensor((tokens,), "int64"),  # type: ignore
            CosSin: T.Tensor((max_position, rope_dim), cos_sin_dtype),  # type: ignore
        ) -> None:
            _write(KvC, KPe, Cache, Slots, Scale, Positions, CosSin)

        return tilelang.compile(_mla_cache_write_fp8_rope, target="ascend", out_idx=[])

    if rope:

        @T.prim_func
        def _mla_cache_write_rope(
            KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
            KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
            Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
            Slots: T.Tensor((tokens,), "int64"),  # type: ignore
            Positions: T.Tensor((tokens,), "int64"),  # type: ignore
            CosSin: T.Tensor((max_position, rope_dim), cos_sin_dtype),  # type: ignore
        ) -> None:
            _write(KvC, KPe, Cache, Slots, None, Positions, CosSin)

        return tilelang.compile(_mla_cache_write_rope, target="ascend", out_idx=[])

    if quantized:

        @T.prim_func
        def _mla_cache_write_fp8(
            KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
            KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
            Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
            Slots: T.Tensor((tokens,), "int64"),  # type: ignore
            Scale: T.Tensor((1,), "float32"),  # type: ignore
        ) -> None:
            _write(KvC, KPe, Cache, Slots, Scale, None, None)

        return tilelang.compile(_mla_cache_write_fp8, target="ascend", out_idx=[])

    @T.prim_func
    def _mla_cache_write_16bit(
        KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
        KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
        Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
        Slots: T.Tensor((tokens,), "int64"),  # type: ignore
    ) -> None:
        _write(KvC, KPe, Cache, Slots, None, None, None)

    return tilelang.compile(_mla_cache_write_16bit, target="ascend", out_idx=[])


class AscendMLAKVCacheWriteKernel(Kernel, MLAKVCacheWriteFwdInterface):
    """Stage one step's whole rows in UB, then write each into the row its slot names."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: MLAKVCacheWriteCall) -> str | None:
        if call.dtype not in (torch.float16, torch.bfloat16):
            return f"serves float16 or bfloat16 payloads, got {call.dtype}"
        if call.cache_dtype not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn):
            return f"serves a float16, bfloat16 or float8_e4m3fn cache, got {call.cache_dtype}"
        if call.cache_dtype != torch.float8_e4m3fn and call.cache_dtype != call.dtype:
            return "a 16-bit cache needs the payload's dtype"
        if call.latent_dim < 0 or call.rope_dim < 0 or call.row_width <= 0:
            return "requires non-negative column counts and at least one column"
        if call.num_pages <= 0 or call.page_size <= 0:
            return "requires a cache of at least one row"
        if call.fuse_rope and call.rope_dim % 2:
            return "a rotated k_pe needs an even rope_dim"
        if call.fuse_rope and call.cos_sin_dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            return f"serves a float16, bfloat16 or float32 cos/sin table, got {call.cos_sin_dtype}"
        return super().refusal(call)

    def __init__(self, call: MLAKVCacheWriteCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.quantized = call.quantized
        self.rope = call.fuse_rope and call.rope_dim > 0
        self.physical_tokens = call.physical_tokens
        self.row_width = call.row_width
        self._run = _mla_cache_write_kernel(
            call.latent_dim,
            call.rope_dim,
            call.physical_tokens,
            self.dtype_to_str(call.dtype),
            self.dtype_to_str(call.cache_dtype),
            call.rope_layout if call.fuse_rope else None,
            self.dtype_to_str(call.cos_sin_dtype) if call.fuse_rope else None,
            call.max_position if call.fuse_rope else 0,
            _ROWS or (_ROWS_FP8 if call.quantized else _ROWS_16BIT),
            _THREADS,
            _vector_blocks(),
            os.environ.get("TILEOPS_VECA_MLA_ABLATE", ""),
            os.environ.get(_ROPE_RUN_ENV, "") == "1",
            os.environ.get(_STORE_ENV, "") or _DEFAULT_STORE_MODE,
            os.environ.get(_SPLIT_ENV, "") or _DEFAULT_SPLIT,
            int(os.environ.get(_VERS_ENV, "") or _DEFAULT_VERS),
            int(os.environ.get(_STORE_L2_ENV, "") or _STORE_L2_WRITE_BACK),
            int(os.environ.get(_LOAD_L2_ENV, "") or _LOAD_L2_NOTALLOC),
        )

    def forward(
        self,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        scale: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
    ) -> None:
        """Write the rows the slots name; see the interface for the contract."""
        # A call of no tokens writes nothing, and the cache it is handed still holds
        # elements, so the launch is skipped here rather than given a zero-row step.
        if kv_c.shape[0] == 0:
            return
        self._require_devices(kv_c=kv_c, k_pe=k_pe, kv_cache=kv_cache, slot_mapping=slot_mapping)
        # A slot indexes the cache as one flat run of rows, so the kernel reads the
        # three-dimensional cache the manifest declares as rows of row_width elements. An
        # FP8 cache is stored one byte per value, which the kernel writes as uint8.
        cache = kv_cache.view(self.physical_tokens, self.row_width)
        args = [kv_c, k_pe, cache.view(torch.uint8) if self.quantized else cache, slot_mapping]
        if self.quantized:
            args.append(scale)
        if self.rope:
            args += [positions, cos_sin_cache]
        self._run(*args)


register_kernel_type("MLAKVCacheWriteFwdOp", "ascend", AscendMLAKVCacheWriteKernel)
