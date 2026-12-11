"""Ascend merge of two normalized attention states with natural-log partition weights."""

import functools
from typing import ClassVar, Optional

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.attention.call_spec import (
    MergeAttentionStatesCall,
    MergeAttentionStatesFwdInterface,
)
from tileops.kernels.kernel_base import Entry, Kernel, vector_aligned

try:
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.carver.arch.driver import get_num_vector_cores

    _ASCEND_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as exc:  # pragma: no cover - exercised only off-Ascend
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    get_num_vector_cores = None  # type: ignore[assignment]
    _ASCEND_IMPORT_ERROR = exc

__all__ = ["AscendMergeAttentionStatesKernel"]

# Vector-core UB budget per core, in bytes. Three staged value tiles, seven float32 row
# tiles and the copies' staging all have to fit inside it; the elementwise pilots
# (softplus.py, elu.py) discovered the same ceiling through real compile failures.
_UB_BUDGET_BYTES = 216 * 1024
# Conservative fallback vector-core count if get_num_vector_cores() raises or returns a
# falsy value: this box's live query (56 on Ascend950PR / dav-3510), which is also the grid
# the first schedule sweep measured fastest (93.1% MBU at 56 blocks, 84% at 32).
_FALLBACK_VECTOR_CORES = 56
# Persistent-grid ceiling: one block per vector core is the measured optimum here, and
# beyond it the per-block share of the copies only shrinks (72 blocks measured slower than
# 56), so a device that reports more cores than this stays at this count.
_MAX_BLOCKS = 64
# Hard Ascend SIMT ceiling (dev_process.md §7.5): __launch_bounds__ above 2048 fails.
_MAX_THREADS = 2048
# Value elements per persistent tile. Three staged 16-bit buffers of this size plus the row
# tiles use ~150 KB of the 216 KB budget for every manifest width (128/37/96/576/32), which
# leaves room for the copies' staging; the first sweep measured 12288-16384 tiles at 92-93%
# MBU against 41% for a 4096 tile.
_TILE_ELEMS = 12288
# Rows per tile are capped so the seven float32 row tiles stay well below one value tile
# (7 * 256 * 4 B = 7 KB); a narrow head widens the tile to this many rows and stops.
_MAX_TILE_ROWS = 256
# One 32-byte Ascend DMA block holds 16 half-precision elements. Keeping a tile's element
# count a multiple of this keeps the gm offset of every tile 32-byte aligned, so no tile
# copy ever starts mid-block.
_DMA_ELEMS = 16
# Pipeline depth of the persistent main loop. The body is DMA-bound (arithmetic intensity
# 0.38 FLOP/byte), so the second stage is what overlaps the next tile's gm->ub copies with
# this tile's vector work: the first sweep measured 0.70 ms at depth 2 against 0.94 ms at
# depth 1 for the same 8192-element tile, and 0.56 ms at 12288-16384.
_NUM_STAGES = 2
# Rows per tile when the call has no value columns, so only the tiles' row buffers exist.
_LSE_ONLY_TILE_ROWS = 256


def _floor_pow2(value: int) -> int:
    """Largest power of two ``<= value`` (``value >= 1``)."""
    power = 1
    while power * 2 <= value:
        power *= 2
    return power


@functools.lru_cache(maxsize=1)
def _num_blocks(fallback: int = _FALLBACK_VECTOR_CORES) -> int:
    """Persistent-grid block count: one block per vector core, capped at ``_MAX_BLOCKS``.

    Live-queries the device (``get_num_vector_cores``) instead of hard-coding one SKU, but
    never at module import: importing this module must stay a no-NPU-touch no-op, and the
    ``lru_cache`` makes it one query per process either way. The queried count is used as
    reported rather than floored to a power of two (the elementwise pilots' choice): this
    box reports 56 and 56 blocks measured fastest, while flooring it to 32 cost 9 points of
    MBU on the largest manifest case (see ``_TILE_ELEMS``).
    """
    try:
        queried = get_num_vector_cores(device_id=0)
    except Exception:
        queried = None
    if not queried:
        return fallback
    return min(int(queried), _MAX_BLOCKS)


def _tile_rows(dim: int) -> int:
    """Rows per persistent tile: as many as fill ``_TILE_ELEMS`` columns of *dim*.

    The product is then nudged down to a multiple of ``_DMA_ELEMS`` so each tile copy starts
    on a 32-byte block boundary even for a head width that is no power of two (37, 96, 576).
    """
    if dim <= 0:
        return _LSE_ONLY_TILE_ROWS
    rows = min(_MAX_TILE_ROWS, max(1, _TILE_ELEMS // dim))
    while rows > 1 and (rows * dim) % _DMA_ELEMS:
        rows -= 1
    return rows


def _staged_ub_bytes(rows_per_tile: int, dim: int, stages: int) -> int:
    """UB bytes one persistent block carries: every staged value tile plus the row tiles.

    Three value tiles (two in, one out) of ``rows_per_tile * dim`` storage-dtype elements --
    16-bit here, so two bytes each -- and seven float32 row tiles. Used to hold the tiling to
    ``_UB_BUDGET_BYTES`` when a width or stage count changes.
    """
    value_bytes = 3 * rows_per_tile * dim * 2
    row_bytes = 7 * rows_per_tile * 4
    return stages * (value_bytes + row_bytes)


def _row_threads(rows_per_tile: int) -> int:
    """Lanes for the per-row region: one per row, rounded up, capped at the SIMT ceiling."""
    return max(32, min(_MAX_THREADS, _floor_pow2(max(1, rows_per_tile))))


def _value_threads(tile_elems: int) -> int:
    """Lanes for the value region: eight 16-bit elements (one 16-byte access) per lane.

    The elementwise pilots' untuned layout was one such access per lane (softplus.py
    ``_layout_for_call``'s ``_MAX_THREADS`` over a 16384-element tile); the power-of-two
    rounding keeps a head width that is no power of two (576, 37) on a legal lane count.
    """
    return max(32, min(_MAX_THREADS, _floor_pow2(max(_DMA_ELEMS, tile_elems)) // 8))


if T is not None:

    @T.macro
    def _merge_rows_body(
        sa_ub,
        sb_ub,
        wa_ub,
        wb_ub,
        lse_ub,
        keep_a_ub,
        keep_b_ub,
        rows: int,
        row_count,
        threads: int,
    ) -> None:
        """Per-row merge weights, natural-log LSE and emptiness masks, in float32.

        Operation for operation the workload's reference program
        (``workloads/attention/merge_states.py``): ``m = max(sa, sb)`` with ``-inf`` replaced
        by 0, two exponentials against ``m``, the two weights ``e / max(total, 1)``, and
        ``s = log(total) + m`` -- which is ``-inf`` when both states are empty, because the
        guard keeps the reference's ``log(0)``. ``keep_*`` carries the reference's
        ``where(s == -inf, 0, v)`` mask: a state whose LSE is ``-inf`` contributes nothing
        even when its unused values are NaN, while a *finite* LSE whose weight underflowed
        to zero keeps its NaN (the reference multiplies before the cast, so NaN * 0 is NaN).

        A ``@T.macro``, not a plain Python helper (code-style.md: sub-routines use
        ``@T.macro``) -- TileLang's eager builder only rewrites macro/prim_func bodies, so an
        undecorated helper's ``for i in T.Parallel(...)`` fails with ``TypeError: 'ForFrame'
        object is not iterable``.
        """
        with T.SimtVF(threads=threads):
            for i in T.Parallel(rows):
                if i < row_count:
                    zero = T.cast(0, "float32")
                    one = T.cast(1.0, "float32")
                    negative_infinity = T.cast(float("-inf"), "float32")
                    state_a = sa_ub[i]
                    state_b = sb_ub[i]
                    maximum = T.max(state_a, state_b)
                    safe = T.if_then_else(maximum == negative_infinity, zero, maximum)
                    weight_a = T.exp(state_a - safe)
                    weight_b = T.exp(state_b - safe)
                    total = weight_a + weight_b
                    denominator = T.max(total, one)
                    wa_ub[i] = weight_a / denominator
                    wb_ub[i] = weight_b / denominator
                    lse_ub[i] = T.if_then_else(total > zero, T.log(total) + safe, negative_infinity)
                    keep_a_ub[i] = T.if_then_else(state_a == negative_infinity, zero, one)
                    keep_b_ub[i] = T.if_then_else(state_b == negative_infinity, zero, one)

    @T.macro
    def _merge_values_body(
        va_ub,
        vb_ub,
        v_ub,
        wa_ub,
        wb_ub,
        keep_a_ub,
        keep_b_ub,
        rows: int,
        width: int,
        threads: int,
        coalesced_width: int,
    ) -> None:
        """Merge the value columns of ``rows`` rows in float32, cast at the boundary.

        The rows are a contiguous flat slab (row ``i`` owns ``[i * width, (i + 1) * width)``),
        so the flattened ``(rows, width)`` iteration reads and writes adjacent elements and
        the compiler vectorizes it. Both products are accumulated in float32 and only the
        store returns to the storage dtype (code-style.md's fp16/bf16 promotion rule).
        """
        with T.SimtVF(threads=threads):
            for i, j in T.Parallel(
                rows,
                width,
                coalesced_width=(None if coalesced_width == 0 else T.int32(coalesced_width)),
            ):
                zero = T.cast(0, "float32")
                element = i * width + j
                value_a = T.if_then_else(
                    keep_a_ub[i] > zero, T.cast(va_ub[element], "float32"), zero
                )
                value_b = T.if_then_else(
                    keep_b_ub[i] > zero, T.cast(vb_ub[element], "float32"), zero
                )
                v_ub[element] = T.cast(value_a * wa_ub[i] + value_b * wb_ub[i], v_ub.dtype)

    @functools.lru_cache(maxsize=64)
    def _merge_states(
        dim: int,
        dtype: str,
        rows_per_tile: int,
        tile_elems: int,
        blocks: int,
        stages: int,
        rows_threads: int,
        value_threads: int,
        coalesced_width: int,
    ):
        """Persistent, row-tiled merge kernel.

        One tile is ``rows_per_tile`` whole rows: ``rows_per_tile * dim`` contiguous value
        elements plus ``rows_per_tile`` scalars of each LSE, so every GM copy is a single
        contiguous transfer and no copy ever straddles a row. The row count is dynamic (the
        op resolves it per call), which is why the tensors are declared 1-D with two dynamic
        symbols: the value slab ``(total,)`` and the row vectors ``(rows,)``, with
        ``total == rows * dim``.

        ``dim == 0`` is a legal call (an empty value tensor with real LSE rows): the whole
        value path, including both shared tiles, is traced out, and only the row path runs.

        Args:
            dim: Value width. ``0`` traces the LSE-only program.
            dtype: Storage dtype of the value tensors, as a TileLang dtype string.
            rows_per_tile: Rows per tile (``_tile_rows``).
            tile_elems: ``rows_per_tile * dim``, the value elements per tile.
            blocks: Persistent grid size (``_num_blocks``).
            stages: Pipeline depth of the main loop (``_NUM_STAGES``).
            rows_threads: Lanes for the per-row region.
            value_threads: Lanes for the value region.
            coalesced_width: ``T.Parallel`` coalescing hint, ``0`` to omit it.

        Returns:
            The compiled program: 1-D ``(Va, Sa, Vb, Sb)`` in, ``(V, S)`` out.
        """
        total = T.dynamic("total")
        rows = T.dynamic("rows")

        @T.prim_func
        def main(
            Va: T.Tensor((total,), dtype),
            Sa: T.Tensor((rows,), "float32"),
            Vb: T.Tensor((total,), dtype),
            Sb: T.Tensor((rows,), "float32"),
            V: T.Tensor((total,), dtype),
            S: T.Tensor((rows,), "float32"),
        ):
            with T.Kernel(blocks) as bx:
                sa = T.alloc_shared((rows_per_tile,), "float32")
                sb = T.alloc_shared((rows_per_tile,), "float32")
                wa = T.alloc_shared((rows_per_tile,), "float32")
                wb = T.alloc_shared((rows_per_tile,), "float32")
                lse = T.alloc_shared((rows_per_tile,), "float32")
                keep_a = T.alloc_shared((rows_per_tile,), "float32")
                keep_b = T.alloc_shared((rows_per_tile,), "float32")
                if dim > 0:
                    va = T.alloc_shared((tile_elems,), dtype)
                    vb = T.alloc_shared((tile_elems,), dtype)
                    values = T.alloc_shared((tile_elems,), dtype)
                    if stages > 1:
                        # Buffers live one stage behind each other only in the pipelined
                        # program; at depth 1 a second version would be dead allocation.
                        T.annotate_buffer_versions(
                            {
                                va: stages,
                                vb: stages,
                                values: stages,
                                sa: stages,
                                sb: stages,
                                wa: stages,
                                wb: stages,
                                lse: stages,
                                keep_a: stages,
                                keep_b: stages,
                            }
                        )
                # With no value columns the loop walks the row vectors alone, so its trip
                # count must come from `rows`; `total` is zero and cannot bound it.
                iterations = (
                    T.ceildiv(total, blocks * tile_elems)
                    if dim > 0
                    else T.ceildiv(rows, blocks * rows_per_tile)
                )
                for step in (
                    T.Pipelined(iterations, num_stages=stages)
                    if stages > 1
                    else T.serial(iterations)
                ):
                    work = step * blocks + bx
                    first = work * rows_per_tile
                    begin = work * tile_elems
                    # Equal to `begin < total` whenever the call has value columns, and it
                    # is the guard that still makes sense for the LSE-only program.
                    if first < rows:
                        row_count = T.min(rows_per_tile, rows - first)
                        T.copy(Sa[first : first + row_count], sa[:row_count])
                        T.copy(Sb[first : first + row_count], sb[:row_count])
                        _merge_rows_body(
                            sa,
                            sb,
                            wa,
                            wb,
                            lse,
                            keep_a,
                            keep_b,
                            rows_per_tile,
                            row_count,
                            rows_threads,
                        )
                        if dim > 0:
                            # `total` is a multiple of `begin`'s stride, so this count is a
                            # whole number of rows: the last tile is short, never partial.
                            count = T.min(tile_elems, total - begin)
                            T.copy(Va[begin : begin + count], va[:count])
                            T.copy(Vb[begin : begin + count], vb[:count])
                            _merge_values_body(
                                va,
                                vb,
                                values,
                                wa,
                                wb,
                                keep_a,
                                keep_b,
                                rows_per_tile,
                                dim,
                                value_threads,
                                coalesced_width,
                            )
                            T.copy(values[:count], V[begin : begin + count])
                        T.copy(lse[:row_count], S[first : first + row_count])

        return tilelang.compile(main, target="ascend", out_idx=[4, 5])


class AscendMergeAttentionStatesKernel(Kernel, MergeAttentionStatesFwdInterface):
    """Merge two attention states row by row in one pass over the flattened token/head rows.

    A pure vector op: ``v = (v_a * e^{s_a - m} + v_b * e^{s_b - m}) / (e^{s_a - m} +
    e^{s_b - m})`` and ``s = m + log(e^{s_a - m} + e^{s_b - m})`` with ``m = max(s_a, s_b)``,
    every weight in float32 and only the two stores back to the storage dtypes. The
    numerical contract (a ``-inf`` state contributes nothing and two of them merge to
    ``s = -inf, v = 0``; a finite state whose weight underflows still contributes its NaN)
    is the op's, stated here because a kernel comment does not reach the caller.

    Tiling and its evidence are in ``_merge_states``: a persistent grid over the flattened
    rows, one contiguous gm->ub copy per value slab and one ub->gm copy back, so the
    arithmetic intensity is 0.38 FLOP/byte and the op is measured on MBU, not MFU.

    One deviation, outside the documented input domain: an LSE of ``+inf`` or a NaN LSE is
    not a contract input, and where the reference program's ``log(0)``/``+inf`` arithmetic
    would return NaN for such a row this kernel returns ``s = -inf``; every finite and
    ``-inf`` LSE row matches the reference operation for operation.

    ``devices`` is NPU only; ``supported_archs`` is left ``None`` -- there is no Ascend
    SoC-version gate to replace the CUDA family's SM-version one (``Kernel._check_arch``
    skips the check entirely when ``supported_archs is None``).
    """

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: MergeAttentionStatesCall) -> Optional[str]:
        """Serve every 16-bit value width, including a zero width, and nothing else.

        The manifest's ``T`` is ``float16 | bfloat16`` and the LSE side is declared float32
        by the signature, so a call with another value dtype is outside the contract this
        implementation can honour; a negative width names no tensor the signature allows.

        Args:
            call: The call this implementation is asked about.

        Returns:
            ``None`` when it serves the call, else why it does not.
        """
        if call.dtype not in (torch.float16, torch.bfloat16):
            return f"serves float16 and bfloat16 values, got {call.dtype}"
        if call.dim is None or call.dim < 0:
            return f"requires a non-negative value width, got {call.dim}"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: MergeAttentionStatesCall) -> Entry:
        index = call.device.index if call.device is not None else None
        return (call.dim, call.dtype, index), lambda: cls(call.dim, call.dtype, device_index=index)

    def __init__(self, dim, dtype, config=None, device_index=None):
        if _ASCEND_IMPORT_ERROR is not None:
            raise ImportError(
                "AscendMergeAttentionStatesKernel requires tilelang.ascend, which failed to "
                f"import: {_ASCEND_IMPORT_ERROR}"
            ) from _ASCEND_IMPORT_ERROR
        super().__init__(device_index=device_index)
        self.dim = dim
        self.dtype = dtype
        rows_per_tile = _tile_rows(dim)
        staged = _staged_ub_bytes(rows_per_tile, dim, _NUM_STAGES)
        assert staged <= _UB_BUDGET_BYTES, (
            f"rows_per_tile={rows_per_tile} at dim={dim} and {_NUM_STAGES} stages needs "
            f"{staged} B of UB > budget {_UB_BUDGET_BYTES} B"
        )
        self.kernel = _merge_states(
            dim,
            self.dtype_str,
            rows_per_tile,
            rows_per_tile * dim,
            _num_blocks(),
            _NUM_STAGES,
            _row_threads(rows_per_tile),
            _value_threads(rows_per_tile * dim),
            0,
        )
        self.init_config(config)

    @property
    def default_config(self):
        rows_per_tile = _tile_rows(self.dim)
        return {
            "blocks": _num_blocks(),
            "rows_per_tile": rows_per_tile,
            "tile_elems": rows_per_tile * self.dim,
            "num_stages": _NUM_STAGES,
            "rows_threads": _row_threads(rows_per_tile),
            "value_threads": _value_threads(rows_per_tile * self.dim),
        }

    def forward(self, v_a, s_a, v_b, s_b):
        """Merge the two states of every row; nothing is written in place.

        Args:
            v_a: First normalized values ``[tokens, heads, dim]`` in ``self.dtype``.
            s_a: First natural-log LSE ``[tokens, heads]``, float32; -inf means empty.
            v_b: Second normalized values, same layout and dtype as *v_a*.
            s_b: Second natural-log LSE, same layout and dtype as *s_a*.

        Returns:
            New ``(v [tokens, heads, dim], s [tokens, heads])`` tensors in the input dtypes.

        Raises:
            ValueError: A tensor is not on an NPU device, or a shape disagrees with the
                compiled specialization.
        """
        self._require_devices(v_a=v_a, s_a=s_a, v_b=v_b, s_b=s_b)
        tokens, heads, dim = v_a.shape
        rows = tokens * heads
        if dim != self.dim:
            raise ValueError(f"{type(self).__name__} was built for dim={self.dim}, got {dim}")
        if rows == 0:
            return (
                torch.empty(v_a.shape, dtype=v_a.dtype, device=v_a.device),
                torch.empty(s_a.shape, dtype=s_a.dtype, device=s_a.device),
            )
        # The kernel reads the value slab as one flat vector, so every input is made
        # contiguous and, where its storage does not start on a 16-byte boundary, copied.
        values, weights = self.kernel(_flat(v_a), _flat(s_a), _flat(v_b), _flat(s_b))
        return values.view(tokens, heads, dim), weights.view(tokens, heads)


def _flat(tensor: torch.Tensor) -> torch.Tensor:
    """*tensor* as the contiguous 1-D vector the compiled program reads or writes."""
    return vector_aligned(tensor.contiguous()).view(-1)


register_kernel_type("MergeAttentionStatesFwdOp", "ascend", AscendMergeAttentionStatesKernel)
