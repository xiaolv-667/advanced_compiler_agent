"""Ascend merge of two attention states: keep-folded value body image (experiment).

Same tiling, copies and L2 policy (load=4 / store=0) as the shipped
``merge_attention_states.AscendMergeAttentionStatesKernel``.  The only change is where the
per-state emptiness mask (``keep_a`` / ``keep_b``) is applied:

  shipped : value body does ``where(keep_a > 0, va, 0) * wa + where(keep_b > 0, vb, 0) * wb``
            per element (two compares + two selects + two per-element keep loads).
  this    : the *row* body, which already owns the per-row mask, zeroes the whole value row
            of ``va`` / ``vb`` when that state's LSE is ``-inf`` (the mask is 0 only then).
            The value body is then plain ``cast(va * wa + vb * wb)``.

Bit-exact to the shipped kernel: ``keep_a == 0`` implies ``wa == 0``, and the shipped value
is ``0 * 0 = 0``; zeroing the bf16/fp16 row first gives exactly ``0 * 0`` too, including the
NaN/Inf payload cases the mask exists for.  When ``keep_a == 1`` the row is untouched, so a
finite LSE whose weight underflowed keeps its NaN (NaN * 0 = NaN) exactly as before.

The zeroing branch is only taken for rows whose LSE is ``-inf``; dense inputs never enter it.

Env gate ``TILEOPS_MERGE_STATES_IMPL=v2`` is required; the module never touches the registry.
"""

from __future__ import annotations

import os

from tileops.kernels.ascend.attention import merge_attention_states as _base

__all__ = ["AscendMergeAttentionStatesV2Kernel"]

_IMPL_ENV = "TILEOPS_MERGE_STATES_IMPL"

if _base.T is not None:
    import functools

    T = _base.T
    tilelang = _base.tilelang

    @T.macro
    def _merge_rows_body_v2(
        sa_ub,
        sb_ub,
        wa_ub,
        wb_ub,
        lse_ub,
        keep_a_ub,
        keep_b_ub,
        va_ub,
        vb_ub,
        rows: int,
        row_count,
        threads: int,
        width: int,
    ) -> None:
        """Shipped row math plus: zero the unused state's whole value row (mask 0)."""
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
                    if state_a == negative_infinity:
                        for j in T.serial(width):
                            va_ub[i * width + j] = T.cast(0, va_ub.dtype)
                    if state_b == negative_infinity:
                        for j in T.serial(width):
                            vb_ub[i * width + j] = T.cast(0, vb_ub.dtype)

    @T.macro
    def _merge_values_body_v2(
        va_ub,
        vb_ub,
        v_ub,
        wa_ub,
        wb_ub,
        rows: int,
        width: int,
        threads: int,
        coalesced_width: int,
    ) -> None:
        """Value merge with the emptiness mask already folded into the loaded rows."""
        with T.SimtVF(threads=threads):
            for i, j in T.Parallel(
                rows,
                width,
                coalesced_width=(None if coalesced_width == 0 else T.int32(coalesced_width)),
            ):
                element = i * width + j
                v_ub[element] = T.cast(
                    T.cast(va_ub[element], "float32") * wa_ub[i]
                    + T.cast(vb_ub[element], "float32") * wb_ub[i],
                    v_ub.dtype,
                )

    @T.macro
    def _merge_values_body_v2h(
        va_ub,
        vb_ub,
        v_ub,
        wa_ub,
        wb_ub,
        rows: int,
        width: int,
        lanes: int,
        chunks: int,
    ) -> None:
        """Row-major value body: one thread per (row, lane); weights hoisted per row.

        ``lanes`` threads cooperate on each row, each walking ``chunks`` elements at stride
        ``lanes``.  ``wa_ub[i]`` / ``wb_ub[i]`` are loaded once per thread instead of once
        per element, which the flat ``T.Parallel(rows, width)`` form could not hoist.
        """
        with T.SimtVF(threads=rows * lanes):
            for i, l in T.Parallel(rows, lanes):
                w_a = wa_ub[i]
                w_b = wb_ub[i]
                for k in T.serial(chunks):
                    j = l + k * lanes
                    if j < width:
                        element = i * width + j
                        v_ub[element] = T.cast(
                            T.cast(va_ub[element], "float32") * w_a
                            + T.cast(vb_ub[element], "float32") * w_b,
                            v_ub.dtype,
                        )

    @functools.lru_cache(maxsize=64)
    def _merge_states_v2(
        dim: int,
        dtype: str,
        rows_per_tile: int,
        tile_elems: int,
        blocks: int,
        stages: int,
        rows_threads: int,
        value_threads: int,
        coalesced_width: int,
        hoist: int,
    ):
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
                    if first < rows:
                        row_count = T.min(rows_per_tile, rows - first)
                        T.copy(Sa[first : first + row_count], sa[:row_count], l2_cache_ctrl=4)
                        T.copy(Sb[first : first + row_count], sb[:row_count], l2_cache_ctrl=4)
                        if dim > 0:
                            count = T.min(tile_elems, total - begin)
                            # The row body zeroes unused value rows, so the value rows must
                            # be in UB before it runs.
                            T.copy(Va[begin : begin + count], va[:count], l2_cache_ctrl=4)
                            T.copy(Vb[begin : begin + count], vb[:count], l2_cache_ctrl=4)
                            _merge_rows_body_v2(
                                sa,
                                sb,
                                wa,
                                wb,
                                lse,
                                keep_a,
                                keep_b,
                                va,
                                vb,
                                rows_per_tile,
                                row_count,
                                rows_threads,
                                dim,
                            )
                            if hoist:
                                _lanes = 8
                                _merge_values_body_v2h(
                                    va,
                                    vb,
                                    values,
                                    wa,
                                    wb,
                                    rows_per_tile,
                                    dim,
                                    _lanes,
                                    (dim + _lanes - 1) // _lanes,
                                )
                            else:
                                _merge_values_body_v2(
                                    va,
                                    vb,
                                    values,
                                    wa,
                                    wb,
                                    rows_per_tile,
                                    dim,
                                    value_threads,
                                    coalesced_width,
                                )
                            T.copy(values[:count], V[begin : begin + count], l2_cache_ctrl=0)
                        else:
                            _base._merge_rows_body(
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
                        T.copy(lse[:row_count], S[first : first + row_count], l2_cache_ctrl=0)

        return tilelang.compile(main, target="ascend", out_idx=[4, 5])


class AscendMergeAttentionStatesV2Kernel(_base.AscendMergeAttentionStatesKernel):
    """Shipped merge kernel with the emptiness mask folded into the row body."""

    impl_tag = "v2"

    def __init__(self, dim, dtype, config=None, device_index=None):
        if _base._ASCEND_IMPORT_ERROR is not None:
            raise ImportError(
                "AscendMergeAttentionStatesV2Kernel requires tilelang.ascend, which failed "
                f"to import: {_base._ASCEND_IMPORT_ERROR}"
            ) from _base._ASCEND_IMPORT_ERROR
        mode = os.environ.get(_IMPL_ENV, "")
        if mode not in ("v2", "v2h"):
            raise RuntimeError(
                f"{type(self).__name__} is an experiment image: set {_IMPL_ENV}=v2|v2h"
            )
        type(self).impl_tag = mode
        # Skip the base __init__ (it would compile the shipped image); keep its field names
        # and UB-budget check, then build this image instead.
        _base.Kernel.__init__(self, device_index=device_index)
        self.dim = dim
        self.dtype = dtype
        rows_per_tile = _base._tile_rows(dim)
        staged = _base._staged_ub_bytes(rows_per_tile, dim, _base._NUM_STAGES)
        assert staged <= _base._UB_BUDGET_BYTES, (
            f"rows_per_tile={rows_per_tile} at dim={dim} and {_base._NUM_STAGES} stages needs "
            f"{staged} B of UB > budget {_base._UB_BUDGET_BYTES} B"
        )
        self.kernel = _merge_states_v2(
            dim,
            self.dtype_str,
            rows_per_tile,
            rows_per_tile * dim,
            _base._num_blocks(),
            _base._NUM_STAGES,
            _base._row_threads(rows_per_tile),
            _base._value_threads(rows_per_tile * dim),
            0,
            1 if mode == "v2h" else 0,
        )
        self.init_config(config)
