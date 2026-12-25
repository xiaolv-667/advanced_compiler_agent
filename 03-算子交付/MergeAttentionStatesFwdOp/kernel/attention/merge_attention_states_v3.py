"""Ascend merge of two attention states: SimdVF value-body image (experiment).

Same tiling, copies and L2 policy (load=4 / store=0) as the shipped
``merge_attention_states.AscendMergeAttentionStatesKernel`` (v2 value body).  The only change
is the *value* region for widths that are a multiple of 128 (the manifest's 128-wide
cascade): the flat SIMT ``T.Parallel(rows, width)`` body is replaced by a 64-lane SimdVF
body, one row at a time:

  * the two per-row float32 weights are broadcast from UB once per row (``BRC_B32``),
  * a 128-element row is read as one 16-bit vector, split into fp32 even/odd halves with
    ``vcvt``, multiplied/added in fp32, converted back and merged with ``vor``/``vsts``.

The row body also drops the two ``keep_a`` / ``keep_b`` UB writes: with the emptiness mask
folded into the row body (``-inf`` => that state's value row is zeroed) no value body reads
them any more.  Widths that are not a multiple of 128 keep the shipped SIMT value body.

Bit-exactness: the SIMT body contracts to ``fma(a, wa, round(b * wb))``; the SimdVF body
reproduces exactly that with ``vmul(b, wb)`` followed by ``vmadd(dst=a, wa, product)`` before
the ``vcvt`` back to the storage dtype.  (``vmul + vmul + vadd`` and the opposite contraction
each differ by 1 ULP on the strided fp16 case.)  The bitwise checker compares all 15 shapes
against the shipped kernel.

Env gate ``TILEOPS_MERGE_STATES_IMPL=v3`` is required; the module never touches the registry.
Since 2026-12-24 23:55 the default kernel (`merge_attention_states.py`) carries this body for
``dim % 128 == 0``; this image is kept only as the pre-flip reference (it is semantically
identical to the new default).
"""

from __future__ import annotations

import os

from tileops.kernels.ascend.attention import merge_attention_states as _base

__all__ = ["AscendMergeAttentionStatesV3Kernel"]

_IMPL_ENV = "TILEOPS_MERGE_STATES_IMPL"

if _base.T is not None:
    import functools

    T = _base.T
    tilelang = _base.tilelang

    @T.macro
    def _merge_rows_body_v3(
        sa_ub,
        sb_ub,
        wa_ub,
        wb_ub,
        lse_ub,
        va_ub,
        vb_ub,
        rows: int,
        row_count,
        threads: int,
        width: int,
    ) -> None:
        """Row math + zeroing of an empty state's value row, without the dead keep masks."""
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
                    if state_a == negative_infinity:
                        for j in T.serial(width):
                            va_ub[i * width + j] = T.cast(0, va_ub.dtype)
                    if state_b == negative_infinity:
                        for j in T.serial(width):
                            vb_ub[i * width + j] = T.cast(0, vb_ub.dtype)

    @T.macro
    def _merge_values_body_v3(
        va_ub,
        vb_ub,
        v_ub,
        wa_ub,
        wb_ub,
        rows: int,
        width: int,
        dtype: str,
    ) -> None:
        """64-lane SimdVF value merge for ``width % 128 == 0`` (weights broadcast per row)."""
        with T.SimdVF():
            mask = T.simd.pset(32)
            narrow = T.simd.pset(16)
            product_even = T.simd.alloc_local(1, "float32")
            product_odd = T.simd.alloc_local(1, "float32")
            result_even = T.simd.alloc_local(1, "float32")
            result_odd = T.simd.alloc_local(1, "float32")
            for r in range(rows):
                w_a = T.simd.vld(wa_ub[r], dist="BRC_B32")
                w_b = T.simd.vld(wb_ub[r], dist="BRC_B32")
                for i in range(width // 128):
                    element = r * width + i * 128
                    packed_a = T.simd.vld(va_ub[element])
                    packed_b = T.simd.vld(vb_ub[element])
                    a_even = T.simd.vcvt(packed_a, "float32", part=0)
                    a_odd = T.simd.vcvt(packed_a, "float32", part=1)
                    b_even = T.simd.vcvt(packed_b, "float32", part=0)
                    b_odd = T.simd.vcvt(packed_b, "float32", part=1)
                    # r = fma(a, wa, round(b * wb)): the contraction the SIMT body emits
                    # (verified bit-exact on the strided fp16 case; sep/fmaB differ by 1 ULP).
                    product_even[0] = T.simd.vmul(b_even, w_b, mask)
                    result_even[0] = a_even
                    T.simd.vmadd(result_even[0], w_a, product_even[0], mask)
                    product_odd[0] = T.simd.vmul(b_odd, w_b, mask)
                    result_odd[0] = a_odd
                    T.simd.vmadd(result_odd[0], w_a, product_odd[0], mask)
                    out_even = result_even[0]
                    out_odd = result_odd[0]
                    cvt_even = T.simd.vcvt(out_even, dtype, part=0, sat=False)
                    cvt_odd = T.simd.vcvt(out_odd, dtype, part=1, sat=False)
                    merged = T.simd.vor(
                        T.reinterpret(cvt_even, "uint16x128"),
                        T.reinterpret(cvt_odd, "uint16x128"),
                        narrow,
                    )
                    T.simd.vsts(
                        v_ub[element],
                        T.reinterpret(merged, dtype + "x128"),
                        narrow,
                    )

    @functools.lru_cache(maxsize=64)
    def _merge_states_v3(
        dim: int,
        dtype: str,
        rows_per_tile: int,
        tile_elems: int,
        blocks: int,
        stages: int,
        rows_threads: int,
        value_threads: int,
        coalesced_width: int,
        use_simd: int = 0,
    ):
        """Persistent row-tiled merge kernel with an optional SimdVF value body."""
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
                if dim == 0 or not use_simd:
                    keep_a = T.alloc_shared((rows_per_tile,), "float32")
                    keep_b = T.alloc_shared((rows_per_tile,), "float32")
                if dim > 0:
                    va = T.alloc_shared((tile_elems,), dtype)
                    vb = T.alloc_shared((tile_elems,), dtype)
                    values = T.alloc_shared((tile_elems,), dtype)
                    if stages > 1:
                        versions = {
                            va: stages,
                            vb: stages,
                            values: stages,
                            sa: stages,
                            sb: stages,
                            wa: stages,
                            wb: stages,
                            lse: stages,
                        }
                        if not use_simd:
                            versions[keep_a] = stages
                            versions[keep_b] = stages
                        T.annotate_buffer_versions(versions)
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
                            if use_simd:
                                _merge_rows_body_v3(
                                    sa,
                                    sb,
                                    wa,
                                    wb,
                                    lse,
                                    va,
                                    vb,
                                    rows_per_tile,
                                    row_count,
                                    rows_threads,
                                    dim,
                                )
                                _merge_values_body_v3(
                                    va,
                                    vb,
                                    values,
                                    wa,
                                    wb,
                                    rows_per_tile,
                                    dim,
                                    dtype,
                                )
                            else:
                                _base._merge_rows_body_v2(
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
                                _base._merge_values_body_v2(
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


class AscendMergeAttentionStatesV3Kernel(_base.AscendMergeAttentionStatesKernel):
    """Shipped merge kernel with a SimdVF value body for 128-multiple widths."""

    impl_tag = "v3"

    def __init__(self, dim, dtype, config=None, device_index=None):
        if _base._ASCEND_IMPORT_ERROR is not None:
            raise ImportError(
                "AscendMergeAttentionStatesV3Kernel requires tilelang.ascend, which failed "
                f"to import: {_base._ASCEND_IMPORT_ERROR}"
            ) from _base._ASCEND_IMPORT_ERROR
        mode = os.environ.get(_IMPL_ENV, "")
        if mode != "v3":
            raise RuntimeError(
                f"{type(self).__name__} is an experiment image: set {_IMPL_ENV}=v3"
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
        self.kernel = _merge_states_v3(
            dim,
            self.dtype_str,
            rows_per_tile,
            rows_per_tile * dim,
            _base._num_blocks(),
            _base._NUM_STAGES,
            _base._row_threads(rows_per_tile),
            _base._value_threads(rows_per_tile * dim),
            0,
            1 if (dim > 0 and dim % 128 == 0) else 0,
        )
        self.init_config(config)
