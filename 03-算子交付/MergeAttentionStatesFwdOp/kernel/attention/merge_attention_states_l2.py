"""Ascend merge of two normalized attention states, L2 write-allocating image.

Identical arithmetic and tiling to ``merge_attention_states.AscendMergeAttentionStatesKernel``
(bit-exact: every vector operation is untouched); the only difference is the L2 cache policy
of the two output stores, ``V`` and ``S``:

    T.copy(values[:count], V[begin : begin + count], l2_cache_ctrl=8)
    T.copy(lse[:row_count], S[first : first + row_count], l2_cache_ctrl=8)

``l2_cache_ctrl=8`` is ``WBH_FV`` (write-back, allocate in L2). The TileLang default for
UB -> GM is ``4 = NOTALLOC`` (``tilelang/src/ascend/op/copy.h``): every output byte bypasses
L2 and has to reach HBM inside the kernel window. Under the KPI protocol the 1 GiB read
flush leaves L2 full of clean lines, so an allocating store does not pay a write-back inside
the measured interval. That is the same lever ``MLAKVCacheWriteFwdOp`` used
(0.0270 -> 0.0178 ms), and it matters most for the two small manifest cases
(qwen3-235b-dcp 12.8 MB, qwen3-235b-dcp-ragged 50.3 MB) whose output fits L2.

Gate: nothing is constructed unless ``TILEOPS_MERGE_STATES_IMPL=l2`` is set, and this module
never touches the registry -- the experiment is selected by a bench wrapper
(``work/perf/route_merge_l2.py``) that re-points the ``MergeAttentionStatesFwdOp``
``ascend`` registry entry at this class in its own process, so no default file moves.
"""

from __future__ import annotations

import os

from tileops.kernels.ascend.attention import merge_attention_states as _base

__all__ = ["AscendMergeAttentionStatesL2Kernel"]

_IMPL_ENV = "TILEOPS_MERGE_STATES_IMPL"
# Literal 8, not `8 or None`: the eager builder rewrites a traced `or` into TIR `Or`, which
# collapses any non-zero value to 1 (both spellings diagnosed in probe_l2_ctrl.py).
_STORE_L2_CTRL = 8

if _base.T is not None:
    import functools

    # Bind the base module's TileLang handles as module globals: the eager builder resolves
    # names in the traced function's globals, and the two @T.macro bodies are reusable as-is.
    T = _base.T
    tilelang = _base.tilelang
    _merge_rows_body = _base._merge_rows_body
    _merge_values_body = _base._merge_values_body

    @functools.lru_cache(maxsize=64)
    def _merge_states_l2(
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
        """The base module's persistent row-tiled merge with L2-allocating output stores.

        One tile is ``rows_per_tile`` whole rows exactly as in
        ``merge_attention_states._merge_states``; only the two UB -> GM stores carry
        ``l2_cache_ctrl=8``. Inputs stay on the default load policy (each input byte is read
        once and the values are staged in UB, so there is nothing to reuse in L2).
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
                            T.copy(
                                values[:count],
                                V[begin : begin + count],
                                l2_cache_ctrl=_STORE_L2_CTRL,
                            )
                        T.copy(
                            lse[:row_count],
                            S[first : first + row_count],
                            l2_cache_ctrl=_STORE_L2_CTRL,
                        )

        return tilelang.compile(main, target="ascend", out_idx=[4, 5])


class AscendMergeAttentionStatesL2Kernel(_base.AscendMergeAttentionStatesKernel):
    """The shipped merge kernel with ``l2_cache_ctrl=8`` on both output stores."""

    impl_tag = "l2"

    def __init__(self, dim, dtype, config=None, device_index=None):
        if _base._ASCEND_IMPORT_ERROR is not None:
            raise ImportError(
                "AscendMergeAttentionStatesL2Kernel requires tilelang.ascend, which failed "
                f"to import: {_base._ASCEND_IMPORT_ERROR}"
            ) from _base._ASCEND_IMPORT_ERROR
        if os.environ.get(_IMPL_ENV, "") != "l2":
            raise RuntimeError(
                f"{type(self).__name__} is an experiment image: set {_IMPL_ENV}=l2"
            )
        # Skip the base __init__ (it would compile the default image); keep its field names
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
        self.kernel = _merge_states_l2(
            dim,
            self.dtype_str,
            rows_per_tile,
            rows_per_tile * dim,
            _base._num_blocks(),
            _base._NUM_STAGES,
            _base._row_threads(rows_per_tile),
            _base._value_threads(rows_per_tile * dim),
            0,
        )
        self.init_config(config)
