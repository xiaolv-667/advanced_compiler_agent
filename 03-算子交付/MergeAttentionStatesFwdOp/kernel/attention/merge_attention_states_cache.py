"""Ascend merge of two attention states: L2 load/store cache-policy images.

Identical arithmetic and tiling to ``merge_attention_states.AscendMergeAttentionStatesKernel``
(bit-exact: every vector operation is untouched). Only the L2 policy of the four GM->UB loads
and the two UB->GM stores is exposed as a mode string, picked by env gate
``TILEOPS_MERGE_STATES_IMPL`` and never by default:

    l0s8  loads=0 (NORMAL_FIRST_VICTIM, TileLang default), stores=8 (WBH_FV)
    l4s8  loads=4 (NOTALLOC_KEEP, streaming),            stores=8
    l0s0  loads=0,                                       stores=0 (NORMAL_FV)
    l4s0  loads=4,                                       stores=0
    l6s0  loads=6 (NOTALLOC_DROP),                       stores=0

TileLang's defaults are load=0 and store=4. The shipped image is l0s8. The mode numbers are
Python ints resolved as constants at trace time (verified in
``work/perf/probe_l2_ctrl_closure.py``: the generated code carries exactly load mode 0/4/6
and store mode 0/8; only a traced ``8 or None`` expression collapses to 1).

The module never touches the registry; a bench wrapper re-points the op's ``ascend`` entry at
this class in its own process, so no default file moves.
"""

from __future__ import annotations

import os

from tileops.kernels.ascend.attention import merge_attention_states as _base

__all__ = ["AscendMergeAttentionStatesCacheKernel"]

_IMPL_ENV = "TILEOPS_MERGE_STATES_IMPL"
_MODES = {
    "l0s8": (0, 8),
    "l4s8": (4, 8),
    "l0s0": (0, 0),
    "l4s0": (4, 0),
    "l6s0": (6, 0),
}

if _base.T is not None:
    import functools

    T = _base.T
    tilelang = _base.tilelang
    _merge_rows_body = _base._merge_rows_body
    _merge_values_body = _base._merge_values_body

    @functools.lru_cache(maxsize=128)
    def _merge_states_cache(
        dim: int,
        dtype: str,
        rows_per_tile: int,
        tile_elems: int,
        blocks: int,
        stages: int,
        rows_threads: int,
        value_threads: int,
        coalesced_width: int,
        load_ctrl: int,
        store_ctrl: int,
    ):
        """Base persistent row-tiled merge with explicit L2 load/store modes."""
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
                        T.copy(
                            Sa[first : first + row_count],
                            sa[:row_count],
                            l2_cache_ctrl=load_ctrl,
                        )
                        T.copy(
                            Sb[first : first + row_count],
                            sb[:row_count],
                            l2_cache_ctrl=load_ctrl,
                        )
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
                            T.copy(
                                Va[begin : begin + count],
                                va[:count],
                                l2_cache_ctrl=load_ctrl,
                            )
                            T.copy(
                                Vb[begin : begin + count],
                                vb[:count],
                                l2_cache_ctrl=load_ctrl,
                            )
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
                                l2_cache_ctrl=store_ctrl,
                            )
                        T.copy(
                            lse[:row_count],
                            S[first : first + row_count],
                            l2_cache_ctrl=store_ctrl,
                        )

        return tilelang.compile(main, target="ascend", out_idx=[4, 5])


class AscendMergeAttentionStatesCacheKernel(_base.AscendMergeAttentionStatesKernel):
    """The shipped merge kernel with the L2 load/store modes named by the env gate."""

    impl_tag = "cache"

    def __init__(self, dim, dtype, config=None, device_index=None):
        if _base._ASCEND_IMPORT_ERROR is not None:
            raise ImportError(
                "AscendMergeAttentionStatesCacheKernel requires tilelang.ascend, which failed "
                f"to import: {_base._ASCEND_IMPORT_ERROR}"
            ) from _base._ASCEND_IMPORT_ERROR
        mode = os.environ.get(_IMPL_ENV, "")
        if mode not in _MODES:
            raise RuntimeError(
                f"{type(self).__name__} is an experiment image: set {_IMPL_ENV} to one of "
                f"{sorted(_MODES)}"
            )
        load_ctrl, store_ctrl = _MODES[mode]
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
        self.kernel = _merge_states_cache(
            dim,
            self.dtype_str,
            rows_per_tile,
            rows_per_tile * dim,
            _base._num_blocks(),
            _base._NUM_STAGES,
            _base._row_threads(rows_per_tile),
            _base._value_threads(rows_per_tile * dim),
            0,
            load_ctrl,
            store_ctrl,
        )
        self.init_config(config)
