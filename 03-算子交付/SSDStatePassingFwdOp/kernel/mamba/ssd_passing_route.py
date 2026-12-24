"""Env-gated shape route for SSDStatePassingFwdOp over guoyihua's delivered image (Ascend 950).

2026-12-22, new files only: `scans.py` / `chunks.py` are untouched.  The gate is a
default-0 block at the end of `tileops/kernels/ascend/__init__.py` (same style as the
other case-split gates); with `TILEOPS_SSD_PASSING_ROUTE=0` nothing in this module is
imported.

Measured motivation (card 6, 5 repeats, read-flush, same window A/B/A, 2026-12-22 18:36):
  delivered guoyihua            : 6-case arithmetic-mean MBU 40.65 / 40.52 (A1 / A2)
  this route                    : 43.38 (+2.80 pp)
    4x 1p3b small cases         : ~15% both; launch-floor bound (3.3-3.9 us), a wash
    init 1p3b (fp16 / bf16)     : 13.79/14.33 -> 15.36/15.37
    mamba2-2p7b                 : 97.16/93.35 -> 106.23 (depth 16 -> 32 slabs)
    mamba2-1p3b-flat-float32    : 88.71/90.03 -> 93.57

Design:
  * chunks <= 16 (1p3b, flat): our full-plane UB + SimdVF image (`ssd_passing_simd`),
    which keeps the whole chunk plane in UB per work (best on flat; equal on 1p3b).
  * chunks > 16 (2p7b, ...): copy-on-write of the delivered `_passing`
    (`ssd_passing_tuned`) with the default slab depth raised to 32: the delivered
    auto tile/blocks are kept, so only the slab grouping changes; the recurrence order
    and arithmetic are unchanged (bit-exact vs the delivered kernel).

Env (read at kernel construction; only reachable with TILEOPS_SSD_PASSING_ROUTE=1):
  TILEOPS_SSD_PASSING_SIMD=1|0             use passing_simd for chunks <= SIMD_MAXCHUNKS
  TILEOPS_SSD_PASSING_SIMD_MAXCHUNKS=16    default 16
  TILEOPS_SSD_PASSING_FASTEXP=1|0          vexp inside SimdVF (default 0)
  TILEOPS_SSD_PASSING_SIMD_BLOCKS=0        blocks for passing_simd (0 = auto: half the works
                                           when 56 < works <= 112, else all works)
  TILEOPS_SSD_PASSING_TILE=0               0 = delivered auto tile; else explicit (experiment)
  TILEOPS_SSD_PASSING_DEPTH=0              0 = 32 for the auto-tile path, else 16
  TILEOPS_SSD_PASSING_BLOCKS=0             0 = delivered grid (min(56, works)) for auto tile,
                                           all works for an explicit tile
"""

import os

from tileops.backend import registry as _registry
from tileops.kernels.ascend.mamba.ssd_passing_simd import _cols_for, passing_simd
from tileops.kernels.ascend.mamba.ssd_passing_tuned import passing_tuned
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import SSDStatePassingFwdInterface

__all__ = ["AscendSSDStatePassingRouteKernel", "install", "select_run", "OP"]

OP = "SSDStatePassingFwdOp"


def _env_int(name, default=0):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _truth(name, default="1"):
    return os.environ.get(name, default).strip().lower() not in ("", "0", "false", "off")


def select_run(batch, chunks, heads, width, dtype, initial):
    """Pick the builder for one call.  Returns (compiled_run, impl_label)."""
    run = None
    impl = ""

    max_chunks = _env_int("TILEOPS_SSD_PASSING_SIMD_MAXCHUNKS", 16)
    if _truth("TILEOPS_SSD_PASSING_SIMD", "1") and chunks <= max_chunks:
        fast_exp = _truth("TILEOPS_SSD_PASSING_FASTEXP", "0")
        simd_blocks = _env_int("TILEOPS_SSD_PASSING_SIMD_BLOCKS", 0)
        if not simd_blocks:
            # 56 vector cores: 64 one-work blocks run as 56+8 (two waves); grouping
            # two works per block (32 blocks, one wave) removes one launch/schedule
            # round: 1p3b 0.0037 ms/14.11% -> 0.0032 ms/16.16% (bit-exact).
            cols = _cols_for(chunks, width, dtype)
            if cols:
                works = batch * heads * (width // cols)
                simd_blocks = (works + 1) // 2 if 56 < works <= 112 else works
        run = passing_simd(
            batch,
            chunks,
            heads,
            width,
            dtype,
            initial,
            blocks=simd_blocks or None,
            fast_exp=fast_exp,
        )
        if run is not None:
            impl = (
                f"ssd_passing_simd(blocks={simd_blocks or 'works'},"
                f"fast_exp={int(fast_exp)})"
            )

    if run is None:
        columns = heads * width
        tile_env = _env_int("TILEOPS_SSD_PASSING_TILE", 0)
        depth_env = _env_int("TILEOPS_SSD_PASSING_DEPTH", 0)
        blocks_env = _env_int("TILEOPS_SSD_PASSING_BLOCKS", 0)
        if tile_env:
            # Experiment knob: explicit tile, one work per block.
            tile = tile_env
            depth = depth_env  # 0 lets the builder pick 16
            items = batch * ((columns + tile - 1) // tile)
            blocks = blocks_env or items
        else:
            # Delivered auto tile/grid, with depth 32 (the 2p7b win).
            tile = 512 if batch * ((columns + 511) // 512) >= 28 else 256
            depth = depth_env or 32
            items = batch * ((columns + tile - 1) // tile)
            blocks = blocks_env or min(56, items)
        run = passing_tuned(batch, chunks, heads, width, dtype, initial, blocks, tile, depth)
        impl = f"ssd_passing_tuned(tile={tile},depth={depth or 'auto'},blocks={blocks})"

    return run, impl


class AscendSSDStatePassingRouteKernel(Kernel, SSDStatePassingFwdInterface):
    """Carry chunk-end states through a serial scan of independent coordinates."""

    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self._shape = (call.batch, call.num_chunks, call.n_heads, call.d_state)
        batch, chunks, heads, width = self._shape
        dtype = self.dtype_to_str(call.dtype)
        initial = call.has_initial_states
        self._run, self._impl = select_run(batch, chunks, heads, width, dtype, initial)
        print(
            f"[ssd-route] shape={(batch, chunks, heads, width)} dtype={dtype} "
            f"initial={initial} impl={self._impl}",
            flush=True,
        )

    def forward(self, states, dA_chunk_cumsum, initial_states):
        batch, chunks, heads, width = self._shape
        prev, final = self._run(
            states.view(batch, chunks, -1), dA_chunk_cumsum, initial_states.view(batch, -1)
        )
        return prev.view(self._shape), final.view(batch, heads, width)


def install():
    """Replace the ascend implementation for SSDStatePassingFwdOp (process-local)."""
    _registry.REGISTERED_KERNEL_TYPES.setdefault(OP, {})["ascend"] = (
        AscendSSDStatePassingRouteKernel
    )
    return AscendSSDStatePassingRouteKernel
