"""Copy-on-write L2 **load**-policy wrapper for SSDStatePassingFwdOp (gate ``TILEOPS_SSD_LOAD``).

TileLang's GM->UB load default is ``l2_cache_ctrl=0`` (NORMAL_FIRST_VICTIM: allocate
in L2).  The current default SSD chain writes Y (fp32, same volume as the X read) with
``l2_cache_ctrl=0`` (write-back + allocate), so on the flat fp32 case both the 32 MiB X
read and the 32 MiB Y write allocate into L2 and evict each other.  MergeAttentionStates
gained ~8pp from the same pattern (load=4 NOTALLOC_KEEP, store=0).

This wrapper is the env-gated A/B arm: when ``TILEOPS_SSD_LOAD=1`` it registers key
``ascend-ssdl2ld`` (preferred over ``ascend`` and ``ascend-ssdl2``) and, for the same
calls the L2 wrapper serves, swaps the builder for the copy-on-write ``*ld`` variants
whose GM->UB X/A/Init copies take ``l2_cache_ctrl=load_l2``:

  * ``TILEOPS_SSD_LOAD_L2``    load policy  (default 4 = NOTALLOC_KEEP; 0 = default,
                                              6 = NOTALLOC_DROP experiment)
  * ``TILEOPS_SSD_LOAD_STORE`` store policy (default 0 = current; 8 = WBH_FV scan)

Arithmetic, tile/blocks, MH work mapping and fast_exp are identical to the current
default chain; only cache hints change, so results stay bit-identical.
"""

from typing import ClassVar, Optional

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.mamba import ssd_passing_route as _route
from tileops.kernels.ascend.mamba.ssd_passing_l2 import (
    AscendSSDStatePassingL2Kernel,
)
from tileops.kernels.ascend.mamba.ssd_passing_route import OP
from tileops.kernels.ascend.mamba.ssd_passing_simd import _cols_for
from tileops.kernels.ascend.mamba.ssd_passing_simd_l2ld import (
    passing_simd as passing_simd_l2ld,
)
from tileops.kernels.ascend.mamba.ssd_passing_simd_mh_l2ld import (
    passing_simd_mh as passing_simd_mh_ld,
)
from tileops.kernels.ascend.mamba.ssd_passing_tuned_l2ld import (
    passing_tuned as passing_tuned_l2ld,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendSSDStatePassingL2LoadKernel"]


class AscendSSDStatePassingL2LoadKernel(AscendSSDStatePassingL2Kernel):
    """L2-store chain plus the copy-on-write GM->UB load cache policy."""

    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend", "ascend-ssdl2"})

    @classmethod
    def refusal(cls, call) -> Optional[str]:
        # Same accepted set as the L2 wrapper (the default chain), narrowed by the
        # 2026-12-24 lead decision: the load=4 builder is only used where it pays.
        #   * chunks > 16 (2p7b tuned): 116.9 -> 144% MBU (load4, store0);
        #   * flat fp32 (chunks=16, float32): neutral, allowed;
        #   * the four 1p3b fp16/bf16 small cases (chunks=16, non-fp32): launch-floor
        #     bound and neutral under load4, so they stay on the default chain.
        reason = AscendSSDStatePassingL2Kernel.refusal(call)
        if reason is not None:
            return reason
        if call.num_chunks > 16 or cls.dtype_to_str(call.dtype) == "float32":
            return None
        return "ssd load4 variant restricted to chunks>16 (tuned) and flat fp32 calls"

    def __init__(self, call):
        if _route._truth("TILEOPS_SSD_L2_PIPE", "0"):
            # The negative-result double-buffer experiment has no load variant; keep
            # its exact behavior when that gate is on.
            AscendSSDStatePassingL2Kernel.__init__(self, call)
            return

        Kernel.__init__(self, device_index=call.device.index)
        self._shape = (call.batch, call.num_chunks, call.n_heads, call.d_state)
        batch, chunks, heads, width = self._shape
        dtype = self.dtype_to_str(call.dtype)
        initial = call.has_initial_states

        load_l2 = _route._env_int("TILEOPS_SSD_LOAD_L2", 4)
        store_l2 = _route._env_int("TILEOPS_SSD_LOAD_STORE", 0)
        max_chunks = _route._env_int("TILEOPS_SSD_PASSING_SIMD_MAXCHUNKS", 16)
        mh = _route._truth("TILEOPS_SSD_L2_MH", "0")
        tuned_on = _route._truth("TILEOPS_SSD_L2_TUNED", "0")

        if _route._truth("TILEOPS_SSD_PASSING_SIMD", "1") and chunks <= max_chunks:
            simd_blocks = _route._env_int("TILEOPS_SSD_PASSING_SIMD_BLOCKS", 0)
            if not simd_blocks:
                cols = _cols_for(chunks, width, dtype)
                if cols:
                    works = batch * heads * (width // cols)
                    simd_blocks = (works + 1) // 2 if 56 < works <= 112 else works
                    # 2026-12-24 ssd-opt6: new gate TILEOPS_SSD_L2_FLATBLK (default 0).
                    # For large work counts (flat fp32: 512 works) two works per block
                    # halves the block-start count and wins ~10% (33.1 -> 29.3us,
                    # 136.7 -> 154.8% MBU); small cases (1p3b, works=32/64) keep the
                    # one-work-per-block mapping.  Arithmetic per work is unchanged.
                    if _route._truth("TILEOPS_SSD_L2_FLATBLK", "0") and works >= 256:
                        simd_blocks = max(56, works // 2)
            blocks = simd_blocks or None
            fast_exp = _route._truth("TILEOPS_SSD_PASSING_FASTEXP", "0")
            cols_env = _route._env_int("TILEOPS_SSD_L2_COLS", 0)
            if mh and not cols_env and dtype != "float32" and chunks <= 16:
                # Auto multi-head rule (copied from ssd_passing_l2.py): two whole heads
                # per work when the doubled column tile fits UB.  fast_exp is forced on
                # for this branch, exactly as in the current default.
                c2 = 2 * width
                elem = 4 if dtype == "float32" else 2
                need = chunks * c2 * (elem + 4) + 2 * c2 * 4 + chunks * 8
                if width % 64 == 0 and heads % 2 == 0 and need <= 180 * 1024:
                    cols_env = c2
                    works2 = batch * (heads // 2)
                    blocks = min(blocks, works2) if blocks else works2
                    fast_exp = True
            builder = passing_simd_mh_ld if mh else passing_simd_l2ld
            self._run = builder(
                batch,
                chunks,
                heads,
                width,
                dtype,
                initial,
                blocks=blocks,
                fast_exp=fast_exp,
                store_l2=store_l2,
                cols=cols_env,
                load_l2=load_l2,
            )
            self._impl = (
                f"{'ssd_passing_simd_mh_l2ld' if mh else 'ssd_passing_simd_l2ld'}"
                f"(blocks={blocks or 'works'},fast_exp={int(fast_exp)},"
                f"load={load_l2},store={store_l2})"
            )
        elif tuned_on:
            columns = heads * width
            tile_env = _route._env_int("TILEOPS_SSD_PASSING_TILE", 0)
            depth_env = _route._env_int("TILEOPS_SSD_PASSING_DEPTH", 0)
            blocks_env = _route._env_int("TILEOPS_SSD_PASSING_BLOCKS", 0)
            if tile_env:
                tile = tile_env
                depth = depth_env
                items = batch * ((columns + tile - 1) // tile)
                blocks = blocks_env or items
            else:
                tile = 512 if batch * ((columns + 511) // 512) >= 28 else 256
                depth = depth_env or 32
                items = batch * ((columns + tile - 1) // tile)
                blocks = blocks_env or min(56, items)
            self._run = passing_tuned_l2ld(
                batch,
                chunks,
                heads,
                width,
                dtype,
                initial,
                blocks,
                tile,
                depth,
                store_l2=store_l2,
                load_l2=load_l2,
            )
            self._impl = (
                f"ssd_passing_tuned_l2ld(tile={tile},depth={depth or 'auto'},"
                f"blocks={blocks},load={load_l2},store={store_l2})"
            )
        else:  # pragma: no cover - refusal() rejects these calls
            raise RuntimeError("ascend-ssdl2ld reached with an unsupported call")

        print(
            f"[ssd-route] shape={(batch, chunks, heads, width)} dtype={dtype} "
            f"initial={initial} impl={self._impl}",
            flush=True,
        )


register_kernel_type(OP, "ascend-ssdl2ld", AscendSSDStatePassingL2LoadKernel)
