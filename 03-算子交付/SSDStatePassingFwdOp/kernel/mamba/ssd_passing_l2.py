"""Copy-on-write L2-store variant for SSDStatePassingFwdOp (new gate ``TILEOPS_SSD_L2``).

The default route (``TILEOPS_SSD_PASSING_ROUTE=1``) serves ``chunks <= 16`` (four
1p3b cases + flat fp32) with ``ssd_passing_simd``.  That kernel writes two UB->GM
buffers with TileLang's default ``l2_cache_ctrl=4`` (NOTALLOC_CLEAN: bypass L2):

* ``Y`` (the per-chunk prev-state plane, fp32) is the same volume as the ``X`` read:
  0.524 MiB of the 0.82 MiB required bytes on 1p3b, 33.5 MiB of 71.3 MiB on flat;
* ``Final`` (fp32) is small.

This wrapper inherits the route kernel unchanged (same auto tile / blocks /
fast_exp logic) and only swaps the compiled simd run for the copy-on-write
``ssd_passing_simd_l2`` builder with both stores at ``store_l2=0``
(NORMAL_FIRST_VICTIM: write-back + allocate in L2).  Arithmetic and schedule are
identical, so the outputs are bit-identical to ``ssd_passing_simd``.

The 2p7b case (chunks > 16 -> ``ssd_passing_tuned``, Y is not written) and every
other non-simd call are refused, so they keep the default route.  Nothing here runs
unless ``TILEOPS_SSD_L2=1``; ``ssd_passing_simd.py`` / ``ssd_passing_route.py`` are
not modified.
"""

from typing import ClassVar, Optional

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.mamba import ssd_passing_route as _route
from tileops.kernels.ascend.mamba.ssd_passing_route import (
    AscendSSDStatePassingRouteKernel,
    OP,
)
from tileops.kernels.ascend.mamba.ssd_passing_simd import _cols_for
from tileops.kernels.ascend.mamba.ssd_passing_simd_l2 import (
    passing_simd as passing_simd_l2,
)
from tileops.kernels.ascend.mamba.ssd_passing_simd_pipe_l2 import (
    passing_simd_pipe,
)
from tileops.kernels.ascend.mamba.ssd_passing_simd_mh_l2 import passing_simd_mh
from tileops.kernels.ascend.mamba.ssd_passing_simd_mh_l2e import passing_simd_mh_e
from tileops.kernels.ascend.mamba.ssd_passing_simd_mh_l2s import passing_simd_mh_s
from tileops.kernels.ascend.mamba.ssd_passing_tuned_l2 import (
    passing_tuned as passing_tuned_l2,
)

__all__ = ["AscendSSDStatePassingL2Kernel"]


class AscendSSDStatePassingL2Kernel(AscendSSDStatePassingRouteKernel):
    """Route kernel whose simd branch stores Y / Final with l2_cache_ctrl=0."""

    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend"})

    @classmethod
    def refusal(cls, call) -> Optional[str]:
        reason = super().refusal(call)
        if reason is not None:
            return reason
        if _route._truth("TILEOPS_SSD_L2_TUNED", "0") and (
            call.num_chunks > _route._env_int("TILEOPS_SSD_PASSING_SIMD_MAXCHUNKS", 16)
            or not _route._truth("TILEOPS_SSD_PASSING_SIMD", "1")
        ):
            # New gate (default 0): tuned branch (2p7b, chunks > 16) with Y/Final
            # stores switched to l2_cache_ctrl=0 in ssd_passing_tuned_l2.
            return None
        if not _route._truth("TILEOPS_SSD_PASSING_SIMD", "1"):
            return "ssd L2-store variant only covers the simd branch"
        if call.num_chunks > _route._env_int("TILEOPS_SSD_PASSING_SIMD_MAXCHUNKS", 16):
            return "ssd L2-store variant only covers chunks <= SIMD_MAXCHUNKS"
        dtype = cls.dtype_to_str(call.dtype)
        if _cols_for(call.num_chunks, call.d_state, dtype) == 0:
            return "ssd L2-store variant needs a supported simd column tile"
        if _route._truth("TILEOPS_SSD_L2_MH", "0"):
            # Multi-head work experiment (gate default 0): allow every simd-eligible
            # shape, the multi-head builder replaces the work mapping.
            return None
        # 2026-12-22 lead: restrict to fp32.  Only the flat fp32 case gains (0.0489 ->
        # 0.0337 ms, 92.5 -> 134.3%); the 1p3b fp16/bf16 cases are launch-bound and
        # neutral-to-negative under store_l2=0.
        if dtype != "float32":
            return "ssd L2-store variant only covers the fp32 (flat) case"
        return None

    def __init__(self, call):
        super().__init__(call)
        # super() already selected the route builder and printed it.  Only the simd
        # branch writes Y, so only there replace the run with the store_l2=0 builder.
        if self._impl.startswith("ssd_passing_simd("):
            body = self._impl[len("ssd_passing_simd(") : -1]
            kv = dict(part.split("=") for part in body.split(","))
            blocks = None if kv["blocks"] == "works" else int(kv["blocks"])
            fast_exp = bool(int(kv["fast_exp"]))
            batch, chunks, heads, width = self._shape
            dtype = self.dtype_to_str(call.dtype)
            initial = call.has_initial_states
            pipe = _route._truth("TILEOPS_SSD_L2_PIPE", "0")
            mh = _route._truth("TILEOPS_SSD_L2_MH", "0")
            cols_env = _route._env_int("TILEOPS_SSD_L2_COLS", 0)
            if (
                blocks
                and _route._truth("TILEOPS_SSD_L2_FLATBLK", "0")
                and dtype == "float32"
                and _cols_for(chunks, width, dtype) > 0
                and chunks <= _route._env_int("TILEOPS_SSD_PASSING_SIMD_MAXCHUNKS", 16)
            ):
                # 2026-12-24 ssd-opt6 gate (default 0), same rule as the load wrapper:
                # large work counts (flat: 512 works) use two works per block.
                works = batch * heads * (width // _cols_for(chunks, width, dtype))
                if works >= 256:
                    blocks = max(56, works // 2)
            if mh and not cols_env and dtype != "float32" and chunks <= 16:
                # Auto multi-head rule: two whole heads per work (1p3b: 64 heads ->
                # 32 works, one per block) when the doubled column tile fits UB.
                c2 = 2 * width
                elem = 4 if dtype == "float32" else 2
                need = chunks * c2 * (elem + 4) + 2 * c2 * 4 + chunks * 8
                if width % 64 == 0 and heads % 2 == 0 and need <= 180 * 1024:
                    cols_env = c2
                    works2 = batch * (heads // 2)
                    blocks = min(blocks, works2) if blocks else works2
                    # 2026-12-23: for the multi-head small cases vexp inside the
                    # SimdVF is bit-exact vs the scalar expf path and saves one
                    # SimtVF launch: +1.3pp on the four 1p3b cases in 7-rep A/B.
                    fast_exp = True
            # 2026-12-24 ssd-opt6: exp-dedupe variant, new gate TILEOPS_SSD_EXP default 0
            # (0 = existing mh_l2 builder, 1 = one vexp per head per chunk, 2 = no-exp
            # diagnostic only).  Only selects the new builder when the MH path is used.
            exp_opt = _route._env_int("TILEOPS_SSD_EXP", 0)
            use_e = bool(mh and exp_opt and not pipe)
            slab = _route._truth("TILEOPS_SSD_SLAB", "0")
            builder = (
                passing_simd_pipe
                if pipe
                else (
                    passing_simd_mh_e
                    if use_e
                    else (
                        passing_simd_mh_s
                        if (mh and slab)
                        else (passing_simd_mh if mh else passing_simd_l2)
                    )
                )
            )
            self._run = builder(
                batch,
                chunks,
                heads,
                width,
                dtype,
                initial,
                blocks=blocks,
                fast_exp=fast_exp,
                store_l2=0,
                cols=cols_env,
                **({"exp_opt": exp_opt} if use_e else {}),
            )
            self._impl = self._impl.replace(
                "ssd_passing_simd(",
                "ssd_passing_simd_pipe_l2("
                if pipe
                else (
                    (f"ssd_passing_simd_mh_l2e(exp_opt={exp_opt}," if use_e else "ssd_passing_simd_mh_l2(")
                    if mh
                    else "ssd_passing_simd_l2("
                ),
                1,
            )
            if fast_exp:
                self._impl = self._impl.replace("fast_exp=0", "fast_exp=1", 1)
            print(
                f"[ssd-route] shape={(batch, chunks, heads, width)} dtype={dtype} "
                f"initial={initial} impl={self._impl}",
                flush=True,
            )
        elif self._impl.startswith("ssd_passing_tuned(") and _route._truth(
            "TILEOPS_SSD_L2_TUNED", "0"
        ):
            body = self._impl[len("ssd_passing_tuned(") : -1]
            kv = dict(part.split("=") for part in body.split(","))
            batch, chunks, heads, width = self._shape
            dtype = self.dtype_to_str(call.dtype)
            initial = call.has_initial_states
            self._run = passing_tuned_l2(
                batch,
                chunks,
                heads,
                width,
                dtype,
                initial,
                int(kv["blocks"]),
                int(kv["tile"]),
                int(kv["depth"]),
                store_l2=0,
            )
            self._impl = self._impl.replace(
                "ssd_passing_tuned(", "ssd_passing_tuned_l2(", 1
            )
            print(
                f"[ssd-route] shape={(batch, chunks, heads, width)} dtype={dtype} "
                f"initial={initial} impl={self._impl}",
                flush=True,
            )


register_kernel_type(OP, "ascend-ssdl2", AscendSSDStatePassingL2Kernel)
