"""DeltaNetFwdOp Stage-4 tuned drop-in kernels (same factory signatures as Stage 3).

The wrapper's perf_opt import block pulls these nine factories instead of the
package-level ones; the remaining two of the eleven builders are re-exported here as
byte-identical copies so ``chunk_scan_program``'s sibling load and any direct caller
resolve inside this package.

Tuned (see ``examples/deltanet_fwd_opt_r4/perf_opt/opt_log.md``, which supersedes the
round-3 log):

- ``_build_fused_chunk_gdr_fwd_kernel``: the 128-wide chunk walk runs its seven chunk
  products on the Cube unit (``_build_gdr_fwd_cube``): ``prefill-4k`` 8157.9 ->
  921.6 us for that kernel and 14529.0 -> 7303.8 us for the op path (1.99x,
  interleaved A/B, union protocol); ``varlen-ragged`` 2.22x, ``prefill-l2norm-4k`` 2.04x
- ``_build_prefill_fwd_kernel``: the 64-wide state runs the seven chunk products on the
  Cube unit (``_build_prefill_fwd_cube``, 709.5 -> 110.7 us on prefill-2k); the 128-wide
  state keeps the round-2 tuned SIMD body
- ``_build_partition_states_kernel``: the 64-wide state runs the two [H | M] chains on the
  Cube unit (``_build_partition_states_cube``, four gemms per chunk); the 128-wide state
  keeps the round-1 tuned SIMD body
- ``_build_prepare_h_kernel``: wider contraction row blocks (round 1)

Unchanged (no measured gain, kept byte-identical): ``_partition_scan_kernel``,
``_prefill_blocksolve_A_bthd_tl``, ``delta_decode_tl``, ``chunk_prepare_program``,
``chunk_scan_program``, ``chunk_state_program``, ``chunk_output_program``.
"""

from .delta_decode_tl import delta_decode_tl
from ._build_partition_states_kernel import _build_partition_states_kernel
from ._build_prefill_fwd_kernel import _build_prefill_fwd_kernel
from ._build_fused_chunk_gdr_fwd_kernel import _build_fused_chunk_gdr_fwd_kernel
from ._build_prepare_h_kernel import _build_prepare_h_kernel
from ._partition_scan_kernel import _partition_scan_kernel
from ._prefill_blocksolve_A_bthd_tl import _prefill_blocksolve_A_bthd_tl
from .chunk_prepare_program import chunk_prepare_program
from .chunk_scan_program import chunk_scan_program
from .chunk_state_program import chunk_state_program
from .chunk_output_program import chunk_output_program

__all__ = [
    "delta_decode_tl",
    "_build_partition_states_kernel",
    "_build_prefill_fwd_kernel",
    "_build_fused_chunk_gdr_fwd_kernel",
    "_build_prepare_h_kernel",
    "_partition_scan_kernel",
    "_prefill_blocksolve_A_bthd_tl",
    "chunk_prepare_program",
    "chunk_scan_program",
    "chunk_state_program",
    "chunk_output_program",
]
