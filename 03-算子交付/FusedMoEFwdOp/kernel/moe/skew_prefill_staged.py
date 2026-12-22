"""Dedicated staged no-Ring gate_up/down kernels for skewed ds-v3/kimi prefill.

The skewed/grouped ds-v3 and kimi-k2 prefill shapes run a staged pipeline
(pre_permute -> gated gate_up -> down -> post_permute) that outperforms the
skew MegaPass.  The auto staged selection picks ``_compiled_silu_tail``
(192x256, no nmajor) and a 160x320 N-tail down tile, which are slower on
skewed routing; these two explicit programs pick the 128x256 nmajor tiles
measured on the skew path:

- gate_up: ``_m_grouped_program_gated`` 128x256x128 st3, nmajor=True
- down:    ``_m_grouped_program_ends``   128x256x256 st2, nmajor=True

Regular (non-skew) staged callers keep the auto selection untouched.
"""

import functools

import torch
import tilelang

from tileops.kernels.ascend.gemm.grouped import _m_grouped_program_ends
from tileops.kernels.ascend.moe.grouped_gemm import _m_grouped_program_gated

_PASS_CONFIGS = {"tl.enable_fast_math": False}


@functools.lru_cache(maxsize=8)
def _get_kernels(numel: int, experts: int, hidden: int, ffn: int, dtype: str):
    gated = tilelang.compile(
        _m_grouped_program_gated(
            numel, experts, ffn, hidden, dtype,
            128, 256, 128, 3, 28,
            l2_b=None,
            l2_d="NOTALLOC_CI",
            l2_b_single="NOTALLOC_CLEAN",
            nmajor=True,
        ),
        target="ascend",
        out_idx=[],
        pass_configs=_PASS_CONFIGS,
    )
    down = tilelang.compile(
        _m_grouped_program_ends(
            numel, experts, hidden, ffn, True, dtype,
            128, 256, 256, 2, 28,
            cd_dtype=None,
            l2_b="NOTALLOC_CLEAN",
            l2_d="NOTALLOC_CI",
            nmajor=True,
        ),
        target="ascend",
        out_idx=[],
        pass_configs=_PASS_CONFIGS,
    )
    return gated, down


def run_skew_prefill_gemm(expert_input, w_gate_up, w_down, ends):
    """Run gate_up + silu_and_mul + down on the pre-permuted expert rows."""
    numel = expert_input.shape[0]
    experts, ffn2, hidden = w_gate_up.shape
    ffn = ffn2 // 2
    dtype = str(w_gate_up.dtype).split(".")[-1]
    k_gate, k_down = _get_kernels(numel, experts, hidden, ffn, dtype)
    device = expert_input.device
    activated = torch.empty((numel, ffn), dtype=w_gate_up.dtype, device=device)
    expert_output = torch.empty((numel, hidden), dtype=w_gate_up.dtype, device=device)
    k_gate(expert_input, w_gate_up, ends, activated)
    k_down(activated, w_down, ends, expert_output)
    return expert_output
