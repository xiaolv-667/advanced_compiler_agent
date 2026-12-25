"""Bit-exact check: L2 cache-policy MergeAttentionStates image vs the shipped kernel.

Runs both kernels on the same inputs for every edge shape the test file covers plus the
four manifest shapes, and compares the raw output bits (NaN payloads included).

Card 4, read-only (no benchmark):
  TILEOPS_MERGE_STATES_IMPL=l4s0 bash work/perf/run.sh \
      python work/perf/check_merge_cache.py
"""

import os
import sys

import torch

torch.npu  # noqa: B018
import torch_npu  # noqa: F401,E402

from workloads.attention.merge_states import MergeAttentionStatesWorkload  # noqa: E402
from workloads.device import set_run_device  # noqa: E402

from tileops.kernels.ascend.attention.merge_attention_states import (  # noqa: E402
    AscendMergeAttentionStatesKernel,
)
from tileops.kernels.ascend.attention.merge_attention_states_cache import (  # noqa: E402
    AscendMergeAttentionStatesCacheKernel,
)


def _bits(x):
    return x.contiguous().view(torch.int16 if x.element_size() == 2 else torch.int32)


def main() -> int:
    mode = os.environ.get("TILEOPS_MERGE_STATES_IMPL", "")
    if not mode:
        print("set TILEOPS_MERGE_STATES_IMPL=l0s8|l4s8|l0s0|l4s0|l6s0", file=sys.stderr)
        return 2
    set_run_device("npu")
    cases = [
        # (tokens, heads, dim, dtype, kwargs)
        (17, 4, 128, torch.float16, {"edge_states": True}),
        (17, 4, 128, torch.bfloat16, {"edge_states": True}),
        (65, 3, 128, torch.float16, {"edge_states": True, "strided": True}),
        (17, 3, 37, torch.float16, {"edge_states": True}),
        (17, 3, 96, torch.float16, {"edge_states": True}),
        (17, 3, 576, torch.bfloat16, {"edge_states": True}),
        (17, 3, 32, torch.float16, {"edge_states": True}),
        (7, 3, 0, torch.bfloat16, {"edge_states": True}),
        (4, 2, 128, torch.float16, {"misaligned": True}),
        (4, 2, 128, torch.float16, {"finite_underflow": True}),
        # manifest shapes
        (256, 64, 128, torch.bfloat16, {"edge_states": True}),
        (1007, 64, 128, torch.float16, {"edge_states": True}),
        (4096, 64, 128, torch.bfloat16, {"edge_states": True}),
        (8192, 128, 128, torch.bfloat16, {"edge_states": True}),
        (8192, 128, 128, torch.float16, {"edge_states": True}),
    ]
    bad = 0
    for tokens, heads, dim, dtype, kw in cases:
        w = MergeAttentionStatesWorkload(tokens, heads, dim, dtype, **kw)
        inputs = w.gen_inputs()
        k0 = AscendMergeAttentionStatesKernel(dim, dtype)
        k1 = AscendMergeAttentionStatesCacheKernel(dim, dtype)
        v0, s0 = k0.forward(*inputs)
        v1, s1 = k1.forward(*inputs)
        torch.npu.synchronize()
        v_ok = torch.equal(_bits(v0), _bits(v1))
        s_ok = torch.equal(_bits(s0), _bits(s1))
        ref_v, ref_s = w.ref_program(*inputs)
        # default kernel is the existing tolerance-checked reference behaviour; report
        # whether each image also matches its own expected contract via TestBase later.
        print(
            f"tokens={tokens:5d} heads={heads:3d} dim={dim:4d} {str(dtype):15s} "
            f"kw={kw} v_bits_equal={v_ok} s_bits_equal={s_ok} "
            f"nan_v={bool(torch.isnan(v1.float()).any())} nan_s={bool(torch.isnan(s1).any())}",
            flush=True,
        )
        if not (v_ok and s_ok):
            bad += 1
    print("BITWISE_ALL_EQUAL" if bad == 0 else f"MISMATCHES={bad}", flush=True)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
