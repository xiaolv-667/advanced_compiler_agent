"""Smoke tests for the IndexedExpertMLP ascend landing.

Covers the two cheapest invariants of the three ported interfaces:

* the three wrappers import and bind to their dispatch keys;
* ``route_stats`` reports the same per-expert route counts as the CPU golden.

The heavier gate-up/down numerics are covered by the op-level acceptance script
(``team/lixing/work/landing/accept_iem_landing.py``), which needs the full MoE host
harness and is not duplicated here.
"""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from tileops.kernels.moe.call_spec import IndexedExpertCall, IndexedRouteStatsFwdInterface
from tileops.kernels.ascend.moe.indexed_expert import (
    AscendIndexedExpertDownKernel,
    AscendIndexedExpertGateUpKernel,
    AscendIndexedRouteStatsKernel,
)

TOKENS, EXPERTS, TOP_K, HIDDEN, FFN = 8, 16, 4, 256, 128


def _call(**over):
    kwargs = dict(
        num_tokens=TOKENS,
        top_k=TOP_K,
        num_experts=EXPERTS,
        hidden_size=HIDDEN,
        ffn_size=FFN,
        dtype=torch.bfloat16,
        routed_scaling_factor=1.0,
        device=torch.device("npu"),
    )
    kwargs.update(over)
    return IndexedExpertCall(**kwargs)


def test_wrappers_import_and_bind():
    call = _call()
    for cls in (AscendIndexedRouteStatsKernel, AscendIndexedExpertGateUpKernel,
                AscendIndexedExpertDownKernel):
        kernel = cls(call)
        assert kernel.call is call
        assert "npu" in cls.devices


def test_route_stats_counts_match_cpu():
    torch.manual_seed(0)
    expert_ids = torch.randint(0, EXPERTS, (TOKENS, TOP_K), dtype=torch.int32, device="npu")
    call = _call()
    kernel = AscendIndexedRouteStatsKernel(call)
    out = torch.empty(IndexedRouteStatsFwdInterface.output_size(call),
                      dtype=torch.int32, device="npu")
    kernel.forward(expert_ids, out)
    torch.npu.synchronize()

    # Layout: per-expert counts first, then per-route ranks, then the route listing.
    counts = out[:EXPERTS].cpu()
    expected = torch.bincount(expert_ids.cpu().flatten().to(torch.int64), minlength=EXPERTS)
    assert int(counts.sum()) == TOKENS * TOP_K
    assert torch.equal(counts, expected)
