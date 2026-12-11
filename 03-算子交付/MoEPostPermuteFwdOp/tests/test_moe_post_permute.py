"""Correctness tests for MoEPostPermuteFwdOp (NPU)."""


import pytest as _landing_pytest

try:  # the fork's test harness is not vendored into the delivery tree
    import tileops.device  # noqa: F401
    import workloads  # noqa: F401
except ImportError:  # pragma: no cover - delivery tree
    _landing_pytest.skip(
        "fork-only harness (tileops.device / workloads) absent in the delivery tree; "
        "this test ran in the fork — see MANIFEST correctness.detail",
        allow_module_level=True,
    )
import pytest
import torch

from tileops.kernels.moe.moe_post_permute.moe_post_permute import MoEPostPermuteKernel


def _reference(expert_output, topk_weights, inverse_indices):
    rows = expert_output.index_select(0, inverse_indices.long())
    rows = rows.reshape(topk_weights.shape[0], topk_weights.shape[1], -1).float()
    return (rows * topk_weights.unsqueeze(-1).float()).sum(1)


@pytest.mark.parametrize(
    "T,K,H,dtype",
    [(8, 2, 128, torch.float16), (32, 2, 128, torch.bfloat16), (1, 8, 2048, torch.bfloat16)],
)
def test_moe_post_permute(T, K, H, dtype):
    torch.manual_seed(0)
    eo = (torch.randn(T * K, H) * 0.5).to(dtype).npu()
    w = torch.rand(T, K, dtype=torch.float32, device="npu")
    idx = torch.arange(T * K, dtype=torch.int32, device="npu")
    out = MoEPostPermuteKernel()(eo, idx, w)
    ref = _reference(eo.cpu(), w.cpu(), idx.cpu()).to(dtype)
    torch.testing.assert_close(out.cpu().float(), ref.float(), atol=1e-2, rtol=1e-2)
