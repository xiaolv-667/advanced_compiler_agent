"""Conv2d baseline and retained implementation against an independent CPU FP32 reference."""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from workloads.convolution import Conv2dWorkload
from workloads.device import run_device

pytestmark = pytest.mark.skipif(
    torch.device(run_device()).type != "npu", reason="Ascend implementation test"
)


def calls():
    from tileops.manifest import load_adts, load_manifest, load_workloads
    from tileops.manifest.plan import entry_plan
    from tileops.manifest.workload import instantiate

    name = "Conv2dFwdOp"
    plan = entry_plan(name, load_manifest()[name], load_adts(), resolve=False)
    return [
        instantiate(plan, row, dtype)
        for row in load_workloads(name)
        for dtype in row.get("dtype_cases") or [{}]
    ]


def seed(case_id):
    return int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:4], "little")


class PublicConv2d:
    """Each instance owns its public Op cache; both versions use identical dispatch."""

    def __init__(self, implementation, stride=1, padding=0, dilation=1, groups=1):
        from tileops.convolution import Conv2dFwdOp
        from tileops.kernels.ascend.convolution.conv2d import AscendConv2dKernel
        from tileops.kernels.ascend.convolution.conv2d_kernel.forward import _AscendConv

        self.op = Conv2dFwdOp(stride, padding, dilation, groups)
        self.kernel_type = AscendConv2dKernel
        self.implementation = (
            _AscendConv if implementation == "baseline" else AscendConv2dKernel.implementation
        )
        self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, groups

    def __call__(self, *inputs):
        with patch.object(self.kernel_type, "implementation", self.implementation):
            return self.op(*inputs)

    def eval_roofline(self):
        return self.op.eval_roofline()


def _op(implementation, stride, padding, dilation, groups):
    return PublicConv2d(implementation, stride, padding, dilation, groups)


def _check(op, x, weight, bias):
    actual = op(x, weight, bias)
    assert actual.device == x.device
    assert actual.dtype == x.dtype
    assert actual.is_contiguous()
    actual = actual.cpu()
    xc, wc = x.cpu(), weight.cpu()
    reference = F.conv2d(
        xc.float(),
        wc.float(),
        None if bias is None else bias.cpu().float(),
        stride=op.stride,
        padding=op.padding,
        dilation=op.dilation,
        groups=op.groups,
    ).to(x.dtype)
    # Preserve the source convolution_verification policy, including its energy bound.
    tol = 1e-3 if x.dtype == torch.float16 else 1.6e-2
    atol, rtol = tol, tol
    if x.dtype == torch.float32:
        atol, rtol = 6e-2, 1.6e-2
    if (
        x.dtype == torch.float16
        and op.padding == "same"
        and any(k % 2 == 0 for k in weight.shape[2:])
    ):
        atol, rtol = 2e-2, 3e-3
    scale = (
        weight[0].numel() ** 0.5
        * (
            xc.float().nan_to_num(0, 0, 0).square().mean()
            * wc.float().nan_to_num(0, 0, 0).square().mean()
        )
        .sqrt()
        .item()
    )
    torch.testing.assert_close(
        actual, reference, atol=max(atol, rtol * scale), rtol=rtol, equal_nan=True
    )
    a, b = actual.double(), reference.double()
    finite = torch.isfinite(a)
    assert torch.equal(finite, torch.isfinite(b))
    torch.testing.assert_close(
        a.masked_fill(finite, 0), b.masked_fill(finite, 0), atol=0, rtol=0, equal_nan=True
    )
    a, b = a.masked_fill(~finite, 0), b.masked_fill(~finite, 0)
    assert (a - b).square().sum() <= 1e-3 * (a.square() + b.square()).sum()
    error = float((a - b).abs().max())
    energy_error = float((a - b).square().sum() / (a.square() + b.square()).sum().clamp_min(1e-30))
    return {
        "max_abs_error": error,
        "squared_energy_relative_error": energy_error,
        "energy_threshold": 1e-3,
    }


@pytest.mark.parametrize("implementation", ["baseline", "optimized"])
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            call,
            id=call.case_id,
            marks=pytest.mark.smoke
            if call.case_id in {"resnet-3x3-float16", "resnet-3x3-bfloat16"}
            else pytest.mark.full,
        )
        for call in calls()
    ],
)
def test_conv2d_manifest(implementation, call):
    torch.manual_seed(seed(call.case_id))
    workload = Conv2dWorkload.from_call(call)
    args = {name: call.indices[name] for name in ("stride", "padding", "dilation", "groups")}
    result = _check(PublicConv2d(implementation, **args), *workload.gen_inputs())
    if path := os.environ.get("CONV2D_CHECK_RESULTS"):
        with Path(path).open("a") as handle:
            handle.write(
                json.dumps({"case": call.case_id, "implementation": implementation, **result})
                + "\n"
            )


@pytest.mark.parametrize("implementation", ["baseline", "optimized"])
@pytest.mark.parametrize(
    "input_shape,weight_shape,stride,padding,dilation,groups,dtype",
    [
        ((1, 3, 9, 11), (5, 3, 3, 2), (1, 1), "same", (1, 1), 1, torch.float16),
        ((1, 4, 9, 11), (6, 2, 3, 3), (1, 2), (2, 1), (2, 1), 2, torch.float16),
        ((1, 34, 13, 15), (66, 17, 1, 1), (1, 1), (0, 0), (1, 1), 2, torch.bfloat16),
        ((1, 8, 13, 15), (8, 1, 3, 3), (1, 1), (1, 1), (1, 1), 8, torch.bfloat16),
        ((1, 3, 7, 9), (5, 3, 3, 3), (1, 1), "valid", (1, 1), 1, torch.float32),
        ((2, 16, 9, 11), (32, 16, 5, 5), (1, 1), (2, 2), (1, 1), 1, torch.float16),
        ((1, 64, 33, 35), (64, 64, 3, 3), (1, 1), (1, 1), (1, 1), 1, torch.float16),
    ],
    ids=[
        "same-even",
        "dilated-group",
        "pointwise-tails",
        "depthwise-tails",
        "float32-valid",
        "feature-tails",
        "fused-tails",
    ],
)
@pytest.mark.smoke
def test_conv2d_boundaries_and_live_weights(
    implementation, input_shape, weight_shape, stride, padding, dilation, groups, dtype
):
    # Strided input and nonzero bias exercise the public adapter and repeated-call cache.
    n, ci, h, w = input_shape
    x = torch.randn(n, ci, h, w * 2, device="npu", dtype=dtype)[..., ::2]
    weight = torch.randn(weight_shape, device="npu", dtype=dtype)
    bias = torch.randn(weight_shape[0], device="npu", dtype=dtype)
    op = _op(implementation, stride, padding, dilation, groups)
    _check(op, x, weight, bias)
    weight.mul_(0.5)
    bias.add_(0.25)
    _check(op, x, weight, bias)
