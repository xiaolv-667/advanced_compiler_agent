"""Shared Conv2d delivery inputs and complete public-Op baseline binding."""

import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "TileOPs-ascend950"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def setup():
    import torch
    import torch_npu  # noqa: F401
    from workloads.device import set_run_device

    set_run_device("npu")
    return torch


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
