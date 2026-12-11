"""Ascend MLA decode boundaries and strided-input coverage."""

import pytest
import torch

from tests.workload_test_base import TestBase
from tileops.ops import MLADecodeWithKVCacheFwdOp
from workloads.attention.mla import MLADecodeWorkload
from workloads.device import run_device


class MLADecodeAscendTest(MLADecodeWorkload, TestBase):
    pass


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((2, 128, 1, 256, 128, 64), id="dim128"),
        pytest.param((2, 96, 1, 256, 512, 64), id="head-tail"),
        pytest.param((2, 128, 2, 256, 512, 64), id="grouped-kv"),
        pytest.param((2, 128, 1, 127, 128, 0), id="no-rope-tail"),
        pytest.param((2, 128, 1, 1, 512, 64), id="one-key"),
        pytest.param((2, 128, 1, 63, 512, 64), id="below-key-tile"),
        pytest.param((2, 128, 1, 65, 512, 64), id="above-key-tile"),
        pytest.param((2, 128, 1, 129, 512, 64), id="above-wide-key-tile"),
        pytest.param((2, 128, 1, 0, 512, 64), id="empty-cache"),
    ],
)
def test_mla_decode_ascend_boundaries(shape, dtype):
    """Check partial tiles, grouped keys, absent RoPE and an empty cache."""
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend backend coverage")
    test = MLADecodeAscendTest(*shape, dtype)
    test.check(MLADecodeWithKVCacheFwdOp(), *test.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 1, 256, 512, 64),
        (16, 128, 1, 256, 512, 64),
        (2, 96, 1, 256, 512, 64),
        (2, 128, 2, 65, 128, 64),
    ],
)
def test_mla_decode_ascend_strided(shape, dtype):
    """Preserve the values and storage of non-contiguous public inputs."""
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend backend coverage")
    test = MLADecodeAscendTest(*shape, dtype)
    inputs = []
    for tensor in test.gen_inputs():
        storage = torch.empty(
            (*tensor.shape[:-1], tensor.shape[-1] * 2), dtype=tensor.dtype, device=tensor.device
        )
        view = storage[..., ::2]
        view.copy_(tensor)
        inputs.append(view)
    test.check(MLADecodeWithKVCacheFwdOp(), *inputs)
