"""Correctness tests for FP8QuantFwdOp (NPU).

Ported from the GPU TileOPs ``tests/ops/test_fp8_quant.py``: the
``test_fp8_quant_op`` matrix only.  The GPU fixture values are preserved --
three smoke shapes (float16 / bfloat16 / float32 at ``(1, 8192, 1, 64)``), the
manifest's full shapes, a multi-group decode shape, and the tiny ``seq_len_kv``
calls that leave a block with fewer rows than its ``block_m``.

NPU adaptations (T1-T4):

- T1: manual tensor creation goes through ``FP8QuantWorkload.gen_inputs``
  (device resolved by the device backend); the GPU ``run_device()`` helper is
  replaced by ``get_device_backend().name``.
- T2: the GPU file has no ``skipif(not torch.cuda.is_available())``; nothing to
  remove.
- T3: the ``tune`` parametrization is removed -- NPU kernels use heuristic config
  selection only.
- T4: the GPU file has no autotune try/except; nothing to remove.

Workload contract: the NPU ``FP8QuantWorkload`` takes ``(shape, dtype)`` -- the
four index-tensor extents as one tuple, matching the manifest's
``input_tensor_shape`` -- whereas the GPU workload took the four extents as
separate arguments.  The fixture keeps the GPU's scalar parametrization and the
test assembles the tuple at the call site.

Numeric policy: the GPU file declares
``verification() = Custom(assert_quantized, "FP8 codes and scales")``.  The NPU
project has no ``workloads/numerics.py``, so :func:`_assert_quantized` ports the
same policy here -- the scale within ``1e-6`` relative (atol 0) and each FP8 code
within one adjacent code, which is the semantics of quantization rather than a
tolerance.
"""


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

from tileops.ops.quantization.fp8_quant import FP8QuantFwdOp
from tileops.testing.test_base import TestBase
from tileops.workloads.quantization import FP8QuantWorkload
from tileops.workloads.workload_base import FixtureBase

# The GPU verification's bound on the scales (``assert_quantized(scale_rtol=1e-6)``).
_SCALE_RTOL = 1e-6

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _assert_quantized(
    output: torch.Tensor, output_ref: torch.Tensor, scale_rtol: float = _SCALE_RTOL
) -> None:
    """Allow one adjacent FP8 code; require the scales within *scale_rtol*.

    Two correct implementations rounding a value that sits on a boundary land on
    neighbouring codes, so the one-code allowance is the semantics of
    quantization, not a decision.  What the caller decides is how close the
    scales must be -- here the GPU workload's ``1e-6`` relative, atol 0.
    """
    assert output.shape == output_ref.shape, (
        f"shape {tuple(output.shape)} != reference {tuple(output_ref.shape)}"
    )
    assert output.dtype == output_ref.dtype, (
        f"dtype {output.dtype} != reference {output_ref.dtype}"
    )
    if output.dtype in _FP8_DTYPES:
        step = (output.view(torch.uint8).int() - output_ref.view(torch.uint8).int()).abs()
        assert not step.numel() or step.max().item() <= 1, (
            "FP8 quantization differs by more than one code"
        )
        assert torch.isfinite(output.float()).all() and torch.isfinite(output_ref.float()).all()
    else:
        torch.testing.assert_close(output, output_ref, rtol=scale_rtol, atol=0)


class FP8QuantTest(FP8QuantWorkload, TestBase):
    """``TestBase`` view of the workload: the row-scaling reference is the workload's."""


class FP8QuantFixture(FixtureBase):
    PARAMS = [
        (
            "batch, seq_len_kv, kv_group, index_dim, dtype",
            [
                pytest.param(
                    1, 8192, 1, 64, torch.float32,
                    marks=[pytest.mark.smoke, pytest.mark.packaging],
                ),
                pytest.param(1, 8192, 1, 64, torch.float16, marks=pytest.mark.smoke),
                pytest.param(1, 8192, 1, 64, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param(1, 4096, 1, 128, torch.float32, marks=pytest.mark.full),
                pytest.param(1, 16384, 1, 32, torch.float32, marks=pytest.mark.full),
                pytest.param(1, 1024, 4, 64, torch.float16, marks=pytest.mark.full),
                pytest.param(1, 3, 1, 64, torch.float16, marks=pytest.mark.full),
                pytest.param(1, 129, 1, 64, torch.bfloat16, marks=pytest.mark.full),
                pytest.param(1, 3, 1, 128, torch.float32, marks=pytest.mark.full),
                pytest.param(1, 3, 1, 32, torch.float32, marks=pytest.mark.full),
            ],
        ),
    ]


@FP8QuantFixture
def test_fp8_quant_op(
    batch: int, seq_len_kv: int, kv_group: int, index_dim: int, dtype: torch.dtype
) -> None:
    test = FP8QuantTest((batch, seq_len_kv, kv_group, index_dim), dtype)
    op = FP8QuantFwdOp()
    test.check(op, *test.gen_inputs(), compare=_assert_quantized)


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
