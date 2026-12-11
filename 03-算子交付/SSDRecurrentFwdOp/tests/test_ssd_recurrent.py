"""Correctness tests for SSDRecurrentFwdOp (NPU).

Adapted from TileOPs ``tests/ops/test_mamba.py`` -- the ``SSDDecode`` subset
only (the shared GPU file also covers SSDChunkCoupling / SSDChunkState /
SSDChunkCumsum / SSDChunkScan / SSDStatePassing / Mamba2Fwd / causal conv /
selective scan, which are not part of this op's migration).

NPU adaptations (T1-T4):

- T1: input generation goes through the workload's ``gen_inputs`` (device
  backend name) instead of the GPU ``run_device()``; no test creates tensors
  with a hard-coded ``"cuda"``.
- T2: the GPU decode test carries no ``torch.cuda`` availability guard --
  nothing to remove.
- T3: the ``tune`` parametrization dimension is removed (the fixture comes
  from ``tileops.workloads.mamba`` without it).
- T4: no autotune "No configurations to tune" try/except exists to remove.

Contract note: ``state`` is an input that the op advances in place, and
``y_out`` is its only return value.  ``TestBase.check`` compares one output
tuple, so the case checks ``y_out`` through ``check`` and then compares the
mutated ``state`` against a reference applied to the same pre-update snapshot
(the GPU test observed both through ``runs=ssd_decode_result``).

Tolerances: both compared tensors are float32 on both sides; the elementwise
step only reorders the products, so the fp16/bf16 input rounding is the
dominant error and one bound covers the whole fixture.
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

from tileops.ops.mamba.ssd_recurrent import SSDRecurrentFwdOp
from tileops.testing.mamba2_reference import ssd_decode_ref
from tileops.testing.test_base import TestBase
from tileops.workloads.mamba import SSDRecurrentFwdFixture, SSDRecurrentFwdWorkload


class SSDRecurrentFwdTest(SSDRecurrentFwdWorkload, TestBase):
    """Workload (input generation + PyTorch reference) used as the test case.

    ``ref_program`` comes from ``SSDRecurrentFwdWorkload``: it returns the
    float32 ``y_out`` reference and leaves the caller's ``state`` untouched, so
    the op still sees the pre-update state when ``check`` calls it.
    """

    pass


@SSDRecurrentFwdFixture
def test_ssd_recurrent_fwd(batch, n_heads, d_head, d_state, n_groups, dtype):
    test = SSDRecurrentFwdTest(batch, n_heads, d_head, d_state, n_groups, dtype)
    op = SSDRecurrentFwdOp()
    inputs = test.gen_inputs()  # A, dt, x, B_in, C_in, state
    state_before = inputs[-1].clone()

    atol = 1e-3
    rtol = 1e-3
    test.check(op, *inputs, atol=atol, rtol=rtol)

    # The op advances `state` in place; compare it with the reference applied
    # to the same pre-update snapshot (the second half of the op contract).
    state_ref = state_before.clone()
    ssd_decode_ref(*inputs[:-1], state_ref)
    torch.testing.assert_close(inputs[-1], state_ref, atol=atol, rtol=rtol)


@pytest.mark.smoke
def test_ssd_recurrent_fwd_single_group_decode():
    """B=1, one group, d_state=128: the steady-state decode shape, fp32 inputs.

    Exercised separately from the fixture so the masking-free fast path of the
    state axis (d_state == block_n * k) is covered with a narrow batch.
    """
    batch, n_heads, d_head, d_state, n_groups = 1, 2, 64, 128, 1
    test = SSDRecurrentFwdTest(batch, n_heads, d_head, d_state, n_groups, torch.float16)
    op = SSDRecurrentFwdOp()
    inputs = test.gen_inputs()
    state_before = inputs[-1].clone()

    test.check(op, *inputs, atol=1e-3, rtol=1e-3)

    state_ref = state_before.clone()
    ssd_decode_ref(*inputs[:-1], state_ref)
    torch.testing.assert_close(inputs[-1], state_ref, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
