"""Correctness tests for MLAVarlenFwdOp (NPU).

Ported from the GPU TileOPs ``tests/ops/test_mla_varlen.py`` -- packed varlen MLA
prefill.  That GPU file is already operator-specific (one Test class, one Fixture,
three test functions), so its whole structure is ported; only what it reaches that
does not exist on the NPU side is adapted (T1-T4):

- T1: manual tensor creation goes through ``mla_varlen_inputs`` /
  ``MLAVarlenWorkload.gen_inputs``, whose device is resolved by the device backend
  (the GPU helper used ``run_device()``).
- T2: the GPU file has no ``torch.cuda`` availability guard -- nothing to remove.
- T3: the GPU file has no ``tune`` parametrization -- nothing to remove.
- The comparison is ``allclose_compare`` at the GPU workload's tolerances
  (``2e-2`` bfloat16 / ``4e-3`` float16 on the storage-dtype output, ``2e-3`` on
  the float32 log-sum-exp), passed as a per-output comparator list because
  ``TestBase.check`` takes the op first on the NPU side.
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
from functools import partial

import pytest
import torch

from tileops.ops.attention.mla_varlen import MLAVarlenFwdOp
from tileops.testing.test_base import TestBase, allclose_compare
from tileops.workloads.attention import MLAVarlenWorkload, mla_varlen_inputs
from tileops.workloads.workload_base import FixtureBase

_LSE_ATOL = 2e-3
_LSE_RTOL = 2e-3


def _comparators(dtype: torch.dtype) -> list:
    """Per-output comparators: the storage-dtype output, then the float32 ``lse``."""
    tolerance = 2e-2 if dtype == torch.bfloat16 else 4e-3
    return [
        partial(allclose_compare, atol=tolerance, rtol=tolerance),
        partial(allclose_compare, atol=_LSE_ATOL, rtol=_LSE_RTOL),
    ]


class MLAVarlenFwdTest(MLAVarlenWorkload, TestBase):
    """``TestBase`` view of the workload: the packed reference is the workload's own."""


class MLAVarlenFwdFixture(FixtureBase):
    # The first three cases are the smoke cases; the manifest's dtype set is
    # float16 | bfloat16 (the GPU fixture has no float32 case either).
    PARAMS = [
        (
            "seq_lens, heads, dim_nope, dim_pe, dim_v, is_causal, sm_scale, dtype",
            [
                pytest.param(
                    [256, 384],
                    4,
                    128,
                    64,
                    128,
                    True,
                    None,
                    torch.bfloat16,
                    marks=[pytest.mark.smoke, pytest.mark.packaging],
                    id="smoke-ragged-bf16",
                ),
                pytest.param(
                    [512, 512],
                    8,
                    128,
                    64,
                    128,
                    True,
                    None,
                    torch.float16,
                    marks=[pytest.mark.smoke],
                    id="smoke-uniform-fp16",
                ),
                # Request lengths that are not multiples of any tile.
                pytest.param(
                    [200, 333, 91],
                    4,
                    128,
                    64,
                    128,
                    True,
                    None,
                    torch.bfloat16,
                    marks=[pytest.mark.smoke],
                    id="smoke-untiled-ragged-bf16",
                ),
                # One request shorter than a single query tile.
                pytest.param(
                    [17, 1024],
                    4,
                    128,
                    64,
                    128,
                    True,
                    None,
                    torch.bfloat16,
                    marks=[pytest.mark.full],
                    id="full-short-request-bf16",
                ),
                pytest.param(
                    [256, 256],
                    4,
                    128,
                    64,
                    128,
                    False,
                    None,
                    torch.bfloat16,
                    marks=[pytest.mark.full],
                    id="full-non-causal-bf16",
                ),
                pytest.param(
                    [256, 256],
                    4,
                    128,
                    64,
                    128,
                    True,
                    0.05,
                    torch.bfloat16,
                    marks=[pytest.mark.full],
                    id="full-explicit-sm-scale-bf16",
                ),
                pytest.param(
                    [1024],
                    16,
                    128,
                    64,
                    128,
                    True,
                    None,
                    torch.bfloat16,
                    marks=[pytest.mark.full],
                    id="full-single-request-bf16",
                ),
            ],
        ),
    ]


@MLAVarlenFwdFixture
def test_mla_varlen_fwd_op(
    seq_lens, heads, dim_nope, dim_pe, dim_v, is_causal, sm_scale, dtype
) -> None:
    test = MLAVarlenFwdTest(
        seq_lens, heads, dim_nope, dim_pe, dim_v, dtype, is_causal, sm_scale
    )
    op = MLAVarlenFwdOp(is_causal=is_causal, sm_scale=sm_scale)
    test.check(op, *test.gen_inputs(), compare=_comparators(dtype))


@pytest.mark.smoke
def test_mla_varlen_lse_merges_a_split_context() -> None:
    """``lse`` is the natural-base log-sum-exp its own outputs were divided by.

    A caller merging chunked-context partials weights each chunk by
    ``exp(lse_chunk - lse_all)``; that identity is what makes the returned
    ``lse`` usable, and it holds only if the scale is the one the manifest
    states.  The dtypes are part of the contract: the output keeps the storage
    dtype and ``lse`` is float32.
    """
    torch.manual_seed(0)
    q, k_nope, k_pe, v, cu_seqlens = mla_varlen_inputs([512], 4, 128, 64, 128, torch.float16)
    op = MLAVarlenFwdOp(is_causal=True)
    out, lse = op(q, k_nope, k_pe, v, cu_seqlens)

    workload = MLAVarlenFwdTest([512], 4, 128, 64, 128, torch.float16)
    inputs = (q, k_nope, k_pe, v, cu_seqlens)
    assert out.dtype == q.dtype
    assert lse.dtype == torch.float32
    for got, expected, compare in zip(
        (out, lse),
        workload.ref_program(*inputs),
        _comparators(q.dtype),
        strict=True,
    ):
        compare(got, expected)


@pytest.mark.parametrize(
    "dims",
    [
        pytest.param((128, 64, 128), id="dims-of-64"),
        # Head dims off a multiple of 64 leave the warp-specialized schedule.
        pytest.param((96, 32, 96), id="dims-off-64"),
    ],
)
@pytest.mark.parametrize(
    "seq_lens",
    [
        pytest.param([256, 384], id="ragged", marks=pytest.mark.smoke),
        pytest.param([17, 1024], id="below-one-tile", marks=pytest.mark.full),
    ],
)
def test_mla_varlen_matches_the_reference(seq_lens, dims) -> None:
    inputs = mla_varlen_inputs(seq_lens, 4, *dims, torch.bfloat16)
    test = MLAVarlenFwdTest(seq_lens, 4, *dims, torch.bfloat16)
    test.check(MLAVarlenFwdOp(is_causal=True), *inputs, compare=_comparators(torch.bfloat16))


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
