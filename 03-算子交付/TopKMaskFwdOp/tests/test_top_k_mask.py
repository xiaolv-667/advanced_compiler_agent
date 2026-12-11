"""Correctness tests for TopKMaskFwdOp (NPU).

Ported from the GPU TileOPs ``tests/ops/test_sampling.py``, which is shared by
the whole sampling family (min-p, top-p, top-k+top-p, sampling-from-probs,
chain-speculative-sampling).  Only the top-k-mask cases are carried over:

- ``test_top_k_mask`` -- the GPU test's shape (``V=32000``,
  ``k_list=[1, 50, V, V + 7]``) under all three dtypes, with the reference's
  own properties checked first.
- ``test_top_k_mask_matches_the_reference_bit_for_bit`` -- six rows of special
  values (both zeros, both infinities, NaN, one repeated value, two values) at
  vocabularies on and off the vector boundary.
- ``test_top_k_mask_cuts_a_row_its_samples_misplace`` -- the degenerate row
  whose sample bracket holds no rank the k-th value can take (the GPU file's
  ``packaging`` case).
- ``test_probabilities_off_a_vector_boundary_give_the_aligned_result``, for the
  top-k mask only, and the integer-logits rejection from the GPU file's
  generated-check cases.

The GPU file's checks go through ``workloads.numerics.compare_outputs`` with a
``Custom`` "exact top-k mask and retained logit bits" policy
(``logit_mask_validator(logits, near=zeros)``); the NPU project has no
``workloads.numerics``, so that policy is re-expressed here with plain
``torch`` calls (``_mask_comparators``).  The GPU ``_run`` wrapper (skip when no
implementation serves the op) and the ``sm89`` / ``in_tree_kernels`` marks are
CUDA selection facts with no NPU counterpart; the row-width refusal is kept,
against the NPU launch policy's limit.

NPU adaptations (T1-T4):

- T1: manual tensor creation goes through ``_device()``
  (``get_device_backend().name``).
- T2: no ``torch.cuda.is_available()`` skip -- the NPU project runs on the
  device the backend selects.
- T3/T4: the GPU file has no ``tune`` parametrization and no autotune
  try/except, so there is nothing to remove.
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

from tileops.device import get_device_backend
from tileops.kernels.sampling import TopKMaskFwdKernel
from tileops.ops.sampling.top_k_mask import TopKMaskFwdOp
from tileops.testing.test_base import TestBase
from tileops.workloads.sampling import TopKMaskFwdFixture, TopKMaskWorkload, top_k_mask

_INF = float("inf")


def _device() -> str:
    """The device the backend selects (T1)."""
    return get_device_backend().name


def _mask_comparators(logits: torch.Tensor):
    """The GPU ``logit_mask_validator(logits, near=zeros)`` policy: exact mask, kept bits.

    The mask must equal the reference's everywhere (a top-k mask is exact: ties
    at the threshold are kept by both sides, so no margin is needed), and every
    kept logit must come back bit for bit -- so ``-0.0`` where the reference
    keeps ``0.0``, or a quieted NaN, is a failure.
    """

    def compare(got: torch.Tensor, expected: torch.Tensor) -> None:
        assert got.shape == expected.shape, f"shape {tuple(got.shape)} != {tuple(expected.shape)}"
        assert got.dtype == expected.dtype, f"dtype {got.dtype} != {expected.dtype}"
        assert got.dtype == logits.dtype, "masking changed the logit dtype"
        taken, kept = got != -_INF, expected != -_INF
        assert torch.equal(taken, kept), "mask differs from the reference"
        passed = taken & ~logits.isnan()
        bits = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
            logits.element_size()
        ]
        assert torch.equal(got[passed].view(bits), logits[passed].view(bits)), (
            "retained logits changed"
        )
        assert got[taken & logits.isnan()].isnan().all(), "retained NaN changed"

    return compare


def _assert_top_set(masked: torch.Tensor, logits: torch.Tensor) -> None:
    """Per row: the largest logit is kept, and no masked logit exceeds a kept one."""
    kept = masked != -_INF
    values = logits.float()
    assert kept.gather(1, values.argmax(-1, keepdim=True)).all()
    lowest_kept = values.masked_fill(~kept, _INF).amin(-1)
    highest_masked = values.masked_fill(kept, -_INF).amax(-1)
    assert (highest_masked <= lowest_kept).all()


class TopKMaskFwdTest(TopKMaskWorkload, TestBase):
    """``TestBase`` view of the workload: the sorted-row reference is the reference."""


# --------------------------------------------------------------------------- #
# manifest-shaped calls
# --------------------------------------------------------------------------- #


@TopKMaskFwdFixture
def test_top_k_mask_matches_the_reference(B, V, k_list, dtype) -> None:
    """The manifest-shaped calls: an exact top-k mask with the kept bits intact."""
    test = TopKMaskFwdTest(B, V, k_list, dtype)
    op = TopKMaskFwdOp()
    logits, k = test.gen_inputs()
    test.check(op, logits, k, compare=_mask_comparators(logits))


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_top_k_mask_keeps_at_least_k_per_row(dtype: torch.dtype) -> None:
    """``k = 1``, a ``k`` a bfloat16 tie overruns, ``k == V`` and ``k > V`` (GPU
    ``test_top_k_mask``)."""
    vocab = 32000
    test = TopKMaskFwdTest(4, vocab, (1, 50, vocab, vocab + 7), dtype)
    logits, k = test.gen_inputs()

    # The reference first: the kept set is a top set, at least k per row, and a
    # row with k >= V is whole.
    ref = test.ref_program(logits, k)
    _assert_top_set(ref, logits)
    kept = (ref != -_INF).sum(-1)
    assert (kept >= k.clamp(max=vocab)).all()
    rows_whole = k >= vocab
    assert torch.equal(kept[rows_whole], torch.full_like(kept[rows_whole], vocab))

    test.check(TopKMaskFwdOp(), logits, k, compare=_mask_comparators(logits))


# --------------------------------------------------------------------------- #
# special values, bit for bit
# --------------------------------------------------------------------------- #


def _special_rows(vocab: int, dtype: torch.dtype) -> torch.Tensor:
    """Six rows: noise, both zeros, both infinities, NaN, one repeated value, and two."""
    device = _device()
    rows = torch.randn(6, vocab, device=device).to(dtype)
    rows[1, ::2], rows[1, 1::2] = 0.0, -0.0
    rows[2, :7], rows[2, 7:14] = _INF, -_INF
    rows[3, :5] = float("nan")
    rows[4] = 1.5
    rows[5] = torch.where(torch.arange(vocab, device=device) % 3 == 0, 2.0, -2.0).to(dtype)
    return rows


@pytest.mark.parametrize(
    "dtype, vocab",
    [
        # 16-bit keys with the row on the vector, 16-bit and 32-bit keys with it off.
        pytest.param(torch.bfloat16, 4096, id="bf16-4096"),
        pytest.param(torch.float16, 999, id="fp16-999"),
        pytest.param(torch.float32, 999, id="fp32-999"),
        pytest.param(torch.bfloat16, 4099, id="bf16-4099"),
        pytest.param(torch.float16, 4099, id="fp16-4099"),
        pytest.param(torch.float32, 4099, id="fp32-4099"),
    ],
)
def test_top_k_mask_matches_the_reference_bit_for_bit(dtype: torch.dtype, vocab: int) -> None:
    """Each row is cut where its own special values sit: at a zero, at an infinity, at a
    NaN, among equal values, and at a k the row leaves whole (GPU
    ``test_top_k_mask_matches_the_reference_bit_for_bit``)."""
    logits = _special_rows(vocab, dtype)
    k = torch.tensor(
        [1, vocab // 2, 3, 2, vocab // 4, vocab], dtype=torch.int32, device=logits.device
    )
    op = TopKMaskFwdOp()
    compare = _mask_comparators(logits)
    compare(op(logits, k), top_k_mask(logits, k))
    # The NaN row leaves whole.
    k[3] = vocab
    compare(op(logits, k), top_k_mask(logits, k))


@pytest.mark.packaging
def test_top_k_mask_cuts_a_row_its_samples_misplace() -> None:
    """Every value a sample can land on is the row's smallest, so the bracket the samples
    give holds no rank the k-th value can take (GPU
    ``test_top_k_mask_cuts_a_row_its_samples_misplace``)."""
    vocab = 8192
    device = _device()
    columns = torch.arange(vocab, device=device)
    logits = torch.where(columns % 4 == 0, 0.0, 1.0).to(torch.float32)[None]
    k = torch.tensor([vocab // 2], dtype=torch.int32, device=device)
    _mask_comparators(logits)(TopKMaskFwdOp()(logits, k), top_k_mask(logits, k))


# --------------------------------------------------------------------------- #
# aligned copies, refusals and roofline
# --------------------------------------------------------------------------- #


@pytest.mark.smoke
def test_logits_off_a_vector_boundary_give_the_aligned_result() -> None:
    """Logits starting one element past a 16-byte boundary mask as their aligned copy does
    (the GPU file's ``test_probabilities_off_a_vector_boundary_give_the_aligned_result``,
    top-k mask only)."""
    logits, k = TopKMaskWorkload(4, 64, (1, 5, 64, 65), torch.float32).gen_inputs()
    want = TopKMaskFwdOp()(logits, k)
    moved = torch.empty(logits.numel() + 1, dtype=logits.dtype, device=logits.device)
    shifted = moved[1:].copy_(logits.reshape(-1)).view(logits.shape)
    got = TopKMaskFwdOp()(shifted, k)
    # Bit patterns: a NaN surviving both runs must not compare unequal to itself.
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


@pytest.mark.smoke
def test_top_k_mask_refuses_a_row_one_block_cannot_hold() -> None:
    """A row wider than the launch policy holds is refused before anything is built (the
    GPU file's ``test_top_k_mask_refuses_a_row_one_cta_cannot_hold``, against the NPU
    limit: ``block_size * _MAX_SLOTS``)."""
    device = _device()
    logits = torch.randn(1, 1 << 19, dtype=torch.bfloat16, device=device)
    k = torch.ones(1, dtype=torch.int32, device=device)
    op = TopKMaskFwdOp()
    with pytest.raises(ValueError, match="supports rows of at most"):
        op(logits, k)
    assert not op._kernel_cache and op.kernel is None


@pytest.mark.smoke
def test_out_of_contract_calls_are_refused() -> None:
    """Integer logits, a ``k`` below 1 and a ``k`` that is not one per row (the GPU file's
    generated-check rejections; the NPU project raises ``TypeError`` for a dtype and
    ``ValueError`` for a value, as its other ops do)."""
    logits, k = TopKMaskWorkload(4, 64, (1, 5, 64, 65), torch.float32).gen_inputs()
    op = TopKMaskFwdOp()
    with pytest.raises(TypeError, match="logits must be one of"):
        op(logits.to(torch.int32), k)
    below_one = k.clone()
    below_one[0] = 0
    with pytest.raises(ValueError, match="k must be at least 1"):
        op(logits, below_one)
    with pytest.raises(ValueError, match="one entry per row"):
        op(logits, k[:3])


@pytest.mark.smoke
def test_roofline_prices_the_restricted_rows() -> None:
    """``flops = 2 * V`` per row with ``k < V`` (the identity row costs nothing) and
    ``bytes`` = logits read + masked logits written + k read, as the manifest entry
    inlines the GPU ``top_k_mask_roofline``."""
    B, V = 2, 64
    logits, k = TopKMaskWorkload(B, V, (1, V + 7), torch.float32).gen_inputs()
    op = TopKMaskFwdOp()
    op(logits, k)
    assert op.eval_roofline() == (2 * V, 2 * B * V * logits.element_size() + B * 4)


@pytest.mark.smoke
def test_kernel_class_declares_the_npu_launch_policy() -> None:
    """K5/K9: no CUDA arch gate, ``threads`` collapsed into ``block_size`` (``threads *
    vec``), and the row limit the GPU ``refusal`` enforced still comes from the policy
    -- checked from the class alone, since the imported factory is still the GPU one."""
    assert TopKMaskFwdKernel.supported_archs is None
    vec = 16 // torch.bfloat16.itemsize
    block_size = TopKMaskFwdKernel._THREADS * vec
    assert block_size == 8192
    # The widest manifest row, gpt-oss-120b's 201088, still fits.
    assert block_size * TopKMaskFwdKernel._MAX_SLOTS == 262144 > 201088


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
