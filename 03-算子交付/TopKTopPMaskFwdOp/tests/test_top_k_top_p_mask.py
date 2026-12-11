"""Correctness tests for TopKTopPMaskFwdOp (NPU).

Ported from the GPU TileOPs ``tests/ops/test_sampling.py``, which is shared by
the whole sampling family (min-p, top-p, top-k+top-p, sampling-from-probs,
chain-speculative-sampling).  Only the top-k+top-p cases are carried over:

- ``test_top_k_top_p_mask`` -- the GPU test's shape (``V=32000``,
  ``k_list=[1, 50, V, V + 7]``) under all three dtypes, with one row tied at the
  top-p boundary, and the reference's own properties checked first.
- ``test_top_k_top_p_mask_cuts_special_rows_where_the_reference_does`` -- six
  rows of special values (both zeros, both infinities, NaN, one repeated value,
  two values) at vocabularies on and off the vector boundary, the NaN row cut
  both ways (a ``k`` that drops its NaNs and one that keeps them).
- ``test_top_p_keeps_probabilities_tied_by_float32_rounding`` -- distinct logits
  whose float32 probabilities tie cross the nucleus boundary together.
- ``test_probabilities_off_a_vector_boundary_give_the_aligned_result``,
  ``test_top_k_top_p_mask_refuses_a_row_one_block_cannot_hold`` and the
  integer-logits / ``k`` / ``p`` contract rejections from the GPU file's
  generated-check cases.
- the manifest-shaped grid (``TopKTopPMaskFwdFixture``), the roofline formula
  and the NPU launch-policy declaration of the Kernel class.

The GPU file's checks go through ``workloads.numerics.compare_outputs`` with a
``Custom`` "nucleus boundary within 1e-4 probability mass" policy
(``logit_mask_validator(logits, near)``, ``near`` taken from the top-k mask's
own float32 probabilities).  The NPU project has no ``workloads.numerics``, so
that policy is re-expressed here with plain ``torch`` calls
(``_mask_comparators``).  The GPU ``_run`` wrapper (skip when no implementation
serves the op) and the ``sm89`` / ``in_tree_kernels`` marks are CUDA selection
facts with no NPU counterpart; the row-width refusal is kept, against the NPU
launch policy's limit.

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
from tileops.kernels.sampling import TopKTopPMaskFwdKernel
from tileops.ops.sampling.top_k_top_p_mask import TopKTopPMaskFwdOp
from tileops.testing.test_base import TestBase
from tileops.workloads.sampling import (
    TopKTopPMaskFwdFixture,
    TopKTopPMaskWorkload,
    probability_above,
    top_k_mask,
    top_p_mask,
)

_INF = float("inf")
# Allow threshold-rounding differences only for tokens this close to the cutoff.
_MARGIN = 1e-4


def _device() -> str:
    """The device the backend selects (T1)."""
    return get_device_backend().name


def _nucleus_boundary(
    logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor
) -> torch.Tensor:
    """True where a row's survivor sits within ``_MARGIN`` of the nucleus boundary.

    The GPU verification's ``near`` (``top_p_mask_verification(logits, p, k=k)``):
    the exclusive probability mass above each token is taken over the logits the
    top-k filter left, and a token is near the boundary when that mass lands
    within ``_MARGIN`` of ``p``.
    """
    selected = top_k_mask(logits, k)
    mass = probability_above(selected.float().softmax(-1))
    return (mass - p[:, None]).abs() <= _MARGIN


def _mask_comparators(logits: torch.Tensor, near: torch.Tensor):
    """The GPU ``logit_mask_validator(logits, near)`` policy: mask away from the boundary, kept bits.

    The mask may differ from the reference's only where the reference's own
    float32 mass sits within ``_MARGIN`` of ``p`` (two correct implementations
    round that boundary differently), and every kept logit must come back bit
    for bit -- so ``-0.0`` where the reference keeps ``0.0``, or a quieted NaN,
    is a failure.
    """

    def compare(got: torch.Tensor, expected: torch.Tensor) -> None:
        assert got.shape == expected.shape, f"shape {tuple(got.shape)} != {tuple(expected.shape)}"
        assert got.dtype == expected.dtype, f"dtype {got.dtype} != {expected.dtype}"
        assert got.dtype == logits.dtype, "masking changed the logit dtype"
        taken, kept = got != -_INF, expected != -_INF
        assert not ((taken ^ kept) & ~near).any(), "mask differs away from the nucleus boundary"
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


def _assert_nucleus(
    masked: torch.Tensor, logits: torch.Tensor, p: torch.Tensor, *, margin: float
) -> None:
    """The kept tokens hold at least ``p``, less than ``p`` without their least probable value,
    and every token of that value."""
    _assert_top_set(masked, logits)
    kept = masked != -_INF
    probs = logits.float().softmax(-1)
    lowest = probs.masked_fill(~kept, _INF).amin(-1, keepdim=True)
    assert ((probs * kept).sum(-1) >= p - margin).all()
    assert ((probs * (kept & (probs > lowest))).sum(-1) < p + margin).all()
    # Tokens tied with the least probable kept one are kept with it.
    assert not (~kept & (probs == lowest)).any()


def _tie_at_the_boundary(logits: torch.Tensor, p: torch.Tensor) -> None:
    """Row 1 becomes three equal top tokens and ``p[1] = 0.5``: all three survive top-p."""
    logits[1] = -100.0
    logits[1, :3] = 0.0
    p[1] = 0.5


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


class TopKTopPMaskFwdTest(TopKTopPMaskWorkload, TestBase):
    """``TestBase`` view of the workload: the top-k then top-p reference is the reference."""


# --------------------------------------------------------------------------- #
# manifest-shaped calls
# --------------------------------------------------------------------------- #


@TopKTopPMaskFwdFixture
def test_top_k_top_p_mask_matches_the_reference(B, V, k_list, dtype) -> None:
    """The manifest-shaped calls: the nucleus mask with the kept bits intact."""
    test = TopKTopPMaskFwdTest(B, V, k_list, dtype)
    op = TopKTopPMaskFwdOp()
    logits, k, p = test.gen_inputs()
    test.check(op, logits, k, p, compare=_mask_comparators(logits, _nucleus_boundary(logits, k, p)))


# --------------------------------------------------------------------------- #
# the GPU test file's own cases
# --------------------------------------------------------------------------- #


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_top_k_top_p_mask(dtype: torch.dtype) -> None:
    """``k = 1``, a ``k`` a bfloat16 tie overruns, ``k == V`` and ``k > V``, with one row
    tied at the top-p boundary (GPU ``test_top_k_top_p_mask``)."""
    vocab = 32000
    test = TopKTopPMaskFwdTest(4, vocab, (1, 50, vocab, vocab + 7), dtype)
    logits, k, p = test.gen_inputs()
    _tie_at_the_boundary(logits, p)

    # The reference first: the mask is inside the top-k keep set, and it is a nucleus
    # of the survivors.
    ref = test.ref_program(logits, k, p)
    top_k = top_k_mask(logits, k)
    assert ((ref != -_INF) <= (top_k != -_INF)).all()
    _assert_nucleus(ref, top_k, p, margin=_MARGIN)

    test.check(
        TopKTopPMaskFwdOp(),
        logits,
        k,
        p,
        compare=_mask_comparators(logits, _nucleus_boundary(logits, k, p)),
    )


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
@pytest.mark.parametrize("repetitions", [1, 3])
def test_top_k_top_p_mask_cuts_special_rows_where_the_reference_does(
    dtype: torch.dtype, vocab: int, repetitions: int
) -> None:
    """Row 1's top-k bound lands on a zero and the other zero is kept with it; rows 2 and 3
    have no finite largest logit once ``k`` leaves them whole, so the reference's
    probabilities are NaN, top-p removes nothing and the kept sets have to agree exactly.
    The NaN row is cut both ways: at a ``k`` that drops its NaNs and at one that keeps them
    (GPU ``test_top_k_top_p_mask_cuts_special_rows_where_the_reference_does``)."""
    logits = _special_rows(vocab, dtype).repeat(repetitions, 1)
    device = logits.device
    logits[3::6, 5:] = -1000.0
    logits[3::6, 5:10] = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0], dtype=dtype, device=device)
    p = torch.tensor([0.9, 0.95, 0.8, 0.5, 0.6, 0.5], dtype=torch.float32, device=device).repeat(
        repetitions
    )
    op = TopKTopPMaskFwdOp()
    for nan_k in (2, 10, vocab):
        k = torch.tensor(
            [1, vocab // 2, vocab, nan_k, vocab // 4, vocab // 3], dtype=torch.int32, device=device
        ).repeat(repetitions)
        ref = top_p_mask(top_k_mask(logits, k), p)
        compare = _mask_comparators(logits, _nucleus_boundary(logits, k, p))
        out = op(logits, k, p)
        compare(out, ref)
        if nan_k == 10:
            assert ((out[3::6] != -_INF).sum(-1) == 1).all()


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_top_p_keeps_probabilities_tied_by_float32_rounding(dtype: torch.dtype) -> None:
    """Distinct logits whose softmax probabilities tie must cross the boundary together (GPU
    ``test_top_p_keeps_probabilities_tied_by_float32_rounding``, fused-mask case)."""
    device = _device()
    logits = torch.tensor([[0.0, 1e-8, -200.0]], dtype=dtype, device=device)
    k = torch.tensor([2], dtype=torch.int32, device=device)
    p = torch.tensor([0.25], device=device)
    out = TopKTopPMaskFwdOp()(logits, k, p)
    probs = logits.float().softmax(-1)
    assert probs[0, 0] == probs[0, 1]
    assert torch.equal(out != -_INF, torch.tensor([[True, True, False]], device=device))
    assert torch.equal(out[:, :2], logits[:, :2])


# --------------------------------------------------------------------------- #
# aligned copies, refusals and roofline
# --------------------------------------------------------------------------- #


@pytest.mark.smoke
def test_logits_off_a_vector_boundary_give_the_aligned_result() -> None:
    """Logits starting one element past a 16-byte boundary mask as their aligned copy does
    (the GPU file's ``test_probabilities_off_a_vector_boundary_give_the_aligned_result``,
    top-k+top-p case)."""
    logits, k, p = TopKTopPMaskWorkload(4, 64, (1, 5, 64, 65), torch.float32).gen_inputs()
    want = TopKTopPMaskFwdOp()(logits, k, p)
    moved = torch.empty(logits.numel() + 1, dtype=logits.dtype, device=logits.device)
    shifted = moved[1:].copy_(logits.reshape(-1)).view(logits.shape)
    got = TopKTopPMaskFwdOp()(shifted, k, p)
    # Bit patterns: a NaN surviving both runs must not compare unequal to itself.
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


@pytest.mark.smoke
def test_top_k_top_p_mask_refuses_a_row_one_block_cannot_hold() -> None:
    """A row of 2**19 values is wider than the kernel holds on any architecture, so it is
    refused before anything is built (GPU ``test_top_k_top_p_mask_refuses_a_row_it_cannot_hold``,
    against the NPU limit: ``block_size * _MAX_SLOTS``)."""
    device = _device()
    logits = torch.randn(1, 1 << 19, dtype=torch.bfloat16, device=device)
    k = torch.ones(1, dtype=torch.int32, device=device)
    p = torch.full((1,), 0.9, device=device)
    op = TopKTopPMaskFwdOp()
    with pytest.raises(ValueError, match="supports rows of at most"):
        op(logits, k, p)
    assert not op._kernel_cache and op.kernel is None


@pytest.mark.smoke
def test_out_of_contract_calls_are_refused() -> None:
    """Integer logits, a ``k`` below 1, a ``k`` / ``p`` that is not one per row and a ``p``
    that is not float32 (the GPU file's generated-check rejections; the NPU project raises
    ``TypeError`` for a dtype and ``ValueError`` for a value, as its other ops do)."""
    logits, k, p = TopKTopPMaskWorkload(4, 64, (1, 5, 64, 65), torch.float32).gen_inputs()
    op = TopKTopPMaskFwdOp()
    with pytest.raises(TypeError, match="logits must be one of"):
        op(logits.to(torch.int32), k, p)
    below_one = k.clone()
    below_one[0] = 0
    with pytest.raises(ValueError, match="k must be at least 1"):
        op(logits, below_one, p)
    with pytest.raises(ValueError, match="one entry per row"):
        op(logits, k[:3], p)
    with pytest.raises(ValueError, match="one entry per row"):
        op(logits, k, p[:3])
    with pytest.raises(TypeError, match="p must be float32"):
        op(logits, k, p.to(torch.float16))


@pytest.mark.smoke
def test_roofline_prices_the_restricted_rows_and_survivors() -> None:
    """``flops`` per row is ``V`` where ``k < V`` (the identity row costs nothing) plus six
    per survivor, one for ``p`` and ``V`` for the mask; ``bytes`` = logits read + masked
    logits written + k and p read, as the manifest entry inlines the GPU
    ``top_k_top_p_mask_roofline``."""
    B, V = 2, 64
    logits, k, p = TopKTopPMaskWorkload(B, V, (1, V + 7), torch.float32).gen_inputs()
    op = TopKTopPMaskFwdOp()
    op(logits, k, p)
    flops = V * 1 + 6 * (1 + V) + B + B * V
    nbytes = 2 * B * V * logits.element_size() + 2 * B * 4
    assert op.eval_roofline() == (flops, nbytes)


@pytest.mark.smoke
def test_kernel_class_declares_the_npu_launch_policy() -> None:
    """K5/K9: no CUDA arch gate, ``threads`` collapsed into ``block_size`` (``threads *
    vec``), and the row limit the GPU ``refusal`` enforced still comes from the policy
    -- checked from the class alone, since the imported factory is still the GPU one."""
    assert TopKTopPMaskFwdKernel.supported_archs is None
    vec = 16 // torch.bfloat16.itemsize
    block_size = TopKTopPMaskFwdKernel._THREADS * vec
    assert block_size == 8192
    # The widest manifest row, Qwen3-235B's 151936, still fits at bfloat16
    # (201088, the widest row of the top-k-only sibling, fits too).
    assert block_size * TopKTopPMaskFwdKernel._MAX_SLOTS == 262144 > 201088 > 151936


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
