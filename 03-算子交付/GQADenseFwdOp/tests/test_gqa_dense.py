"""Correctness tests for GQADenseFwdOp (NPU).

Ported from the GPU TileOPs ``tests/ops/test_gqa.py`` -- the ``GQADenseFwdOp``
cases only.  That GPU file is shared with ``GQABwdOp`` and ``GQAVarlenFwdOp``
(not migrated), so their classes, fixtures, tests and imports are not ported.
The GPU cases that are not ported are the ones that pin an unmigrated kernel or
a CUDA arch:

- ``test_gqa_dense_fp8_causal_rectangular_matches_reference`` and the FP8
  manifest workload: the FP8 kernels (``gqa_dense_fp8``) are not migrated, so
  the op's contract is float16/bfloat16 only.
- ``test_gqa_dense_decode_dispatch_and_dynamic_sequence_lengths`` and
  ``test_gqa_dense_decode_covers_a_group_wider_than_one_head_block``: they
  assert which GPU decode kernel class serves a call (``GQADecodeBs1Kernel`` /
  ``GQADecodeKernel`` / ``GQADecodeLongContextKernel``).  Those decode kernels
  are CUDA regime specializations (K5); the NPU dense kernel serves every query
  length, so the op-level half of the group-coverage case is kept below and the
  kernel-pinning half is dropped.
- ``test_gqa_dense_long_context_reuses_configuration_tiers``: 131072-token KV
  caches are CUDA tile-tier coverage and exceed the NPU workload sizes.
- ``test_gqa_dense_decode_tunes_the_fused_rope_programs``: tuning was removed
  (K8/T3).
- the ``sm89``/``sm90`` arch parametrization and the ``_architecture`` fixture
  argument are dropped (K5), as are the ``in_tree_kernels`` / ``sm*`` marks that
  only select CUDA hardware.

Adaptations (T1-T4):

- T1: manual tensor creation goes through ``_device()`` / the workload's
  ``gen_inputs`` (``device=get_device_backend().name``); the GPU file used
  ``device="cuda"`` or ``run_device()``.
- T2: the GPU file has no ``torch.cuda`` availability guard -- nothing to
  remove.
- T3: no ``tune`` parametrization -- nothing to remove beyond the tuning case
  above.
- T4: no "No configurations to tune" try/except -- nothing to remove.

The first three cases are the smoke cases; the manifest's dtype set is float16 |
bfloat16 (the GPU fixture has no float32 case either).  Tolerances follow the GPU
``dense_gqa_verification`` (``Exact()`` -- the float32 reference against the
storage-dtype output), passed as ``atol``/``rtol`` on the 16-bit output.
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
from typing import Optional

import pytest
import torch

from tileops.device import get_device_backend
from tileops.ops.attention.gqa_dense import GQADenseFwdOp
from tileops.testing.test_base import TestBase
from tileops.workloads.attention import GQADenseWorkload, apply_dense_rope, gqa_dense_ref
from tileops.workloads.workload_base import FixtureBase

# The GPU workload's verification is ``Exact()`` on the storage-dtype output, i.e.
# the mismatch a 16-bit round-trip of a float32 result allows.
_FP16_ATOL, _FP16_RTOL = 4e-3, 4e-3
_BF16_ATOL, _BF16_RTOL = 2e-2, 2e-2


def _device() -> str:
    """T1: the device the backend resolves (the GPU file hard-coded ``"cuda"``)."""
    return get_device_backend().name


def _tolerance(dtype: torch.dtype) -> tuple[float, float]:
    return (
        (_BF16_ATOL, _BF16_RTOL) if dtype == torch.bfloat16 else (_FP16_ATOL, _FP16_RTOL)
    )


class GQADenseFwdTest(GQADenseWorkload, TestBase):
    """``TestBase`` view of the workload: the float32 reference is the workload's own."""


class GQADenseFwdFixture(FixtureBase):
    PARAMS = [
        (
            "batch, seq_len_q, seq_len_kv, heads, heads_kv, dim, is_causal, "
            "rope_layout, rotary_dim, dtype",
            [
                pytest.param(
                    1,
                    160,
                    270,
                    8,
                    2,
                    128,
                    True,
                    None,
                    None,
                    torch.bfloat16,
                    marks=[pytest.mark.smoke, pytest.mark.packaging],
                    id="smoke-prefill-bf16",
                ),
                pytest.param(
                    1,
                    160,
                    270,
                    8,
                    2,
                    128,
                    True,
                    None,
                    None,
                    torch.float16,
                    marks=[pytest.mark.smoke],
                    id="smoke-prefill-fp16",
                ),
                # Decode shape: one query row per batch entry.
                pytest.param(
                    2,
                    1,
                    512,
                    8,
                    2,
                    128,
                    True,
                    None,
                    None,
                    torch.float16,
                    marks=[pytest.mark.smoke],
                    id="smoke-decode-fp16",
                ),
                # Fused rotation: split-half and adjacent-pair layouts.
                pytest.param(
                    1,
                    160,
                    270,
                    8,
                    2,
                    128,
                    True,
                    "neox",
                    64,
                    torch.float16,
                    marks=[pytest.mark.full],
                    id="full-rope-neox-fp16",
                ),
                pytest.param(
                    1,
                    160,
                    270,
                    8,
                    2,
                    128,
                    True,
                    "interleaved",
                    64,
                    torch.float16,
                    marks=[pytest.mark.full],
                    id="full-rope-interleaved-fp16",
                ),
                # No causal mask, and a full-width rotation in bfloat16.
                pytest.param(
                    1,
                    160,
                    270,
                    8,
                    2,
                    128,
                    False,
                    None,
                    None,
                    torch.bfloat16,
                    marks=[pytest.mark.full],
                    id="full-noncausal-bf16",
                ),
                pytest.param(
                    1,
                    160,
                    270,
                    8,
                    2,
                    128,
                    True,
                    "neox",
                    128,
                    torch.bfloat16,
                    marks=[pytest.mark.full],
                    id="full-rope-full-width-bf16",
                ),
                # Rectangular chunked prefill and the square Qwen3-8B shape.
                pytest.param(
                    2,
                    128,
                    2048,
                    32,
                    8,
                    128,
                    True,
                    None,
                    None,
                    torch.bfloat16,
                    marks=[pytest.mark.full],
                    id="full-chunked-prefill-bf16",
                ),
                pytest.param(
                    1,
                    896,
                    896,
                    8,
                    2,
                    128,
                    True,
                    None,
                    None,
                    torch.float16,
                    marks=[pytest.mark.full],
                    id="full-square-fp16",
                ),
            ],
        ),
    ]


@GQADenseFwdFixture
def test_gqa_dense_fwd_op(
    batch: int,
    seq_len_q: int,
    seq_len_kv: int,
    heads: int,
    heads_kv: int,
    dim: int,
    is_causal: bool,
    rope_layout: Optional[str],
    rotary_dim: Optional[int],
    dtype: torch.dtype,
) -> None:
    """Every capability the dense kernel serves agrees with the float32 reference."""
    test = GQADenseFwdTest(
        batch,
        seq_len_q,
        seq_len_kv,
        heads,
        heads_kv,
        dim,
        dtype,
        is_causal=is_causal,
        rotary_dim=rotary_dim,
        rope_layout="neox" if rope_layout is None else rope_layout,
    )
    op = GQADenseFwdOp(
        is_causal=is_causal,
        pos_encoding_mode="rope" if rope_layout is not None else "none",
        rotary_dim=rotary_dim,
        rope_layout="neox" if rope_layout is None else rope_layout,
    )
    atol, rtol = _tolerance(dtype)
    test.check(op, *test.gen_inputs(), atol=atol, rtol=rtol)


@pytest.mark.smoke
def test_gqa_dense_reuses_one_kernel_across_sequence_lengths() -> None:
    """One op instance serves every sequence length (the GPU case's intent).

    The GPU program reads its sequence extents at runtime, so a reused op must
    not rebuild or recompute for each shape; the NPU kernel is bound per call
    shape through the op's cache.
    """
    heads, heads_kv, dim, batch = 8, 2, 128, 2
    op = GQADenseFwdOp()
    atol, rtol = _tolerance(torch.float16)
    for seq_len_q, seq_len_kv in (
        (2, 270),
        (2, 271),
        (160, 270),
        (896, 896),
        (2, 270),
    ):
        q = torch.randn(batch, seq_len_q, heads, dim, device=_device(), dtype=torch.float16)
        k = torch.randn(batch, seq_len_kv, heads_kv, dim, device=_device(), dtype=torch.float16)
        v = torch.randn_like(k)
        out = op(q, k, v)
        assert out.shape == q.shape
        torch.testing.assert_close(
            out,
            gqa_dense_ref(q, k, v, heads=heads, heads_kv=heads_kv, is_causal=True),
            atol=atol,
            rtol=rtol,
        )


@pytest.mark.smoke
def test_gqa_dense_decode_combines_splits_at_large_scores() -> None:
    """Q and K scaled by 4 put the scores where a 16-bit row statistic loses steps.

    The GPU case guards a decode path that combines partial results in float32.
    The NPU dense kernel carries one float32 running frame, so the property the
    case asserts is that large logits still match the float32 reference.
    """
    torch.manual_seed(0)
    batch, heads, heads_kv, dim, seq_len_kv = 2, 8, 2, 128, 2048
    q = torch.randn(batch, 1, heads, dim, device=_device(), dtype=torch.bfloat16) * 4
    k = torch.randn(batch, seq_len_kv, heads_kv, dim, device=_device(), dtype=torch.bfloat16) * 4
    v = torch.randn_like(k)
    atol, rtol = _tolerance(torch.bfloat16)
    torch.testing.assert_close(
        GQADenseFwdOp()(q, k, v),
        gqa_dense_ref(q, k, v, heads=heads, heads_kv=heads_kv, is_causal=True),
        atol=atol,
        rtol=rtol,
    )


@pytest.mark.smoke
@pytest.mark.parametrize(
    "heads, heads_kv",
    [
        pytest.param(72, 1, id="group-over-a-block"),
        pytest.param(71, 1, id="group-over-a-block-odd"),
        pytest.param(142, 2, id="group-over-a-block-two-kv-heads"),
    ],
)
@pytest.mark.parametrize(
    "dim, dtype",
    [
        pytest.param(64, torch.bfloat16, id="dim-64-bf16"),
        pytest.param(256, torch.float16, id="dim-256-fp16"),
        pytest.param(256, torch.bfloat16, id="dim-256-bf16"),
    ],
)
def test_gqa_dense_covers_a_group_wider_than_one_head_block(
    heads: int, heads_kv: int, *, dim: int, dtype: torch.dtype
) -> None:
    """Every output head is written when the group needs more than one head tile.

    The GPU case also pinned ``GQADecodeKernel``'s ``block_H = 64``; that kernel
    is not migrated, so only the op-level coverage is kept.
    """
    lengths = (1, 63, 2048) if dim == 256 else (2048,)
    atol, rtol = _tolerance(dtype)
    for seq_len_kv in lengths:
        q = torch.randn(2, 1, heads, dim, device=_device(), dtype=dtype)
        k = torch.randn(2, seq_len_kv, heads_kv, dim, device=_device(), dtype=dtype)
        v = torch.randn_like(k)
        reference = gqa_dense_ref(q, k, v, heads=heads, heads_kv=heads_kv, is_causal=True)
        torch.testing.assert_close(
            GQADenseFwdOp()(q, k, v), reference, atol=atol, rtol=rtol
        )


@pytest.mark.smoke
@pytest.mark.parametrize(
    "is_causal, use_rope",
    [
        pytest.param(True, False, id="causal"),
        pytest.param(True, True, id="causal-rope"),
        pytest.param(False, False, id="noncausal", marks=pytest.mark.full),
        pytest.param(False, True, id="noncausal-rope", marks=pytest.mark.full),
    ],
)
def test_gqa_dense_sliding_window_matches_reference(
    is_causal: bool, use_rope: bool
) -> None:
    """The windowed kernel serves both window bounds, with and without rotation."""
    batch, seq_len, heads, heads_kv, dim = 1, 270, 8, 2, 128
    window_size_left = 64
    window_size_right = 0 if is_causal else 32
    sm_scale = 0.125
    softcap = 2.0
    rotary_dim = 64
    q = torch.randn(batch, seq_len, heads, dim, device=_device(), dtype=torch.float16)
    k = torch.randn(batch, seq_len, heads_kv, dim, device=_device(), dtype=torch.float16)
    v = torch.randn_like(k)
    if use_rope:
        angles = torch.randn(seq_len, rotary_dim // 2, device=_device()) * 0.1
        rope_cos, rope_sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
    else:
        rope_cos = rope_sin = None
    op = GQADenseFwdOp(
        is_causal=is_causal,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        sm_scale=sm_scale,
        softcap=softcap,
        pos_encoding_mode="rope" if use_rope else "none",
        rotary_dim=rotary_dim if use_rope else None,
    )
    output = op(q, k, v, rope_cos=rope_cos, rope_sin=rope_sin)
    if use_rope:
        positions = torch.arange(seq_len, device=_device())
        q = apply_dense_rope(
            q, positions, rope_cos, rope_sin, rotary_dim=rotary_dim, layout="neox"
        )
        k = apply_dense_rope(
            k, positions, rope_cos, rope_sin, rotary_dim=rotary_dim, layout="neox"
        )
    atol, rtol = _tolerance(q.dtype)
    torch.testing.assert_close(
        output,
        gqa_dense_ref(
            q,
            k,
            v,
            heads=heads,
            heads_kv=heads_kv,
            is_causal=is_causal,
            sm_scale=sm_scale,
            softcap=softcap,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
        ),
        atol=atol,
        rtol=rtol,
    )


@pytest.mark.smoke
@pytest.mark.parametrize(
    "sm_scale, softcap",
    [
        pytest.param(0.125, 50.0, id="explicit-scale-softcap"),
        pytest.param(None, 50.0, id="default-scale-softcap"),
    ],
)
def test_gqa_dense_softcap_matches_reference(
    sm_scale: Optional[float], softcap: float
) -> None:
    """A logit softcap applies to the visible logits only (the GPU decode cases)."""
    batch, seq_len_q, seq_len_kv, heads, heads_kv, dim = 2, 1, 2049, 8, 2, 128
    test = GQADenseFwdTest(
        batch,
        seq_len_q,
        seq_len_kv,
        heads,
        heads_kv,
        dim,
        torch.bfloat16,
        sm_scale=sm_scale,
        softcap=softcap,
    )
    op = GQADenseFwdOp(sm_scale=sm_scale, softcap=softcap)
    atol, rtol = _tolerance(torch.bfloat16)
    test.check(op, *test.gen_inputs(), atol=atol, rtol=rtol)


@pytest.mark.smoke
def test_gqa_dense_fwd_eval_roofline() -> None:
    """``eval_roofline`` prices the visible scores of the last call.

    The arithmetic is the GPU ``gqa_dense_fwd_roofline``: per visible score a QK
    and a PV contraction over ``D`` plus the softmax's 5 ops, and a normalizing
    divide per output element; each tensor moves once.
    """
    batch, seq_len_q, seq_len_kv, heads, heads_kv, dim = 2, 64, 512, 8, 2, 128
    q = torch.randn(batch, seq_len_q, heads, dim, device=_device(), dtype=torch.float16)
    k = torch.randn(batch, seq_len_kv, heads_kv, dim, device=_device(), dtype=torch.float16)
    v = torch.randn_like(k)
    for is_causal in (True, False):
        op = GQADenseFwdOp(is_causal=is_causal)
        op(q, k, v)
        flops, mem_bytes = op.eval_roofline()
        rows = min(seq_len_q, seq_len_kv) if is_causal else seq_len_q
        scores = rows * seq_len_kv - rows * (rows - 1) // 2 if is_causal else seq_len_q * seq_len_kv
        expected_flops = batch * heads * (scores * (4 * dim + 5) + rows * dim)
        assert flops == expected_flops, (
            f"flops {flops} != {expected_flops} (is_causal={is_causal})"
        )
        q_elems = batch * seq_len_q * heads * dim
        kv_elems = batch * seq_len_kv * heads_kv * dim
        expected_bytes = 2 * (q_elems + kv_elems) * torch.float16.itemsize
        assert mem_bytes == expected_bytes, f"bytes {mem_bytes} != {expected_bytes}"


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
