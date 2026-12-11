"""Correctness tests for DeltaNetFwdOp (NPU).

Ported from the GPU TileOPs ``tests/ops/test_deltanet.py`` -- the
``DeltaNetFwdTest`` cases only (the shared GPU file also covers
``DeltaNetChunkFwdOp`` / ``DeltaNetChunkBwdOp`` / ``DeltaNetRecurrentFwdOp``, which
are not migrated).  Kept from the GPU cases: the equal-length prefill call with and
without a starting state, the in-kernel Q/K L2 normalization, the packed-ragged
call, a row that is not a whole number of 64-token chunks, the partitioned prefill
(64- and 128-wide states) and the single-token decode; plus the roofline arithmetic
the GPU smoke test pinned.

The GPU ``ref_program`` called FLA (``fla.ops.delta_rule.chunk_delta_rule`` /
``fused_recurrent_delta_rule``).  FLA does not run on NPU, so the oracle is the same
recurrence written in PyTorch here: FLA's chunked forward and its fused recurrent
form are both evaluations of the ungated delta rule, and the token-by-token form
below is exact for either -- it takes initial states, packed offsets and in-kernel
L2 normalization as the op does.

NPU adaptations (T1-T4):

- T1: tensors come from the workload's ``gen_inputs`` (device backend), or from
  ``get_device_backend().name`` in the manual roofline case -- no ``"cuda"``.
- T2: the GPU CUDA-availability guards and the SM89/SM90 marker pairs are dropped;
  every case runs on the one selected backend.
- T3: no ``tune`` parametrization (heuristic config selection only).
- T4: the GPU "No configurations to tune" guards have no counterpart.

Tolerances follow the GPU ``inference_verification``: the accumulated FP32 state
takes ``3e-3`` at float16 (the bound the chunked accumulation measured) and the
same bound as the activation otherwise; a decode step, whose state stays FP32 for
one token, is held to the 16-bit output's one-rounding-unit bound.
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

from tileops.device import get_device_backend
from tileops.ops.linear_attention.deltanet_fwd import DeltaNetFwdOp
from tileops.testing.test_base import TestBase, allclose_compare
from tileops.workloads.linear_attention import DeltaNetFwdFixture, DeltaNetFwdWorkload

# What the L2 normalization adds under the square root before the reciprocal, from
# `fla.modules.l2norm.l2norm_fwd`; the GPU kernels carry the same value (L2NORM_EPS).
_L2NORM_EPS = 1e-6


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    """Normalize each head vector in FP32 (FLA's ``l2norm_fwd``)."""
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + _L2NORM_EPS)


def deltanet_fwd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    *,
    scale: float | None = None,
    l2norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ungated delta-rule inference in plain PyTorch (BTHD in, BTHD out).

    Per token: ``v_new = beta * (v - k^T S)``, ``o = scale q^T S + (scale q . k) v_new``,
    ``S += k v_new^T``.  Packed rows walk ``cu_seqlens_cpu``'s lengths with one state
    each, as the op does.
    """
    batch, seq_len, heads, dim_k = q.shape
    dim_v = v.shape[-1]
    out_dtype = q.dtype
    scale = dim_k**-0.5 if scale is None else scale

    q32, k32, v32, beta32 = q.float(), k.float(), v.float(), beta.float()
    if l2norm:
        q32, k32 = _l2norm(q32), _l2norm(k32)
    q32 = q32 * scale

    if cu_seqlens_cpu is None:
        lengths = [seq_len] * batch
        sequences = batch
    else:
        offsets = [int(value) for value in cu_seqlens_cpu]
        lengths = [end - start for start, end in zip(offsets[:-1], offsets[1:], strict=True)]
        sequences = len(lengths)

    if initial_state is None:
        state = torch.zeros(
            sequences, heads, dim_k, dim_v, dtype=torch.float32, device=q.device
        )
    else:
        # Copy: ``Tensor.float()`` returns the caller's tensor unchanged when it is
        # already float32, and the walk below updates ``state`` in place.  Aliasing it
        # would hand the op an already-advanced state (TestBase.check evaluates the
        # reference first), so every has_initial_state case would compare against a
        # different starting point.
        state = initial_state.to(torch.float32).clone()

    # OUT_TOKEN_AXIS: the recurrence walks tokens, so flatten (B, S) into one token
    # axis. Indexing the batch dimension with the token index (the earlier form) turned
    # every einsum operand into a 3-D tensor and failed all dense cases.
    q32 = q32.reshape(-1, heads, dim_k)
    k32 = k32.reshape(-1, heads, dim_k)
    v32 = v32.reshape(-1, heads, dim_v)
    beta32 = beta32.reshape(-1, heads)
    out_shape = q.shape[:-1] + (dim_v,)
    o = torch.empty((v32.shape[0], heads, dim_v), dtype=torch.float32, device=q.device)
    token0 = 0
    for index, length in enumerate(lengths):
        current = state[index].clone()
        for step in range(length):
            row = token0 + step
            q_t, k_t, v_t, beta_t = q32[row], k32[row], v32[row], beta32[row]
            old = torch.einsum("hk,hkv->hv", k_t, current)
            v_new = beta_t.unsqueeze(-1) * (v_t - old)
            inter = torch.einsum("hk,hkv->hv", q_t, current)
            intra = (q_t * k_t).sum(-1, keepdim=True) * v_new
            o[row] = inter + intra
            current = current + k_t.unsqueeze(-1) * v_new.unsqueeze(-2)
        state[index] = current
        token0 += length
    return o.to(out_dtype).reshape(out_shape), state


class DeltaNetFwdTest(DeltaNetFwdWorkload, TestBase):
    """One fwd call's workload + its PyTorch reference."""

    def ref_program(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cu_seqlens
        return deltanet_fwd_ref(
            q,
            k,
            v,
            beta,
            initial_state,
            cu_seqlens_cpu,
            l2norm=self.l2norm,
        )


def _tolerances(dtype: torch.dtype, decode: bool) -> tuple[float, float, float]:
    """``(atol, rtol, state_atol)`` -- the GPU ``inference_verification`` bounds."""
    if decode:
        # A single step keeps its state in FP32: the output takes one rounding unit of
        # the 16-bit store, the state the same bound (GPU: 4e-8 on both, measured 4e-9).
        return 1e-3, 1e-3, 1e-3
    if dtype == torch.float16:
        return 1e-3, 1e-3, 3e-3
    return 1.6e-2, 1.6e-2, 1.6e-2


def _compare_list(dtype: torch.dtype, decode: bool) -> list:
    atol, rtol, state_atol = _tolerances(dtype, decode)
    return [
        partial(allclose_compare, atol=atol, rtol=rtol),
        partial(allclose_compare, atol=state_atol, rtol=rtol),
    ]


@DeltaNetFwdFixture
def test_deltanet_fwd(
    batch: int,
    seq_len: int,
    heads: int,
    dim: int,
    dtype: torch.dtype,
    sequence_lengths: tuple[int, ...] | None,
    l2norm: bool,
) -> None:
    torch.manual_seed(2163)
    test = DeltaNetFwdTest(
        batch,
        seq_len,
        heads,
        dim,
        dtype,
        sequence_lengths=sequence_lengths,
        l2norm=l2norm,
    )
    inputs = test.gen_inputs()
    op = DeltaNetFwdOp(use_qk_l2norm_in_kernel=l2norm)
    decode = bool(inputs[0].shape[1] == 1)
    compare = _compare_list(dtype, decode)
    # The call as the workload generates it: a caller-owned FP32 state to continue.
    test.check(op, *inputs, compare=compare)
    if sequence_lengths is None:
        # Without a state the recurrence starts from zero (the GPU cases checked both).
        test.check(op, *inputs[:4], compare=compare)


def test_deltanet_fwd_roofline() -> None:
    """The GPU smoke case's roofline arithmetic, pinned at 2396 bytes."""
    device = get_device_backend().name
    q = torch.randn(1, 7, 2, 8, dtype=torch.float16, device=device)
    k = torch.randn_like(q)
    v = torch.randn(1, 7, 2, 6, dtype=torch.float16, device=device)
    beta = torch.rand(1, 7, 2, dtype=torch.float16, device=device)
    initial_state = torch.zeros(2, 2, 8, 6, dtype=torch.float32, device=device)
    cu_seqlens = torch.tensor([0, 3, 7], dtype=torch.int64, device=device)

    op = DeltaNetFwdOp(scale=0.125, use_qk_l2norm_in_kernel=True)
    op._last_call = op.deltanet_call(q, k, v, beta, initial_state, cu_seqlens)
    flops = 7 * 2 * (6 * 8 * 6 + 2 * 8) + 2 * 7 * 2 * (3 * 8 + 2)
    assert op.eval_roofline() == (flops, 2396)


def test_deltanet_fwd_rejects_unsupported_dtype() -> None:
    """The state contract is 16-bit; float32 activations are refused up front."""
    device = get_device_backend().name
    q = torch.randn(1, 8, 2, 64, dtype=torch.float32, device=device)
    beta = torch.rand(1, 8, 2, dtype=torch.float32, device=device)
    op = DeltaNetFwdOp()
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        op(q, q, q, beta)


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
