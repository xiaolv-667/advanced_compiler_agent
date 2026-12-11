"""Correctness tests for GLAFwdOp (NPU).

Ported from the GPU TileOPs ``tests/ops/test_gla.py`` -- the ``GLAFwdTest`` cases only.
That GPU file is shared by ``GLAChunkFwdOp`` / ``GLAChunkBwdOp`` / ``GLAFwdOp`` /
``GLARecurrentFwdOp``, and the three ops that are not migrated (their fixtures,
``GLAChunkFwdFixture`` / ``GLAChunkBwdFixture`` / ``GLADecodeFixture``, and their FLA
comparisons) are not ported.  Kept from the GPU file: the equal-length prefill call
with and without a starting state, a caller ``scale``, the 64- and 128-wide states, the
long partitioned prefill, the roofline arithmetic the GPU smoke test pinned, the dtype
contract and the refusal of the calls the migrated region does not serve.

The GPU ``ref_program`` called FLA (``fla.ops.gla.chunk_gla`` for a prefill,
``fused_recurrent_gla`` for decode); the GPU workload carried a float64 per-token
recurrence as its other oracle.  FLA does not run on NPU, so the oracle here is that
recurrence written in PyTorch: ``chunk_gla``'s chunked forward and the fused recurrent
form are both evaluations of the same per-token recurrence, and one token at a time in
float64 is exact for either (``gla_fwd_recurrent_torch`` in the GPU workload).

NPU adaptations (T1-T4):

- T1: tensors come from the workload's ``gen_inputs`` (device backend), or from
  ``get_device_backend().name`` in the manual cases -- no ``"cuda"``.
- T2: the GPU CUDA-availability guards (``pytest.mark.cuda_only``) and the
  SM89/SM90 marker pairs are dropped; every case runs on the one selected backend.
- T3: no ``tune`` parametrization (heuristic config selection only).
- T4: the GPU "No configurations to tune" guards have no counterpart.

Tolerances follow the GPU ``inference_verification``: the accumulated FP32 state takes
``3e-3`` at float16 (the bound the chunked accumulation measured) and the same bound as
the activation otherwise.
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
from tileops.ops.linear_attention.gla_fwd import GLAFwdOp
from tileops.testing.test_base import TestBase, allclose_compare
from tileops.workloads.linear_attention import GLAFwdFixture, GLAFwdWorkload


def gla_fwd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GLA prefill as its per-token recurrence, in float64 (BTHD in, BTHD out).

    Per token: ``S = exp(g_t) * S + k_t v_t^T``, ``o_t = scale * q_t^T S``.  The state
    stays in float64 so a gate of any decay never overflows the way the chunked form's
    ``exp(-g)`` factor can; the returned output takes the input dtype and the state
    float32, which is what the op returns (the GPU ``gla_fwd_recurrent_torch``).

    The float64 arithmetic runs on the host: the NPU takes neither a float64 matmul
    (``aclnnBatchMatMul`` refuses ``DT_DOUBLE``) nor, for practical purposes, float64
    elementwise work, so the inputs are copied to a host float64 view first and the
    results are copied back to the calling device in the dtypes the op returns.  The
    recurrence itself is unchanged.
    """
    batch, _, heads, dim_k = q.shape
    out_dtype = q.dtype
    device = q.device
    scale = dim_k**-0.5 if scale is None else scale
    q, k, v, g = (t.detach().float().cpu() for t in (q, k, v, g))
    state = (
        torch.zeros(batch, heads, dim_k, v.shape[-1], dtype=torch.float64)
        if initial_state is None
        else initial_state.detach().float().cpu().double()
    )
    outputs = []
    for step in range(q.shape[1]):
        state = state * g[:, step].double().exp().unsqueeze(-1) + (
            k[:, step].double().unsqueeze(-1) * v[:, step].double().unsqueeze(-2)
        )
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, step].double() * scale, state))
    out = torch.stack(outputs, dim=1).float().to(out_dtype).to(device)
    return out, state.float().to(device)


class GLAFwdTest(GLAFwdWorkload, TestBase):
    """One fwd call's workload + its PyTorch reference."""

    def ref_program(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return gla_fwd_ref(q, k, v, g, initial_state, scale=self.scale)


def _tolerances(dtype: torch.dtype) -> tuple[float, float, float]:
    """``(atol, rtol, state_atol)`` -- the GPU ``inference_verification`` bounds."""
    if dtype == torch.float16:
        return 1e-3, 1e-3, 3e-3
    return 1.6e-2, 1.6e-2, 1.6e-2


def _compare_list(dtype: torch.dtype) -> list:
    atol, rtol, state_atol = _tolerances(dtype)
    return [
        partial(allclose_compare, atol=atol, rtol=rtol),
        partial(allclose_compare, atol=state_atol, rtol=rtol),
    ]


@GLAFwdFixture
def test_gla_fwd(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    dtype: torch.dtype,
    scale: float | None,
    has_initial_state: bool,
) -> None:
    torch.manual_seed(2160)
    test = GLAFwdTest(
        batch,
        seq_len,
        heads,
        dim_k,
        dim_v,
        dtype,
        scale,
        has_initial_state,
    )
    inputs = test.gen_inputs()
    op = GLAFwdOp(scale)
    compare = _compare_list(dtype)
    # The call as the workload generates it: a caller-owned FP32 state to continue.
    test.check(op, *inputs, compare=compare)
    # Without a state the recurrence starts from zero (the GPU cases checked both).
    test.check(op, *inputs[:4], compare=compare)


def test_gla_fwd_roofline_counts_packed_states() -> None:
    """The GPU smoke case's roofline arithmetic, pinned at 2568 / 1800 / 1776 / 1392 bytes.

    One op instance serves packed and dense calls of the same shape: the packed rows and
    their state must not leak into the dense byte count, and a seeded call carries the
    state once more than an unseeded one.  ``K = 8`` and ``V = 6`` keep the two activation
    widths apart, so a wrong per-token width shows up in the count.
    """
    device = get_device_backend().name
    q, k, g = (torch.empty(1, 7, 2, 8, dtype=torch.float16, device=device) for _ in range(3))
    v = torch.empty(1, 7, 2, 6, dtype=torch.float16, device=device)
    seeded = torch.empty(2, 2, 8, 6, dtype=torch.float32, device=device)
    cu = torch.tensor([0, 3, 7], dtype=torch.int64, device=device)

    op = GLAFwdOp()
    flops = 7 * 2 * (5 * 8 * 6 + 8 + 6)
    for state, lengths, expected_bytes in (
        (seeded, cu, 2568),
        (None, cu, 1800),
        (seeded[:1], None, 1776),
        (None, None, 1392),
    ):
        op._last_call = op.gla_call(q, k, v, state, lengths)
        assert op.eval_roofline() == (flops, expected_bytes)


def test_gla_fwd_rejects_unsupported_dtype() -> None:
    """The state contract is 16-bit; float32 activations are refused up front."""
    device = get_device_backend().name
    x = torch.randn(1, 1024, 4, 64, dtype=torch.float32, device=device)
    op = GLAFwdOp()
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        op(x, x, x, x)


def test_gla_fwd_rejects_a_16_bit_state() -> None:
    """The recurrent state is FP32 on every backend call."""
    device = get_device_backend().name
    q = torch.randn(1, 1024, 4, 64, dtype=torch.bfloat16, device=device)
    state = torch.zeros(1, 4, 64, 64, dtype=torch.bfloat16, device=device)
    op = GLAFwdOp()
    with pytest.raises(ValueError, match="FP32 recurrent state"):
        op(q, q, q, -q.abs(), state)


def test_gla_fwd_refuses_a_packed_call() -> None:
    """A packed call belongs to the varlen regions, which are not migrated."""
    device = get_device_backend().name
    q = torch.randn(1, 1024, 4, 64, dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 512, 1024], dtype=torch.int64, device=device)
    op = GLAFwdOp()
    with pytest.raises(ValueError, match="packed"):
        op(q, q, q, -q.abs(), None, cu, cu.cpu())


def test_gla_fwd_refuses_rows_shorter_than_a_partition() -> None:
    """The partition schedule walks 16-chunk groups, so a row must hold a whole one."""
    device = get_device_backend().name
    q = torch.randn(2, 512, 4, 64, dtype=torch.bfloat16, device=device)
    op = GLAFwdOp()
    with pytest.raises(ValueError, match="1024-token partitions"):
        op(q, q, q, -q.abs())


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
