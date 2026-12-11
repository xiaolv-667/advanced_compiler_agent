"""Tests for the GLA ops: chunkwise forward and backward, inference, decode."""

import ast
import itertools
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest
import torch

from tests.workload_test_base import FixtureBase, TestBase
from tileops.backend import TensorSpec, registry
from tileops.kernels.linear_attention.gla.call_spec import GLACall
from tileops.kernels.linear_attention.gla.dense_decode import GLADenseDecodeFwdKernel
from tileops.kernels.linear_attention.gla.dense_prefill_partitioned import (
    GLADensePrefillPartitionedKernel,
)
from tileops.kernels.linear_attention.gla.dense_prefill_subchunk import (
    GLADensePrefillSubchunkKernel,
)
from tileops.ops import (
    GLAChunkBwdOp,
    GLAChunkFwdOp,
    GLAFwdOp,
    GLARecurrentFwdOp,
    GLARecurrentGatedMultiStepFwdOp,
    GLARecurrentMultiStepFwdOp,
)
from workloads.device import run_device, run_device_is_cuda
from workloads.linear_attention.gla import (
    GLADecodeWorkload,
    GLAFwdWorkload,
    chunkwise_verification,
    decode_verification,
    gla_autograd_bwd_torch,
    gla_decode_gated_multistep_torch,
    gla_decode_multistep_torch,
    gla_decode_torch,
    gla_fwd_chunked_torch,
    gla_fwd_recurrent_torch,
    gla_recurrent_bwd_torch,
    inference_verification,
)
from workloads.numerics import compare_outputs

try:
    from fla.ops.gla import chunk_gla
except ImportError:
    chunk_gla = None

try:
    from fla.ops.gla import fused_recurrent_gla
except ImportError:
    fused_recurrent_gla = None


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute cosine similarity between two tensors (flattened)."""
    a_flat = a.float().flatten()
    b_flat = b.float().flatten()
    return (torch.dot(a_flat, b_flat) / (a_flat.norm() * b_flat.norm() + 1e-12)).item()


class GLAChunkFwdFixture(FixtureBase):
    PARAMS = [
        (
            "batch, seq_len, heads, dim_k, dim_v, chunk_size, dtype, tune",
            [
                pytest.param(2, 64, 2, 64, 64, 64, torch.float32, False, marks=pytest.mark.smoke),
                pytest.param(2, 64, 2, 64, 64, 64, torch.float16, False, marks=pytest.mark.smoke),
                pytest.param(2, 64, 2, 64, 64, 64, torch.bfloat16, False, marks=pytest.mark.smoke),
                pytest.param(1, 128, 4, 64, 64, 64, torch.float32, False, marks=pytest.mark.full),
                pytest.param(1, 128, 4, 64, 64, 64, torch.float16, False, marks=pytest.mark.full),
                pytest.param(1, 128, 4, 64, 64, 64, torch.bfloat16, False, marks=pytest.mark.full),
                pytest.param(2, 256, 4, 64, 64, 64, torch.float16, False, marks=pytest.mark.full),
                # A 16-token chunk runs the chunk-parallel launches on one warp.
                pytest.param(1, 128, 2, 64, 64, 16, torch.bfloat16, False, marks=pytest.mark.full),
                # 80 heads fit one wave only as whole 64-row states.
                pytest.param(1, 64, 80, 64, 64, 64, torch.bfloat16, False, marks=pytest.mark.full),
                # 128 key channels form the attention factors in two 64-channel tiles.
                pytest.param(1, 128, 2, 128, 128, 32, torch.float16, False, marks=pytest.mark.full),
            ],
        ),
    ]


@GLAChunkFwdFixture
def test_gla_fwd(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    dtype: torch.dtype,
    tune: bool,
) -> None:
    torch.manual_seed(42)
    B, T, H, K, V, BC = batch, seq_len, heads, dim_k, dim_v, chunk_size
    scale = K**-0.5

    q = torch.randn(B, T, H, K, device=run_device(), dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=run_device(), dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=run_device(), dtype=dtype) * 0.1
    g = -torch.rand(B, T, H, K, device=run_device(), dtype=dtype)

    # --- Torch reference ---
    ref_o, _ref_state = gla_fwd_chunked_torch(q, k, v, g, BC, scale=scale)

    # --- FLA reference (if available; its Triton kernels need CUDA) ---
    fla = chunk_gla is not None and run_device_is_cuda()
    if fla:
        fla_o, _ = chunk_gla(q.float(), k.float(), v.float(), g.float(), scale=scale)
        cos = cosine_sim(ref_o, fla_o)
        print(f"  FLA vs ref o: cosine={cos:.6f}")
        compare_outputs(fla_o.to(dtype), ref_o.to(dtype), chunkwise_verification(dtype))

    fwd_op = GLAChunkFwdOp(
        chunk_size=BC,
        scale=scale,
    )
    if tune:
        fwd_op.request_tune()
    op_o, _ = fwd_op(q, k, v, g)

    cos = cosine_sim(ref_o, op_o)
    print(f"  TileOPs vs ref o: cosine={cos:.6f}")
    compare_outputs(op_o, ref_o.to(op_o.dtype), chunkwise_verification(dtype))

    # --- TileOPs vs FLA ---
    if fla:
        cos = cosine_sim(fla_o, op_o)
        print(f"  TileOPs vs FLA o: cosine={cos:.6f}")
        compare_outputs(op_o, fla_o.to(op_o.dtype), chunkwise_verification(dtype))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_fwd_carries_the_initial_state() -> None:
    """The state walk starts from the given state, and the final state is the one it leaves."""
    torch.manual_seed(42)
    B, T, H, K, V, BC = 2, 128, 2, 64, 64, 64
    q, k = (
        torch.randn(B, T, H, K, device=run_device(), dtype=torch.bfloat16) * 0.1 for _ in range(2)
    )
    v = torch.randn(B, T, H, V, device=run_device(), dtype=torch.bfloat16) * 0.1
    g = -torch.rand(B, T, H, K, device=run_device(), dtype=torch.bfloat16)
    state = torch.randn(B, H, K, V, device=run_device(), dtype=torch.float32) * 0.1
    ref_o, ref_state = gla_fwd_chunked_torch(q, k, v, g, BC, scale=K**-0.5, initial_state=state)
    o, final_state = GLAChunkFwdOp(chunk_size=BC, scale=K**-0.5)(q, k, v, g, state)
    compare_outputs(
        (o, final_state), (ref_o.to(o.dtype), ref_state), chunkwise_verification(torch.bfloat16)
    )


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_fwd_stays_exact_when_a_chunk_decays_past_the_split_factors() -> None:
    """A gate of ten per token decays a chunk past what exp(g) and exp(-g) can carry as factors.

    Such a chunk forms its attention exactly, pair by pair; the factored product would
    overflow one factor and flush the other.
    """
    torch.manual_seed(2237)
    B, T, H, K, V, BC = 1, 128, 2, 64, 64, 64
    q, k = (
        torch.randn(B, T, H, K, device=run_device(), dtype=torch.float16) * 0.1 for _ in range(2)
    )
    v = torch.randn(B, T, H, V, device=run_device(), dtype=torch.float16) * 0.1
    g = -torch.rand(B, T, H, K, device=run_device(), dtype=torch.float16) * 10.0
    o, final_state = GLAChunkFwdOp(chunk_size=BC, scale=K**-0.5)(q, k, v, g)
    ref_o, ref_state = gla_fwd_recurrent_torch(q, k, v, g, K**-0.5)
    compare_outputs(
        (o, final_state), (ref_o.to(o.dtype), ref_state), chunkwise_verification(torch.float16)
    )


def _fla_autograd_bwd(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute GLA backward gradients via FLA's chunk_gla + autograd.

    FLA uses the same BTHD layout and g shape [B, T, H, K] as TileOPs.

    Returns:
        (dq, dk, dv, dg) all in float32.
    """
    q_ = q.float().detach().requires_grad_(True)
    k_ = k.float().detach().requires_grad_(True)
    v_ = v.float().detach().requires_grad_(True)
    g_ = g.float().detach().requires_grad_(True)

    o, _ = chunk_gla(q_, k_, v_, g_, scale=scale)
    loss = (o * do.float()).sum()
    dq, dk, dv, dg = torch.autograd.grad(loss, [q_, k_, v_, g_])
    return dq, dk, dv, dg


class GLAChunkBwdFixture(FixtureBase):
    PARAMS = [
        (
            "batch, seq_len, heads, dim_k, dim_v, chunk_size, dtype, tune",
            [
                pytest.param(2, 64, 2, 64, 64, 64, torch.float32, False, marks=pytest.mark.smoke),
                pytest.param(2, 64, 2, 64, 64, 64, torch.float16, False, marks=pytest.mark.smoke),
                pytest.param(2, 64, 2, 64, 64, 64, torch.bfloat16, False, marks=pytest.mark.smoke),
                pytest.param(1, 128, 4, 64, 64, 64, torch.float32, False, marks=pytest.mark.full),
                pytest.param(1, 128, 4, 64, 64, 64, torch.float16, False, marks=pytest.mark.full),
                pytest.param(1, 128, 4, 64, 64, 64, torch.bfloat16, False, marks=pytest.mark.full),
                pytest.param(1, 256, 4, 64, 192, 32, torch.float32, False, marks=pytest.mark.full),
                pytest.param(1, 256, 4, 128, 128, 32, torch.float16, False, marks=pytest.mark.full),
                pytest.param(
                    1, 256, 4, 128, 128, 32, torch.bfloat16, False, marks=pytest.mark.full
                ),
                pytest.param(1, 256, 2, 64, 64, 128, torch.bfloat16, False, marks=pytest.mark.full),
            ],
        ),
    ]


@GLAChunkBwdFixture
def test_gla_bwd(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    dtype: torch.dtype,
    tune: bool,
) -> None:
    torch.manual_seed(42)
    B, T, H, K, V, BC = batch, seq_len, heads, dim_k, dim_v, chunk_size

    # GLA layout: BTHD — [B, T, H, K/V]
    q = torch.randn(B, T, H, K, device=run_device(), dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=run_device(), dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=run_device(), dtype=dtype) * 0.1
    g = -torch.rand(B, T, H, K, device=run_device(), dtype=dtype)
    do = torch.randn(B, T, H, V, device=run_device(), dtype=dtype) * 0.1

    scale = K**-0.5

    # --- Torch reference via autograd ---
    ref_dq, ref_dk, ref_dv, ref_dg = gla_autograd_bwd_torch(do, q, k, v, g, BC, scale=scale)
    ref_grads = {"dq": ref_dq, "dk": ref_dk, "dv": ref_dv, "dg": ref_dg}

    # --- FLA reference via autograd (if available; its Triton kernels need CUDA) ---
    fla = chunk_gla is not None and run_device_is_cuda()
    if fla:
        fla_dq, fla_dk, fla_dv, fla_dg = _fla_autograd_bwd(do, q, k, v, g, scale=scale)
        fla_grads = {"dq": fla_dq, "dk": fla_dk, "dv": fla_dv, "dg": fla_dg}

        compare_outputs(
            tuple(fla_grads.values()),
            tuple(ref_grads.values()),
            chunkwise_verification(dtype, backward=True),
        )

    # --- TileOPs backward, fed the reference's chunk states ---
    _, h = gla_fwd_chunked_torch(q, k, v, g, BC, scale=scale, with_chunk_states=True)

    dht = torch.zeros(B, H, K, V, device=run_device(), dtype=torch.float32)
    bwd_op = GLAChunkBwdOp(chunk_size=BC, scale=scale)
    if tune:
        bwd_op.request_tune()
    op_dq, op_dk, op_dv, op_dg = bwd_op(q, k, v, g, h, do, dht)
    op_grads = {"dq": op_dq, "dk": op_dk, "dv": op_dv, "dg": op_dg}

    compare_outputs(
        tuple(op_grads.values()),
        tuple(ref_grads.values()),
        chunkwise_verification(dtype, backward=True),
    )

    if fla:
        compare_outputs(
            tuple(op_grads.values()),
            tuple(fla_grads.values()),
            chunkwise_verification(dtype, backward=True),
        )


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_bwd_stays_exact_when_a_chunk_decays_past_the_split_factors() -> None:
    """A gate of ten per token decays a chunk past what exp(g) and exp(-g) can carry as factors.

    Such a chunk forms A, dq and dk pair by pair; the factored products would overflow one
    factor and flush the other.
    """
    torch.manual_seed(2237)
    B, T, H, K, V, BC = 1, 128, 2, 64, 64, 64
    device = run_device()
    q, k = (torch.randn(B, T, H, K, device=device, dtype=torch.float16) * 0.1 for _ in range(2))
    v, do = (torch.randn(B, T, H, V, device=device, dtype=torch.float16) * 0.1 for _ in range(2))
    g = -torch.rand(B, T, H, K, device=device, dtype=torch.float16) * 10.0
    initial_state = torch.randn(B, H, K, V, device=device) * 0.1
    dht = torch.randn(B, H, K, V, device=device) * 0.1
    h, ref_grads = gla_recurrent_bwd_torch(
        do, q, k, v, g, BC, K**-0.5, initial_state=initial_state, dht=dht
    )
    grads = GLAChunkBwdOp(chunk_size=BC, scale=K**-0.5)(q, k, v, g, h, do, dht)
    compare_outputs(grads, ref_grads, chunkwise_verification(torch.float16, backward=True))


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gla_refuses_extents_its_gemms_do_not_tile() -> None:
    """dim_v=72 splits into 18-column state tiles, which no 8-column MMA tile covers."""
    B, T, H, K, V = 1, 64, 2, 64, 72
    q, k, g = (torch.randn(B, T, H, K, device=run_device(), dtype=torch.float16) for _ in range(3))
    v, do = (torch.randn(B, T, H, V, device=run_device(), dtype=torch.float16) for _ in range(2))
    with pytest.raises(ValueError, match="dim_v=72"):
        GLAChunkFwdOp(chunk_size=64)(q, k, v, g)
    h = torch.zeros(B, 2, H, K, V, device=run_device())
    dht = torch.zeros(B, H, K, V, device=run_device())
    with pytest.raises(ValueError, match="dim_v=72"):
        GLAChunkBwdOp(chunk_size=64)(q, k, v, g, h, do, dht)


@pytest.mark.sm89
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_bwd_refuses_what_99_kb_cannot_hold() -> None:
    """SM89 gives a block 99 KB of opt-in shared memory, too little for the float32 backward
    at head dims 128 / 128, so the op refuses it before anything is built."""
    B, T, H, K, V = 1, 128, 2, 128, 128
    device = run_device()
    q, k = (torch.randn(B, T, H, K, device=device) for _ in range(2))
    g = -torch.rand(B, T, H, K, device=device)
    v, do = (torch.randn(B, T, H, V, device=device) for _ in range(2))
    h = torch.zeros(B, T // 64 + 1, H, K, V, device=device)
    dht = torch.zeros(B, H, K, V, device=device)
    op = GLAChunkBwdOp(chunk_size=64)
    with pytest.raises(ValueError, match="bytes of shared memory per block"):
        op(q, k, v, g, h, do, dht)
    for interface in GLAChunkBwdOp.interfaces:
        assert not op.built_entries(interface)


def _skip_unless_kernel_serves(kernel_cls: type, test: GLAFwdWorkload) -> None:
    """Skip when *kernel_cls* declares that it does not serve *test*'s call on the run device."""
    call = GLACall(
        batch=test.batch,
        seq_len=test.seq_len,
        heads=test.heads,
        dim_k=test.dim_k,
        dim_v=test.dim_v,
        dtype=test.dtype,
        device=torch.device(run_device()),
    )
    reason = kernel_cls.unavailable(call) or kernel_cls.refusal(call)
    if reason is not None:
        pytest.skip(f"{kernel_cls.__name__}: {reason}")


# The public GLA inference contract and its in-tree dense-prefill path.
class GLAFwdTest(GLAFwdWorkload, TestBase):
    pass


@pytest.fixture
def isolated_registry():
    state = registry.snapshot()
    registry.DETECTORS.clear()
    registry.BUILDERS.clear()
    registry.LOAD_FAILURES.clear()
    registry.default_target = None
    registry._loaded = True
    yield
    registry.restore(state)


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_registry")
def test_gla_fwd_reaches_external_target_with_optional_inputs() -> None:
    calls = []

    def build_kernel(*specs, **params):
        calls.append((specs, params))

        def kernel(q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu):
            del k, g, initial_state, cu_seqlens_cpu
            state_batch = q.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
            return (
                torch.empty_like(v),
                torch.empty(state_batch, q.shape[2], q.shape[3], v.shape[3], dtype=torch.float32),
            )

        return kernel

    registry.register_kernel_builder("GLAFwdOp", "gla_test", build_kernel)
    q = torch.randn(1, 7, 2, 8, dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn(1, 7, 2, 6, dtype=torch.float16)
    g = -torch.rand_like(q)
    state = torch.zeros(2, 2, 8, 6, dtype=torch.float32)
    cu = torch.tensor([0, 3, 7], dtype=torch.int64)
    op = GLAFwdOp(scale=0.125, target="gla_test")

    o, final_state = op(q, k, v, g, state, cu, cu.clone())
    assert o.shape == v.shape
    assert final_state.shape == state.shape

    decode_q = torch.randn(1, 1, 2, 8, dtype=torch.float16)
    decode_v = torch.randn(1, 1, 2, 6, dtype=torch.float16)
    decode_state = torch.zeros(1, 2, 8, 6, dtype=torch.float32)
    decode_o, decode_final = op(decode_q, decode_q, decode_v, decode_q, decode_state)
    assert decode_o.shape == decode_v.shape
    assert decode_final.shape == decode_state.shape
    assert calls == [
        (
            tuple(TensorSpec.of(tensor) for tensor in (q, k, v, g, state, cu, cu)),
            {"scale": 0.125},
        ),
        (
            tuple(
                None if tensor is None else TensorSpec.of(tensor)
                for tensor in (decode_q, decode_q, decode_v, decode_q, decode_state, None, None)
            ),
            {"scale": 0.125},
        ),
    ]


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_registry")
@pytest.mark.parametrize("seeded", [False, True])
def test_gla_fwd_roofline_counts_packed_states(seeded: bool) -> None:
    def build_kernel(*specs, **params):
        def kernel(q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu):
            state_batch = q.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
            return torch.empty_like(v), torch.empty(
                state_batch, q.shape[2], q.shape[3], v.shape[3], dtype=torch.float32
            )

        return kernel

    registry.register_kernel_builder("GLAFwdOp", "gla_test", build_kernel)
    op = GLAFwdOp(target="gla_test")
    q, k, g = (torch.empty(1, 7, 2, 8, dtype=torch.float16) for _ in range(3))
    v = torch.empty(1, 7, 2, 6, dtype=torch.float16)
    packed_state = torch.empty(2, 2, 8, 6, dtype=torch.float32) if seeded else None
    cu = torch.tensor([0, 3, 7], dtype=torch.int64)

    # Reuse the Op for dense input too: packed sequence metadata must not leak.
    for state, lengths, expected_bytes in (
        (packed_state, cu, 2568 if seeded else 1800),
        (packed_state[:1] if seeded else None, None, 1776 if seeded else 1392),
    ):
        op(q, k, v, g, state, lengths)
        assert op.eval_roofline() == (7 * 2 * (5 * 8 * 6 + 8 + 6), expected_bytes)


@pytest.mark.smoke
@pytest.mark.cuda_only
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("seq_len, dim", [(128, 64), (128, 128), (1024, 64)])
def test_gla_dense_prefill_matches_fla(dtype: torch.dtype, seq_len: int, dim: int) -> None:
    torch.manual_seed(2160)
    test = GLAFwdTest(2, seq_len, 4, dim, dim, dtype, has_initial_state=True)
    _skip_unless_kernel_serves(GLADensePrefillSubchunkKernel, test)
    inputs = test.gen_inputs()
    op = GLAFwdOp()
    test.check(op, *inputs)
    test.check(op, *inputs[:4])
    inputs[3].mul_(3.0)
    test.check(op, *inputs)


@pytest.mark.smoke
@pytest.mark.cuda_only
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype,dim", [(torch.bfloat16, 64), (torch.float16, 128)])
@pytest.mark.parametrize("scale", [None, 0.3])
def test_gla_packed_varlen_matches_fla(dtype: torch.dtype, dim: int, scale: float | None) -> None:
    """Sequence lengths from one token up, with the state and the host offsets each absent.

    Two heads is the fewest at which a per-sequence state walk oversubscribes the device at
    width 128 and not at width 64, so the float16 case runs the partitioned walk and the
    bfloat16 case the per-sequence one. The longest row spans several partitions, so the
    state a chunk is read with is one the scan composed.
    """
    if chunk_gla is None:
        pytest.skip("FLA not installed")
    torch.manual_seed(2237)
    lengths = [1, 7, 63, 64, 100, 600]
    total, heads = sum(lengths), 2
    q, k = (torch.randn(1, total, heads, dim, device="cuda", dtype=dtype) * 0.1 for _ in range(2))
    v = torch.randn(1, total, heads, dim, device="cuda", dtype=dtype) * 0.1
    g = -torch.rand(1, total, heads, dim, device="cuda", dtype=dtype)
    cu_seqlens = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int64, device="cuda")
    seeded = torch.randn(len(lengths), heads, dim, dim, device="cuda", dtype=torch.float32) * 0.1
    op = GLAFwdOp(scale)
    for state, host in ((seeded, cu_seqlens.cpu()), (None, None)):
        o, final_state = op(q, k, v, g, state, cu_seqlens, host)
        ref_o, ref_state = chunk_gla(
            q,
            k,
            v,
            g,
            scale=dim**-0.5 if scale is None else scale,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
        )
        compare_outputs((o, final_state), (ref_o, ref_state), inference_verification(dtype))


@pytest.mark.sm89
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_packed_varlen_refuses_offsets_99_kb_cannot_hold() -> None:
    """SM89 gives a block 99 KB of opt-in shared memory, and the prefill programs hold every
    sequence's offset, so 16384 sequences at head dim 128 are refused before anything is built."""
    sequences, heads, dim = 16384, 2, 128
    device = run_device()
    q, k, v = (
        torch.randn(1, 2 * sequences, heads, dim, device=device, dtype=torch.float16)
        for _ in range(3)
    )
    g = -torch.rand(1, 2 * sequences, heads, dim, device=device, dtype=torch.float16)
    cu_seqlens = torch.arange(0, 2 * sequences + 1, 2, dtype=torch.int64, device=device)
    op = GLAFwdOp()
    with pytest.raises(ValueError, match="shared memory per block for 16384 sequences"):
        op(q, k, v, g, None, cu_seqlens)
    for interface in GLAFwdOp.interfaces:
        assert not op.built_entries(interface)


@pytest.mark.smoke
@pytest.mark.cuda_only
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_gla_prefill_stays_finite_when_the_gate_outruns_a_split_exponent(
    dtype: torch.dtype,
) -> None:
    """A chunk's causal product is two factors whose exponents cancel.

    The signature bounds the gate nowhere, so a gate of ten per token drives one factor past
    the largest bfloat16 and the other below the smallest, and their product would be a NaN
    the cancelled exponent never has.
    """
    if chunk_gla is None:
        pytest.skip("FLA not installed")
    torch.manual_seed(2237)
    lengths = [100, 156]
    total, heads, dim = sum(lengths), 2, 64
    q, k = (torch.randn(1, total, heads, dim, device="cuda", dtype=dtype) * 0.1 for _ in range(2))
    v = torch.randn(1, total, heads, dim, device="cuda", dtype=dtype) * 0.1
    g = -torch.rand(1, total, heads, dim, device="cuda", dtype=dtype) * 10.0
    cu_seqlens = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int64, device="cuda")
    o, final_state = GLAFwdOp()(q, k, v, g, None, cu_seqlens, None)
    ref_o, ref_state = chunk_gla(
        q, k, v, g, scale=dim**-0.5, output_final_state=True, cu_seqlens=cu_seqlens
    )
    assert torch.isfinite(o).all()
    compare_outputs((o, final_state), (ref_o, ref_state), inference_verification(dtype))


@pytest.mark.smoke
@pytest.mark.cuda_only
@pytest.mark.in_tree_kernels
def test_gla_prefill_rows_shorter_than_a_whole_chunk_match_fla() -> None:
    """An equal-length call whose rows are not a multiple of 64 runs the packed kernel."""
    torch.manual_seed(2237)
    test = GLAFwdTest(2, 100, 4, 64, 64, torch.bfloat16, has_initial_state=True)
    op = GLAFwdOp()
    test.check(op, *test.gen_inputs())


@pytest.mark.smoke
@pytest.mark.cuda_only
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype,has_initial_state,gate_scale",
    [(torch.bfloat16, True, 1.0), (torch.float16, False, 3.0)],
)
def test_gla_long_prefill_uses_partitioned_kernel(
    dtype: torch.dtype, has_initial_state: bool, gate_scale: float
) -> None:
    torch.manual_seed(2160)
    test = GLAFwdTest(2, 16384, 4, 64, 64, dtype, has_initial_state)
    _skip_unless_kernel_serves(GLADensePrefillPartitionedKernel, test)
    inputs = test.gen_inputs()
    inputs[3].mul_(gate_scale)
    op = GLAFwdOp()
    test.check(
        op,
        *inputs,
    )


@pytest.mark.smoke
@pytest.mark.cuda_only
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype,dim,has_initial_state,scale",
    [
        (torch.float16, 128, True, None),
        (torch.bfloat16, 64, False, None),
        (torch.bfloat16, 64, True, 0.3),
    ],
)
def test_gla_dense_decode_matches_fla(
    dtype: torch.dtype, dim: int, has_initial_state: bool, scale: float | None
) -> None:
    torch.manual_seed(2174)
    test = GLAFwdTest(2, 1, 4, dim, dim, dtype, has_initial_state, scale)
    _skip_unless_kernel_serves(GLADenseDecodeFwdKernel, test)
    inputs = test.gen_inputs()
    op = GLAFwdOp(scale)
    # The workload checks FP32 state at 3e-7 and permits one output rounding unit.
    test.check(op, *inputs)


@pytest.mark.smoke
@pytest.mark.cuda_only
@pytest.mark.in_tree_kernels
def test_gla_dense_decode_steps_match_one_recurrence() -> None:
    """Feeding each step's final_state back matches one recurrence over all the steps."""
    torch.manual_seed(2174)
    steps = 8
    test = GLAFwdTest(2, steps, 4, 64, 64, torch.bfloat16, has_initial_state=True)
    _skip_unless_kernel_serves(GLADenseDecodeFwdKernel, GLAFwdTest(2, 1, 4, 64, 64, torch.bfloat16))
    q, k, v, g, state = test.gen_inputs()
    ref_o, ref_state = test.ref_program(q, k, v, g, state)
    op = GLAFwdOp()
    outputs = []
    for t in range(steps):
        o, state = op(*(x[:, t : t + 1] for x in (q, k, v, g)), state)
        outputs.append(o)
    compare_outputs((torch.cat(outputs, dim=1), state), (ref_o, ref_state), test.verification(q))


class GLADecodeTest(GLADecodeWorkload, TestBase):
    pass


class GLADecodeFixture(FixtureBase):
    PARAMS = [
        (
            "batch, heads, dim_k, dim_v, dtype, tune",
            [
                pytest.param(1, 4, 64, 64, torch.float32, False, marks=pytest.mark.smoke),
                pytest.param(1, 4, 64, 64, torch.float16, False, marks=pytest.mark.smoke),
                pytest.param(1, 4, 64, 64, torch.bfloat16, False, marks=pytest.mark.smoke),
                # Native-SIMD flat branch (B*H <= 56) at the manifest width.
                pytest.param(1, 8, 128, 128, torch.bfloat16, False, marks=pytest.mark.smoke),
                pytest.param(2, 8, 64, 64, torch.float32, False, marks=pytest.mark.full),
                pytest.param(2, 4, 128, 128, torch.float32, False, marks=pytest.mark.full),
                pytest.param(2, 8, 64, 64, torch.float16, False, marks=pytest.mark.full),
                pytest.param(2, 8, 64, 64, torch.bfloat16, False, marks=pytest.mark.full),
                # A key dim the default key tile covers in one tile, whose state load hung
                # on SM90 when lowered to a TMA bulk copy.
                pytest.param(1, 4, 16, 64, torch.float32, False, marks=pytest.mark.full),
                pytest.param(1, 4, 16, 64, torch.float16, False, marks=pytest.mark.full),
                # Native-SIMD three-slot ring branch (B*H > 56), fp16.
                pytest.param(1, 64, 128, 128, torch.float16, False, marks=pytest.mark.full),
            ],
        ),
    ]


class GLADecodeSliceFixture(FixtureBase):
    PARAMS = [
        (
            "batch, heads, dim_k, dim_v, dtype",
            [
                # Too many states for one wave: a block owns a whole state.
                pytest.param(2, 72, 64, 64, torch.bfloat16, marks=pytest.mark.smoke),
                # Widths that do not split into power-of-two vector groups.
                pytest.param(1, 4, 17, 7, torch.float16, marks=pytest.mark.smoke),
            ],
        ),
    ]


_DECODE_INPUTS = ("q", "k", "v", "gk", "state")


def _assert_inputs_unchanged(op_name: str, inputs: tuple, frozen: tuple) -> None:
    """A decode kernel must treat every input as read-only unless it is *also* the out."""
    for name, now, old in zip(_DECODE_INPUTS[: len(inputs)], inputs, frozen, strict=True):
        assert torch.equal(now, old), f"{op_name} modified its input {name!r}"


def _check_decode(test, op) -> None:
    """``test.check`` plus the input-immutability guard every decode call needs."""
    inputs = test.gen_inputs()
    frozen = tuple(t.clone() for t in inputs)
    test.check(op, *inputs)
    _assert_inputs_unchanged(type(op).__name__, inputs, frozen)


@GLADecodeFixture
def test_gla_decode(
    batch: int, heads: int, dim_k: int, dim_v: int, dtype: torch.dtype, tune: bool
) -> None:
    torch.manual_seed(42)
    test = GLADecodeTest(batch, heads, dim_k, dim_v, dtype)
    op = GLARecurrentFwdOp()
    if tune:
        op.request_tune()
    _check_decode(test, op)


@GLADecodeSliceFixture
def test_gla_decode_value_slice(
    batch: int, heads: int, dim_k: int, dim_v: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(42)
    test = GLADecodeTest(batch, heads, dim_k, dim_v, dtype)
    _check_decode(test, GLARecurrentFwdOp())


@GLADecodeFixture
def test_gla_decode_multi_step(
    batch: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    dtype: torch.dtype,
    tune: bool,
) -> None:
    """Test multiple sequential decode steps to verify state propagation."""
    torch.manual_seed(42)
    num_steps = 8
    B, H, DK, DV = batch, heads, dim_k, dim_v

    op = GLARecurrentFwdOp()
    if tune:
        op.request_tune()

    state_op = torch.zeros(B, H, DK, DV, device=run_device(), dtype=dtype)
    state_ref = torch.zeros(B, H, DK, DV, device=run_device(), dtype=dtype)

    for _ in range(num_steps):
        q = torch.randn(B, H, DK, device=run_device(), dtype=dtype) * 0.1
        k = torch.randn(B, H, DK, device=run_device(), dtype=dtype) * 0.1
        v = torch.randn(B, H, DV, device=run_device(), dtype=dtype) * 0.1
        gk = -torch.rand(B, H, DK, device=run_device(), dtype=dtype)

        prev_state = state_op
        frozen = tuple(t.clone() for t in (q, k, v, gk, prev_state))

        o_ref, state_ref = gla_decode_torch(q, k, v, gk, state_ref)
        o_ref = o_ref.to(dtype)
        state_ref = state_ref.to(dtype)

        with torch.no_grad():
            o_op, state_op = op(q, k, v, gk, prev_state)
        _assert_inputs_unchanged("GLARecurrentFwdOp", (q, k, v, gk, prev_state), frozen)

        compare_outputs(o_op, o_ref, decode_verification(dtype))
        compare_outputs(state_op, state_ref, decode_verification(dtype))


@pytest.mark.cuda_only
@GLADecodeFixture
def test_gla_decode_vs_fla(
    batch: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    dtype: torch.dtype,
    tune: bool,
) -> None:
    """Compare TileOPs GLA decode against FLA fused_recurrent_gla with T=1."""
    if fused_recurrent_gla is None:
        pytest.skip("FLA not installed")

    torch.manual_seed(42)
    B, H, DK, DV = batch, heads, dim_k, dim_v
    scale = DK**-0.5

    q = torch.randn(B, H, DK, device=run_device(), dtype=dtype) * 0.1
    k = torch.randn(B, H, DK, device=run_device(), dtype=dtype) * 0.1
    v = torch.randn(B, H, DV, device=run_device(), dtype=dtype) * 0.1
    gk = -torch.rand(B, H, DK, device=run_device(), dtype=dtype)
    state = torch.randn(B, H, DK, DV, device=run_device(), dtype=dtype) * 0.1

    op = GLARecurrentFwdOp(scale=scale)
    if tune:
        op.request_tune()
    with torch.no_grad():
        o_tile, s_tile = op(q, k, v, gk, state)

    # FLA: needs BTHD layout with T=1
    # q [B,H,DK] -> [B,1,H,DK]
    q_fla = q.unsqueeze(1)
    k_fla = k.unsqueeze(1)
    v_fla = v.unsqueeze(1)
    gk_fla = gk.unsqueeze(1)

    o_fla, s_fla = fused_recurrent_gla(
        q_fla,
        k_fla,
        v_fla,
        gk=gk_fla,
        scale=scale,
        initial_state=state.contiguous(),
        output_final_state=True,
    )
    o_fla = o_fla.squeeze(1).to(dtype)

    compare_outputs((o_tile, s_tile), (o_fla, s_fla.to(dtype)), decode_verification(dtype))


class GLADecodeMultiStepFixture(FixtureBase):
    PARAMS = [
        (
            "seq_len, batch, heads, dtype",
            [
                pytest.param(2, 1, 8, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param(3, 1, 8, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param(4, 1, 8, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param(5, 1, 8, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param(5, 1, 8, torch.float16, marks=pytest.mark.smoke),
                pytest.param(6, 1, 8, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param(7, 1, 8, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param(8, 1, 8, torch.bfloat16, marks=pytest.mark.smoke),
                # Multi-step ring branch (B*H > 56) and fp16.
                pytest.param(4, 8, 32, torch.bfloat16, marks=pytest.mark.full),
                pytest.param(5, 8, 64, torch.float16, marks=pytest.mark.full),
            ],
        ),
    ]


@GLADecodeMultiStepFixture
def test_gla_decode_multistep(
    seq_len: int, batch: int, heads: int, dtype: torch.dtype
) -> None:
    """One call advances S tokens, allocates nothing when given buffers, and never
    touches its inputs."""
    torch.manual_seed(42)
    B, S, H, DK, DV = batch, seq_len, heads, 128, 128
    q = torch.randn(B, S, H, DK, device=run_device(), dtype=dtype) * 0.1
    k = torch.randn(B, S, H, DK, device=run_device(), dtype=dtype) * 0.1
    v = torch.randn(B, S, H, DV, device=run_device(), dtype=dtype) * 0.1
    gk = -torch.rand(B, S, H, DK, device=run_device(), dtype=dtype)
    state = torch.randn(B, H, DK, DV, device=run_device(), dtype=dtype) * 0.1
    inputs = (q, k, v, gk, state)
    frozen = tuple(t.clone() for t in inputs)

    op = GLARecurrentMultiStepFwdOp()
    o, new_state = op(*inputs)
    torch.npu.synchronize()
    _assert_inputs_unchanged("GLARecurrentMultiStepFwdOp", inputs, frozen)

    ref_o, ref_s = gla_decode_multistep_torch(q, k, v, gk, state, -1.0)
    assert o.shape == (B, S, H, DV)
    compare_outputs(
        (o, new_state), (ref_o.to(dtype), ref_s.to(dtype)), decode_verification(dtype)
    )

    out = torch.empty_like(o)
    new_state2 = state.clone()
    ro_frozen = (q.clone(), k.clone(), v.clone(), gk.clone())
    got_o, got_s = op.forward_into(
        *inputs, out=out, new_state=new_state2
    )
    torch.npu.synchronize()
    _assert_inputs_unchanged(
        "GLARecurrentMultiStepFwdOp.forward_into", (q, k, v, gk), ro_frozen
    )
    assert got_o is out and got_s is new_state2
    assert torch.equal(got_o, o)
    assert torch.equal(got_s, new_state)

    # A step count past the vector body names the chunked path instead of stacking.
    if seq_len == 8:
        bigger = GLARecurrentMultiStepFwdOp()
        long_q = torch.randn(B, 9, H, DK, device=run_device(), dtype=dtype)
        with pytest.raises(ValueError, match="T <= 8"):
            bigger(long_q, long_q, torch.randn(B, 9, H, DV, device=run_device(), dtype=dtype),
                   long_q, state)


# ---------------------------------------------------------------------------
# Guards for the silent-corruption class found while tuning the decode kernels.
# ---------------------------------------------------------------------------


@pytest.mark.smoke
def test_ascend_kernels_avoid_notalloc_drop() -> None:
    """No Ascend kernel may load with the L2 ``notalloc_drop`` policy.

    On this CANN/TileLang pair mode 6 zeroes the *source* on the first call of a
    fresh process, silently corrupting a recurrent state, so it is banned outright
    (see ``reports/GLA/2026-12-09-核内L2载入与端到端收口.md``).  The scan is
    AST-based: strings in comments and docstrings are allowed to mention it, only
    real literals are forbidden.
    """
    root = pathlib.Path(__file__).resolve().parents[2] / "src/tileops/kernels/ascend"
    offenders = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docs = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
                body = getattr(node, "body", [])
                if (body and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    docs.add(id(body[0].value))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and node.value == "notalloc_drop"
                    and id(node) not in docs):
                offenders.append(f"{path.name}:{node.lineno}")
            if isinstance(node, ast.keyword) and node.arg == "l2_cache_ctrl":
                value = node.value
                if isinstance(value, ast.Constant) and value.value == 6:
                    offenders.append(f"{path.name}:{value.lineno} (l2_cache_ctrl=6)")
    assert not offenders, (
        "notalloc_drop (L2 mode 6) corrupts the source tensor on the first call; "
        f"use notalloc_clean instead. Offenders: {offenders}"
    )


@pytest.mark.smoke
def test_gla_decode_first_call_is_clean_in_subprocess() -> None:
    """The first decode call of a fresh process must not touch its inputs.

    The mode-6 bug only reproduced on the first call through the op path in a new
    process, so this runs in its own interpreter instead of the test session.
    """
    device = run_device()
    device_type = device if isinstance(device, str) else getattr(device, "type", "")
    if device_type != "npu":
        pytest.skip("requires an NPU device")
    script = textwrap.dedent(
        """
        import torch
        import torch_npu  # noqa: F401
        from tileops.ops import GLARecurrentFwdOp

        torch.npu.set_device(0)
        dev = torch.device("npu:0")
        g = torch.Generator(device="cpu").manual_seed(20261209)
        q = (0.1 * torch.randn(1, 8, 128, generator=g)).to(torch.bfloat16).to(dev)
        k = (0.1 * torch.randn(1, 8, 128, generator=g)).to(torch.bfloat16).to(dev)
        v = (0.1 * torch.randn(1, 8, 128, generator=g)).to(torch.bfloat16).to(dev)
        gk = (-torch.rand(1, 8, 128, generator=g)).to(torch.bfloat16).to(dev)
        state = (0.1 * torch.randn(1, 8, 128, 128, generator=g)).to(torch.bfloat16).to(dev)
        frozen = (q.clone(), k.clone(), v.clone(), gk.clone(), state.clone())

        # first call in this interpreter: the condition the mode-6 bug needed
        o, ns = GLARecurrentFwdOp()(q, k, v, gk, state)
        torch.npu.synchronize()
        assert not torch.isnan(o.float()).any(), "o has NaN on the first call"
        assert not torch.isnan(ns.float()).any(), "new_state has NaN on the first call"
        for name, now, old in zip(("q", "k", "v", "gk", "state"),
                                  (q, k, v, gk, state), frozen, strict=True):
            assert torch.equal(now, old), f"first call modified input {name}"
        print("FIRST_CALL_OK")
        """
    )
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", os.pathsep.join(sys.path))
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=900, env=env,
    )
    assert proc.returncode == 0, (
        "first decode call in a fresh process failed:\n"
        f"stdout={proc.stdout[-2000:]}\nstderr={proc.stderr[-4000:]}"
    )
    assert "FIRST_CALL_OK" in proc.stdout


@pytest.mark.smoke
@pytest.mark.parametrize("seq_len", [2, 4, 8])
def test_gla_decode_multistep_tracks_sequential(seq_len: int) -> None:
    """The fused T=k call must stay within a few token-dtype ulps of k single steps.

    That difference is the documented consequence of carrying the row state in
    fp32 across the k steps instead of narrowing it to the token dtype between
    them, so it is pinned here: a regression in either direction shows up as more
    than a handful of ulps.
    """
    torch.manual_seed(11)
    b, h, dk, dv, dtype = 1, 8, 128, 128, torch.bfloat16
    dev = run_device()
    q = torch.randn(b, seq_len, h, dk, device=dev, dtype=dtype) * 0.1
    k = torch.randn(b, seq_len, h, dk, device=dev, dtype=dtype) * 0.1
    v = torch.randn(b, seq_len, h, dv, device=dev, dtype=dtype) * 0.1
    gk = -torch.rand(b, seq_len, h, dk, device=dev, dtype=dtype)
    state = torch.randn(b, h, dk, dv, device=dev, dtype=dtype) * 0.1

    fused_o, fused_s = GLARecurrentMultiStepFwdOp()(q, k, v, gk, state)

    single = GLARecurrentFwdOp()
    s = state.clone()
    outs = []
    for t in range(seq_len):
        o, s = single(q[:, t].contiguous(), k[:, t].contiguous(),
                      v[:, t].contiguous(), gk[:, t].contiguous(), s)
        outs.append(o)
    seq_o = torch.stack(outs, dim=1)

    eps = 2.0**-8  # bfloat16 mantissa
    scale = max(float(seq_o.abs().max()), float(s.abs().max()), 1e-3)
    bound = 4 * eps * scale
    d_o = float((fused_o.float() - seq_o.float()).abs().max())
    d_s = float((fused_s.float() - s.float()).abs().max())
    assert d_o <= bound, f"T={seq_len} o differs from {seq_len} single steps by {d_o}"
    assert d_s <= bound, f"T={seq_len} state differs from {seq_len} single steps by {d_s}"


class GLADecodeGatedMultiStepFixture(FixtureBase):
    PARAMS = [
        (
            "seq_len, batch, heads, dtype",
            [
                pytest.param(4, 1, 8, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param(5, 1, 8, torch.float16, marks=pytest.mark.smoke),
                pytest.param(4, 8, 32, torch.bfloat16, marks=pytest.mark.full),
            ],
        ),
    ]


@GLADecodeGatedMultiStepFixture
def test_gla_decode_gated_multistep(
    seq_len: int, batch: int, heads: int, dtype: torch.dtype
) -> None:
    """The pre-gate body must match ``gk = -softplus(x)`` then the recurrence."""
    torch.manual_seed(43)
    B, S, H, DK, DV = batch, seq_len, heads, 128, 128
    q = torch.randn(B, S, H, DK, device=run_device(), dtype=dtype) * 0.1
    k = torch.randn(B, S, H, DK, device=run_device(), dtype=dtype) * 0.1
    v = torch.randn(B, S, H, DV, device=run_device(), dtype=dtype) * 0.1
    x = torch.randn(B, S, H, DK, device=run_device(), dtype=dtype) * 0.1
    state = torch.randn(B, H, DK, DV, device=run_device(), dtype=dtype) * 0.1
    inputs = (q, k, v, x, state)
    frozen = tuple(t.clone() for t in inputs)

    op = GLARecurrentGatedMultiStepFwdOp()
    o, new_state = op(*inputs)
    torch.npu.synchronize()
    _assert_inputs_unchanged("GLARecurrentGatedMultiStepFwdOp", inputs, frozen)

    ref_o, ref_s = gla_decode_gated_multistep_torch(q, k, v, x, state, -1.0)
    assert o.shape == (B, S, H, DV)
    compare_outputs(
        (o, new_state), (ref_o.to(dtype), ref_s.to(dtype)), decode_verification(dtype)
    )

    out = torch.empty_like(o)
    ns = state.clone()
    got_o, got_s = op.forward_into(*inputs, out=out, new_state=ns)
    torch.npu.synchronize()
    assert got_o is out and got_s is ns
    assert torch.equal(got_o, o) and torch.equal(got_s, new_state)

    # the fused body has no single-step form: one token is declined, either by
    # the manifest's S > 1 rule or by the call's pre-gate refusal
    if seq_len == 4:
        with pytest.raises(Exception, match="S > 1|T = 2..8"):
            op(q[:, :1].contiguous(), k[:, :1].contiguous(),
               v[:, :1].contiguous(), x[:, :1].contiguous(), state)
