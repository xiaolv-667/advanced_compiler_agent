import pytest
import torch

from tests.workload_test_base import TestBase
from tileops.mamba import CausalConv1dFwdOp, CausalConv1dUpdateFwdOp
from workloads.device import run_device
from workloads.mamba import (
    CausalConv1dFwdCall,
    CausalConv1dUpdateFwdCall,
    causal_conv1d_ref,
    causal_conv1d_update_ref,
    conv_state_result,
)
from workloads.numerics import compare_outputs
from workloads.workload_base import manifest_call


class CausalConv1dFwdTest(CausalConv1dFwdCall, TestBase):
    pass


class CausalConv1dUpdateFwdTest(CausalConv1dUpdateFwdCall, TestBase):
    pass


_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full
_BOTH = ["bias", "has_initial_state"]

# A warp walks 64 tokens (48 at W = 3) of 256 channels. One case per path through it.
_PREFILL = (
    pytest.param(
        [1024, 1024], 5376, 4, "bfloat16", _BOTH, "silu", marks=_SMOKE, id="one-sequence-a-chunk"
    ),
    pytest.param(
        [100, 900], 8192, 4, "float16", _BOTH, "silu", marks=_SMOKE, id="start-mid-chunk-fp16"
    ),
    pytest.param(
        [64, 64, 128], 512, 4, "bfloat16", _BOTH, "silu", marks=_SMOKE, id="start-on-chunk"
    ),
    pytest.param(
        [62, 70], 256, 4, "bfloat16", _BOTH, "silu", marks=_SMOKE, id="head-past-chunk-end"
    ),
    pytest.param(
        [1, 2, 0, 3, 5, 17, 0, 64, 33, 1, 0],
        264,
        4,
        "bfloat16",
        _BOTH,
        "silu",
        marks=_SMOKE,
        id="short-and-empty",
    ),
    pytest.param(
        [300, 200],
        1024,
        4,
        "float16",
        ["has_initial_state"],
        None,
        marks=_SMOKE,
        id="no-bias-no-act",
    ),
    pytest.param([129, 70], 768, 4, "bfloat16", ["bias"], "silu", marks=_SMOKE, id="no-state"),
    # Regression: an empty sequence without a state got zeros written over its state.
    pytest.param(
        [0, 4, 0, 70], 256, 4, "bfloat16", ["bias"], "silu", marks=_SMOKE, id="empty-keeps-state"
    ),
    pytest.param(
        [0, 0, 7, 70, 0],
        136,
        3,
        "float16",
        ["has_initial_state"],
        "silu",
        marks=_FULL,
        id="width-3",
    ),
    pytest.param([5, 3, 2, 0, 90], 40, 2, "bfloat16", ["bias"], None, marks=_FULL, id="width-2"),
    pytest.param([37, 91, 1, 2], 100, 4, "float16", _BOTH, "silu", marks=_FULL, id="vec-4"),
    pytest.param([9, 70], 6, 4, "float16", _BOTH, "silu", marks=_FULL, id="vec-2-async-4-bytes"),
    pytest.param(
        [13, 60], 7, 4, "bfloat16", ["has_initial_state"], "silu", marks=_FULL, id="vec-1-no-async"
    ),
    pytest.param([1] * 300, 256, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="tokens-a-sequence"),
    pytest.param(
        [2500, 1000, 500, 96],
        8192,
        4,
        "float16",
        ["has_initial_state"],
        "silu",
        marks=_FULL,
        id="ragged",
    ),
    # TP tail-channel routing: D % 256 != 0, D >= 256, D % 16 == 0 -> _prefill_simd_tail.
    pytest.param(
        [4096] * 8, 2688, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="tp2-tail128-bf16"
    ),
    pytest.param(
        [1024] * 4, 2688, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="tp2-4k-init"
    ),
    pytest.param(
        [32] * 128, 2688, 4, "bfloat16", ["has_initial_state"], "silu", marks=_FULL,
        id="tp2-4k-hb128",
    ),
    pytest.param(
        [4096] * 8, 1344, 4, "float16", _BOTH, "silu", marks=_FULL, id="tp4-tail64-fp16"
    ),
    pytest.param(
        [1024] * 4, 1344, 4, "float16", _BOTH, "silu", marks=_FULL, id="tp4-4k-init"
    ),
    pytest.param(
        [64] * 64, 1344, 4, "float16", ["bias", "has_initial_state"], "silu", marks=_FULL,
        id="tp4-4k-hb64",
    ),
    pytest.param(
        [1024] * 4, 672, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="tp8-4k-single"
    ),
    pytest.param(
        [4096] * 8,
        672,
        4,
        "bfloat16",
        ["has_initial_state"],
        "silu",
        marks=_FULL,
        id="tp8-tail160-nobias",
    ),
    pytest.param(
        [2500, 1000, 500, 96],
        2688,
        4,
        "float16",
        ["has_initial_state"],
        "silu",
        marks=_FULL,
        id="tp2-ragged",
    ),
    pytest.param(
        [100, 900], 672, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="tp8-short"
    ),
    pytest.param(
        [100, 900], 1344, 4, "bfloat16", _BOTH, None, marks=_FULL, id="tp4-noact"
    ),
    # Long 256-aligned prefill takes the two-tile static double buffer
    # (_prefill_simd_double).  Coverage for the F2 routing in the production kernel.
    pytest.param(
        [4096] * 8, 5376, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="long-32k-simd"
    ),
    pytest.param(
        [8192] * 4,
        8192,
        4,
        "float16",
        ["has_initial_state"],
        "silu",
        marks=_FULL,
        id="long-32k-qwen",
    ),
    # High-B serving: many short sequences, D % 256 == 0.
    pytest.param(
        [64] * 64, 5376, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="serving-b64-x64"
    ),
    pytest.param(
        [32] * 128, 5376, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="serving-b128-x32"
    ),
    pytest.param(
        [0, 1, 2, 4] + [64] * 60,
        5376,
        4,
        "bfloat16",
        _BOTH,
        "silu",
        marks=_FULL,
        id="serving-b64-ragged-short",
    ),
    # CV Cube route: D % 256 == 0, W == 4, Tt >= 4096 and Tt % 256 == 0.
    pytest.param(
        [0, 1, 2, 3, 256, 8192, 250, 0],
        5376,
        4,
        "bfloat16",
        _BOTH,
        "silu",
        marks=_FULL,
        id="cv-packed-mixed-bf16",
    ),
    pytest.param(
        [0, 1, 2, 3, 256, 8192, 250, 0],
        8192,
        4,
        "float16",
        ["has_initial_state"],
        "silu",
        marks=_FULL,
        id="cv-packed-mixed-fp16",
    ),
    pytest.param(
        [0, 1, 2, 3, 256, 8192, 250, 0],
        5376,
        4,
        "bfloat16",
        ["bias"],
        None,
        marks=_FULL,
        id="cv-packed-mixed-nosilu",
    ),
    pytest.param(
        [8192],
        5376,
        4,
        "bfloat16",
        _BOTH,
        "silu",
        marks=_FULL,
        id="cv-min-8192",
    ),
    # 4k CV route: tile boundary / empty-sequence ragged packing coverage.
    pytest.param(
        [0, 1, 2, 3, 255, 256, 257, 1024, 2298],
        5376,
        4,
        "bfloat16",
        _BOTH,
        "silu",
        marks=_FULL,
        id="cv-4k-ragged-mixed-bf16",
    ),
    pytest.param(
        [0, 1, 2, 3, 255, 256, 257, 1024, 2298],
        8192,
        4,
        "float16",
        ["has_initial_state"],
        "silu",
        marks=_FULL,
        id="cv-4k-ragged-mixed-fp16",
    ),
    # initial=False CV route across token-tile boundaries / empty sequences.
    pytest.param(
        [0, 1, 2, 3, 255, 256, 257, 1024, 2298],
        5376,
        4,
        "bfloat16",
        ["bias"],
        "silu",
        marks=_FULL,
        id="cv-4k-ragged-mixed-noinit",
    ),
    pytest.param(
        [0, 1, 2, 3, 255, 256, 257, 7418],
        5376,
        4,
        "bfloat16",
        ["bias"],
        "silu",
        marks=_FULL,
        id="cv-8k-ragged-mixed-noinit",
    ),
)


@pytest.mark.parametrize("seq_lens, dim, width, dtype, some, activation", _PREFILL)
def test_causal_conv1d(seq_lens, dim, width, dtype, some, activation) -> None:
    call = manifest_call(
        "CausalConv1dFwdOp",
        {"T": dtype},
        D=dim,
        W=width,
        Tt=sum(seq_lens),
        seq_lens=seq_lens,
        activation=activation,
        some=some,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(op, *test.gen_inputs(), runs=lambda *args: conv_state_result(op, *args))


_DECODE = (
    pytest.param(64, 5376, 4, "bfloat16", ["bias"], "silu", marks=_SMOKE, id="bf16-bias"),
    pytest.param(3, 8192, 4, "float16", [], "silu", marks=_SMOKE, id="fp16"),
    pytest.param(5, 100, 3, "bfloat16", ["bias"], None, marks=_FULL, id="width-3-vec-4"),
    pytest.param(4, 6, 4, "bfloat16", [], "silu", marks=_FULL, id="vec-2"),
    pytest.param(2, 7, 2, "float16", ["bias"], "silu", marks=_FULL, id="width-2-vec-1"),
)


@pytest.mark.parametrize("batch, dim, width, dtype, some, activation", _DECODE)
def test_causal_conv1d_update(batch, dim, width, dtype, some, activation) -> None:
    call = manifest_call(
        "CausalConv1dUpdateFwdOp",
        {"T": dtype},
        B=batch,
        D=dim,
        W=width,
        activation=activation,
        some=some,
    )
    test = CausalConv1dUpdateFwdTest(call)
    op = CausalConv1dUpdateFwdOp(**call.arguments({}))
    test.check(op, *test.gen_inputs(), runs=lambda *args: conv_state_result(op, *args))


@pytest.mark.smoke
def test_causal_conv1d_update_unaligned_state() -> None:
    """A state whose storage starts off a 16-byte boundary is advanced in place all the same."""
    batch, dim, width = 4, 256, 4
    dev, dtype = run_device(), torch.bfloat16
    flat = torch.randn(batch * dim * (width - 1) + 1, device=dev, dtype=dtype)
    state = flat[1:].view(batch, dim, width - 1)
    x = torch.randn(batch, dim, device=dev, dtype=dtype)
    weight = torch.rand(dim, width, device=dev, dtype=dtype) - 0.5
    expected_state = state.clone()
    expected = causal_conv1d_update_ref(x, weight, expected_state)

    got = CausalConv1dUpdateFwdOp()(x, weight, state)

    workload = CausalConv1dUpdateFwdCall(
        manifest_call("CausalConv1dUpdateFwdOp", {"T": "bfloat16"}, B=batch, D=dim, W=width)
    )
    evidence = workload.verification(x, weight, state, None)
    compare_outputs((got, state), (expected, expected_state), evidence)


_FAST_PATH = (
    pytest.param(
        [1024] * 4, 5376, 4, "bfloat16", _BOTH, "silu", marks=_SMOKE, id="fast-4k"
    ),
    pytest.param(
        [100, 900], 1344, 4, "float16", [], None, marks=_SMOKE, id="fast-tp4-no-bias"
    ),
    pytest.param(
        [64] * 64, 5376, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="fast-hb64"
    ),
    pytest.param(
        [0, 1, 2, 4] + [64] * 60, 5376, 4, "bfloat16", ["bias"], "silu",
        marks=_FULL, id="fast-ragged-short",
    ),
)


@pytest.mark.parametrize("seq_lens, dim, width, dtype, some, activation", _FAST_PATH)
def test_causal_conv1d_repeated_call_fast_path(
    seq_lens, dim, width, dtype, some, activation
) -> None:
    """A repeated identical call takes the fast path and is bit-exact with the checked one."""
    call = manifest_call(
        "CausalConv1dFwdOp",
        {"T": dtype},
        D=dim,
        W=width,
        Tt=sum(seq_lens),
        seq_lens=seq_lens,
        activation=activation,
        some=some,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    x, weight, state, cu_seqlens, bias, flags = test.gen_inputs()

    checked_state = state.clone()
    checked = op(x, weight, checked_state, cu_seqlens, bias, flags)
    assert op._fast_call is not None

    used = []
    fast = op._fast_call
    op._fast_call = lambda *args, _fast=fast: (used.append(1), _fast(*args))[1]
    fast_state = state.clone()
    fast_out = op(x, weight, fast_state, cu_seqlens, bias, flags)
    assert used, "repeated identical call did not take the fast path"
    assert torch.equal(checked, fast_out)
    assert torch.equal(checked_state, fast_state)

    # A non-contiguous view and a disabled fast path both fall back and stay correct.
    used.clear()
    view_state = state.clone()
    view_out = op(x.t().contiguous().t(), weight, view_state, cu_seqlens, bias, flags)
    assert not used, "non-contiguous input did not fall back to the checked path"
    assert torch.equal(checked, view_out)
    assert torch.equal(checked_state, view_state)

    op.set_fast_path(False)
    used.clear()
    disabled_state = state.clone()
    disabled_out = op(x, weight, disabled_state, cu_seqlens, bias, flags)
    assert not used, "set_fast_path(False) did not disable the fast path"
    assert torch.equal(checked, disabled_out)
    assert torch.equal(checked_state, disabled_state)

    # The checked call recorded before the fast path keeps the roofline valid.
    op.set_fast_path(True)
    op(x, weight, state.clone(), cu_seqlens, bias, flags)
    assert op._fast_call is not None
    flops, nbytes = op.eval_roofline()
    op.set_fast_path(False)
    op(x, weight, state.clone(), cu_seqlens, bias, flags)
    assert (flops, nbytes) == op.eval_roofline()
    assert flops > 0 and nbytes > 0


_DECODE_FAST_PATH = (
    pytest.param(
        1, 5376, 4, "bfloat16", ["bias"], "silu", marks=_SMOKE, id="fast-decode-b1-bf16"
    ),
    pytest.param(
        3, 8192, 4, "float16", [], "silu", marks=_SMOKE, id="fast-decode-b3-fp16"
    ),
    pytest.param(
        64, 5376, 4, "bfloat16", ["bias"], "silu", marks=_FULL, id="fast-decode-b64"
    ),
    pytest.param(
        256, 5376, 4, "bfloat16", ["bias"], "silu", marks=_FULL, id="fast-decode-b256"
    ),
)


@pytest.mark.parametrize("batch, dim, width, dtype, some, activation", _DECODE_FAST_PATH)
def test_causal_conv1d_update_repeated_call_fast_path(
    batch, dim, width, dtype, some, activation
) -> None:
    """A repeated decode call takes the fast path and is bit-exact with the checked one."""
    call = manifest_call(
        "CausalConv1dUpdateFwdOp",
        {"T": dtype},
        B=batch,
        D=dim,
        W=width,
        activation=activation,
        some=some,
    )
    test = CausalConv1dUpdateFwdTest(call)
    op = CausalConv1dUpdateFwdOp(**call.arguments({}))
    x, weight, state, bias = test.gen_inputs()

    checked_state = state.clone()
    checked = op(x, weight, checked_state, bias)
    assert op._fast_call is not None

    used = []
    fast = op._fast_call
    op._fast_call = lambda *args, _fast=fast: (used.append(1), _fast(*args))[1]
    fast_state = state.clone()
    fast_out = op(x, weight, fast_state, bias)
    assert used, "repeated identical decode call did not take the fast path"
    assert torch.equal(checked, fast_out)
    assert torch.equal(checked_state, fast_state)

    used.clear()
    view_state = state.clone()
    view_x = torch.stack([x, x], dim=-1)[..., 0]
    view_out = op(view_x, weight, view_state, bias)
    assert not used, "non-contiguous decode input did not fall back"
    assert torch.equal(checked, view_out)
    assert torch.equal(checked_state, view_state)

    op.set_fast_path(False)
    used.clear()
    disabled_state = state.clone()
    disabled_out = op(x, weight, disabled_state, bias)
    assert not used, "set_fast_path(False) did not disable the decode fast path"
    assert torch.equal(checked, disabled_out)
    assert torch.equal(checked_state, disabled_state)



@pytest.mark.smoke
def test_causal_conv1d_cv_inplace_weight_update() -> None:
    """Repeated CV calls must reflect in-place weight changes (no stale W_diag cache)."""
    call = manifest_call(
        "CausalConv1dFwdOp",
        {"T": "bfloat16"},
        D=5376,
        W=4,
        Tt=8192,
        seq_lens=[8192],
        activation="silu",
        some=_BOTH,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    x, weight, conv_state, cu_seqlens, bias, flags = test.gen_inputs()
    test.check(
        op,
        x,
        weight,
        conv_state.clone(),
        cu_seqlens,
        bias,
        flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    # Mutate weight in place: same data_ptr/id, only the tensor version changes.
    weight.mul_(0.5).add_(0.125)
    test.check(
        op,
        x,
        weight,
        conv_state.clone(),
        cu_seqlens,
        bias,
        flags,
        runs=lambda *args: conv_state_result(op, *args),
    )


@pytest.mark.smoke
def test_causal_conv1d_cv4k_inplace_weight_update() -> None:
    """4k CV route must also reflect in-place weight changes (no stale W_diag)."""
    call = manifest_call(
        "CausalConv1dFwdOp",
        {"T": "bfloat16"},
        D=5376,
        W=4,
        Tt=4096,
        seq_lens=[0, 1, 2, 3, 255, 256, 257, 1024, 2298],
        activation="silu",
        some=_BOTH,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    x, weight, conv_state, cu_seqlens, bias, flags = test.gen_inputs()
    test.check(
        op,
        x,
        weight,
        conv_state.clone(),
        cu_seqlens,
        bias,
        flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    weight.mul_(0.5).add_(0.125)
    test.check(
        op,
        x,
        weight,
        conv_state.clone(),
        cu_seqlens,
        bias,
        flags,
        runs=lambda *args: conv_state_result(op, *args),
    )

@pytest.mark.smoke
def test_causal_conv1d_cv_weight_cache_switch() -> None:
    """E1B Wd2 cache must refresh on in-place _version bump and Tensor switches."""
    call = manifest_call(
        "CausalConv1dFwdOp",
        {"T": "bfloat16"},
        D=5376,
        W=4,
        Tt=4096,
        seq_lens=[0, 1, 2, 3, 255, 256, 257, 1024, 2298],
        activation="silu",
        some=_BOTH,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    x, weight, conv_state, cu_seqlens, bias, flags = test.gen_inputs()
    test.check(
        op, x, weight, conv_state.clone(), cu_seqlens, bias, flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    # In-place update bumps _version (same data_ptr / Tensor identity).
    weight.mul_(0.5).add_(0.125)
    test.check(
        op, x, weight, conv_state.clone(), cu_seqlens, bias, flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    # Switch to a brand-new weight Tensor, then to another, then back.
    weight2 = (weight.float() * 0.25 + 0.05).to(weight.dtype)
    test.check(
        op, x, weight2, conv_state.clone(), cu_seqlens, bias, flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    weight3 = (weight.float() * -0.5 + 0.1).to(weight.dtype)
    test.check(
        op, x, weight3, conv_state.clone(), cu_seqlens, bias, flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    test.check(
        op, x, weight2, conv_state.clone(), cu_seqlens, bias, flags,
        runs=lambda *args: conv_state_result(op, *args),
    )

@pytest.mark.smoke
def test_causal_conv1d_fwd_noncontiguous_inputs() -> None:
    """H1 host fast path must preserve non-contiguous x/weight/bias semantics."""
    call = manifest_call(
        "CausalConv1dFwdOp",
        {"T": "bfloat16"},
        D=5376,
        W=4,
        Tt=4096,
        seq_lens=[0, 1, 2, 3, 255, 256, 257, 1024, 2298],
        activation="silu",
        some=_BOTH,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    x, weight, conv_state, cu_seqlens, bias, flags = test.gen_inputs()

    # Make x, weight and bias non-contiguous views with identical values.
    x_pad = torch.zeros((x.shape[0], x.shape[1] + 16), dtype=x.dtype, device=x.device)
    x_pad[:, : x.shape[1]] = x
    x_nc = x_pad[:, : x.shape[1]]
    w_pad = torch.zeros((weight.shape[0], 8), dtype=weight.dtype, device=weight.device)
    w_pad[:, : weight.shape[1]] = weight
    w_nc = w_pad[:, : weight.shape[1]]
    b_pad = torch.zeros((bias.shape[0] * 2,), dtype=bias.dtype, device=bias.device)
    b_pad[0::2] = bias
    b_nc = b_pad[0::2]
    assert not x_nc.is_contiguous()
    assert not w_nc.is_contiguous()
    assert not b_nc.is_contiguous()

    st_cont = conv_state.clone()
    st_nc = conv_state.clone()
    y_cont = op.forward(x, weight, st_cont, cu_seqlens, bias, flags)
    y_nc = op.forward(x_nc, w_nc, st_nc, cu_seqlens, b_nc, flags)
    torch.npu.synchronize()
    assert torch.equal(y_cont, y_nc)
    assert torch.equal(st_cont, st_nc)
    # Also exercise the public __call__ fallback for non-contiguous views.
    st_call = conv_state.clone()
    y_call = op(x_nc, w_nc, st_call, cu_seqlens, b_nc, flags)
    torch.npu.synchronize()
    assert torch.equal(y_cont, y_call)
    assert torch.equal(st_cont, st_call)


@pytest.mark.smoke
def test_causal_conv1d_fwd_fresh_output_storage() -> None:
    """Two forward calls must return independent output storage (no Y reuse)."""
    call = manifest_call(
        "CausalConv1dFwdOp",
        {"T": "bfloat16"},
        D=5376,
        W=4,
        Tt=4096,
        seq_lens=[0, 1, 2, 3, 255, 256, 257, 1024, 2298],
        activation="silu",
        some=_BOTH,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    x, weight, conv_state, cu_seqlens, bias, flags = test.gen_inputs()
    y1 = op.forward(x, weight, conv_state.clone(), cu_seqlens, bias, flags)
    y2 = op.forward(x, weight, conv_state.clone(), cu_seqlens, bias, flags)
    torch.npu.synchronize()
    assert y1.data_ptr() != y2.data_ptr()
    assert y1.untyped_storage().data_ptr() != y2.untyped_storage().data_ptr()
    y2_before = y2.clone()
    y1.fill_(0)
    torch.npu.synchronize()
    assert torch.equal(y2, y2_before)

@pytest.mark.smoke
def test_causal_conv1d_cv5_tile_boundary_ragged() -> None:
    """R5-A fused finish: initial=True mixed ragged across M=256 tile boundaries."""
    ragged = [0, 1, 2, 3, 253, 254, 255, 256, 257, 1000, 1815]
    for dim, dtype in ((5376, "bfloat16"), (8192, "float16")):
        call = manifest_call(
            "CausalConv1dFwdOp",
            {"T": dtype},
            D=dim,
            W=4,
            Tt=4096,
            seq_lens=ragged,
            activation="silu",
            some=_BOTH,
        )
        test = CausalConv1dFwdTest(call)
        op = CausalConv1dFwdOp(**call.arguments({}))
        test.check(
            op,
            *test.gen_inputs(),
            runs=lambda *args: conv_state_result(op, *args),
        )


@pytest.mark.smoke
def test_causal_conv1d_cv5_batch32_and_serving() -> None:
    """R5-A fused finish: batch=32 binary path and B=64 L=64 high concurrency."""
    seqs32 = [0, 1, 2, 3, 253, 254, 255, 256, 257] * 3 + [0, 1, 2, 0, 250]
    for seq_lens in (seqs32, [64] * 64):
        call = manifest_call(
            "CausalConv1dFwdOp",
            {"T": "bfloat16"},
            D=5376,
            W=4,
            Tt=4096,
            seq_lens=seq_lens,
            activation="silu",
            some=_BOTH,
        )
        test = CausalConv1dFwdTest(call)
        op = CausalConv1dFwdOp(**call.arguments({}))
        test.check(
            op,
            *test.gen_inputs(),
            runs=lambda *args: conv_state_result(op, *args),
        )


@pytest.mark.smoke
def test_causal_conv1d_cv5_repeated_inplace_state() -> None:
    """R5-A repeated initial=True calls reusing conv_state in place stay bit-exact."""
    call = manifest_call(
        "CausalConv1dFwdOp",
        {"T": "bfloat16"},
        D=5376,
        W=4,
        Tt=4096,
        seq_lens=[0, 1, 2, 3, 253, 254, 255, 256, 257, 1000, 1815],
        activation="silu",
        some=_BOTH,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    x, weight, conv_state, cu_seqlens, bias, flags = test.gen_inputs()
    state = conv_state.clone()
    for _ in range(20):
        state_ref = state.clone()
        y_ref = op.forward(x, weight, state_ref, cu_seqlens, bias, flags)
        y = op.forward(x, weight, state, cu_seqlens, bias, flags)
        torch.npu.synchronize()
        assert torch.equal(y, y_ref)
        assert torch.equal(state, state_ref)

@pytest.mark.smoke
def test_causal_conv1d_r6_serving_b64_l64_init_true() -> None:
    """R6 giant-batch (>21 slots/AIV) initial=True B=64, L=64 accuracy."""
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": "bfloat16"}, D=5376, W=4, Tt=4096,
        seq_lens=[64] * 64, activation="silu", some=_BOTH,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(op, *test.gen_inputs(), runs=lambda *args: conv_state_result(op, *args))


@pytest.mark.smoke
def test_causal_conv1d_r6_serving_b64_l64_init_false() -> None:
    """R6 giant-batch initial=False B=64, L=64 accuracy."""
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": "bfloat16"}, D=5376, W=4, Tt=4096,
        seq_lens=[64] * 64, activation="silu", some=["bias"],
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(op, *test.gen_inputs(), runs=lambda *args: conv_state_result(op, *args))


@pytest.mark.smoke
def test_causal_conv1d_r6_serving_b128_l32_init_false() -> None:
    """R6 giant-batch initial=False B=128, L=32 accuracy."""
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": "bfloat16"}, D=5376, W=4, Tt=4096,
        seq_lens=[32] * 128, activation="silu", some=["bias"],
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(op, *test.gen_inputs(), runs=lambda *args: conv_state_result(op, *args))


@pytest.mark.smoke
def test_causal_conv1d_cv_multi_stream_isolation() -> None:
    """Two NPU streams calling one CV kernel instance keep WS/Wd2 isolated."""
    call_a = manifest_call(
        "CausalConv1dFwdOp", {"T": "bfloat16"}, D=5376, W=4, Tt=4096,
        seq_lens=[1024] * 4, activation="silu", some=_BOTH,
    )
    call_b = manifest_call(
        "CausalConv1dFwdOp", {"T": "bfloat16"}, D=5376, W=4, Tt=32768,
        seq_lens=[4096] * 8, activation="silu", some=_BOTH,
    )
    op = CausalConv1dFwdOp(**call_a.arguments({}))
    x_a, weight_a, state_a, cu_a, bias_a, flags_a = CausalConv1dFwdTest(
        call_a
    ).gen_inputs()
    x_b, weight_b, state_b, cu_b, bias_b, flags_b = CausalConv1dFwdTest(
        call_b
    ).gen_inputs()
    flags_a = torch.ones_like(flags_a)
    flags_b = torch.ones_like(flags_b)
    # Make the streams' payloads distinct.
    weight_b = (weight_b.float() * -0.75 + 0.05).to(weight_b.dtype)
    torch.npu.synchronize()

    stream_a = torch.npu.Stream()
    stream_b = torch.npu.Stream()
    y_a = None
    y_b = None
    for rnd in range(20):
        with torch.npu.stream(stream_a):
            if rnd % 4 == 0:
                weight_a.mul_(0.98).add_(0.002)
            y_a = op.forward(x_a, weight_a, state_a, cu_a, bias_a, flags_a)
        with torch.npu.stream(stream_b):
            y_b = op.forward(x_b, weight_b, state_b, cu_b, bias_b, flags_b)
    torch.npu.synchronize()

    # Final round references: before every round after the first, the state is
    # exactly the packed sequences' last 3 tokens of x.
    def state_before_final(x, cu, template):
        out = torch.empty_like(template)
        starts = cu.tolist()
        for s in range(len(starts) - 1):
            e = starts[s + 1]
            out[s] = x[e - 3 : e].transpose(0, 1)
        return out

    ref_state_a = state_before_final(x_a, cu_a, state_a)
    ref_y_a = causal_conv1d_ref(x_a, weight_a, ref_state_a, cu_a, bias_a, flags_a, True)
    ref_state_b = state_before_final(x_b, cu_b, state_b)
    ref_y_b = causal_conv1d_ref(x_b, weight_b, ref_state_b, cu_b, bias_b, flags_b, True)
    torch.npu.synchronize()

    assert torch.equal(state_a, ref_state_a), "stream A state mismatch"
    assert torch.equal(state_b, ref_state_b), "stream B state mismatch"
    for label, got, ref in (("A", y_a, ref_y_a), ("B", y_b, ref_y_b)):
        assert got is not None and got.shape == ref.shape and got.dtype == ref.dtype
        gf = got.float()
        rf = ref.float()
        diff = (gf - rf).abs()
        eps = torch.finfo(got.dtype).eps
        scale = torch.where(rf != 0, torch.pow(2.0, torch.floor(torch.log2(rf.abs()))), 0.0)
        ulp = scale * eps
        ok = (diff == 0) | ((rf != 0) & (diff <= ulp * (1.0 + 1e-6)))
        assert bool(ok.all().item()), f"stream {label} Y exceeds 1 ulp: {diff.max().item()}"

    kernel = next(iter(op._kernel_cache.values()))
    ctxs = list(kernel._cv_stream_ctx.values())
    assert len(ctxs) >= 2
    ws_ptrs = {ctx[0].data_ptr() for ctx in ctxs}
    wd_ptrs = {ctx[1].data_ptr() for ctx in ctxs}
    assert len(ws_ptrs) >= 2, "streams share the CV workspace"
    assert len(wd_ptrs) >= 2, "streams share the diagonal weight buffer"

def _r7_mixed_seqs(total: int) -> list[int]:
    """Packed ragged lengths with empty/short sequences crossing total_aligned boundaries."""
    aligned = (total // 256) * 256
    pts = [0, 0, 1, 2, 3, 4, 6, max(0, aligned - 1), aligned,
           min(total, aligned + 1), min(total, aligned + 3), max(0, total - 1), total]
    pts = sorted(max(0, min(total, p)) for p in pts)
    lens = [b - a for a, b in zip(pts, pts[1:]) if b >= a]
    if sum(lens) != total:
        lens = [p2 - p1 for p1, p2 in zip(sorted(set(pts)), sorted(set(pts))[1:])]
    assert sum(lens) == total
    return lens


@pytest.mark.smoke
@pytest.mark.parametrize("total", [4097, 4099, 4100, 4351, 5000, 8190])
@pytest.mark.parametrize("initial", [True, False])
def test_causal_conv1d_r7_tail_t_unaligned_long(total: int, initial: bool) -> None:
    """R7 has_tail_t: arbitrary total>=4096 with mixed ragged sequences."""
    seqs = _r7_mixed_seqs(total)
    some = _BOTH if initial else ["bias"]
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": "bfloat16"}, D=5376, W=4, Tt=total,
        seq_lens=seqs, activation="silu", some=some,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(op, *test.gen_inputs(), runs=lambda *args: conv_state_result(op, *args))


_R7_TP_SHAPES = [
    (dim, total, dtype, initial)
    for dim in (2688, 1344, 672)
    for total in (4096, 32768)
    for dtype in ("bfloat16", "float16")
    for initial in (True, False)
]


@pytest.mark.smoke
@pytest.mark.parametrize("dim, total, dtype, initial", _R7_TP_SHAPES)
def test_causal_conv1d_r7_tail_c_tp_long(
    dim: int, total: int, dtype: str, initial: bool
) -> None:
    """R7 has_tail_c: TP=2/4/8 D%32==0 long prefill (4k/32k, bf16/fp16, init)."""
    seqs = [1024] * 4 if total == 4096 else [4096] * 8
    some = _BOTH if initial else ["bias"]
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": dtype}, D=dim, W=4, Tt=total,
        seq_lens=seqs, activation="silu", some=some,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(op, *test.gen_inputs(), runs=lambda *args: conv_state_result(op, *args))


@pytest.mark.smoke
@pytest.mark.parametrize("initial", [True, False])
def test_causal_conv1d_r7_tail_c_tail_t_combined(initial: bool) -> None:
    """R7 supports has_tail_c + has_tail_t together (D=2688, total=5000)."""
    seqs = _r7_mixed_seqs(5000)
    some = _BOTH if initial else ["bias"]
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": "bfloat16"}, D=2688, W=4, Tt=5000,
        seq_lens=seqs, activation="silu", some=some,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(op, *test.gen_inputs(), runs=lambda *args: conv_state_result(op, *args))


@pytest.mark.smoke
def test_causal_conv1d_r7_tail_c_inplace_weight_update() -> None:
    """R7 tail_c CV route must reflect in-place weight changes per stream cache."""
    seqs = _r7_mixed_seqs(4096)
    for dim in (2688, 672):
        call = manifest_call(
            "CausalConv1dFwdOp", {"T": "bfloat16"}, D=dim, W=4, Tt=4096,
            seq_lens=seqs, activation="silu", some=_BOTH,
        )
        test = CausalConv1dFwdTest(call)
        op = CausalConv1dFwdOp(**call.arguments({}))
        x, weight, conv_state, cu_seqlens, bias, flags = test.gen_inputs()
        test.check(
            op, x, weight, conv_state.clone(), cu_seqlens, bias, flags,
            runs=lambda *args: conv_state_result(op, *args),
        )
        weight.mul_(0.5).add_(0.125)
        test.check(
            op, x, weight, conv_state.clone(), cu_seqlens, bias, flags,
            runs=lambda *args: conv_state_result(op, *args),
        )

@pytest.mark.smoke
def test_causal_conv1d_r8_chunked_state_d8192() -> None:
    """R8 chunked flat-State update: D=8192 aligned/ragged/short, init True/False."""
    cases = (
        ([1024] * 4, _BOTH),
        ([1024] * 4, ["bias"]),
        ([0, 1, 2, 3, 250, 254, 500, 1000, 2990], _BOTH),
        ([0, 1, 2, 3, 250, 254, 500, 1000, 2990], ["bias"]),
        ([0, 1, 2, 3, 4, 5, 100], ["bias"]),
        ([0, 1, 2, 3, 4, 5, 100], _BOTH),
    )
    for seqs, some in cases:
        call = manifest_call(
            "CausalConv1dFwdOp", {"T": "float16"}, D=8192, W=4, Tt=sum(seqs),
            seq_lens=seqs, activation="silu", some=some,
        )
        test = CausalConv1dFwdTest(call)
        op = CausalConv1dFwdOp(**call.arguments({}))
        test.check(op, *test.gen_inputs(), runs=lambda *args: conv_state_result(op, *args))


def _assert_c128_ulp_close(got, ref, label: str) -> None:
    assert got is not None and got.shape == ref.shape and got.dtype == ref.dtype
    gf = got.float()
    rf = ref.float()
    diff = (gf - rf).abs()
    eps = torch.finfo(got.dtype).eps
    scale = torch.where(rf != 0, torch.pow(2.0, torch.floor(torch.log2(rf.abs()))), 0.0)
    ulp = scale * eps
    ok = (diff == 0) | ((rf != 0) & (diff <= ulp * (1.0 + 1e-6)))
    assert bool(ok.all().item()), f"{label} Y exceeds 1 ulp: {diff.max().item()}"


@pytest.mark.smoke
def test_causal_conv1d_cv_c128_multi_stream_isolation() -> None:
    """R10: dual streams on one op use isolated per-stream WS for c128 4k / 32k."""
    call_a = manifest_call(
        "CausalConv1dFwdOp", {"T": "bfloat16"}, D=5376, W=4, Tt=4096,
        seq_lens=[1024] * 4, activation="silu", some=_BOTH,
    )
    call_b = manifest_call(
        "CausalConv1dFwdOp", {"T": "bfloat16"}, D=5376, W=4, Tt=32768,
        seq_lens=[4096] * 8, activation="silu", some=_BOTH,
    )
    op = CausalConv1dFwdOp(**call_a.arguments({}))
    x_a, weight_a, state_a, cu_a, bias_a, flags_a = CausalConv1dFwdTest(
        call_a
    ).gen_inputs()
    x_b, weight_b, state_b, cu_b, bias_b, flags_b = CausalConv1dFwdTest(
        call_b
    ).gen_inputs()
    flags_a = torch.ones_like(flags_a)
    flags_b = torch.ones_like(flags_b)
    weight_b = (weight_b.float() * -0.75 + 0.05).to(weight_b.dtype)
    torch.npu.synchronize()

    stream_a = torch.npu.Stream()
    stream_b = torch.npu.Stream()
    y_a = None
    y_b = None
    for rnd in range(20):
        with torch.npu.stream(stream_a):
            if rnd % 4 == 0:
                weight_a.mul_(0.98).add_(0.002)
            y_a = op.forward(x_a, weight_a, state_a, cu_a, bias_a, flags_a)
        with torch.npu.stream(stream_b):
            y_b = op.forward(x_b, weight_b, state_b, cu_b, bias_b, flags_b)
    torch.npu.synchronize()

    def state_before_final(x, cu, template):
        out = torch.empty_like(template)
        starts = cu.tolist()
        for s in range(len(starts) - 1):
            e = starts[s + 1]
            out[s] = x[e - 3 : e].transpose(0, 1)
        return out

    ref_state_a = state_before_final(x_a, cu_a, state_a)
    ref_y_a = causal_conv1d_ref(x_a, weight_a, ref_state_a, cu_a, bias_a, flags_a, True)
    ref_state_b = state_before_final(x_b, cu_b, state_b)
    ref_y_b = causal_conv1d_ref(x_b, weight_b, ref_state_b, cu_b, bias_b, flags_b, True)
    torch.npu.synchronize()

    assert torch.equal(state_a, ref_state_a), "stream A state mismatch"
    assert torch.equal(state_b, ref_state_b), "stream B state mismatch"
    _assert_c128_ulp_close(y_a, ref_y_a, "stream A")
    _assert_c128_ulp_close(y_b, ref_y_b, "stream B")

    kernels = list(op._kernel_cache.values())
    assert any(kernel._cv_kernel_c128 is not None for kernel in kernels), (
        "4k/32k streams did not hit c128 kernel"
    )
    assert all(kernel._cv_kernel is None for kernel in kernels), (
        "32k must use c128 route instead of c256"
    )
    ctxs = []
    for kernel in kernels:
        ctxs.extend(kernel._cv_stream_ctx.values())
    assert len(ctxs) >= 2
    assert len({ctx[0].data_ptr() for ctx in ctxs}) >= 2, "streams share the CV workspace"
    assert len({ctx[1].data_ptr() for ctx in ctxs}) >= 2, "streams share Wd2"
    c128_ctxs = [ctx for ctx in ctxs if len(ctx) > 4]
    assert len(c128_ctxs) >= 2, "c128 workspace view was not cached per stream"
    for ctx in c128_ctxs:
        view = ctx[4]
        assert view.shape == (28, 2, 256, 128)
        assert view.data_ptr() == ctx[0].data_ptr()
        assert view.untyped_storage().data_ptr() == ctx[0].untyped_storage().data_ptr()
        assert view.numel() * view.element_size() == 7 * 1024 * 1024


@pytest.mark.smoke
def test_causal_conv1d_cv_c128_fresh_output_and_weight_cache() -> None:
    """R9 c128: fresh non-aliased Y per call; in-place and switched weights refresh Wd2."""
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": "float16"}, D=8192, W=4, Tt=4096,
        seq_lens=[0, 1, 2, 3, 255, 256, 257, 1024, 2298],
        activation="silu", some=_BOTH,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    x, weight, conv_state, cu_seqlens, bias, flags = test.gen_inputs()
    y1 = op.forward(x, weight, conv_state.clone(), cu_seqlens, bias, flags)
    y2 = op.forward(x, weight, conv_state.clone(), cu_seqlens, bias, flags)
    torch.npu.synchronize()
    assert y1.data_ptr() != y2.data_ptr()
    assert y1.untyped_storage().data_ptr() != y2.untyped_storage().data_ptr()
    y2_before = y2.clone()
    y1.fill_(0)
    torch.npu.synchronize()
    assert torch.equal(y2, y2_before)

    test.check(
        op, x, weight, conv_state.clone(), cu_seqlens, bias, flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    weight.mul_(0.5).add_(0.125)
    test.check(
        op, x, weight, conv_state.clone(), cu_seqlens, bias, flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    weight2 = (weight.float() * 0.25 + 0.05).to(weight.dtype)
    test.check(
        op, x, weight2, conv_state.clone(), cu_seqlens, bias, flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    weight3 = (weight.float() * -0.5 + 0.1).to(weight.dtype)
    test.check(
        op, x, weight3, conv_state.clone(), cu_seqlens, bias, flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    test.check(
        op, x, weight2, conv_state.clone(), cu_seqlens, bias, flags,
        runs=lambda *args: conv_state_result(op, *args),
    )
    kernel = next(iter(op._kernel_cache.values()))
    assert kernel._cv_kernel_c128 is not None
    assert kernel._cv_kernel is None


@pytest.mark.smoke
def test_causal_conv1d_cv_c128_ragged_mixed_coverage() -> None:
    """R9 c128: ragged mixed 4k (D=5376/8192, init True/False) hits c128 and matches ref."""
    ragged = [0, 1, 2, 3, 255, 256, 257, 1024, 2298]
    for dim, dtype in ((5376, "bfloat16"), (8192, "float16")):
        for some in (_BOTH, ["bias"]):
            call = manifest_call(
                "CausalConv1dFwdOp", {"T": dtype}, D=dim, W=4, Tt=4096,
                seq_lens=ragged, activation="silu", some=some,
            )
            test = CausalConv1dFwdTest(call)
            op = CausalConv1dFwdOp(**call.arguments({}))
            test.check(
                op, *test.gen_inputs(),
                runs=lambda *args: conv_state_result(op, *args),
            )
            kernel = next(iter(op._kernel_cache.values()))
            assert kernel._cv_kernel_c128 is not None
            assert kernel._cv_kernel is None


@pytest.mark.smoke
@pytest.mark.parametrize(
    "batch_len, dim, dtype, initial",
    (
        (64, 5376, "bfloat16", True),
        (64, 5376, "bfloat16", False),
        (128, 8192, "float16", True),
        (128, 8192, "float16", False),
    ),
)
def test_causal_conv1d_cv_c128_high_b_fallback(
    batch_len: int, dim: int, dtype: str, initial: bool
) -> None:
    """R9 high-B protection: B>32 falls back to c256 path (zero regression) and passes ref."""
    seqs = [4096 // batch_len] * batch_len
    some = _BOTH if initial else ["bias"]
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": dtype}, D=dim, W=4, Tt=4096,
        seq_lens=seqs, activation="silu", some=some,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(
        op, *test.gen_inputs(),
        runs=lambda *args: conv_state_result(op, *args),
    )
    kernel = next(iter(op._kernel_cache.values()))
    assert kernel._cv_kernel is not None, "B>32 must fall back to c256 aligned kernel"
    assert kernel._cv_kernel_c128 is None, "B>32 must not compile/use c128 kernel"



@pytest.mark.smoke
@pytest.mark.parametrize(
    "dim, dtype, initial",
    (
        (8192, "float16", True),
        (8192, "float16", False),
        (5376, "bfloat16", True),
        (5376, "bfloat16", False),
        (2688, "bfloat16", True),
        (2688, "bfloat16", False),
    ),
)
def test_causal_conv1d_r10_c128_b32_l128_cap20(
    dim: int, dtype: str, initial: bool
) -> None:
    """R10: B=32 L=128 full CAP=20 prepack load, state_c256 True (5376/8192) & False (2688)."""
    seqs = [128] * 32
    some = _BOTH if initial else ["bias"]
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": dtype}, D=dim, W=4, Tt=4096,
        seq_lens=seqs, activation="silu", some=some,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(
        op, *test.gen_inputs(),
        runs=lambda *args: conv_state_result(op, *args),
    )


@pytest.mark.smoke
@pytest.mark.parametrize(
    "dim, dtype, initial",
    (
        (5376, "bfloat16", True),
        (5376, "bfloat16", False),
        (8192, "float16", True),
        (8192, "float16", False),
        (2688, "bfloat16", True),
        (2688, "bfloat16", False),
    ),
)
def test_causal_conv1d_r10_c128_slots_wrap_mixed(
    dim: int, dtype: str, initial: bool
) -> None:
    """R10: ragged mixed boundaries crossing SLOTS=6/7 wrap points and short L=0/1/2/3."""
    seqs = [1, 1, 1, 252, 1, 1, 1279, 1, 255, 1, 1279, 1, 511, 512]
    assert sum(seqs) == 4096
    some = _BOTH if initial else ["bias"]
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": dtype}, D=dim, W=4, Tt=4096,
        seq_lens=seqs, activation="silu", some=some,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(
        op, *test.gen_inputs(),
        runs=lambda *args: conv_state_result(op, *args),
    )

@pytest.mark.smoke
@pytest.mark.parametrize("dim, dtype", [(5376, "bfloat16"), (8192, "float16")])
def test_causal_conv1d_r11_initial_true_reuse_stress(dim: int, dtype: str) -> None:
    """R11 production guard: 30x initial=True in-place State reuse keeps State exact."""
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": dtype}, D=dim, W=4, Tt=4096,
        seq_lens=[1024] * 4, activation="silu", some=_BOTH,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    x, w, st, cu, bias, flags = test.gen_inputs()
    flags = torch.ones_like(flags)
    expected = torch.empty_like(st)
    for s in range(4):
        expected[s] = x[s * 1024 + 1021 : (s + 1) * 1024].transpose(0, 1)
    for _ in range(30):
        y = op(x, w, st, cu, bias, flags)
    torch.npu.synchronize()
    assert y.shape == x.shape and y.dtype == x.dtype
    assert bool(torch.isfinite(y.float()).all().item())
    assert torch.equal(st, expected)


_R15_DANGER_RESIDUES = (
    (254, 256),
    (255, 256),
    (126, 128),
    (127, 128),
    (129, 256),
    (130, 256),
)


def _r15_danger_seqs(residue: int, modulus: int, batch24: bool) -> list[int]:
    """Packed 4k case with multiple sequence starts hitting the residue danger zone.

    Starts at residue + k*modulus carry lengths 1, 2, 3 and 128, so all short/L=128+
    `cross_flag == 1` boundaries are exercised in one packed case.
    """
    lengths = (1, 2, 3, 128)
    pos = residue
    seqs = [residue]
    for idx, length in enumerate(lengths):
        target = residue + idx * modulus
        if pos < target:
            seqs.append(target - pos)
            pos = target
        seqs.append(length)
        pos += length
    if pos < 4096:
        seqs.append(4096 - pos)
        pos = 4096
    assert pos == 4096 and sum(seqs) == 4096
    if batch24:
        while len(seqs) < 24:
            seqs.append(0)
        assert len(seqs) == 24
    else:
        assert len(seqs) <= 16
    return seqs


def _r15_skip_e4_seqs(batch24: bool) -> list[int]:
    """t0-aligned sequence ends followed by empty sequences and short L in {1,2,3,256}."""
    seqs = [256, 256, 0, 0, 1, 255, 0, 2, 254, 0, 3, 253, 0, 256, 2560]
    assert sum(seqs) == 4096
    if batch24:
        while len(seqs) < 24:
            seqs.append(0)
        assert len(seqs) == 24
    else:
        assert len(seqs) <= 16
    return seqs


def _r15_reuse_check(test, op, inputs, iters: int = 10) -> None:
    x, weight, conv_state, cu_seqlens, bias, flags = inputs
    state = conv_state.clone()
    ref_state = conv_state.clone()
    evidence = test.verification(x, weight, conv_state, cu_seqlens, bias, flags)
    for _ in range(iters):
        y = op(x, weight, state, cu_seqlens, bias, flags)
        y_ref, ref_state = test.ref_program(
            x, weight, ref_state, cu_seqlens, bias, flags
        )
        torch.npu.synchronize()
        compare_outputs((y, state), (y_ref, ref_state), evidence)


@pytest.mark.smoke
@pytest.mark.parametrize("residue,modulus", _R15_DANGER_RESIDUES)
@pytest.mark.parametrize("dim,dtype", ((5376, "bfloat16"), (8192, "float16")))
@pytest.mark.parametrize("initial", (True, False))
@pytest.mark.parametrize("batch24", (False, True))
def test_causal_conv1d_r15_cross_flag1_danger_residues(
    residue: int, modulus: int, dim: int, dtype: str, initial: bool, batch24: bool
) -> None:
    """R15: cross_flag==1 danger residues (incl. %256 129/130) + batch<=16/24 + 10x reuse."""
    seqs = _r15_danger_seqs(residue, modulus, batch24)
    some = _BOTH if initial else ["bias"]
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": dtype}, D=dim, W=4, Tt=4096,
        seq_lens=seqs, activation="silu", some=some,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    inputs = test.gen_inputs()
    test.check(op, *inputs, runs=lambda *args: conv_state_result(op, *args))
    _r15_reuse_check(test, op, inputs, iters=10)


@pytest.mark.smoke
@pytest.mark.parametrize("dim,dtype", ((5376, "bfloat16"), (8192, "float16")))
@pytest.mark.parametrize("initial", (True, False))
@pytest.mark.parametrize("batch24", (False, True))
def test_causal_conv1d_r15_skip_e4_empty_short_aligned(
    dim: int, dtype: str, initial: bool, batch24: bool
) -> None:
    """R15: skip_e4 audit for t0-aligned ends + empty/short sequences, batch<=16/24."""
    seqs = _r15_skip_e4_seqs(batch24)
    some = _BOTH if initial else ["bias"]
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": dtype}, D=dim, W=4, Tt=4096,
        seq_lens=seqs, activation="silu", some=some,
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    test.check(
        op, *test.gen_inputs(),
        runs=lambda *args: conv_state_result(op, *args),
    )


@pytest.mark.smoke
@pytest.mark.parametrize(
    "dim,dtype",
    ((5376, "bfloat16"), (2688, "bfloat16")),
    ids=("pf4k-nost", "tp2-4k-init0"),
)
def test_causal_conv1d_r15_init_false_boundary_writeback(
    dim: int, dtype: str
) -> None:
    """R15: initial=False pf4k-nost/tp2-4k-init0 accuracy + 10 continuous calls."""
    call = manifest_call(
        "CausalConv1dFwdOp", {"T": dtype}, D=dim, W=4, Tt=4096,
        seq_lens=[1024] * 4, activation="silu", some=["bias"],
    )
    test = CausalConv1dFwdTest(call)
    op = CausalConv1dFwdOp(**call.arguments({}))
    inputs = test.gen_inputs()
    test.check(op, *inputs, runs=lambda *args: conv_state_result(op, *args))
    _r15_reuse_check(test, op, inputs, iters=10)
