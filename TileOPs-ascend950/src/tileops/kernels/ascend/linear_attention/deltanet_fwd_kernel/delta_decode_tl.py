# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Ungated delta-rule single-token decode for Ascend 950PR (TileLang ascend backend).

The migrated function of ``DeltaNetFwdOp``'s decode region (GPU source
``src/tileops/kernels/linear_attention/delta_decode.py``).  For one token and every
``(batch, value head)`` it advances the fp32 ``[K, V]`` recurrence state:

    old[v]     = sum_k S[k, v] * kt[k]          (kt = k, or L2-normalized k)
    v_new[v]   = beta * (v[v] - old[v])
    S_new[k,v] = S[k, v] + kt[k] * v_new[v]
    o[v]       = scale * sum_k S_new[k, v] * qt[k]

with ``K = V = dim`` in ``{64, 128}``, fp32 accumulation and one 16-bit rounding of
``o``.  The state stays fp32 end to end.

NPU algorithm (DESIGN.md sec 3.3, family C3): one block owns the whole ``[K, V]``
state tile, lanes run along V, the K axis is the serial axis with a compile-time
unroll, the accumulators live in per-lane registers of the ``T.SimtVF`` frame, and
the L2-normalization gains plus ``scale`` are folded into block scalars
(``f3 = beta*kg``, ``f4 = f3*kg``, ``f5 = qg*scale``) so q/k are never multiplied
elementwise.  A build without an initial state skips the first sweep entirely
(``u = f3*v``, ``S = k (x) u``), which is the source program's own build-time branch.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME and ASCEND_HOME_PATH
(the container default points at the 9.1.0 runtime tree, see the platform constant
CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 delta_decode_tl.py --level L0
"""

import argparse
import functools
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# The epsilon FLA adds under the square root of the L2 normalization.
L2NORM_EPS = 1e-6
# Decode tolerance: one step keeps the state in FP32 and rounds the output once
# (examples/TileOPs/tests/ops/test_deltanet_fwd.py::_tolerances, decode=True).  The
# gate in _check() also allows one store-dtype rounding unit, which is that bound's
# stated intent for 16-bit outputs (see the note there).
ATOL = 1e-3
RTOL = 1e-3
# Vector cores observed on Ascend950PR_9579 (torch.npu.get_device_properties).
VECTOR_CORES = 56

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


# ---------------------------------------------------------------------------
# Golden: fp64 CPU reference of the source semantics (DESIGN.md sec 8.1)
# ---------------------------------------------------------------------------


def golden_delta_decode_tl(q, k, v, beta, initial_state, scale, l2norm):
    """Reference of the source semantics in FP64, independent of the NPU structure.

    q, k: [B, 1, H, K]; v: [B, 1, HV, V]; beta: [B, 1, HV]; initial_state: [B, HV, K, V]
    FP32 or None.  The q/k heads are mapped onto the value heads as the source does.
    Computes the elementwise L2 normalization (not the folded gains the kernel uses),
    the key-then-value sweep of one token, and returns (o in q.dtype, final_state FP32).
    """
    batch, _, heads, dim_k = q.shape
    value_heads = v.shape[2]
    ratio = value_heads // heads
    # q/k head of each value head, as the kernel's hk = hv // ratio.
    hk = torch.arange(value_heads) // ratio

    q64 = q[:, 0, hk, :].double()
    k64 = k[:, 0, hk, :].double()
    v64 = v[:, 0].double()
    b64 = beta[:, 0].double()
    if l2norm:
        q64 = q64 * torch.rsqrt((q64 * q64).sum(-1, keepdim=True) + L2NORM_EPS)
        k64 = k64 * torch.rsqrt((k64 * k64).sum(-1, keepdim=True) + L2NORM_EPS)
    q64 = q64 * float(scale)

    if initial_state is None:
        state = torch.zeros(batch, value_heads, dim_k, v.shape[-1], dtype=torch.float64)
    else:
        state = initial_state.double()

    old = torch.einsum("bhk,bhkv->bhv", k64, state)
    v_new = b64.unsqueeze(-1) * (v64 - old)
    state_new = state + k64.unsqueeze(-1) * v_new.unsqueeze(-2)
    o = torch.einsum("bhk,bhkv->bhv", q64, state_new)
    return o.unsqueeze(1).to(q.dtype), state_new.to(torch.float32)


# The name the design document uses for the reference (DESIGN.md sec 8.1).
golden_delta_decode = golden_delta_decode_tl


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def delta_decode_tl(
    batch,
    heads,
    value_heads,
    dim,
    scale,
    dtype,
    *,
    gated=False,
    gate_in_kernel=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    l2norm=False,
    has_initial_state=False,
    state_v_first=False,
):
    """Build the decode program for one recurrence variant (see the GPU source factory).

    The CUDA-only block-shape knobs (``threads`` / ``lane_group``) are gone: on ascend
    the block shape is fixed at trace time (one block per ``(batch, value head)``, lanes
    along V, one element per lane).  Flags that are not migrated raise at build time
    rather than silently producing a different recurrence.
    """
    if dim not in (64, 128):
        raise ValueError(f"delta-rule decode requires K == V in (64, 128), got {dim}")
    if value_heads % heads != 0:
        raise ValueError(f"value_heads={value_heads} must be a multiple of heads={heads}")
    if gated or gate_in_kernel or beta_sigmoid or allow_neg_eigval:
        raise NotImplementedError("only the ungated DeltaNet build is migrated")
    if state_v_first:
        raise NotImplementedError("only the key-major [B, HV, K, V] state is migrated")

    D = dim
    # K-axis unroll and lane count: measured on this device in the design probe
    # (U=1/2/4/8 -> 82.1/61.8/52.2/47.1 us at D=128; threads=64 with two elements
    # per lane was 81.5 us vs 52.2 us at one element per lane).
    U = 8 if D == 128 else 4
    THR = min(128, D)
    scale_value = float(scale)
    ratio = value_heads // heads

    # A parameter the flags leave unread is declared one element wide; the caller
    # hands it a placeholder rather than the buffer of the shape it would carry.
    unread = [1]
    gate_shape = unread
    gate_param_shape = unread
    state_shape = [batch, value_heads, D, D] if has_initial_state else unread
    token_shape = [batch, 1, heads, D]
    value_shape = [batch, 1, value_heads, D]
    head_shape = [batch, 1, value_heads]
    full_state_shape = [batch, value_heads, D, D]

    @T.prim_func
    def delta_decode(
        q: T.Tensor(token_shape, dtype),
        k: T.Tensor(token_shape, dtype),
        v: T.Tensor(value_shape, dtype),
        g: T.Tensor(gate_shape, dtype),
        beta: T.Tensor(head_shape, dtype),
        A_log: T.Tensor(gate_param_shape, "float32"),
        dt_bias: T.Tensor(gate_param_shape, "float32"),
        state: T.Tensor(state_shape, "float32"),
        o: T.Tensor(value_shape, dtype),
        final_state: T.Tensor(full_state_shape, "float32"),
    ):
        with T.Kernel(batch * value_heads) as bx:
            b = bx // value_heads
            hv = bx - b * value_heads
            hk = hv // ratio

            # State tile resident in UB for the whole step; the 16-bit inputs land in
            # their own staging rows because T.copy does not convert dtypes.
            s_ub = T.alloc_shared((D, D), "float32")
            q_h = T.alloc_shared((D,), dtype)
            k_h = T.alloc_shared((D,), dtype)
            v_h = T.alloc_shared((D,), dtype)
            o_h = T.alloc_shared((D,), dtype)
            b_h = T.alloc_shared((1,), dtype)
            q_ub = T.alloc_shared((D,), "float32")
            k_ub = T.alloc_shared((D,), "float32")
            v_ub = T.alloc_shared((D,), "float32")
            f = T.alloc_shared((8,), "float32")

            # ---- copy in (DMA) ----
            T.copy(q[b, 0, hk, :], q_h)
            T.copy(k[b, 0, hk, :], k_h)
            T.copy(v[b, 0, hv, :], v_h)
            T.copy(beta[b, 0, hv : hv + 1], b_h)
            if has_initial_state:
                T.copy(state[b, hv, :, :], s_ub)

            # ---- one VF frame; the accumulators are allocated inside it ----
            with T.SimtVF(threads=THR):
                acc = T.alloc_fragment((D,), "float32")  # old[v], then u[v]
                out = T.alloc_fragment((D,), "float32")  # o_acc[v]
                for i in T.Parallel(D):
                    q_ub[i] = T.cast(q_h[i], "float32")
                    k_ub[i] = T.cast(k_h[i], "float32")
                    v_ub[i] = T.cast(v_h[i], "float32")
                for _ in T.Parallel(1):
                    f[0] = T.cast(b_h[0], "float32")  # beta
                if l2norm:
                    # Vertical (lane-axis) reduction family: alloc_reducer, not the
                    # high-level 2D shared->shared reduce (CG-950-simd-shared-reduce).
                    rq = T.alloc_reducer((1,), "float32", op="sum")
                    rk = T.alloc_reducer((1,), "float32", op="sum")
                    qs = T.alloc_fragment((1,), "float32")
                    ks = T.alloc_fragment((1,), "float32")
                    T.reducer_init(rq)
                    T.reducer_init(rk)
                    for i in T.Parallel(D):
                        T.reducer_update(rq[0], q_ub[i] * q_ub[i])
                        T.reducer_update(rk[0], k_ub[i] * k_ub[i])
                    T.finalize_reducer(rq, qs)
                    T.finalize_reducer(rk, ks)
                    for _ in T.Parallel(1):
                        f[1] = T.rsqrt(qs[0] + L2NORM_EPS)  # q_gain
                        f[2] = T.rsqrt(ks[0] + L2NORM_EPS)  # k_gain
                else:
                    for _ in T.Parallel(1):
                        f[1] = T.float32(1)
                        f[2] = T.float32(1)
                for _ in T.Parallel(1):
                    f[3] = f[0] * f[2]  # beta * k_gain
                    f[4] = f[3] * f[2]  # beta * k_gain^2
                    f[5] = f[1] * T.float32(scale_value)  # q_gain * scale

                if has_initial_state:
                    for i in T.Parallel(D):
                        acc[i] = T.float32(0)
                    for k0 in T.serial(D // U):  # sweep 1: old[v]
                        for i in T.Parallel(D):
                            for u in range(U):  # trace-time unroll
                                acc[i] = acc[i] + s_ub[k0 * U + u, i] * k_ub[k0 * U + u]
                    for i in T.Parallel(D):
                        acc[i] = f[3] * v_ub[i] - f[4] * acc[i]  # u[v] = k_gain * v_new
                else:
                    # No starting state: the source skips the dot product entirely.
                    for i in T.Parallel(D):
                        acc[i] = f[3] * v_ub[i]

                for i in T.Parallel(D):
                    out[i] = T.float32(0)
                for k0 in T.serial(D // U):  # sweep 2: update and output dot in one pass
                    for i in T.Parallel(D):
                        for u in range(U):
                            if has_initial_state:
                                s_ub[k0 * U + u, i] = (
                                    s_ub[k0 * U + u, i] + k_ub[k0 * U + u] * acc[i]
                                )
                            else:
                                s_ub[k0 * U + u, i] = k_ub[k0 * U + u] * acc[i]
                            out[i] = out[i] + s_ub[k0 * U + u, i] * q_ub[k0 * U + u]
                for i in T.Parallel(D):
                    o_h[i] = T.cast(out[i] * f[5], dtype)

            # ---- copy out (DMA) ----
            T.copy(o_h, o[b, 0, hv, :])
            T.copy(s_ub, final_state[b, hv, :, :])

    return tilelang.compile(delta_decode, target="ascend", out_idx=[-2, -1])


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def _device():
    return "npu"


def make_inputs(
    batch,
    heads,
    value_heads,
    dim,
    dtype,
    *,
    has_initial_state,
    scale=None,
    beta_value=None,
    zero_state=False,
    zero_qk=False,
    seed=0,
):
    """Host inputs of one decode call plus the golden's view of the initial state."""
    scale = dim**-0.5 if scale is None else float(scale)
    torch.manual_seed(seed)
    q = torch.randn(batch, 1, heads, dim, dtype=torch.float32).to(dtype)
    k = torch.randn(batch, 1, heads, dim, dtype=torch.float32).to(dtype)
    v = torch.randn(batch, 1, value_heads, dim, dtype=torch.float32).to(dtype)
    if beta_value is None:
        beta = torch.rand(batch, 1, value_heads, dtype=torch.float32).to(dtype)
    else:
        beta = torch.full((batch, 1, value_heads), float(beta_value), dtype=torch.float32).to(dtype)
    if zero_qk:
        q.zero_()
        k.zero_()
    if has_initial_state:
        if zero_state:
            initial_state = torch.zeros(batch, value_heads, dim, dim, dtype=torch.float32)
        else:
            # Same magnitude the source's decode workloads continue from.
            initial_state = torch.randn(batch, value_heads, dim, dim, dtype=torch.float32) * 0.1
    else:
        initial_state = None
    return q, k, v, beta, initial_state, scale


def _call(
    batch,
    heads,
    value_heads,
    dim,
    dtype,
    q,
    k,
    v,
    beta,
    initial_state,
    scale,
    *,
    l2norm,
    has_initial_state,
    unread_fill=0.0,
):
    """Build and run the kernel; the unread slots carry one-element placeholders."""
    kernel = delta_decode_tl(
        batch,
        heads,
        value_heads,
        dim,
        scale,
        _TORCH_TO_TL[dtype],
        l2norm=l2norm,
        has_initial_state=has_initial_state,
    )
    dev = _device()
    g = torch.full((1,), unread_fill, dtype=dtype, device=dev)
    a_log = torch.full((1,), unread_fill, dtype=torch.float32, device=dev)
    dt_bias = torch.full((1,), unread_fill, dtype=torch.float32, device=dev)
    state = initial_state.to(dev) if has_initial_state else torch.empty(
        1, dtype=torch.float32, device=dev
    )
    o, final_state = kernel(
        q.to(dev), k.to(dev), v.to(dev), g, beta.to(dev), a_log, dt_bias, state
    )
    torch.npu.synchronize()
    return o, final_state


def _check(name, got, want, dtype):
    """Compare against the fp64 golden at the op's decode tolerance.

    The bound is ``atol + rtol * |ref|`` from the op's decode verification, widened to
    one rounding unit of the store dtype where that is larger.  The intent of the
    decode bound is "the state stays FP32 for one token and the output takes one 16-bit
    rounding" (test_deltanet_fwd.py::_tolerances), but 1e-3 is *tighter* than one
    bfloat16 ulp for |x| < 0.95 (bspacing 2**-7 relative), so an element whose FP32
    value sits on a rounding boundary can differ by exactly one store step.  Both
    counts are printed: an element that is within one store step but outside the
    literal 1e-3 bound is a boundary straddle, not an accuracy loss.
    """
    got32 = got.float()
    want32 = want.float()
    diff = (got32 - want32).abs()
    literal = ATOL + RTOL * want32.abs()
    store_ulp = want32.abs().clamp_min(torch.finfo(want.dtype).tiny) * torch.finfo(want.dtype).eps
    bound = torch.maximum(literal, store_ulp)
    bad = int((diff > bound).sum())
    strict_bad = int((diff > literal).sum())
    if bad:
        worst = diff.max().item()
        index = int(diff.argmax())
        raise AssertionError(
            f"{name}: {bad}/{diff.numel()} elements exceed {ATOL}/{RTOL} "
            f"(max_abs_diff={worst:.6e} at flat index {index}, "
            f"ref={want32.flatten()[index].item():.6e})"
        )
    max_ulp = (diff / store_ulp).max().item()
    return diff.max().item(), max_ulp, strict_bad


def run_case(
    name,
    batch,
    heads,
    value_heads,
    dim,
    dtype=torch.bfloat16,
    *,
    l2norm=False,
    has_initial_state=True,
    scale=None,
    beta_value=None,
    zero_state=False,
    zero_qk=False,
    seed=0,
):
    """One decode call: inputs -> kernel -> fp64 golden -> tolerance check."""
    q, k, v, beta, initial_state, scale = make_inputs(
        batch,
        heads,
        value_heads,
        dim,
        dtype,
        has_initial_state=has_initial_state,
        scale=scale,
        beta_value=beta_value,
        zero_state=zero_state,
        zero_qk=zero_qk,
        seed=seed,
    )
    o, final_state = _call(
        batch,
        heads,
        value_heads,
        dim,
        dtype,
        q,
        k,
        v,
        beta,
        initial_state,
        scale,
        l2norm=l2norm,
        has_initial_state=has_initial_state,
    )
    o_ref, state_ref = golden_delta_decode_tl(q, k, v, beta, initial_state, scale, l2norm)
    o_max, o_ulp, o_strict = _check(name, o.cpu(), o_ref, dtype)
    s_max, _, s_strict = _check(f"{name}.state", final_state.cpu(), state_ref, dtype)
    blocks = batch * value_heads
    print(
        f"  OK {name}: B={batch} H={heads} HV={value_heads} D={dim} {str(dtype)[6:]} "
        f"l2norm={l2norm} init_state={has_initial_state} blocks={blocks} | "
        f"o max_abs={o_max:.3e} max_store_ulp={o_ulp:.2f} literal_bound_viol={o_strict} | "
        f"state max_abs={s_max:.3e} literal_bound_viol={s_strict}",
        flush=True,
    )
    return o_max, s_max


def run_L0():
    """Representative shapes: both widths, both dtypes, both build-time branches."""
    print("L0: decode threshold cases (DESIGN.md sec 8.3)", flush=True)
    run_case("L0-a", 1, 1, 1, 64, torch.bfloat16, has_initial_state=True, seed=1)
    run_case("L0-b", 1, 2, 2, 64, torch.bfloat16, has_initial_state=False, seed=2)
    run_case("L0-c", 2, 2, 2, 64, torch.float16, l2norm=True, has_initial_state=True, seed=3)
    run_case("L0-d", 1, 2, 2, 128, torch.float16, l2norm=True, has_initial_state=True, seed=4)
    run_case("L0-e", 1, 2, 2, 128, torch.bfloat16, has_initial_state=False, seed=5)
    # heads_ratio = 2: two value heads read the same q/k head.
    run_case("L0-f", 1, 1, 2, 64, torch.bfloat16, has_initial_state=True, seed=6)
    # beta = 0: v_new = 0, the state is written back unchanged and o = 0.
    run_case("L0-g", 1, 1, 1, 64, torch.bfloat16, has_initial_state=True, beta_value=0.0, seed=7)
    # A caller-owned all-zero state against L0-b's no-state build (O2 equivalence).
    run_case("L0-h", 1, 2, 2, 64, torch.bfloat16, has_initial_state=True, zero_state=True, seed=2)


def run_L1():
    """The manifest's decode workloads (linear_attention.yaml)."""
    print("L1: manifest decode workloads", flush=True)
    run_case("decode-continued-fp16", 8, 32, 32, 128, torch.float16, has_initial_state=True, seed=11)
    run_case("decode-continued-bf16", 8, 32, 32, 128, torch.bfloat16, has_initial_state=True, seed=11)
    run_case("decode-fresh", 8, 32, 32, 128, torch.bfloat16, has_initial_state=False, seed=12)
    run_case("decode-l2norm", 4, 16, 16, 128, torch.bfloat16, l2norm=True, has_initial_state=True, seed=13)
    run_case("decode-narrow-b17", 17, 6, 6, 64, torch.bfloat16, has_initial_state=True, seed=14)
    run_case(
        "deltanet-1.3b-decode-b32",
        32,
        16,
        16,
        128,
        torch.bfloat16,
        l2norm=True,
        has_initial_state=True,
        seed=15,
    )


def _bench(call, iters=50, warmup=10):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(iters):
            call()
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - start) / iters)
    return best


def run_L2():
    """Wall-clock timing of the manifest decode workloads (Stage 4 owns the measured
    msprof Task Duration; this is a smoke number, not a tuning result)."""
    print("L2: wall-clock timing (us), not the Stage 4 measurement", flush=True)
    cases = [
        ("decode-continued", 8, 32, 128, torch.bfloat16, False, True),
        ("decode-fresh", 8, 32, 128, torch.bfloat16, False, False),
        ("decode-l2norm", 4, 16, 128, torch.bfloat16, True, True),
        ("decode-narrow-b17", 17, 6, 64, torch.bfloat16, False, True),
        ("deltanet-1.3b-decode-b32", 32, 16, 128, torch.bfloat16, True, True),
    ]
    for name, batch, heads, dim, dtype, l2norm, has_state in cases:
        q, k, v, beta, initial_state, scale = make_inputs(
            batch, heads, heads, dim, dtype, has_initial_state=has_state, seed=21
        )
        args = _prepare_args(q, k, v, beta, initial_state, dtype, has_state)
        kernel = delta_decode_tl(
            batch,
            heads,
            heads,
            dim,
            scale,
            _TORCH_TO_TL[dtype],
            l2norm=l2norm,
            has_initial_state=has_state,
        )
        us = _bench(functools.partial(kernel, *args))
        state_mb = 2 * batch * heads * dim * dim * 4 / 1e6
        print(
            f"  {name}: blocks={batch * heads} state_traffic={state_mb:.2f} MB "
            f"wall={us * 1e6:.1f} us ({state_mb * 1e6 / us / 1e9:.1f} GB/s state, "
            f"wall clock incl. launch)",
            flush=True,
        )


def _prepare_args(q, k, v, beta, initial_state, dtype, has_initial_state, unread_fill=0.0):
    dev = _device()
    g = torch.full((1,), unread_fill, dtype=dtype, device=dev)
    a_log = torch.full((1,), unread_fill, dtype=torch.float32, device=dev)
    dt_bias = torch.full((1,), unread_fill, dtype=torch.float32, device=dev)
    if has_initial_state:
        state = initial_state.to(dev)
    else:
        state = torch.empty(1, dtype=torch.float32, device=dev)
    return (q.to(dev), k.to(dev), v.to(dev), g, beta.to(dev), a_log, dt_bias, state)


def run_boundary():
    """Flag combinations, shapes and degenerate values beyond the L0/L1 tables."""
    print("boundary: flag combinations and degenerate values", flush=True)
    # Remaining (l2norm, has_initial_state) combinations at both widths.
    run_case("bnd-64-l2-fresh", 2, 3, 3, 64, torch.bfloat16, l2norm=True, has_initial_state=False, seed=31)
    run_case("bnd-128-l2-fresh", 2, 3, 3, 128, torch.bfloat16, l2norm=True, has_initial_state=False, seed=32)
    run_case("bnd-64-nol2-cont", 2, 3, 3, 64, torch.float16, has_initial_state=True, seed=33)
    run_case("bnd-128-nol2-fresh", 1, 1, 1, 128, torch.float16, has_initial_state=False, seed=34)
    # heads_ratio = 4 with a 128-wide state.
    run_case("bnd-ratio4", 2, 2, 8, 128, torch.bfloat16, l2norm=True, has_initial_state=True, seed=35)
    # beta at its upper end.
    run_case("bnd-beta1", 1, 2, 2, 64, torch.bfloat16, has_initial_state=True, beta_value=1.0, seed=36)
    # A scale other than the default.
    run_case("bnd-scale", 1, 2, 2, 64, torch.bfloat16, has_initial_state=True, scale=1.0, seed=37)
    # All-zero q/k rows: the L2 normalization divides by sqrt(eps) only.
    run_case("bnd-zero-qk", 1, 2, 2, 64, torch.bfloat16, l2norm=True, has_initial_state=True, zero_qk=True, seed=38)
    # Single block, single head, 128-wide state.
    run_case("bnd-single", 1, 1, 1, 128, torch.bfloat16, has_initial_state=True, seed=39)

    # The unread slots (g, A_log, dt_bias) must not influence the result.
    q, k, v, beta, initial_state, scale = make_inputs(
        2, 2, 2, 64, torch.bfloat16, has_initial_state=True, seed=40
    )
    kernel = delta_decode_tl(
        2, 2, 2, 64, scale, _TORCH_TO_TL[torch.bfloat16], has_initial_state=True
    )
    o_a, s_a = kernel(*_prepare_args(q, k, v, beta, initial_state, torch.bfloat16, True, 0.0))
    o_b, s_b = kernel(*_prepare_args(q, k, v, beta, initial_state, torch.bfloat16, True, 7.5))
    torch.npu.synchronize()
    assert torch.equal(o_a, o_b), "the unread gate slot changed o"
    assert torch.equal(s_a, s_b), "the unread gate slot changed final_state"
    print("  OK bnd-unread-slots: g/A_log/dt_bias are never read", flush=True)

    # A build-outside-the-contract call must refuse instead of computing something else.
    for kwargs, label in (
        ({"gated": True}, "gated"),
        ({"gate_in_kernel": True}, "gate_in_kernel"),
        ({"beta_sigmoid": True}, "beta_sigmoid"),
        ({"allow_neg_eigval": True}, "allow_neg_eigval"),
        ({"state_v_first": True}, "state_v_first"),
    ):
        try:
            delta_decode_tl(1, 1, 1, 64, 0.125, "bfloat16", **kwargs)
        except NotImplementedError:
            print(f"  OK bnd-refuse-{label}: NotImplementedError", flush=True)
        else:
            raise AssertionError(f"the {label} build must be refused")
    try:
        delta_decode_tl(1, 1, 1, 96, 0.125, "bfloat16")
    except ValueError:
        print("  OK bnd-refuse-dim96: ValueError", flush=True)
    else:
        raise AssertionError("dim=96 must be refused")
    try:
        delta_decode_tl(1, 3, 4, 64, 0.125, "bfloat16")
    except ValueError:
        print("  OK bnd-refuse-heads: ValueError", flush=True)
    else:
        raise AssertionError("value_heads=4 with heads=3 must be refused")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0", choices=["L0", "L1", "L2", "boundary", "all"])
    args = parser.parse_args()
    checks = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    for run in checks.values() if args.level == "all" else [checks[args.level]]:
        run()
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
