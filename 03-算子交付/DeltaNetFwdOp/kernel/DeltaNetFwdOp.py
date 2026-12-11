"""DeltaNetFwdOp -- Stage 4 tuned entry (Ascend950PR_9579, Cube/Vector).

The op is the ungated delta-rule inference forward on ``[B, T, H, D]``: one call
serves equal-length prefill, packed-varlen prefill and single-token decode, with an
optional caller-owned FP32 state and optional in-kernel Q/K L2 normalization.

This file is the Stage 4 deliverable entry.  The tuned programs themselves are the
drop-in builders next to the Stage 3 package
(``tileops/kernels/linear_attention/deltanet_fwd/deltanet_fwd_kernel/perf_opt/``,
same factory signatures); the wrapper's perf_opt import block selects them.  This
entry installs exactly those modules into the wrapper, and carries the op's torch
golden plus the layered checks (L0 op correctness, L1 kernel cross-check, L2 timing,
boundary shapes).

What round 8 (``examples/deltanet_fwd_opt_r8``) changed -- three modules, all measured
with the task's union protocol in a paired same-window sweep (18 tune workloads, one leg per
process, 3 samples, medians; see ``examples/deltanet_fwd_opt_r8/perf_opt/opt_log.md`` and
``perf_records.jsonl``):

- ``_build_prepare_h_kernel.py`` -- **two independent chains inside one block.** The
  ``[S | M]`` fusion is cut into two 64-wide chains that share the L0A operands and are
  issued C0, C1, C0, C1, so the AIV epilogue of one half overlaps the Cube unit of the
  other. Byte-neutral (L1/L0A/L0B/L0C/UB unchanged), ``T.gemm`` 3 -> 5. Measured
  **1.096x** on the kernel over the campaign (``prefill-4k`` 896 -> 799 us) and 1.024x on
  the op path of the workloads that run it;
- ``_build_partition_states_kernel.py`` -- the same split of the ``[H | M]`` fusion
  (4 -> 6 ``T.gemm``, byte-neutral): **1.070x** on the kernel (``prefill-16k`` 443.7 ->
  419.3 us);
- ``_build_prefill_fwd_kernel.py`` -- **L0C accumulator fusion**: ``o = Q~ S + tril(P) Vd``
  and ``Vd = U - W S`` now accumulate in one L0C each (``clear_accum=False``, with ``W``
  negated on its way back to L0A), removing two L0C buffers, two UB buffers and three
  hand-offs. Emission identical to the previous build on every module-L0 case; **1.026x**
  on the kernel.

Round 8 also measured the block-solve's 16-bit Cube inverse (``prod (I - L^(2^k))``) and
rejected it: 167-3171 elements leave the op's own tolerance band (see
``perf_opt/perf_feedback.md``). The block-solve and ``gdr`` bytes are round 7's.

What round 7 (``examples/deltanet_fwd_opt_r7``) changed -- one module,
``_prefill_blocksolve_A_bthd_tl.py``, measured with the task's union protocol (see
``examples/deltanet_fwd_opt_r7/perf_opt/opt_log.md``, ``ELEM_BUDGET.md``,
``perf_records.jsonl``):

- **power-of-two Gram tiles.** The 16x48 Gram row block of round 6 made the backend
  flatten the tile onto 128 lanes with an integer ``/ 3`` and ``% 24`` in the *inner*
  address arithmetic (384 div/mod per block, 6 per ``dd`` step).  It is now a 16x32 and a
  16x16 block: same element count, same ascending ``dd`` accumulation order, **bitwise
  identical output**, and the addressing is masks only.  Measured -7.5 % on the block-solve
  kernel;
- **the ``G`` init pass is gone.** ``G`` is written only where it is read (the ten lower
  16x16 blocks) and the ``L = strict_lower(beta*G)`` pass is a guarded statement instead of
  an ``if_then_else``, so the upper triangle never has to be cleared first.  Measured a
  further -0.8 % on the whole op;
- the inverse stays round 6's blocked-32 form.  Round 7 measured that its k-loops must stay
  *outside* the output-parallel region on this toolchain (moving them inside costs 40 % --
  ``ELEM_BUDGET.md`` §7), and that a per-lane column-register form of the diagonal sweep is
  either rejected by layout inference (``alloc_fragment``) or numerically wrong
  (``alloc_shared``);
- everything else is the round-6 package: the blocked-32 inverse, the fused 4x-unrolled
  Gram loop, the 128-wide chunk walk and the 64-wide prefill / partition-state chains on the
  Cube unit, ``prepare_h``'s three per-chunk products on the Cube unit.

Rounds 1-5 of the campaign are ``examples/deltanet_fwd_opt/`` (row-block widths),
``examples/deltanet_fwd_opt_r2/`` (128-wide widths + the Cube step probe),
``examples/deltanet_fwd_opt_r3/`` (64-wide chunk step and partition states on Cube),
``examples/deltanet_fwd_opt_r4/`` (engine-level attribution + the 128-wide chunk walk on
Cube), ``examples/deltanet_fwd_opt_r5/`` (``prepare_h`` and the dense 128-wide body on Cube)
``examples/deltanet_fwd_opt_r6/`` (the blocked-32 inverse) and
``examples/deltanet_fwd_opt_r7/`` (the block-solve's statement diet).

The one ``@T.prim_func`` in this file is the independent single-token check kernel
``_build_delta_step_kernel``: it re-derives one decode step from the recurrence
definition with a formulation that shares no code with ``delta_decode_tl``, and L1
compares both against the torch golden.

Usage (from the task directory, with the platform environment active):

    python3 perf_opt/DeltaNetFwdOp.py --level L0
    python3 perf_opt/DeltaNetFwdOp.py --level all
"""

import argparse
import os
import sys

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

_HERE = os.path.dirname(os.path.abspath(__file__))
_TILEOPS = os.path.abspath(os.path.join(_HERE, "..", "..", "TileOPs"))
if _TILEOPS not in sys.path:
    sys.path.insert(0, _TILEOPS)

TUNED_PACKAGE = "tileops.kernels.linear_attention.deltanet_fwd.deltanet_fwd_kernel.perf_opt"
WRAPPER_PACKAGE = "tileops.kernels.linear_attention.deltanet_fwd.deltanet_fwd_kernel"

# The factory names the wrapper resolves at build time (its perf_opt import block).
TUNED_NAMES = (
    "_build_fused_chunk_gdr_fwd_kernel",
    "_build_partition_states_kernel",
    "_build_prefill_fwd_kernel",
    "_build_prepare_h_kernel",
    "_partition_scan_kernel",
    "_prefill_blocksolve_A_bthd_tl",
    "chunk_prepare_program",
    "chunk_scan_program",
    "delta_decode_tl",
)

L2NORM_EPS = 1e-6


# ---------------------------------------------------------------------------
# The op contract as a torch golden (authority: the recurrence, not the GPU output)
# ---------------------------------------------------------------------------


def golden_deltanet_fwd(
    q,
    k,
    v,
    beta,
    initial_state=None,
    cu_seqlens_cpu=None,
    *,
    scale=None,
    l2norm=False,
):
    """Ungated delta-rule inference in plain torch (BTHD in, BTHD out).

    Per token: ``old = k^T S``, ``u = beta * (v - old)``, ``o = scale q^T S +
    (scale q.k) u``, ``S += k u^T``.  A packed call walks ``cu_seqlens_cpu``'s row
    lengths with one FP32 state each, as the op does.
    """
    batch, seq_len, heads, dim_k = q.shape
    dim_v = v.shape[-1]
    out_dtype = q.dtype
    scale = dim_k**-0.5 if scale is None else scale

    q32, k32, v32, beta32 = q.float(), k.float(), v.float(), beta.float()
    if l2norm:
        q32 = q32 * torch.rsqrt(q32.pow(2).sum(-1, keepdim=True) + L2NORM_EPS)
        k32 = k32 * torch.rsqrt(k32.pow(2).sum(-1, keepdim=True) + L2NORM_EPS)
    q32 = q32 * scale

    if cu_seqlens_cpu is None:
        lengths = [seq_len] * batch
        sequences = batch
    else:
        offsets = [int(value) for value in cu_seqlens_cpu]
        lengths = [end - start for start, end in zip(offsets[:-1], offsets[1:])]
        sequences = len(lengths)

    if initial_state is None:
        state = torch.zeros(sequences, heads, dim_k, dim_v, dtype=torch.float32, device=q.device)
    else:
        state = initial_state.to(torch.float32).clone()

    q32 = q32.reshape(-1, heads, dim_k)
    k32 = k32.reshape(-1, heads, dim_k)
    v32 = v32.reshape(-1, heads, dim_v)
    beta32 = beta32.reshape(-1, heads)
    out_shape = q.shape[:-1] + (dim_v,)
    o = torch.empty((q32.shape[0], heads, dim_v), dtype=torch.float32, device=q.device)
    token0 = 0
    for index, length in enumerate(lengths):
        current = state[index].clone()
        for step in range(length):
            row = token0 + step
            q_t, k_t, v_t, beta_t = q32[row], k32[row], v32[row], beta32[row]
            old = torch.einsum("hk,hkv->hv", k_t, current)
            u = beta_t.unsqueeze(-1) * (v_t - old)
            inter = torch.einsum("hk,hkv->hv", q_t, current)
            intra = (q_t * k_t).sum(-1, keepdim=True) * u
            o[row] = inter + intra
            current = current + k_t.unsqueeze(-1) * u.unsqueeze(-2)
        state[index] = current
        token0 += length
    return o.to(out_dtype).reshape(out_shape), state


def golden_delta_step(q, k, v, beta, state, scale):
    """One decode step of the same recurrence, in torch, for the inline check kernel.

    ``q/k/v`` arrive as ``[B, 1, H, D]`` (the op's token-major layout) and the state as
    ``[B, H, D, D]`` FP32.
    """
    q32 = q.float().squeeze(1) * scale
    k32 = k.float().squeeze(1)
    v32 = v.float().squeeze(1)
    old = torch.einsum("bhk,bhkv->bhv", k32, state)
    u = beta.float().squeeze(1).unsqueeze(-1) * (v32 - old)
    inter = torch.einsum("bhk,bhkv->bhv", q32, state)
    intra = (q32 * k32).sum(-1, keepdim=True) * u
    o = (inter + intra).unsqueeze(1).to(q.dtype)
    final_state = state + k32.unsqueeze(-1) * u.unsqueeze(-2)
    return o, final_state


# ---------------------------------------------------------------------------
# The inline Ascend kernel: one delta-rule decode step, written from the definition
# ---------------------------------------------------------------------------


def _build_delta_step_kernel(batch, heads, dim, scale, dtype="bfloat16"):
    """Build the single-token step kernel (one block per (batch, head), lanes along V).

    Formulation, deliberately different from ``delta_decode_tl``: the two contractions
    (``k^T S`` and ``q^T S``) run in one sweep over the key axis before the state
    moves, ``q.k`` comes from the dialect's reducer, and the update is a second sweep.
    """
    if dim not in (64, 128):
        raise ValueError(f"the step kernel serves K == V in (64, 128), got {dim}")
    d = dim
    unroll = 8 if d == 128 else 4
    lanes = min(128, d)
    scale_value = float(scale)

    @T.prim_func
    def delta_step(
        q: T.Tensor((batch, 1, heads, d), dtype),
        k: T.Tensor((batch, 1, heads, d), dtype),
        v: T.Tensor((batch, 1, heads, d), dtype),
        beta: T.Tensor((batch, 1, heads), dtype),
        state: T.Tensor((batch, heads, d, d), "float32"),
        o: T.Tensor((batch, 1, heads, d), dtype),
        final_state: T.Tensor((batch, heads, d, d), "float32"),
    ):
        with T.Kernel(batch * heads) as bx:
            b = bx // heads
            h = bx % heads

            s_ub = T.alloc_shared((d, d), "float32")
            q_h = T.alloc_shared((d,), dtype)
            k_h = T.alloc_shared((d,), dtype)
            v_h = T.alloc_shared((d,), dtype)
            o_h = T.alloc_shared((d,), dtype)
            b_h = T.alloc_shared((1,), dtype)
            q_ub = T.alloc_shared((d,), "float32")
            k_ub = T.alloc_shared((d,), "float32")
            v_ub = T.alloc_shared((d,), "float32")
            u_ub = T.alloc_shared((d,), "float32")
            f = T.alloc_shared((4,), "float32")

            T.copy(q[b, 0, h, :], q_h)
            T.copy(k[b, 0, h, :], k_h)
            T.copy(v[b, 0, h, :], v_h)
            T.copy(beta[b, 0, h : h + 1], b_h)
            T.copy(state[b, h, :, :], s_ub)

            with T.SimtVF(threads=lanes):
                accu = T.alloc_fragment((d,), "float32")  # k^T S
                acco = T.alloc_fragment((d,), "float32")  # q^T S
                rqk = T.alloc_reducer((1,), "float32", op="sum")
                qk = T.alloc_fragment((1,), "float32")
                for i in T.Parallel(d):
                    q_ub[i] = T.cast(q_h[i], "float32") * T.float32(scale_value)
                    k_ub[i] = T.cast(k_h[i], "float32")
                    v_ub[i] = T.cast(v_h[i], "float32")
                for one in T.Parallel(1):
                    f[0] = T.cast(b_h[0], "float32")
                T.reducer_init(rqk)
                for i in T.Parallel(d):
                    T.reducer_update(rqk[0], q_ub[i] * k_ub[i])
                T.finalize_reducer(rqk, qk)
                for one in T.Parallel(1):
                    f[1] = qk[0]  # scale * (q . k)
                for i in T.Parallel(d):
                    accu[i] = T.float32(0)
                    acco[i] = T.float32(0)
                # Both contractions read the *starting* state, so they share one sweep.
                for k0 in T.serial(d // unroll):
                    for u in T.serial(unroll):
                        for i in T.Parallel(d):
                            accu[i] = accu[i] + k_ub[k0 * unroll + u] * s_ub[k0 * unroll + u, i]
                            acco[i] = acco[i] + q_ub[k0 * unroll + u] * s_ub[k0 * unroll + u, i]
                for i in T.Parallel(d):
                    u_ub[i] = f[0] * (v_ub[i] - accu[i])
                for i in T.Parallel(d):
                    o_h[i] = T.cast(acco[i] + f[1] * u_ub[i], dtype)
                for k0 in T.serial(d // unroll):
                    for u in T.serial(unroll):
                        for i in T.Parallel(d):
                            s_ub[k0 * unroll + u, i] = (
                                s_ub[k0 * unroll + u, i] + k_ub[k0 * unroll + u] * u_ub[i]
                            )
            T.copy(o_h, o[b, 0, h, :])
            T.copy(s_ub, final_state[b, h, :, :])

    return tilelang.compile(delta_step, target="ascend", out_idx=[])


# ---------------------------------------------------------------------------
# Installing the tuned drop-in builders (exactly what the wrapper switch does)
# ---------------------------------------------------------------------------


def install_tuned_builders():
    """Bind every factory the wrapper calls to the Stage 4 tuned module."""
    import importlib

    wrapper = importlib.import_module(
        "tileops.kernels.linear_attention.deltanet_fwd.deltanet_fwd"
    )
    tuned = importlib.import_module(TUNED_PACKAGE)
    for name in TUNED_NAMES:
        setattr(wrapper, name, getattr(tuned, name))
    return wrapper


def make_op(use_qk_l2norm_in_kernel=False):
    """A DeltaNetFwdOp whose programs are the tuned ones."""
    install_tuned_builders()
    from tileops.ops.linear_attention.deltanet_fwd import DeltaNetFwdOp

    return DeltaNetFwdOp(use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)


# ---------------------------------------------------------------------------
# Shared check helper
# ---------------------------------------------------------------------------


def _tolerances(dtype, decode):
    """(o atol, o rtol, state atol) -- the op test's bounds (tests/ops/test_deltanet_fwd.py)."""
    if decode:
        return 1e-3, 1e-3, 1e-3
    if dtype == torch.float16:
        return 1e-3, 1e-3, 3e-3
    return 1.6e-2, 1.6e-2, 1.6e-2


def _case_inputs(batch, seq_len, heads, dim, dtype, sequence_lengths, l2norm, has_state, seed):
    from tileops.workloads.linear_attention import DeltaNetFwdWorkload

    torch.manual_seed(seed)
    workload = DeltaNetFwdWorkload(
        batch,
        seq_len,
        heads,
        dim,
        dtype,
        sequence_lengths=sequence_lengths,
        l2norm=l2norm,
        has_initial_state=has_state,
    )
    return workload.gen_inputs()


def check_case(name, batch, seq_len, heads, dim, dtype, sequence_lengths=None, l2norm=False,
               has_state=True, scale=None, seed=2163):
    """Run the tuned op on one case and compare against the torch golden."""
    inputs = _case_inputs(
        batch, seq_len, heads, dim, dtype, sequence_lengths, l2norm, has_state, seed
    )
    q, k, v, beta = inputs[0], inputs[1], inputs[2], inputs[3]
    state = inputs[4]
    packed = len(inputs) > 5
    cu = inputs[5] if packed else None
    cu_cpu = inputs[6] if packed else None
    op = make_op(use_qk_l2norm_in_kernel=l2norm)
    got_o, got_s = op(q, k, v, beta, state, cu, cu_cpu)
    torch.npu.synchronize()
    want_o, want_s = golden_deltanet_fwd(
        q, k, v, beta, state, cu_cpu, scale=scale, l2norm=l2norm
    )
    decode = bool(q.shape[1] == 1)
    atol, rtol, state_atol = _tolerances(dtype, decode)
    do = (got_o.float() - want_o.float()).abs()
    ds = (got_s.float() - want_s.float()).abs()
    ok_o = bool(torch.all(do <= atol + rtol * want_o.float().abs()))
    ok_s = bool(torch.all(ds <= state_atol + rtol * want_s.float().abs()))
    print(
        f"  {name:<28} o max_abs={do.max().item():.3e} {'PASS' if ok_o else 'FAIL'}   "
        f"state max_abs={ds.max().item():.3e} {'PASS' if ok_s else 'FAIL'}",
        flush=True,
    )
    return ok_o and ok_s


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------


def run_L0():
    """Op correctness on the shapes the three regions serve (gate level)."""
    cases = [
        ("smoke-bf16", 2, 128, 4, 64, torch.bfloat16, None, False, False),
        ("smoke-fp16", 2, 128, 4, 64, torch.float16, None, False, False),
        ("prefill-2k-bf16", 2, 512, 4, 64, torch.bfloat16, None, False, True),
        ("prefill-wide-128", 1, 256, 16, 128, torch.bfloat16, None, False, True),
        ("prefill-l2norm", 1, 256, 16, 128, torch.bfloat16, None, True, True),
        ("row-not-whole-chunk", 2, 100, 4, 64, torch.bfloat16, None, False, True),
        ("packed-ragged", 1, 0, 16, 128, torch.bfloat16, (1, 63, 100, 192), False, False),
        ("decode-bf16", 8, 1, 32, 128, torch.bfloat16, None, False, True),
        ("decode-l2norm", 4, 1, 16, 128, torch.bfloat16, None, True, True),
        ("decode-64", 3, 1, 4, 64, torch.bfloat16, None, False, False),
        ("continue-257", 1, 257, 16, 128, torch.bfloat16, None, True, True),
    ]
    ok = 0
    for name, b, s, h, d, dt, seqs, l2, st in cases:
        ok += bool(check_case(name, b, s, h, d, dt, seqs, l2, st))
    print(f"  L0 {ok}/{len(cases)} cases pass", flush=True)
    return ok == len(cases)


def run_L1():
    """Kernel-level cross-check: the inline step kernel and the tuned decode program.

    Both are compared against ``golden_delta_step`` on two tiny calls, so the tuned
    decode region is checked against an implementation that shares no code with it.
    """
    ok = 0
    total = 0
    tuned = install_tuned_builders()
    for batch, heads, dim in ((3, 2, 64), (2, 4, 128)):
        total += 1
        torch.manual_seed(7)
        q = (torch.randn(batch, 1, heads, dim, dtype=torch.bfloat16, device="npu") * 0.1)
        k = (torch.randn(batch, 1, heads, dim, dtype=torch.bfloat16, device="npu") * 0.1)
        v = (torch.randn(batch, 1, heads, dim, dtype=torch.bfloat16, device="npu") * 0.1)
        beta = (torch.rand(batch, 1, heads, dtype=torch.bfloat16, device="npu") * 0.5)
        state = torch.randn(batch, heads, dim, dim, dtype=torch.float32, device="npu") * 0.01
        scale = dim**-0.5
        inline = _build_delta_step_kernel(batch, heads, dim, scale)
        o_i = torch.empty(batch, 1, heads, dim, dtype=torch.bfloat16, device="npu")
        s_i = torch.empty(batch, heads, dim, dim, dtype=torch.float32, device="npu")
        inline(q, k, v, beta, state.clone(), o_i, s_i)
        torch.npu.synchronize()
        want_o, want_s = golden_delta_step(q, k, v, beta, state, scale)
        do = (o_i.float() - want_o.float()).abs().max().item()
        ds = (s_i - want_s).abs().max().item()
        good_inline = do <= 1e-3 and ds <= 1e-3
        ok += bool(good_inline)
        print(
            f"  inline-step b{batch} h{heads} d{dim}: o max_abs={do:.3e} "
            f"state max_abs={ds:.3e} {'PASS' if good_inline else 'FAIL'}",
            flush=True,
        )

        total += 1
        program = tuned.delta_decode_tl(
            batch,
            heads,
            heads,
            dim,
            scale,
            "bfloat16",
            gated=False,
            gate_in_kernel=False,
            beta_sigmoid=False,
            allow_neg_eigval=False,
            l2norm=False,
            has_initial_state=True,
            state_v_first=False,
        )
        unread16 = torch.empty(1, dtype=torch.bfloat16, device="npu")
        unread32 = torch.empty(1, dtype=torch.float32, device="npu")
        # The decode program allocates its two outputs itself (out_idx=[-2, -1]).
        o_d, s_d = program(q, k, v, unread16, beta, unread32, unread32, state.clone())
        torch.npu.synchronize()
        do2 = (o_d.float() - want_o.float()).abs().max().item()
        ds2 = (s_d - want_s).abs().max().item()
        good_decode = do2 <= 1e-3 and ds2 <= 1e-3
        ok += bool(good_decode)
        print(
            f"  tuned-decode b{batch} h{heads} d{dim}: o max_abs={do2:.3e} "
            f"state max_abs={ds2:.3e} {'PASS' if good_decode else 'FAIL'}",
            flush=True,
        )
    print(f"  L1 {ok}/{total} kernel checks pass", flush=True)
    return ok == total


def run_L2():
    """Timing of the tuned op per shape (informational; the task metric is the union)."""
    import time

    shapes = [
        ("prefill-2k", 2, 2048, 4, 64, torch.bfloat16, None, False, False),
        ("prefill-4k-wide", 1, 4096, 16, 128, torch.bfloat16, None, False, False),
        ("decode-fresh", 8, 1, 32, 128, torch.bfloat16, None, False, False),
    ]
    print(
        "  host-side timing only: the acceptance numbers are the union-protocol records in "
        "perf_opt/perf_records.jsonl",
        flush=True,
    )
    for name, b, s, h, d, dt, seqs, l2, st in shapes:
        inputs = _case_inputs(b, s, h, d, dt, seqs, l2, st, 2163)
        op = make_op(use_qk_l2norm_in_kernel=l2)
        for _ in range(2):
            op(*inputs)
        torch.npu.synchronize()
        start = time.perf_counter()
        repeats = 5
        for _ in range(repeats):
            op(*inputs)
        torch.npu.synchronize()
        per_call = (time.perf_counter() - start) / repeats * 1e6
        print(f"  {name:<18} {per_call:10.1f} us/call (host wall clock)", flush=True)
    return True


def run_boundary():
    """Edge shapes: tails, packed offsets, both widths, both dtypes, decode variants."""
    cases = [
        ("one-token-equal-length", 1, 1, 4, 64, torch.bfloat16, None, False, False),
        ("row-of-63", 2, 63, 4, 64, torch.bfloat16, None, False, True),
        ("row-of-65", 1, 65, 4, 64, torch.bfloat16, None, False, True),
        ("packed-with-1-token", 1, 0, 4, 64, torch.bfloat16, (1, 63, 64, 128), False, False),
        ("packed-all-ones", 1, 0, 2, 64, torch.bfloat16, (1, 1, 1, 1), False, False),
        ("wide-128-l2norm", 1, 200, 16, 128, torch.bfloat16, None, True, True),
        ("narrow-64-fp16", 2, 200, 4, 64, torch.float16, None, False, True),
        ("wide-128-row63", 2, 63, 16, 128, torch.bfloat16, None, False, True),
        ("wide-128-row65-l2", 1, 65, 16, 128, torch.bfloat16, None, True, True),
        ("decode-without-state", 5, 1, 4, 64, torch.bfloat16, None, False, False),
    ]
    ok = 0
    for name, b, s, h, d, dt, seqs, l2, st in cases:
        ok += bool(check_case(name, b, s, h, d, dt, seqs, l2, st))
    print(f"  boundary {ok}/{len(cases)} cases pass", flush=True)
    return ok == len(cases)


def main():
    parser = argparse.ArgumentParser(description="DeltaNetFwdOp Stage 4 tuned entry")
    parser.add_argument(
        "--level", default="L0", choices=["L0", "L1", "L2", "boundary", "all"]
    )
    args = parser.parse_args()
    results = {}
    if args.level in ("L0", "all"):
        print("== L0: op correctness against the torch golden", flush=True)
        results["L0"] = run_L0()
    if args.level in ("L1", "all"):
        print("== L1: kernel cross-checks", flush=True)
        results["L1"] = run_L1()
    if args.level in ("L2", "all"):
        print("== L2: timing", flush=True)
        results["L2"] = run_L2()
    if args.level in ("boundary", "all"):
        print("== boundary shapes", flush=True)
        results["boundary"] = run_boundary()
    print("== summary: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
