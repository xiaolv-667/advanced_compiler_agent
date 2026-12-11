# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""
[round-4 candidate]GLAFwdOp -- Stage 4 tuned single-file artifact (five launches, one file).

The operator is Gated Linear Attention inference forward on ``[B, T, H, K]`` /
``[B, T, H, V]`` with a caller-owned FP32 recurrent state, one equal-length prefill call
per invocation.  One call is five launches, in this order::

    g        gla_precompute_g_kernel            in-chunk cumulative sum of the log gate
    summary  _gla_fwd_h_summary_kernel          each 1024-token partition's state and decay
    scan     _gla_fwd_h0_scan_kernel            the affine scan over partitions
    a        gla_fwd_a_kernel                   the gate-scaled causal intra-chunk product
    replay   _gla_fwd_partitioned_replay_kernel each partition replayed from its state

This file carries all five kernels (each in its own ``k{n}_`` namespace, so their
private helpers cannot collide), the composite pipeline, the float64 per-token golden and
the layered checks.  Run it as::

    <python> perf_opt/GLAFwdOp.py --level L0        # contract cases
    <python> perf_opt/GLAFwdOp.py --level L1        # every manifest workload
    <python> perf_opt/GLAFwdOp.py --level all --bench

Distributed over rows: this artifact is the Stage 4 result for the modules whose kernel
bodies come from ``perf_opt``; the body of each module is reproduced verbatim below the
marker of its kernel, so the file is self-contained (only tilelang / torch / torch_npu
are imported).

Stage 4 round 3 (this file) changed three things relative to the round-2 artifact:

* the ``T.SimtVF`` thread domain of the three AIV-bound launches went from 128 to 512
  (``a``: 470.6 -> 229.7 us, ``summary``: 426.9 -> 353.7, ``replay``: 1553.5 -> 805.7 on
  prefill-16k).  128 was a hard cap inherited from the CUDA source's ``threads`` argument;
  on this toolchain the domain is a *throughput* knob (a 4096-lane statement run by 512
  threads issues 8 lanes per thread instead of 32, which hides the UB round trip of the
  contraction accumulators).  1024 is past the knee (re-measured: replay 481.4 us on
  prefill-2k against 393.9 at 512).
* ``summary`` additionally writes a per-chunk state workspace (see the note after the
  imports).  Its two declared outputs are unchanged, so ``scan`` and every contract in
  ``gla_fwd.py`` are untouched.
* ``replay`` reads that workspace instead of recomputing the ``kh^T v`` state recurrence,
  and is parallel over chunk *groups* instead of whole partitions: 2 of the 3 chunk
  contractions and 29-77 % of the idle vector cores are gone.  ``replay`` on prefill-16k
  is 805.7 us against 1553.5 us for round 2; on prefill-2k 106.1 against 513.7.

Which implementation each kernel carries is recorded in ``KERNEL_SOURCE`` below.
"""

import argparse
import functools
import math
import os
import sys
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# ---------------------------------------------------------------------------
# Stage 4 r3: per-chunk start-state workspace shared by `summary` and `replay`
# ---------------------------------------------------------------------------
# The replay kernel used to recompute the state recurrence (kh^T v) that `summary` already
# walks, and it could only be parallel over partitions because one task owned the whole
# 16-chunk chain.  `summary` now also writes each chunk's zero-partition-start state, so
# replay reads it back, folds it with the partition start state, and becomes parallel over
# chunk groups.  The workspace is not part of any kernel's public contract: it is an
# internal GM scratch allocated once per shape and threaded through the two factory
# closures (the wrapper's five-launch data flow is unchanged).
#   slot 0 .. pc-1 : zero-start state at the START of chunk j            (summary writes)
#   slot pc        : zero-start state at the END of the partition        (summary writes)
#   slot pc + 1    : decay table, row j = 2^{sum_{i<j} el_i}, row pc = end (summary writes)
_CHUNK_WS = {}


def chunk_state_ws(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks):
    """The (B, npart, H, partition_chunks + 2, K, V) fp32 state workspace for one shape."""
    npart = seq_len // (chunk_size * partition_chunks)
    key = (batch, npart, heads, dim_k, dim_v, chunk_size, partition_chunks)
    ws = _CHUNK_WS.get(key)
    if ws is None:
        ws = torch.empty((batch, npart, heads, partition_chunks + 2, dim_k, dim_v),
                         dtype=torch.float32, device="npu")
        _CHUNK_WS[key] = ws
    return ws


# ===========================================================================
# kernel 1/5: gla_precompute_g_kernel
# source: gla_precompute_g_kernel.py
# ===========================================================================
"""gla_precompute_g_kernel -- in-chunk cumulative sum of the GLA log-space gate (Ascend 950PR).

The migrated first of the five ``GLAFwdOp`` launches (GPU source ``chunk_fwd.py:21-79``):

    g_cumsum[b, c*C + t, h, d] = sum_{s=0..t} g[b, c*C + s, h, d]      t = 0..C-1, C = 64

Contract (DESIGN.md sec 0.1): 16-bit read -> strict t-increasing fp32 left fold -> one
16-bit rounding; chunks do not carry across, and there is no tail chunk because the call
contract has ``S % 64 == 0``.  The output is ``float16`` because the next three launches
(``_gla_fwd_h_summary_kernel`` / ``gla_fwd_a_kernel`` / ``_gla_fwd_partitioned_replay_kernel``)
read it as their ``gate_dtype``.

NPU algorithm (DESIGN.md sec 0.6 R1-R6, sec 5.5): one persistent block per vector core
(``grid = min(56, tasks)``) with an in-core ``T.serial`` task loop and a runtime
``if tk < tasks`` guard.  A task carries ``cb`` chunk groups x ``hg`` heads, so a single
``T.Parallel(cb, hg, K)`` statement advances ``n = cb*hg`` mutually independent scan chains
(512 lanes = 4 lanes per thread) and hides the 64-step dependency chain behind that ILP.
The fp32 running sum lives in a fragment allocated inside the VF frame (a fragment outside
it is rejected by the compiler) and every row is rounded into a 16-bit staging tile first,
because ``T.copy`` on this toolchain does not convert dtypes.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH
(platform constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1     ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1     ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0     /home/l00970450/env/tileops-l1/bin/python3 gla_precompute_g_kernel.py --level all
"""
import argparse
import functools
import time
import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu
k1_CHUNK = 64
k1_VECTOR_CORES = 56
k1_THREADS = 128
k1_UB_BYTES_PER_ELEM = 4.0625
k1_UB_RESIDENT_LIMIT = 200 * 1024
k1_UB_CAPACITY = 253952
k1_MAX_CHAINS = 8
k1_G_NUM_STAGES = 2
k1_SENTINEL = 1234.0
k1__TORCH_TO_TL = {torch.float16: 'float16', torch.bfloat16: 'bfloat16', torch.float32: 'float32'}

def k1_golden_gla_precompute_g(g, chunk_size=k1_CHUNK):
    """Chunk-local cumulative sum of ``g`` (B, S, H, K) 16-bit -> (B, S, H, K) float16.

    A strict t-increasing fp32 left fold per chunk, rounded to binary16 once at the end --
    the source's accumulation order, so the L0 comparison against it is exact.  It is
    written from the contract only: no chain interleaving, no task grouping and no reuse
    of the kernel's running-accumulator structure.
    """
    batch, seq_len, heads, dim_k = g.shape
    assert seq_len % chunk_size == 0, 'S must be a multiple of the chunk length'
    x = g.detach().to('cpu').float()
    out = torch.empty_like(x, dtype=torch.float16)
    for c in range(seq_len // chunk_size):
        lo = c * chunk_size
        acc = torch.zeros(batch, heads, dim_k, dtype=torch.float32)
        for t in range(chunk_size):
            acc = acc + x[:, lo + t]
            out[:, lo + t] = acc.to(torch.float16)
    return out

def k1_golden_gla_precompute_g_vec(g, chunk_size=k1_CHUNK):
    """Vectorised cross-check (``torch.cumsum``): its accumulation order may differ by 1 ulp."""
    batch, seq_len, heads, dim_k = g.shape
    v = g.detach().to('cpu').float().reshape(batch, seq_len // chunk_size, chunk_size, heads, dim_k)
    return v.cumsum(2).reshape(batch, seq_len, heads, dim_k).to(torch.float16)
k1_golden_gla_precompute_g_kernel = k1_golden_gla_precompute_g

def k1__pick_tile(heads, dim_k, num_chunks):
    """Greedy (hg, cb): maximise the head group (GM row width >= 512 B), then the chains.

    ``hg`` must divide ``heads`` and ``hg * dim_k >= 256`` elements, otherwise a strided
    row is narrower than one 512 B line; ``cb`` must divide ``num_chunks`` and the task
    must stay inside the UB residency bound.  A shape that admits neither falls back to
    (1, 1) -- correct, just bandwidth-wasteful (outside the manifest contract).
    """
    best = None
    for hg in range(1, min(k1_MAX_CHAINS, heads) + 1):
        if heads % hg or hg * dim_k < 256:
            continue
        for cb in range(1, k1_MAX_CHAINS // hg + 1):
            if num_chunks % cb:
                continue
            if k1_CHUNK * cb * (hg * dim_k) * k1_UB_BYTES_PER_ELEM > k1_UB_RESIDENT_LIMIT:
                continue
            if best is None or (hg, cb) > best:
                best = (hg, cb)
    return best if best is not None else (1, 1)

def k1__plan(batch, seq_len, heads, dim_k, chunk_size):
    """Task decomposition and split-core numbers for one shape (DESIGN.md sec 5.5)."""
    if chunk_size != k1_CHUNK:
        raise ValueError(f'chunk_size must be {k1_CHUNK} (the gate contract), got {chunk_size}')
    if seq_len % chunk_size:
        raise ValueError(f'seq_len={seq_len} must be a multiple of chunk_size={chunk_size}')
    if heads < 1 or dim_k < 1 or batch < 1:
        raise ValueError(f'invalid shape B={batch} H={heads} K={dim_k}')
    num_chunks = seq_len // chunk_size
    hg, cb = k1__pick_tile(heads, dim_k, num_chunks)
    rows = cb * chunk_size
    resident = 2 * rows * hg * dim_k * 2
    if resident > k1_UB_CAPACITY:
        raise ValueError(f'UB residency {resident} B exceeds {k1_UB_CAPACITY} B for H={heads} K={dim_k} (hg={hg}, cb={cb})')
    nhg = heads // hg
    ncg = num_chunks // cb
    tasks = batch * nhg * ncg
    grid = min(k1_VECTOR_CORES, tasks)
    tpc = (tasks + grid - 1) // grid
    return {'hg': hg, 'cb': cb, 'rows': rows, 'lanes': cb * hg * dim_k, 'nhg': nhg, 'ncg': ncg, 'tasks': tasks, 'grid': grid, 'tpc': tpc, 'resident': resident}

def k1__make_main(batch, seq_len, heads, dim_k, chunk_size, dtype, output_dtype):
    """The traced program: DESIGN.md sec 6.2 verbatim, with the plan's (hg, cb)."""
    plan = k1__plan(batch, seq_len, heads, dim_k, chunk_size)
    hg, cb = (plan['hg'], plan['cb'])
    rows, nhg, ncg = (plan['rows'], plan['nhg'], plan['ncg'])
    tasks, grid, tpc = (plan['tasks'], plan['grid'], plan['tpc'])

    @T.prim_func
    def k1_main(g: T.Tensor((batch, seq_len, heads, dim_k), dtype), g_cumsum: T.Tensor((batch, seq_len, heads, dim_k), output_dtype)):
        with T.Kernel(grid) as bx:
            x = T.alloc_shared((rows, hg, dim_k), dtype)
            y = T.alloc_shared((rows, hg, dim_k), output_dtype)
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    ib = tk // (nhg * ncg)
                    ihg = tk // ncg % nhg
                    icg = tk % ncg
                    cs = icg * rows
                    h0 = ihg * hg
                    T.copy(g[ib, cs:cs + rows, h0:h0 + hg, :], x)
                    with T.SimtVF(threads=k1_THREADS):
                        acc = T.alloc_fragment((cb, hg, dim_k), 'float32')
                        for c, h, k in T.Parallel(cb, hg, dim_k):
                            acc[c, h, k] = T.float32(0)
                        for t in T.serial(k1_CHUNK):
                            for c, h, k in T.Parallel(cb, hg, dim_k):
                                acc[c, h, k] = acc[c, h, k] + T.cast(x[c * k1_CHUNK + t, h, k], 'float32')
                            for c, h, k in T.Parallel(cb, hg, dim_k):
                                y[c * k1_CHUNK + t, h, k] = T.cast(acc[c, h, k], output_dtype)
                    T.copy(y, g_cumsum[ib, cs:cs + rows, h0:h0 + hg, :])
    return k1_main

@functools.lru_cache(maxsize=32)
def k1__compile(batch, seq_len, heads, dim_k, chunk_size, dtype, output_dtype, num_stages, out_last):
    """Compile one (shape, dtype) program; ``num_stages`` only widens the cache key."""
    program = k1__make_main(batch, seq_len, heads, dim_k, chunk_size, dtype, output_dtype)
    return tilelang.compile(program, target='ascend', out_idx=[-1] if out_last else [])

def k1_gla_precompute_g_kernel(batch: int, seq_len: int, heads: int, dim_k: int, chunk_size: int, dtype: str, output_dtype: str='float16'):
    """Factory with the source's parameter list (DESIGN.md sec 10.3).

    Returns the source's build closure: calling it with the harness's stage count yields
    the compiled launch, which allocates ``g_cumsum`` (``out_idx=[-1]``) and is called as
    ``fn(g)``.  ``num_stages`` is a build identity only -- the task loop is ``T.serial``
    because two tile versions would need 262144 B of UB (DESIGN.md sec 6.3).
    """
    k1__plan(batch, seq_len, heads, dim_k, chunk_size)

    def _fn(num_stages=k1_G_NUM_STAGES, threads=k1_THREADS):
        del threads
        return k1__compile(batch, seq_len, heads, dim_k, chunk_size, dtype, output_dtype, num_stages, True)
    return _fn

def k1__make_input(batch, seq_len, heads, dim_k, dtype, seed=0, pattern='normal', scale=0.5):
    """Host input of the harness magnitudes, plus the value-domain patterns of sec 8.3."""
    torch.manual_seed(seed)
    shape = (batch, seq_len, heads, dim_k)
    if pattern == 'normal':
        x = torch.randn(shape, dtype=torch.float32) * scale
    elif pattern == 'neg_zero':
        x = torch.full(shape, -0.0, dtype=torch.float32)
    elif pattern == 'overflow':
        x = torch.full(shape, 60000.0, dtype=torch.float32)
    elif pattern == 'inf_nan_tail':
        x = torch.randn(shape, dtype=torch.float32) * scale
        x[:, 5] = float('inf')
        x[:, 20] = float('nan')
        x[:, k1_CHUNK + 6] = float('-inf')
    else:
        raise ValueError(f'unknown input pattern {pattern}')
    return x.to(dtype)

def k1__stats(got, want, atol=0.001, rtol=0.001):
    """Exact-value and tolerance statistics; NaN positions count as equal.

    ``max_abs`` is measured over the elements that differ (a differing NaN reports inf).
    ``tol_viol`` applies the gate's float16 bound ``atol + rtol*|ref|``.
    """
    g = got.detach().float().reshape(-1)
    w = want.detach().float().reshape(-1)
    both_nan = torch.isnan(g) & torch.isnan(w)
    equal = (g == w) | both_nan
    diff = (g - w).abs().masked_fill(both_nan, 0.0)
    diff = diff.masked_fill(torch.isnan(diff), float('inf'))
    neq = int((~equal).sum())
    max_abs = float(diff.max()) if diff.numel() else 0.0
    bound = atol + rtol * w.abs()
    tol_viol = int((diff > bound).sum())
    return {'neq': neq, 'max_abs': max_abs, 'tol_viol': tol_viol, 'numel': diff.numel()}

def k1__describe(batch, seq_len, heads, dim_k, chunk_size=k1_CHUNK):
    plan = k1__plan(batch, seq_len, heads, dim_k, chunk_size)
    return f"hg={plan['hg']} cb={plan['cb']} lanes={plan['lanes']} tasks={plan['tasks']} grid={plan['grid']} tpc={plan['tpc']} ub={plan['resident']}"

def k1__run_case(name, batch, seq_len, heads, dim_k, dtype, *, seed=0, pattern='normal', vec_golden=False, exact=True, tag='L0'):
    """One call: host input -> kernel on device -> golden on CPU -> exact/tolerance check."""
    g = k1__make_input(batch, seq_len, heads, dim_k, dtype, seed=seed, pattern=pattern)
    fn = k1_gla_precompute_g_kernel(batch, seq_len, heads, dim_k, k1_CHUNK, k1__TORCH_TO_TL[dtype], 'float16')(k1_G_NUM_STAGES)
    out = fn(g.to('npu')).cpu()
    torch.npu.synchronize()
    golden = k1_golden_gla_precompute_g_vec if vec_golden else k1_golden_gla_precompute_g
    ref = golden(g, k1_CHUNK)
    stats = k1__stats(out, ref)
    line = f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} {str(dtype)[6:]} pattern={pattern} | {k1__describe(batch, seq_len, heads, dim_k)} | max_abs={stats['max_abs']:.3e} neq={stats['neq']}/{stats['numel']} tol_viol={stats['tol_viol']}"
    if exact and stats['neq']:
        index = int((out.float() - ref.float()).abs().reshape(-1).argmax())
        raise AssertionError(f"{tag} {name}: {stats['neq']}/{stats['numel']} elements differ from the contract golden (max_abs={stats['max_abs']:.6e}, flat index {index}, got={out.float().reshape(-1)[index].item():.6e}, ref={ref.float().reshape(-1)[index].item():.6e})")
    if stats['tol_viol']:
        raise AssertionError(f"{tag} {name}: {stats['tol_viol']} elements exceed atol=1e-3/rtol=1e-3 (max_abs={stats['max_abs']:.6e})")
    print(line, flush=True)
    return stats['max_abs']

def k1__run_case_into(name, batch, seq_len, heads, dim_k, dtype, *, seed=0):
    """Write-coverage case (DESIGN.md sec 8.3 L0-f): caller-owned output, sentinel prefilled.

    The output is allocated by the caller (``out_idx=[]``) and prefilled with a value the
    operator never produces, so an unwritten element -- a skipped task or a mis-computed
    region endpoint -- shows up as the sentinel instead of as a silent stale value.
    """
    g = k1__make_input(batch, seq_len, heads, dim_k, dtype, seed=seed)
    program = k1__make_main(batch, seq_len, heads, dim_k, k1_CHUNK, k1__TORCH_TO_TL[dtype], 'float16')
    fn = tilelang.compile(program, target='ascend', out_idx=[])
    out = torch.full((batch, seq_len, heads, dim_k), k1_SENTINEL, dtype=torch.float16, device='npu')
    fn(g.to('npu'), out)
    torch.npu.synchronize()
    out = out.cpu()
    ref = k1_golden_gla_precompute_g(g, k1_CHUNK)
    stats = k1__stats(out, ref)
    leftover = int((out == k1_SENTINEL).sum())
    print(f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} {str(dtype)[6:]} | {k1__describe(batch, seq_len, heads, dim_k)} | max_abs={stats['max_abs']:.3e} neq={stats['neq']}/{stats['numel']} sentinel_left={leftover}", flush=True)
    if stats['neq'] or leftover:
        raise AssertionError(f"{name}: {stats['neq']} differing elements, {leftover} unwritten sentinels")

def k1_run_L0():
    """DESIGN.md sec 8.3: the main path, the K=128 branch, both dtypes, the tail guard."""
    print('L0: threshold cases (DESIGN.md sec 8.3)', flush=True)
    k1__run_case('L0-a', 2, 1024, 4, 64, torch.bfloat16, seed=1)
    k1__run_case('L0-b', 1, 4096, 16, 128, torch.float16, seed=2)
    k1__run_case('L0-c1', 2, 2048, 4, 64, torch.float16, seed=3)
    k1__run_case('L0-c2', 2, 2048, 4, 64, torch.bfloat16, seed=4)
    k1__run_case('L0-d', 2, 8192, 4, 64, torch.bfloat16, seed=5)
    k1__run_case('L0-e1', 2, 256, 4, 64, torch.float16, seed=6, pattern='neg_zero')
    k1__run_case('L0-e2', 2, 256, 4, 64, torch.float16, seed=7, pattern='overflow')
    k1__run_case('L0-e3', 2, 256, 4, 64, torch.float16, seed=8, pattern='inf_nan_tail')
    k1__run_case('L0-e4', 2, 256, 4, 64, torch.bfloat16, seed=9, pattern='inf_nan_tail')
    k1__run_case_into('L0-f', 2, 512, 4, 64, torch.bfloat16, seed=10)
k1_L1_WORKLOADS = [('gla-fwd-smoke', 2, 1024, 4, 64, torch.bfloat16), ('prefill-2k', 2, 2048, 4, 64, torch.bfloat16), ('prefill-4k', 2, 4096, 4, 64, torch.bfloat16), ('prefill-8k', 2, 8192, 4, 64, torch.bfloat16), ('prefill-16k', 2, 16384, 4, 64, torch.bfloat16), ('prefill-8k-scaled', 2, 8192, 4, 64, torch.bfloat16), ('prefill-4k-wide-128', 1, 4096, 16, 128, torch.bfloat16), ('prefill-2k-fp16', 2, 2048, 4, 64, torch.float16), ('prefill-16k-fp16', 2, 16384, 4, 64, torch.float16)]

def k1_run_L1():
    """Every manifest workload, exact against the contract golden."""
    print('L1: manifest workloads', flush=True)
    for name, batch, seq_len, heads, dim_k, dtype in k1_L1_WORKLOADS:
        k1__run_case(name, batch, seq_len, heads, dim_k, dtype, seed=100 + seq_len, tag='L1')

def k1__bench(fn, g, iters=20, warmup=5):
    for _ in range(warmup):
        fn(g)
    torch.npu.synchronize()
    best = float('inf')
    for _ in range(3):
        begin = time.perf_counter()
        for _ in range(iters):
            fn(g)
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - begin) / iters)
    return best

def k1_run_L2():
    """Large shapes with the vectorised golden and a wall-clock reference (advisory)."""
    print('L2: large shapes, wall-clock only (not the Stage 4 measurement)', flush=True)
    cases = [('L2-16k', 2, 16384, 4, 64, torch.bfloat16), ('L2-wide-128', 1, 4096, 16, 128, torch.bfloat16), ('L2-8k-fp16', 2, 8192, 4, 64, torch.float16)]
    failures = 0
    for name, batch, seq_len, heads, dim_k, dtype in cases:
        try:
            us = None
            g = k1__make_input(batch, seq_len, heads, dim_k, dtype, seed=7)
            fn = k1_gla_precompute_g_kernel(batch, seq_len, heads, dim_k, k1_CHUNK, k1__TORCH_TO_TL[dtype], 'float16')(k1_G_NUM_STAGES)
            out = fn(g.to('npu')).cpu()
            ref = k1_golden_gla_precompute_g_vec(g, k1_CHUNK)
            stats = k1__stats(out, ref)
            us = k1__bench(fn, g.to('npu')) * 1000000.0
            moved = 2 * batch * seq_len * heads * dim_k * 2
            print(f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} {str(dtype)[6:]} | {k1__describe(batch, seq_len, heads, dim_k)} | vec_golden max_abs={stats['max_abs']:.3e} neq={stats['neq']} tol_viol={stats['tol_viol']} | wall={us:.1f} us ({moved / (us * 1e-06) / 1000000000000.0:.2f} TB/s, launch included)", flush=True)
        except Exception as exc:
            failures += 1
            print(f'  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    if failures:
        print(f'  WARN L2: {failures}/{len(cases)} advisory cases did not pass', flush=True)

def k1_run_boundary():
    """Contract edges: outside-manifest shapes, tile fallbacks, refusals (advisory)."""
    print('boundary: shape edges, fallbacks, refusals', flush=True)
    failures = 0

    def attempt(name, call):
        nonlocal failures
        try:
            call()
        except Exception as exc:
            failures += 1
            print(f'  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    attempt('bnd-single-chunk', lambda: k1__run_case('bnd-single-chunk', 2, 64, 4, 64, torch.bfloat16, seed=21, tag='boundary'))
    attempt('bnd-odd-tasks', lambda: k1__run_case('bnd-odd-tasks', 2, 1024, 4, 64, torch.bfloat16, seed=22, tag='boundary'))
    attempt('bnd-fallback-h2', lambda: k1__run_case('bnd-fallback-h2', 2, 256, 2, 64, torch.bfloat16, seed=23, tag='boundary'))
    attempt('bnd-many-tasks', lambda: k1__run_case('bnd-many-tasks', 2, 4096, 4, 64, torch.float16, seed=24, tag='boundary'))
    attempt('bnd-sentinel-128', lambda: k1__run_case_into('bnd-sentinel-128', 1, 512, 16, 128, torch.float16, seed=25))
    refusals = [('bnd-refuse-s3000', dict(batch=2, seq_len=3000, heads=4, dim_k=64)), ('bnd-refuse-s257', dict(batch=1, seq_len=257, heads=16, dim_k=128)), ('bnd-refuse-chunk32', dict(batch=2, seq_len=1024, heads=4, dim_k=64, chunk_size=32)), ('bnd-refuse-heads0', dict(batch=2, seq_len=1024, heads=0, dim_k=64))]
    for name, kwargs in refusals:
        chunk = kwargs.pop('chunk_size', k1_CHUNK)
        try:
            k1_gla_precompute_g_kernel(kwargs['batch'], kwargs['seq_len'], kwargs['heads'], kwargs['dim_k'], chunk, 'bfloat16', 'float16')
        except ValueError as exc:
            print(f'  OK {name}: ValueError: {str(exc)[:120]}', flush=True)
        else:
            failures += 1
            print(f'  WARN {name}: expected ValueError, the build was accepted', flush=True)
    if failures:
        print(f'  WARN boundary: {failures} advisory checks did not pass', flush=True)

def k1_main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', default='L0', choices=['L0', 'L1', 'L2', 'boundary', 'all'])
    args = parser.parse_args()
    checks = {'L0': k1_run_L0, 'L1': k1_run_L1, 'L2': k1_run_L2, 'boundary': k1_run_boundary}
    for run in checks.values() if args.level == 'all' else [checks[args.level]]:
        run()
    print('[PRECISION_PASS]')

# ===========================================================================
# kernel 2/5: gla_fwd_a_kernel
# source: gla_fwd_a_kernel_cube.py
# ===========================================================================
"""gla_fwd_a_kernel -- gated causal intra-chunk score matrix A (Ascend 950PR).

The migrated second of the five ``GLAFwdOp`` launches (GPU source
``dense_prefill_subchunk.py:28-165``).  For every ``(batch, head, 64-token chunk)``:

    A[b, c*C+i, h, j] = scale * sum_d q[b, c*C+i, h, d] * k[b, c*C+j, h, d]
                              * 2^((gc[b, c*C+i, h, d] - gc[b, c*C+j, h, d]) * log2e)
                                                                          for j <= i
    A[b, c*C+i, h, j] = 0                                                 for j >  i

``gc = g_cumsum`` is the float16 in-chunk prefix sum written by the previous launch
(``gla_precompute_g_kernel``) and the output keeps the ``q``/``k`` dtype.  The upper
triangle is written by *assignment* as exactly ``+0.0`` (not by a multiplication: the
downstream launch consumes A as ``A @ V`` and an ``inf * 0`` would become NaN), and the
whole tensor is written because ``out_idx=[-1]`` hands the kernel an uninitialised buffer.

NPU algorithm (DESIGN.md sec 0.6 R1-R4 / sec 5.5): one persistent block per vector core
(``grid = min(56, tasks)``), one task = (batch, head group, chunk).  The three input
tiles are one 3-D ``T.copy`` whose row width ``hg*dim_k*2`` is >= 512 B, then the ``hg``
heads of the task are handled by an in-core runtime serial frame.  Per head the anchor
factorisation ``2^(gc_i - gc_j) = 2^(gc_i - a) * 2^(a - gc_j)`` with ``a = gc[0]`` turns
the per-pair exponentials into one gated tile per side -- written directly in the
transposed ``[d, lane]`` layout so the contraction reads unit-stride rows -- and the
``64 x 64 x K`` contraction is one ``T.Parallel(64, 64)`` outer product per step of the
``T.serial(K)`` inner axis, accumulated in a fragment allocated *inside* the
``T.SimtVF`` frame (a fragment allocated outside it is rejected by this frontend).
A per-head guard ``span = max_d (gc[0,d] - gc[63,d]) * log2e`` selects the fast path
(``span < 120``, the source's ``BF16_SPLIT_EXP2_SPAN``); otherwise a 16-row band
fallback with an exact per-pair diagonal band runs, where both gated factors are <= 1.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH
(platform constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1     ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1     ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0     /home/l00970450/env/tileops-l1/bin/python3 gla_fwd_a_kernel.py --level all
"""
import argparse
import functools
import time
import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu
k2_CHUNK = 64
k2_BAND = 16
k2_THREADS = 512
k2_VECTOR_CORES = 56
k2_LOG2E = 1.4426950408889634
k2_BF16_SPLIT_EXP2_SPAN = 120.0
k2_UB_RESIDENT_LIMIT = 200 * 1024
k2_UB_CAPACITY = 253952
k2_A_BUILD_ARG = 64
k2_SENTINEL = 1234.0
k2__TORCH_TO_TL = {torch.float16: 'float16', torch.bfloat16: 'bfloat16', torch.float32: 'float32'}

def k2__causal_mask(x, c):
    """Assignment-semantics causal mask: j <= i keeps ``x``, j > i is exactly +0.0.

    Not ``x * tril()``: a masked element whose intermediate value is inf/NaN would turn
    into ``0 * inf = NaN``, while the kernel assigns +0.0 there (DESIGN.md sec 8.1).
    """
    idx = torch.arange(c, dtype=x.dtype, device=x.device)
    return torch.where(idx[None, :] <= idx[:, None], x, torch.zeros_like(x))

def k2_golden_gla_fwd_a(q, k, g_cumsum, scale, chunk_size=k2_CHUNK):
    """Per-pair fp64 definition: (B,S,H,K) 16-bit -> (B,S,H,chunk_size) in q.dtype.

    ``a[i,j] = scale * sum_d q[i,d] k[j,d] 2^((gc[i,d]-gc[j,d])*log2e)`` for j <= i and
    exactly 0 otherwise, computed in fp64 and rounded to the output dtype once.  It is
    written from the contract only: no anchor, no transposed tile, no guard -- it does
    not reproduce the kernel's structure.
    """
    b, s, h, kd = q.shape
    c = chunk_size
    assert s % c == 0, 'S must be a multiple of the chunk length'
    qq = q.detach().cpu().double().reshape(b, s // c, c, h, kd).permute(0, 1, 3, 2, 4)
    kk = k.detach().cpu().double().reshape(b, s // c, c, h, kd).permute(0, 1, 3, 2, 4)
    gg = g_cumsum.detach().cpu().double().reshape(b, s // c, c, h, kd).permute(0, 1, 3, 2, 4)
    out = torch.zeros(b, s // c, h, c, c, dtype=torch.float64)
    for i in range(c):
        diff = (gg[:, :, :, i, None, :] - gg) * k2_LOG2E
        out[:, :, :, i] = (qq[:, :, :, i, None, :] * kk * torch.exp2(diff)).sum(-1)
    out = k2__causal_mask(out * scale, c)
    return out.permute(0, 1, 3, 2, 4).reshape(b, s, h, c).to(q.dtype)

def k2_golden_gla_fwd_a_chunk(q, k, g_cumsum, scale, chunk_size=k2_CHUNK):
    """Vectorised cross-check: one fp32 matrix product per chunk (allows ~1 ulp).

    The anchor is each ``(b, chunk, head)``'s own first row -- only to keep the
    intermediate magnitudes finite; the mathematical value is the same as the per-pair
    definition of ``golden_gla_fwd_a`` (DESIGN.md sec 8.1).
    """
    b, s, h, kd = q.shape
    c = chunk_size
    qq = q.detach().cpu().float().reshape(b, s // c, c, h, kd)
    kk = k.detach().cpu().float().reshape(b, s // c, c, h, kd)
    gg = g_cumsum.detach().cpu().float().reshape(b, s // c, c, h, kd)
    out = torch.empty(b, s // c, h, c, c, dtype=torch.float32)
    for bi in range(s // c):
        a = gg[:, bi, 0:1, :, :]
        qg = (qq[:, bi] * torch.exp2((gg[:, bi] - a) * k2_LOG2E) * scale).permute(0, 2, 1, 3)
        kg = (kk[:, bi] * torch.exp2((a - gg[:, bi]) * k2_LOG2E)).permute(0, 2, 1, 3)
        out[:, bi] = k2__causal_mask(qg @ kg.transpose(-1, -2), c)
    return out.permute(0, 1, 3, 2, 4).reshape(b, s, h, c).to(q.dtype)
k2_golden_gla_fwd_a_kernel = k2_golden_gla_fwd_a
k2_CUBE_CORES = 28
k2_ABAND = 32
k2_CUBE_DTYPE = 'bfloat16'
k2_AGWIN = k2_ABAND // 2
k2_AG_ROWS = k2_ABAND + k2_AGWIN
k2__HILO_ENV = __import__('os').environ.get('GLA_A_HILO', 'auto')
k2_HI_LO = {'1': True, '0': False}.get(k2__HILO_ENV, None)

def k2__ub_bytes(hg, dim_k, gate_dtype='float16'):
    """Task-level UB residency in bytes, per AIV (all tiles are per-AIV in a mixed
    kernel: the two AIVs of a block split every tile's rows)."""
    half = k2_ABAND // 2
    c = k2_CHUNK
    gate_bytes = {'float16': 2, 'bfloat16': 2, 'float32': 4}[gate_dtype]
    return k2_AG_ROWS * hg * dim_k * (2 + gate_bytes) + k2_ABAND * hg * dim_k * 2 + 2 * dim_k * gate_bytes + (half + k2_ABAND) * dim_k * 4 + (2 * half + 2 * half + half + k2_ABAND) * dim_k * 2 + 2 * dim_k * 4 + half * k2_ABAND * 4 + half * c * 4 + 2 * half * hg * c * 2

def k2__plan(batch, seq_len, heads, dim_k, chunk_size, gate_dtype='float16'):
    """Task decomposition and split-core numbers for one shape.

    A task is ``(batch, head group, chunk)``; the head group keeps a strided GM row at
    >= 512 B so the three input tiles are read with full bursts, exactly as the fp32
    kernel's plan does.  ``grid`` is bounded by the Cube core count: one block is one
    AIC (which runs the GEMMs) plus its two AIVs (gating and mask).
    """
    if chunk_size != k2_CHUNK:
        raise ValueError(f"chunk_size must be {k2_CHUNK} (A's last dim is the chunk), got {chunk_size}")
    if seq_len % k2_CHUNK:
        raise ValueError(f'seq_len={seq_len} must be a multiple of {k2_CHUNK}')
    if batch < 1 or heads < 1 or dim_k < 1:
        raise ValueError(f'invalid shape B={batch} H={heads} K={dim_k}')
    nc = seq_len // k2_CHUNK
    hg = 0
    for cand in (8, 4, 2, 1):
        if heads % cand:
            continue
        if cand * dim_k * 2 < 512:
            continue
        if k2__ub_bytes(cand, dim_k, gate_dtype) <= k2_UB_RESIDENT_LIMIT:
            hg = cand
            break
    if hg == 0:
        raise ValueError(f'no head group fits the plan for K={dim_k}, H={heads}, gate_dtype={gate_dtype}: hg=4 needs {k2__ub_bytes(4, dim_k, gate_dtype)} B (> {k2_UB_RESIDENT_LIMIT} B), and hg<=2 violates the 512 B GM row width')
    resident = k2__ub_bytes(hg, dim_k, gate_dtype)
    if resident > k2_UB_CAPACITY:
        raise ValueError(f'UB residency {resident} B exceeds {k2_UB_CAPACITY} B')
    nhg = heads // hg
    tasks = batch * nhg * nc
    grid = min(k2_CUBE_CORES, tasks)
    tpc = (tasks + grid - 1) // grid
    return {'hg': hg, 'nhg': nhg, 'nc': nc, 'tasks': tasks, 'grid': grid, 'tpc': tpc, 'resident': resident}

def k2__make_main(batch, seq_len, heads, dim_k, chunk_size, scale, dtype, gate_dtype, hg, nhg, nc, tasks, grid, tpc):
    """The traced program: Cube GEMMs for both products, Vector for the gating and mask.

    Per head of the group, two causal bands cover A (``ABAND = 32``)::

        A[0:32, 0:32] = qg0 @ kg0^T      anchor gc[0]
        A[32:64, 0:64] = qg1 @ kg1^T     anchor gc[32]

    Each gated operand is held as high + low bfloat16 parts (``v = hi + lo``, ``hi`` the
    rounded bf16 and ``lo`` its residual), and each band's product is the three-term
    expansion ``hi.hi + hi.lo + lo.hi``: the 8-bit bf16 mantissa is compensated to ~17
    bits while the factor range stays bf16's.  Every factor is <= 1 by construction (the
    anchor is the band's gate row and the columns stop at the band end), so no fast-path
    / fallback guard is needed at any gate span.

    The gated operands are built on the Vector side and joined across the block's two
    AIVs by ``dual_copy`` (each AIV supplies its half of the tile's rows); the two
    accumulators are read back to UB by ``dual_copy`` (an L0C -> UB M split), masked
    (``j <= i`` keeps the value, everything else is exactly +0.0), cast to the activation
    dtype and stored.  Rows [0, 32) store a full C-wide row with the upper half zeroed,
    so every element of ``a`` is written by its own AIV's window.
    """
    c_len = chunk_size
    k_len = dim_k
    sub = dtype == 'float16' if k2_HI_LO is None else k2_HI_LO
    # Stage 4 r5: for bf16 the causal A is ONE 64-row band with a single anchor.  bf16's
    # exponent range holds a whole chunk's gate span, so the two 32-row bands of the fp16
    # form -- and the band-1 gating that re-reads every q row with a second anchor -- are
    # not needed.  fp16 keeps the two-band form (2^+-16 would overflow).
    one_band = not sub
    aband = c_len if one_band else k2_ABAND
    agwin = 0 if one_band else k2_AGWIN
    half = aband // 2
    ag_rows = half if one_band else k2_AG_ROWS
    qoff = half if one_band else k2_AGWIN

    @T.prim_func
    def k2_main(q: T.Tensor((batch, seq_len, heads, k_len), dtype), k: T.Tensor((batch, seq_len, heads, k_len), dtype), g: T.Tensor((batch, seq_len, heads, k_len), gate_dtype), a: T.Tensor((batch, seq_len, heads, c_len), dtype)):
        with T.Kernel(grid) as bx:
            qh0_1 = T.alloc_l1((aband, k_len), k2_CUBE_DTYPE)
            ql0_1 = T.alloc_l1((aband, k_len), k2_CUBE_DTYPE)
            kh0_1 = T.alloc_l1((aband, k_len), k2_CUBE_DTYPE)
            kl0_1 = T.alloc_l1((aband, k_len), k2_CUBE_DTYPE)
            qh1_1 = T.alloc_l1((k2_ABAND, k_len), k2_CUBE_DTYPE)
            ql1_1 = T.alloc_l1((k2_ABAND, k_len), k2_CUBE_DTYPE)
            kh1_1 = T.alloc_l1((c_len, k_len), k2_CUBE_DTYPE)
            kl1_1 = T.alloc_l1((c_len, k_len), k2_CUBE_DTYPE)
            qah0 = T.alloc_l0a((aband, k_len), k2_CUBE_DTYPE)
            qal0 = T.alloc_l0a((aband, k_len), k2_CUBE_DTYPE)
            qah1 = T.alloc_l0a((k2_ABAND, k_len), k2_CUBE_DTYPE)
            qal1 = T.alloc_l0a((k2_ABAND, k_len), k2_CUBE_DTYPE)
            kbh0 = T.alloc_l0b((aband, k_len), k2_CUBE_DTYPE)
            kbl0 = T.alloc_l0b((aband, k_len), k2_CUBE_DTYPE)
            kbh1 = T.alloc_l0b((c_len, k_len), k2_CUBE_DTYPE)
            kbl1 = T.alloc_l0b((c_len, k_len), k2_CUBE_DTYPE)
            acc0 = T.alloc_l0c((aband, aband), 'float32')
            acc1 = T.alloc_l0c((k2_ABAND, c_len), 'float32')
            q0_ub = T.alloc_shared((half, hg, k_len), dtype)
            q1_ub = T.alloc_shared((half, hg, k_len), dtype)
            k_ub = T.alloc_shared((ag_rows, hg, k_len), dtype)
            g_ub = T.alloc_shared((ag_rows, hg, k_len), gate_dtype)
            arow0 = T.alloc_shared((1, hg, k_len), gate_dtype)
            arow1 = T.alloc_shared((1, hg, k_len), gate_dtype)
            qh0_2 = T.alloc_shared((half, k_len), k2_CUBE_DTYPE)
            ql0_2 = T.alloc_shared((half, k_len), k2_CUBE_DTYPE)
            qh1_2 = T.alloc_shared((half, k_len), k2_CUBE_DTYPE)
            ql1_2 = T.alloc_shared((half, k_len), k2_CUBE_DTYPE)
            kh0_2 = T.alloc_shared((half, k_len), k2_CUBE_DTYPE)
            kl0_2 = T.alloc_shared((half, k_len), k2_CUBE_DTYPE)
            kh1_2 = T.alloc_shared((k2_ABAND, k_len), k2_CUBE_DTYPE)
            kl1_2 = T.alloc_shared((k2_ABAND, k_len), k2_CUBE_DTYPE)
            anc0 = T.alloc_shared((k_len,), 'float32')
            anc1 = T.alloc_shared((k_len,), 'float32')
            s0 = T.alloc_shared((half, aband), 'float32')
            s1 = T.alloc_shared((half, c_len), 'float32')
            o0 = T.alloc_shared((half, hg, c_len), dtype)
            o1 = T.alloc_shared((half, hg, c_len), dtype)
            sh = T.alloc_shared((1,), 'int32')
            sh[0] = T.call_extern('int32', 'asc_get_sub_block_id')
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    ib = tk // (nhg * nc)
                    ihg = tk // nc % nhg
                    ic = tk % nc
                    cs = ic * c_len
                    h0 = ihg * hg
                    T.copy(g[ib, cs:cs + 1, h0:h0 + hg, :], arow0)
                    if sub:
                        T.copy(g[ib, cs + k2_ABAND:cs + k2_ABAND + 1, h0:h0 + hg, :], arow1)
                    T.copy(g[ib, cs + qoff * sh[0]:cs + qoff * sh[0] + ag_rows, h0:h0 + hg, :], g_ub)
                    T.copy(k[ib, cs + qoff * sh[0]:cs + qoff * sh[0] + ag_rows, h0:h0 + hg, :], k_ub)
                    T.copy(q[ib, cs + qoff * sh[0]:cs + qoff * sh[0] + half, h0:h0 + hg, :], q0_ub)
                    if sub:
                        T.copy(q[ib, cs + k2_ABAND + k2_AGWIN * sh[0]:cs + k2_ABAND + k2_AGWIN * sh[0] + half, h0:h0 + hg, :], q1_ub)
                    for hh in range(hg):
                        with T.SimtVF(threads=k2_THREADS):
                            fv16 = T.alloc_fragment((half, k_len), 'float32')
                            fv32 = T.alloc_fragment((k2_ABAND, k_len), 'float32')
                            for d in T.Parallel(k_len):
                                anc0[d] = T.cast(arow0[0, hh, d], 'float32')
                            if sub:
                                for d in T.Parallel(k_len):
                                    anc1[d] = T.cast(arow1[0, hh, d], 'float32')
                            for i, d in T.Parallel(half, k_len):
                                fv16[i, d] = T.cast(q0_ub[i, hh, d], 'float32') * T.exp2((T.cast(g_ub[i, hh, d], 'float32') - anc0[d]) * k2_LOG2E) * T.float32(scale)
                            for i, d in T.Parallel(half, k_len):
                                qh0_2[i, d] = T.cast(fv16[i, d], k2_CUBE_DTYPE)
                            if sub:
                                for i, d in T.Parallel(half, k_len):
                                    ql0_2[i, d] = T.cast(fv16[i, d] - T.cast(qh0_2[i, d], 'float32'), k2_CUBE_DTYPE)
                            for i, d in T.Parallel(half, k_len):
                                fv16[i, d] = T.cast(k_ub[i, hh, d], 'float32') * T.exp2((anc0[d] - T.cast(g_ub[i, hh, d], 'float32')) * k2_LOG2E)
                            for i, d in T.Parallel(half, k_len):
                                kh0_2[i, d] = T.cast(fv16[i, d], k2_CUBE_DTYPE)
                            if sub:
                                for i, d in T.Parallel(half, k_len):
                                    kl0_2[i, d] = T.cast(fv16[i, d] - T.cast(kh0_2[i, d], 'float32'), k2_CUBE_DTYPE)
                            if sub:
                                for i, d in T.Parallel(half, k_len):
                                    fv16[i, d] = T.cast(q1_ub[i, hh, d], 'float32') * T.exp2((T.cast(g_ub[k2_ABAND + i, hh, d], 'float32') - anc1[d]) * k2_LOG2E) * T.float32(scale)
                                for i, d in T.Parallel(half, k_len):
                                    qh1_2[i, d] = T.cast(fv16[i, d], k2_CUBE_DTYPE)
                                for i, d in T.Parallel(half, k_len):
                                    ql1_2[i, d] = T.cast(fv16[i, d] - T.cast(qh1_2[i, d], 'float32'), k2_CUBE_DTYPE)
                                for i, d in T.Parallel(k2_ABAND, k_len):
                                    fv32[i, d] = T.cast(k_ub[k2_AGWIN * sh[0] + i, hh, d], 'float32') * T.exp2((anc1[d] - T.cast(g_ub[k2_AGWIN * sh[0] + i, hh, d], 'float32')) * k2_LOG2E)
                                for i, d in T.Parallel(k2_ABAND, k_len):
                                    kh1_2[i, d] = T.cast(fv32[i, d], k2_CUBE_DTYPE)
                                for i, d in T.Parallel(k2_ABAND, k_len):
                                    kl1_2[i, d] = T.cast(fv32[i, d] - T.cast(kh1_2[i, d], 'float32'), k2_CUBE_DTYPE)
                        T.dual_copy(qh0_2, qh0_1)
                        T.dual_copy(kh0_2, kh0_1)
                        T.copy(qh0_1, qah0)
                        T.copy(kh0_1, kbh0)
                        if sub:
                            T.dual_copy(qh1_2, qh1_1)
                            T.dual_copy(kh1_2, kh1_1)
                            T.copy(qh1_1, qah1)
                            T.copy(kh1_1, kbh1)
                            T.dual_copy(ql0_2, ql0_1)
                            T.dual_copy(kl0_2, kl0_1)
                            T.dual_copy(ql1_2, ql1_1)
                            T.dual_copy(kl1_2, kl1_1)
                            T.copy(ql0_1, qal0)
                            T.copy(kl0_1, kbl0)
                            T.copy(ql1_1, qal1)
                            T.copy(kl1_1, kbl1)
                        T.gemm(qah0, kbh0, acc0, transpose_B=True, clear_accum=True)
                        if sub:
                            T.gemm(qah1, kbh1, acc1, transpose_B=True, clear_accum=True)
                            T.gemm(qah0, kbl0, acc0, transpose_B=True, clear_accum=False)
                            T.gemm(qal0, kbh0, acc0, transpose_B=True, clear_accum=False)
                            T.gemm(qah1, kbl1, acc1, transpose_B=True, clear_accum=False)
                            T.gemm(qal1, kbh1, acc1, transpose_B=True, clear_accum=False)
                        T.dual_copy(acc0, s0)
                        if sub:
                            T.dual_copy(acc1, s1)
                        with T.SimtVF(threads=k2_THREADS):
                            if sub:
                                for rr, j in T.Parallel(half, k2_ABAND):
                                    o0[rr, hh, j] = T.if_then_else(j <= k2_AGWIN * sh[0] + rr, T.cast(s0[rr, j], dtype), T.cast(0, dtype))
                                for rr, j in T.Parallel(half, k2_ABAND):
                                    o0[rr, hh, k2_ABAND + j] = T.cast(0, dtype)
                                for rr, j in T.Parallel(half, c_len):
                                    o1[rr, hh, j] = T.if_then_else(j <= k2_ABAND + k2_AGWIN * sh[0] + rr, T.cast(s1[rr, j], dtype), T.cast(0, dtype))
                            else:
                                for rr, j in T.Parallel(half, c_len):
                                    o0[rr, hh, j] = T.if_then_else(j <= half * sh[0] + rr, T.cast(s0[rr, j], dtype), T.cast(0, dtype))
                        T.copy(o0, a[ib, cs + half * sh[0]:cs + half * sh[0] + half, h0:h0 + hg, :])
                    if sub:
                        T.copy(o1, a[ib, cs + k2_ABAND + k2_AGWIN * sh[0]:cs + k2_ABAND + k2_AGWIN * sh[0] + half, h0:h0 + hg, :])
    return k2_main

@functools.lru_cache(maxsize=32)
def k2__compile(batch, seq_len, heads, dim_k, chunk_size, scale, dtype, gate_dtype, hg, nhg, nc, tasks, grid, tpc, build_args, build_kwargs):
    """Compile one (shape, scale, dtype) program; the build identity only widens the key."""
    del build_args, build_kwargs
    program = k2__make_main(batch, seq_len, heads, dim_k, chunk_size, scale, dtype, gate_dtype, hg, nhg, nc, tasks, grid, tpc)
    return tilelang.compile(program, target='ascend', out_idx=[-1])

def k2_gla_fwd_a_kernel(batch: int, seq_len: int, heads: int, dim_k: int, chunk_size: int, scale: float, dtype: str, gate_dtype: str='float16'):
    """Factory with the source's parameter list (DESIGN.md sec 10.3).

    Returns the source's build closure: the caller instantiates it with the harness's
    build argument (``factory(...)(64)``, or ``()``), and the compiled launch allocates
    ``a`` (``out_idx=[-1]``) and is called as ``fn(q, k, g_cumsum)``.  The build argument
    is an identity only.
    """
    plan = k2__plan(batch, seq_len, heads, dim_k, chunk_size, gate_dtype)
    hg, nhg, nc = (plan['hg'], plan['nhg'], plan['nc'])
    tasks, grid, tpc = (plan['tasks'], plan['grid'], plan['tpc'])
    scale = float(scale)

    def _fn(*build_args, **build_kwargs):
        return k2__compile(batch, seq_len, heads, dim_k, chunk_size, scale, dtype, gate_dtype, hg, nhg, nc, tasks, grid, tpc, len(build_args), tuple(sorted(build_kwargs.items())))
    return _fn

_A_TILE_CACHE = {}


def k2__a_alloc(batch, seq_len, heads, dim_k, chunk_size, dtype):
    """r6 O2b: the fused `replay` launch produces `a`, so this launch only owns the tile.

    Same factory shape as `k2_gla_fwd_a_kernel` (``factory(...)(build_arg) -> call(q,k,g)``)
    so the wrapper's call site is untouched; the returned ``a`` is a module-cached device
    buffer (the same one-instance-per-shape discipline as `chunk_state_ws`, and the same
    "two instances of one shape must not run concurrently on one NPU" caveat).
    """
    torch_dtype = {v: k for k, v in k2__TORCH_TO_TL.items()}[dtype]
    shape = (batch, seq_len, heads, chunk_size)

    def _alloc(*call_args, **call_kwargs):
        del call_args, call_kwargs
        key = (shape, torch_dtype)
        buf = _A_TILE_CACHE.get(key)
        if buf is None:
            buf = torch.empty(shape, dtype=torch_dtype, device='npu')
            _A_TILE_CACHE[key] = buf
        return buf

    def _fn(*build_args, **build_kwargs):
        del build_args, build_kwargs
        return _alloc
    return _fn


def k2_gla_fwd_a_kernel_pipeline(batch, seq_len, heads, dim_k, chunk_size, scale, dtype, gate_dtype='float16'):
    """The binding `KERNEL_FACTORIES` uses for the op pipeline (r6 O2b).

    bf16: `replay` builds the intra-chunk product itself, so this launch only allocates and
    returns the `a` tile (zero device work).  fp16: unchanged, the real two-band kernel.
    """
    if k5__fuse_a_for(dtype, dim_k, dim_k):
        return k2__a_alloc(batch, seq_len, heads, dim_k, chunk_size, dtype)
    return k2_gla_fwd_a_kernel(batch, seq_len, heads, dim_k, chunk_size, scale, dtype, gate_dtype)


def k2__gate_increments(batch, nc, heads, dim_k, pattern, span_log2, gen):
    """Per-token gate decrements of every chunk, shape (b, nc, C, h, K)."""
    if pattern == 'zero':
        return torch.zeros(batch, nc, k2_CHUNK, heads, dim_k)
    if pattern == 'flat':
        return torch.full((batch, nc, k2_CHUNK, heads, dim_k), -0.1)
    if pattern in ('normal', 'nan'):
        return -torch.rand(batch, nc, k2_CHUNK, heads, dim_k, generator=gen) * 0.6
    if pattern == 'wide':
        return -torch.rand(batch, nc, k2_CHUNK, heads, dim_k, generator=gen) * 1.5
    if pattern in ('span', 'span_noisy'):
        spans = span_log2 if isinstance(span_log2, (list, tuple)) else [span_log2]
        base = torch.tensor([-float(spans[ci % len(spans)]) / k2_LOG2E / (k2_CHUNK - 1) for ci in range(nc)]).reshape(nc, 1, 1, 1)
        inc = base.expand(nc, k2_CHUNK, heads, dim_k).clone()
        inc = inc.unsqueeze(0).expand(batch, nc, k2_CHUNK, heads, dim_k).clone()
        if pattern == 'span_noisy':
            inc = inc - torch.rand(batch, nc, k2_CHUNK, heads, dim_k, generator=gen) * 0.05
        return inc
    raise ValueError(f'unknown gate pattern {pattern}')

def k2__make_input(batch, seq_len, heads, dim_k, dtype, seed=0, pattern='normal', span_log2=0.0, qk_scale=0.5):
    """Host input of the harness magnitudes plus the value-domain patterns of sec 8.3.

    ``g_cumsum`` is built the way the previous launch builds it: per-token decrements
    that are summed inside each chunk and rounded to float16 once.  ``pattern="span"``
    with a list of spans puts a different guard side in different chunks of one call.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    nc = seq_len // k2_CHUNK
    shape = (batch, seq_len, heads, dim_k)
    if pattern == 'saturate':
        q = torch.full(shape, float(qk_scale))
        k = torch.full(shape, float(qk_scale))
    else:
        q = torch.randn(shape, generator=gen) * qk_scale
        k = torch.randn(shape, generator=gen) * qk_scale
    inc = k2__gate_increments(batch, nc, heads, dim_k, 'zero' if pattern == 'saturate' else pattern, span_log2, gen)
    g_cumsum = inc.cumsum(2).reshape(batch, seq_len, heads, dim_k).to(torch.float16)
    if pattern == 'nan':
        qf = q.reshape(batch, nc, k2_CHUNK, heads, dim_k).clone()
        qf[:, :, 3, :, 5] = float('nan')
        q = qf.reshape(batch, seq_len, heads, dim_k)
    return (q.to(dtype), k.to(dtype), g_cumsum)

def k2__spans(g_cumsum):
    """The kernel's guard metric per (batch, chunk, head): max_d (gc[0,d]-gc[C-1,d])*log2e."""
    b, s, h, kd = g_cumsum.shape
    gc = g_cumsum.detach().float().reshape(b, s // k2_CHUNK, k2_CHUNK, h, kd)
    return ((gc[:, :, 0] - gc[:, :, k2_CHUNK - 1]) * k2_LOG2E).amax(-1)

def k2__stats(got, want, atol, rtol):
    """Exact-value and tolerance statistics; NaN positions count as equal.

    A candidate NaN where the reference is finite, and any inf/non-inf mismatch, count as
    violations (verify_equiv.py revision v2 -- a plain ``diff > bound`` test is False for
    NaN and would hide an overflowing path).
    """
    g = got.detach().float().reshape(-1)
    w = want.detach().float().reshape(-1)
    both_nan = torch.isnan(g) & torch.isnan(w)
    nan_cand = int((torch.isnan(g) & ~torch.isnan(w)).sum())
    inf_bad = int(((torch.isinf(g) != torch.isinf(w)) & ~both_nan).sum())
    d = (g - w).abs()
    d = torch.where(both_nan | (g == w), torch.zeros_like(d), d)
    d = torch.where(torch.isnan(d), torch.full_like(d, float('inf')), d)
    neq = int(((g != w) & ~both_nan).sum())
    bound = atol + rtol * w.abs()
    tol_viol = int((d > bound).sum())
    return {'neq': neq, 'max_abs': float(d.max()) if d.numel() else 0.0, 'tol_viol': tol_viol, 'nan_cand': nan_cand, 'inf_bad': inf_bad, 'numel': d.numel()}

def k2__as_matrices(x):
    """(B, S, H, C) -> (B*nc*H, C, C): the chunk's A matrix with (i, j) as the last two axes.

    The (i, j) axes are *not* adjacent in the contract layout (the head axis sits between
    the token axis and j), so the token axis must be split into (chunk, i) and permuted
    before the flat reinterpretation.
    """
    b, s, h, c = x.shape
    return x.detach().reshape(b, s // c, c, h, c).permute(0, 1, 3, 2, 4).reshape(-1, c, c)

def k2__upper_tri_nonzero(out):
    """Count elements of the strict upper triangle whose bit pattern is not +0.0."""
    x = k2__as_matrices(out)
    c = x.shape[-1]
    idx = torch.arange(c)
    upper = idx[None, :] > idx[:, None]
    sel = x[:, upper]
    return int((sel.contiguous().view(torch.int16) != 0).sum())

def k2__diag_blocks(out, ref, atol, rtol):
    """Per 16x16 diagonal band: (max_abs, violations).  The `* scale` visible spot."""
    o = k2__as_matrices(out).float()
    r = k2__as_matrices(ref).float()
    c = o.shape[-1]
    rows = []
    for bi in range(c // k2_BAND):
        sl = slice(bi * k2_BAND, (bi + 1) * k2_BAND)
        d = (o[:, sl, sl] - r[:, sl, sl]).abs()
        same = o[:, sl, sl] == r[:, sl, sl]
        d = torch.where(same, torch.zeros_like(d), d)
        d = torch.where(torch.isnan(d), torch.full_like(d, float('inf')), d)
        bound = atol + rtol * r[:, sl, sl].abs()
        rows.append((float(d.max()), int((d > bound).sum())))
    return rows
k2_TOLERANCES = {torch.float16: (0.001, 0.001), torch.bfloat16: (0.016, 0.016)}

def k2__describe(batch, seq_len, heads, dim_k, chunk_size=k2_CHUNK):
    plan = k2__plan(batch, seq_len, heads, dim_k, chunk_size)
    return f"hg={plan['hg']} nc={plan['nc']} tasks={plan['tasks']} grid={plan['grid']} tpc={plan['tpc']} ub={plan['resident']}"

def k2__run_case(name, batch, seq_len, heads, dim_k, dtype, *, seed=0, pattern='normal', span_log2=0.0, scale=0.125, expect_guard=None, qk_scale=0.5, pair_golden=None, tag='L0'):
    """One call: host input -> kernel on device -> golden on CPU -> tolerance check."""
    q, k, g = k2__make_input(batch, seq_len, heads, dim_k, dtype, seed=seed, pattern=pattern, span_log2=span_log2, qk_scale=qk_scale)
    fn = k2_gla_fwd_a_kernel(batch, seq_len, heads, dim_k, k2_CHUNK, scale, k2__TORCH_TO_TL[dtype], 'float16')(k2_A_BUILD_ARG)
    out = fn(q.to('npu'), k.to('npu'), g.to('npu')).cpu()
    torch.npu.synchronize()
    spans = k2__spans(g)
    span_min, span_max = (float(spans.min()), float(spans.max()))
    if pair_golden is None:
        pair_golden = batch * (seq_len // k2_CHUNK) * heads * k2_CHUNK * k2_CHUNK * dim_k <= 100000000.0 or span_max >= k2_BF16_SPLIT_EXP2_SPAN
    ref = (k2_golden_gla_fwd_a if pair_golden else k2_golden_gla_fwd_a_chunk)(q, k, g, scale)
    atol, rtol = k2_TOLERANCES[dtype]
    stats = k2__stats(out, ref, atol, rtol)
    upper_bad = k2__upper_tri_nonzero(out)
    if expect_guard == 'fast':
        assert span_max < k2_BF16_SPLIT_EXP2_SPAN, f'{name}: span {span_max:.2f} is not on the fast side'
    elif expect_guard == 'fallback':
        assert span_min >= k2_BF16_SPLIT_EXP2_SPAN, f'{name}: span {span_min:.2f} did not fire the guard'
    elif expect_guard == 'mixed':
        assert span_min < k2_BF16_SPLIT_EXP2_SPAN <= span_max, f'{name}: spans {span_min:.2f}/{span_max:.2f}'
    diag = k2__diag_blocks(out, ref, atol, rtol) if span_max >= k2_BF16_SPLIT_EXP2_SPAN else []
    print(f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} {str(dtype)[6:]} scale={scale} pattern={pattern} | {k2__describe(batch, seq_len, heads, dim_k)} | span=[{span_min:.1f},{span_max:.1f}] | max_abs={stats['max_abs']:.3e} neq={stats['neq']}/{stats['numel']} tol_viol={stats['tol_viol']} nan={stats['nan_cand']} inf_bad={stats['inf_bad']} upper_nonzero={upper_bad}" + (f" diag={['%.2e/%d' % d for d in diag]}" if diag else ''), flush=True)
    if stats['tol_viol'] or stats['nan_cand'] or stats['inf_bad']:
        index = int((out.float() - ref.float()).abs().reshape(-1).argmax())
        raise AssertionError(f"{tag} {name}: {stats['tol_viol']} elements exceed atol={atol}/rtol={rtol}, {stats['nan_cand']} candidate NaN, {stats['inf_bad']} inf mismatch (max_abs={stats['max_abs']:.6e}, flat index {index}, got={out.float().reshape(-1)[index].item():.6e}, ref={ref.float().reshape(-1)[index].item():.6e})")
    if upper_bad:
        raise AssertionError(f'{tag} {name}: {upper_bad} upper-triangle elements are not +0.0')
    if any((v for _, v in diag)):
        raise AssertionError(f'{tag} {name}: a diagonal 16x16 band exceeds the tolerance: {diag}')
    return stats['max_abs']

def k2__run_case_into(name, batch, seq_len, heads, dim_k, dtype, *, seed=0, scale=0.125, pattern='normal', span_log2=0.0, tag='L0'):
    """Write-coverage case (DESIGN.md sec 8.3 L0-g): caller-owned output, sentinel prefilled.

    The output is allocated by the caller (``out_idx=[]``) and prefilled with a value the
    operator never produces, so an unwritten element -- a skipped task, a wrong region
    endpoint or an uncovered upper triangle -- shows up as the sentinel.
    """
    q, k, g = k2__make_input(batch, seq_len, heads, dim_k, dtype, seed=seed, pattern=pattern, span_log2=span_log2)
    split = k2__plan(batch, seq_len, heads, dim_k, k2_CHUNK)
    program = k2__make_main(batch, seq_len, heads, dim_k, k2_CHUNK, scale, k2__TORCH_TO_TL[dtype], 'float16', split['hg'], split['nhg'], split['nc'], split['tasks'], split['grid'], split['tpc'])
    fn = tilelang.compile(program, target='ascend', out_idx=[])
    sentinel = torch.full((batch, seq_len, heads, k2_CHUNK), k2_SENTINEL, dtype=dtype)
    out = sentinel.clone().to('npu')
    fn(q.to('npu'), k.to('npu'), g.to('npu'), out)
    torch.npu.synchronize()
    out = out.cpu()
    span_max = float(k2__spans(g).max())
    pair_golden = batch * seq_len * heads <= 4096 or span_max >= k2_BF16_SPLIT_EXP2_SPAN
    ref = (k2_golden_gla_fwd_a if pair_golden else k2_golden_gla_fwd_a_chunk)(q, k, g, scale)
    atol, rtol = k2_TOLERANCES[dtype]
    stats = k2__stats(out, ref, atol, rtol)
    leftover = int((out == sentinel).sum())
    upper_bad = k2__upper_tri_nonzero(out)
    print(f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} {str(dtype)[6:]} | {k2__describe(batch, seq_len, heads, dim_k)} | max_abs={stats['max_abs']:.3e} neq={stats['neq']}/{stats['numel']} tol_viol={stats['tol_viol']} sentinel_left={leftover} upper_nonzero={upper_bad}", flush=True)
    if stats['tol_viol'] or leftover or upper_bad:
        raise AssertionError(f"{tag} {name}: {stats['tol_viol']} tolerance violations, {leftover} unwritten sentinels, {upper_bad} non-zero upper-triangle elements")
    return stats['max_abs']

def k2_run_L0():
    """DESIGN.md sec 8.3 L0-a .. L0-g (blocking)."""
    print('L0: contract cases (DESIGN.md sec 8.3)', flush=True)
    k2__run_case('L0-a', 2, 1024, 4, 64, torch.bfloat16, seed=1, expect_guard='fast')
    k2__run_case('L0-b', 1, 4096, 16, 128, torch.bfloat16, seed=2, expect_guard='fast')
    k2__run_case('L0-c1', 2, 2048, 4, 64, torch.float16, seed=3, expect_guard='fast')
    k2__run_case('L0-c2', 2, 2048, 4, 64, torch.bfloat16, seed=4, expect_guard='fast')
    k2__run_case('L0-d', 2, 8192, 4, 64, torch.bfloat16, seed=5, expect_guard='fast')
    k2__run_case('L0-e1-span118', 1, 256, 4, 64, torch.float16, seed=11, pattern='span', span_log2=118.0, expect_guard='fast')
    k2__run_case('L0-e2-span121', 1, 256, 4, 64, torch.float16, seed=12, pattern='span', span_log2=121.0, expect_guard='fallback')
    k2__run_case('L0-e3-span128', 1, 256, 4, 64, torch.float16, seed=13, pattern='span', span_log2=128.0, expect_guard='fallback')
    k2__run_case('L0-e4-span140', 1, 256, 4, 64, torch.float16, seed=14, pattern='span', span_log2=140.0, expect_guard='fallback')
    k2__run_case('L0-e5-noisy121', 1, 256, 4, 64, torch.float16, seed=15, pattern='span_noisy', span_log2=121.0, expect_guard='fallback')
    k2__run_case('L0-e6-scale1', 1, 256, 4, 64, torch.bfloat16, seed=16, pattern='span', span_log2=140.0, scale=1.0, expect_guard='fallback')
    k2__run_case('L0-e7-scalehalf', 1, 256, 4, 64, torch.float16, seed=17, pattern='span', span_log2=140.0, scale=0.5, expect_guard='fallback')
    k2__run_case('L0-e8-mixed', 1, 512, 4, 64, torch.float16, seed=18, pattern='span', span_log2=[10.0, 140.0], expect_guard='mixed')
    k2__run_case('L0-f1-zerogate', 2, 256, 4, 64, torch.float16, seed=21, pattern='zero')
    k2__run_case('L0-f2-neggate', 2, 256, 4, 64, torch.float16, seed=22, pattern='wide')
    k2__run_case('L0-f3-nan', 2, 256, 4, 64, torch.float16, seed=23, pattern='nan')
    k2__run_case('L0-f4-saturate-inf', 2, 256, 4, 64, torch.float16, seed=24, pattern='saturate', qk_scale=32.0, scale=1.0)
    k2__run_case('L0-f5-near-max', 2, 256, 4, 64, torch.float16, seed=24, pattern='saturate', qk_scale=31.0, scale=1.0)
    k2__run_case_into('L0-g-sentinel', 2, 512, 4, 64, torch.bfloat16, seed=25)
k2_L1_WORKLOADS = [('gla-fwd-smoke', 2, 1024, 4, 64, torch.bfloat16, 0.125), ('prefill-2k', 2, 2048, 4, 64, torch.bfloat16, 0.125), ('prefill-4k', 2, 4096, 4, 64, torch.bfloat16, 0.125), ('prefill-8k', 2, 8192, 4, 64, torch.bfloat16, 0.125), ('prefill-16k', 2, 16384, 4, 64, torch.bfloat16, 0.125), ('prefill-8k-scaled', 2, 8192, 4, 64, torch.bfloat16, 0.125), ('prefill-4k-wide-128', 1, 4096, 16, 128, torch.bfloat16, 128 ** (-0.5)), ('prefill-2k-fp16', 2, 2048, 4, 64, torch.float16, 0.125), ('prefill-16k-fp16', 2, 16384, 4, 64, torch.float16, 0.125)]

def k2_run_L1():
    """Every manifest workload (blocking), against the rule-of-three golden."""
    print('L1: manifest workloads', flush=True)
    for name, batch, seq_len, heads, dim_k, dtype, scale in k2_L1_WORKLOADS:
        k2__run_case(name, batch, seq_len, heads, dim_k, dtype, seed=100 + seq_len, scale=scale, pair_golden=False, tag='L1')

def k2__bench(fn, args, iters=20, warmup=5):
    """Warm, repeated wall clock (the first run of an idle device is up to 2.8x off)."""
    for _ in range(warmup):
        fn(*args)
    torch.npu.synchronize()
    best = float('inf')
    for _ in range(3):
        begin = time.perf_counter()
        for _ in range(iters):
            fn(*args)
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - begin) / iters)
    return best

def k2_run_L2():
    """Large shapes with the vectorised golden plus a wall-clock reference (advisory)."""
    print('L2: large shapes, wall clock only (not the Stage 4 measurement)', flush=True)
    cases = [('L2-16k', 2, 16384, 4, 64, torch.bfloat16, 0.125), ('L2-wide-128', 1, 4096, 16, 128, torch.bfloat16, 128 ** (-0.5)), ('L2-8k-fp16', 2, 8192, 4, 64, torch.float16, 0.125)]
    failures = 0
    for name, batch, seq_len, heads, dim_k, dtype, scale in cases:
        try:
            q, k, g = k2__make_input(batch, seq_len, heads, dim_k, dtype, seed=7)
            fn = k2_gla_fwd_a_kernel(batch, seq_len, heads, dim_k, k2_CHUNK, scale, k2__TORCH_TO_TL[dtype], 'float16')(k2_A_BUILD_ARG)
            args = (q.to('npu'), k.to('npu'), g.to('npu'))
            out = fn(*args).cpu()
            ref = k2_golden_gla_fwd_a_chunk(q, k, g, scale)
            atol, rtol = k2_TOLERANCES[dtype]
            stats = k2__stats(out, ref, atol, rtol)
            us = k2__bench(fn, args) * 1000000.0
            moved = 3 * batch * seq_len * heads * dim_k * 2 + batch * seq_len * heads * k2_CHUNK * 2
            print(f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} {str(dtype)[6:]} | {k2__describe(batch, seq_len, heads, dim_k)} | chunk_golden max_abs={stats['max_abs']:.3e} tol_viol={stats['tol_viol']} | wall={us:.1f} us ({moved / (us * 1e-06) / 1000000000000.0:.2f} TB/s, launch included)", flush=True)
        except Exception as exc:
            failures += 1
            print(f'  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    if failures:
        print(f'  WARN L2: {failures}/{len(cases)} advisory cases did not pass', flush=True)

def k2_run_boundary():
    """Contract edges: shape edges, guard reuse across tasks, refusals (advisory)."""
    print('boundary: shape edges, guard reuse, refusals', flush=True)
    failures = 0

    def attempt(name, call):
        nonlocal failures
        try:
            call()
        except Exception as exc:
            failures += 1
            print(f'  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    attempt('bnd-single-chunk', lambda: k2__run_case('bnd-single-chunk', 2, 64, 4, 64, torch.bfloat16, seed=31, tag='boundary'))
    attempt('bnd-h8', lambda: k2__run_case('bnd-h8', 2, 512, 8, 64, torch.bfloat16, seed=32, tag='boundary'))
    attempt('bnd-guard-multitask', lambda: k2__run_case('bnd-guard-multitask', 2, 2048, 4, 64, torch.float16, seed=33, pattern='span', span_log2=[140.0, 10.0], expect_guard='mixed', tag='boundary'))
    attempt('bnd-guard-128', lambda: k2__run_case('bnd-guard-128', 1, 1024, 16, 128, torch.bfloat16, seed=34, pattern='span', span_log2=140.0, expect_guard='fallback', tag='boundary'))
    attempt('bnd-sentinel-128', lambda: k2__run_case_into('bnd-sentinel-128', 1, 512, 16, 128, torch.bfloat16, seed=35, tag='boundary'))
    try:
        q, k, g = k2__make_input(2, 2048, 4, 64, torch.float16, seed=36, pattern='span', span_log2=[140.0, 10.0])
        fn = k2_gla_fwd_a_kernel(2, 2048, 4, 64, k2_CHUNK, 0.125, 'float16', 'float16')(k2_A_BUILD_ARG)
        args = (q.to('npu'), k.to('npu'), g.to('npu'))
        first = fn(*args).cpu()
        second = fn(*args).cpu()
        torch.npu.synchronize()
        diff = int((first.view(torch.int16) != second.view(torch.int16)).sum())
        print(f"  {('OK' if diff == 0 else 'WARN')} bnd-rerun-identical: differing elements={diff}/{first.numel()}", flush=True)
        if diff:
            failures += 1
    except Exception as exc:
        failures += 1
        print(f'  WARN bnd-rerun-identical: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    refusals = [('bnd-refuse-s3000', dict(batch=2, seq_len=3000, heads=4, dim_k=64)), ('bnd-refuse-s257', dict(batch=1, seq_len=257, heads=16, dim_k=128)), ('bnd-refuse-chunk32', dict(batch=2, seq_len=1024, heads=4, dim_k=64, chunk_size=32)), ('bnd-refuse-heads0', dict(batch=2, seq_len=1024, heads=0, dim_k=64)), ('bnd-refuse-h2-row-width', dict(batch=2, seq_len=1024, heads=2, dim_k=64))]
    for name, kwargs in refusals:
        chunk = kwargs.pop('chunk_size', k2_CHUNK)
        try:
            k2_gla_fwd_a_kernel(kwargs['batch'], kwargs['seq_len'], kwargs['heads'], kwargs['dim_k'], chunk, 0.125, 'bfloat16', 'float16')
        except ValueError as exc:
            print(f'  OK {name}: ValueError: {str(exc)[:120]}', flush=True)
        else:
            failures += 1
            print(f'  WARN {name}: expected ValueError, the build was accepted', flush=True)
    if failures:
        print(f'  WARN boundary: {failures} advisory checks did not pass', flush=True)

def k2_main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', default='L0', choices=['L0', 'L1', 'L2', 'boundary', 'all'])
    args = parser.parse_args()
    checks = {'L0': k2_run_L0, 'L1': k2_run_L1, 'L2': k2_run_L2, 'boundary': k2_run_boundary}
    for run in checks.values() if args.level == 'all' else [checks[args.level]]:
        run()
    print('[PRECISION_PASS]')

# ===========================================================================
# kernel 3/5: _gla_fwd_h_summary_kernel
# source: _gla_fwd_h_summary_kernel_cube.py
# ===========================================================================
"""_gla_fwd_h_summary_kernel -- GLA dense prefill partition summaries (Ascend 950PR).

The migrated third of the five ``GLAFwdOp`` launches (GPU source
``dense_prefill_partitioned.py:26-165``).  ``P = S / (chunk_size * partition_chunks)``
mutually independent partitions of ``partition_chunks`` 64-token chunks each; a partition
starts from a zero state and accumulates

    summaries[b,p,h,d,vv] = sum_{c<PC} (prod_{c'>c} 2^(gc_{c'}[C-1,d]*log2e))
                                      * sum_t khat_c[t,d] * v_c[t,vv]
    khat_c[t,d]           = k[b, i_c*C+t, h, d] * 2^((gc_c[C-1,d] - gc_c[t,d]) * log2e)
    log_decays[b,p,h,d]   = sum_{c<PC} gc_c[C-1,d]

with ``i_c = p*PC + c`` and ``gc = g_cumsum`` (the float16 in-chunk prefix sum written by
the first launch, ``gla_precompute_g_kernel``).  Both outputs are float32 and are handed to
the kernel by ``out_idx=[-2, -1]`` (uninitialised), so both must be written completely; the
downstream ``_gla_fwd_h0_scan_kernel`` consumes them as ``[B,P,H,K,V]`` / ``[B,P,H,K]``.

NPU algorithm (DESIGN.md sec 0.6 R1-R4 / sec 3.3 / sec 5.5, programming mode ``simd``): one
persistent block per vector core (``grid = min(56, tasks)``) with an in-core
``T.serial(tpc)`` task loop and a runtime ``if tk < tasks`` guard.  A task is
``(batch, partition, head, k block, v block)``; ``k_block`` is derived on the host from the
4096-lane budget (K=V=64 -> 64, K=V=128 -> 32, and the small-shape escalation of
DESIGN.md sec 5.2 halves it again while the grid would still be one task per core).  Per
chunk the kernel copies three strided tiles GM->UB, builds ``el/dec/ld`` from the chunk's
last gate row, gates ``k`` into the float32 tile ``kh[t,d]`` (the exponent is always <= 0
because the gate is non-increasing and the anchor is the chunk end, so there is no runtime
guard), widens ``v`` once, rescales the UB accumulator by ``dec[d]``, runs the
``C``-step outer-product contraction on 4096 lanes with the accumulator in a fragment
allocated *inside* the ``T.SimtVF`` frame, and writes the accumulator back once per chunk.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1     ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1     ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0     TILEOPS_TASK_DIR=/home/l00970450/src/tilelang-mlir-ascend/examples/gla_fwd     /home/l00970450/env/tileops-l1/bin/python3 _gla_fwd_h_summary_kernel.py --level all
"""
import argparse
import functools
import time
import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu
k3_CHUNK = 64
k3_PARTITION_CHUNKS = 16
k3_THREADS = 512
k3_VECTOR_CORES = 56
k3_LOG2E = 1.4426950408889634
k3_LANE_BUDGET = 4096
k3_MIN_TILE = 32
k3_UB_RESIDENT_LIMIT = 200 * 1024
k3_UB_CAPACITY = 253952
k3_H_BUILD_ARG = 2
k3__TORCH_TO_TL = {torch.float16: 'float16', torch.bfloat16: 'bfloat16', torch.float32: 'float32'}

def k3__partitioned(x, chunk_size, partition_chunks):
    """(B,S,H,D) -> (b, p, h, pc, c, d) float64, plus the partition/chunk counts.

    ``S = p * pc * c`` is checked, so the reinterpretation never mixes partitions.  The
    head axis is moved next to the partition axis: the token axis is split into
    (partition, chunk, token) first and only then permuted, which is the step a plain
    ``reshape`` gets wrong.
    """
    b, s, h, d = x.shape
    c, pc = (chunk_size, partition_chunks)
    if s % (c * pc):
        raise ValueError(f'seq_len={s} is not a whole number of {c * pc}-token partitions')
    p = s // (c * pc)
    return (x.detach().cpu().double().reshape(b, p, pc, c, h, d).permute(0, 1, 4, 2, 3, 5), p, pc, c)

def k3_golden_gla_fwd_h_summary(k, v, g_cumsum, chunk_size=k3_CHUNK, partition_chunks=k3_PARTITION_CHUNKS):
    """Per-token absolute form of the contract, in float64 -> (summaries, log_decays).

    ``summaries[b,p,h,d,vv] = sum_{s in partition} k[s,d] v[s,vv] 2^((G_end[d]-G[s,d])*log2e)``
    with ``G[s,d]`` the partition-absolute natural-log prefix sum, and
    ``log_decays[b,p,h,d] = sum_c gc_c[C-1,d]``.  Written from the contract only: no chunk
    anchor, no k-block fusion, no fp32 tile round trip -- it does not reproduce the kernel's
    structure.  Domain: a partition span up to ~900 log2 (float64 holds 2^1024); deeper
    gates use ``golden_gla_fwd_h_summary_chunked``.
    """
    kk, p, pc, c = k3__partitioned(k, chunk_size, partition_chunks)
    vv, _, _, _ = k3__partitioned(v, chunk_size, partition_chunks)
    gg, _, _, _ = k3__partitioned(g_cumsum, chunk_size, partition_chunks)
    glast = gg[..., c - 1, :]
    pre = torch.cumsum(glast, dim=3) - glast
    gabs = pre[..., None, :] + gg
    gend = pre[..., -1, :] + glast[..., -1, :]
    fac = torch.exp2((gend[..., None, None, :] - gabs) * k3_LOG2E)
    sums = torch.einsum('bphncd,bphncv->bphdv', kk * fac, vv)
    log_decays = glast.sum(dim=3)
    return (sums.float(), log_decays.float())

def k3_golden_gla_fwd_h_summary_chunked(k, v, g_cumsum, chunk_size=k3_CHUNK, partition_chunks=k3_PARTITION_CHUNKS):
    """Chunk-composed float64 reference (both factors <= 1, no exponent-range limit).

    ``h := h * 2^(gc_c[C-1]*log2e) + khat_c^T v_c`` over the partition's chunks, i.e. the
    contract's recurrence with the same telescoping identity the kernel uses, but with
    float64 arithmetic and no tile structure.  It is the fallback for gate spans beyond the
    per-token form's float64 domain and the cheap reference for the large shapes.
    """
    kk, p, pc, c = k3__partitioned(k, chunk_size, partition_chunks)
    vv, _, _, _ = k3__partitioned(v, chunk_size, partition_chunks)
    gg, _, _, _ = k3__partitioned(g_cumsum, chunk_size, partition_chunks)
    glast = gg[..., c - 1, :]
    khat = kk * torch.exp2((glast[..., None, :] - gg) * k3_LOG2E)
    per = torch.einsum('bphncd,bphncv->bphndv', khat, vv)
    state = torch.zeros_like(per[:, :, :, 0])
    for n in range(pc):
        state = state * torch.exp2(glast[..., n, :, None] * k3_LOG2E) + per[:, :, :, n]
    return (state.float(), glast.sum(dim=3).float())
k3_golden_gla_fwd_h_summary_kernel = k3_golden_gla_fwd_h_summary
k3_CUBE_CORES = 28
k3_CUBE_DTYPE = None

def k3__ub_bytes(dim_k, v_tile, dtype='float16', gate_dtype='float16'):
    """Task-level UB residency in bytes, per AIV (the two AIVs of a block split the k
    axis of the state and of the gated tile)."""
    c = k3_CHUNK
    half_k = dim_k // 2
    return c * half_k * 2 + c * half_k * 2 + c * v_tile * 2 + half_k * v_tile * 4 + c * half_k * 2 + 2 * half_k * 2 + 4 * half_k * 4

def k3__plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype, num_v_partitions, num_k_partitions):
    """Task decomposition and split-core numbers for one shape (one (b, p, h) per task).

    ``num_k_partitions`` is not used: one task owns the whole K axis, so the state stays
    in one L0C accumulator and is read back once per chunk (the fp32 kernel's plan fuses
    the same way after its escalation).  ``num_v_partitions`` is honoured.
    """
    if chunk_size != k3_CHUNK:
        raise ValueError(f"chunk_size must be {k3_CHUNK} (the contract's chunk axis), got {chunk_size}")
    if batch < 1 or heads < 1 or seq_len < 1:
        raise ValueError(f'invalid shape B={batch} S={seq_len} H={heads}')
    if seq_len % (chunk_size * partition_chunks):
        raise ValueError(f'seq_len={seq_len} is not a whole number of {chunk_size * partition_chunks}-token partitions (the upstream op refuses S % 1024 != 0)')
    if dim_k not in (64, 128) or dim_v not in (64, 128):
        raise ValueError(f'dim_k/dim_v must be in {{64, 128}}, got K={dim_k} V={dim_v}')
    if dim_k % 2:
        raise ValueError(f'dim_k={dim_k} must be even (the two AIVs split the k axis)')
    if dtype not in ('float16', 'bfloat16'):
        raise ValueError(f'dtype must be float16 or bfloat16 (16-bit activations), got {dtype}')
    if gate_dtype != 'float16':
        raise ValueError(f'gate_dtype must be float16 (the g_cumsum contract), got {gate_dtype}')
    if num_v_partitions < 1:
        raise ValueError(f'invalid v split vp={num_v_partitions}')
    if dim_v % num_v_partitions:
        raise ValueError(f'dim_v={dim_v} % num_v_partitions={num_v_partitions} must be 0')
    v_tile = dim_v // num_v_partitions
    if v_tile < 32:
        raise ValueError(f'v_tile={v_tile} falls below 32 elements (a 2-D UB row must be aligned)')
    npart = seq_len // (chunk_size * partition_chunks)
    tasks = batch * npart * heads * num_v_partitions
    grid = min(k3_CUBE_CORES, tasks)
    tpc = (tasks + grid - 1) // grid
    resident = k3__ub_bytes(dim_k, v_tile, dtype, gate_dtype)
    if resident > k3_UB_RESIDENT_LIMIT:
        raise ValueError(f'UB residency {resident} B exceeds the {k3_UB_RESIDENT_LIMIT} B bound')
    if resident > k3_UB_CAPACITY:
        raise ValueError(f'UB residency {resident} B exceeds the {k3_UB_CAPACITY} B capacity')
    return {'npart': npart, 'nv': num_v_partitions, 'k_block': dim_k, 'lanes': dim_k * v_tile, 'v_tile': v_tile, 'tasks': tasks, 'grid': grid, 'tpc': tpc, 'resident': resident}

def k3__make_main(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype, npart, nv, v_tile, tasks, grid, tpc):
    """The traced program: Cube GEMM for the chunk state, Vector for the gating.

    Per chunk of a partition, the chunk's state block is::

        S_c[d, vv] = sum_t k[t,d] * 2^((el[d] - gc[t,d]) log2 e) * v[t,vv]

    i.e. ``kh^T @ v`` with ``kh = k . 2^(el - gc)`` (``el`` = the chunk's last gate row, so
    the exponent is never positive).  One ``T.gemm(kh, v, acc, transpose_A=True)`` per chunk
    produces the (K, V) block into the fp32 L0C accumulator; ``dual_copy`` splits it into
    the two AIVs' halves of the k axis, and the Vector frame applies the chunk decay and
    adds it into the UB-resident half state.  The state never leaves UB between chunks.
    """
    c_len = chunk_size
    pc = partition_chunks
    cube_dtype = dtype
    vt = v_tile
    half_k = dim_k // 2
    half_c = c_len // 2
    lo_term = dtype == 'float16'

    @T.prim_func
    def k3_main(kin: T.Tensor((batch, seq_len, heads, dim_k), dtype), vin: T.Tensor((batch, seq_len, heads, dim_v), dtype), gin: T.Tensor((batch, seq_len, heads, dim_k), gate_dtype), ws: T.Tensor((batch, npart, heads, pc + 2, dim_k, dim_v), 'float32'), summaries: T.Tensor((batch, npart, heads, dim_k, dim_v), 'float32'), log_decays: T.Tensor((batch, npart, heads, dim_k), 'float32')):
        with T.Kernel(grid) as bx:
            kh_1 = T.alloc_l1((c_len, dim_k), cube_dtype)
            kl_1 = T.alloc_l1((c_len, dim_k), cube_dtype)
            v_1 = T.alloc_l1((c_len, vt), dtype)
            ka = T.alloc_l0a((c_len, dim_k), cube_dtype)
            kal = T.alloc_l0a((c_len, dim_k), cube_dtype)
            vb = T.alloc_l0b((c_len, vt), dtype)
            acc = T.alloc_l0c((dim_k, vt), 'float32')
            k_ub = T.alloc_shared((c_len // 2, dim_k), dtype)
            g_ub = T.alloc_shared((c_len // 2, dim_k), gate_dtype)
            kend = T.alloc_shared((1, dim_k), gate_dtype)
            kh_2 = T.alloc_shared((c_len // 2, dim_k), cube_dtype)
            kl_2 = T.alloc_shared((c_len // 2, dim_k), cube_dtype)
            fv = T.alloc_shared((c_len // 2, dim_k), 'float32')
            state = T.alloc_shared((half_k, vt), 'float32')
            delta = T.alloc_shared((half_k, vt), 'float32')
            dec = T.alloc_shared((dim_k,), 'float32')
            ld = T.alloc_shared((half_k,), 'float32')
            dt = T.alloc_shared((half_k,), 'float32')
            el = T.alloc_shared((dim_k,), 'float32')
            sh = T.alloc_shared((1,), 'int32')
            sh[0] = T.call_extern('int32', 'asc_get_sub_block_id')
            d0 = dim_k // 2 * sh[0]
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    ib = tk // (npart * heads * nv)
                    ip = tk // (heads * nv) % npart
                    ih = tk // nv % heads
                    iv = tk % nv
                    v0 = iv * vt
                    with T.SimtVF(threads=k3_THREADS):
                        for d, vv in T.Parallel(half_k, vt):
                            state[d, vv] = T.float32(0)
                        for d in T.Parallel(half_k):
                            ld[d] = T.float32(0)
                    for il in T.serial(pc):
                        cs = (ip * pc + il) * c_len
                        T.copy(state, ws[ib, ip, ih, il, d0:d0 + half_k, v0:v0 + vt])
                        T.copy(kin[ib, cs + half_c * sh[0]:cs + half_c * sh[0] + half_c, ih, :], k_ub)
                        T.copy(gin[ib, cs + half_c * sh[0]:cs + half_c * sh[0] + half_c, ih, :], g_ub)
                        T.copy(vin[ib, cs:cs + c_len, ih, v0:v0 + vt], v_1)
                        T.copy(gin[ib, cs + c_len - 1:cs + c_len, ih, :], kend)
                        with T.SimtVF(threads=k3_THREADS):
                            for d in T.Parallel(dim_k):
                                el[d] = T.cast(kend[0, d], 'float32')
                            for d in T.Parallel(dim_k):
                                dec[d] = T.exp2(el[d] * k3_LOG2E)
                            for d in T.Parallel(half_k):
                                dt[d] = T.exp2(ld[d] * k3_LOG2E)
                            for d in T.Parallel(half_k):
                                ld[d] = ld[d] + el[d0 + d]
                            for t, d in T.Parallel(half_c, dim_k):
                                fv[t, d] = T.cast(k_ub[t, d], 'float32') * T.exp2((el[d] - T.cast(g_ub[t, d], 'float32')) * k3_LOG2E)
                            for t, d in T.Parallel(half_c, dim_k):
                                kh_2[t, d] = T.cast(fv[t, d], cube_dtype)
                            if lo_term:
                                for t, d in T.Parallel(half_c, dim_k):
                                    kl_2[t, d] = T.cast(fv[t, d] - T.cast(kh_2[t, d], 'float32'), cube_dtype)
                        T.dual_copy(kh_2, kh_1)
                        T.copy(kh_1, ka)
                        if lo_term:
                            T.dual_copy(kl_2, kl_1)
                            T.copy(kl_1, kal)
                        T.copy(v_1, vb)
                        T.gemm(ka, vb, acc, transpose_A=True, clear_accum=True)
                        if lo_term:
                            T.gemm(kal, vb, acc, transpose_A=True, clear_accum=False)
                        T.dual_copy(acc, delta)
                        with T.SimtVF(threads=k3_THREADS):
                            for d, vv in T.Parallel(half_k, vt):
                                state[d, vv] = state[d, vv] * dec[d0 + d] + delta[d, vv]
                        T.copy(dt, ws[ib, ip, ih, pc + 1, il, d0:d0 + half_k])
                    T.copy(state, summaries[ib, ip, ih, d0:d0 + half_k, v0:v0 + vt])
                    if iv == 0:
                        T.copy(ld, log_decays[ib, ip, ih, d0:d0 + half_k])
                    T.copy(state, ws[ib, ip, ih, pc, d0:d0 + half_k, v0:v0 + vt])
                    with T.SimtVF(threads=k3_THREADS):
                        for d in T.Parallel(half_k):
                            dt[d] = T.exp2(ld[d] * k3_LOG2E)
                    T.copy(dt, ws[ib, ip, ih, pc + 1, pc, d0:d0 + half_k])
    return k3_main

@functools.lru_cache(maxsize=32)
def k3__compile(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype, npart, nv, v_tile, tasks, grid, tpc):
    """Compile one program.  The key is the full program-defining tuple."""
    program = k3__make_main(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype, npart, nv, v_tile, tasks, grid, tpc)
    compiled = tilelang.compile(program, target='ascend', out_idx=[-2, -1])

    def call(kin, vin, gin):
        """Same three-argument call as before; the state workspace is internal (r3)."""
        ws = chunk_state_ws(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks)
        return compiled(kin, vin, gin, ws)

    return call

@functools.lru_cache(maxsize=32)
def k3__gla_fwd_h_summary_kernel(batch: int, seq_len: int, heads: int, dim_k: int, dim_v: int, chunk_size: int, partition_chunks: int, dtype: str, gate_dtype: str, num_v_partitions: int=1, num_k_partitions: int=2):
    """Factory with the source's parameter list (DESIGN.md sec 0.2 / 10.2).

    Returns the source's build closure: the harness instantiates it with the harness's
    stage count (``factory(...)(config["h_num_stages"])``) and the compiled launch
    allocates both float32 outputs (``out_idx=[-2, -1]``); it is called as
    ``fn(k, v, g_cumsum)``.  The stage count is an identity only.
    """
    _tasks = batch * (seq_len // (chunk_size * partition_chunks)) * heads * num_v_partitions
    _nvp = num_v_partitions
    while _tasks * 2 <= k3_CUBE_CORES and dim_v // (_nvp * 2) >= k3_MIN_TILE:
        _nvp *= 2
        _tasks *= 2
    plan = k3__plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype, _nvp, num_k_partitions)

    def _summary_func(num_stages: int=2, threads: int=k3_THREADS):
        del num_stages, threads
        return k3__compile(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype, plan['npart'], plan['nv'], plan['v_tile'], plan['tasks'], plan['grid'], plan['tpc'])
    return _summary_func
k3_SUMMARIES_ATOL = 0.0001
k3_SUMMARIES_RTOL = 0.0003
k3_LOG_DECAYS_ATOL = 0.0
k3_LOG_DECAYS_RTOL = 1e-05
k3_GOLDEN_SPAN_LIMIT = 900.0

def k3__gate_increments(batch, nchunk, heads, dim_k, pattern, gen):
    """Per-token gate decrements, shape (b, nchunk, C, h, K), float32."""
    shape = (batch, nchunk, k3_CHUNK, heads, dim_k)
    if pattern in ('zero', 'saturate'):
        return torch.zeros(shape)
    if pattern == 'flat':
        return torch.full(shape, -0.1)
    if pattern in ('normal', 'nan'):
        return -torch.rand(shape, generator=gen) * 0.6
    if pattern == 'tiny':
        return -torch.rand(shape, generator=gen) * 0.002
    if pattern == 'wide':
        return -torch.rand(shape, generator=gen) * 1.5
    if pattern == 'deep':
        return torch.full(shape, -3.0)
    if pattern == 'subnormal':
        return torch.full(shape, -1.5)
    if pattern == 'spread':
        return (-torch.rand((1, 1, 1, 1, dim_k), generator=gen) * 2.0).expand(shape).clone()
    raise ValueError(f'unknown gate pattern {pattern}')

def k3__make_input(batch, seq_len, heads, dim_k, dim_v, dtype, seed=0, pattern='normal', value_scale=0.5, nan_channel=5):
    """Host input of the harness magnitudes plus the value-domain patterns of sec 8.3.

    ``g_cumsum`` is built the way the first launch builds it: per-token decrements summed
    inside each chunk and rounded to float16 once, so the kernel and the reference read the
    same float16 values.
    """
    gen = torch.Generator().manual_seed(seed)
    nchunk = seq_len // k3_CHUNK
    if pattern == 'saturate':
        k = torch.full((batch, seq_len, heads, dim_k), 60000.0)
        v = torch.full((batch, seq_len, heads, dim_v), 30000.0)
    else:
        k = torch.randn((batch, seq_len, heads, dim_k), generator=gen) * value_scale
        v = torch.randn((batch, seq_len, heads, dim_v), generator=gen) * value_scale
    inc = k3__gate_increments(batch, nchunk, heads, dim_k, 'zero' if pattern == 'saturate' else pattern, gen)
    g_cumsum = inc.cumsum(2).reshape(batch, seq_len, heads, dim_k).to(torch.float16)
    if pattern == 'nan':
        kf = k.reshape(batch, nchunk, k3_CHUNK, heads, dim_k).clone()
        kf[:, 1, 7, :, nan_channel] = float('nan')
        k = kf.reshape(batch, seq_len, heads, dim_k)
    return (k.to(dtype), v.to(dtype), g_cumsum)

def k3__span_log2(g_cumsum):
    """(partition span, chunk span) of the gate, in log2 units.

    Partition span = max_d |sum_c gc_c[C-1,d]| * log2e: the exponent range the per-token
    absolute form needs.  Chunk span = max |gc_c[C-1,d]| * log2e: the per-chunk factor.
    """
    b, s, h, dk = g_cumsum.shape
    gc = g_cumsum.detach().double().reshape(b, s // (k3_CHUNK * k3_PARTITION_CHUNKS), k3_PARTITION_CHUNKS, k3_CHUNK, h, dk)
    last = gc[:, :, :, k3_CHUNK - 1, :, :]
    total = last.sum(2)
    return (float(total.abs().amax()) * k3_LOG2E, float(last.abs().amax()) * k3_LOG2E)

def k3__stats(got, want, atol, rtol):
    """Tolerance statistics; NaN==NaN counts as agreement, any inf/NaN mismatch as a fault.

    A candidate NaN where the reference is finite and any inf/non-inf mismatch are counted
    as violations (a plain ``diff > bound`` test is False for NaN and would hide a broken
    path); a NaN residual is mapped to +inf so it can never pass.
    """
    g = got.detach().float().reshape(-1)
    w = want.detach().float().reshape(-1)
    both_nan = torch.isnan(g) & torch.isnan(w)
    nan_cand = int((torch.isnan(g) & ~torch.isnan(w)).sum())
    nan_lost = int((torch.isnan(w) & ~torch.isnan(g)).sum())
    inf_bad = int(((torch.isinf(g) != torch.isinf(w)) & ~both_nan).sum())
    d = (g - w).abs()
    d = torch.where(both_nan | (g == w), torch.zeros_like(d), d)
    d = torch.where(torch.isnan(d), torch.full_like(d, float('inf')), d)
    neq = int(((g != w) & ~both_nan).sum())
    bound = atol + rtol * w.abs()
    bad = d > bound
    viol = int(bad.sum())
    first = int(bad.nonzero()[0]) if viol else int(d.argmax()) if d.numel() else 0
    return {'neq': neq, 'nan_both': int(both_nan.sum()), 'worst_index': first, 'max_abs': float(d.max()) if d.numel() else 0.0, 'viol': viol, 'nan_cand': nan_cand, 'nan_lost': nan_lost, 'inf_bad': inf_bad, 'numel': d.numel()}

def k3__golden(k, v, g_cumsum, span_log2, force=None):
    """Pick the float64 reference: the per-token form inside its domain, else the chunked."""
    form = force or ('chunked' if span_log2 > k3_GOLDEN_SPAN_LIMIT else 'token')
    fn = k3_golden_gla_fwd_h_summary_chunked if form == 'chunked' else k3_golden_gla_fwd_h_summary
    return (fn(k, v, g_cumsum), form)

def k3__describe(plan):
    return f"kb={plan['k_block']} vt={plan['v_tile']} lanes={plan['lanes']} tasks={plan['tasks']} grid={plan['grid']} tpc={plan['tpc']} ub={plan['resident']}"
k3__MAX_DIFF = {}

def k3__record(dtype, name, stats_h, stats_ld):
    key = str(dtype).split('.')[-1]
    cur = k3__MAX_DIFF.setdefault(key, {'summaries': 0.0, 'log_decays': 0.0, 'cases': 0})
    cur['summaries'] = max(cur['summaries'], stats_h['max_abs'])
    cur['log_decays'] = max(cur['log_decays'], stats_ld['max_abs'])
    cur['cases'] += 1

def k3__run_case(name, batch, seq_len, heads, dim_k, dim_v, dtype, *, seed=0, pattern='normal', nvp=1, nkp=2, value_scale=0.5, golden_form=None, tag='L0', keep=False):
    """One call: host input -> kernel on device -> float64 reference on CPU -> tolerance.

    With ``keep`` the record also carries the host outputs, the reference, the compiled
    launch and its device arguments (needed by the write-coverage, bitwise and wall-clock
    checks); the plain tolerance rows drop them so the large cases do not pile up on both
    the host and the device.
    """
    k, v, g = k3__make_input(batch, seq_len, heads, dim_k, dim_v, dtype, seed=seed, pattern=pattern, value_scale=value_scale)
    plan = k3__plan(batch, seq_len, heads, dim_k, dim_v, k3_CHUNK, k3_PARTITION_CHUNKS, k3__TORCH_TO_TL[dtype], 'float16', nvp, nkp)
    fn = k3__gla_fwd_h_summary_kernel(batch, seq_len, heads, dim_k, dim_v, k3_CHUNK, k3_PARTITION_CHUNKS, k3__TORCH_TO_TL[dtype], 'float16', nvp, nkp)(k3_H_BUILD_ARG)
    got_h, got_ld = fn(k.to('npu'), v.to('npu'), g.to('npu'))
    torch.npu.synchronize()
    got_h = got_h.cpu().float()
    got_ld = got_ld.cpu().float()
    span_p, span_c = k3__span_log2(g)
    (ref_h, ref_ld), form = k3__golden(k, v, g, span_p, golden_form)
    stats_h = k3__stats(got_h, ref_h, k3_SUMMARIES_ATOL, k3_SUMMARIES_RTOL)
    stats_ld = k3__stats(got_ld, ref_ld, k3_LOG_DECAYS_ATOL, k3_LOG_DECAYS_RTOL)
    k3__record(dtype, name, stats_h, stats_ld)
    print(f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} V={dim_v} {str(dtype)[6:]} nvp={nvp} nkp={nkp} pattern={pattern} | {k3__describe(plan)} | span=[chunk {span_c:.1f}, partition {span_p:.1f}] golden={form} | sum max_abs={stats_h['max_abs']:.3e} viol={stats_h['viol']} neq={stats_h['neq']}/{stats_h['numel']} nan_both={stats_h['nan_both']} nan_cand={stats_h['nan_cand']}/{stats_h['nan_lost']} inf_bad={stats_h['inf_bad']} | ld max_abs={stats_ld['max_abs']:.3e} viol={stats_ld['viol']} neq={stats_ld['neq']}/{stats_ld['numel']}", flush=True)
    for label, stats in (('summaries', stats_h), ('log_decays', stats_ld)):
        if stats['viol'] or stats['nan_cand'] or stats['nan_lost'] or stats['inf_bad']:
            got = got_h if label == 'summaries' else got_ld
            ref = ref_h if label == 'summaries' else ref_ld
            flat = stats['worst_index']
            raise AssertionError(f"{tag} {name}: {label} has {stats['viol']} tolerance violations, {stats['nan_cand']} candidate NaN, {stats['nan_lost']} lost NaN, {stats['inf_bad']} inf mismatches (max_abs={stats['max_abs']:.6e}, flat index {flat}, got={got.reshape(-1)[flat].item():.6e}, ref={ref.reshape(-1)[flat].item():.6e})")
    record = {'name': name, 'plan': plan, 'stats_h': stats_h, 'stats_ld': stats_ld, 'golden': form}
    if keep:
        record.update(out_h=got_h, out_ld=got_ld, ref_h=ref_h, ref_ld=ref_ld, fn=fn, args=(k.to('npu'), v.to('npu'), g.to('npu')))
    return record

def k3__bitwise_diff(a, b):
    """Number of elements whose bit pattern differs (float32 inputs)."""
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum())

def k3__golden_probe_check():
    """Validate both float64 references against a pure-Python per-token sum (no reshape).

    The oracle of this operator has no in-repo implementation, so the reference is written
    from the contract.  This check is what keeps it honest: it walks the (B,S,H,K)/(B,S,H,V)
    tensors with plain indices -- no split/permute/einsum -- and compares the two vectorised
    forms at a few output elements.  A light gate is used so every chunk contributes: with a
    deep gate the partition-end anchor makes the early chunks invisible in both float64
    forms and the comparison would pass no matter how the axes were mapped.
    """
    k, v, g = k3__make_input(1, 1024, 2, 64, 64, torch.float16, seed=90, pattern='tiny')
    ref_h, ref_ld = k3_golden_gla_fwd_h_summary(k, v, g)
    alt_h, alt_ld = k3_golden_gla_fwd_h_summary_chunked(k, v, g)
    pc, c = (k3_PARTITION_CHUNKS, k3_CHUNK)
    b, s, h, dk = k.shape
    dv = v.shape[-1]
    k64, v64, g64 = (k.double(), v.double(), g.double())
    worst = 0.0
    for part, hh, d, vv in [(0, 0, 0, 0), (0, 1, 17, 63), (0, 0, 63, 5), (0, 1, 31, 32)]:
        gend = sum((float(g64[0, (part * pc + ci) * c + c - 1, hh, d]) for ci in range(pc)))
        total = 0.0
        pre = 0.0
        for ci in range(pc):
            for t in range(c):
                tok = (part * pc + ci) * c + t
                gabs = pre + float(g64[0, tok, hh, d])
                total += float(k64[0, tok, hh, d]) * float(v64[0, tok, hh, vv]) * 2.0 ** ((gend - gabs) * k3_LOG2E)
            pre += float(g64[0, (part * pc + ci) * c + c - 1, hh, d])
        want = float(ref_h[0, part, hh, d, vv])
        scale = max(abs(float(ref_h.abs().amax())), 1e-30)
        worst = max(worst, abs(total - want) / scale, abs(float(alt_h[0, part, hh, d, vv]) - want) / scale)
        assert abs(float(ref_ld[0, part, hh, d]) - gend) <= 1e-12 * max(abs(gend), 1.0), f'log_decays probe {part},{hh},{d}: {float(ref_ld[0, part, hh, d])} vs {gend}'
        assert float(alt_ld[0, part, hh, d]) == float(ref_ld[0, part, hh, d])
    denom = ref_h.abs().amax().clamp_min(1e-30)
    rel = float((ref_h - alt_h).abs().amax() / denom)
    assert worst < 1e-06, f'the golden disagrees with the per-token loop: rel={worst:.3e}'
    assert rel < 1e-06, f'the two float64 references disagree: rel={rel:.3e}'
    print(f'  OK L0-golden-probe: per-token loop vs both float64 forms rel={worst:.2e}, per-token vs chunked rel={rel:.2e}', flush=True)

def k3_run_L0():
    """DESIGN.md sec 8.3 L0-a .. L0-h (blocking)."""
    print('L0: contract cases (DESIGN.md sec 8.3)', flush=True)
    k3__golden_probe_check()
    case_a = k3__run_case('L0-a-fp16', 2, 1024, 4, 64, 64, torch.float16, seed=1, keep=True)
    assert case_a['plan']['tasks'] == 8 and case_a['plan']['k_block'] == 64, case_a['plan']
    k3__run_case('L0-b-bf16', 2, 1024, 4, 64, 64, torch.bfloat16, seed=2)
    k3__run_case('L0-c-p2', 2, 2048, 4, 64, 64, torch.bfloat16, seed=3)
    k3__run_case('L0-d-wide128', 1, 1024, 2, 128, 128, torch.bfloat16, seed=4)
    k3__run_case('L0-e-gate-zero', 2, 1024, 4, 64, 64, torch.float16, seed=5, pattern='zero')
    deep = k3__run_case('L0-f1-deep-decay', 2, 1024, 4, 64, 64, torch.bfloat16, seed=6, pattern='deep')
    assert deep['golden'] == 'chunked', deep['golden']
    k3__run_case('L0-f2-subnormal', 1, 1024, 2, 64, 64, torch.float16, seed=7, pattern='subnormal')
    k3__run_case('L0-f3-spread', 2, 1024, 4, 64, 64, torch.bfloat16, seed=8, pattern='spread')
    k3__run_case('L0-f4-saturate', 2, 1024, 4, 64, 64, torch.float16, seed=9, pattern='saturate')
    k3__run_case('L0-f5-nan', 2, 1024, 4, 64, 64, torch.bfloat16, seed=10, pattern='nan')
    fn = case_a['fn']
    k2, v2, g2 = k3__make_input(2, 1024, 4, 64, 64, torch.float16, seed=111)
    out2_h, out2_ld = fn(k2.to('npu'), v2.to('npu'), g2.to('npu'))
    torch.npu.synchronize()
    same_h = int((case_a['out_h'] == out2_h.cpu().float()).sum())
    same_ld = int((case_a['out_ld'] == out2_ld.cpu().float()).sum())
    print(f"  {('OK' if same_h == 0 and same_ld == 0 else 'WARN')} L0-g-write-coverage: identical elements summaries={same_h}/{case_a['out_h'].numel()} log_decays={same_ld}/{case_a['out_ld'].numel()}", flush=True)
    assert same_h == 0 and same_ld == 0, f'L0-g: {same_h} summaries / {same_ld} log_decays elements were not rewritten'
    case_h = k3__run_case('L0-h-vsplit', 2, 1024, 4, 64, 64, torch.float16, seed=1, nvp=2, keep=True)
    diff_ld = k3__bitwise_diff(case_h['out_ld'], case_a['out_ld'])
    diff_h = k3__bitwise_diff(case_h['out_h'], case_a['out_h'])
    print(f"  {('OK' if diff_ld == 0 and diff_h == 0 else 'WARN')} L0-h-vsplit-bitwise: diff summaries={diff_h} log_decays={diff_ld}", flush=True)
    assert diff_ld == 0, f'L0-h: {diff_ld} log_decays elements differ from the nvp=1 call'
    assert diff_h == 0, f'L0-h: {diff_h} summaries elements differ from the nvp=1 call'
k3_L1_WORKLOADS = [('gla-fwd-smoke', 2, 1024, 4, 64, 64, torch.bfloat16), ('prefill-2k', 2, 2048, 4, 64, 64, torch.bfloat16), ('prefill-4k', 2, 4096, 4, 64, 64, torch.bfloat16), ('prefill-8k', 2, 8192, 4, 64, 64, torch.bfloat16), ('prefill-16k', 2, 16384, 4, 64, 64, torch.bfloat16), ('prefill-8k-scaled', 2, 8192, 4, 64, 64, torch.bfloat16), ('prefill-4k-wide-128', 1, 4096, 16, 128, 128, torch.bfloat16), ('prefill-2k-fp16', 2, 2048, 4, 64, 64, torch.float16), ('prefill-16k-fp16', 2, 16384, 4, 64, 64, torch.float16)]

def k3_run_L1():
    """Every manifest workload (blocking)."""
    print('L1: manifest workloads (linear_attention.yaml)', flush=True)
    rows = []
    for idx, (name, batch, seq_len, heads, dim_k, dim_v, dtype) in enumerate(k3_L1_WORKLOADS):
        rows.append(k3__run_case(name, batch, seq_len, heads, dim_k, dim_v, dtype, seed=100 + idx, tag='L1'))
    got = {r['name']: r['plan'] for r in rows}
    assert (got['prefill-8k']['grid'], got['prefill-8k']['tpc']) == (56, 2), got['prefill-8k']
    assert (got['prefill-16k']['grid'], got['prefill-16k']['tpc']) == (56, 3), got['prefill-16k']
    assert (got['prefill-4k-wide-128']['grid'], got['prefill-4k-wide-128']['tpc']) == (56, 5)
    assert got['gla-fwd-smoke']['tasks'] < k3_VECTOR_CORES, got['gla-fwd-smoke']

def k3__bench(fn, args, iters=10, warmup=3, repeats=3):
    """Warm, repeated host wall clock (the first run of an idle device is up to 2.8x off).

    The chip cannot be profiled on the device side (CG-950-msopprof-device-unsupported), so
    this is a launch-included host measurement and only a relative reference: Stage 4 owns
    the absolute numbers.
    """
    for _ in range(warmup):
        fn(*args)
    torch.npu.synchronize()
    best = float('inf')
    samples = []
    for _ in range(repeats):
        begin = time.perf_counter()
        for _ in range(iters):
            fn(*args)
        torch.npu.synchronize()
        us = (time.perf_counter() - begin) / iters * 1000000.0
        samples.append(us)
        best = min(best, us)
    return (best, samples)

def k3_run_L2():
    """Large shapes: the vectorised float64 reference plus a wall-clock reference (advisory)."""
    print('L2: large shapes, wall clock only (not the Stage 4 measurement)', flush=True)
    cases = [('L2-16k', 2, 16384, 4, 64, 64, torch.bfloat16), ('L2-wide-128', 1, 4096, 16, 128, 128, torch.bfloat16), ('L2-8k-fp16', 2, 8192, 4, 64, 64, torch.float16)]
    failures = 0
    for name, batch, seq_len, heads, dim_k, dim_v, dtype in cases:
        try:
            case = k3__run_case(name, batch, seq_len, heads, dim_k, dim_v, dtype, seed=7, tag='L2', keep=True)
            plan = case['plan']
            us, samples = k3__bench(case['fn'], case['args'])
            mac = plan['tasks'] * k3_PARTITION_CHUNKS * plan['k_block'] * k3_CHUNK * plan['v_tile']
            read = batch * seq_len * heads * (2 * dim_k + dim_v) * 2
            written = batch * plan['npart'] * heads * dim_k * dim_v * 4
            print(f'  wall {name}: {us:.1f} us (warm, {len(samples)} repeats {[round(s, 1) for s in samples]}, launch included) = {mac / (us * 1e-06) / 1000000000.0:.1f} GMAC/s whole, {mac / (us * 1e-06) / k3_VECTOR_CORES / 1000000000.0:.2f} GMAC/s/core, {(read + written) / (us * 1e-06) / 1000000000000.0:.2f} TB/s', flush=True)
        except Exception as exc:
            failures += 1
            print(f'  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    if failures:
        print(f'  WARN L2: {failures}/{len(cases)} advisory cases did not pass', flush=True)

def k3_run_boundary():
    """Contract edges: small shapes, split variants, rerun identity, refusals (advisory)."""
    print('boundary: shape edges, split variants, rerun identity, refusals', flush=True)
    failures = 0

    def attempt(name, call):
        nonlocal failures
        try:
            call()
        except Exception as exc:
            failures += 1
            print(f'  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    attempt('bnd-b1h1', lambda: k3__run_case('bnd-b1h1', 1, 1024, 1, 64, 64, torch.bfloat16, seed=31, tag='boundary'))
    attempt('bnd-nkp1', lambda: k3__run_case('bnd-nkp1', 2, 1024, 4, 64, 64, torch.bfloat16, seed=2, nkp=1, tag='boundary'))
    attempt('bnd-nvp2-2k', lambda: k3__run_case('bnd-nvp2-2k', 2, 2048, 4, 64, 64, torch.bfloat16, seed=32, nvp=2, tag='boundary'))
    attempt('bnd-flat', lambda: k3__run_case('bnd-flat', 2, 1024, 4, 64, 64, torch.float16, seed=33, pattern='flat', tag='boundary'))
    attempt('bnd-wide', lambda: k3__run_case('bnd-wide', 2, 1024, 4, 64, 64, torch.float16, seed=34, pattern='wide', tag='boundary'))
    try:
        k, v, g = k3__make_input(2, 1024, 4, 64, 64, torch.bfloat16, seed=37)
        args = (k.to('npu'), v.to('npu'), g.to('npu'))
        fn_one = k3__gla_fwd_h_summary_kernel(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64, chunk_size=k3_CHUNK, partition_chunks=k3_PARTITION_CHUNKS, dtype='bfloat16', gate_dtype='float16', num_v_partitions=1, num_k_partitions=2)(2)
        fn_two = k3__gla_fwd_h_summary_kernel(2, 1024, 4, 64, 64, k3_CHUNK, k3_PARTITION_CHUNKS, 'bfloat16', 'float16', num_v_partitions=1, num_k_partitions=2)(2, k3_THREADS)
        one_h, one_ld = fn_one(*args)
        two_h, two_ld = fn_two(*args)
        torch.npu.synchronize()
        shapes_ok = tuple(one_h.shape) == (2, 1, 4, 64, 64) and tuple(one_ld.shape) == (2, 1, 4, 64) and (one_h.dtype == torch.float32) and (one_ld.dtype == torch.float32)
        same = k3__bitwise_diff(one_h.cpu(), two_h.cpu()) + k3__bitwise_diff(one_ld.cpu(), two_ld.cpu())
        print(f"  {('OK' if shapes_ok and same == 0 else 'WARN')} bnd-build-form: single-arg closure {tuple(one_h.shape)}/{one_ld.dtype}, two-arg closure differing elements={same}", flush=True)
        if not shapes_ok or same:
            failures += 1
    except Exception as exc:
        failures += 1
        print(f'  WARN bnd-build-form: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    try:
        k, v, g = k3__make_input(2, 8192, 4, 64, 64, torch.bfloat16, seed=36)
        fn = k3__gla_fwd_h_summary_kernel(2, 8192, 4, 64, 64, k3_CHUNK, k3_PARTITION_CHUNKS, 'bfloat16', 'float16', 1, 2)(k3_H_BUILD_ARG)
        args = (k.to('npu'), v.to('npu'), g.to('npu'))
        first_h, first_ld = fn(*args)
        first_h, first_ld = (first_h.cpu(), first_ld.cpu())
        second_h, second_ld = fn(*args)
        torch.npu.synchronize()
        diff = k3__bitwise_diff(first_h, second_h.cpu()) + k3__bitwise_diff(first_ld, second_ld.cpu())
        print(f"  {('OK' if diff == 0 else 'WARN')} bnd-rerun-identical: differing elements={diff}", flush=True)
        if diff:
            failures += 1
    except Exception as exc:
        failures += 1
        print(f'  WARN bnd-rerun-identical: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    refusals = [('bnd-refuse-s3000', dict(batch=2, seq_len=3000, heads=4, dim_k=64, dim_v=64)), ('bnd-refuse-s1536', dict(batch=2, seq_len=1536, heads=4, dim_k=64, dim_v=64)), ('bnd-refuse-chunk32', dict(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64, chunk_size=32)), ('bnd-refuse-k96', dict(batch=2, seq_len=1024, heads=4, dim_k=96, dim_v=64)), ('bnd-refuse-kp3', dict(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64, num_k_partitions=3)), ('bnd-refuse-vp4', dict(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64, num_v_partitions=4)), ('bnd-refuse-fp32', dict(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64, dtype='float32')), ('bnd-refuse-gate-bf16', dict(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64, gate_dtype='bfloat16')), ('bnd-refuse-b0', dict(batch=0, seq_len=1024, heads=4, dim_k=64, dim_v=64))]
    for name, kwargs in refusals:
        args = dict(batch=kwargs['batch'], seq_len=kwargs['seq_len'], heads=kwargs['heads'], dim_k=kwargs['dim_k'], dim_v=kwargs['dim_v'], chunk_size=kwargs.get('chunk_size', k3_CHUNK), partition_chunks=k3_PARTITION_CHUNKS, dtype=kwargs.get('dtype', 'bfloat16'), gate_dtype=kwargs.get('gate_dtype', 'float16'), num_v_partitions=kwargs.get('num_v_partitions', 1), num_k_partitions=kwargs.get('num_k_partitions', 2))
        try:
            k3__gla_fwd_h_summary_kernel(**args)
        except ValueError as exc:
            print(f'  OK {name}: ValueError: {str(exc)[:120]}', flush=True)
        else:
            failures += 1
            print(f'  WARN {name}: expected ValueError, the build was accepted', flush=True)
    if failures:
        print(f'  WARN boundary: {failures} advisory checks did not pass', flush=True)

def k3_main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', default='L0', choices=['L0', 'L1', 'L2', 'boundary', 'all'])
    args = parser.parse_args()
    checks = {'L0': k3_run_L0, 'L1': k3_run_L1, 'L2': k3_run_L2, 'boundary': k3_run_boundary}
    for run in checks.values() if args.level == 'all' else [checks[args.level]]:
        run()
    for dtype, best in sorted(k3__MAX_DIFF.items()):
        print(f"max_diff {dtype}: summaries={best['summaries']:.3e} log_decays={best['log_decays']:.3e} over {best['cases']} cases", flush=True)
    print('[PRECISION_PASS]')

# ===========================================================================
# kernel 4/5: _gla_fwd_h0_scan_kernel
# source: _gla_fwd_h0_scan_kernel.py
# ===========================================================================
"""_gla_fwd_h0_scan_kernel -- GLA dense prefill partition start-state scan (Ascend 950PR).

The fourth of the five ``GLAFwdOp`` launches (GPU source
``dense_prefill_partitioned.py:168-223``).  It folds the per-partition summaries that
``_gla_fwd_h_summary_kernel`` produces into the *true* start state of every partition:

    S_0 = initial_state[b,h,k,v]                  (has_initial_state=True)
    S_0 = 0                                       (has_initial_state=False, never read)
    S_p = S_{p-1} * 2^(log_decays[b,p-1,h,k]*log2e) + summaries[b,p-1,h,k,v]
    initial_states[b,p,h,k,v] = S_p               (written before the p-th fold)

Every ``(b,h,k,v)`` is an independent chain of length ``P-1``; ``P = S/1024`` comes from
``chunk_size=64`` and ``partition_chunks=16``.  Inputs and output are float32, so this
launch has no activation dtype.

NPU algorithm (DESIGN.md sec 0.6 R1-R4 / sec 3.3 / sec 5.5, programming mode ``simd``): one
persistent block per vector core (``grid = min(56, tasks)``) with an in-core
``T.serial(tpc)`` task loop and a runtime ``if tk < tasks`` guard.  A task is
``(batch, head, k block)``; ``k_block`` is derived on the host by DESIGN.md sec 5.2 from the
8192-lane budget and the "at least 32 tasks" rule (K=V=64 -> 16, K=V=128 -> 64), so every
task tile is contiguous in GM (``v`` is never split: a 128 B row with a 256 B stride would
halve the copy bandwidth).  Per partition the kernel stores the resident state UB->GM,
loads the partition's summary tile and its k-long log-decay row, converts the decay with
one ``exp2`` per k row, and folds on ``k_block*V`` lanes.  The fold of the *last* partition
is dead in the source (nothing reads the state afterwards), so only ``P-1`` folds are
executed and the last partition's summary is never loaded (DESIGN.md sec 1.6.1 O1).
``P = 1`` degrades to a copy; ``has_initial_state=False`` zero-fills the state inside the
VF frame and the traced program then has an ``initial_state`` parameter of shape ``(1,)``,
so reading the caller's placeholder is impossible by construction.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1     ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1     ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0     TILEOPS_TASK_DIR=/home/l00970450/src/tilelang-mlir-ascend/examples/gla_fwd     /home/l00970450/env/tileops-l1/bin/python3 _gla_fwd_h0_scan_kernel.py --level all
"""
import argparse
import functools
import time
import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu
k4_CHUNK_SIZE = 64
k4_PARTITION_CHUNKS = 16
k4_THREADS = 128
k4_VECTOR_CORES = 56
k4_LOG2E = 1.4426950408889634
k4_LANE_CAP = 8192
k4_TASKS_MIN = 32
k4_KB_CANDIDATES = (128, 64, 32, 16)
k4_MIN_TILE = 32
k4_UB_CAPACITY = 253952
k4_FP32_MAX = 3.4028234663852886e+38

def k4_golden_gla_fwd_h0_scan(summaries, log_decays, initial_state=None, as_dtype=torch.float32):
    """float64 left fold of the contract by plain indices ``(b,p,h,k,v)``.

    ``initial_states[b,p,h,k,v]`` is the state *entering* partition ``p``, i.e. the fold of
    the first ``p`` summaries -- the value is written before the p-th fold.  ``P = 1`` is
    therefore a copy of ``initial_state`` (zeros when absent); the last summary is never
    read.  Nothing of the kernel's structure appears here: no reshape, no permute, no
    broadcast, no k blocking, no hoisted decay, no task decomposition -- only the
    contract.  ``initial_state=None`` means "no state" (``S_0 = 0``, the caller's
    placeholder is not passed).
    """
    b, pn, h, k, v = summaries.shape
    sm = summaries.detach().double().tolist()
    ld = log_decays.detach().double().tolist()
    st = initial_state.detach().double().tolist() if initial_state is not None else None
    out = [[[[[0.0] * v for _ in range(k)] for _ in range(h)] for _ in range(pn)] for _ in range(b)]
    for ib in range(b):
        for ih in range(h):
            for ik in range(k):
                dec = [2.0 ** (ld[ib][pj][ih][ik] * k4_LOG2E) for pj in range(pn)]
                for iv in range(v):
                    s = st[ib][ih][ik][iv] if st is not None else 0.0
                    for pj in range(pn):
                        out[ib][pj][ih][ik][iv] = s
                        if pj + 1 < pn:
                            s = s * dec[pj] + sm[ib][pj][ih][ik][iv]
    return torch.tensor(out, dtype=torch.float64).to(as_dtype)
k4_golden_gla_fwd_h0_scan_kernel = k4_golden_gla_fwd_h0_scan

def k4__ub_bytes(k_block, dim_v):
    """Task-level UB residency in bytes: h_ub, s_ub, ld_ub, dec (DESIGN.md sec 4.5)."""
    return 2 * k_block * dim_v * 4 + 2 * k_block * 4

def k4__plan(batch, heads, num_partitions, dim_k, dim_v, block_v):
    """Task decomposition and split-core numbers for one shape.

    Raises ``ValueError`` for every call outside the contract (DESIGN.md sec 5.3) before
    anything is traced: the scan has no tail block, so a shape it cannot serve must be
    refused rather than padded.
    """
    if batch < 1 or heads < 1:
        raise ValueError(f'batch and heads must be >= 1, got B={batch} H={heads}')
    if num_partitions < 1:
        raise ValueError(f'num_partitions must be >= 1, got {num_partitions}')
    if dim_k not in (64, 128) or dim_v not in (64, 128):
        raise ValueError(f'dim_k/dim_v must be in {{64, 128}}, got K={dim_k} V={dim_v}')
    if dim_k % k4_MIN_TILE or dim_v < k4_MIN_TILE or dim_v % k4_MIN_TILE:
        raise ValueError(f'dim_k={dim_k} must be a multiple of {k4_MIN_TILE} and dim_v={dim_v} a multiple of {k4_MIN_TILE} (a 2-D UB row has to be 32-element aligned)')
    if block_v < 1 or dim_v % block_v:
        raise ValueError(f'block_v={block_v} must be a positive divisor of dim_v={dim_v} (hint argument)')
    kb_max = max((b for b in k4_KB_CANDIDATES if dim_k % b == 0 and b * dim_v <= k4_LANE_CAP), default=0)
    if kb_max == 0:
        raise ValueError(f'no k block keeps a {dim_v}-wide task tile inside the {k4_LANE_CAP}-lane budget (dim_k={dim_k})')
    feasible = [b for b in k4_KB_CANDIDATES if dim_k % b == 0 and b <= kb_max and (batch * heads * (dim_k // b) >= k4_TASKS_MIN)]
    k_block = max(feasible) if feasible else k4_KB_CANDIDATES[-1]
    nk = dim_k // k_block
    tasks = batch * heads * nk
    grid = min(k4_VECTOR_CORES, tasks)
    tpc = (tasks + grid - 1) // grid
    resident = k4__ub_bytes(k_block, dim_v)
    if resident > k4_UB_CAPACITY:
        raise ValueError(f'UB residency {resident} B exceeds the {k4_UB_CAPACITY} B capacity')
    return {'k_block': k_block, 'nk': nk, 'tasks': tasks, 'grid': grid, 'tpc': tpc, 'resident': resident, 'lanes': k_block * dim_v}

def k4__make_main(batch, heads, num_partitions, dim_k, dim_v, k_block, tasks, grid, tpc, threads, has_initial_state):
    """The traced program: DESIGN.md sec 3.3 with the plan's tile shape.

    Order of statements follows the source (store the state, then fold the partition's
    summary in) with the dead last fold removed.  ``has_initial_state`` and ``P > 1`` are
    Python booleans, so the parser visits only one branch (TIRParser.visit_if): the
    ``has_initial_state=False`` product has no access to ``initial_state`` at all.
    """
    pn = num_partitions
    nk = dim_k // k_block
    v = dim_v
    init_shape = (batch, heads, dim_k, dim_v) if has_initial_state else (1,)

    @T.prim_func
    def k4_main(summaries: T.Tensor((batch, pn, heads, dim_k, dim_v), 'float32'), log_decays: T.Tensor((batch, pn, heads, dim_k), 'float32'), initial_state: T.Tensor(init_shape, 'float32'), initial_states: T.Tensor((batch, pn, heads, dim_k, dim_v), 'float32')):
        with T.Kernel(grid) as bx:
            h_ub = T.alloc_shared((k_block, v), 'float32')
            s_ub = T.alloc_shared((k_block, v), 'float32')
            ld_ub = T.alloc_shared((k_block,), 'float32')
            dec = T.alloc_shared((k_block,), 'float32')
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    ib = tk // (heads * nk)
                    ih = tk // nk % heads
                    ik = tk % nk
                    k0 = ik * k_block
                    if has_initial_state:
                        T.copy(initial_state[ib, ih, k0:k0 + k_block, 0:v], h_ub)
                    else:
                        with T.SimtVF(threads=threads):
                            for d, vv in T.Parallel(k_block, v):
                                h_ub[d, vv] = T.float32(0)
                    if pn > 1:
                        for pj in T.serial(pn - 1):
                            T.copy(h_ub, initial_states[ib, pj, ih, k0:k0 + k_block, 0:v])
                            T.copy(summaries[ib, pj, ih, k0:k0 + k_block, 0:v], s_ub)
                            T.copy(log_decays[ib, pj, ih, k0:k0 + k_block], ld_ub)
                            with T.SimtVF(threads=threads):
                                for d in T.Parallel(k_block):
                                    dec[d] = T.exp2(ld_ub[d] * k4_LOG2E)
                                for d, vv in T.Parallel(k_block, v):
                                    h_ub[d, vv] = h_ub[d, vv] * dec[d] + s_ub[d, vv]
                    T.copy(h_ub, initial_states[ib, pn - 1, ih, k0:k0 + k_block, 0:v])
    return k4_main

@functools.lru_cache(maxsize=32)
def k4__compile(batch, heads, num_partitions, dim_k, dim_v, k_block, tasks, grid, tpc, threads, has_initial_state):
    """Compile one program; the key is the full program-defining tuple."""
    program = k4__make_main(batch, heads, num_partitions, dim_k, dim_v, k_block, tasks, grid, tpc, threads, has_initial_state)
    return tilelang.compile(program, target='ascend', out_idx=[-1])

@functools.lru_cache(maxsize=32)
def k4__gla_fwd_h0_scan_kernel(batch, heads, num_partitions, dim_k, dim_v, block_v=32, has_initial_state=True):
    """Factory with the source's parameter list (DESIGN.md sec 0.2 / 4.7).

    Returns the source's build closure ``_scan_func(threads=128)``: the harness
    instantiates it with no argument (``factory(...)()``, gla_fwd.py:382-389) while the GPU
    source passes ``config["scan_threads"]``, and both forms are accepted.  ``block_v`` is
    kept for signature compatibility and is only a hint -- the real k block comes from
    ``_plan`` (splitting v would break the tile's GM contiguity, DESIGN.md sec 5.2).
    ``threads`` only sets the VF thread domain.  The launch allocates ``initial_states``
    (``out_idx=[-1]``) and is called as ``fn(summaries, log_decays, initial_state)``.
    """
    plan = k4__plan(batch, heads, num_partitions, dim_k, dim_v, block_v)

    def _scan_func(threads=k4_THREADS):
        return k4__compile(batch, heads, num_partitions, dim_k, dim_v, plan['k_block'], plan['tasks'], plan['grid'], plan['tpc'], int(threads), bool(has_initial_state))
    return _scan_func
k4_RTOL = 1e-06
k4_ATOL_SCALE = 1e-06
k4__MAX_DIFF = {}

def k4__make_input(batch, heads, npart, dim_k, dim_v, seed=0, pattern='normal', scale=0.5, init_scale=0.5):
    """Host tensors ``(summaries, log_decays, initial_state)`` for one case.

    ``summaries`` / ``initial_state`` are the fp32 magnitudes the op produces (a partition
    summary is a contraction of 1024 gated outer products), ``log_decays`` is a natural-log
    sum, i.e. non-positive in practice.  The extreme patterns follow DESIGN.md sec 8.3.
    """
    gen = torch.Generator().manual_seed(seed)
    shape = (batch, npart, heads, dim_k, dim_v)
    if pattern == 'saturate':
        summaries = torch.full(shape, 2e+38)
    elif pattern == 'subnormal':
        summaries = torch.randn(shape, generator=gen) * 1e-40
    else:
        summaries = torch.randn(shape, generator=gen) * scale
    if pattern == 'zero':
        log_decays = torch.zeros((batch, npart, heads, dim_k))
    elif pattern == 'deep':
        log_decays = torch.full((batch, npart, heads, dim_k), -3.0)
    elif pattern == 'underflow':
        log_decays = torch.full((batch, npart, heads, dim_k), -149.0)
    elif pattern == 'span':
        per_channel = -torch.rand((batch, 1, heads, dim_k), generator=gen) * 60.0
        log_decays = per_channel.expand(batch, npart, heads, dim_k).clone()
    elif pattern in ('nan', 'dead'):
        log_decays = -torch.rand((batch, npart, heads, dim_k), generator=gen) * 1.5
    elif pattern == 'saturate':
        log_decays = torch.zeros((batch, npart, heads, dim_k))
    else:
        log_decays = -torch.rand((batch, npart, heads, dim_k), generator=gen) * 1.5
    if pattern == 'nan' and npart > 1:
        summaries = summaries.clone()
        summaries[0, 1, 0, 3, :] = float('nan')
    if pattern == 'inf' and npart > 1:
        summaries = summaries.clone()
        summaries[0, 1, 0, 3, 0] = float('inf')
    if pattern == 'dead' and npart > 1:
        summaries = summaries.clone()
        summaries[:, npart - 1] = float('nan')
        log_decays = log_decays.clone()
        log_decays[:, npart - 1] = float('nan')
    initial_state = torch.randn((batch, heads, dim_k, dim_v), generator=gen) * init_scale
    return (summaries, log_decays, initial_state)

def k4__stats(got, want, rtol=k4_RTOL, atol_scale=k4_ATOL_SCALE):
    """Tolerance statistics of the design's criterion (float64 reference).

    NaN in the same place counts as agreement; a candidate NaN where the reference is
    finite, a lost reference NaN and an inf mismatch are all counted as faults (a plain
    ``diff > bound`` test is False for NaN and would hide a broken path).  A candidate
    +-inf where the reference is a finite float32 overflow is not a fault (the source
    arithmetic overflows the same way).
    """
    g = got.detach().double().reshape(-1)
    w = want.detach().double().reshape(-1)
    both_nan = torch.isnan(g) & torch.isnan(w)
    nan_cand = int((torch.isnan(g) & ~torch.isnan(w)).sum())
    nan_lost = int((torch.isnan(w) & ~torch.isnan(g)).sum())
    sat = torch.isinf(g) & torch.isfinite(w) & (w.abs() > 0.5 * k4_FP32_MAX)
    inf_bad = int(((torch.isinf(g) != torch.isinf(w)) & ~both_nan & ~sat).sum())
    d = (g - w).abs()
    d = torch.where(both_nan | (g == w) | sat, torch.zeros_like(d), d)
    d = torch.where(torch.isnan(d), torch.full_like(d, float('inf')), d)
    finite_w = torch.isfinite(w)
    scale = float(w[finite_w].abs().amax()) if bool(finite_w.any()) else 0.0
    bound = rtol * w.abs() + atol_scale * scale
    bad = d > bound
    viol = int(bad.sum())
    safe_bound = torch.where(torch.isfinite(bound) & (bound > 0), bound, torch.full_like(bound, float('inf')))
    ratio = float((d / safe_bound).max()) if d.numel() else 0.0
    worst = int(bad.nonzero()[0]) if viol else int(d.argmax()) if d.numel() else 0
    return {'neq': int(((g != w) & ~both_nan).sum()), 'nan_both': int(both_nan.sum()), 'nan_cand': nan_cand, 'nan_lost': nan_lost, 'inf_bad': inf_bad, 'max_abs': float(d.max()) if d.numel() else 0.0, 'tol_ratio': ratio, 'scale': scale, 'viol': viol, 'worst_index': worst, 'numel': int(d.numel())}

def k4__describe(plan):
    return f"kb={plan['k_block']} lanes={plan['lanes']} tasks={plan['tasks']} grid={plan['grid']} tpc={plan['tpc']} ub={plan['resident']}"

def k4__record(tag, stats):
    cur = k4__MAX_DIFF.setdefault(tag, {'max_abs': 0.0, 'tol_ratio': 0.0, 'cases': 0})
    cur['max_abs'] = max(cur['max_abs'], stats['max_abs'])
    cur['tol_ratio'] = max(cur['tol_ratio'], stats['tol_ratio'])
    cur['cases'] += 1

def k4__run_case(name, batch, heads, npart, dim_k, dim_v, *, seed=0, pattern='normal', has_initial_state=True, block_v=32, threads=k4_THREADS, tag='L0', keep=False):
    """One call: host input -> kernel on device -> float64 contract on CPU -> tolerance.

    With ``keep`` the record also carries the host output, the reference, the compiled
    launch and the device arguments (needed by the write-coverage, bitwise and wall-clock
    checks); plain tolerance rows drop them.
    """
    summaries, log_decays, initial = k4__make_input(batch, heads, npart, dim_k, dim_v, seed=seed, pattern=pattern)
    plan = k4__plan(batch, heads, npart, dim_k, dim_v, block_v)
    fn = k4__gla_fwd_h0_scan_kernel(batch, heads, npart, dim_k, dim_v, block_v=block_v, has_initial_state=has_initial_state)(threads)
    if has_initial_state:
        dev_state = initial.npu()
        ref_state = initial
    else:
        dev_state = torch.full((1,), float('nan')).npu()
        ref_state = None
    args = (summaries.npu(), log_decays.npu(), dev_state)
    got = fn(*args)
    torch.npu.synchronize()
    got = got.cpu()
    ref = k4_golden_gla_fwd_h0_scan(summaries, log_decays, ref_state, as_dtype=torch.float64)
    if tuple(got.shape) != tuple(ref.shape):
        raise AssertionError(f'{tag} {name}: output shape {tuple(got.shape)} != {tuple(ref.shape)}')
    stats = k4__stats(got, ref)
    k4__record(tag, stats)
    print(f"  OK {name}: B={batch} H={heads} P={npart} K={dim_k} V={dim_v} init={has_initial_state} pattern={pattern} | {k4__describe(plan)} | max_abs={stats['max_abs']:.3e} bound_ratio={stats['tol_ratio']:.3f} viol={stats['viol']} neq={stats['neq']}/{stats['numel']} nan_both={stats['nan_both']} nan_cand={stats['nan_cand']}/{stats['nan_lost']} inf_bad={stats['inf_bad']}", flush=True)
    if stats['viol'] or stats['nan_cand'] or stats['nan_lost'] or stats['inf_bad']:
        flat = stats['worst_index']
        raise AssertionError(f"{tag} {name}: {stats['viol']} tolerance violations, {stats['nan_cand']} candidate NaN, {stats['nan_lost']} lost NaN, {stats['inf_bad']} inf mismatches (max_abs={stats['max_abs']:.6e}, flat index {flat}, got={got.reshape(-1)[flat].item():.6e}, ref={ref.reshape(-1)[flat].item():.6e})")
    record = {'name': name, 'plan': plan, 'stats': stats, 'out': got, 'ref': ref}
    if keep:
        record.update(fn=fn, args=args)
    return record

def k4__bitwise_diff(a, b):
    """Number of elements whose float32 bit pattern differs."""
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum())

def k4__fold_fp64(summaries, log_decays, initial_state):
    """Vectorised float64 fold: a value check for the plain-index golden, not the oracle.

    Only ``[b, p]`` slices are used -- no reshape / permute / broadcast over the output
    axes -- so it cannot share an axis-mapping mistake with the kernel, and it is
    mathematically the same recurrence as ``golden_gla_fwd_h0_scan``.
    """
    sm = summaries.detach().double()
    ld = log_decays.detach().double()
    if initial_state is None:
        s = torch.zeros(tuple(sm.shape[0:1]) + tuple(sm.shape[2:]), dtype=torch.float64)
    else:
        s = initial_state.detach().double().clone()
    out = torch.empty_like(sm)
    for pj in range(sm.shape[1]):
        out[:, pj] = s
        if pj + 1 < sm.shape[1]:
            s = s * torch.exp2(ld[:, pj] * k4_LOG2E)[..., None] + sm[:, pj]
    return out

def k4__golden_selfcheck():
    """Validate the golden against two structurally different evaluations of the contract.

    The operator has no in-repo reference for this sub-kernel, so the oracle is written
    from the contract; this check is what keeps it honest.  It uses a case with distinct
    per-(b,h,k,v) values and a light decay, so every partition contributes visibly (a deep
    decay would make the early partitions invisible in every form).
    """
    gen = torch.Generator().manual_seed(90)
    shape = (2, 3, 2, 64, 64)
    summaries = torch.randn(shape, generator=gen) * 0.5
    log_decays = -torch.rand((2, 3, 2, 64), generator=gen) * 0.5
    initial = torch.randn((2, 2, 64, 64), generator=gen) * 0.5
    ref = k4_golden_gla_fwd_h0_scan(summaries, log_decays, initial, as_dtype=torch.float64)
    alt = k4__fold_fp64(summaries, log_decays, initial)
    denom = float(ref.abs().amax())
    rel_fold = float((ref - alt).abs().amax() / denom)
    worst = 0.0
    sm, ld = (summaries.double(), log_decays.double())
    for ib, ih, ik, iv in [(0, 0, 0, 0), (0, 1, 17, 63), (1, 1, 63, 5), (1, 0, 31, 32)]:
        s0 = float(initial[ib, ih, ik, iv])
        dec = [2.0 ** (float(ld[ib, pj, ih, ik]) * k4_LOG2E) for pj in range(3)]
        prod = 1.0
        for pj in range(3):
            acc = s0 * prod
            suffix = 1.0
            for j in range(pj - 1, -1, -1):
                acc += suffix * float(sm[ib, j, ih, ik, iv])
                suffix *= dec[j]
            got = float(ref[ib, pj, ih, ik, iv])
            worst = max(worst, abs(acc - got) / denom)
            prod *= dec[pj]
    one = k4_golden_gla_fwd_h0_scan(summaries[:, 0:1], log_decays[:, 0:1], initial, as_dtype=torch.float64)
    copy_diff = float((one[:, 0] - initial.double()).abs().amax())
    zero = k4_golden_gla_fwd_h0_scan(summaries, log_decays, None, as_dtype=torch.float64)
    assert float(zero[:, 0].abs().amax()) == 0.0, 'P=0 state of the no-init path is not zero'
    print(f'  OK L0-golden-probe: closed form rel={worst:.2e}, vectorised fold rel={rel_fold:.2e}, P=1 copy diff={copy_diff:.2e}', flush=True)
    assert worst < 1e-12, f'the plain-index golden disagrees with the closed form: {worst:.3e}'
    assert rel_fold < 1e-12, f'golden vs vectorised fold: {rel_fold:.3e}'
    assert copy_diff == 0.0, f'P=1 is not a bit-exact copy: {copy_diff:.3e}'

def k4_run_L0():
    """DESIGN.md sec 8.3 L0-a .. L0-i (blocking)."""
    print('L0: contract cases (DESIGN.md sec 8.3)', flush=True)
    k4__golden_selfcheck()
    case_a = k4__run_case('L0-a-p1-copy', 2, 4, 1, 64, 64, seed=1, keep=True)
    assert (case_a['plan']['k_block'], case_a['plan']['lanes']) == (16, 1024), case_a['plan']
    assert (case_a['plan']['tasks'], case_a['plan']['grid'], case_a['plan']['tpc']) == (32, 32, 1), case_a['plan']
    assert case_a['stats']['neq'] == 0, f"L0-a: P=1 is not a bit-exact copy ({case_a['stats']['neq']} elements differ)"
    case_b = k4__run_case('L0-b-p2-dead-summary', 2, 4, 2, 64, 64, seed=2, pattern='dead')
    assert case_b['stats']['nan_both'] == 0, f"L0-b: the dead summary was read ({case_b['stats']['nan_both']} NaN outputs)"
    k4__run_case('L0-c1-p4', 2, 4, 4, 64, 64, seed=3)
    k4__run_case('L0-c2-p8', 2, 4, 8, 64, 64, seed=4)
    case_d = k4__run_case('L0-d-wide128', 1, 16, 4, 128, 128, seed=5)
    assert (case_d['plan']['k_block'], case_d['plan']['lanes']) == (64, 8192), case_d['plan']
    k4__run_case('L0-e-no-init', 2, 4, 2, 64, 64, seed=6, has_initial_state=False)
    k4__run_case('L0-f1-zero-decay', 2, 4, 4, 64, 64, seed=7, pattern='zero')
    k4__run_case('L0-f2-deep-decay', 2, 4, 4, 64, 64, seed=8, pattern='deep')
    k4__run_case('L0-f3-underflow', 2, 4, 4, 64, 64, seed=9, pattern='underflow')
    k4__run_case('L0-f4-span', 2, 4, 4, 64, 64, seed=10, pattern='span')
    k4__run_case('L0-f5-subnormal', 2, 4, 4, 64, 64, seed=11, pattern='subnormal')
    k4__run_case('L0-f6-nan', 2, 4, 4, 64, 64, seed=12, pattern='nan')
    k4__run_case('L0-f7-inf', 2, 4, 4, 64, 64, seed=13, pattern='inf')
    k4__run_case('L0-f8-saturate', 2, 4, 4, 64, 64, seed=14, pattern='saturate')
    case_g = k4__run_case('L0-g-write-coverage', 2, 4, 4, 64, 64, seed=1, keep=True)
    other = k4__make_input(2, 4, 4, 64, 64, seed=111)
    out2 = case_g['fn'](other[0].npu(), other[1].npu(), other[2].npu())
    torch.npu.synchronize()
    same = int((case_g['out'] == out2.cpu().float()).sum())
    print(f"  {('OK' if same == 0 else 'WARN')} L0-g-write-coverage: identical elements={same}/{case_g['out'].numel()}", flush=True)
    assert same == 0, f'L0-g: {same} elements were not rewritten'
    again = case_g['fn'](*case_g['args'])
    torch.npu.synchronize()
    diff = k4__bitwise_diff(case_g['out'], again.cpu())
    print(f"  {('OK' if diff == 0 else 'WARN')} L0-h-rerun-identical: differing elements={diff}", flush=True)
    assert diff == 0, f'L0-h: {diff} elements differ between two identical calls'
    case_i = k4__run_case('L0-i-p1-no-init', 2, 4, 1, 64, 64, seed=15, has_initial_state=False)
    assert float(case_i['out'].abs().max()) == 0.0, f"L0-i: P=1 without an initial state is not zero ({float(case_i['out'].abs().max()):.3e})"
k4_L1_WORKLOADS = [('gla-fwd-smoke', 2, 4, 1, 64, 64, False), ('prefill-2k', 2, 4, 2, 64, 64, False), ('prefill-4k', 2, 4, 4, 64, 64, True), ('prefill-8k', 2, 4, 8, 64, 64, False), ('prefill-16k', 2, 4, 16, 64, 64, True), ('prefill-8k-scaled', 2, 4, 8, 64, 64, False), ('prefill-4k-wide-128', 1, 16, 4, 128, 128, True), ('prefill-2k-fp16', 2, 4, 2, 64, 64, False), ('prefill-16k-fp16', 2, 4, 16, 64, 64, True)]

def k4__l1g_composite():
    """Scan composed with the summary contract equals the op's per-token recurrence.

    Independent of both kernels: the state entering each 1024-token partition is
    accumulated token by token (``S <- e^{g_t} S + k_t v_t^T``), while
    ``summaries``/``log_decays`` are built from the h_summary contract in float64 and fed
    to this sub-kernel's golden.  Both sides are float64, so the agreement is at the
    rounding level (1e-12 relative), which is the strongest evidence that the scan's
    contract is the one the op needs (DESIGN.md sec 8.3 L1-g).
    """
    batch, heads, dim_k, dim_v, npart = (1, 1, 64, 64, 2)
    pc, c = (k4_PARTITION_CHUNKS, k4_CHUNK_SIZE)
    seq = npart * pc * c
    gen = torch.Generator().manual_seed(2024)
    k = torch.randn((batch, seq, heads, dim_k), generator=gen) * 0.5
    v = torch.randn((batch, seq, heads, dim_v), generator=gen) * 0.5
    g = -torch.rand((batch, seq, heads, dim_k), generator=gen) * 0.002
    initial = torch.randn((batch, heads, dim_k, dim_v), generator=gen) * 0.5
    k64, v64, g64 = (k.double(), v.double(), g.double())
    state = initial.double().clone()
    entered = []
    for t in range(seq):
        if t % (pc * c) == 0:
            entered.append(state.clone())
        state = state * torch.exp(g64[0, t].unsqueeze(-1)) + torch.outer(k64[0, t, 0], v64[0, t, 0])[None]
    summaries = torch.zeros((batch, npart, heads, dim_k, dim_v), dtype=torch.float64)
    log_decays = torch.zeros((batch, npart, heads, dim_k), dtype=torch.float64)
    for ip in range(npart):
        acc = torch.zeros((batch, heads, dim_k, dim_v), dtype=torch.float64)
        ld = torch.zeros((batch, heads, dim_k), dtype=torch.float64)
        for ci in range(pc):
            base = (ip * pc + ci) * c
            gc = torch.cumsum(g64[:, base:base + c], dim=1)
            glast = gc[:, -1]
            khat = k64[:, base:base + c] * torch.exp2((glast[:, None] - gc) * k4_LOG2E)
            acc = acc * torch.exp2(glast * k4_LOG2E)[..., None] + torch.einsum('bchk,bchv->bhkv', khat, v64[:, base:base + c])
            ld = ld + glast
        summaries[:, ip] = acc
        log_decays[:, ip] = ld
    scan = k4_golden_gla_fwd_h0_scan(summaries, log_decays, initial.double(), as_dtype=torch.float64)
    want = torch.stack(entered, dim=1)
    denom = float(want.abs().amax())
    rel = float((scan - want).abs().amax() / denom)
    print(f"  {('OK' if rel < 1e-12 else 'WARN')} L1-g-composite: scan vs per-token recurrence rel={rel:.2e} (B={batch} P={npart} S={seq} K={dim_k} V={dim_v})", flush=True)
    assert rel < 1e-12, f'L1-g: the scan disagrees with the token recurrence: rel={rel:.3e}'

def k4_run_L1():
    """Every manifest workload plus the op-level composite check (blocking)."""
    print('L1: manifest workloads (linear_attention.yaml) + op-level composite', flush=True)
    plans = {}
    for idx, (name, batch, heads, npart, dim_k, dim_v, seeded) in enumerate(k4_L1_WORKLOADS):
        case = k4__run_case(name, batch, heads, npart, dim_k, dim_v, seed=100 + idx, has_initial_state=seeded, tag='L1')
        plans[name] = case['plan']
    for name, plan in plans.items():
        assert (plan['tasks'], plan['grid'], plan['tpc']) == (32, 32, 1), (name, plan)
    assert plans['prefill-4k-wide-128']['lanes'] == 8192, plans['prefill-4k-wide-128']
    assert plans['prefill-16k']['lanes'] == 1024, plans['prefill-16k']
    k4__l1g_composite()

def k4__bench_legs(legs, rounds=5, iters=20, warmup=5):
    """Interleaved, warm, batched host wall clock; returns the min per leg.

    This chip cannot be profiled on the device side (CG-950-msopprof-device-unsupported) and
    the board is shared, so the discipline matters: (a) warm up every leg, (b) time whole
    batches of launches instead of one launch per synchronise (the host submit then overlaps
    the previous launch, which removes most of the per-call API floor), (c) run the legs
    round-robin so a contention burst hits every leg, and (d) take the minimum.  The result
    still includes the launch, so it is a relative reference: Stage 4 owns the absolute
    measurements.
    """
    for _leg in legs:
        for _ in range(warmup):
            _leg['fn'](*_leg['args'])
    torch.npu.synchronize()
    for leg in legs:
        leg['us'] = float('inf')
    for _ in range(rounds):
        for leg in legs:
            begin = time.perf_counter()
            for _ in range(iters):
                leg['fn'](*leg['args'])
            torch.npu.synchronize()
            leg['us'] = min(leg['us'], (time.perf_counter() - begin) / iters * 1000000.0)
    return legs

def k4_run_L2():
    """Wall clock of the manifest shapes (advisory: never blocks the verdict)."""
    print('L2: wall clock (warm, batched launches, interleaved rounds; not the Stage 4 measurement)', flush=True)
    cases = [('L2-16k', 2, 4, 16, 64, 64, True), ('L2-wide-128', 1, 16, 4, 128, 128, True), ('L2-8k', 2, 4, 8, 64, 64, False), ('L2-2k', 2, 4, 2, 64, 64, False), ('L2-floor-p1', 2, 4, 1, 64, 64, True)]
    legs = []
    failures = 0
    for name, batch, heads, npart, dim_k, dim_v, seeded in cases:
        try:
            case = k4__run_case(name, batch, heads, npart, dim_k, dim_v, seed=7, has_initial_state=seeded, tag='L2', keep=True)
            legs.append({'name': name, 'fn': case['fn'], 'args': case['args'], 'moved': 2 * batch * npart * heads * dim_k * dim_v * 4})
        except Exception as exc:
            failures += 1
            print(f'  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    if legs:
        k4__bench_legs(legs)
        for leg in legs:
            us = leg['us']
            print(f"  wall {leg['name']}: {us:.2f} us (warm, min of 5 interleaved rounds x 20 launches, launch included) | {leg['moved'] / 1000000.0:.2f} MB moved = {leg['moved'] / (us * 1e-06) / 1000000000000.0:.2f} TB/s", flush=True)
        floor = next((leg['us'] for leg in legs if leg['name'] == 'L2-floor-p1'), None)
        if floor is not None:
            for leg in legs:
                if leg['name'] == 'L2-floor-p1':
                    continue
                print(f"  diff {leg['name']}: +{leg['us'] - floor:.2f} us over the P=1 floor ({leg['moved'] / 1000000.0:.2f} MB, launch floor cancels)", flush=True)
    if failures:
        print(f'  WARN L2: {failures}/{len(cases)} advisory cases did not pass', flush=True)

def k4_run_boundary():
    """Contract edges, build forms, rerun identity and refusals (advisory)."""
    print('boundary: shape edges, build forms, rerun identity, refusals', flush=True)
    failures = 0

    def attempt(name, call):
        nonlocal failures
        try:
            call()
        except Exception as exc:
            failures += 1
            print(f'  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    attempt('bnd-b1h1', lambda: k4__run_case('bnd-b1h1', 1, 1, 1, 64, 64, seed=31, tag='boundary'))
    attempt('bnd-p3', lambda: k4__run_case('bnd-p3', 2, 4, 3, 64, 64, seed=32, tag='boundary'))

    def tpc2():
        first = k4__run_case('bnd-tpc2', 4, 16, 2, 64, 64, seed=33, tag='boundary', keep=True)
        plan = first['plan']
        assert (plan['tasks'], plan['grid'], plan['tpc']) == (64, 56, 2), plan
        again = first['fn'](*first['args'])
        torch.npu.synchronize()
        diff = k4__bitwise_diff(first['out'], again.cpu())
        print(f"  {('OK' if diff == 0 else 'WARN')} bnd-tpc2-rerun: differing elements={diff}", flush=True)
        assert diff == 0, f'bnd-tpc2: {diff} elements differ on a second call'
    attempt('bnd-tpc2', tpc2)

    def block_v_hint():
        base = k4__run_case('bnd-blockv-base', 2, 4, 4, 64, 64, seed=34, block_v=32, tag='boundary', keep=True)
        for hint in (16, 64):
            other = k4__run_case('bnd-blockv-%d' % hint, 2, 4, 4, 64, 64, seed=34, block_v=hint, tag='boundary', keep=True)
            diff = k4__bitwise_diff(base['out'], other['out'])
            assert other['plan'] == base['plan'], (hint, other['plan'])
            print(f"  {('OK' if diff == 0 else 'WARN')} bnd-blockv-{hint}: differing elements={diff}", flush=True)
            assert diff == 0, f'bnd-blockv-{hint}: {diff} elements differ'
    attempt('bnd-blockv', block_v_hint)

    def build_form():
        summaries, log_decays, initial = k4__make_input(2, 4, 4, 64, 64, seed=37)
        args = (summaries.npu(), log_decays.npu(), initial.npu())
        zero_arg = k4__gla_fwd_h0_scan_kernel(2, 4, 4, 64, 64)()
        one_arg = k4__gla_fwd_h0_scan_kernel(2, 4, 4, 64, 64)(128)
        wide = k4__gla_fwd_h0_scan_kernel(2, 4, 4, 64, 64)(256)
        base = zero_arg(*args).cpu()
        same_one = k4__bitwise_diff(base, one_arg(*args).cpu())
        same_wide = k4__bitwise_diff(base, wide(*args).cpu())
        print(f"  {('OK' if same_one == 0 and same_wide == 0 else 'WARN')} bnd-build-form: tuple={tuple(base.shape)} dtype={base.dtype}, (128) differs by {same_one}, (256) differs by {same_wide}", flush=True)
        assert same_one == 0 and same_wide == 0
    attempt('bnd-build-form', build_form)
    refusals = [('bnd-refuse-k96', dict(dim_k=96)), ('bnd-refuse-v32', dict(dim_v=32)), ('bnd-refuse-p0', dict(npart=0)), ('bnd-refuse-p-neg', dict(npart=-1)), ('bnd-refuse-blockv0', dict(block_v=0)), ('bnd-refuse-blockv3', dict(block_v=3)), ('bnd-refuse-b0', dict(batch=0)), ('bnd-refuse-h0', dict(heads=0))]
    for name, over in refusals:
        kwargs = dict(batch=2, heads=4, npart=2, dim_k=64, dim_v=64, block_v=32)
        kwargs.update(over)
        try:
            k4__gla_fwd_h0_scan_kernel(kwargs['batch'], kwargs['heads'], kwargs['npart'], kwargs['dim_k'], kwargs['dim_v'], block_v=kwargs['block_v'])
        except ValueError as exc:
            print(f'  OK {name}: ValueError: {str(exc)[:110]}', flush=True)
        else:
            failures += 1
            print(f'  WARN {name}: expected ValueError, the build was accepted', flush=True)
    if failures:
        print(f'  WARN boundary: {failures} advisory checks did not pass', flush=True)

def k4_main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', default='L0', choices=['L0', 'L1', 'L2', 'boundary', 'all'])
    args = parser.parse_args()
    checks = {'L0': k4_run_L0, 'L1': k4_run_L1, 'L2': k4_run_L2, 'boundary': k4_run_boundary}
    for run in checks.values() if args.level == 'all' else [checks[args.level]]:
        run()
    for tag, best in sorted(k4__MAX_DIFF.items()):
        print(f"max_diff {tag}: max_abs={best['max_abs']:.3e} worst_bound_ratio={best['tol_ratio']:.3f} over {best['cases']} cases", flush=True)
    print('[PRECISION_PASS]')

# ===========================================================================
# kernel 5/5: _gla_fwd_partitioned_replay_kernel
# source: _gla_fwd_partitioned_replay_kernel.py
# ===========================================================================
"""_gla_fwd_partitioned_replay_kernel -- GLA dense-prefill partition replay (Stage 4 r3).

The fifth and last launch of ``GLAFwdOp``.  Every chunk of every partition emits its 64
token rows of ``o`` from the state that the recurrence holds at that chunk's start::

    h_ch = 2^{G_ch} S_p + Z_ch          # S_p = partition start state, Z_ch = zero-start
    o[cs:cs+C] = scale * (q 2^{gc}) @ h_ch + A[cs:cs+C] @ v[cs:cs+C]

``S_p`` comes from ``scan`` and ``(Z_ch, 2^{G_ch})`` from the per-chunk workspace that
``summary`` writes; nothing is recomputed.  Round 2 recomputed ``kh^T v`` for every chunk
(one of the three contractions, plus its k staging) only to obtain ``h_ch``, and could
parallelise over partitions alone, which left 24-40 of the 56 vector cores idle at the
manifest shapes.  Round 3 removes that contraction and the ``k`` load.

NPU algorithm (programming mode ``simd``): a one-dimensional persistent grid
(``grid = min(56, tasks)``) with an in-core ``T.serial(tpc)`` task loop and a runtime
``if tk < tasks`` guard.  A task owns ``group`` consecutive chunks of one ``(b, h)`` chain
and one ``v`` tile (``vt = 64``, ``nv = dim_v / 64``); ``group`` is a power of two that
divides the 16 chunks of a partition, so a task never crosses a partition boundary and its
partition state is a single load (kept resident in UB when the shape has room).  Per chunk:
four GM->UB input copies, the workspace's zero-start tile and decay row, one
``T.SimtVF(threads=512)`` frame holding the folded state, the transposed gated q, the
widened v/A and the ``(C, vt)`` output accumulator, the two contractions
(``T.serial(dim_k)`` / ``T.serial(C)`` times ``T.Parallel(C, vt)``), and the 16-bit store.
The final state of the call is the same fold at the partition end, so this launch contains
no recurrence at all and its chunk loop is a set of independent iterations.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).
"""
import argparse
import functools
import time
import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu
k5_CHUNK_SIZE = 64
k5_PARTITION_CHUNKS = 16
k5_THREADS = 512
k5_VECTOR_CORES = 56
k5_LOG2E = 1.4426950408889634
k5_VT = 64
k5_MIN_TILE = 32
k5_UB_CAPACITY = 253952
k5_UB_RESIDENT_LIMIT = 200000
k5_DTYPE_MAX = {'float16': 65504.0, 'bfloat16': 3.3895313892515355e+38}
k5__MAX_DIFF = {}
k5__INPUT_CACHE = {}

def k5_golden_gla_fwd_partitioned_replay(q, k, v, g_cumsum, initial_states, a, chunk_size=k5_CHUNK_SIZE, partition_chunks=k5_PARTITION_CHUNKS, scale=None, out_dtype=None, state_dtype=torch.float32):
    """float64 chunked replay by plain indices, float64 contract reference.

    Only 2-D slice views of the inputs and the two matmuls a chunk needs are used -- no
    reshape, no permute, no broadcast over an output axis -- so the axis mapping cannot
    share a mistake with the kernel.  ``a`` is the upstream kernel's contract: it already
    carries ``scale`` and the causal mask, so the ``a @ v`` term is *not* scaled here (and
    must not be scaled in the kernel either).  ``o`` is produced with the state at the
    start of the chunk; the state update comes after, and only the last partition writes
    ``final_state``.  ``out_dtype`` / ``state_dtype`` default to the contract dtypes; the
    tolerance checks pass ``torch.float64`` so the comparison is against the exact value.
    """
    b, s, h, dk = q.shape
    dv = v.shape[-1]
    pn = initial_states.shape[1]
    sc = dk ** (-0.5) if scale is None else float(scale)
    c, pc = (chunk_size, partition_chunks)
    out = torch.zeros(b, s, h, dv, dtype=torch.float64)
    fin = torch.zeros(b, h, dk, dv, dtype=torch.float64)
    for ib in range(b):
        for ih in range(h):
            for ip in range(pn):
                st = initial_states[ib, ip, ih].double().clone()
                for il in range(pc):
                    c0 = (ip * pc + il) * c
                    qc = q[ib, c0:c0 + c, ih].double()
                    kc = k[ib, c0:c0 + c, ih].double()
                    vc = v[ib, c0:c0 + c, ih].double()
                    gc = g_cumsum[ib, c0:c0 + c, ih].double()
                    ac = a[ib, c0:c0 + c, ih].double()
                    el = gc[c - 1]
                    qh = qc * torch.exp2(gc * k5_LOG2E) * sc
                    out[ib, c0:c0 + c, ih] = qh @ st + ac @ vc
                    kh = kc * torch.exp2((el - gc) * k5_LOG2E)
                    st = st * torch.exp2(el * k5_LOG2E).unsqueeze(-1) + kh.T @ vc
                if ip == pn - 1:
                    fin[ib, ih] = st
    return (out.to(q.dtype if out_dtype is None else out_dtype), fin.to(state_dtype))
k5_golden_gla_fwd_partitioned_replay_kernel = k5_golden_gla_fwd_partitioned_replay

def k5_golden_per_token(q, k, v, g_cumsum, initial_states, chunk_size=k5_CHUNK_SIZE, partition_chunks=k5_PARTITION_CHUNKS, scale=None, out_dtype=None, state_dtype=torch.float32):
    """float64 per-token recurrence -- a structurally different evaluation of the contract.

    ``S <- 2^(dg_t * log2e) S + k_t v_t^T`` and ``o_t = scale * q_t^T S`` with the token
    gate ``dg_t`` taken as the difference of the float16 chunk-local prefix sum (the value
    the first launch stores).  ``A`` does not appear at all, so agreement with the chunked
    golden proves the gated-score construction of ``A`` (and the causal mask) is the one
    the kernel needs -- this is the op-level oracle of ``tests/ops/test_gla.py``.
    """
    b, s, h, dk = q.shape
    dv = v.shape[-1]
    pn = initial_states.shape[1]
    sc = dk ** (-0.5) if scale is None else float(scale)
    c, pc = (chunk_size, partition_chunks)
    zero = torch.zeros(dk, dtype=torch.float64)
    out = torch.zeros(b, s, h, dv, dtype=torch.float64)
    fin = torch.zeros(b, h, dk, dv, dtype=torch.float64)
    for ib in range(b):
        for ih in range(h):
            for ip in range(pn):
                st = initial_states[ib, ip, ih].double().clone()
                for il in range(pc):
                    base = (ip * pc + il) * c
                    prev = zero
                    for t in range(c):
                        gc = g_cumsum[ib, base + t, ih].double()
                        st = st * torch.exp2((gc - prev) * k5_LOG2E).unsqueeze(-1) + torch.outer(k[ib, base + t, ih].double(), v[ib, base + t, ih].double())
                        out[ib, base + t, ih] = q[ib, base + t, ih].double() * sc @ st
                        prev = gc
                if ip == pn - 1:
                    fin[ib, ih] = st
    return (out.to(q.dtype if out_dtype is None else out_dtype), fin.to(state_dtype))

def k5__chunk_cumsum(g, chunk_size=k5_CHUNK_SIZE, gate_dtype='float16'):
    """Chunk-local prefix sum of the log gate, in ``gate_dtype`` (first launch contract)."""
    b, s, h, dk = g.shape
    c = chunk_size
    blocks = g.double().reshape(b, s // c, c, h, dk)
    out = blocks.cumsum(2).reshape(b, s, h, dk)
    return out.to(getattr(torch, gate_dtype))

def k5__gated_a(q, k, g_cumsum, chunk_size, scale, dtype, a_boost=1.0):
    """``A[t, j] = scale * q_t k_j^T 2^(G_t - G_j)`` for ``j <= t``, exactly 0 above.

    This is the second launch's contract in float64 (it stores the activation dtype).  The
    causal mask is an explicit ``masked_fill`` so the masked region is exactly +0, which is
    what the kernel relies on when it multiplies ``A`` into ``v``.
    """
    b, s, h, dk = q.shape
    c = chunk_size
    mask = torch.ones(c, c, dtype=torch.bool).tril().view(1, c, 1, c)
    a = torch.zeros(b, s, h, c, dtype=torch.float64)
    qd, kd, gd = (q.double(), k.double(), g_cumsum.double())
    for il in range(s // c):
        c0 = il * c
        gc = gd[:, c0:c0 + c]
        el = gc[:, -1].unsqueeze(1)
        qg = qd[:, c0:c0 + c] * torch.exp2((gc - el) * k5_LOG2E) * scale
        kg = kd[:, c0:c0 + c] * torch.exp2((el - gc) * k5_LOG2E)
        a[:, c0:c0 + c] = torch.einsum('bthk,bshk->bths', qg, kg).masked_fill(~mask, 0.0)
    return (a * a_boost).to(getattr(torch, dtype))

def k5__partition_states(k, v, g_cumsum, chunk_size, partition_chunks, state_scale=0.0, seed=0):
    """The fourth launch's output: the state entering each partition, in float32.

    Chunk summaries are folded in float64 (``S <- S * 2^(el*log2e) + kh^T v``, with
    ``log_decays`` summed per partition), then the partitions are scanned from an optional
    starting state.  Only the contract matters here -- the shape, the dtype and realistic
    magnitudes -- because both oracles take ``initial_states`` as an input.
    """
    b, s, h, dk = k.shape
    dv = v.shape[-1]
    c, pc = (chunk_size, partition_chunks)
    npart = s // (c * pc)
    gen = torch.Generator().manual_seed(seed)
    sm = torch.zeros(b, npart, h, dk, dv, dtype=torch.float64)
    ld = torch.zeros(b, npart, h, dk, dtype=torch.float64)
    kd, vd, gd = (k.double(), v.double(), g_cumsum.double())
    for ip in range(npart):
        for il in range(pc):
            c0 = (ip * pc + il) * c
            gc = gd[:, c0:c0 + c]
            el = gc[:, -1]
            kh = kd[:, c0:c0 + c] * torch.exp2((el.unsqueeze(1) - gc) * k5_LOG2E)
            sm[:, ip] = sm[:, ip] * torch.exp2(el * k5_LOG2E).unsqueeze(-1) + torch.einsum('bthk,bthv->bhkv', kh, vd[:, c0:c0 + c])
            ld[:, ip] = ld[:, ip] + el
    st = torch.zeros(b, h, dk, dv, dtype=torch.float64)
    if state_scale:
        st = torch.randn((b, h, dk, dv), generator=gen, dtype=torch.float64) * state_scale
    out = torch.empty(b, npart, h, dk, dv, dtype=torch.float64)
    for ip in range(npart):
        out[:, ip] = st
        st = st * torch.exp2(ld[:, ip] * k5_LOG2E).unsqueeze(-1) + sm[:, ip]
    return out.float()

def k5__ub_bytes(dim_k, dim_v, vt, chunk_size=k5_CHUNK_SIZE):
    """Task-level UB residency in bytes (Stage 4 r3 form).

    16-bit staging of q, v and A; the float32 tiles q (transposed), v, A, the folded state
    and the zero-start tile; the 16-bit output tile and the per-chunk decay vector.  The
    kh^T v recurrence and its k staging are gone, so the K = V = 128 build lands at 180 928 B
    (71 % of the 253 952 B core) instead of 205 824 B.
    """
    c = chunk_size
    half = 2 * (2 * c * dim_k + c * vt + c * c)
    word = 4 * (dim_k * c + c * vt + c * c + dim_k * vt + dim_k * vt)
    return half + word + 2 * c * vt + 4 * dim_k


def k5__plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype):
    """Task decomposition and split-core numbers for one shape.

    A task owns ``group`` consecutive chunks of one ``(b, h)`` chain and one ``v`` tile, so
    the partition state and the decay row it needs are single loads and the task never
    crosses a partition boundary (``group`` divides ``partition_chunks``).  ``group`` is the
    balance knob: it is grown (as a power of two) while that still leaves at least
    ``4 x VECTOR_CORES`` tasks, i.e. four waves over the 56 vector cores.
    """
    if chunk_size != k5_CHUNK_SIZE:
        raise ValueError(f'fused GLA prefill replay requires chunk_size={k5_CHUNK_SIZE}, got {chunk_size}')
    if dim_k not in (64, 128) or dim_v not in (64, 128):
        raise ValueError(f'fused GLA prefill replay requires dim_k, dim_v in {{64, 128}}, got K={dim_k} V={dim_v}')
    if batch < 1 or heads < 1:
        raise ValueError(f'batch and heads must be >= 1, got B={batch} H={heads}')
    if seq_len < 1 or seq_len % chunk_size:
        raise ValueError(f'seq_len={seq_len} must be a positive multiple of {chunk_size}')
    num_chunks = seq_len // chunk_size
    if partition_chunks < 1 or num_chunks % partition_chunks:
        raise ValueError(f'num_chunks={num_chunks} must be divisible by partition_chunks={partition_chunks}')
    npart = num_chunks // partition_chunks
    if npart < 1:
        raise ValueError(f'num_partitions must be >= 1, got {npart}')
    if dim_v % k5_VT:
        raise ValueError(f'dim_v={dim_v} must be a multiple of {k5_VT} (a 2-D UB row has to be {k5_MIN_TILE} elements wide)')
    if dim_k % k5_MIN_TILE:
        raise ValueError(f'dim_k={dim_k} must be a multiple of {k5_MIN_TILE}')
    if dtype not in k5_DTYPE_MAX:
        raise ValueError(f'dtype must be one of {sorted(k5_DTYPE_MAX)}, got {dtype!r}')
    if gate_dtype != 'float16':
        raise ValueError(f'gate_dtype must be float16, got {gate_dtype!r}')
    nv = dim_v // k5_VT
    vt = k5_VT
    chunk_heads = batch * heads * num_chunks * nv
    group = 1
    while group * 2 <= partition_chunks and chunk_heads // (2 * group) >= 4 * k5_VECTOR_CORES:
        group *= 2
    ngroup = num_chunks // group
    tasks = batch * heads * ngroup * nv
    grid = min(k5_VECTOR_CORES, tasks)
    tpc = (tasks + grid - 1) // grid
    resident = k5__ub_bytes(dim_k, dim_v, vt, chunk_size)
    if resident > k5_UB_CAPACITY:
        raise ValueError(f'UB residency {resident} B exceeds the {k5_UB_CAPACITY} B capacity')
    # The partition start state is constant for a whole task (a task never crosses a
    # partition), so it can stay resident when the extra (K, vt) fp32 tile fits the launch
    # bound this toolchain enforces (~220 KB of dynamic UB).  The 64-wide builds fit, the
    # 128-wide build (188 928 B) does not and reloads it per chunk instead.
    resident_sp = resident + 4 * dim_k * vt <= k5_UB_RESIDENT_LIMIT
    return {'npart': npart, 'nv': nv, 'vt': vt, 'group': group, 'ngroup': ngroup,
            'nchunks': num_chunks, 'tasks': tasks, 'grid': grid, 'tpc': tpc,
            'resident': resident, 'resident_sp': resident_sp,
            'lanes_o': chunk_size * vt, 'lanes_h': dim_k * vt}


def k5__make_main(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, scale, dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc, nchunks, group, ngroup, resident_sp, threads):
    """The traced program: one chunk group per task, the start state folded from the workspace.

    Per chunk ``ch`` of its group the task loads the workspace's zero-start tile ``Z`` and
    decay row ``d``, folds

        h = d * S_p + Z          # Z = state after the chunks before ch, from a zero start
                                 # d = 2^{sum_{i<ch} el_i}, S_p = the partition start state

    and then computes ``o = scale * q * 2^{gc} @ h + A @ v`` with two contractions (the
    ``kh^T v`` state update is not recomputed: ``summary`` walked it already).  The final
    state of the whole call is the same fold at the partition end, so no recurrence is
    needed anywhere in this launch.
    """
    c = chunk_size
    pc = partition_chunks

    @T.prim_func
    def k5_main(q: T.Tensor((batch, seq_len, heads, dim_k), dtype), v: T.Tensor((batch, seq_len, heads, dim_v), dtype), g_cumsum: T.Tensor((batch, seq_len, heads, dim_k), gate_dtype), initial_states: T.Tensor((batch, npart, heads, dim_k, dim_v), 'float32'), ws: T.Tensor((batch, npart, heads, pc + 2, dim_k, dim_v), 'float32'), a: T.Tensor((batch, seq_len, heads, chunk_size), dtype), o: T.Tensor((batch, seq_len, heads, dim_v), dtype), final_state: T.Tensor((batch, heads, dim_k, dim_v), 'float32')):
        with T.Kernel(grid) as bx:
            q_ub = T.alloc_shared((c, dim_k), dtype)
            v_ub = T.alloc_shared((c, vt), dtype)
            g_ub = T.alloc_shared((c, dim_k), gate_dtype)
            a_ub = T.alloc_shared((c, c), dtype)
            qT = T.alloc_shared((dim_k, c), 'float32')
            v32 = T.alloc_shared((c, vt), 'float32')
            a32 = T.alloc_shared((c, c), 'float32')
            h_ub = T.alloc_shared((dim_k, vt), 'float32')
            z_ub = T.alloc_shared((dim_k, vt), 'float32')
            o16 = T.alloc_shared((c, vt), dtype)
            dec = T.alloc_shared((dim_k,), 'float32')
            if resident_sp:
                sp_ub = T.alloc_shared((dim_k, vt), 'float32')
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    ib = tk // (ngroup * heads * nv)
                    ih = tk // (ngroup * nv) % heads
                    ig = tk // nv % ngroup
                    ivb = tk % nv
                    v0 = ivb * vt
                    ch0 = ig * group
                    ip = ch0 // pc
                    if resident_sp:
                        T.copy(initial_states[ib, ip, ih, :, v0:v0 + vt], sp_ub)
                    for il in T.serial(group):
                        ch = ch0 + il
                        cs = ch * c
                        ilp = ch % pc
                        T.copy(q[ib, cs:cs + c, ih, :], q_ub)
                        T.copy(v[ib, cs:cs + c, ih, v0:v0 + vt], v_ub)
                        T.copy(g_cumsum[ib, cs:cs + c, ih, :], g_ub)
                        T.copy(a[ib, cs:cs + c, ih, :], a_ub)
                        T.copy(ws[ib, ip, ih, ilp, :, v0:v0 + vt], h_ub)
                        T.copy(ws[ib, ip, ih, pc + 1, ilp, 0:dim_k], dec)
                        if not resident_sp:
                            T.copy(initial_states[ib, ip, ih, :, v0:v0 + vt], z_ub)
                        with T.SimtVF(threads=threads):
                            oacc = T.alloc_fragment((c, vt), 'float32')
                            for t, d in T.Parallel(c, dim_k):
                                qT[d, t] = T.cast(q_ub[t, d], 'float32') * T.exp2(T.cast(g_ub[t, d], 'float32') * k5_LOG2E) * scale
                            for t, vv in T.Parallel(c, vt):
                                v32[t, vv] = T.cast(v_ub[t, vv], 'float32')
                            for t, s in T.Parallel(c, c):
                                a32[t, s] = T.cast(a_ub[t, s], 'float32')
                            if resident_sp:
                                for d, vv in T.Parallel(dim_k, vt):
                                    h_ub[d, vv] = dec[d] * sp_ub[d, vv] + h_ub[d, vv]
                            else:
                                for d, vv in T.Parallel(dim_k, vt):
                                    h_ub[d, vv] = dec[d] * z_ub[d, vv] + h_ub[d, vv]
                            for t, vv in T.Parallel(c, vt):
                                oacc[t, vv] = T.float32(0)
                            for d in T.serial(dim_k):
                                for t, vv in T.Parallel(c, vt):
                                    oacc[t, vv] = oacc[t, vv] + qT[d, t] * h_ub[d, vv]
                            for s in T.serial(c):
                                for t, vv in T.Parallel(c, vt):
                                    oacc[t, vv] = oacc[t, vv] + a32[t, s] * v32[s, vv]
                            for t, vv in T.Parallel(c, vt):
                                o16[t, vv] = T.cast(oacc[t, vv], dtype)
                        T.copy(o16, o[ib, cs:cs + c, ih, v0:v0 + vt])
                        if ch == nchunks - 1:
                            T.copy(ws[ib, ip, ih, pc, :, v0:v0 + vt], z_ub)
                            T.copy(ws[ib, ip, ih, pc + 1, pc, 0:dim_k], dec)
                            if resident_sp:
                                with T.SimtVF(threads=threads):
                                    for d, vv in T.Parallel(dim_k, vt):
                                        z_ub[d, vv] = dec[d] * sp_ub[d, vv] + z_ub[d, vv]
                            else:
                                T.copy(initial_states[ib, ip, ih, :, v0:v0 + vt], qT)
                                with T.SimtVF(threads=threads):
                                    for d, vv in T.Parallel(dim_k, vt):
                                        z_ub[d, vv] = dec[d] * qT[d, vv] + z_ub[d, vv]
                            T.copy(z_ub, final_state[ib, ih, :, v0:v0 + vt])
    return k5_main


@functools.lru_cache(maxsize=32)
def k5__compile(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, scale, dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc, nchunks, group, ngroup, resident_sp, threads):
    """Compile one program; the key is the full program-defining tuple."""
    program = k5__make_main(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, scale, dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc, nchunks, group, ngroup, resident_sp, threads)
    compiled = tilelang.compile(program, target='ascend', out_idx=[-2, -1])

    def call(q, k, v, g_cumsum, initial_states, a):
        """The wrapper's six-argument call.  ``k`` is unused by this launch (the state
        recurrence is not recomputed) and the state workspace is internal (r3)."""
        ws = chunk_state_ws(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks)
        return compiled(q, v, g_cumsum, initial_states, ws, a)

    return call


@functools.lru_cache(maxsize=32)
def k5__gla_fwd_partitioned_replay_kernel(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, scale, dtype, gate_dtype):
    """Factory with the source's parameter list (DESIGN.md sec 0.2 / 4.7).

    Returns the source's build closure ``_replay_func(threads=512)``; ``threads`` only sets
    this toolchain's VF thread domain (capped at 128 before Stage 4 r3, 512 after).
    """
    sc = dim_k ** (-0.5) if scale is None else float(scale)
    plan = k5__plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype)

    def _replay_func(threads=512):
        thr = min(int(threads), k5_THREADS)
        terms = 1
        cplan = k5__plan_cube(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype, terms)
        return k5__compile_cube(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, sc, dtype, gate_dtype, cplan['npart'], cplan['nv'], cplan['vt'], cplan['tasks'], cplan['grid'], cplan['tpc'], cplan['nchunks'], cplan['group'], cplan['ngroup'], cplan['resident_sp'], thr, terms, cplan['a_terms'], k5_VARIANT)
    return _replay_func


def k5__plan_of(batch, seq_len, heads, dim_k, dim_v, chunk_size=k5_CHUNK_SIZE, partition_chunks=k5_PARTITION_CHUNKS, dtype='bfloat16', gate_dtype='float16'):
    """``_plan`` for the tests' default keyword set."""
    return k5__plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype)
k5_O_TOL = {'float16': (0.001, 0.001), 'bfloat16': (0.016, 0.016)}
k5_FS_RTOL = 1e-06
k5_FS_ATOL_SCALE = 1e-06
k5_FS_OP_ATOL = {'float16': 0.003, 'bfloat16': 0.016}

def k5__fill_ws(batch, seq_len, heads, dim_k, dim_v, k, v, g_cumsum, chunk_size=k5_CHUNK_SIZE, partition_chunks=k5_PARTITION_CHUNKS):
    """Fill the r3 state workspace from the contract inputs (float64, one rounding).

    ``slot j`` (``j < pc``) is the zero-partition-start state at the start of chunk ``j``,
    ``slot pc`` the same at the end of the partition, and the decay tile of ``slot pc + 1``
    holds ``2^{sum_{i<j} el_i}`` in row ``j`` (row ``pc`` = the end of the partition).  The
    reference walks the same recurrence as the float64 chunked golden, so it is independent
    of the kernel's fold.
    """
    b, s, h, dk = k.shape
    dv = v.shape[-1]
    c, pc = chunk_size, partition_chunks
    npart = s // (c * pc)
    ws = chunk_state_ws(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks)
    cpu = torch.zeros((b, npart, h, pc + 2, dk, dv), dtype=torch.float64)
    kd, vd, gd = k.detach().double(), v.detach().double(), g_cumsum.detach().double()
    for ib in range(b):
        for ih in range(h):
            for ip in range(npart):
                st = torch.zeros(dk, dv, dtype=torch.float64)
                ld = torch.zeros(dk, dtype=torch.float64)
                for il in range(pc):
                    c0 = (ip * pc + il) * c
                    cpu[ib, ip, ih, il] = st
                    cpu[ib, ip, ih, pc + 1, il, 0:dk] = torch.exp2(ld * k5_LOG2E)
                    gc = gd[ib, c0:c0 + c, ih]
                    el = gc[c - 1]
                    kh = kd[ib, c0:c0 + c, ih] * torch.exp2((el.unsqueeze(0) - gc) * k5_LOG2E)
                    st = st * torch.exp2(el * k5_LOG2E).unsqueeze(-1) + kh.T @ vd[ib, c0:c0 + c, ih]
                    ld = ld + el
                cpu[ib, ip, ih, pc] = st
                cpu[ib, ip, ih, pc + 1, pc, 0:dk] = torch.exp2(ld * k5_LOG2E)
    ws.copy_(cpu.float().to(ws.device))
    return ws


def k5__make_input(batch, seq_len, heads, dim_k, dim_v, chunk_size=k5_CHUNK_SIZE, partition_chunks=k5_PARTITION_CHUNKS, scale=None, dtype='bfloat16', gate_dtype='float16', seed=0, pattern='normal', a_boost=1.0, init_scale=0.3, qkv_scale=0.5, token_gate=0.6):
    """Host tensors ``(q, k, v, g_cumsum, initial_states, a)`` for one case.

    ``q``/``k``/``v`` are the manifest magnitudes (``randn * 0.1`` activations scaled by
    ``qkv_scale``), ``g_cumsum`` is the chunk-local prefix sum of a non-positive log gate
    in ``gate_dtype`` (the first launch's contract), ``a`` is the gated causal score in the
    activation dtype (the second launch's contract, scale and mask included) and
    ``initial_states`` is what the fourth launch produces.  The patterns follow DESIGN.md
    sec 8.3: ``zero-gate`` (``dec == 1``), ``deep-gate`` (3 nats per token -> ``dec``
    underflows inside a chunk), ``init-zero``, ``nan-q``.
    """
    key = (batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, scale, dtype, gate_dtype, seed, pattern, a_boost, init_scale, qkv_scale, token_gate)
    if key in k5__INPUT_CACHE:
        return k5__INPUT_CACHE[key]
    sc = dim_k ** (-0.5) if scale is None else float(scale)
    gen = torch.Generator().manual_seed(seed)
    shape_q = (batch, seq_len, heads, dim_k)
    q = (torch.randn(shape_q, generator=gen, dtype=torch.float32) * qkv_scale).to(getattr(torch, dtype))
    k = (torch.randn(shape_q, generator=gen, dtype=torch.float32) * qkv_scale).to(getattr(torch, dtype))
    v = (torch.randn((batch, seq_len, heads, dim_v), generator=gen, dtype=torch.float32) * qkv_scale).to(getattr(torch, dtype))
    if pattern == 'zero-gate':
        inc = torch.zeros(shape_q, dtype=torch.float32)
    elif pattern == 'deep-gate':
        inc = torch.full(shape_q, -3.0, dtype=torch.float32)
    else:
        inc = -torch.rand(shape_q, generator=gen, dtype=torch.float32) * token_gate
    g = k5__chunk_cumsum(inc, chunk_size, gate_dtype)
    if pattern == 'init-zero':
        init = torch.zeros((batch, seq_len // (chunk_size * partition_chunks), heads, dim_k, dim_v), dtype=torch.float32)
    else:
        init = k5__partition_states(k, v, g, chunk_size, partition_chunks, state_scale=init_scale, seed=seed + 1)
    if pattern == 'nan-q':
        q = q.clone()
        q[0, 0, 0, 0] = float('nan')
    if pattern == 'inf-v':
        v = v.clone()
        v[0, 0, 0, 0] = float('inf')
    a = k5__gated_a(q, k, g, chunk_size, sc, dtype, a_boost=a_boost)
    k5__fill_ws(batch, seq_len, heads, dim_k, dim_v, k, v, g, chunk_size, partition_chunks)
    out = (q, k, v, g, init, a)
    k5__INPUT_CACHE[key] = out
    return out

def k5__stats(got, want, rtol, atol, atol_scale=0.0, max_finite=None):
    """Tolerance statistics of the design's criterion against a float64 reference.

    NaN in the same place counts as agreement; a candidate NaN where the reference is
    finite, a lost reference NaN and an inf mismatch are all counted as faults (a plain
    ``diff > bound`` test is False for NaN and would hide a broken path).  With
    ``max_finite`` set, a saturated 16-bit output is accepted in both directions: a
    candidate ``+-inf`` against a reference beyond half the dtype range (the source
    arithmetic overflows the same way), and a candidate at ``+-dtype_max`` against a
    reference beyond the dtype range (``T.cast`` saturates, ``torch.to`` would give inf).
    """
    g = got.detach().double().reshape(-1)
    w = want.detach().double().reshape(-1)
    both_nan = torch.isnan(g) & torch.isnan(w)
    nan_cand = int((torch.isnan(g) & ~torch.isnan(w)).sum())
    nan_lost = int((torch.isnan(w) & ~torch.isnan(g)).sum())
    finite_w = torch.isfinite(w)
    if max_finite:
        sat_inf = torch.isinf(g) & finite_w & (w.abs() > 0.5 * max_finite)
        sat_max = (g.abs() == max_finite) & finite_w & (w.abs() > max_finite)
        sat = sat_inf | sat_max
    else:
        sat = torch.zeros_like(both_nan)
    inf_bad = int(((torch.isinf(g) != torch.isinf(w)) & ~both_nan & ~sat).sum())
    d = (g - w).abs()
    d = torch.where(both_nan | (g == w) | sat, torch.zeros_like(d), d)
    d = torch.where(torch.isnan(d), torch.full_like(d, float('inf')), d)
    scale = float(w[finite_w].abs().amax()) if bool(finite_w.any()) else 0.0
    bound = rtol * w.abs() + atol + atol_scale * scale
    bad = d > bound
    viol = int(bad.sum())
    safe_bound = torch.where(torch.isfinite(bound) & (bound > 0), bound, torch.full_like(bound, float('inf')))
    ratio = float((d / safe_bound).max()) if d.numel() else 0.0
    worst = int(bad.nonzero()[0]) if viol else int(d.argmax()) if d.numel() else 0
    return {'neq': int(((g != w) & ~both_nan).sum()), 'nan_both': int(both_nan.sum()), 'nan_cand': nan_cand, 'nan_lost': nan_lost, 'inf_bad': inf_bad, 'sat': int(sat.sum()), 'max_abs': float(d.max()) if d.numel() else 0.0, 'tol_ratio': ratio, 'scale': scale, 'viol': viol, 'worst_index': worst, 'numel': int(d.numel())}

def k5__golden_variant(q, k, v, g_cumsum, initial_states, a, chunk_size, partition_chunks, scale, mode='ok', out_dtype=torch.float64, state_dtype=torch.float64):
    """The contract with one deliberate mistake, for the discrimination checks.

    ``mode="scale_a"`` multiplies the ``a @ v`` term by ``scale`` again (the 8x error of
    DESIGN.md sec 9.2 rule 7); ``mode="post_state"`` computes ``o`` from the state *after*
    the chunk's update (the snapshot error of rule 8/9).
    """
    b, s, h, dk = q.shape
    dv = v.shape[-1]
    pn = initial_states.shape[1]
    sc = dk ** (-0.5) if scale is None else float(scale)
    c, pc = (chunk_size, partition_chunks)
    out = torch.zeros(b, s, h, dv, dtype=torch.float64)
    fin = torch.zeros(b, h, dk, dv, dtype=torch.float64)
    for ib in range(b):
        for ih in range(h):
            for ip in range(pn):
                st = initial_states[ib, ip, ih].double().clone()
                for il in range(pc):
                    c0 = (ip * pc + il) * c
                    qc = q[ib, c0:c0 + c, ih].double()
                    kc = k[ib, c0:c0 + c, ih].double()
                    vc = v[ib, c0:c0 + c, ih].double()
                    gc = g_cumsum[ib, c0:c0 + c, ih].double()
                    ac = a[ib, c0:c0 + c, ih].double()
                    el = gc[c - 1]
                    qh = qc * torch.exp2(gc * k5_LOG2E) * sc
                    kh = kc * torch.exp2((el - gc) * k5_LOG2E)
                    intra = ac @ vc * (sc if mode == 'scale_a' else 1.0)
                    if mode == 'post_state':
                        st = st * torch.exp2(el * k5_LOG2E).unsqueeze(-1) + kh.T @ vc
                        out[ib, c0:c0 + c, ih] = qh @ st + intra
                    else:
                        out[ib, c0:c0 + c, ih] = qh @ st + intra
                        st = st * torch.exp2(el * k5_LOG2E).unsqueeze(-1) + kh.T @ vc
                if ip == pn - 1:
                    fin[ib, ih] = st
    return (out.to(out_dtype), fin.to(state_dtype))

def k5__describe(plan):
    return f"nv={plan['nv']} vt={plan['vt']} group={plan['group']} sp={plan['resident_sp']} lanes={plan['lanes_o']}/{plan['lanes_h']} tasks={plan['tasks']} grid={plan['grid']} tpc={plan['tpc']} ub={plan['resident']}"

def k5__record(tag, key, stats):
    cur = k5__MAX_DIFF.setdefault((tag, key), {'max_abs': 0.0, 'tol_ratio': 0.0, 'cases': 0})
    cur['max_abs'] = max(cur['max_abs'], stats['max_abs'])
    cur['tol_ratio'] = max(cur['tol_ratio'], stats['tol_ratio'])
    cur['cases'] += 1

def k5__check(name, key, stats):
    """Raise with a located diagnostic when a tolerance row fails."""
    bad = stats['viol'] or stats['nan_cand'] or stats['nan_lost'] or stats['inf_bad']
    print(f"  OK {name}[{key}]: max_abs={stats['max_abs']:.3e} bound_ratio={stats['tol_ratio']:.3f} viol={stats['viol']} neq={stats['neq']}/{stats['numel']} nan_both={stats['nan_both']} nan_cand={stats['nan_cand']}/{stats['nan_lost']} inf_bad={stats['inf_bad']} sat={stats['sat']}", flush=True)
    if bad:
        raise AssertionError(f"{name}[{key}]: {stats['viol']} tolerance violations, {stats['nan_cand']} candidate NaN, {stats['nan_lost']} lost NaN, {stats['inf_bad']} inf mismatches (max_abs={stats['max_abs']:.6e}, tol_ratio={stats['tol_ratio']:.3f}, flat index {stats['worst_index']})")

def k5__run_case(name, batch, seq_len, heads, dim_k, dim_v, *, dtype='bfloat16', gate_dtype='float16', scale=None, chunk_size=k5_CHUNK_SIZE, partition_chunks=k5_PARTITION_CHUNKS, seed=0, pattern='normal', a_boost=1.0, init_scale=0.3, qkv_scale=0.5, token_gate=0.6, oracle='chunked', threads=k5_THREADS, tag='L0', keep=False, inputs=None, o_tol=None):
    """One call: host input -> kernel on device -> float64 contract on CPU -> tolerance.

    With ``keep`` the record also carries the host output, the reference, the compiled
    launch and the device arguments (needed by the write-coverage, bitwise and wall-clock
    checks); plain tolerance rows drop them.
    """
    sc = dim_k ** (-0.5) if scale is None else float(scale)
    if inputs is None:
        inputs = k5__make_input(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, sc, dtype=dtype, gate_dtype=gate_dtype, seed=seed, pattern=pattern, a_boost=a_boost, init_scale=init_scale, qkv_scale=qkv_scale, token_gate=token_gate)
    q, k, v, g, init, a = inputs
    plan = k5__plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype)
    fn = k5__gla_fwd_partitioned_replay_kernel(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, sc, dtype, gate_dtype)(threads)
    args = (q.npu(), k.npu(), v.npu(), g.npu(), init.npu(), a.npu())
    got = fn(*args)
    torch.npu.synchronize()
    o_got, fs_got = (got[0].cpu(), got[1].cpu())
    want_shape = (batch, seq_len, heads, dim_v)
    if tuple(o_got.shape) != want_shape or o_got.dtype != getattr(torch, dtype):
        raise AssertionError(f'{name}: o is {tuple(o_got.shape)}/{o_got.dtype}, want {want_shape}/{dtype}')
    if tuple(fs_got.shape) != (batch, heads, dim_k, dim_v) or fs_got.dtype != torch.float32:
        raise AssertionError(f'{name}: final_state is {tuple(fs_got.shape)}/{fs_got.dtype}, want {(batch, heads, dim_k, dim_v)}/float32')
    rtol, atol = k5_O_TOL[dtype] if o_tol is None else o_tol
    kind = 'chunked' if oracle in ('chunked', 'both') else 'token'
    refs = []
    if oracle in ('chunked', 'both'):
        refs.append(('chunked', k5_golden_gla_fwd_partitioned_replay(q, k, v, g, init, a, chunk_size, partition_chunks, sc, out_dtype=torch.float64, state_dtype=torch.float64)))
    if oracle in ('per_token', 'both'):
        refs.append(('token', k5_golden_per_token(q, k, v, g, init, chunk_size, partition_chunks, sc, out_dtype=torch.float64, state_dtype=torch.float64)))
    stats = None
    for key, (o_ref, fs_ref) in refs:
        if key == 'chunked':
            fs_kw = dict(rtol=k5_FS_RTOL, atol=0.0, atol_scale=k5_FS_ATOL_SCALE)
        else:
            fs_kw = dict(rtol=rtol, atol=k5_FS_OP_ATOL[dtype], atol_scale=0.0)
        s_o = k5__stats(o_got, o_ref, rtol=rtol, atol=atol, max_finite=k5_DTYPE_MAX[dtype])
        s_fs = k5__stats(fs_got, fs_ref, **fs_kw)
        k5__record(tag, ('o', key, dtype), s_o)
        k5__record(tag, ('fs', key, dtype), s_fs)
        print(f'    {name}: B={batch} S={seq_len} H={heads} K={dim_k} V={dim_v} dtype={dtype} scale={sc:.6g} pattern={pattern} | {k5__describe(plan)}', flush=True)
        k5__check(f'{name}.o', key, s_o)
        k5__check(f'{name}.final_state', key, s_fs)
        stats = {'o': s_o, 'fs': s_fs, 'kind': kind}
    record = {'name': name, 'plan': plan, 'stats': stats, 'out': o_got, 'fs': fs_got, 'ref': refs[0][1], 'sc': sc}
    if keep:
        record.update(fn=fn, args=args, inputs=(q, k, v, g, init, a))
    return record

def k5__bitwise_diff(a, b):
    """Number of elements whose bit pattern differs (2- or 4-byte floating dtypes)."""
    x = a.contiguous()
    y = b.contiguous()
    if x.dtype in (torch.float16, torch.bfloat16):
        return int((x.view(torch.int16) != y.view(torch.int16)).sum())
    return int((x.view(torch.int32) != y.view(torch.int32)).sum())
k5_L1_WORKLOADS = [('gla-fwd-smoke', 2, 1024, 4, 64, 64, 'bfloat16', None), ('prefill-2k', 2, 2048, 4, 64, 64, 'bfloat16', None), ('prefill-4k', 2, 4096, 4, 64, 64, 'bfloat16', None), ('prefill-8k', 2, 8192, 4, 64, 64, 'bfloat16', None), ('prefill-16k', 2, 16384, 4, 64, 64, 'bfloat16', None), ('prefill-8k-scaled', 2, 8192, 4, 64, 64, 'bfloat16', 0.125), ('prefill-4k-wide-128', 1, 4096, 16, 128, 128, 'bfloat16', None), ('prefill-2k-fp16', 2, 2048, 4, 64, 64, 'float16', None), ('prefill-16k-fp16', 2, 16384, 4, 64, 64, 'float16', None)]
k5_L1_PLANS = {'gla-fwd-smoke': (128, 56, 3), 'prefill-2k': (256, 56, 5), 'prefill-4k': (256, 56, 5), 'prefill-8k': (256, 56, 5), 'prefill-16k': (256, 56, 5), 'prefill-8k-scaled': (256, 56, 5), 'prefill-4k-wide-128': (256, 56, 5), 'prefill-2k-fp16': (256, 56, 5), 'prefill-16k-fp16': (256, 56, 5)}

def k5__dev_args(inputs):
    q, k, v, g, init, a = inputs
    return (q.npu(), k.npu(), v.npu(), g.npu(), init.npu(), a.npu())

def k5__golden_selfcheck():
    """Validate the golden against a structurally different evaluation of the contract.

    ``golden_per_token`` never looks at ``A``: it folds the state token by token from the
    float16 prefix-sum differences.  Agreement in float64 therefore proves the chunked
    golden, the gated-score construction of ``A`` and the causal mask.  A light gate is
    used on purpose -- with a deep gate the early chunks fall below the float64 resolution
    and the comparison loses its power.
    """
    batch, seq_len, heads, dim_k, dim_v = (1, 1024, 2, 64, 64)
    q, k, v, g, init, _ = k5__make_input(batch, seq_len, heads, dim_k, dim_v, scale=0.125, dtype='float16', seed=77, token_gate=0.002, init_scale=0.5)
    a_exact = k5__gated_a(q, k, g, k5_CHUNK_SIZE, 0.125, 'float64')
    o_chunk, fs_chunk = k5_golden_gla_fwd_partitioned_replay(q, k, v, g, init, a_exact, out_dtype=torch.float64, state_dtype=torch.float64)
    o_tok, fs_tok = k5_golden_per_token(q, k, v, g, init, out_dtype=torch.float64, state_dtype=torch.float64)
    denom = float(o_tok.abs().amax())
    rel_o = float((o_chunk - o_tok).abs().amax() / denom)
    rel_fs = float((fs_chunk - fs_tok).abs().amax() / float(fs_tok.abs().amax()))
    upper = torch.triu(torch.ones(k5_CHUNK_SIZE, k5_CHUNK_SIZE, dtype=torch.bool), 1)
    sel = upper.view(1, k5_CHUNK_SIZE, 1, k5_CHUNK_SIZE)
    a_round = k5__gated_a(q, k, g, k5_CHUNK_SIZE, 0.125, 'float16')
    leak = 0.0
    for il in range(seq_len // k5_CHUNK_SIZE):
        tile = a_round[:, il * k5_CHUNK_SIZE:(il + 1) * k5_CHUNK_SIZE]
        leak = max(leak, float(tile.masked_select(sel.expand_as(tile)).abs().amax()))
    o_16, _ = k5_golden_gla_fwd_partitioned_replay(q, k, v, g, init, a_round, out_dtype=torch.float64, state_dtype=torch.float64)
    rtol, atol = k5_O_TOL['float16']
    round_dev = float((o_16 - o_tok).abs().amax())
    rel_round = float(((o_16 - o_tok).abs() - (rtol * o_tok.abs() + atol)).max())
    print(f'  OK L0-golden-probe: chunked vs per-token rel(o)={rel_o:.2e} rel(state)={rel_fs:.2e}; A mask leak={leak:.1e}; the 16-bit A rounding moves o by {round_dev:.3e} (worst excess over the tolerance {rel_round:.3e})', flush=True)
    assert rel_o < 1e-12, f'the chunked golden disagrees with the token recurrence: {rel_o}'
    assert rel_fs < 1e-12, f'the chunked state disagrees with the token recurrence: {rel_fs}'
    assert leak == 0.0, f'the causal mask of A leaks {leak}'
    assert rel_round < 0.0, f'rounding A to {a_round.dtype} moves o past the tolerance by {rel_round:.3e}'

def k5_run_L0():
    """DESIGN.md sec 8.3 L0-a .. L0-n (blocking)."""
    print('L0: contract cases (DESIGN.md sec 8.3)', flush=True)
    k5__golden_selfcheck()
    case_a = k5__run_case('L0-a-min', 1, 1024, 1, 64, 64, dtype='float16', scale=0.125, seed=1, tag='L0', keep=True)
    assert (case_a['plan']['tasks'], case_a['plan']['grid'], case_a['plan']['tpc']) == (16, 16, 1), case_a['plan']
    assert (case_a['plan']['nv'], case_a['plan']['lanes_o'], case_a['plan']['lanes_h']) == (1, 4096, 4096), case_a['plan']
    assert case_a['plan']['resident'] == 123136, case_a['plan']
    case_b = k5__run_case('L0-b-2k', 2, 2048, 4, 64, 64, dtype='float16', scale=0.125, seed=2, tag='L0', keep=True)
    assert (case_b['plan']['tasks'], case_b['plan']['tpc']) == (256, 5), case_b['plan']
    case_c = k5__run_case('L0-c-16k', 2, 16384, 4, 64, 64, dtype='bfloat16', scale=0.125, seed=3, tag='L0')
    assert (case_c['plan']['tasks'], case_c['plan']['grid'], case_c['plan']['tpc']) == (256, 56, 5), case_c['plan']
    assert case_c['plan']['group'] == 8, case_c['plan']
    case_d = k5__run_case('L0-d-wide128', 1, 4096, 16, 128, 128, dtype='bfloat16', seed=4, tag='L0')
    assert (case_d['plan']['nv'], case_d['plan']['lanes_o'], case_d['plan']['lanes_h']) == (2, 4096, 8192), case_d['plan']
    assert case_d['plan']['resident'] == 188928, case_d['plan']
    assert abs(case_d['sc'] - 128 ** (-0.5)) < 1e-12, case_d['sc']
    k5__run_case('L0-e-zero-gate', 2, 2048, 4, 64, 64, dtype='float16', seed=5, pattern='zero-gate', tag='L0')
    k5__run_case('L0-f-deep-gate', 2, 2048, 4, 64, 64, dtype='float16', seed=6, pattern='deep-gate', tag='L0')
    k5__run_case('L0-g-init-zero', 2, 2048, 4, 64, 64, dtype='bfloat16', seed=7, pattern='init-zero', tag='L0')
    case_h = k5__run_case('L0-h-nan-q', 2, 2048, 4, 64, 64, dtype='float16', seed=8, pattern='nan-q', tag='L0')
    assert case_h['stats']['o']['nan_both'] > 0, 'the NaN case produced no NaN at all'
    other = k5__make_input(2, 2048, 4, 64, 64, scale=0.125, dtype='float16', seed=111, init_scale=0.7)
    out2 = case_b['fn'](*k5__dev_args(other))
    torch.npu.synchronize()
    o2, fs2 = (out2[0].cpu(), out2[1].cpu())
    same_o = int((o2 == case_b['out']).sum())
    same_fs = int((fs2 == case_b['fs']).sum())
    frac = same_o / case_b['out'].numel()
    print(f"  {('OK' if same_fs == 0 and frac < 0.01 else 'WARN')} L0-i-write-coverage: unchanged o={same_o}/{case_b['out'].numel()} ({frac:.2e}), unchanged final_state={same_fs}/{case_b['fs'].numel()}", flush=True)
    assert same_fs == 0, f'L0-i: {same_fs} final_state elements were not rewritten'
    assert frac < 0.01, f'L0-i: {same_o} output elements kept the previous value'
    again = case_b['fn'](*case_b['args'])
    torch.npu.synchronize()
    diff_rerun = k5__bitwise_diff(case_b['out'], again[0].cpu())
    diff_state = k5__bitwise_diff(case_b['fs'], again[1].cpu())
    print(f"  {('OK' if diff_rerun == 0 and diff_state == 0 else 'WARN')} L0-i-rerun: differing o={diff_rerun}, final_state={diff_state}", flush=True)
    assert diff_rerun == 0 and diff_state == 0, 'L0-i: a repeated call is not bit-identical'
    case_j = k5__run_case('L0-j-scale', 2, 2048, 4, 64, 64, dtype='float16', scale=0.125, seed=9, a_boost=8.0, tag='L0', keep=True)
    q_j, k_j, v_j, g_j, init_j, a_j = case_j['inputs']
    wrong_scale, _ = k5__golden_variant(q_j, k_j, v_j, g_j, init_j, a_j, k5_CHUNK_SIZE, k5_PARTITION_CHUNKS, 0.125, mode='scale_a')
    d_ok = float((case_j['out'].double() - case_j['ref'][0]).abs().max())
    d_bad = float((case_j['out'].double() - wrong_scale).abs().max())
    print(f"  {('OK' if d_bad > 20 * d_ok else 'WARN')} L0-j-scale-discriminates: max|got-ref|={d_ok:.3e} vs max|got-scale_also_on_A@v|={d_bad:.3e} (ratio {d_bad / max(d_ok, 1e-30):.1f}x)", flush=True)
    assert d_bad > 20 * d_ok, 'the scale case does not separate the two hypotheses'
    case_k = k5__run_case('L0-k-snapshot', 2, 2048, 4, 64, 64, dtype='float16', seed=10, init_scale=2.0, qkv_scale=1.0, tag='L0', keep=True)
    q_k, k_k, v_k, g_k, init_k, a_k = case_k['inputs']
    post_state, _ = k5__golden_variant(q_k, k_k, v_k, g_k, init_k, a_k, k5_CHUNK_SIZE, k5_PARTITION_CHUNKS, 0.125, mode='post_state')
    d_ok = float((case_k['out'].double() - case_k['ref'][0]).abs().max())
    d_bad = float((case_k['out'].double() - post_state).abs().max())
    print(f"  {('OK' if d_bad > 20 * d_ok else 'WARN')} L0-k-snapshot-discriminates: max|got-ref|={d_ok:.3e} vs max|got-post-update-state|={d_bad:.3e} (ratio {d_bad / max(d_ok, 1e-30):.1f}x)", flush=True)
    assert d_bad > 20 * d_ok, 'the snapshot case does not separate the two orders'
    k5__partition_isolation()
    k5__overflow_cast()

def k5__partition_isolation():
    """Partitions are independent and only the last one writes ``final_state``.

    Four perturbations of one 4k case: a start state of a middle partition, a start state
    of the last partition, an activation inside an early partition and an activation in the
    very last chunk.  ``o`` may only change inside the perturbed partition (or chunk), and
    ``final_state`` may only change for the last one -- the write domain of the other
    partitions does not contain it.  Note that a *start state* of the last partition is
    invisible in ``final_state``: 16 chunks of a decaying gate multiply it by ~2^-400, so
    the state is rebuilt from the recent chunks (that is the contract, not a defect).
    """
    case = k5__run_case('L0-l-isolation', 2, 4096, 4, 64, 64, dtype='bfloat16', seed=61, tag='L0', keep=True)
    q, k, v, g, init, a = case['inputs']
    pc, c = (k5_PARTITION_CHUNKS, k5_CHUNK_SIZE)
    npart = case['plan']['npart']
    seq = q.shape[1]
    base_o, base_fs = (case['out'], case['fs'])

    def probe(tag, inputs, inside_slice, expect_state_change):
        got = case['fn'](*k5__dev_args(inputs))
        torch.npu.synchronize()
        o2, fs2 = (got[0].cpu(), got[1].cpu())
        changed = o2 != base_o
        inside = int(changed[:, inside_slice].sum())
        outside = int(changed.sum()) - inside
        moved = k5__bitwise_diff(fs2, base_fs) != 0
        ok = inside > 0 and outside == 0 and (moved == expect_state_change)
        print(f"  {('OK' if ok else 'WARN')} {tag}: o changed inside={inside} outside={outside}, final_state rewritten={moved} (expected {expect_state_change})", flush=True)
        assert inside > 0, f'{tag}: the perturbation changed no output'
        assert outside == 0, f'{tag}: the perturbation changed {outside} foreign outputs'
        assert moved == expect_state_change, f'{tag}: final_state rewritten={moved}, expected {expect_state_change}'
    init_a = init.clone()
    init_a[0, 1] += 0.5
    probe('L0-l-isolate-mid-state', (q, k, v, g, init_a, a), slice(1 * pc * c, 2 * pc * c), False)
    init_b = init.clone()
    init_b[0, npart - 1] += 0.5
    probe('L0-l-isolate-last-state', (q, k, v, g, init_b, a), slice((npart - 1) * pc * c, seq), False)
    v_c = v.clone()
    v_c[0, c, 0, 0] += 0.5
    probe('L0-l-isolate-early-v', (q, k, v_c, g, init, a), slice(c, 2 * c), False)
    v_d = v.clone()
    v_d[0, seq - 1, 0, 0] += 0.5
    probe('L0-l-isolate-last-v', (q, k, v_d, g, init, a), slice(seq - c, seq), True)

def k5__overflow_cast():
    """Declare and check the 16-bit cast semantics in the fp16 overflow region.

    ``T.cast(oacc, dtype)`` defaults to ``sat=True``; the D-1 model used ``torch.to`` which
    yields +-inf.  The check records which one the hardware produces (a value between 65504
    and the 65520 round-to-nearest boundary is either clamped or rounded to 65504, and
    anything beyond is either clamped or +-inf) and accepts both; the printout is the
    declaration REVIEW observation 12 asked for.
    """
    case = k5__run_case('L0-n-overflow', 1, 1024, 1, 64, 64, dtype='float16', scale=0.125, seed=12, qkv_scale=30.0, init_scale=30.0, tag='L0', o_tol=(0.001, 64.0))
    ref = case['ref'][0]
    got = case['out'].float()
    top = k5_DTYPE_MAX['float16']
    over = ref.abs() > top
    n_over = int(over.sum())
    g_over = got[over]
    n_inf = int(torch.isinf(g_over).sum())
    n_max = int((g_over.abs() == top).sum())
    moved = n_inf + n_max == n_over
    print(f"  OK L0-n-overflow-cast: |ref| max={float(ref.abs().max()):.3e} (> {top}), {n_over} reference elements outside the dtype: the kernel wrote {n_inf} inf and {n_max} at +-{top} -> cast is {('round-to-nearest with overflow to inf (same as torch.to)' if n_inf else 'saturating (sat=True)')}", flush=True)
    assert float(ref.abs().max()) > top, 'the overflow case does not leave the fp16 range'
    assert n_over > 0 and moved, f'{n_inf} inf + {n_max} clamped != {n_over} out-of-range reference elements'
    assert case['stats']['o']['sat'] >= n_over, f"the criterion accepted {case['stats']['o']['sat']} saturated elements, expected at least {n_over}"

def k5_run_L1():
    """Every manifest workload plus the per-token composite oracle (blocking)."""
    print('L1: manifest workloads (linear_attention.yaml) + per-token composite', flush=True)
    composite = {'prefill-2k-fp16', 'prefill-2k', 'prefill-4k-wide-128'}
    plans = {}
    for idx, (name, batch, seq_len, heads, dim_k, dim_v, dtype, scale) in enumerate(k5_L1_WORKLOADS):
        case = k5__run_case(name, batch, seq_len, heads, dim_k, dim_v, dtype=dtype, scale=scale, seed=200 + idx, tag='L1', oracle='both' if name in composite else 'chunked')
        plans[name] = case['plan']
    for name, plan in plans.items():
        want = k5_L1_PLANS[name]
        assert (plan['tasks'], plan['grid'], plan['tpc']) == want, (name, plan, want)
    assert plans['prefill-4k-wide-128']['lanes_h'] == 8192, plans['prefill-4k-wide-128']
    assert plans['prefill-16k']['lanes_o'] == 4096, plans['prefill-16k']

def k5__bench_legs(legs, rounds=5, iters=20, warmup=5):
    """Interleaved, warm, batched host wall clock; returns the min per leg.

    This chip cannot be profiled on the device side (CG-950-msopprof-device-unsupported)
    and the board is shared, so the discipline matters: (a) warm up every leg, (b) time
    whole batches of launches instead of one launch per synchronise (the host submit then
    overlaps the previous launch, which removes most of the per-call API floor), (c) run
    the legs round-robin so a contention burst hits every leg, and (d) take the minimum.
    The result still includes the launch, so it is a relative reference: Stage 4 owns the
    absolute measurements.
    """
    for leg in legs:
        for _ in range(warmup):
            leg['fn'](*leg['args'])
    torch.npu.synchronize()
    for leg in legs:
        leg['us'] = float('inf')
    for _ in range(rounds):
        for leg in legs:
            begin = time.perf_counter()
            for _ in range(iters):
                leg['fn'](*leg['args'])
            torch.npu.synchronize()
            leg['us'] = min(leg['us'], (time.perf_counter() - begin) / iters * 1000000.0)
    return legs

def k5_run_L2():
    """Wall clock of the manifest shapes (advisory: never blocks the verdict)."""
    print('L2: wall clock (warm, batched launches, interleaved rounds; not the Stage 4 measurement)', flush=True)
    cases = [('L2-16k', 2, 16384, 4, 64, 64, 'bfloat16'), ('L2-wide-128', 1, 4096, 16, 128, 128, 'bfloat16'), ('L2-8k', 2, 8192, 4, 64, 64, 'bfloat16'), ('L2-2k', 2, 2048, 4, 64, 64, 'bfloat16'), ('L2-floor-p1', 1, 1024, 1, 64, 64, 'float16')]
    legs = []
    failures = 0
    for name, batch, seq_len, heads, dim_k, dim_v, dtype in cases:
        try:
            case = k5__run_case(name, batch, seq_len, heads, dim_k, dim_v, dtype=dtype, seed=7, tag='L2', keep=True)
            plan = case['plan']
            mac = batch * heads * plan['npart'] * plan['nv'] * k5_PARTITION_CHUNKS * (2 * k5_CHUNK_SIZE * dim_k + k5_CHUNK_SIZE * k5_CHUNK_SIZE) * plan['vt']
            legs.append({'name': name, 'fn': case['fn'], 'args': case['args'], 'mac': mac, 'tpc': plan['tpc'], 'lanes': plan['lanes_h']})
        except Exception as exc:
            failures += 1
            print(f'  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    if legs:
        k5__bench_legs(legs)
        for leg in legs:
            us = leg['us']
            print(f"  wall {leg['name']}: {us:.2f} us (warm, min of 5 interleaved rounds x 20 launches, launch included) | {leg['mac'] / (us * 1e-06) / 1000000000.0:.2f} GMAC/s whole board = {leg['mac'] / (us * 1e-06) / 1000000000.0 / 56:.2f} GMAC/s/core | tpc={leg['tpc']} lanes_h={leg['lanes']}", flush=True)
        floor = next((leg['us'] for leg in legs if leg['name'] == 'L2-floor-p1'), None)
        if floor is not None:
            for leg in legs:
                if leg['name'] == 'L2-floor-p1':
                    continue
                print(f"  diff {leg['name']}: +{leg['us'] - floor:.2f} us over the P=1 floor ({floor:.2f} us, launch floor cancels)", flush=True)
    if failures:
        print(f'  WARN L2: {failures}/{len(cases)} advisory cases did not pass', flush=True)

def k5_run_boundary():
    """Contract edges, build forms, rerun identity and refusals (advisory)."""
    print('boundary: shape edges, build forms, rerun identity, refusals', flush=True)
    failures = 0

    def attempt(name, call):
        nonlocal failures
        try:
            call()
        except Exception as exc:
            failures += 1
            print(f'  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}', flush=True)
    attempt('bnd-p1-wide128', lambda: k5__run_case('bnd-p1-wide128', 1, 1024, 1, 128, 128, dtype='bfloat16', seed=31, tag='boundary'))
    attempt('bnd-p3', lambda: k5__run_case('bnd-p3', 2, 3072, 4, 64, 64, dtype='bfloat16', seed=32, tag='boundary'))
    attempt('bnd-inf-v', lambda: k5__run_case('bnd-inf-v', 2, 2048, 4, 64, 64, dtype='float16', seed=33, pattern='inf-v', tag='boundary'))

    def tpc2():
        first = k5__run_case('bnd-tpc2', 2, 8192, 4, 64, 64, dtype='bfloat16', seed=34, tag='boundary', keep=True)
        plan = first['plan']
        assert (plan['tasks'], plan['grid'], plan['tpc']) == (64, 56, 2), plan
        again = first['fn'](*first['args'])
        torch.npu.synchronize()
        diff = k5__bitwise_diff(first['out'], again[0].cpu())
        print(f"  {('OK' if diff == 0 else 'WARN')} bnd-tpc2-rerun: differing elements={diff}", flush=True)
        assert diff == 0, f'bnd-tpc2: {diff} elements differ on a second call'
    attempt('bnd-tpc2', tpc2)

    def build_form():
        inputs = k5__make_input(2, 2048, 4, 64, 64, scale=0.125, dtype='bfloat16', seed=37)
        args = k5__dev_args(inputs)
        zero_arg = k5__gla_fwd_partitioned_replay_kernel(2, 2048, 4, 64, 64, k5_CHUNK_SIZE, k5_PARTITION_CHUNKS, 0.125, 'bfloat16', 'float16')()
        gpu_form = k5__gla_fwd_partitioned_replay_kernel(2, 2048, 4, 64, 64, k5_CHUNK_SIZE, k5_PARTITION_CHUNKS, 0.125, 'bfloat16', 'float16')(512)
        wide = k5__gla_fwd_partitioned_replay_kernel(2, 2048, 4, 64, 64, k5_CHUNK_SIZE, k5_PARTITION_CHUNKS, 0.125, 'bfloat16', 'float16')(256)
        base = zero_arg(*args)
        torch.npu.synchronize()
        same_gpu = k5__bitwise_diff(base[0].cpu(), gpu_form(*args)[0].cpu())
        same_wide = k5__bitwise_diff(base[0].cpu(), wide(*args)[0].cpu())
        print(f"  {('OK' if same_gpu == 0 and same_wide == 0 else 'WARN')} bnd-build-form: tuple={tuple(base[0].shape)} dtype={base[0].dtype}, (512) differs by {same_gpu}, (256) differs by {same_wide}", flush=True)
        assert same_gpu == 0 and same_wide == 0
    attempt('bnd-build-form', build_form)
    refusals = [('bnd-refuse-c32', dict(chunk_size=32)), ('bnd-refuse-k96', dict(dim_k=96)), ('bnd-refuse-v32', dict(dim_v=32)), ('bnd-refuse-pc7', dict(partition_chunks=7)), ('bnd-refuse-s1000', dict(seq_len=1000)), ('bnd-refuse-s1536', dict(seq_len=1536)), ('bnd-refuse-b0', dict(batch=0)), ('bnd-refuse-gate32', dict(gate_dtype='float32'))]
    for name, over in refusals:
        kwargs = dict(batch=2, seq_len=2048, heads=4, dim_k=64, dim_v=64, chunk_size=k5_CHUNK_SIZE, partition_chunks=k5_PARTITION_CHUNKS, dtype='bfloat16', gate_dtype='float16')
        kwargs.update(over)
        try:
            k5__plan(kwargs['batch'], kwargs['seq_len'], kwargs['heads'], kwargs['dim_k'], kwargs['dim_v'], kwargs['chunk_size'], kwargs['partition_chunks'], kwargs['dtype'], kwargs['gate_dtype'])
        except ValueError as exc:
            print(f'  OK {name}: ValueError: {str(exc)[:110]}', flush=True)
        else:
            failures += 1
            print(f'  WARN {name}: expected ValueError, the build was accepted', flush=True)
    if failures:
        print(f'  WARN boundary: {failures} advisory checks did not pass', flush=True)

def k5_main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', default='L0', choices=['L0', 'L1', 'L2', 'boundary', 'all'])
    args = parser.parse_args()
    checks = {'L0': k5_run_L0, 'L1': k5_run_L1, 'L2': k5_run_L2, 'boundary': k5_run_boundary}
    for run in checks.values() if args.level == 'all' else [checks[args.level]]:
        run()
    for (tag, key), best in sorted(k5__MAX_DIFF.items()):
        print(f"max_diff {tag} {key[0]}/{key[1]}/{key[2]}: max_abs={best['max_abs']:.3e} worst_bound_ratio={best['tol_ratio']:.3f} over {best['cases']} cases", flush=True)
    print('[PRECISION_PASS]')

# ---------------------------------------------------------------------------
# Composite pipeline: GLAFwdOp's five launches end to end
#
# Everything above this line is the five per-kernel modules (Stage 3 baselines and the
# Stage 4 tuned drop-ins), each renamed into its own `k{n}_` namespace so this one file
# carries all of them.  `KERNEL_FACTORIES` (written by `_build_aggregate.py`) maps the
# wrapper's names to them.
# ---------------------------------------------------------------------------

# ===========================================================================
# k5 -- round-4 Cube form of the replay launch (candidate lever, see opt_log)
# ===========================================================================
# The ablation probe (perf_opt/logs/attribution/ablate_r5_*) measured the r3 replay as
# 73 % two Vector contractions (qT@h 280 us, A@v 310 us at prefill-16k) + 15 % the gated-q
# build + 3 % the state fold + 8 % everything else, with the Cube idle: the unit contract
# (64x64x64 per chunk-head) is one MAD tile per contraction, so the Cube does in one
# instruction burst what the Vector pipe does in 64 x 4096-lane MAC steps.
#
# This form keeps the maths and the pipeline contract identical and moves both
# contractions to the Cube:
#
#     o = qg @ h + A @ v          (both are (M=t, K=.), the same (c, vt) accumulator)
#     qg[t,d] = q[t,d] * 2^{gc[t,d]} * scale        built in [t,d] -- the natural q layout
#     h[d,vv] = dec[d] * S_p[d,vv] + Z[d,vv]        the same fold as r3
#
# so the Vector side becomes three coalesced elementwise passes (h fold, qg build, output
# cast) and the transposed qT staging of r3 disappears entirely.  ``A`` and ``v`` are
# already 16-bit, so ``A @ v`` needs no precision split; ``qg @ h`` is float32 on both
# sides, so it is split into a hi + lo bf16/fp16 pair and the 3-term expansion
# hi.hi + lo.hi + hi.lo reproduces ~17 mantissa bits -- the same device the ``a`` launch
# already uses for the gated QK^T.
k5_CUBE_TERMS = 3
k5_CUBE_CORES = 28
# r6 O2b: fuse the causal intra-chunk product into the replay launch (bf16 only) so the
# 16.8 MB `a` write + read disappear and the standalone `a` launch only allocates the tile.
#
# r7: the same merge is extended to the two paths r6 left alone, and the dead `a` GM store
# is dropped.  Each knob below is one experiment (one lever per branch):
#   k5_FUSE_BF16 -- r6's path (bf16 K=V=64), single-term bf16 A operands
#   k5_FUSE_FP16 -- fp16 path, THREE-term bf16 A operands (see k5__fuse_terms)
#   k5_FUSE_WIDE -- bf16 K=V=128 path, single-term bf16 A operands
#   k5_A_STORE   -- whether the fused launch still stores `a` to GM.  `a` is a private
#                  intermediate with no reader once its producer is inside its consumer, so
#                  the store is dead work -- but it measures *cheaper* to keep on the bf16
#                  path and *much* more expensive on the fp16 path (see opt_log 3.3), so the
#                  mode is per path and the measurement, not the argument, decides.
#   k5_MERGE_GATE_PASSES -- fold the fused A's per-tile Vector passes into one body each.
k5_FUSE_A = True
k5_FUSE_BF16 = True
k5_FUSE_FP16 = True
k5_FUSE_WIDE = False
k5_A_STORE_MODE = 'bf16'
k5_MERGE_GATE_PASSES = False
# Identity of the current build; part of every compile-cache key so an edited knob can never
# return a kernel compiled from a different variant inside one process.
k5_VARIANT = 10


def k5__a_store(dtype, a_terms):
    """Does the fused launch still write ``a`` to GM?  See ``k5_A_STORE_MODE``."""
    if not a_terms:
        return False  # not fused: the standalone `a` launch owns the tile
    if k5_A_STORE_MODE == 'all':
        return True
    if k5_A_STORE_MODE == 'none':
        return False
    return dtype == 'bfloat16'


def k5__fuse_terms(dtype, dim_k=64):
    """Number of MAD terms the fused ``A`` contraction uses; 0 = keep the standalone launch.

    The fused launch computes the intra-chunk product from ``q``/``k``/``gate`` with
    ``kg = k . 2^(-gate)`` (the gate is the in-chunk cumulative sum, so ``-gate >= 0``).  The
    exponent therefore reaches ``+span`` where ``span`` is a chunk's total gate span (up to
    ~38 log2 on the manifest data).  bf16's exponent range (2^+-126) holds that; fp16's
    (2^+-16) does not.

    r6 read that as "fp16 cannot be fused".  It is a *storage-dtype* limit, not a
    mathematical one: the standalone ``a`` kernel already keeps its gated operands in
    **bfloat16 for both activation dtypes** (``k2_CUBE_DTYPE``) and recovers the mantissa
    with a hi/lo pair and the three-term expansion ``hi.hi + hi.lo + lo.hi``.  So the fp16
    path fuses with the *A operands* in bf16 (three terms, ~17 mantissa bits -- the same
    precision the standalone launch gives) while the ``h`` product keeps its fp16 operands.
    bf16 needs one term, which is exactly what the standalone bf16 ``a`` does (one band).
    """
    if not k5_FUSE_A or dim_k not in (64, 128):
        return 0
    if dtype == 'bfloat16':
        if dim_k == 64:
            return 1 if k5_FUSE_BF16 else 0
        return 1 if k5_FUSE_WIDE else 0
    if dtype == 'float16':
        # K = 128 at three terms exceeds this toolchain's dynamic-UB bound
        # (``Z3 loop scheduling failed: scope "shared" capacity 221184 is insufficient for
        # minimum buffer usage 235264``), so the fp16 128-wide path keeps the two-launch form
        # (it is an L0 contract case only; no benchmark workload has K = 128 at fp16).
        return 3 if (k5_FUSE_FP16 and dim_k == 64) else 0
    return 0


def k5__fuse_a_for(dtype, dim_k=64, dim_v=64):
    """Does this (dtype, dim_k) path fuse ``a`` into ``replay``?  Keyed on ``dim_k`` only, so
    the ``a`` factory and the ``replay`` factory always agree (they are told the same
    ``dim_k``; ``a``'s own shape does not depend on ``dim_v``)."""
    return k5__fuse_terms(dtype, dim_k) > 0


def k5__plan_cube(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype, terms):
    """``k5__plan`` with the mix-kernel launch shape (one block = 1 AIC + 2 AIVs)."""
    plan = dict(k5__plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype, gate_dtype))
    tasks = plan['tasks']
    grid = min(k5_CUBE_CORES, tasks)
    plan['grid'] = grid
    plan['tpc'] = (tasks + grid - 1) // grid
    a_terms = k5__fuse_terms(dtype, dim_k)
    plan['fuse_a'] = a_terms > 0
    plan['a_terms'] = a_terms
    plan['cube_resident'] = k5__cube_ub_bytes(dim_k, plan['vt'], chunk_size, plan['resident_sp'],
                                              a_terms, dtype)
    if plan['cube_resident'] + (4 * dim_k * plan['vt'] if plan['resident_sp'] else 0) > k5_UB_RESIDENT_LIMIT:
        plan['resident_sp'] = False
        plan['cube_resident'] = k5__cube_ub_bytes(dim_k, plan['vt'], chunk_size, False, a_terms, dtype)
    if plan['cube_resident'] > k5_UB_CAPACITY:
        raise ValueError(f"Cube replay UB residency {plan['cube_resident']} B exceeds {k5_UB_CAPACITY} B")
    return plan


def k5__cube_ub_bytes(dim_k, vt, chunk_size, resident_sp, a_terms=0, dtype='bfloat16'):
    """UB residency of the Cube replay: 16-bit q/g/qg/hi/lo staging + fp32 h/o tiles.

    ``a_terms`` > 0 adds the fused ``A`` tiles (r6 O2b / r7): the raw key rows, the fp32
    gated key, the bf16 gated-key terms, the ``(c, c)`` accumulator half and the masked
    16-bit A tile.  When the activation dtype is not bf16 the *A-side* q operands need their
    own bf16 tiles (the ``h``-product q tiles keep the activation dtype).
    """
    c = chunk_size
    half_c = c // 2
    half_k = dim_k // 2
    total = (half_c * dim_k * 2 * 4)          # q_ub, g_ub, qh2, ql2
    total += half_c * dim_k * 4               # qg32 (float32 gated q of this AIV)
    total += half_k * vt * 4 * 3              # h_ub, z_ub, o32
    total += half_k * vt * 2 * 2              # hh2, hl2
    total += half_c * vt * 2                  # o16
    total += half_k * 4                       # dec
    if a_terms:
        total += half_c * dim_k * 2           # k_ub   (the key rows of this AIV)
        total += half_c * dim_k * 4           # kg32   (gated key, float32)
        total += a_terms * half_c * dim_k * 2  # kh_2 (+ kl_2): bf16 gated-key terms
        if dtype != 'bfloat16':
            total += a_terms * half_c * dim_k * 2  # qah_2 (+ qal_2): bf16 gated-q terms
        total += half_c * c * 4               # s_a    (the A accumulator half of this AIV)
        total += half_c * c * 2               # a16    (masked A tile, 16-bit)
        total += dim_k * 2                    # grow (the chunk's first gate row)
    if resident_sp:
        total += half_k * vt * 4
    return total


def k5__make_main_cube(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks,
                       scale, dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc, nchunks,
                       group, ngroup, resident_sp, threads, terms, a_terms=0, variant=0):
    """The traced program: both contractions as one L0C accumulator, Vector only stages.

    r6 O2b (``a_terms`` > 0): the launch also evaluates the causal intra-chunk product that
    the standalone ``a`` launch produces, so the 16.8 MB ``a`` write + read disappear:

        A = qg @ kg^T,  qg = q . 2^{gate} . scale,  kg = k . 2^{-gate}
        a16[i,j] = (j <= i) ? A[i,j] : 0        # written back to ``a`` (same values)
        o = qg @ h + a16 @ v                    # the second contraction unchanged

    ``qg`` is the tile ``replay`` already builds, so the gating of ``q`` is shared; ``a``'s
    standalone launch instead anchored ``q`` at the chunk's first gate row, which differs from
    ``replay``'s anchor by the exact power of two ``2^{-gate[0,d]}`` -- an exact shift, so the
    fused ``A`` keeps ``a``'s bits (bf16).

    The A operands are **bfloat16 in every path** (``a_dt``), because ``kg`` reaches
    ``2^{+span}`` and only bf16's exponent range holds it.  ``a_terms`` is 1 when the
    activation dtype is bf16 (the standalone bf16 ``a`` is one band, one term) and 3 for fp16,
    where the bf16 hi/lo pair with the three-term expansion recovers the ~17 mantissa bits the
    standalone fp16 launch gets from the same trick.  For fp16 the A-side q operands are their
    own bf16 tiles; for bf16 the existing ``h``-product q tiles are reused.
    """
    c = chunk_size
    pc = partition_chunks
    half_c = c // 2
    half_k = dim_k // 2
    cube_dtype = dtype
    fuse_a = a_terms > 0
    a_dt = 'bfloat16'
    a_split = a_terms > 1
    q_reuse = fuse_a and dtype == 'bfloat16'
    store_a = k5__a_store(dtype, a_terms)
    merge_gate = k5_MERGE_GATE_PASSES

    @T.prim_func
    def k5_main(q: T.Tensor((batch, seq_len, heads, dim_k), dtype), kin: T.Tensor((batch, seq_len, heads, dim_k), dtype), v: T.Tensor((batch, seq_len, heads, dim_v), dtype), g_cumsum: T.Tensor((batch, seq_len, heads, dim_k), gate_dtype), initial_states: T.Tensor((batch, npart, heads, dim_k, dim_v), 'float32'), ws: T.Tensor((batch, npart, heads, pc + 2, dim_k, dim_v), 'float32'), a: T.Tensor((batch, seq_len, heads, chunk_size), dtype), o: T.Tensor((batch, seq_len, heads, dim_v), dtype), final_state: T.Tensor((batch, heads, dim_k, dim_v), 'float32')):
        with T.Kernel(grid) as bx:
            qh_1 = T.alloc_l1((c, dim_k), cube_dtype)
            ql_1 = T.alloc_l1((c, dim_k), cube_dtype)
            hh_1 = T.alloc_l1((dim_k, vt), cube_dtype)
            hl_1 = T.alloc_l1((dim_k, vt), cube_dtype)
            a_1 = T.alloc_l1((c, c), cube_dtype)
            v_1 = T.alloc_l1((c, vt), dtype)
            qa = T.alloc_l0a((c, dim_k), cube_dtype)
            qal = T.alloc_l0a((c, dim_k), cube_dtype)
            aa = T.alloc_l0a((c, c), cube_dtype)
            hb = T.alloc_l0b((dim_k, vt), cube_dtype)
            hbl = T.alloc_l0b((dim_k, vt), cube_dtype)
            vb = T.alloc_l0b((c, vt), dtype)
            acc = T.alloc_l0c((c, vt), 'float32')
            q_ub = T.alloc_shared((half_c, dim_k), dtype)
            g_ub = T.alloc_shared((half_c, dim_k), gate_dtype)
            qg32 = T.alloc_shared((half_c, dim_k), 'float32')
            qh_2 = T.alloc_shared((half_c, dim_k), cube_dtype)
            ql_2 = T.alloc_shared((half_c, dim_k), cube_dtype)
            h_ub = T.alloc_shared((half_k, vt), 'float32')
            z_ub = T.alloc_shared((half_k, vt), 'float32')
            hh_2 = T.alloc_shared((half_k, vt), cube_dtype)
            hl_2 = T.alloc_shared((half_k, vt), cube_dtype)
            o32 = T.alloc_shared((half_c, vt), 'float32')
            o16 = T.alloc_shared((half_c, vt), dtype)
            dec = T.alloc_shared((half_k,), 'float32')
            if fuse_a:
                k_ub = T.alloc_shared((half_c, dim_k), dtype)
                kg32 = T.alloc_shared((half_c, dim_k), 'float32')
                kh_2 = T.alloc_shared((half_c, dim_k), a_dt)
                s_a = T.alloc_shared((half_c, c), 'float32')
                a16 = T.alloc_shared((half_c, c), dtype)
                kh_1 = T.alloc_l1((c, dim_k), a_dt)
                kb = T.alloc_l0b((c, dim_k), a_dt)
                acc_a = T.alloc_l0c((c, c), 'float32')
                if a_split:
                    kl_2 = T.alloc_shared((half_c, dim_k), a_dt)
                    kl_1 = T.alloc_l1((c, dim_k), a_dt)
                    kbl = T.alloc_l0b((c, dim_k), a_dt)
                if a_split and not q_reuse:
                    qah_2 = T.alloc_shared((half_c, dim_k), a_dt)
                    qal_2 = T.alloc_shared((half_c, dim_k), a_dt)
                    qah_1 = T.alloc_l1((c, dim_k), a_dt)
                    qal_1 = T.alloc_l1((c, dim_k), a_dt)
                    qaa = T.alloc_l0a((c, dim_k), a_dt)
                    qaal = T.alloc_l0a((c, dim_k), a_dt)
            if resident_sp:
                sp_ub = T.alloc_shared((half_k, vt), 'float32')
            else:
                sp_t = T.alloc_shared((half_k, vt), 'float32')
            sh = T.alloc_shared((1,), 'int32')
            sh[0] = T.call_extern('int32', 'asc_get_sub_block_id')
            c0 = half_c * sh[0]
            d0 = half_k * sh[0]
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    ib = tk // (ngroup * heads * nv)
                    ih = tk // (ngroup * nv) % heads
                    ig = tk // nv % ngroup
                    ivb = tk % nv
                    v0 = ivb * vt
                    ch0 = ig * group
                    ip = ch0 // pc
                    if resident_sp:
                        T.copy(initial_states[ib, ip, ih, d0:d0 + half_k, v0:v0 + vt], sp_ub)
                    for il in T.serial(group):
                        ch = ch0 + il
                        cs = ch * c
                        ilp = ch % pc
                        T.copy(q[ib, cs + c0:cs + c0 + half_c, ih, :], q_ub)
                        T.copy(g_cumsum[ib, cs + c0:cs + c0 + half_c, ih, :], g_ub)
                        T.copy(ws[ib, ip, ih, ilp, d0:d0 + half_k, v0:v0 + vt], h_ub)
                        T.copy(ws[ib, ip, ih, pc + 1, ilp, d0:d0 + half_k], dec)
                        if not fuse_a:
                            T.copy(a[ib, cs:cs + c, ih, :], a_1)
                        else:
                            T.copy(kin[ib, cs + c0:cs + c0 + half_c, ih, :], k_ub)
                        T.copy(v[ib, cs:cs + c, ih, v0:v0 + vt], v_1)
                        if not resident_sp:
                            T.copy(initial_states[ib, ip, ih, d0:d0 + half_k, v0:v0 + vt], z_ub)
                        with T.SimtVF(threads=threads):
                            if resident_sp:
                                for d, vv in T.Parallel(half_k, vt):
                                    h_ub[d, vv] = dec[d] * sp_ub[d, vv] + h_ub[d, vv]
                            else:
                                for d, vv in T.Parallel(half_k, vt):
                                    h_ub[d, vv] = dec[d] * z_ub[d, vv] + h_ub[d, vv]
                            for d, vv in T.Parallel(half_k, vt):
                                hh_2[d, vv] = T.cast(h_ub[d, vv], cube_dtype)
                            if terms > 1:
                                for d, vv in T.Parallel(half_k, vt):
                                    hl_2[d, vv] = T.cast(h_ub[d, vv] - T.cast(hh_2[d, vv], 'float32'), cube_dtype)
                            for t, d in T.Parallel(half_c, dim_k):
                                qg32[t, d] = T.cast(q_ub[t, d], 'float32') * T.exp2(T.cast(g_ub[t, d], 'float32') * k5_LOG2E) * scale
                            if merge_gate and a_split and not q_reuse:
                                # One Vector pass emits the h-product q tile and both bf16
                                # A-side terms: all three read only qg32, so there is no
                                # read-after-write inside the body.
                                for t, d in T.Parallel(half_c, dim_k):
                                    qh_2[t, d] = T.cast(qg32[t, d], cube_dtype)
                                    qah_2[t, d] = T.cast(qg32[t, d], a_dt)
                                    qal_2[t, d] = T.cast(qg32[t, d] - T.cast(T.cast(qg32[t, d], a_dt), 'float32'), a_dt)
                            else:
                                for t, d in T.Parallel(half_c, dim_k):
                                    qh_2[t, d] = T.cast(qg32[t, d], cube_dtype)
                                if fuse_a and a_split and not q_reuse:
                                    for t, d in T.Parallel(half_c, dim_k):
                                        qah_2[t, d] = T.cast(qg32[t, d], a_dt)
                                    for t, d in T.Parallel(half_c, dim_k):
                                        qal_2[t, d] = T.cast(qg32[t, d] - T.cast(qah_2[t, d], 'float32'), a_dt)
                            if fuse_a:
                                for t, d in T.Parallel(half_c, dim_k):
                                    kg32[t, d] = T.cast(k_ub[t, d], 'float32') * T.exp2((0 - T.cast(g_ub[t, d], 'float32')) * k5_LOG2E)
                                if merge_gate and a_split:
                                    for t, d in T.Parallel(half_c, dim_k):
                                        kh_2[t, d] = T.cast(kg32[t, d], a_dt)
                                        kl_2[t, d] = T.cast(kg32[t, d] - T.cast(T.cast(kg32[t, d], a_dt), 'float32'), a_dt)
                                else:
                                    for t, d in T.Parallel(half_c, dim_k):
                                        kh_2[t, d] = T.cast(kg32[t, d], a_dt)
                                    if a_split:
                                        for t, d in T.Parallel(half_c, dim_k):
                                            kl_2[t, d] = T.cast(kg32[t, d] - T.cast(kh_2[t, d], 'float32'), a_dt)
                            if terms > 1:
                                for t, d in T.Parallel(half_c, dim_k):
                                    ql_2[t, d] = T.cast(qg32[t, d] - T.cast(qh_2[t, d], 'float32'), cube_dtype)
                        T.dual_copy(qh_2, qh_1)
                        T.dual_copy(hh_2, hh_1)
                        if terms > 1:
                            T.dual_copy(ql_2, ql_1)
                            T.dual_copy(hl_2, hl_1)
                        T.copy(qh_1, qa)
                        T.copy(hh_1, hb)
                        T.gemm(qa, hb, acc, clear_accum=True)
                        if terms > 1:
                            T.copy(ql_1, qal)
                            T.copy(hl_1, hbl)
                            T.gemm(qal, hb, acc, clear_accum=False)
                            T.gemm(qa, hbl, acc, clear_accum=False)
                        if fuse_a:
                            T.dual_copy(kh_2, kh_1)
                            T.copy(kh_1, kb)
                            if a_split:
                                T.dual_copy(kl_2, kl_1)
                                T.copy(kl_1, kbl)
                            if q_reuse:
                                T.gemm(qa, kb, acc_a, transpose_B=True, clear_accum=True)
                            else:
                                T.dual_copy(qah_2, qah_1)
                                T.dual_copy(qal_2, qal_1)
                                T.copy(qah_1, qaa)
                                T.copy(qal_1, qaal)
                                T.gemm(qaa, kb, acc_a, transpose_B=True, clear_accum=True)
                            if a_split:
                                # The three-term expansion is what the standalone fp16 `a`
                                # launch buys with a bf16 hi/lo pair (~17 mantissa bits).
                                if q_reuse:
                                    T.gemm(qa, kbl, acc_a, transpose_B=True, clear_accum=False)
                                    T.gemm(qal, kb, acc_a, transpose_B=True, clear_accum=False)
                                else:
                                    T.gemm(qaa, kbl, acc_a, transpose_B=True, clear_accum=False)
                                    T.gemm(qaal, kb, acc_a, transpose_B=True, clear_accum=False)
                            T.dual_copy(acc_a, s_a)
                            with T.SimtVF(threads=threads):
                                for rr, j in T.Parallel(half_c, c):
                                    a16[rr, j] = T.if_then_else(j <= c0 + rr, T.cast(s_a[rr, j], dtype), T.cast(0, dtype))
                            if store_a:
                                T.copy(a16, a[ib, cs + c0:cs + c0 + half_c, ih, :])
                            T.dual_copy(a16, a_1)
                        T.copy(a_1, aa)
                        T.copy(v_1, vb)
                        T.gemm(aa, vb, acc, clear_accum=False)
                        T.dual_copy(acc, o32)
                        with T.SimtVF(threads=threads):
                            for t, vv in T.Parallel(half_c, vt):
                                o16[t, vv] = T.cast(o32[t, vv], dtype)
                        T.copy(o16, o[ib, cs + c0:cs + c0 + half_c, ih, v0:v0 + vt])
                        if ch == nchunks - 1:
                            T.copy(ws[ib, ip, ih, pc, d0:d0 + half_k, v0:v0 + vt], z_ub)
                            T.copy(ws[ib, ip, ih, pc + 1, pc, d0:d0 + half_k], dec)
                            if resident_sp:
                                with T.SimtVF(threads=threads):
                                    for d, vv in T.Parallel(half_k, vt):
                                        z_ub[d, vv] = dec[d] * sp_ub[d, vv] + z_ub[d, vv]
                            else:
                                T.copy(initial_states[ib, ip, ih, d0:d0 + half_k, v0:v0 + vt], sp_t)
                                with T.SimtVF(threads=threads):
                                    for d, vv in T.Parallel(half_k, vt):
                                        z_ub[d, vv] = dec[d] * sp_t[d, vv] + z_ub[d, vv]
                            T.copy(z_ub, final_state[ib, ih, d0:d0 + half_k, v0:v0 + vt])
    return k5_main


@functools.lru_cache(maxsize=32)
def k5__compile_cube(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, scale,
                     dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc, nchunks, group,
                     ngroup, resident_sp, threads, terms, a_terms=0, variant=0):
    """Compile one Cube-replay program; the key is the full program-defining tuple."""
    program = k5__make_main_cube(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks,
                                 scale, dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc,
                                 nchunks, group, ngroup, resident_sp, threads, terms, a_terms,
                                 variant)
    compiled = tilelang.compile(program, target='ascend', out_idx=[-2, -1])

    def call(q, k, v, g_cumsum, initial_states, a):
        """The wrapper's six-argument call.  ``k`` is read only when the fused path builds
        the intra-chunk product (r6 O2b); the state workspace is internal."""
        ws = chunk_state_ws(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks)
        return compiled(q, k, v, g_cumsum, initial_states, ws, a)

    return call


KERNEL_FACTORIES = {
    'gla_precompute_g_kernel': k1_gla_precompute_g_kernel,
    # r6 O2b: bf16 fuses the intra-chunk product into `replay`; fp16 keeps the two-launch path
    'gla_fwd_a_kernel': k2_gla_fwd_a_kernel_pipeline,
    '_gla_fwd_h_summary_kernel': k3__gla_fwd_h_summary_kernel,
    '_gla_fwd_h0_scan_kernel': k4__gla_fwd_h0_scan_kernel,
    '_gla_fwd_partitioned_replay_kernel': k5__gla_fwd_partitioned_replay_kernel,
}
KERNEL_SOURCE = {
    # r3: same bodies as the r2 artifact, with the VF thread domain at 512
    'gla_precompute_g_kernel': 'gla_precompute_g_kernel.py',
    'gla_fwd_a_kernel': 'gla_fwd_a_kernel_cube.py',
    '_gla_fwd_h_summary_kernel': '_gla_fwd_h_summary_kernel_cube.py',
    '_gla_fwd_h0_scan_kernel': '_gla_fwd_h0_scan_kernel.py',
    # r3: reads the per-chunk state workspace, chunk-group parallel, no state recurrence
    '_gla_fwd_partitioned_replay_kernel': '_gla_fwd_partitioned_replay_kernel.py',
}

_CHUNK = 64
_PARTITION_CHUNKS = 16
_TORCH_TO_TL2 = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}
_OP_TOL = {  # the op-level tolerances of tests/ops/test_gla.py
    torch.float16: (1e-3, 1e-3, 3e-3),
    torch.bfloat16: (1.6e-2, 1.6e-2, 1.6e-2),
}


def golden_gla_fwd(q, k, v, g, initial_state=None, *, scale=None):
    """GLA prefill as its per-token recurrence, in float64 on the host (B, S, H, D).

    ``S_t = exp(g_t) * S_{t-1} + k_t v_t^T``, ``o_t = scale * q_t^T S_t``; the state stays
    float64 (so no gate overflows the chunked form's ``exp(-g)`` factor) and comes back as
    the activation dtype for ``o`` and float32 for the state, which is what the op returns.
    """
    batch, seq_len, heads, dim_k = q.shape
    dim_v = v.shape[-1]
    out_dtype = q.dtype
    device = q.device
    scale = dim_k ** -0.5 if scale is None else scale
    qh, kh, vh, gh = (t.detach().float().cpu() for t in (q, k, v, g))
    state = (
        torch.zeros(batch, heads, dim_k, dim_v, dtype=torch.float64)
        if initial_state is None
        else initial_state.detach().float().cpu().double()
    )
    outputs = []
    for step in range(qh.shape[1]):
        state = state * gh[:, step].double().exp().unsqueeze(-1) + (
            kh[:, step].double().unsqueeze(-1) * vh[:, step].double().unsqueeze(-2)
        )
        outputs.append(torch.einsum("bhk,bhkv->bhv", qh[:, step].double() * scale, state))
    out = torch.stack(outputs, dim=1).float().to(out_dtype).to(device)
    return out, state.float().to(device)


def _pipeline(dtype, scale, has_state, device_index=None):
    """Build the five launches for one (dtype, scale, state) tuple, as the wrapper does."""
    dt = _TORCH_TO_TL2[dtype]

    def build(batch, seq_len, heads, dim_k, dim_v):
        k1 = KERNEL_FACTORIES["gla_precompute_g_kernel"](
            batch, seq_len, heads, dim_k, _CHUNK, dt, "float16")(2)
        k2 = KERNEL_FACTORIES["_gla_fwd_h_summary_kernel"](
            batch, seq_len, heads, dim_k, dim_v, _CHUNK, _PARTITION_CHUNKS, dt, "float16",
            num_v_partitions=1, num_k_partitions=2)(2)
        k3 = KERNEL_FACTORIES["_gla_fwd_h0_scan_kernel"](
            batch, heads, seq_len // (_CHUNK * _PARTITION_CHUNKS), dim_k, dim_v,
            has_initial_state=has_state)()
        k4 = KERNEL_FACTORIES["gla_fwd_a_kernel"](
            batch, seq_len, heads, dim_k, _CHUNK, scale, dt, "float16")()
        k5 = KERNEL_FACTORIES["_gla_fwd_partitioned_replay_kernel"](
            batch, seq_len, heads, dim_k, dim_v, _CHUNK, _PARTITION_CHUNKS, scale, dt,
            "float16")()
        return k1, k2, k3, k4, k5

    return build


def run_pipeline(build, q, k, v, g, initial_state=None):
    """One call: gate -> summaries/scan -> a -> replay, exactly the wrapper's order."""
    k1, k2, k3, k4, k5 = build
    unread = torch.empty(1, dtype=torch.float32, device=q.device)
    gate = k1(g)
    summaries, log_decays = k2(k, v, gate)
    state = initial_state if initial_state is not None else unread
    partition_states = k3(summaries, log_decays, state)
    a = k4(q, k, gate)
    return k5(q, k, v, gate, partition_states, a)


def _inputs(batch, seq_len, heads, dim_k, dim_v, dtype, seed=0, gate_scale=1.0,
            has_state=False):
    """Inputs with the workload's magnitudes (the op's own tests use the same)."""
    torch.manual_seed(seed)
    qk = (batch, seq_len, heads, dim_k)
    q = torch.randn(qk, dtype=dtype) * 0.1
    k = torch.randn(qk, dtype=dtype) * 0.1
    v = torch.randn((batch, seq_len, heads, dim_v), dtype=dtype) * 0.1
    g = -torch.rand(qk, dtype=torch.float32) * gate_scale
    state = None
    if has_state:
        state = torch.randn(batch, heads, dim_k, dim_v, dtype=torch.float32) * 0.1
    dev = "npu"
    return (q.to(dev), k.to(dev), v.to(dev), g.to(dtype).to(dev),
            state.to(dev) if state is not None else None)


def _stats(got, want):
    got = got.float()
    want = want.float()
    diff = (got - want).abs()
    denom = want.abs().clamp_min(1e-30)
    return float(diff.max()), float((diff / denom).max())


def composite_case(name, batch, seq_len, heads, dim_k, dim_v, dtype, scale=None,
                   has_state=False, seed=0, tag="L0"):
    """One composite call against the float64 per-token golden, at the op's tolerances."""
    q, k, v, g, state = _inputs(batch, seq_len, heads, dim_k, dim_v, dtype, seed=seed,
                                has_state=has_state)
    scale_val = dim_k ** -0.5 if scale is None else float(scale)
    build = _pipeline(dtype, scale_val, has_state)(batch, seq_len, heads, dim_k, dim_v)
    got_o, got_s = run_pipeline(build, q, k, v, g, state)
    torch.npu.synchronize()
    want_o, want_s = golden_gla_fwd(q, k, v, g, state, scale=scale)
    got_o, got_s = got_o.cpu(), got_s.cpu()
    want_o, want_s = want_o.cpu(), want_s.cpu()
    atol, rtol, satol = _OP_TOL[dtype]
    o_abs, o_rel = _stats(got_o, want_o)
    s_abs, s_rel = _stats(got_s, want_s)
    ok = (torch.allclose(got_o.float(), want_o.float(), atol=atol, rtol=rtol)
          and torch.allclose(got_s.float(), want_s.float(), atol=satol, rtol=rtol))
    print(f"  {'OK' if ok else 'FAIL'} {name}: B={batch} S={seq_len} H={heads} "
          f"K={dim_k} V={dim_v} {str(dtype)[6:]} state={has_state} | "
          f"o max_abs={o_abs:.3e} max_rel={o_rel:.3e} | "
          f"state max_abs={s_abs:.3e} max_rel={s_rel:.3e}", flush=True)
    assert ok, (f"{tag} {name}: composite output outside atol={atol}/rtol={rtol} "
                f"(o {o_abs:.3e}, state {s_abs:.3e})")
    return got_o, got_s


def run_L0():
    """The op contract: dtypes, both state modes, K = V in {64, 128}, the smallest row."""
    print("L0: composite contract cases", flush=True)
    composite_case("smoke-bf16", 2, 1024, 4, 64, 64, torch.bfloat16, seed=1)
    composite_case("smoke-bf16-state", 2, 1024, 4, 64, 64, torch.bfloat16, seed=2,
                   has_state=True)
    composite_case("smoke-fp16", 2, 1024, 4, 64, 64, torch.float16, seed=3)
    composite_case("k128-state", 1, 1024, 2, 128, 128, torch.bfloat16,
                   scale=128 ** -0.5, seed=4, has_state=True)
    composite_case("k128-fp16", 1, 2048, 2, 128, 128, torch.float16,
                   scale=128 ** -0.5, seed=5)
    composite_case("scale-caller", 2, 1024, 4, 64, 64, torch.bfloat16, scale=0.125, seed=6)
    print("[PRECISION_PASS] L0", flush=True)


def run_L1():
    """Every manifest workload of GLAFwdOp (smoke included; both state modes)."""
    print("L1: manifest workloads", flush=True)
    cases = [
        ("gla-fwd-smoke", 2, 1024, 4, 64, 64, torch.bfloat16, None, False),
        ("prefill-2k", 2, 2048, 4, 64, 64, torch.bfloat16, None, False),
        ("prefill-4k", 2, 4096, 4, 64, 64, torch.bfloat16, None, True),
        ("prefill-8k", 2, 8192, 4, 64, 64, torch.bfloat16, None, False),
        ("prefill-16k", 2, 16384, 4, 64, 64, torch.bfloat16, None, True),
        ("prefill-8k-scaled", 2, 8192, 4, 64, 64, torch.bfloat16, 0.125, False),
        ("prefill-4k-wide-128", 1, 4096, 16, 128, 128, torch.bfloat16, 128 ** -0.5, True),
        ("prefill-2k-fp16", 2, 2048, 4, 64, 64, torch.float16, None, False),
        ("prefill-16k-fp16", 2, 16384, 4, 64, 64, torch.float16, None, True),
    ]
    for name, b, s, h, dk, dv, dt, sc, st in cases:
        composite_case(name, b, s, h, dk, dv, dt, scale=sc, has_state=st, seed=100 + s,
                       tag="L1")
    print("[PRECISION_PASS] L1", flush=True)


def _bench(legs, args, iters=20, warmup=5):
    """Warm, repeated host wall clock (advisory only: the Stage 4 number is the union).
    """
    for fn in legs:
        for _ in range(warmup):
            fn(*args)
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(3):
        begin = time.perf_counter()
        for _ in range(iters):
            for fn in legs:
                fn(*args)
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - begin) / iters)
    return best


def run_L2():
    """Large shapes, host wall clock only (advisory, not the Stage 4 measurement)."""
    print("L2: large shapes, advisory wall clock", flush=True)
    cases = [
        ("L2-16k", 2, 16384, 4, 64, 64, torch.bfloat16, None, True),
        ("L2-wide-128", 1, 4096, 16, 128, 128, torch.bfloat16, 128 ** -0.5, True),
        ("L2-8k-fp16", 2, 8192, 4, 64, 64, torch.float16, None, False),
    ]
    for name, b, s, h, dk, dv, dt, sc, st in cases:
        q, k, v, g, state = _inputs(b, s, h, dk, dv, dt, seed=7, has_state=st)
        scale_val = dk ** -0.5 if sc is None else float(sc)
        build = _pipeline(dt, scale_val, st)(b, s, h, dk, dv)
        us = _bench([lambda: run_pipeline(build, q, k, v, g, state)], ()) * 1e6
        moved = (b * s * h * (3 * dk + 2 * dv) * 2
                 + (2 if st else 1) * b * h * dk * dv * 4)
        print(f"  OK {name}: wall={us:.1f} us ({moved / (us * 1e-6) / 1e12:.2f} TB/s, "
              f"launch included)", flush=True)


def run_boundary():
    """Contract edges: the refusals the migrated region declares, and one-chunk rows."""
    print("boundary: refusals and shape edges", flush=True)
    composite_case("bnd-one-chunk", 2, 1024, 4, 64, 64, torch.bfloat16, seed=11)
    # P = 3 (S = 3072) is a legal call: three whole 1024-token partitions.  The upstream
    # contract refuses only S % 1024 != 0 and K/V outside {64, 128}, so this row is a
    # positive case at both dtypes (the Stage 4 r2 correction of the case list).
    composite_case("bnd-p3-s3072", 2, 3072, 4, 64, 64, torch.bfloat16, seed=32)
    composite_case("bnd-p3-s3072-fp16-state", 2, 3072, 4, 64, 64, torch.float16,
                   has_state=True, seed=33)
    build = _pipeline(torch.bfloat16, 0.125, False)
    for name, args in (
        ("bnd-refuse-s512", (2, 512, 4, 64, 64)),
        ("bnd-refuse-s2560", (2, 2560, 4, 64, 64)),
        ("bnd-refuse-k32", (1, 1024, 4, 32, 32)),
    ):
        try:
            build(*args)
        except ValueError as exc:
            print(f"  OK {name}: ValueError: {str(exc)[:110]}", flush=True)
        else:
            raise AssertionError(f"{name}: the build was accepted")
    print("[PRECISION_PASS] boundary", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0", choices=["L0", "L1", "L2", "boundary", "all"])
    parser.add_argument("--bench", action="store_true",
                        help="print the advisory wall clock of every L1 workload")
    args = parser.parse_args()
    checks = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    for run in checks.values() if args.level == "all" else [checks[args.level]]:
        run()
    if args.bench:
        run_L2()
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
