# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Starting state of every delta-rule prefill partition (Ascend 950PR).

The migrated function ``_partition_scan_kernel`` of ``DeltaNetFwdOp`` (GPU source
``src/tileops/kernels/linear_attention/deltanet/partition_scan.py``), the sixth of that
op's eleven functions and the smallest.  For every sequence ``s`` it walks the chain over
the sequence's partitions

    S_0 = initial_state[s]   (or 0)      S_{p+1} = M_p S_p + H_p
    start_state[p] = S_p                 p in [first(s), first(s) + steps)

where ``M_p`` / ``H_p`` are the transition and the zero-state end state of partition ``p``
(as ``_build_prepare_h_kernel`` produces them), and
``first_partition = [first(s_0), ..., first(s_{N-1}), P]``.  ``steps = first_partition[s+1]
- first_partition[s] - 1``, so a one-partition sequence (``steps == 0``) only stores its
chain head.  ``initial_state`` is indexed by *sequence*, never by partition, and is not
read at all when the caller has none (the scaffold passes ``torch.empty`` there).

NPU algorithm (DESIGN.md sec 3.3): one block per ``(sequence, head, column tile)`` with
``BD = 64`` state columns resident in fp32 UB (``st``) plus an fp32 snapshot (``sold``), so
no state rounding enters the chain; the contraction runs in a ``T.SimtVF`` frame with the
contraction index ``k`` in the outer loop and ``RD = 16`` output rows resident in per-lane
registers.  ``M`` is read full width (``mx``) and ``H`` only on this block's column tile
(``hx``); both land in buffers of their own dtype because ``T.copy`` does not convert.  The
store rounds once per element: an fp32 state goes straight out of ``st``, a 16-bit state
dtype goes through ``stx`` (DESIGN.md sec 0.5 O4/O8/O9).

``block_dv`` is reinterpreted as a *lower bound* on the state columns one block carries:
``BD = min(dim, max(block_dv, 64))``.  The source's 16 would make a 16-bit UB row 32 B wide
and hit TRAP-950-ub-row-stride-align at run time (DESIGN.md sec 0.5 O2, sec 9.1 #5); the
result is independent of ``BD`` because the column split is elementwise exact.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    /home/l00970450/env/tileops-l1/bin/python3 _partition_scan_kernel.py --level L0
"""

import argparse
import functools
import math
import os
import re
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# The chunk length the producer's block solve works in (the source's fixed C = 64).
CHUNK = 64
# A 16-bit UB row must hold at least 32 elements (TRAP-950-ub-row-stride-align), so one
# block carries at least this many state columns however small the source's block_dv is.
BD_FLOOR = 64
# Output rows of the state contraction resident in per-lane registers (8 fp32 lanes at
# BD = 64): CONST-950-simd-mac-rate-by-rows's ROWS >= 4 region.
RD = 16
THREADS = 128
# Vector cores observed on Ascend950PR_9579 (torch.npu.get_device_properties).
VECTOR_CORES = 56
# The partition width the host's _local_chunks floors at.
MIN_LOCAL_CHUNKS = 4
# fla.modules.l2norm's epsilon, the same value the harness reference uses.
L2NORM_EPS = 1e-6
# Measured usable UB on this part (DESIGN.md sec 4.5): the configured 253952 B is not
# reachable - 221312 B was refused and 221184 B accepted by the sibling functions.
UB_LIMIT = 221184

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
# The op's prefill tolerances, read from examples/TileOPs/tests/ops/test_deltanet_fwd.py
# (_tolerances: float16 1e-3/1e-3, everything else 1.6e-2/1.6e-2); an fp32 start_state is
# judged on its own scale instead (DESIGN.md sec 8.2).
_TOL = {torch.bfloat16: (1.6e-2, 1.6e-2), torch.float16: (1e-3, 1e-3)}
_FP32_TOL = (1e-5, 1e-5)


# ---------------------------------------------------------------------------
# Golden: fp64 reference of the mathematical contract (DESIGN.md sec 8.1)
# ---------------------------------------------------------------------------


def golden_partition_scan(
    initial_state, partition_h, partition_m, first_partition, has_initial_state
):
    """FP64 reference of the contract, independent of the NPU structure.

    initial_state: (N, H, D, D) or None; partition_h / partition_m: (P, H, D, D);
    first_partition: (N + 1,) int32 = [first(s_0), ..., first(s_{N-1}), P].  Returns
    start_state (P, H, D, D) in initial_state.dtype (float32 without one), with NaN left
    where the contract writes nothing - it writes every partition, so a NaN in the result
    means the kernel missed one.

    The chain is the full ``[D, D] @ [D, D]`` product with no column tiling, no row block
    and no snapshot buffer: those are the kernel's structure (DESIGN.md sec 1.6.1 O1/O2)
    and the reference must not share them.  ``partition_h``/``partition_m`` are upcast
    from the dtype the caller hands the kernel, so the reference sees exactly the same
    matrices.
    """
    partitions, heads, dim = (int(x) for x in partition_h.shape[:3])
    sequences = int(first_partition.numel()) - 1
    state_dtype = initial_state.dtype if has_initial_state else torch.float32
    out = torch.full((partitions, heads, dim, dim), float("nan"), dtype=state_dtype)
    h64 = partition_h.detach().cpu().double()
    m64 = partition_m.detach().cpu().double()
    cu = [int(v) for v in first_partition.detach().cpu().tolist()]
    for s in range(sequences):
        first, nxt = cu[s], cu[s + 1]
        steps = nxt - first - 1
        state = (
            initial_state[s].detach().cpu().double()
            if has_initial_state
            else torch.zeros(heads, dim, dim, dtype=torch.float64)
        )
        out[first] = state.to(state_dtype)          # the chain head is always written
        for p in range(max(steps, 0)):
            state = m64[first + p] @ state + h64[first + p]
            out[first + p + 1] = state.to(state_dtype)
    return out


golden_partition_scan_fp64 = golden_partition_scan


# ---------------------------------------------------------------------------
# Host helpers: the production partition table and the H/M generator
# ---------------------------------------------------------------------------


def _local_chunks(num_chunks, heads, core_count=VECTOR_CORES):
    """Chunks per partition, as ``DeltaNetFwdKernel._local_chunks`` computes them.

    The GPU divided by its SM count; on ascend the vector-core count plays that role.
    """
    local = 2 ** round(math.log2(math.sqrt(heads * num_chunks / core_count) * 3))
    if heads >= 64 and num_chunks >= 512:
        local = max(local, 256)
    return max(local, MIN_LOCAL_CHUNKS)


def _production_table(seq_lens, heads, core_count=VECTOR_CORES):
    """``(token_start, chunks)`` per partition and ``first_partition``, as the op builds them.

    Every sequence is cut into ``local_chunks * 64`` token pieces; the last partition of a
    sequence replays no chunk, so its ``H``/``M`` are never read by the scan (the state it
    starts from is the chain's own output).  ``first_partition`` is the host's
    ``raw_to_cp``: one entry per sequence plus the partition count.
    """
    total = sum(seq_lens)
    width = _local_chunks(-(-total // CHUNK), heads, core_count) * CHUNK
    windows = []
    first = [0]
    seq_start = 0
    for length in seq_lens:
        starts = list(range(seq_start, seq_start + length, width))
        for idx, begin in enumerate(starts):
            end = min(begin + width, seq_start + length)
            windows.append((begin, 0 if idx == len(starts) - 1 else (end - begin) // CHUNK))
        first.append(len(windows))
        seq_start += length
    return windows, first


def _partition_hm(keys, values, beta, windows, heads, buffer_dtype, m_identity=False):
    """``M`` and ``H`` per partition, from the delta rule's token recurrence.

    The producer (``_build_prepare_h_kernel``, i.e. ``fused_gdr_h`` with a zero gate) walks
    each partition's 64-token chunks once from a zero state (``H``) and once from the
    identity (``M``), so that any starting state ``S`` ends at ``M S + H``.  The token
    recursion below is that pair's mathematical definition:

        v_new = beta_t (v_t - k_t^T S)      S <- S + k_t v_new^T
        m_new = beta_t (k_t^T M)            M <- M - k_t m_new^T

    It is generated in fp64 and rounded once to ``buffer_dtype`` - the only precision the
    scan kernel ever receives.  ``m_identity`` degenerates the transition to ``I`` so the
    chain becomes a prefix sum with an analytically known result (L0-f).
    """
    total = int(keys.shape[1])
    dim = int(keys.shape[-1])
    partitions = len(windows)
    k64 = keys.detach().cpu().double()
    v64 = values.detach().cpu().double()
    b64 = beta.detach().cpu().double()
    eye = torch.eye(dim, dtype=torch.float64)
    hs = torch.zeros(partitions, heads, dim, dim, dtype=torch.float64)
    ms = torch.zeros(partitions, heads, dim, dim, dtype=torch.float64)
    for p, (begin, chunks) in enumerate(windows):
        state = torch.zeros(heads, dim, dim, dtype=torch.float64)
        trans = eye.expand(heads, dim, dim).clone()
        for c in range(chunks):
            lo = begin + c * CHUNK
            if lo + CHUNK > total:
                raise ValueError(f"partition {p} walks past the token axis ({lo}+{CHUNK}>{total})")
            key = k64[0, lo : lo + CHUNK]
            val = v64[0, lo : lo + CHUNK]
            step = b64[0, lo : lo + CHUNK]
            for t in range(CHUNK):
                kv = torch.bmm(key[t].unsqueeze(1), state).squeeze(1)
                vn = step[t].unsqueeze(-1) * (val[t] - kv)
                state = state + key[t].unsqueeze(-1) * vn.unsqueeze(-2)
                km = torch.bmm(key[t].unsqueeze(1), trans).squeeze(1)
                mn = step[t].unsqueeze(-1) * km
                trans = trans - key[t].unsqueeze(-1) * mn.unsqueeze(-2)
        hs[p] = state
        ms[p] = eye if m_identity else trans
    return hs.to(buffer_dtype), ms.to(buffer_dtype)


def make_inputs(
    heads,
    dim,
    windows,
    first,
    state_dtype=torch.float32,
    buffer_dtype=torch.bfloat16,
    *,
    has_initial_state=True,
    seed=0,
    l2norm=False,
    m_identity=False,
    state_value=None,
    unread_fill=None,
):
    """One call's host inputs, at the harness magnitudes (randn * 0.1, rand * 0.5).

    ``k``/``v``/``beta`` feed the producer's recurrence that yields ``partition_h`` /
    ``partition_m``; the scan itself only ever sees the latter two.  ``unread_fill``
    overwrites the ``H``/``M`` of every sequence's *last* partition - the ones the contract
    never reads - so a stray read shows up as a NaN in the result.  ``initial_state`` is
    NaN-filled when ``has_initial_state`` is False, for the same reason: the scaffold hands
    ``torch.empty`` and the kernel must not read it.
    """
    torch.manual_seed(seed)
    partitions = len(windows)
    sequences = len(first) - 1
    endings = [begin + chunks * CHUNK for begin, chunks in windows]
    total = max([int(x) for x in endings] + [1])
    for s in range(sequences):
        if not first[s] <= first[s + 1] <= partitions:
            raise ValueError(f"first_partition {first} is not a partition map")

    shape = (1, total, heads, dim)
    keys = (torch.randn(shape, dtype=torch.float32) * 0.1).to(buffer_dtype)
    values = (torch.randn(shape, dtype=torch.float32) * 0.1).to(buffer_dtype)
    beta = (torch.rand(shape[:3], dtype=torch.float32) * 0.5).to(buffer_dtype)
    if l2norm:
        k32 = keys.float()
        k_rnorm = (
            1.0 / torch.sqrt((k32 * k32).sum(-1, keepdim=True) + L2NORM_EPS)
        ).squeeze(-1)
        keys = (keys.double() * k_rnorm.double().unsqueeze(-1)).to(buffer_dtype)
    h, m = _partition_hm(keys, values, beta, windows, heads, buffer_dtype, m_identity)

    if unread_fill is not None:
        for s in range(sequences):
            last = first[s + 1] - 1
            if last >= first[s]:
                h[last] = unread_fill
                m[last] = unread_fill

    if not has_initial_state:
        initial = torch.full((sequences, heads, dim, dim), float("nan"), dtype=state_dtype)
    elif state_value is None:
        initial = (torch.randn((sequences, heads, dim, dim), dtype=torch.float32) * 0.01).to(
            state_dtype
        )
    else:
        initial = torch.full(
            (sequences, heads, dim, dim), float(state_value), dtype=state_dtype
        )

    return {
        "partition_h": h.contiguous(),
        "partition_m": m.contiguous(),
        "initial_state": initial.contiguous(),
        "first_partition": torch.tensor(first, dtype=torch.int32).contiguous(),
        "partitions": partitions,
        "sequences": sequences,
        "state_dtype": state_dtype,
        "buffer_dtype": buffer_dtype,
        "has_initial_state": has_initial_state,
        "windows": windows,
        "first": first,
        "l2norm": l2norm,
        "tokens": total,
    }


# ---------------------------------------------------------------------------
# Kernel (DESIGN.md sec 3.3)
# ---------------------------------------------------------------------------


def _dtype_name(value):
    """Normalise torch.dtype / 'torch.x' / 'x' to a TileLang dtype string.

    The scaffold passes ``str(dtype).removeprefix("torch.")`` while a direct caller may
    pass ``torch.dtype`` (lesson of ``_build_prepare_h_kernel``).
    """
    name = str(value).rsplit(".", 1)[-1]
    if name not in _TORCH_TO_TL.values():
        raise ValueError(f"partition_scan: unsupported dtype {value!r}")
    return name


@functools.lru_cache(maxsize=32)
def _partition_scan_kernel(
    heads, dim, block_dv, num_stages, has_initial_state, state_dtype, buffer_dtype
):
    """Build the partition-scan program for one (shape, dtype, flag) combination.

    The seven parameters (names, order, none with a default) and the five-tensor call

        kernel(initial_state, partition_h, partition_m, first_partition, start_state)

    are the scaffold's ``partition_scan`` contract, with ``start_state`` allocated by the
    caller (``out_idx=[]``: the source has no ``out_idx`` either).  ``num_stages`` is a
    build identity only - a block moves 48 KiB per transition against 1.05 MMAC (21
    MAC/byte) and production runs at most three transitions, so prefetch overlap cannot
    reach a steady state (DESIGN.md sec 0.5 O6/O12).  ``block_dv`` is a *lower bound* on
    the state columns one block carries (DESIGN.md sec 0.5 O2).
    """
    state_dtype = _dtype_name(state_dtype)
    buffer_dtype = _dtype_name(buffer_dtype)

    # ---- build guards (DESIGN.md sec 3.5.1 / 9.2: refuse, never silently differ) ----
    if dim not in (64, 128):
        raise ValueError(f"partition_scan requires dim in (64, 128), got {dim}")
    if heads < 1:
        raise ValueError(f"heads must be positive, got {heads}")
    if block_dv < 1:
        raise ValueError(f"block_dv must be positive, got {block_dv}")
    BD = min(dim, max(int(block_dv), BD_FLOOR))
    if dim % BD:
        raise ValueError(f"BD={BD} must divide dim={dim}")
    # A Python-level unroll of 0 silently emits an empty kernel
    # (TRAP-950-python-unroll-zero-emits-empty-kernel).
    assert dim % RD == 0 and RD >= 1
    assert dim // BD >= 1 and dim // RD >= 1

    column_tiles = dim // BD
    staging_state = state_dtype != "float32"   # a 16-bit store needs a same-dtype stage

    num_partitions = T.dynamic("num_partitions")
    num_sequences = T.dynamic("num_sequences")
    d = dim

    @T.prim_func
    def partition_scan_kernel(
        initial_state: T.Tensor([num_sequences, heads, d, d], state_dtype),
        partition_h: T.Tensor([num_partitions, heads, d, d], buffer_dtype),
        partition_m: T.Tensor([num_partitions, heads, d, d], buffer_dtype),
        first_partition: T.Tensor([num_sequences + 1], "int32"),
        start_state: T.Tensor([num_partitions, heads, d, d], state_dtype),
    ):
        with T.Kernel(num_sequences * heads * column_tiles) as bx:
            col = (bx % column_tiles) * BD
            bh = (bx // column_tiles) % heads
            bs = bx // (column_tiles * heads)

            # The chain's state (fp32, resident across transitions) and its snapshot.  The
            # snapshot is needed because a row block's new value reads all of the old one
            # (DESIGN.md sec 1.6.1: in-place is wrong for every row order).
            st = T.alloc_shared((d, BD), "float32")
            sold = T.alloc_shared((d, BD), "float32")
            # Input staging: T.copy does not convert dtypes, so M and H land in buffers of
            # their own dtype and the frame casts (DESIGN.md sec 3.5.1).
            mx = T.alloc_shared((d, d), buffer_dtype)
            hx = T.alloc_shared((d, BD), buffer_dtype)
            stx = T.alloc_shared((d, BD), state_dtype) if staging_state else None

            # Block metadata as scalars: they are only read by T.copy bases and by the
            # chain loop's trip count, never inside a VF frame
            # (CONST-950-simt-scalar-guard-forms note 1).
            first = T.alloc_local((1,), "int32")
            steps = T.alloc_local((1,), "int32")
            first[0] = first_partition[bs]
            steps[0] = T.max(first_partition[bs + 1] - first[0] - 1, 0)

            # ---- chain head: once per block, always, and it never reads a placeholder ----
            if has_initial_state:
                if staging_state:
                    T.copy(initial_state[bs, bh, 0:d, col : col + BD], stx)
                    with T.SimtVF(threads=THREADS):
                        for i, jj in T.Parallel(d, BD):
                            st[i, jj] = T.cast(stx[i, jj], "float32")
                else:
                    T.copy(initial_state[bs, bh, 0:d, col : col + BD], st)
            else:
                with T.SimtVF(threads=THREADS):
                    for i, jj in T.Parallel(d, BD):
                        st[i, jj] = T.float32(0)
            if staging_state:
                with T.SimtVF(threads=THREADS):
                    for i, jj in T.Parallel(d, BD):
                        stx[i, jj] = T.cast(st[i, jj], state_dtype)
                T.copy(stx, start_state[first[0], bh, 0:d, col : col + BD])
            else:
                T.copy(st, start_state[first[0], bh, 0:d, col : col + BD])

            # ---- the chain: S <- H + M S, one store per transition ----
            for p in T.serial(steps[0]):                 # runtime trip count (tensor value)
                T.copy(partition_m[first[0] + p, bh, 0:d, 0:d], mx)
                T.copy(partition_h[first[0] + p, bh, 0:d, col : col + BD], hx)
                with T.SimtVF(threads=THREADS):
                    acc = T.alloc_fragment((RD, BD), "float32")
                    # The snapshot is the frame's first statement: every row block below
                    # overwrites the state it reads.
                    for i, jj in T.Parallel(d, BD):
                        sold[i, jj] = st[i, jj]
                    for d0 in T.serial(d // RD):
                        for r, jj in T.Parallel(RD, BD):
                            acc[r, jj] = T.cast(hx[d0 * RD + r, jj], "float32")
                        for k in T.serial(d):                # contraction outermost
                            for r, jj in T.Parallel(RD, BD):
                                acc[r, jj] = acc[r, jj] + T.cast(
                                    mx[d0 * RD + r, k], "float32"
                                ) * sold[k, jj]
                        for r, jj in T.Parallel(RD, BD):
                            st[d0 * RD + r, jj] = acc[r, jj]
                if staging_state:
                    with T.SimtVF(threads=THREADS):
                        for i, jj in T.Parallel(d, BD):
                            stx[i, jj] = T.cast(st[i, jj], state_dtype)
                    T.copy(stx, start_state[first[0] + p + 1, bh, 0:d, col : col + BD])
                else:
                    T.copy(st, start_state[first[0] + p + 1, bh, 0:d, col : col + BD])

    return tilelang.compile(partition_scan_kernel, target="ascend", out_idx=[])


# ---------------------------------------------------------------------------
# Launch, comparison and the per-case driver
# ---------------------------------------------------------------------------


def _launch(heads, dim, block_dv, num_stages, inputs, typed=False):
    """Build the program, move the inputs, and pre-fill the caller-owned output.

    ``start_state`` starts as NaN so a partition the kernel forgets to store shows up as a
    hole instead of as a plausible zero (production hands ``torch.empty``).
    """
    dev = "npu"
    state_dtype = inputs["state_dtype"]
    buffer_dtype = inputs["buffer_dtype"]
    if typed:
        kernel = _partition_scan_kernel(
            heads, dim, block_dv, num_stages, inputs["has_initial_state"],
            state_dtype, buffer_dtype,
        )
    else:
        kernel = _partition_scan_kernel(
            heads, dim, block_dv, num_stages, inputs["has_initial_state"],
            _TORCH_TO_TL[state_dtype], _TORCH_TO_TL[buffer_dtype],
        )
    out = torch.full(
        (inputs["partitions"], heads, dim, dim), float("nan"), dtype=state_dtype, device=dev
    )
    args = (
        inputs["initial_state"].to(dev).contiguous(),
        inputs["partition_h"].to(dev).contiguous(),
        inputs["partition_m"].to(dev).contiguous(),
        inputs["first_partition"].to(dev).contiguous(),
        out,
    )
    return kernel, args, out


def _call(heads, dim, block_dv, num_stages, inputs, typed=False):
    kernel, args, out = _launch(heads, dim, block_dv, num_stages, inputs, typed=typed)
    kernel(*args)
    torch.npu.synchronize()
    return out


def _check(name, got, want, dtype):
    """Compare against the fp64 golden, NaN marking slots the contract never writes.

    The bound is ``atol + rtol * |ref|`` from the op's prefill verification, widened to one
    rounding unit of the store dtype where that is larger: the literal bound is *tighter*
    than one bfloat16 step for |x| < 0.95, so an element whose fp32 value sits on a
    rounding boundary can differ by exactly one store step.  Both counts are printed so a
    boundary straddle is not read as an accuracy loss.  An fp32 output takes 1e-5/1e-5 and
    no store-step envelope (DESIGN.md sec 8.2).
    """
    two_byte = dtype.is_floating_point and dtype.itemsize == 2
    atol, rtol = _TOL[dtype] if two_byte else _FP32_TOL
    got32 = got.float()
    want32 = want.float()
    ref_written = ~torch.isnan(want32)
    got_written = ~torch.isnan(got32)
    missing = int((ref_written & ~got_written).sum())
    extra = int((~ref_written & got_written).sum())
    if missing or extra:
        raise AssertionError(
            f"{name}: {missing} slots the contract writes were left untouched and {extra} "
            "slots it does not write were written"
        )
    if not bool(ref_written.any()):
        return 0.0, 0.0, 0
    got_w = got32[ref_written]
    want_w = want32[ref_written]
    diff = (got_w - want_w).abs()
    literal = atol + rtol * want_w.abs()
    if two_byte:
        step = want_w.abs().clamp_min(torch.finfo(dtype).tiny) * torch.finfo(dtype).eps
        bound = torch.maximum(literal, step)
        max_step = float((diff / step).max().item())
    else:
        bound = literal
        max_step = 0.0
    strict = int((diff > literal).sum())
    bad = int((diff > bound).sum())
    if bad:
        index = int(diff.argmax())
        raise AssertionError(
            f"{name}: {bad}/{diff.numel()} elements exceed {atol}/{rtol} "
            f"(max_abs_diff={diff.max().item():.6e} at flat index {index}, "
            f"ref={want_w[index].item():.6e})"
        )
    return diff.max().item(), max_step, strict


def _analytic_prefix(initial_state, partition_h, first_partition, has_initial_state):
    """The chain with ``M = I``, i.e. ``S_{p+1} = S_p + H_p``: a prefix sum.

    No matrix product is involved, so agreeing with the kernel proves the recurrence (the
    ``M`` operand, the snapshot and the store index) rather than re-deriving it.
    """
    partitions, heads, dim = (int(x) for x in partition_h.shape[:3])
    sequences = int(first_partition.numel()) - 1
    state_dtype = initial_state.dtype if has_initial_state else torch.float32
    out = torch.full((partitions, heads, dim, dim), float("nan"), dtype=state_dtype)
    h64 = partition_h.detach().cpu().double()
    cu = [int(v) for v in first_partition.detach().cpu().tolist()]
    for s in range(sequences):
        first, nxt = cu[s], cu[s + 1]
        state = (
            initial_state[s].detach().cpu().double()
            if has_initial_state
            else torch.zeros(heads, dim, dim, dtype=torch.float64)
        )
        out[first] = state.to(state_dtype)
        for p in range(max(nxt - first - 1, 0)):
            state = state + h64[first + p]
            out[first + p + 1] = state.to(state_dtype)
    return out


def _steps_of(first):
    return [first[s + 1] - first[s] - 1 for s in range(len(first) - 1)]


def run_case(
    name,
    seq_lens,
    heads,
    dim,
    state_dtype=torch.float32,
    buffer_dtype=torch.bfloat16,
    *,
    has_initial_state=True,
    parts=None,
    block_dv=16,
    num_stages=2,
    seed=0,
    l2norm=False,
    m_identity=False,
    state_value=None,
    check_unread=False,
    analytic=False,
    expected=None,
):
    """One call: inputs -> kernel -> fp64 golden -> tolerance check on start_state."""
    windows, first = parts if parts is not None else _production_table(seq_lens, heads)
    inputs = make_inputs(
        heads,
        dim,
        windows,
        first,
        state_dtype,
        buffer_dtype,
        has_initial_state=has_initial_state,
        seed=seed,
        l2norm=l2norm,
        m_identity=m_identity,
        state_value=state_value,
        unread_fill=float("nan") if check_unread else None,
    )
    got = _call(heads, dim, block_dv, num_stages, inputs)
    ref = golden_partition_scan(
        inputs["initial_state"],
        inputs["partition_h"],
        inputs["partition_m"],
        inputs["first_partition"],
        has_initial_state,
    )
    max_abs, max_step, strict = _check(name, got.cpu(), ref, state_dtype)
    extra = ""
    if analytic:
        ref_sum = _analytic_prefix(
            inputs["initial_state"],
            inputs["partition_h"],
            inputs["first_partition"],
            has_initial_state,
        )
        sum_abs, _sum_step, sum_strict = _check(f"{name}.analytic", got.cpu(), ref_sum, state_dtype)
        extra += f" | M=I prefix-sum max_abs={sum_abs:.3e} literal_viol={sum_strict}"
        max_abs = max(max_abs, sum_abs)
    bd = min(dim, max(int(block_dv), BD_FLOOR))
    blocks = inputs["sequences"] * heads * (dim // bd)
    working = sum(1 for s in _steps_of(first) if s > 0) * heads * (dim // bd)
    if expected is not None:
        parts_, steps_ = expected
        matches = inputs["partitions"] == parts_ and _steps_of(first) == steps_
        extra += (
            f" | P={inputs['partitions']} steps={_steps_of(first)} "
            f"({'matches' if matches else 'DIFFERS from'} design {parts_}/{steps_})"
        )
    print(
        f"  OK {name}: N={inputs['sequences']} H={heads} D={dim} "
        f"{str(state_dtype)[6:]}/{str(buffer_dtype)[6:]} init={has_initial_state} "
        f"bdv={block_dv}->BD={bd} stages={num_stages} tokens={inputs['tokens']} "
        f"blocks={blocks} working={working}{extra} | start_state "
        f"max_abs={max_abs:.3e} max_store_step={max_step:.2f} literal_viol={strict}",
        flush=True,
    )
    return got.cpu(), inputs


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def run_L0():
    """DESIGN.md sec 8.3: the ten threshold cases plus the width and dtype derivations."""
    print("L0: partition-scan threshold cases (DESIGN.md sec 8.3)", flush=True)
    # L0-a: minimal shape, zero start, a three-transition chain: the state has to carry.
    run_case(
        "L0-a", (), 1, 64, has_initial_state=False, seed=1,
        parts=([(0, 1), (64, 1), (128, 1), (192, 0)], [0, 4]),
    )
    # L0-b: a one-partition sequence (steps = 0, chain head only) beside a one-transition
    # sequence: two chains of different length, isolated by first_partition.
    run_case(
        "L0-b", (), 1, 64, seed=2,
        parts=([(0, 0), (0, 1), (64, 0)], [0, 1, 3]),
    )
    # L0-c: D = 128 with both column tiles and two heads; initial_state is per sequence.
    run_case(
        "L0-c", (), 2, 128, seed=3,
        parts=([(0, 1), (64, 1), (128, 1), (192, 1), (256, 0)], [0, 5]),
    )
    # L0-d: a 16-bit state dtype: both the initial-state load and every store go through
    # the same-dtype stage with an in-frame cast.
    run_case(
        "L0-d", (), 1, 64, torch.float16, torch.bfloat16, seed=4,
        parts=([(0, 1), (64, 1), (128, 0)], [0, 3]),
    )
    # L0-e: three sequences, two of them one-partition (steps = 0), one with a transition.
    run_case(
        "L0-e", (), 1, 64, has_initial_state=False, seed=5,
        parts=([(0, 0), (0, 0), (0, 1), (64, 0)], [0, 1, 2, 4]),
    )
    # L0-f: M = I, so the chain is a prefix sum with an analytically known result; checked
    # against both the fp64 golden and the closed form.
    run_case(
        "L0-f", (), 1, 64, seed=6, m_identity=True, analytic=True,
        parts=([(0, 1), (64, 0)], [0, 2]),
    )
    # L0-g: the scaffold's own call form (block_dv=16, dtype strings) and the BD
    # derivation.  BD = min(dim, max(block_dv, 64)) makes 16/32/64 one build (two column
    # tiles) and 128 the single-tile build; the column split is elementwise exact, so all
    # four must agree bitwise.
    parts = ([(0, 1), (64, 1), (128, 0)], [0, 3])
    inputs = make_inputs(2, 128, *parts, torch.float32, torch.bfloat16, seed=7)
    ref = golden_partition_scan(
        inputs["initial_state"], inputs["partition_h"], inputs["partition_m"],
        inputs["first_partition"], True,
    )
    baseline = None
    for bdv in (16, 32, 64, 128):
        got = _call(2, 128, bdv, 2, inputs, typed=bdv != 16)
        max_abs, max_step, strict = _check(f"L0-g/bdv{bdv}", got.cpu(), ref, torch.float32)
        if baseline is None:
            baseline = got
        elif not torch.equal(got, baseline):
            raise AssertionError(f"block_dv={bdv} builds other numbers than block_dv=16")
        print(
            f"  OK L0-g/bdv{bdv}: scaffold form={'str' if bdv == 16 else 'torch'} "
            f"BD={min(128, max(bdv, BD_FLOOR))} NC={128 // min(128, max(bdv, BD_FLOOR))} "
            f"max_abs={max_abs:.3e} literal_viol={strict}",
            flush=True,
        )
    print("  OK L0-g: block_dv 16/32/64/128 agree bitwise", flush=True)
    # L0-h: num_stages is a build identity only (DESIGN.md sec 9.1 #11).
    got2, inputs2 = run_case(
        "L0-h/stages2", (), 1, 64, has_initial_state=False, seed=8, num_stages=2,
        parts=([(0, 1), (64, 1), (128, 1), (192, 0)], [0, 4]),
    )
    got3, _ = run_case(
        "L0-h/stages3", (), 1, 64, has_initial_state=False, seed=8, num_stages=3,
        parts=([(0, 1), (64, 1), (128, 1), (192, 0)], [0, 4]),
    )
    if not torch.equal(got2.float(), got3.float()):
        raise AssertionError("num_stages changed the numbers")
    print("  OK L0-h: num_stages 2 and 3 build the same numbers", flush=True)
    # L0-i: steps = 0 with a starting state: start_state[0] is the starting state itself.
    got_i, inputs_i = run_case(
        "L0-i", (), 1, 64, seed=9, parts=([(0, 0)], [0, 1]),
    )
    if not torch.equal(got_i, inputs_i["initial_state"]):
        raise AssertionError("steps = 0 did not store the initial state as the chain head")
    print("  OK L0-i: steps=0 stores the starting state bitwise", flush=True)
    # L0-j: determinism / empty-body probe - six runs of one input must be identical.
    kernel, args, out = _launch(1, 64, 16, 2, inputs2)
    runs = []
    for _ in range(6):
        out.fill_(float("nan"))
        kernel(*args)
        torch.npu.synchronize()
        runs.append(out.clone())
    for idx, run in enumerate(runs[1:], start=2):
        if not torch.equal(run, runs[0]):
            raise AssertionError(f"run {idx} differs from run 1")
    print(f"  OK L0-j: 6 runs identical ({int((~torch.isnan(runs[0])).sum())} slots)", flush=True)
    # L0-k: an fp32 buffer dtype (the contract allows it): mx/hx are then twice as wide.
    run_case(
        "L0-k", (), 2, 128, torch.float32, torch.float32, seed=10,
        parts=([(0, 1), (64, 1), (128, 1), (192, 0)], [0, 4]),
    )
    # L0-l: a 16-bit buffer with a bf16 state (a different rounding than L0-d).
    run_case(
        "L0-l", (), 2, 64, torch.bfloat16, torch.float16, seed=11,
        parts=([(0, 1), (64, 1), (128, 0)], [0, 3]),
    )
    # L0-m: a six-transition chain over seven partitions (a partition count that is no
    # multiple of 64 and no multiple of any tile) with one head.
    run_case(
        "L0-m", (), 1, 64, seed=12,
        parts=([(i * 64, 1) for i in range(6)] + [(6 * 64, 0)], [0, 7]),
    )


# The manifest's partition workloads (linear_attention.yaml) that reach this kernel: the
# three D = 128 rows, with the partition count and per-sequence steps the host's own
# arithmetic gives (DESIGN.md sec 5.5).
L1_WORKLOADS = [
    ("prefill-4k", (4096,), 16, False, False, (4, [3])),
    ("varlen-ragged", (1, 63, 1000, 3032), 16, True, True, (6, [0, 0, 0, 2])),
    ("prefill-l2norm-4k", (4096,), 16, False, True, (4, [3])),
]


def run_L1():
    """Every manifest workload this kernel serves, at its real shape (D = 128)."""
    print("L1: manifest D=128 partition workloads", flush=True)
    for case, seq_lens, heads, init, l2norm, expected in L1_WORKLOADS:
        run_case(
            case, list(seq_lens), heads, 128, has_initial_state=init, seed=100 + len(seq_lens),
            l2norm=l2norm, expected=expected,
        )


def _artifact_ub_bytes(kernel):
    """The UB size this build hands the runtime, read from the generated host source.

    ``JITKernel.resource_usage`` is empty on this backend, so the footprint a design
    budgets (DESIGN.md sec 4.5) is only observable here
    (CONST-950-ub-footprint-from-artifact).
    """
    path = os.path.join(kernel._tilelang_cache_path, "host_kernel.c")
    with open(path) as handle:
        text = handle.read()
    sizes = [int(x) for x in re.findall(r"\(int64_t\)(\d+)", text) if int(x) >= 1024]
    if not sizes:
        raise AssertionError(f"no UB size literal found in {path}")
    return max(sizes), path


def _bench(kernel, args, iters=10, warmup=3):
    """Host wall clock, launch included, two passes, single (best) value.

    msprof is not obtainable on this part (CG-950-msopprof-device-unsupported), so this is
    the only number available here; the Stage 4 measurement owns the real one.
    """
    for _ in range(warmup):
        kernel(*args)
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(2):
        begin = time.perf_counter()
        for _ in range(iters):
            kernel(*args)
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - begin) / iters)
    return best


def run_L2():
    """Wall clock of the served workloads and each build's UB footprint."""
    print("L2: wall clock (us, launch included) and the artifact's UB", flush=True)
    for case, seq_lens, heads, init, l2norm, _expected in L1_WORKLOADS:
        windows, first = _production_table(seq_lens, heads)
        inputs = make_inputs(
            heads, 128, windows, first, torch.float32, torch.bfloat16,
            has_initial_state=init, seed=7, l2norm=l2norm,
        )
        kernel, args, _out = _launch(heads, 128, 16, 2, inputs)
        used, path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(
                f"{case}: the artifact asks for {used} B of UB, over the measured {UB_LIMIT} B"
            )
        us = _bench(kernel, args) * 1e6
        steps = _steps_of(first)
        mac = sum(steps) * heads * 128 ** 3
        blocks = inputs["sequences"] * heads * 2
        working = sum(1 for s in steps if s > 0) * heads * 2
        print(
            f"  {case}: blocks={blocks} working={working} steps={steps} "
            f"{mac / 1e9:.2f} GMAC wall={us:.0f} us ({mac / 1e9 / us * 1e3:.3f} T MAC/s) "
            f"ub={used} B of {UB_LIMIT} ({100.0 * used / UB_LIMIT:.1f}%) "
            f"[{os.path.dirname(path)}]",
            flush=True,
        )


def run_boundary():
    """Degenerate inputs, unread slots, the build refusals and every build's UB."""
    print("boundary: unread slots, degenerate values, refusals", flush=True)
    # The last partition of a sequence is never read: filling its H/M with NaN must leave
    # the result bitwise unchanged (it is the region a steps off-by-one would consume).
    clean, _ = run_case(
        "bnd-last-partition", (), 1, 64, seed=21, num_stages=2,
        parts=([(0, 1), (64, 1), (128, 0)], [0, 3]),
    )
    holey, _ = run_case(
        "bnd-last-partition-nan", (), 1, 64, seed=21, check_unread=True,
        parts=([(0, 1), (64, 1), (128, 0)], [0, 3]),
    )
    if not torch.equal(clean, holey):
        raise AssertionError("the scan read the last partition's H/M, which it must not")
    print("  OK bnd-last-partition: the last partition's H/M are never read", flush=True)
    # A 16-bit state with steps = 0: the chain head alone, through the cast and the stage.
    got, inputs = run_case(
        "bnd-fp16-head", (), 1, 64, torch.float16, torch.bfloat16, seed=22,
        parts=([(0, 0)], [0, 1]),
    )
    if not torch.equal(got, inputs["initial_state"]):
        raise AssertionError("a 16-bit steps = 0 head is not the starting state")
    print("  OK bnd-fp16-head: 16-bit chain head is bitwise the starting state", flush=True)
    # A zero starting state must reproduce the no-initial-state build bitwise.
    zero, _ = run_case(
        "bnd-zero-init", (), 1, 64, seed=23, state_value=0.0,
        parts=([(0, 1), (64, 1), (128, 1), (192, 0)], [0, 4]),
    )
    noinit, _ = run_case(
        "bnd-no-init", (), 1, 64, has_initial_state=False, seed=23,
        parts=([(0, 1), (64, 1), (128, 1), (192, 0)], [0, 4]),
    )
    if not torch.equal(zero, noinit):
        raise AssertionError("a zero starting state differs from the zero-state build")
    print("  OK bnd-zero-init: initial_state = 0 matches the zero-state build", flush=True)

    # Builds outside the contract must refuse rather than compute something else.
    good = {
        "heads": 2, "dim": 64, "block_dv": 16, "num_stages": 2,
        "has_initial_state": True, "state_dtype": "float32", "buffer_dtype": "bfloat16",
    }
    for kwargs, label in (
        ({"dim": 96}, "dim96"),
        ({"dim": 32}, "dim32"),
        ({"heads": 0}, "heads0"),
        ({"block_dv": 0}, "blockdv0"),
        ({"block_dv": 96, "dim": 128}, "bdv96-nondivisor"),
        ({"state_dtype": "int8"}, "state-int8"),
        ({"buffer_dtype": "float64"}, "buffer-fp64"),
    ):
        args = dict(good)
        args.update(kwargs)
        try:
            _partition_scan_kernel(**args)
        except ValueError:
            print(f"  OK bnd-refuse-{label}: ValueError", flush=True)
        else:
            raise AssertionError(f"{label} must be refused")

    # The artifact's UB of every build this suite exercised must stay under the measured
    # limit (DESIGN.md sec 4.5: 114688 B of 221184 for the production build).
    for heads, dim, bdv, state_dtype, buffer_dtype, label in (
        (1, 128, 16, torch.float32, torch.bfloat16, "D128 production"),
        (1, 128, 128, torch.float32, torch.bfloat16, "D128 one tile"),
        (2, 128, 16, torch.float32, torch.float32, "D128 fp32 buffer"),
        (1, 64, 16, torch.float32, torch.bfloat16, "D64 production"),
        (1, 64, 16, torch.float16, torch.bfloat16, "D64 16-bit state"),
    ):
        inputs = make_inputs(
            1, dim, [(0, 1), (64, 1), (128, 0)], [0, 3], state_dtype, buffer_dtype, seed=24,
        )
        kernel, _args, _out = _launch(heads, dim, bdv, 2, inputs)
        used, _path = _artifact_ub_bytes(kernel)
        if used > UB_LIMIT:
            raise AssertionError(f"{label}: {used} B of UB is over {UB_LIMIT} B")
        print(f"  OK ub-{label.replace(' ', '-')}: {used} B of {UB_LIMIT}", flush=True)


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
