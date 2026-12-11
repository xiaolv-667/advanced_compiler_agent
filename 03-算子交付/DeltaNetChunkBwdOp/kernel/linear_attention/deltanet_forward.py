"""Ascend DeltaNet chunked forward: the state chain and the output, on Cube.

Consumes what ``deltanet_prepare`` produces and walks the chunk chain per
``(batch, head)``:

    v_new  = u - w @ S_prev
    o      = q @ S_prev + tril(q k^T) @ v_new
    S_next = S_prev + k^T @ v_new

The walk is a ``while`` over a variable rather than a ``T.serial`` with a compile-time bound,
following the constraint recorded in ``docs/ascend950/development.md``.

Layout constraints this file has to respect, all measured rather than assumed:

* ``T.copy`` never casts, so every staging buffer carries the input dtype and the
  narrowing happens inside a VF block.
* ``T.gemm`` takes its right operand as ``(K, N)`` with ``transpose_B=False`` and as
  ``(N, K)`` with ``transpose_B=True``, so the two layouts get one L0B buffer each: one
  buffer in two layouts is rejected with ``Get different layout for right_l0``.
* ``T.copy(..., transpose=True)`` is only supported on the GM -> L1 edge, which is how
  ``k^T`` is staged; a UB -> L1 transpose silently yields garbage.
* **No L0C -> UB copy may appear anywhere in this kernel.** On TileLang ascend 0.1.15 that
  copy does not complete its handshake (the AIC arrives on ``PIPE_FIX`` while the AIV waits
  on ``PIPE_MTE3``), so a reader sees whatever else the buffer held. Every accumulator
  leaves L0C through GM instead: ``T.copy(acc, GM_scratch)`` then ``T.copy(GM_scratch, ub)``,
  the two back to back and followed by a ``PIPE_ALL`` barrier -- the pattern that was
  measured correct over 140 launches in ``tasks/l0c-workaround``. One surviving L0C -> UB
  copy poisons the whole kernel, so ``kernel_source`` must show no ``asc_copy_l0c2ub`` at
  all.

Widths. ``dk = dv = 128`` does not fit: the tiles the order above needs sum to 270336 B
against the 221184 B a kernel with a vector region has, and the four accumulators sum to
147456 B against 131072 B of L0C. The value axis is therefore cut into ``nb`` column blocks
of ``bv = dim_v // nb``. That axis carries no reduction -- ``w @ S``, ``q @ S`` and
``q k^T`` reduce over ``dim_k``, ``tril(qk^T) @ v_new`` and ``k^T v_new`` over ``chunk`` --
so cutting it neither recomputes anything nor changes the order any output accumulates in,
and ``k^T`` and ``tril(q k^T)`` move outside the block loop so the Gram is still built once
per chunk. ``S`` itself, in GM and fp32, is the state carrier: each block reads
``S[ci][:, block]``, adds its own ``k^T v_new`` and writes ``S[ci + 1][:, block]``, which is
also what makes the state chain's ``+ S_prev`` explicit (``T.copy`` has no accumulate).

Not published as a separate op: the caller is ``AscendDeltaNetChunkFwdKernel`` below, which
runs ``deltanet_prepare`` first and hands this walk its ``w`` and ``u``.
"""

import functools

import torch

from tileops.kernels.ascend.linear_attention.deltanet_prepare import prepare_wy
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import (
    DeltaNetChunkCall,
    DeltaNetChunkFwdInterface,
    head_count_refusal,
)

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    tilelang = None
    T = None

__all__ = ["AscendDeltaNetChunkFwdKernel", "forward_chunks", "forward_plan"]

_MAD_K = 64
# Shared-memory budget for a kernel that contains T.SimtVF: the SIMT_VF thread context takes
# 32 KiB of the 248 KiB Unified Buffer. Measured: 221184 B launches, 221312 B is refused by
# the launcher with ACL 107000. ``deltanet_prepare`` states the same number as ``216 KiB``.
# No device facts are registered for ``npu``, so this is a module constant and not
# ``call.smem_budget``.
_UB_BUDGET = 248 * 1024 - 32 * 1024
_BLOCKS = 64
# Column width the value axis is cut into unless a caller asks otherwise. What the launcher
# charges at 64 x 128 with bv = 32 is 205808 B of the 221184 B -- 15376 B (7.0%) free -- and
# the uncut walk does not fit there at all (its tiles alone sum to 270336 B). At 64 x 64,
# bv = 32 charges 131696 B and the uncut bv = 64 charges 180976 B, so both fit.
_BV = 32


def _ub_bytes(chunk: int, dim_k: int, bv: int, dtype: str) -> int:
    """Shared-memory footprint of the tiles this kernel holds, summed by shape.

    A lower bound on what the launcher charges, not the charge itself: measured
    ``dyn_ubuf_bytes`` is 1.38-1.52 times this sum on the shapes below (131696 against
    90112 at 64 x 64 with bv = 32; 205808 against 135168 at 64 x 128), so a shape that
    passes this gate still has to be launched before it is known to fit.
    """
    width = 4 if dtype == "float32" else 2
    fixed = (3 * chunk * dim_k + chunk * chunk) * width  # q, k, w, tril(q k^T)
    fixed += chunk * chunk * 4  # tril(q k^T) landed in fp32
    varying = 3 * chunk * bv * width  # u, v_new, o in the input dtype
    varying += chunk * bv * 4  # w @ S and o landed in fp32
    varying += 2 * dim_k * bv * 4  # S_prev and the k^T v_new landing, both fp32
    varying += dim_k * bv * width  # S_prev narrowed for the matrix unit
    return fixed + varying


def forward_plan(
    chunk: int,
    dim_k: int,
    dim_v: int,
    dtype: str,
    blocks: int = _BLOCKS,
    nb: int | None = None,
):
    """Return ``(threads, blocks, nb)`` when one (batch, head) walk fits, else ``None``.

    ``dtype`` is refused for float32: at ``chunk = 64`` the tiles alone exceed the vector
    buffer on both stages, and no DeltaNet workload declares it.

    ``nb`` is the number of column blocks the value axis is cut into; ``None`` takes the
    smallest cut that keeps every block a multiple of 32 columns, and a caller may pass
    anything that divides ``dim_v`` (``nb = 1`` is the uncut walk, which fits at 64 x 64).
    """
    if dtype == "float32":
        return None
    if nb is None:
        nb = max(1, (dim_v + _BV - 1) // _BV)
        while dim_v % nb:
            nb += 1
    if nb < 1 or dim_v % nb:
        return None
    bv = dim_v // nb
    if any(value % _MAD_K for value in (chunk, dim_k, dim_v)) or bv % 16:
        return None
    width = 2
    ub = _ub_bytes(chunk, dim_k, bv, dtype)
    l1 = (3 * chunk * dim_k + dim_k * bv + chunk * bv + chunk * chunk) * width
    l0a = max(chunk, dim_k) * _MAD_K * width
    l0b = _MAD_K * bv * width + chunk * _MAD_K * width
    l0c = 2 * chunk * bv * 4 + chunk * chunk * 4 + dim_k * bv * 4
    if ub > _UB_BUDGET or l1 > 512 * 1024 or l0a + l0b > 3 * 64 * 1024 or l0c > 128 * 1024:
        return None
    return min(64, chunk), blocks, nb


@functools.lru_cache(maxsize=64)
def _forward(
    batch: int,
    heads: int,
    length: int,
    dim_k: int,
    dim_v: int,
    chunk: int,
    dtype: str,
    blocks: int,
    nb: int,
    pad_elems: int = 0,
):
    chunks = length // chunk
    works = batch * heads
    threads = min(64, chunk)
    dk_mad = dim_k // _MAD_K
    ck_mad = chunk // _MAD_K
    bv = dim_v // nb

    @T.prim_func
    def main(
        Q: T.Tensor((batch, heads, length, dim_k), dtype),
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        U: T.Tensor((batch, heads, length, dim_v), dtype),
        AG: T.Tensor((blocks, chunk, chunk), "float32"),
        CG: T.Tensor((blocks, chunk, bv), "float32"),
        SG: T.Tensor((blocks, dim_k, bv), "float32"),
        O: T.Tensor((batch, heads, length, dim_v), dtype),
        S: T.Tensor((batch, heads, chunks + 1, dim_k, dim_v), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            if pad_elems:
                # Diagnostic only, and only on this path: ``annotate_unlimit_memory`` lifts
                # the compile-time Z3 capacity (sets it to 2^40) without changing the
                # runtime ceiling, which is what makes an over-budget launch report the
                # operator's own ``dyn_ubuf_bytes``. Every real call has ``pad_elems = 0``.
                T.annotate_unlimit_memory("shared")
            q_l1 = T.alloc_l1((chunk, dim_k), dtype)
            k_l1 = T.alloc_l1((chunk, dim_k), dtype)
            kt_l1 = T.alloc_l1((dim_k, chunk), dtype)
            w_l1 = T.alloc_l1((chunk, dim_k), dtype)
            s_l1 = T.alloc_l1((dim_k, bv), dtype)
            vn_l1 = T.alloc_l1((chunk, bv), dtype)
            cc_l1 = T.alloc_l1((chunk, chunk), dtype)
            T.annotate_buffer_versions({q_l1: 2, k_l1: 2, w_l1: 2, s_l1: 2, vn_l1: 2, cc_l1: 2})
            left_l0 = T.alloc_l0a((max(chunk, dim_k), _MAD_K), dtype)
            right_nt = T.alloc_l0b((_MAD_K, bv), dtype)
            right_t = T.alloc_l0b((chunk, _MAD_K), dtype)
            acc_v = T.alloc_l0c((chunk, bv), "float32")
            acc_o = T.alloc_l0c((chunk, bv), "float32")
            acc_c = T.alloc_l0c((chunk, chunk), "float32")
            acc_s = T.alloc_l0c((dim_k, bv), "float32")
            q_ub = T.alloc_shared((chunk, dim_k), dtype)
            k_ub = T.alloc_shared((chunk, dim_k), dtype)
            w_ub = T.alloc_shared((chunk, dim_k), dtype)
            u_ub = T.alloc_shared((chunk, bv), dtype)
            vn_ub = T.alloc_shared((chunk, bv), dtype)
            o_dt = T.alloc_shared((chunk, bv), dtype)
            cc_ub = T.alloc_shared((chunk, chunk), dtype)
            o_ub = T.alloc_shared((chunk, bv), "float32")
            cc_ft = T.alloc_shared((chunk, chunk), "float32")
            s_prev_ub = T.alloc_shared((dim_k, bv), "float32")
            acc_land = T.alloc_shared((dim_k, bv), "float32")
            s_dt = T.alloc_shared((dim_k, bv), dtype)
            if pad_elems:
                # Measurement hook, not part of any plan: a live buffer of known size that
                # pushes a launch over the ceiling, so the launcher reports the operator's
                # own dyn_ubuf_bytes. Zero in every real call.
                pad_ub = T.alloc_shared((pad_elems,), "float32")
                T.annotate_buffer_versions({pad_ub: 1})

            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    head = work % heads
                    request = work // heads
                    # S[0] is the zero the walk starts from, and writing it here keeps the
                    # state chain the only writer of S: a caller may hand over uninitialised
                    # memory. One column block at a time, because the whole state in fp32
                    # does not fit UB at 128 x 128.
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(dim_k, bv):
                            s_prev_ub[i, j] = T.float32(0.0)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    for block in range(nb):
                        bc0 = block * bv
                        T.copy(s_prev_ub, S[request, head, 0, :, bc0 : bc0 + bv])
                    if pad_elems:
                        with T.SimtVF(threads=threads):
                            for p in T.Parallel(pad_elems):
                                pad_ub[p] = T.float32(0.0)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    ci = T.alloc_var("int32", init=0)
                    while ci < chunks:
                        row0 = ci * chunk
                        T.copy(Q[request, head, row0 : row0 + chunk, :], q_ub)
                        T.copy(K[request, head, row0 : row0 + chunk, :], k_ub)
                        T.copy(W[request, head, row0 : row0 + chunk, :], w_ub)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(q_ub, q_l1)
                        T.copy(k_ub, k_l1)
                        T.copy(w_ub, w_l1)
                        # k^T straight from GM: a UB -> L1 transpose is not supported, and
                        # the GM -> L1 one is what ``deltanet_prepare`` stages its operands
                        # with.
                        T.copy(K[request, head, row0 : row0 + chunk, :], kt_l1, transpose=True)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # acc_c = q k^T: one Gram per chunk, outside the column blocks.
                        for mad in range(dk_mad):
                            c0 = mad * _MAD_K
                            T.copy(q_l1[0:chunk, c0 : c0 + _MAD_K], left_l0[0:chunk, 0:_MAD_K])
                            T.copy(k_l1[0:chunk, c0 : c0 + _MAD_K], right_t[0:chunk, 0:_MAD_K])
                            T.gemm(
                                left_l0[0:chunk, 0:_MAD_K],
                                right_t[0:chunk, 0:_MAD_K],
                                acc_c,
                                transpose_B=True,
                                clear_accum=mad == 0,
                            )
                        T.ascend_pipe_barrier("PIPE_ALL")
                        # L0C -> GM -> UB, twice over, then the causal mask on the vectors.
                        T.copy(acc_c, AG[bx, :, :])
                        T.copy(AG[bx, :, :], cc_ft)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(chunk, chunk):
                                cc_ub[i, j] = T.cast(
                                    T.if_then_else(j <= i, cc_ft[i, j], T.float32(0.0)), dtype
                                )
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(cc_ub, cc_l1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        for block in range(nb):
                            c0 = block * bv
                            T.copy(U[request, head, row0 : row0 + chunk, c0 : c0 + bv], u_ub)
                            T.copy(S[request, head, ci, :, c0 : c0 + bv], s_prev_ub)
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(dim_k, bv):
                                    s_dt[i, j] = T.cast(s_prev_ub[i, j], dtype)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(s_dt, s_l1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # acc_v = w S_prev   (reduction over dim_k)
                            for mad in range(dk_mad):
                                ck0 = mad * _MAD_K
                                T.copy(
                                    w_l1[0:chunk, ck0 : ck0 + _MAD_K],
                                    left_l0[0:chunk, 0:_MAD_K],
                                )
                                T.copy(s_l1[ck0 : ck0 + _MAD_K, 0:bv], right_nt[0:_MAD_K, 0:bv])
                                T.gemm(
                                    left_l0[0:chunk, 0:_MAD_K],
                                    right_nt[0:_MAD_K, 0:bv],
                                    acc_v,
                                    clear_accum=mad == 0,
                                )
                            # acc_o = q S_prev   (same reduction, its own accumulator)
                            for mad in range(dk_mad):
                                ck0 = mad * _MAD_K
                                T.copy(
                                    q_l1[0:chunk, ck0 : ck0 + _MAD_K],
                                    left_l0[0:chunk, 0:_MAD_K],
                                )
                                T.copy(s_l1[ck0 : ck0 + _MAD_K, 0:bv], right_nt[0:_MAD_K, 0:bv])
                                T.gemm(
                                    left_l0[0:chunk, 0:_MAD_K],
                                    right_nt[0:_MAD_K, 0:bv],
                                    acc_o,
                                    clear_accum=mad == 0,
                                )
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(acc_v, CG[bx, 0:chunk, 0:bv])
                            T.copy(CG[bx, 0:chunk, 0:bv], o_ub[0:chunk, 0:bv])
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # v_new = u - w S_prev
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(chunk, bv):
                                    vn_ub[i, j] = T.cast(
                                        T.cast(u_ub[i, j], "float32") - o_ub[i, j], dtype
                                    )
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(vn_ub, vn_l1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # acc_o += tril(q k^T) v_new   (reduction over chunk)
                            for mad in range(ck_mad):
                                ck0 = mad * _MAD_K
                                T.copy(
                                    cc_l1[0:chunk, ck0 : ck0 + _MAD_K],
                                    left_l0[0:chunk, 0:_MAD_K],
                                )
                                T.copy(vn_l1[ck0 : ck0 + _MAD_K, 0:bv], right_nt[0:_MAD_K, 0:bv])
                                T.gemm(
                                    left_l0[0:chunk, 0:_MAD_K],
                                    right_nt[0:_MAD_K, 0:bv],
                                    acc_o,
                                    clear_accum=False,
                                )
                            # acc_s = k^T v_new   (reduction over chunk)
                            for mad in range(ck_mad):
                                ck0 = mad * _MAD_K
                                T.copy(
                                    kt_l1[0:dim_k, ck0 : ck0 + _MAD_K],
                                    left_l0[0:dim_k, 0:_MAD_K],
                                )
                                T.copy(vn_l1[ck0 : ck0 + _MAD_K, 0:bv], right_nt[0:_MAD_K, 0:bv])
                                T.gemm(
                                    left_l0[0:dim_k, 0:_MAD_K],
                                    right_nt[0:_MAD_K, 0:bv],
                                    acc_s,
                                    clear_accum=mad == 0,
                                )
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(acc_o, CG[bx, 0:chunk, 0:bv])
                            T.copy(CG[bx, 0:chunk, 0:bv], o_ub[0:chunk, 0:bv])
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(acc_s, SG[bx, 0:dim_k, 0:bv])
                            T.copy(SG[bx, 0:dim_k, 0:bv], acc_land[0:dim_k, 0:bv])
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(chunk, bv):
                                    o_dt[i, j] = T.cast(o_ub[i, j], dtype)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # S_next = S_prev + k^T v_new, the addition ``T.copy`` cannot do.
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(dim_k, bv):
                                    s_prev_ub[i, j] = s_prev_ub[i, j] + acc_land[i, j]
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(o_dt, O[request, head, row0 : row0 + chunk, c0 : c0 + bv])
                            T.copy(s_prev_ub, S[request, head, ci + 1, :, c0 : c0 + bv])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        ci = ci + 1
                    if pad_elems:
                        with T.SimtVF(threads=threads):
                            for p in T.Parallel(pad_elems):
                                pad_ub[p] = T.float32(1.0)
                        T.ascend_pipe_barrier("PIPE_ALL")

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


def forward_chunks(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    *,
    chunk: int,
    nb: int | None = None,
    pad_elems: int = 0,
):
    """Return ``(o, S)`` for one chunked walk over ``(q, k, w, u)``.

    ``w`` and ``u`` are what ``deltanet_prepare.prepare_wy`` returns. ``nb`` cuts the value
    axis into column blocks (``None`` takes ``forward_plan``'s choice); ``o`` is in the input
    dtype and ``S`` is the fp32 state at every chunk boundary, including the zero at index 0
    the walk starts from.
    """
    batch, heads, length, dim_k = q.shape
    dim_v = u.shape[-1]
    dtype = str(q.dtype).split(".")[-1]
    plan = forward_plan(chunk, dim_k, dim_v, dtype, nb=nb)
    if plan is None:
        raise ValueError(f"chunk={chunk} dk={dim_k} dv={dim_v} nb={nb} does not fit")
    _, blocks, nb = plan
    bv = dim_v // nb
    run = _forward(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks, nb, pad_elems)
    o = torch.empty(batch, heads, length, dim_v, dtype=q.dtype, device=q.device)
    S = torch.empty(
        batch, heads, length // chunk + 1, dim_k, dim_v, dtype=torch.float32, device=q.device
    )
    # Per-block scratch, fp32 on the fixpipe's own path: every accumulator leaves L0C here.
    ag = torch.empty(blocks, chunk, chunk, dtype=torch.float32, device=q.device)
    cg = torch.empty(blocks, chunk, bv, dtype=torch.float32, device=q.device)
    sg = torch.empty(blocks, dim_k, bv, dtype=torch.float32, device=q.device)
    run(q, k, w, u, ag, cg, sg, o, S)
    return o, S


class AscendDeltaNetChunkFwdKernel(Kernel, DeltaNetChunkFwdInterface):
    """Serve the chunked ungated DeltaNet forward on the NPU.

    Two launches: ``deltanet_prepare`` for ``Aw``/``Au``/``w``/``u``, then the state walk.
    ``Aw`` and ``Au`` are the same inverse matrix -- ``(I + A)^-1`` -- and are stored twice
    because the op layer refuses an output that shares storage with another.
    """

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        """Why this kernel does not serve *call*, or ``None`` when it does."""
        reason = head_count_refusal(call.heads) or super().refusal(call)
        if reason is not None:
            return reason
        dtype = cls.dtype_to_str(call.dtype) if call.dtype is not None else "no dtype"
        if dtype not in ("float16", "bfloat16"):
            return (
                "serves float16 and bfloat16, not "
                f"{dtype}: float32 needs more shared memory than the {_UB_BUDGET} B a "
                "vector-region kernel has, on both the WY stage and the walk"
            )
        if call.dim_k != call.dim_v or call.dim_k not in (64, 128):
            return f"serves a square state of 64 or 128, got {call.dim_k}x{call.dim_v}"
        if call.chunk_size != 64:
            return f"serves chunk_size 64, got {call.chunk_size}"
        if call.seq_len <= 0 or call.seq_len % call.chunk_size:
            return (
                f"requires a sequence length a multiple of chunk_size, got {call.seq_len} "
                f"and {call.chunk_size}"
            )
        if forward_plan(call.chunk_size, call.dim_k, call.dim_v, dtype) is None:
            return (
                f"a {call.chunk_size}x{call.dim_k}x{call.dim_v} walk needs more than "
                f"{_UB_BUDGET} B of shared memory"
            )
        return None

    def __init__(self, call: DeltaNetChunkCall):
        super().__init__(device_index=call.device.index)
        dtype = self.dtype_to_str(call.dtype)
        plan = forward_plan(call.chunk_size, call.dim_k, call.dim_v, dtype)
        if plan is None:
            raise ValueError(
                f"chunk={call.chunk_size} dk={call.dim_k} dv={call.dim_v} does not fit"
            )
        self._nb = plan[2]
        self._shape = (
            call.batch,
            call.heads,
            call.seq_len,
            call.dim_k,
            call.dim_v,
            call.chunk_size,
        )

    def forward(self, q, k, v, beta):
        batch, heads, length, dim_k, dim_v, chunk = self._shape
        aw, au, w, u = prepare_wy(k, v, beta, chunk=chunk)
        o, S = forward_chunks(q, k, w, u, chunk=chunk, nb=self._nb)
        return o, S, aw, au, w, u


if T is not None:
    from tileops.backend import register_kernel_type

    register_kernel_type("DeltaNetChunkFwdOp", "ascend", AscendDeltaNetChunkFwdKernel)
