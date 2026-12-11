"""Ascend DeltaNet WY representation, Cube form.

Per ``(batch, head, chunk)``:

    A  = strict_tril(diag(beta) K K^T)      one Gram on the matrix unit
    Aw = (I + A)^-1                         forward substitution, one row at a time
    w  = Aw @ (beta * k), u = Aw @ (beta * v)

The matrix products run on the Cube: a scalar contraction here costs a synchronisation per
inner step, so an O(chunk^3) loop took tens of minutes for a single chunk and had to be
killed mid-flight, which is what corrupted the device. Cost per chunk now: three GEMMs
plus one 64-row substitution.

Every accumulator leaves L0C through GM, never straight into UB: on TileLang ascend 0.1.15
the L0C -> UB copy does not complete its handshake (the AIC arrives on ``PIPE_FIX`` while
the AIV waits on ``PIPE_MTE3``), so a reader sees whatever else the buffer held. The
two-hop pattern below -- ``T.copy(acc, GM_scratch)`` then ``T.copy(GM_scratch, ub)``, the
two back to back and followed by a ``PIPE_ALL`` barrier -- was measured correct over 140
launches in ``tasks/l0c-workaround``, and one copy left on the old path poisons all three.
The scratch is per block, because a persistent grid's blocks would overwrite each other in
one shared tile.

A plain function module with no registration of its own: it is the first stage of
``AscendDeltaNetChunkFwdKernel``, which calls ``prepare_wy`` and then the state walk. It
touches no op layer by itself.
"""

import functools

import torch

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    tilelang = None
    T = None

__all__ = ["prepare_plan", "prepare_wy"]

# Open issue: the w/u products are (chunk, chunk) @ (chunk, dim), and the L0B operand is
# laid out (N, K). That fits only while dim == chunk (both 64). For dim 128 the operand
# must be staged transposed as (dim, chunk) before it reaches L1/L0, which needs one more
# UB buffer for the input dtype.

_MAD_K = 64
_UB_BUDGET = 216 * 1024  # measured: the scheduler reports 221184 B
_BLOCKS = 64


def _ub_bytes(chunk: int, dim_k: int, dim_v: int, dtype: str) -> int:
    """Shared-memory footprint of the tiles this kernel holds, summed by shape.

    Named buffer by buffer rather than by a closed form: the first version of this budget
    left out ``f32_ub`` and the second ``(chunk, chunk)`` narrowing tile, which understated
    128 x 128 by 40960 B.
    """
    width = 4 if dtype == "float32" else 2
    total = (2 * chunk * dim_k + 2 * chunk * dim_v + chunk) * width  # k, v, beta, w, u staging
    total += 2 * chunk * chunk * 4  # A and M in fp32
    total += 2 * chunk * chunk * width  # M narrowed, and (Aw diag(beta)) narrowed
    total += chunk * max(dim_k, dim_v) * 4  # the w / u landing
    return total


def prepare_plan(chunk: int, dim_k: int, dim_v: int, dtype: str, blocks: int = _BLOCKS):
    """Return ``(threads, blocks)`` when one chunk fits, else ``None``.

    float32 is refused at chunk=64: five fp32 chunk x chunk operands plus the transposed
    staging need 230656 B, and the vector buffer holds 221184 B (both numbers are the
    scheduler's). It overflows by 9 KiB, so the width has to be named rather than left to
    fail inside the compiler. No DeltaNet workload uses float32.
    """
    if dtype == "float32":
        return None
    width = 4 if dtype == "float32" else 2
    ub = _ub_bytes(chunk, dim_k, dim_v, dtype)
    l1 = (chunk * dim_k * 3 + chunk * chunk) * width
    l0 = 3 * chunk * _MAD_K * width
    l0c = chunk * chunk * 4 + chunk * max(dim_k, dim_v) * 4
    if ub > _UB_BUDGET or l1 > 512 * 1024 or l0 > 3 * 64 * 1024 or l0c > 128 * 1024:
        return None
    if chunk % _MAD_K or dim_k % _MAD_K or dim_v % _MAD_K:
        return None
    return min(64, chunk), blocks


@functools.lru_cache(maxsize=64)
def _prepare(
    batch: int,
    heads: int,
    length: int,
    dim_k: int,
    dim_v: int,
    chunk: int,
    dtype: str,
    blocks: int,
):
    chunks = length // chunk
    works = batch * heads * chunks
    threads = min(64, chunk)
    ck_mad = chunk // _MAD_K
    dk_mad = dim_k // _MAD_K

    @T.prim_func
    def main(
        K: T.Tensor((batch, heads, length, dim_k), dtype),
        V: T.Tensor((batch, heads, length, dim_v), dtype),
        Beta: T.Tensor((batch, heads, length), dtype),
        AG: T.Tensor((blocks, chunk, chunk), "float32"),
        WG: T.Tensor((blocks, chunk, dim_k), "float32"),
        UG: T.Tensor((blocks, chunk, dim_v), "float32"),
        Aw: T.Tensor((batch, heads, length, chunk), dtype),
        Au: T.Tensor((batch, heads, length, chunk), dtype),
        W: T.Tensor((batch, heads, length, dim_k), dtype),
        U: T.Tensor((batch, heads, length, dim_v), dtype),
    ):
        with T.Kernel(blocks) as bx:
            k_l1 = T.alloc_l1((chunk, dim_k), dtype)
            bk_l1 = T.alloc_l1((dim_k, chunk), dtype)
            bv_l1 = T.alloc_l1((dim_v, chunk), dtype)
            m_l1 = T.alloc_l1((chunk, chunk), dtype)
            mb_l1 = T.alloc_l1((chunk, chunk), dtype)
            left_l0 = T.alloc_l0a((chunk, _MAD_K), dtype)
            right_l0 = T.alloc_l0b((max(max(chunk, dim_k), dim_v), _MAD_K), dtype)
            acc_cc = T.alloc_l0c((chunk, chunk), "float32")
            acc_cd = T.alloc_l0c((chunk, max(dim_k, dim_v)), "float32")
            T.annotate_buffer_versions({k_l1: 2, bk_l1: 2, bv_l1: 2, m_l1: 2, mb_l1: 2})
            k_ub = T.alloc_shared((chunk, dim_k), dtype)
            v_ub = T.alloc_shared((chunk, dim_v), dtype)
            beta_ub = T.alloc_shared((chunk,), dtype)
            a_ub = T.alloc_shared((chunk, chunk), "float32")
            m_ub = T.alloc_shared((chunk, chunk), "float32")
            m_dt = T.alloc_shared((chunk, chunk), dtype)
            m_beta_dt = T.alloc_shared((chunk, chunk), dtype)
            w_ub = T.alloc_shared((chunk, dim_k), dtype)
            u_ub = T.alloc_shared((chunk, dim_v), dtype)
            f32_ub = T.alloc_shared((chunk, max(dim_k, dim_v)), "float32")
            for step in T.serial(T.ceildiv(works, blocks)):
                work = step * blocks + bx
                if work < works:
                    ci = work % chunks
                    head = work // chunks % heads
                    request = work // (chunks * heads)
                    row0 = ci * chunk
                    T.copy(K[request, head, row0 : row0 + chunk, :], k_ub)
                    T.copy(V[request, head, row0 : row0 + chunk, :], v_ub)
                    T.copy(Beta[request, head, row0 : row0 + chunk], beta_ub[:])
                    T.copy(k_ub, k_l1)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # A = K K^T on the matrix unit; the mask and beta follow on the vectors.
                    for mad in range(dk_mad):
                        c0 = mad * _MAD_K
                        T.copy(k_l1[0:chunk, c0 : c0 + _MAD_K], left_l0)
                        T.copy(k_l1[0:chunk, c0 : c0 + _MAD_K], right_l0[0:chunk, 0:_MAD_K])
                        T.gemm(
                            left_l0,
                            right_l0[0:chunk, 0:_MAD_K],
                            acc_cc,
                            transpose_B=True,
                            clear_accum=mad == 0,
                        )
                    T.copy(acc_cc, AG[bx, :, :])
                    T.copy(AG[bx, :, :], a_ub)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(chunk, chunk):
                            a_ub[i, j] = T.if_then_else(
                                j < i,
                                a_ub[i, j] * T.cast(beta_ub[i], "float32"),
                                T.float32(0.0),
                            )
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # Aw = (I + A)^-1: row i is finished before row i+1 starts.
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(chunk, chunk):
                            m_ub[i, j] = T.if_then_else(i == j, T.float32(1.0), T.float32(0.0))
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # One vector region for the whole substitution: the row loop lives
                    # inside it, as mamba/scans.py does for its sequential prefix sum.
                    # A vector region entered once per row is what mis-schedules, and this
                    # kernel is 64 rows deep.
                    with T.SimtVF(threads=threads):
                        for j in T.Parallel(chunk):
                            acc = T.alloc_local((1,), "float32")
                            for i in T.serial(chunk):
                                acc[0] = T.float32(0.0)
                                for k in T.serial(chunk):
                                    acc[0] = acc[0] + a_ub[i, k] * m_ub[k, j]
                                m_ub[i, j] = (
                                    T.if_then_else(i == j, T.float32(1.0), T.float32(0.0)) - acc[0]
                                )
                    # Stage what the two remaining GEMMs need. beta is folded into the LEFT
                    # operand as a column scaling, w = Aw (beta*k) = (Aw diag(beta)) k, so the
                    # right operand can be the un-scaled transposed k/v read straight from GM:
                    # T.copy(..., transpose=True) is only supported on the GM -> L1 edge, a
                    # UB -> L1 transpose silently yields garbage.
                    # One vector region per destination: two shared stores in a single
                    # T.Parallel body silently drop the second one, which leaves the buffer
                    # full of garbage instead of an error.
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(chunk, chunk):
                            m_dt[i, j] = T.cast(m_ub[i, j], dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(chunk, chunk):
                            m_beta_dt[i, j] = T.cast(
                                m_ub[i, j] * T.cast(beta_ub[j], "float32"), dtype
                            )
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(m_dt, m_l1)
                    T.copy(m_beta_dt, mb_l1)
                    T.copy(K[request, head, row0 : row0 + chunk, :], bk_l1, transpose=True)
                    T.copy(V[request, head, row0 : row0 + chunk, :], bv_l1, transpose=True)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # w = (Aw diag(beta)) k
                    for mad in range(ck_mad):
                        c0 = mad * _MAD_K
                        T.copy(mb_l1[0:chunk, c0 : c0 + _MAD_K], left_l0)
                        T.copy(bk_l1[0:dim_k, c0 : c0 + _MAD_K], right_l0[0:dim_k, 0:_MAD_K])
                        T.gemm(
                            left_l0,
                            right_l0[0:dim_k, 0:_MAD_K],
                            acc_cd[0:chunk, 0:dim_k],
                            transpose_B=True,
                            clear_accum=mad == 0,
                        )
                    T.copy(acc_cd[0:chunk, 0:dim_k], WG[bx, 0:chunk, 0:dim_k])
                    T.copy(WG[bx, 0:chunk, 0:dim_k], f32_ub[0:chunk, 0:dim_k])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(chunk):
                            for d in T.serial(dim_k):
                                w_ub[i, d] = T.cast(f32_ub[i, d], dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(w_ub, W[request, head, row0 : row0 + chunk, :])
                    # acc_cd and f32_ub are reused below; let the w store drain first.
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # u = (Aw diag(beta)) v
                    for mad in range(ck_mad):
                        c0 = mad * _MAD_K
                        T.copy(mb_l1[0:chunk, c0 : c0 + _MAD_K], left_l0)
                        T.copy(bv_l1[0:dim_v, c0 : c0 + _MAD_K], right_l0[0:dim_v, 0:_MAD_K])
                        T.gemm(
                            left_l0,
                            right_l0[0:dim_v, 0:_MAD_K],
                            acc_cd[0:chunk, 0:dim_v],
                            transpose_B=True,
                            clear_accum=mad == 0,
                        )
                    T.copy(acc_cd[0:chunk, 0:dim_v], UG[bx, 0:chunk, 0:dim_v])
                    T.copy(UG[bx, 0:chunk, 0:dim_v], f32_ub[0:chunk, 0:dim_v])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(chunk):
                            for d in T.serial(dim_v):
                                u_ub[i, d] = T.cast(f32_ub[i, d], dtype)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(u_ub, U[request, head, row0 : row0 + chunk, :])
                    # Aw == Au == (I + A)^-1 by contract, and the op layer refuses an output
                    # that aliases another one, so the same tile is stored twice.
                    T.copy(m_dt, Aw[request, head, row0 : row0 + chunk, :])
                    T.copy(m_dt, Au[request, head, row0 : row0 + chunk, :])

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


def prepare_wy(keys: torch.Tensor, values: torch.Tensor, beta: torch.Tensor, *, chunk: int):
    """Return ``(aw, au, w, u)`` for each chunk; shapes are ``(batch, heads, length, dim)``."""
    batch, heads, length, dim_k = keys.shape
    dim_v = values.shape[-1]
    dtype = str(keys.dtype).split(".")[-1]
    plan = prepare_plan(chunk, dim_k, dim_v, dtype)
    if plan is None:
        raise ValueError(f"chunk={chunk} dk={dim_k} dv={dim_v} does not fit")
    _, blocks = plan
    run = _prepare(batch, heads, length, dim_k, dim_v, chunk, dtype, blocks)
    # The L0C landings, one tile per block: shared scratch would have the persistent grid's
    # blocks overwrite one another.
    ag = torch.empty(blocks, chunk, chunk, dtype=torch.float32, device=keys.device)
    wg = torch.empty(blocks, chunk, dim_k, dtype=torch.float32, device=keys.device)
    ug = torch.empty(blocks, chunk, dim_v, dtype=torch.float32, device=keys.device)
    aw = torch.empty(batch, heads, length, chunk, dtype=keys.dtype, device=keys.device)
    au = torch.empty(batch, heads, length, chunk, dtype=keys.dtype, device=keys.device)
    w = torch.empty(batch, heads, length, dim_k, dtype=keys.dtype, device=keys.device)
    u = torch.empty(batch, heads, length, dim_v, dtype=values.dtype, device=values.device)
    run(keys, values, beta.to(keys.dtype), ag, wg, ug, aw, au, w, u)
    return aw, au, w, u
