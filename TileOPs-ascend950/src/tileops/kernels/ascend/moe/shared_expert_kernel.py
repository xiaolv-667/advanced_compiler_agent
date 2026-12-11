# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Ascend kernel bodies of ``SharedExpertMLPFwdOp``: two dense GEMMs + gated activation.

Landed from the verified ascend migration artifacts of the same op (read-only):

  * ``examples/TileOPs/tileops/kernels/moe/shared_expert_mlp/
    shared_expert_mlp_kernel/_gemm_basic_kernel.py``      -> ``_gemm_basic_kernel``
  * ``examples/TileOPs/tileops/kernels/moe/shared_expert_mlp/
    shared_expert_mlp_kernel/_silu_mul_fused_kernel.py``  -> ``_silu_mul_fused_kernel``

Both factories are copied verbatim; the only edits are mechanical:

  * one import block for the two modules merged here;
  * the activation side's ``_decode_py`` / ``_assert_decode_bijection`` are renamed
    ``_act_*`` (the GEMM side keeps those names -- the two tile decodes differ: the
    GEMM walks GROUP_M panels, the activation walks a plain row-major grid);
  * the duplicate ``_DTYPES`` / ``_dtype_name`` / ``_DEVICE_*`` definitions of the
    activation module are dropped (identical to the GEMM ones kept here);
  * both modules' ``describe_config`` reporting helpers and their ``__main__`` test
    harnesses (``run_L0/L1/L2``, argparse) are not part of the kernel body.

Semantics of the operator (``SharedExpertMLPFwdInterface.forward``)::

    gate_up = (hidden @ w_gate_up.T)             # [T, 2S], fp32 accumulate -> cast to dtype
    act     = silu(gate_up[:, :S]) * gate_up[:, S:]   # fp32 math -> cast to dtype
    out     = act @ w_down.T                     # [T, H], fp32 accumulate -> cast to dtype

The three casts are the op's contract.  Note the op-level helper carried by the migration
artifact, ``golden_shared_expert`` below, keeps ``gate_up`` in float32 (two casts only); it is
that artifact's cross-check, not the operator contract.  The operator-level golden with all
three casts is the one the landed acceptance script (and the reference's ``golden_shared``)
uses.
"""

import functools
import math

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# --------------------------------------------------------------------------- #
# Budgets and heuristics (DESIGN.md 3.3 / 5.2; capacities of Ascend950PR_9579)
# --------------------------------------------------------------------------- #
L1_CAP = 524288
L0_CAP = 65536  # L0A/L0B single-version capacity: K-tile feasibility bound
L0_2V_MAX = 49152  # 75 % of L0_CAP: threshold for two versions (a0 and b0 alike)
L0B_HALF = 32768  # default K-tile tier: L0B single version <= 50 % capacity
L0C_CAP = 262144
UB_CAP = 253952
GROUP_M = 8  # panel height cap: <= g m-blocks in a superrow share one B tile
_DEFAULT_CUBE_CORES = 28  # probe (ascend-950pr-9579): cube_core_num == 28
_CUBE_CORES = _DEFAULT_CUBE_CORES
_ITEMSIZE = {"float16": 2, "bfloat16": 2}
_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
# Default tuning knobs == the frozen wrapper's ``default_config`` (K9).
DEFAULT_GEMM_CONFIG = {
    "block_m": 128,
    "block_n": 256,
    "block_k": 64,
    "num_stages": 3,
}
# Optional device index (``torch.npu.set_device``); unset -> the default device.
_DEVICE_ENV = "TILELANG_NPU_DEVICE"
_DEVICE_INDEX = None


def configure_cube_cores(n=None):
    """Inject the physical Cube core count (DESIGN.md 5.5 / S6).

    ``n`` given -> use it; ``None`` -> read ``torch.npu.get_device_properties``
    and fall back to the probe value 28.  Call it **before** the first build:
    the compilation caches (``_gemm_basic_kernel`` / ``_kernel``) are cleared so
    the occupancy heuristic is re-evaluated with the new count.
    """
    global _CUBE_CORES
    if n is not None:
        _CUBE_CORES = int(n)
    else:
        try:
            import torch_npu  # noqa: F401

            _CUBE_CORES = int(
                torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num
            )
        except Exception:  # no device / no torch_npu: keep the probe default
            _CUBE_CORES = _DEFAULT_CUBE_CORES
    _gemm_basic_kernel.cache_clear()
    return _CUBE_CORES


def _dtype_name(dtype):
    """'torch.float16' / torch.bfloat16 -> 'float16' / 'bfloat16'."""
    if isinstance(dtype, str):
        return dtype.replace("torch.", "")
    return str(dtype).replace("torch.", "")


def _ceil16(x):
    return max(16, (x + 15) // 16 * 16)


def _l0_versions(rows, bk, itemsize):
    """L0A/L0B versions: 2 when two versions fit in 75 % of the capacity, else 1."""
    return 2 if 2 * rows * bk * itemsize <= L0_2V_MAX else 1


def _k_tile(bn, itemsize, hint_bk):
    """K tile (DESIGN.md 1.6.4 / S7): largest ``bk`` in the half-capacity tier.

    Two thresholds: feasibility ``bn*bk*itemsize <= L0_CAP`` (a single version
    may fill the buffer) and the two-version threshold used by ``_l0_versions``.
    Auto selection only looks at the half-capacity tier so that L0 double
    buffering keeps its headroom; a strictly larger, feasible hint (a Stage 4
    knob such as ``block_k=128`` at ``bn=256``) overrides it.
    """
    feasible = [(bk, bn * bk * itemsize) for bk in (128, 64) if bn * bk * itemsize <= L0_CAP]
    if not feasible:
        return None
    half = [bk for bk, one in feasible if one <= L0B_HALF]
    bk = max(half) if half else max(b for b, _ in feasible)
    if hint_bk in [b for b, _ in feasible] and hint_bk > bk:
        bk = hint_bk
    return bk


def _validated_config(m, n, k, itemsize, hint):
    """Collapse the four knobs into one valid configuration (DESIGN.md 3.3).

    Returns ``(bm, bn, bk, num_stages, num_blocks, occ)``.  The only constraints
    are correctness (``bm <= ceil16(m)`` so A is never read out of bounds), the
    end-aligned N window premise (``n >= bn``) and the L0B capacity.  ``n`` and
    ``k`` are **not** required to be multiples of ``bn`` / ``bk`` (REVIEW B2).
    """
    hb_m, hb_n, hb_k, hb_s = hint
    bm = min(hb_m, _ceil16(m))
    mb = -(-m // bm)
    cands = []
    for bn in (hb_n, hb_n // 2, hb_n // 4):  # only the 256 / 128 / 64 tiers
        if bn < 64 or n < bn:
            continue
        bk = _k_tile(bn, itemsize, hb_k)
        if bk is None:
            continue
        nb = mb * (-(-n // bn))
        occ = nb / (-(-nb // _CUBE_CORES) * _CUBE_CORES)
        cands.append((bn, bk, nb, occ))
    if not cands:  # only reachable for n < 64 (the factory rejects it first)
        raise ValueError(f"no valid tile for (m,n,k)=({m},{n},{k}): n must be >= 64")
    good = [c for c in cands if c[3] >= 0.85]
    bn, bk, num_blocks, occ = (
        max(good, key=lambda c: c[0]) if good else max(cands, key=lambda c: c[3])
    )
    return bm, bn, bk, hb_s, num_blocks, occ


def _decode_py(linear, mb, nbn):
    """Python mirror of ``_decode`` (integer model used by the build-time check)."""
    g = min(GROUP_M, mb)
    superrow, within = divmod(linear, g * nbn)
    rem = min(g, mb - superrow * g)
    m_local, n_local = within % rem, within // rem
    n_blk = nbn - 1 - n_local if superrow % 2 == 1 else n_local
    return superrow * g + m_local, n_blk


def _assert_decode_bijection(mb, nbn):
    """Full enumeration of the tile map (DESIGN.md 0.6 R1 / 9.1 R-9, cheap).

    Criteria: full coverage of ``mb x nbn``, no duplicate, ``m_blk < mb`` and
    ``n_blk < nbn``.  Run before every build so a regression of the panel
    decode (the v0 ``within % g`` form) fails at construction time.
    """
    total = mb * nbn
    seen = set()
    for linear in range(total):
        m_blk, n_blk = _decode_py(linear, mb, nbn)
        assert 0 <= m_blk < mb, f"decode: m_blk={m_blk} outside [0,{mb}) at linear={linear}"
        assert 0 <= n_blk < nbn, f"decode: n_blk={n_blk} outside [0,{nbn}) at linear={linear}"
        seen.add((m_blk, n_blk))
    assert len(seen) == total, (
        f"decode is not a bijection for (mb={mb}, nbn={nbn}): "
        f"{len(seen)} of {total} tiles reached"
    )


def _decode(linear, mb, nbn):
    """Panel reorder -> ``(m_blk, n_blk)`` (DESIGN.md 0.6 R1, bijection proof).

    ``g = min(GROUP_M, mb)``, panel spans every n block, the last superrow is
    narrowed by ``rem = min(g, mb - superrow*g)`` and odd superrows snake along
    N.  Without ``rem`` the map is not a bijection whenever ``mb % g != 0``
    (v0: ``mb=9/10/12/15`` misses 24-56 tiles and reads A / writes C out of
    bounds); ``_assert_decode_bijection`` above is the machine check.
    """
    g = min(GROUP_M, mb)
    superrow = linear // (g * nbn)
    within = linear % (g * nbn)
    rem = T.min(g, mb - superrow * g)  # narrowed last superrow
    m_local = within % rem
    n_local = within // rem
    n_blk = T.if_then_else(superrow % 2 == 1, nbn - 1 - n_local, n_local)
    return superrow * g + m_local, n_blk


# --------------------------------------------------------------------------- #
# Kernel factory (DESIGN.md 3.3 pseudo code, one-to-one)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=64)
def _gemm_basic_kernel(m, n, k, trans_a, trans_b, dtype="float16"):
    """One specialization per ``(m, n, k, trans_a, trans_b, dtype)``."""
    if trans_a:
        raise NotImplementedError(
            "trans_a=True has no verified GM->L1 transpose path on this toolchain"
        )
    dtype = _dtype_name(dtype)
    if dtype not in _ITEMSIZE:
        raise ValueError(
            f"dtype must be one of {sorted(_ITEMSIZE)} (source contract fp16/bf16), "
            f"got {dtype!r}"
        )
    if m < 1:
        raise ValueError(f"m={m} < 1")
    itemsize = _ITEMSIZE[dtype]
    if n < 64:  # end-aligned N window premise (bn lower bound is 64)
        raise ValueError(f"n={n} < 64: the end-aligned N window requires n >= block_n")
    if k * itemsize < 4:  # source contract _narrow_k_row
        raise ValueError(f"k={k}: a K row must span >= 4 bytes (itemsize={itemsize})")
    a_shape = (m, k)
    b_shape = (n, k) if trans_b else (k, n)

    @functools.lru_cache(maxsize=16)
    def _kernel(block_m=128, block_n=256, block_k=64, num_stages=3):
        bm, bn, bk, st, num_blocks, _occ = _validated_config(
            m, n, k, itemsize, (block_m, block_n, block_k, num_stages)
        )
        grid = min(num_blocks, _CUBE_CORES)
        steps = -(-num_blocks // grid)
        mb, nbn = -(-m // bm), -(-n // bn)
        k_tiles = -(-k // bk)
        # Compile-time branch selectors: all three may be False (REVIEW B2).
        k_exact = k % bk == 0
        n_exact = n % bn == 0
        m_exact = m % bm == 0
        a0_versions = _l0_versions(bm, bk, itemsize)
        b0_versions = _l0_versions(bn, bk, itemsize)
        l2 = "NOTALLOC_CLEAN" if mb == 1 else None  # pure weight stream: keep L2 clean
        assert bm * bn * 4 <= L0C_CAP, f"L0C tile {bm * bn * 4} B exceeds {L0C_CAP} B"
        assert st * (bm * bk + bn * bk) * itemsize <= L1_CAP, "L1 tile set exceeds budget"
        _assert_decode_bijection(mb, nbn)

        @T.prim_func
        def main(
            a: T.Tensor(a_shape, dtype),
            b: T.Tensor(b_shape, dtype),
            c: T.Tensor((m, n), dtype),
        ):
            with T.Kernel(grid) as bx:
                a1 = T.alloc_l1((bm, bk), dtype)
                b1 = T.alloc_l1((bn, bk), dtype)
                a0 = T.alloc_l0a((bm, bk), dtype)
                b0 = T.alloc_l0b((bn, bk), dtype)
                acc = T.alloc_l0c((bm, bn), "float32")
                ub_f32 = T.alloc_shared((bm, bn // 2), "float32")
                ob = T.alloc_shared((bm, bn // 2), dtype)
                T.annotate_buffer_versions(
                    {a1: st, b1: st, a0: a0_versions, b0: b0_versions}
                )
                for it in T.serial(steps):
                    linear = it * grid + bx
                    if linear < num_blocks:
                        m_blk, n_blk = _decode(linear, mb, nbn)
                        m0 = m_blk * bm
                        # N tail: end-aligned full window (always full, always in [0,n))
                        n0 = n_blk * bn if n_exact else T.min(n_blk * bn, n - bn)
                        am = bm if m_exact else T.min(m - m0, bm)  # M tail: narrow
                        for ko in T.Pipelined(k_tiles, num_stages=st):
                            ks = ko * bk
                            if k_exact:  # main path: static extents
                                T.copy(a[m0 : m0 + am, ks : ks + bk], a1[:am, :])
                                if trans_b:
                                    T.copy(
                                        b[n0 : n0 + bn, ks : ks + bk],
                                        b1,
                                        l2_cache_ctrl=l2,
                                    )
                                else:
                                    T.copy(
                                        b[ks : ks + bk, n0 : n0 + bn],
                                        b1,
                                        transpose=True,
                                    )
                                T.copy(a1[:am, :], a0[:am, :])
                                T.copy(b1, b0)
                                T.gemm(
                                    a0[:am, :],
                                    b0,
                                    acc[:am, :],
                                    transpose_B=True,
                                    clear_accum=(ko == 0),
                                )
                            else:  # K tail: narrow extent (stale columns never enter MMA)
                                ak = T.min(k - ks, bk)
                                T.copy(a[m0 : m0 + am, ks : ks + ak], a1[:am, :ak])
                                if trans_b:
                                    T.copy(
                                        b[n0 : n0 + bn, ks : ks + ak],
                                        b1[:, :ak],
                                        l2_cache_ctrl=l2,
                                    )
                                else:
                                    T.copy(
                                        b[ks : ks + ak, n0 : n0 + bn],
                                        b1[:, :ak],
                                        transpose=True,
                                    )
                                T.copy(a1[:am, :ak], a0[:am, :ak])
                                T.copy(b1[:, :ak], b0[:, :ak])
                                T.gemm(
                                    a0[:am, :ak],
                                    b0[:, :ak],
                                    acc[:am, :],
                                    transpose_B=True,
                                    clear_accum=(ko == 0),
                                )
                        T.dual_copy(acc, ub_f32)  # L0C(f32) -> UB(f32), N split
                        with T.SimtVF(threads=128):
                            for i, j in T.Parallel(bm, bn // 2):
                                ob[i, j] = T.Cast(dtype, ub_f32[i, j])  # single cast
                        if m_exact:  # full window (N tail also lands here)
                            T.dual_copy(ob, c[m0 : m0 + bm, n0 : n0 + bn])
                        else:  # M tail: per-row guard (dual_copy store has no predicate)
                            for i in T.serial(bm):
                                if i < am:
                                    T.dual_copy(ob[i, :], c[m0 + i, n0 : n0 + bn])

        return tilelang.compile(main, target="ascend", out_idx=[-1])

    return _kernel


# --------------------------------------------------------------------------- #
# Golden reference (DESIGN.md 8.1) -- independent of the kernel
# --------------------------------------------------------------------------- #
def golden_gemm_basic(a, b, trans_a=False, trans_b=True, dtype="float16", chunk=8192):
    """``C = op(A) @ op(B)``, fp32 accumulation and one cast at the store.

    The only description used here is the source semantics (DESIGN.md 0.1):
    ``a`` is ``(m, k)`` and ``b`` is ``(n, k)`` (``trans_b=True``) or ``(k, n)``;
    ``C[m,n] = sum_k A[m,k]*B[n,k]`` accumulated in fp32 and cast once.  The N
    axis is walked in fixed chunks so that a large weight matrix is never
    materialised in fp32 as a whole; the per-element expression is unchanged
    (no tiling, no panel reorder and no split epilogue is reproduced).
    """
    dt = _DTYPES[_dtype_name(dtype)]
    a_f = a.float().t() if trans_a else a.float()  # (m, k)
    rows = int(a_f.shape[0])
    if trans_b:
        n = int(b.shape[0])
        out = torch.empty((rows, n), dtype=torch.float32)
        for j0 in range(0, n, chunk):
            out[:, j0 : j0 + chunk] = torch.matmul(a_f, b[j0 : j0 + chunk].float().t())
    else:
        n = int(b.shape[1])
        out = torch.empty((rows, n), dtype=torch.float32)
        for j0 in range(0, n, chunk):
            out[:, j0 : j0 + chunk] = torch.matmul(a_f, b[:, j0 : j0 + chunk].float())
    return out.to(dt)  # single cast


def golden_shared_expert(hidden, w_gate_up, w_down):
    """Op-level cross-check (DESIGN.md 8.1): two fp32 GEMMs, one cast per store.

    Not used as the function-level reference; it pins the composition Stage 5
    compares end to end: ``down(silu(gate) * up)`` where the gated activation is
    rounded to the input dtype before the down projection (the source
    ``_silu_mul_fused_kernel`` order, REVIEW N8).
    """
    ffn = int(w_down.shape[1])
    gate_up = hidden.float() @ w_gate_up.float().t()  # [T, 2S] fp32
    gate, up = gate_up[:, :ffn], gate_up[:, ffn:]
    act = (gate * torch.sigmoid(gate) * up).to(hidden.dtype)  # cast #1
    return (act.float() @ w_down.float().t()).to(hidden.dtype)  # cast #2



# =========================================================================
# Part 2 of 2 -- the gated activation (Vector/SIMD side of the same op)
# =========================================================================
# --------------------------------------------------------------------------- #
# Budgets and heuristics (DESIGN.md 3.3 / 5.2; Ascend950PR_9579 capacities)
# --------------------------------------------------------------------------- #
ITEMSIZE = {"float16": 2, "bfloat16": 2}
UB_BUDGET = 96 * 1024  # three tile buffers; usable UB is 221184 B
UB_USABLE = 221184  # CONST-950-ub-footprint-from-artifact (216 KiB, not 248 KiB)
DEFAULT_VECTOR_CORES = 56  # torch.npu.get_device_properties: vector_core_num
DMA_ROW_FLOOR = 512  # 1 KiB contiguous DMA row for 16-bit (DESIGN.md 5.2 R2)
BN_MIN = 64
THREADS = 128
# Default knobs == the frozen wrapper's ``_activation_config()`` (K9).
DEFAULT_ACTIVATION_CONFIG = {"block_m": 128, "block_n": 256}
_VECTOR_CORES = DEFAULT_VECTOR_CORES


def configure_vector_cores(n=None):
    """Inject the physical Vector core count (DESIGN.md 5.5).

    ``n`` given -> use it; ``None`` -> read ``torch.npu.get_device_properties``
    and fall back to the probe value 56.  Call it **before** the first build:
    the compilation caches are cleared so the occupancy rule is re-evaluated.
    """
    global _VECTOR_CORES
    if n is not None:
        _VECTOR_CORES = int(n)
    else:
        try:
            _VECTOR_CORES = int(
                torch.npu.get_device_properties(
                    torch.npu.current_device()
                ).vector_core_num
            )
        except Exception:  # no device / no torch_npu: keep the probe default
            _VECTOR_CORES = DEFAULT_VECTOR_CORES
    _silu_mul_fused_kernel.cache_clear()
    _build_cached.cache_clear()
    _compile.cache_clear()
    return _VECTOR_CORES


def _pow2_floor(x):
    """Largest power of two <= x (x >= 1)."""
    return 1 << (x.bit_length() - 1)


def _resolve_tile(M, N, hint_m, hint_n, dtype_str):
    """Return the ``(block_m, block_n)`` actually compiled for this shape.

    DESIGN.md 5.2 R0-R4 (function body identical to ``verify_config.py``):
    R0 dtype gate, R1 clamp to the real problem, R2 DMA row-width floor,
    R3 UB capacity (halve rows first, contiguity lives in ``bn``),
    R4 occupancy (every Vector core gets a tile).
    """
    if dtype_str not in ITEMSIZE:
        raise ValueError(f"dtype must be one of {tuple(ITEMSIZE)}, got {dtype_str!r}")
    itemsize = ITEMSIZE[dtype_str]
    if M <= 0 or N <= 0:
        raise ValueError(f"M and N must be > 0, got M={M}, N={N}")
    if hint_m <= 0 or hint_n <= 0:
        raise ValueError(f"block_m/block_n must be > 0, got {hint_m}/{hint_n}")

    bm = _pow2_floor(min(hint_m, M))
    bn = _pow2_floor(min(hint_n, N))
    if N >= DMA_ROW_FLOOR:
        bn = max(bn, DMA_ROW_FLOOR)

    def ub_bytes(a, b):
        return 3 * a * b * itemsize

    while ub_bytes(bm, bn) > UB_BUDGET and bm > 1:
        bm //= 2
    while ub_bytes(bm, bn) > UB_BUDGET and bn > BN_MIN:
        bn //= 2

    def grid(a, b):
        return math.ceil(M / a) * math.ceil(N / b)

    while grid(bm, bn) < _VECTOR_CORES and bm > 1:
        bm //= 2
    while grid(bm, bn) < _VECTOR_CORES and bn > BN_MIN:
        bn //= 2
    return bm, bn


def _threads_for(bm, bn):
    """VF thread domain: ``min(128, bm*bn)``, and it must divide the tile."""
    n = bm * bn
    t = min(THREADS, n)
    assert n % t == 0, f"tile {bm}x{bn} not divisible by {t} threads"
    return t


def _act(g32, u32, dtype_str, T):
    """Per-element activation; the spelling is fixed per storage dtype.

    float16 : (g*u) / (1 + exp(-g))     -- |g*u| <= 65504^2 = 4.29e9, no fp32 overflow.
    bfloat16: g * (1/(1+exp(-g))) * u   -- source spelling. A legal bf16 input can have
              exp(-g) = inf (|g| > 88.722839) and |g*u| > fp32 max at the same time; the
              reassociated form would then be inf/inf = NaN where the source gives +-0.
    """
    if dtype_str == "bfloat16":
        return g32 * (1.0 / (1.0 + T.exp(-g32))) * u32
    return (g32 * u32) / (1.0 + T.exp(-g32))


def _act_decode_py(bx, nbn):
    """Python mirror of the device tile decode ``bx -> (m_blk, n_blk)``."""
    return bx // nbn, bx % nbn


def _act_assert_decode_bijection(nbm, nbn):
    """Full enumeration of the tile map; run before every build (cheap).

    Criteria: every ``(m_blk, n_blk)`` of the ``nbm x nbn`` grid is reached
    exactly once.  A regression of the decode (e.g. a swizzle that is not a
    bijection) then fails at construction time instead of silently skipping a
    tile -- the failure mode has no runtime error.
    """
    total = nbm * nbn
    seen = set()
    for bx in range(total):
        m_blk, n_blk = _act_decode_py(bx, nbn)
        assert 0 <= m_blk < nbm, f"decode: m_blk={m_blk} outside [0,{nbm}) at bx={bx}"
        assert 0 <= n_blk < nbn, f"decode: n_blk={n_blk} outside [0,{nbn}) at bx={bx}"
        seen.add((m_blk, n_blk))
    assert len(seen) == total, (
        f"decode is not a bijection for (nbm={nbm}, nbn={nbn}): "
        f"{len(seen)} of {total} tiles reached"
    )


# --------------------------------------------------------------------------- #
# Kernel factory (DESIGN.md 3.3 pseudo code, one-to-one)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=16)
def _silu_mul_fused_kernel(M, N, dtype_str):
    """NPU factory: source entry signature; the callable takes (block_m, block_n)."""
    dtype_str = _dtype_name(dtype_str)
    if dtype_str not in ITEMSIZE:
        raise ValueError(
            f"dtype must be one of {sorted(ITEMSIZE)} (source contract fp16/bf16), "
            f"got {dtype_str!r}"
        )
    if M <= 0 or N <= 0:
        raise ValueError(f"M and N must be > 0, got M={M}, N={N}")
    return _build_cached(int(M), int(N), dtype_str)


@functools.lru_cache(maxsize=64)
def _build_cached(M, N, dtype_str):
    """Builder cache: one entry per ``(M, N, dtype_str)`` (source O1)."""

    def _func(block_m, block_n):
        return _compile(M, N, dtype_str, int(block_m), int(block_n))

    return _func


@functools.lru_cache(maxsize=64)
def _compile(M, N, dtype_str, hint_m, hint_n):
    """Resolve the tile, then build and compile the prim_func."""
    bm, bn = _resolve_tile(M, N, hint_m, hint_n, dtype_str)
    threads = _threads_for(bm, bn)
    nbn = math.ceil(N / bn)
    nbm = math.ceil(M / bm)
    grid = nbm * nbn
    exact = (M % bm == 0) and (N % bn == 0)
    _act_assert_decode_bijection(nbm, nbn)

    @T.prim_func
    def main(X: T.Tensor((M, 2 * N), dtype_str), Y: T.Tensor((M, N), dtype_str)):
        with T.Kernel(grid) as bx:
            g = T.alloc_shared((bm, bn), dtype_str)
            u = T.alloc_shared((bm, bn), dtype_str)
            o = T.alloc_shared((bm, bn), dtype_str)
            m0 = (bx // nbn) * bm
            n0 = (bx % nbn) * bn
            if exact:
                # Full blocks only: every extent is static, no per-element predicate.
                T.copy(X[m0 : m0 + bm, n0 : n0 + bn], g)
                T.copy(X[m0 : m0 + bm, N + n0 : N + n0 + bn], u)
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(bm, bn):
                        g32 = T.cast(g[i, j], "float32")
                        u32 = T.cast(u[i, j], "float32")
                        o[i, j] = T.cast(_act(g32, u32, dtype_str, T), dtype_str)
                T.copy(o, Y[m0 : m0 + bm, n0 : n0 + bn])
            else:
                if m0 + bm <= M and n0 + bn <= N:
                    # Compile-time static path for the full blocks of a tail shape.
                    T.copy(X[m0 : m0 + bm, n0 : n0 + bn], g)
                    T.copy(X[m0 : m0 + bm, N + n0 : N + n0 + bn], u)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(bm, bn):
                            g32 = T.cast(g[i, j], "float32")
                            u32 = T.cast(u[i, j], "float32")
                            o[i, j] = T.cast(_act(g32, u32, dtype_str, T), dtype_str)
                    T.copy(o, Y[m0 : m0 + bm, n0 : n0 + bn])
                else:
                    # Tail block: narrowed DMA extents; the write domain is the same
                    # narrowed region (a narrowed copy crops, it is not a predicate).
                    am = T.min(bm, M - m0)
                    an = T.min(bn, N - n0)
                    T.copy(X[m0 : m0 + am, n0 : n0 + an], g[:am, :an])
                    T.copy(X[m0 : m0 + am, N + n0 : N + n0 + an], u[:am, :an])
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(bm, bn):
                            if i < am and j < an:
                                g32 = T.cast(g[i, j], "float32")
                                u32 = T.cast(u[i, j], "float32")
                                o[i, j] = T.cast(
                                    _act(g32, u32, dtype_str, T), dtype_str
                                )
                    T.copy(o[:am, :an], Y[m0 : m0 + am, n0 : n0 + an])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )


# --------------------------------------------------------------------------- #
# Golden (independent: source semantics only, DESIGN.md 8.1)
# --------------------------------------------------------------------------- #
def golden_silu_mul(gate_up, N, dtype):
    """``out[t, j] = silu_fp32(gate_up[t, j]) * fp32(gate_up[t, j + N])``, one cast.

    Source semantics (DESIGN.md 0.1): deliberate use of ``torch.sigmoid`` on the
    fp32 promotion, i.e. NOT the kernel's reassociated fp16 spelling and NOT any
    tile / thread / UB concept.  Layout: gate half = low columns ``[0, N)``.
    """
    gate = gate_up[:, :N].to(torch.float32)
    up = gate_up[:, N:].to(torch.float32)
    return (gate * torch.sigmoid(gate) * up).to(_DTYPES[_dtype_name(dtype)])


def golden_silu_mul_f64(gate_up, N, dtype):
    """Ideal reference in fp64, rounded once (reporting only, not a gate)."""
    gate = gate_up[:, :N].to(torch.float64)
    up = gate_up[:, N:].to(torch.float64)
    return (gate * torch.sigmoid(gate) * up).to(_DTYPES[_dtype_name(dtype)])
