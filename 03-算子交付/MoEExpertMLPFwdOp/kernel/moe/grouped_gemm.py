"""Ascend grouped GEMM for the staged MoE expert projection, over every manifest layout.

One GEMM per expert over the rows its layout assigns it, accumulating in float32. The schedule
is the repository's m-grouped walk (``kernels/ascend/gemm/grouped.py``): a persistent grid takes
the next free tile and decodes its group from the device-side metadata, so no host reads the
layout. The five layouts the call spec defines are decoded here:

=============================  =======================================================
``contiguous`` tight psum       ``metadata[g]`` is the segment end; rows are packed
``contiguous`` tight per_row    ``metadata[r]`` is row ``r``'s expert; segments pack
``contiguous`` aligned psum     segments start on a multiple of ``alignment``
``contiguous`` aligned per_row  a tile holds one expert's aligned block
``masked``                      one ``max_m``-row slab per expert, ``metadata[g]`` valid
=============================  =======================================================

A bias or a fused gated activation runs in a second, Vector-only kernel
(:func:`_epilogue`). On Ascend 950 a ``T.copy`` from an L0C accumulator into UB delivers
nothing -- the probe this module was designed against read zeros back from it -- so the matrix
unit and the vector unit cannot share a UB staging buffer inside one kernel. The GEMM therefore
stores its float32 product and the epilogue reads it back. Fusing the two would need a fixpipe
form that leaves the accumulator readable, which no in-tree Ascend kernel does.
"""

import functools
from typing import ClassVar, Optional

import torch

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:  # pragma: no cover - the package imports without the runtime
    tilelang = None
    T = None

from tileops.kernels.ascend.gemm.grouped import _CONFIGS
from tileops.kernels.kernel_base import Entry, Kernel
from tileops.kernels.moe.call_spec import MGroupedGemmCall, MGroupedGemmFwdInterface

_SUPPORTED = (torch.float16, torch.bfloat16)
_ACTIVATIONS = ("silu_and_mul", "gelu_and_mul", "swigluoai")
# swigluoai reads b's gate and up rows interleaved (row 2j gate j, row 2j + 1 up j); the
# other two read them stacked (the gate rows, then the up rows).
_INTERLEAVED = ("swigluoai",)
_SWIGLUOAI_ALPHA = 1.702
_SWIGLUOAI_LIMIT = 7.0

_L1_BUDGET = 512 * 1024
_L0_BUDGET = 64 * 1024
_L0C_BUDGET = 256 * 1024
_BLOCKS = 28  # 950PR cube cores; 32 leaves a 4-block second wave
_VEC_BLOCKS = 56  # 950PR vector cores; the epilogue is a Vector-only kernel
_LANES = 512
_UB_BUDGET = 168 * 1024
_MIN_TILE_N = 64
_INV_SQRT2 = 0.7071067811865476


def _tile_n_for(n: int) -> int:
    """The widest N tile, preferring one that divides ``n`` exactly.

    A 256-wide tile leaves a narrow tail (64 of 256 columns at N=2880, 128 of 256 at
    N=5760). The tail costs a quarter or half of a full tile, and the persistent walk
    hands those cheap tiles to cores unevenly: at 28 cores the slowest core then owns
    more full tiles than the average, and the whole kernel waits on it. A tile that
    divides N makes every tile the same cost, so the only imbalance left is the
    one-tile wave remainder. Candidates step by 16, the MAD/atom width.
    """
    base = min(256, max(_MIN_TILE_N, 1 << max(0, (n - 1).bit_length())))
    # Only a *narrow* tail is worth removing. A half tile (N % 256 == 128) still gives
    # the round-robin cores a usable cheap unit; a quarter tile (64) is what turns into
    # the 1.05 max/avg and costs more than the extra N tile on the wide side.
    if base <= n and 0 < n % base < base // 2:
        for candidate in range(base, _MIN_TILE_N - 1, -16):
            if n % candidate == 0:
                return candidate
    return base


def _tile_plan(rows: int, experts: int, n: int, k: int, per_row: bool = False):
    """Pick a schedule geometry, or ``None`` when no legal tile exists for this K.

    A hand-tuned entry wins when this geometry has one. Otherwise derive a legal tile: the MAD
    depth is the widest that divides ``k``, and the L1 stage holds that many whole K slices.
    Returns ``(tile_m, tile_n, tile_k, mad_k, stages, blocks)``.
    """
    tuned = _CONFIGS.get((rows, experts, n, k, False, True))
    if tuned is not None:
        tile_m, tile_n, tile_k, stages, blocks = tuned
        return tile_m, tile_n, tile_k, 64, stages, blocks
    for mad_k in (64, 32, 16):
        if k % mad_k:
            continue
        tile_k = next(
            (
                candidate
                for candidate in (256, 128, 192, 64, 32, 16)
                if candidate % mad_k == 0 and k % candidate == 0
            ),
            None,
        )
        if tile_k is None:
            continue
        # M/N tails narrow to the live rows, so a bigger M tile is pure win on the
        # psum walk: fewer tiles means fewer weight reads (weights are read once
        # per tile) and fewer loop iterations, with no padding computed. The
        # per-row walk maps one expert per tile, so a 256-row tile can span the
        # alignment that bounds an expert's block; keep that layout on 128.
        tile_m = 128 if per_row else 256
        tile_n = _tile_n_for(n)
        stages = 2
        # One L1 stage holds both operands; two stages overlap the copy with the cube.
        if 2 * (tile_m + tile_n) * tile_k * stages > _L1_BUDGET:
            continue
        if 4 * tile_m * tile_n > _L0C_BUDGET:
            continue
        # Two L0 versions of each 16-bit operand.
        if 4 * max(tile_m, tile_n) * mad_k > _L0_BUDGET:
            continue
        return tile_m, tile_n, tile_k, mad_k, stages, _BLOCKS
    return None


def _epilogue_fits(n: int, out_n: int, dtype: torch.dtype, out_dtype: torch.dtype) -> bool:
    """Whether the row staging of the bias epilogue fits the UB budget."""
    return 4 * n + dtype.itemsize * n + out_dtype.itemsize * out_n <= _UB_BUDGET


@functools.lru_cache(maxsize=None)
def _gemm(
    rows: int,
    experts: int,
    n: int,
    k: int,
    dtype: str,
    out_dtype: str,
    plan: tuple,
    masked: bool,
    per_row: bool,
    tight: bool,
    alignment: int,
    max_m: int,
    meta_len: int,
) -> object:
    """Compile the layout walk for one geometry and its metadata form."""
    tile_m, tile_n, tile_k, mad_k, stages, blocks = plan
    n_tiles = -(-n // tile_n)
    k_tiles = -(-k // tile_k)
    slabs = -(-max_m // tile_m) if masked else 0
    if masked:
        total = experts * slabs * n_tiles
    elif per_row and not tight:
        total = -(-rows // tile_m) * n_tiles
    else:
        # One partial tile per group bounds the packed walks; a tile past the layout
        # decodes to no group and does nothing.
        total = (-(-rows // tile_m) + experts) * n_tiles
    # A binary search over the row ids needs this many halvings of `rows`.
    search_steps = max(1, rows.bit_length())

    @T.prim_func
    def main(
        A: T.Tensor((rows, k), dtype),
        B: T.Tensor((experts, n, k), dtype),
        Meta: T.Tensor((meta_len,), "int32"),
        Out: T.Tensor((rows, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            T.annotate_buffer_versions({a_l1: stages, b_l1: stages, a_l0: 2, b_l0: 2})
            tile = T.alloc_var("int32", init=bx)
            group = T.alloc_var("int32")
            row0 = T.alloc_var("int32")
            row_end = T.alloc_var("int32")
            seen = T.alloc_var("int32")
            tile_rows = T.alloc_var("int32")
            prev = T.alloc_var("int32")
            lo = T.alloc_var("int32")
            hi = T.alloc_var("int32")
            mid = T.alloc_var("int32")
            m_idx = T.alloc_var("int32")
            n_tile = T.alloc_var("int32")
            n_start = T.alloc_var("int32")
            cols = T.alloc_var("int32")
            live = T.alloc_var("int32")
            while tile < total:
                m_idx = tile // n_tiles
                n_tile = tile % n_tiles
                n_start = n_tile * tile_n
                cols = T.min(n - n_start, tile_n)
                group = -1
                if masked:
                    # ``a`` and ``out`` are the flattened (expert, max_m) slabs, so a tile's
                    # rows are offset by its own slab and bounded by the expert's count.
                    group = m_idx // slabs
                    row0 = group * max_m + (m_idx % slabs) * tile_m
                    row_end = group * max_m + T.min(Meta[group], max_m)
                elif per_row and not tight:
                    # Each expert's block is alignment-wide, and the tile divides the
                    # alignment, so one tile belongs to the expert its first row names.
                    row0 = m_idx * tile_m
                    group = Meta[row0]
                    row_end = T.min(row0 + tile_m, rows)
                else:
                    seen = 0
                    prev = 0
                    for gg in T.serial(experts):
                        if group < 0:
                            row0 = prev if tight else T.ceildiv(prev, alignment) * alignment
                            if per_row:
                                # The ids are sorted, so a group's end is the row count of
                                # the ids at or below it.
                                lo = 0
                                hi = rows
                                for _ in T.serial(search_steps):
                                    if lo < hi:
                                        mid = (lo + hi) // 2
                                        if Meta[mid] <= gg:
                                            lo = mid + 1
                                        else:
                                            hi = mid
                                row_end = lo
                            else:
                                row_end = Meta[gg]
                            tile_rows = T.ceildiv(T.max(row_end - row0, 0), tile_m)
                            if m_idx < seen + tile_rows:
                                group = gg
                                row0 = row0 + (m_idx - seen) * tile_m
                            seen = seen + tile_rows
                            prev = row_end
                if group >= 0:
                    live = T.min(row_end - row0, tile_m)
                    if live > 0:
                        T.assume(group >= 0 and group < experts)
                        T.assume(row0 >= 0 and row0 + live <= rows)
                        T.assume(n_start >= 0 and n_start + cols <= n)
                        for ki in T.Pipelined(k_tiles, num_stages=stages):
                            start = ki * tile_k
                            T.copy(
                                A[row0 : row0 + live, start : start + tile_k],
                                a_l1[0:live, 0:tile_k],
                            )
                            T.copy(
                                B[group, n_start : n_start + cols, start : start + tile_k],
                                b_l1[0:cols, 0:tile_k],
                            )
                            for m_slice in range(tile_k // mad_k):
                                k_slice = m_slice * mad_k
                                T.copy(
                                    a_l1[0:live, k_slice : k_slice + mad_k],
                                    a_l0[0:live, 0:mad_k],
                                )
                                T.copy(
                                    b_l1[0:cols, k_slice : k_slice + mad_k],
                                    b_l0[0:cols, 0:mad_k],
                                )
                                T.gemm(
                                    a_l0[0:live, 0:mad_k],
                                    b_l0[0:cols, 0:mad_k],
                                    acc[0:live, 0:cols],
                                    transpose_B=True,
                                    clear_accum=ki == 0 and m_slice == 0,
                                )
                        T.copy(
                            acc[0:live, 0:cols],
                            Out[row0 : row0 + live, n_start : n_start + cols],
                        )
                tile = tile + blocks

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


def _sigmoid(x):
    """``1 / (1 + exp(-x))`` in float32, with the exponent held inside float32's range."""
    e = T.exp(T.max(T.min(-x, T.float32(80.0)), T.float32(-80.0)))
    return T.float32(1.0) / (T.float32(1.0) + e)


def _activate(gate, up, activation: str):
    """The gated activation of one output column, in float32."""
    if activation == "silu_and_mul":
        return gate * _sigmoid(gate) * up
    if activation == "swigluoai":
        # As MoEGroupedGemmFwdOp defines it: the gate clamps high, up clamps both ways.
        limit = T.float32(_SWIGLUOAI_LIMIT)
        clamped_gate = T.min(gate, limit)
        clamped_up = T.max(T.min(up, limit), -limit)
        sig = _sigmoid(T.float32(_SWIGLUOAI_ALPHA) * clamped_gate)
        return (clamped_up + T.float32(1.0)) * clamped_gate * sig
    # gelu (the exact erf form) times up.
    return T.float32(0.5) * gate * (T.float32(1.0) + T.erf(gate * T.float32(_INV_SQRT2))) * up


@functools.lru_cache(maxsize=None)
def _epilogue(
    rows: int,
    experts: int,
    n: int,
    out_n: int,
    dtype: str,
    out_dtype: str,
    activation: str,
    masked: bool,
    per_row: bool,
    tight: bool,
    alignment: int,
    max_m: int,
    meta_len: int,
    blocks: int,
) -> object:
    """Compile the bias and gated-activation epilogue over the float32 product."""
    steps = max(1, -(-rows // blocks))
    # Upper-bound search over the per-expert cumulative end rows.
    expert_steps = max(1, experts.bit_length())

    @T.prim_func
    def main(
        Prod: T.Tensor((rows, n), "float32"),
        Bias: T.Tensor((experts, n), dtype),
        Meta: T.Tensor((meta_len,), "int32"),
        Out: T.Tensor((rows, out_n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            src = T.alloc_shared((n,), "float32")
            bias_ub = T.alloc_shared((n,), dtype)
            dst = T.alloc_shared((out_n,), out_dtype)
            group = T.alloc_var("int32")
            prev = T.alloc_var("int32")
            start = T.alloc_var("int32")
            lo = T.alloc_var("int32")
            hi = T.alloc_var("int32")
            mid = T.alloc_var("int32")
            prev_group = T.alloc_var("int32")
            prev_group = -2
            for step in T.serial(steps):
                row = step * blocks + bx
                if row < rows:
                    group = -1
                    if masked:
                        group = row // max_m
                        if row - group * max_m >= Meta[group]:
                            group = -1
                    elif per_row:
                        group = Meta[row]
                        if group >= experts:
                            group = -1
                    else:
                        # Meta holds the cumulative end row per expert, so the expert of a
                        # row is the upper bound of ``row`` in Meta. A binary search visits
                        # log2(experts) entries instead of scanning all experts per row;
                        # the linear scan was the epilogue's scalar bottleneck.
                        lo = 0
                        hi = experts
                        for _ in T.serial(expert_steps):
                            if lo < hi:
                                mid = (lo + hi) // 2
                                if Meta[mid] <= row:
                                    lo = mid + 1
                                else:
                                    hi = mid
                        if lo < experts:
                            start = 0 if lo == 0 else Meta[lo - 1]
                            if not tight:
                                start = T.ceildiv(start, alignment) * alignment
                            if row >= start:
                                group = lo
                    if group >= 0:
                        T.copy(Prod[row, :], src[:n])
                        # Rows of one expert are contiguous in the packed layout, so a
                        # block revisits one expert for many steps. Copying its bias row
                        # on every step repeats the same 8 KB read; keep the staged row
                        # until the expert actually changes.
                        if group != prev_group:
                            T.copy(Bias[group, :], bias_ub[:n])
                            prev_group = group
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimtVF(threads=min(_LANES, out_n)):
                            for j in T.Parallel(out_n):
                                if activation == "":
                                    dst[j] = T.cast(
                                        src[j] + T.cast(bias_ub[j], "float32"), out_dtype
                                    )
                                else:
                                    gate_col = 2 * j if activation in _INTERLEAVED else j
                                    up_col = (
                                        gate_col + 1 if activation in _INTERLEAVED else (out_n + j)
                                    )
                                    gate = src[gate_col] + T.cast(bias_ub[gate_col], "float32")
                                    up = src[up_col] + T.cast(bias_ub[up_col], "float32")
                                    dst[j] = T.cast(_activate(gate, up, activation), out_dtype)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(dst[:out_n], Out[row, :])

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


_SIMD_STAGE_BUDGET = 100 * 1024
_SIMD_UB_BUDGET = 200 * 1024


def _simd_row_tile(n: int, out_n: int, itemsize: int, out_itemsize: int) -> int:
    """Rows of float32 product one SIMD stage may hold, capped by the 100 KiB rule.

    One stage is the source rows, the expert's staged bias (raw and float32) and the
    output rows; two Pipelined stages would double the source rows. Keeping one stage
    at or under 100 KiB leaves the double-buffered peak far below the 216 KiB UB wall.
    """
    npad = -(-n // 128) * 128
    for rows in range(8, 0, -1):
        need = rows * n * 4 + npad * (4 + itemsize) + rows * out_n * out_itemsize
        if need <= _SIMD_STAGE_BUDGET:
            return rows
    return 1


def _simd_epilogue_fits(n: int, out_n: int, itemsize: int, out_itemsize: int) -> bool:
    npad = -(-n // 128) * 128
    need = n * 4 + npad * (4 + itemsize) + out_n * out_itemsize
    return need <= _SIMD_UB_BUDGET


@functools.lru_cache(maxsize=None)
def _epilogue_simd(
    rows: int,
    experts: int,
    n: int,
    out_n: int,
    dtype: str,
    out_dtype: str,
    prod_dtype: str,
    activation: str,
    has_bias: bool,
    blocks: int,
) -> object:
    """Bias and gated activation over the float32 product with native SIMD on the vector unit.

    The epilogue is a Vector-only kernel, so it runs on all 56 vector cores, each on one
    contiguous span of rows. A span is walked in tiles of ``row_tile`` rows; the product
    and the output move as one contiguous DMA per tile instead of one per row, and the
    vector body runs once per tile, so the MTE2 pipe has real work in flight and the loop
    is not fenced after each row.

    Without a bias the epilogue is row-local, so it reads no metadata at all and the tile
    loop is a two-stage ``T.Pipelined``: tile ``i + 1`` loads while tile ``i`` computes.
    With a bias the tile is cut at expert boundaries and the expert's row is staged once
    per tile, which keeps a data-dependent bias load out of the pipelined stage.

    ``activation`` is ``""`` (bias only), ``silu_and_mul`` (stacked gate||up) or
    ``swigluoai`` (interleaved). ``has_bias=False`` reads no ``Meta`` entry.
    """
    expert_steps = max(1, experts.bit_length())
    row_tile = _simd_row_tile(n, out_n, 2, 2 if out_dtype != "float32" else 4)
    if rows < blocks * 8:
        # Few rows per core: a multi-row tile would leave whole cores idle, so fall
        # back to one row a tile (the strides are still contiguous, not strided).
        row_tile = 1
    npad = -(-n // 128) * 128
    total_tiles = -(-rows // row_tile)
    base_tiles = total_tiles // blocks
    extra = total_tiles % blocks
    chunks = -(-out_n // 64)
    nloops = npad // 128
    interleaved = activation == "swigluoai"

    @T.macro
    def act_tile(src, dst, nrows):
        with T.SimdVF():
            m32 = T.simd.pset(32)
            for r in range(row_tile):
                if r < nrows:
                    for c in range(chunks):
                        col = c * 64
                        if activation == "":
                            if prod_dtype == "float32":
                                val = T.simd.vld(src[r, col])
                            else:
                                p = T.simd.vld(src[r, col])
                                ev = T.simd.vcvt(p, "float32", part=0)
                                od = T.simd.vcvt(p, "float32", part=1)
                                val, _unused = T.simd.vintlv(ev, od)
                        else:
                            if interleaved:
                                gate, up = T.simd.vld2(src[r, 2 * col], "DINTLV_B32")
                            else:
                                if prod_dtype == "float32":
                                    gate = T.simd.vld(src[r, col])
                                    up = T.simd.vld(src[r, out_n + col])
                                else:
                                    gp = T.simd.vld(src[r, col])
                                    gev = T.simd.vcvt(gp, "float32", part=0)
                                    god = T.simd.vcvt(gp, "float32", part=1)
                                    gate, _unused_g = T.simd.vintlv(gev, god)
                                    upp = T.simd.vld(src[r, out_n + col])
                                    uev = T.simd.vcvt(upp, "float32", part=0)
                                    uod = T.simd.vcvt(upp, "float32", part=1)
                                    up, _unused_u = T.simd.vintlv(uev, uod)
                            if activation == "silu_and_mul":
                                e = T.simd.vexp(
                                    T.simd.vmuls(gate, T.float32(-1.0), m32), m32)
                                sig = T.simd.vdiv(
                                    T.simd.vdup(T.float32(1.0), "float32"),
                                    T.simd.vadds(e, T.float32(1.0), m32), m32)
                                val = T.simd.vmul(T.simd.vmul(gate, sig, m32), up, m32)
                            else:
                                limit = T.simd.vdup(T.float32(_SWIGLUOAI_LIMIT), "float32")
                                cg = T.simd.vmin(gate, limit, m32)
                                cu = T.simd.vmin(
                                    T.simd.vmax(
                                        up,
                                        T.simd.vdup(
                                            T.float32(-_SWIGLUOAI_LIMIT), "float32"), m32),
                                    limit, m32)
                                e = T.simd.vexp(
                                    T.simd.vmuls(cg, T.float32(-_SWIGLUOAI_ALPHA), m32), m32)
                                sig = T.simd.vdiv(
                                    T.simd.vdup(T.float32(1.0), "float32"),
                                    T.simd.vadds(e, T.float32(1.0), m32), m32)
                                val = T.simd.vmul(
                                    T.simd.vmul(
                                        T.simd.vadds(cu, T.float32(1.0), m32), cg, m32),
                                    sig, m32)
                        if out_dtype == "float32":
                            T.simd.vsts(dst[r, col], val, m32)
                        else:
                            # Narrowing writes one b16 into the low half of each b32 lane;
                            # PK_B32 packs those halves into 64 consecutive b16 elements.
                            # A plain NORM store with a PAT_VL64 mask would leave every
                            # other output element zero.
                            outv = T.simd.vcvt(val, out_dtype, m32, sat=False)
                            T.simd.vsts(dst[r, col], outv, m32, dist="PK_B32")

    @T.macro
    def act_tile_bias(src, dst, bias_f32, nrows):
        with T.SimdVF():
            m32 = T.simd.pset(32)
            for r in range(row_tile):
                if r < nrows:
                    for c in range(chunks):
                        col = c * 64
                        if activation == "":
                            if prod_dtype == "float32":
                                sv = T.simd.vld(src[r, col])
                            else:
                                p = T.simd.vld(src[r, col])
                                ev = T.simd.vcvt(p, "float32", part=0)
                                od = T.simd.vcvt(p, "float32", part=1)
                                sv, _unused = T.simd.vintlv(ev, od)
                            val = T.simd.vadd(sv, T.simd.vld(bias_f32[col]), m32)
                        else:
                            if interleaved:
                                if prod_dtype == "float32":
                                    gate, up = T.simd.vld2(src[r, 2 * col], "DINTLV_B32")
                                else:
                                    p = T.simd.vld(src[r, 2 * col])
                                    gate = T.simd.vcvt(p, "float32", part=0)
                                    up = T.simd.vcvt(p, "float32", part=1)
                                bgate, bup = T.simd.vld2(bias_f32[2 * col], "DINTLV_B32")
                            else:
                                if prod_dtype == "float32":
                                    gate = T.simd.vld(src[r, col])
                                    up = T.simd.vld(src[r, out_n + col])
                                else:
                                    gp = T.simd.vld(src[r, col])
                                    gev = T.simd.vcvt(gp, "float32", part=0)
                                    god = T.simd.vcvt(gp, "float32", part=1)
                                    gate, _unused_g = T.simd.vintlv(gev, god)
                                    upp = T.simd.vld(src[r, out_n + col])
                                    uev = T.simd.vcvt(upp, "float32", part=0)
                                    uod = T.simd.vcvt(upp, "float32", part=1)
                                    up, _unused_u = T.simd.vintlv(uev, uod)
                                bgate = T.simd.vld(bias_f32[col])
                                bup = T.simd.vld(bias_f32[out_n + col])
                            gate = T.simd.vadd(gate, bgate, m32)
                            up = T.simd.vadd(up, bup, m32)
                            if activation == "silu_and_mul":
                                e = T.simd.vexp(
                                    T.simd.vmuls(gate, T.float32(-1.0), m32), m32)
                                sig = T.simd.vdiv(
                                    T.simd.vdup(T.float32(1.0), "float32"),
                                    T.simd.vadds(e, T.float32(1.0), m32), m32)
                                val = T.simd.vmul(T.simd.vmul(gate, sig, m32), up, m32)
                            else:
                                limit = T.simd.vdup(T.float32(_SWIGLUOAI_LIMIT), "float32")
                                cg = T.simd.vmin(gate, limit, m32)
                                cu = T.simd.vmin(
                                    T.simd.vmax(
                                        up,
                                        T.simd.vdup(
                                            T.float32(-_SWIGLUOAI_LIMIT), "float32"), m32),
                                    limit, m32)
                                e = T.simd.vexp(
                                    T.simd.vmuls(cg, T.float32(-_SWIGLUOAI_ALPHA), m32), m32)
                                sig = T.simd.vdiv(
                                    T.simd.vdup(T.float32(1.0), "float32"),
                                    T.simd.vadds(e, T.float32(1.0), m32), m32)
                                val = T.simd.vmul(
                                    T.simd.vmul(
                                        T.simd.vadds(cu, T.float32(1.0), m32), cg, m32),
                                    sig, m32)
                        if out_dtype == "float32":
                            T.simd.vsts(dst[r, col], val, m32)
                        else:
                            # Narrowing writes one b16 into the low half of each b32 lane;
                            # PK_B32 packs those halves into 64 consecutive b16 elements.
                            # A plain NORM store with a PAT_VL64 mask would leave every
                            # other output element zero.
                            outv = T.simd.vcvt(val, out_dtype, m32, sat=False)
                            T.simd.vsts(dst[r, col], outv, m32, dist="PK_B32")

    @T.prim_func
    def main(
        Prod: T.Tensor((rows, n), prod_dtype),
        Bias: T.Tensor((experts, n), dtype),
        Meta: T.Tensor((experts,), "int32"),
        Out: T.Tensor((rows, out_n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            src = T.alloc_shared((row_tile, n), prod_dtype)
            dst = T.alloc_shared((row_tile, out_n), out_dtype)
            if has_bias:
                bias_raw = T.alloc_shared((npad,), dtype)
                bias_f32 = T.alloc_shared((npad,), "float32")
            # Balanced contiguous tile partition: the first ``extra`` cores own one more
            # tile, so the slowest core is at most one tile ahead of the average, and a
            # core's rows stay contiguous for the DMA.
            first = T.alloc_var("int32", init=0)
            mine = T.alloc_var("int32", init=base_tiles)
            row = T.alloc_var("int32", init=0)
            end = T.alloc_var("int32")
            if bx < extra:
                mine = base_tiles + 1
            first = bx * base_tiles + T.min(bx, extra)
            row = first * row_tile
            end = T.min(rows, (first + mine) * row_tile)

            if not has_bias:
                T.annotate_buffer_versions({src: 2, dst: 2})
                for step in T.Pipelined(mine, num_stages=2,
                                        annotations={"enable_offset": True}):
                    tile_row = row + step * row_tile
                    nrows = T.min(row_tile, rows - tile_row)
                    with T.Stage(0):
                        T.copy(Prod[tile_row : tile_row + nrows, :], src[0:nrows, :])
                    with T.Stage(1):
                        act_tile(src, dst, nrows)
                        T.copy(dst[0:nrows, :], Out[tile_row : tile_row + nrows, :])
            else:
                group = T.alloc_var("int32")
                prev_group = T.alloc_var("int32", init=-2)
                lo = T.alloc_var("int32")
                hi = T.alloc_var("int32")
                mid = T.alloc_var("int32")
                g_end = T.alloc_var("int32")
                nrows = T.alloc_var("int32")
                while row < end:
                    # The expert of a row is the upper bound of the row in the cumulative
                    # ends, once per tile instead of once per row.
                    lo = 0
                    hi = experts
                    for _ in T.serial(expert_steps):
                        if lo < hi:
                            mid = (lo + hi) // 2
                            if Meta[mid] <= row:
                                lo = mid + 1
                            else:
                                hi = mid
                    group = lo
                    g_end = Meta[group]
                    nrows = T.min(T.min(row_tile, g_end - row), end - row)
                    if group != prev_group:
                        T.copy(Bias[group, :], bias_raw[:n])
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            for c in range(nloops):
                                packed = T.simd.vld(bias_raw[c * 128])
                                # Widening splits the 128 lanes into even/odd, not
                                # low/high; vintlv restores the contiguous order (the
                                # norm kernels use the same idiom).
                                ev = T.simd.vcvt(packed, "float32", part=0)
                                od = T.simd.vcvt(packed, "float32", part=1)
                                blo, bhi = T.simd.vintlv(ev, od)
                                T.simd.vsts(bias_f32[c * 128], blo, m32)
                                T.simd.vsts(bias_f32[c * 128 + 64], bhi, m32)
                        prev_group = group
                    T.copy(Prod[row : row + nrows, :], src[0:nrows, :])
                    act_tile_bias(src, dst, bias_f32, nrows)
                    T.copy(dst[0:nrows, :], Out[row : row + nrows, :])
                    row = row + nrows

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False})


_FUSED_UB_BUDGET = 208 * 1024


def _fused_down_fits(tile_m: int, tile_n: int, n: int, itemsize: int,
                     out_itemsize: int) -> bool:
    """UB for the Down fuse: per-AIV half of the L0C tile, the staged bias, the out tile."""
    half = tile_m // 2
    npad = -(-n // 128) * 128
    need = half * tile_n * 4 + half * tile_n * out_itemsize + n * itemsize + npad * 4
    return need <= _FUSED_UB_BUDGET


@functools.lru_cache(maxsize=None)
def _gemm_bias_fused(
    rows: int,
    experts: int,
    n: int,
    k: int,
    dtype: str,
    out_dtype: str,
    plan: tuple,
    meta_len: int,
    fuse_tile_m: int = 0,
) -> object:
    """Tight-psum grouped GEMM whose L0C tile goes straight through a Vector bias add.

    The matrix unit keeps the repository's persistent m-grouped walk. Instead of draining
    the accumulator to a float32 product in GM, a tile is handed to the two Vector cores
    with ``T.dual_copy`` (hardware fixpipe, M-split): AIV ``sid`` receives L0C rows
    ``[sid * tile_m/2, (sid + 1) * tile_m/2)`` in its own UB. The vector side adds the
    expert's bias and writes the final output, so the product never reaches HBM and no
    second kernel is launched.

    The copy always drains the whole ``[tile_m, tile_n]`` allocation: the fixpipe splits
    the allocation, not the dynamic live region. Rows past ``live`` are stale L0C rows and
    are masked off by ``valid``.
    """
    plan_m, tile_n, tile_k, mad_k, stages, blocks = plan
    # A sliced-M MAD leaves an L0C tile that the dual-destination fixpipe cannot drain
    # as ND (only the first 16 columns of each row survive). The fused path therefore
    # computes a whole tile_m and pads the A rows; pick 128 when the experts are that
    # shallow so the padding is not wasted MAC.
    # Default keeps the R19 rule. FusedMoEExperts passes 256 when the routed
    # metadata actually exceeded 128 rows for some expert, so random prefill does
    # not spill into a second m_tile while uniform 128-row calls stay at 128.
    tile_m = fuse_tile_m or (128 if rows // experts <= 128 else 256)
    if tile_m != plan_m and 2 * (tile_m + tile_n) * tile_k * stages > _L1_BUDGET:
        tile_m = plan_m
    if tile_m % 32 or tile_n % 16 or n % tile_n or k % tile_k or tile_k % mad_k:
        raise ValueError("fused down needs a whole rectangular tile")
    n_tiles = n // tile_n
    k_tiles = k // tile_k
    total = (-(-rows // tile_m) + experts) * n_tiles
    half = tile_m // 2
    npad = -(-n // 128) * 128
    nloops = npad // 128
    chunks = tile_n // 64
    tail = tile_n % 64

    @T.prim_func
    def main(
        A: T.Tensor((rows, k), dtype),
        B: T.Tensor((experts, n, k), dtype),
        Meta: T.Tensor((meta_len,), "int32"),
        Bias: T.Tensor((experts, n), dtype),
        Out: T.Tensor((rows, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            ub = T.alloc_shared((half, tile_n), "float32")
            out_ub = T.alloc_shared((half, tile_n), out_dtype)
            bias_raw = T.alloc_shared((n,), dtype)
            bias_f32 = T.alloc_shared((npad,), "float32")
            T.annotate_buffer_versions({a_l1: stages, b_l1: stages, a_l0: 2, b_l0: 2})
            tile = T.alloc_var("int32", init=bx)
            group = T.alloc_var("int32")
            row0 = T.alloc_var("int32")
            row_end = T.alloc_var("int32")
            seen = T.alloc_var("int32")
            tile_rows = T.alloc_var("int32")
            prev = T.alloc_var("int32")
            m_idx = T.alloc_var("int32")
            n_tile = T.alloc_var("int32")
            n_start = T.alloc_var("int32")
            live = T.alloc_var("int32")
            valid = T.alloc_var("int32")
            prev_group = T.alloc_var("int32", init=-2)
            while tile < total:
                m_idx = tile // n_tiles
                n_tile = tile % n_tiles
                n_start = n_tile * tile_n
                group = -1
                seen = 0
                prev = 0
                for gg in T.serial(experts):
                    if group < 0:
                        row0 = prev
                        row_end = Meta[gg]
                        tile_rows = T.ceildiv(T.max(row_end - row0, 0), tile_m)
                        if m_idx < seen + tile_rows:
                            group = gg
                            row0 = row0 + (m_idx - seen) * tile_m
                        seen = seen + tile_rows
                        prev = row_end
                if group >= 0:
                    live = T.min(row_end - row0, tile_m)
                    if live > 0:
                        T.assume(group >= 0 and group < experts)
                        T.assume(row0 >= 0 and row0 + live <= rows)
                        T.assume(n_start >= 0 and n_start + tile_n <= n)
                        # Fill the whole tile: rows past ``live`` are A rows of the next
                        # expert (or stale L1 on the last tile) and are never stored.
                        avail = T.min(tile_m, rows - row0)
                        for ki in T.Pipelined(k_tiles, num_stages=stages):
                            start = ki * tile_k
                            T.copy(
                                A[row0 : row0 + avail, start : start + tile_k],
                                a_l1[0:avail, 0:tile_k],
                            )
                            T.copy(
                                B[group, n_start : n_start + tile_n, start : start + tile_k],
                                b_l1[0:tile_n, 0:tile_k],
                            )
                            for m_slice in range(tile_k // mad_k):
                                k_slice = m_slice * mad_k
                                T.copy(
                                    a_l1[0:tile_m, k_slice : k_slice + mad_k],
                                    a_l0[0:tile_m, 0:mad_k],
                                )
                                T.copy(
                                    b_l1[0:tile_n, k_slice : k_slice + mad_k],
                                    b_l0[0:tile_n, 0:mad_k],
                                )
                                T.gemm(
                                    a_l0[0:tile_m, 0:mad_k],
                                    b_l0[0:tile_n, 0:mad_k],
                                    acc[0:tile_m, 0:tile_n],
                                    transpose_B=True,
                                    clear_accum=ki == 0 and m_slice == 0,
                                )
                        # AIV sid owns L0C rows [sid*half, (sid+1)*half); rows past the
                        # live count are stale and are masked by ``valid``.
                        valid = T.max(0, T.min(half, live - sid * half))
                        T.dual_copy(acc, ub)
                        if group != prev_group:
                            T.copy(Bias[group, :], bias_raw[:n])
                            with T.SimdVF():
                                m32 = T.simd.pset(32)
                                for c in range(nloops):
                                    packed = T.simd.vld(bias_raw[c * 128])
                                    ev = T.simd.vcvt(packed, "float32", part=0)
                                    od = T.simd.vcvt(packed, "float32", part=1)
                                    blo, bhi = T.simd.vintlv(ev, od)
                                    T.simd.vsts(bias_f32[c * 128], blo, m32)
                                    T.simd.vsts(bias_f32[c * 128 + 64], bhi, m32)
                            prev_group = group
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            tmask = (
                                T.simd.update_mask(tail, 32) if tail else m32
                            )
                            for r in range(half):
                                if r < valid:
                                    for c in range(chunks):
                                        col = c * 64
                                        v = T.simd.vadd(
                                            T.simd.vld(ub[r, col]),
                                            T.simd.vld(bias_f32[n_start + col]),
                                            m32,
                                        )
                                        if out_dtype == "float32":
                                            T.simd.vsts(out_ub[r, col], v, m32)
                                        else:
                                            T.simd.vsts(
                                                out_ub[r, col],
                                                T.simd.vcvt(v, out_dtype, m32, sat=False),
                                                m32,
                                                dist="PK_B32",
                                            )
                                    if tail:
                                        col = chunks * 64
                                        v = T.simd.vadd(
                                            T.simd.vld(ub[r, col]),
                                            T.simd.vld(bias_f32[n_start + col]),
                                            m32,
                                        )
                                        if out_dtype == "float32":
                                            T.simd.vsts(out_ub[r, col], v, tmask)
                                        else:
                                            T.simd.vsts(
                                                out_ub[r, col],
                                                T.simd.vcvt(v, out_dtype, m32, sat=False),
                                                tmask,
                                                dist="PK_B32",
                                                extent=tail,
                                            )
                        T.copy(
                            out_ub[0:valid, 0:tile_n],
                            Out[row0 + sid * half : row0 + sid * half + valid,
                                n_start : n_start + tile_n],
                        )
                tile = tile + blocks

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=None)
def _gemm_post_fused(
    rows: int,
    experts: int,
    n: int,
    k: int,
    dtype: str,
    out_dtype: str,
    plan: tuple,
    meta_len: int,
    has_bias: bool,
    top_k: int,
    scaling: float,
) -> object:
    """Tight-psum grouped GEMM whose L0C tile goes straight through a Vector bias add.

    The matrix unit keeps the repository's persistent m-grouped walk. Instead of draining
    the accumulator to a float32 product in GM, a tile is handed to the two Vector cores
    with ``T.dual_copy`` (hardware fixpipe, M-split): AIV ``sid`` receives L0C rows
    ``[sid * tile_m/2, (sid + 1) * tile_m/2)`` in its own UB. The vector side adds the
    expert's bias and writes the final output, so the product never reaches HBM and no
    second kernel is launched.

    The copy always drains the whole ``[tile_m, tile_n]`` allocation: the fixpipe splits
    the allocation, not the dynamic live region. Rows past ``live`` are stale L0C rows and
    are masked off by ``valid``.
    """
    plan_m, tile_n, tile_k, mad_k, stages, blocks = plan
    # A sliced-M MAD leaves an L0C tile that the dual-destination fixpipe cannot drain
    # as ND (only the first 16 columns of each row survive). The fused path therefore
    # computes a whole tile_m and pads the A rows; pick 128 when the experts are that
    # shallow so the padding is not wasted MAC.
    tile_m = 128 if rows // experts <= 128 else 256
    if tile_m != plan_m and 2 * (tile_m + tile_n) * tile_k * stages > _L1_BUDGET:
        tile_m = plan_m
    if tile_m % 32 or tile_n % 16 or n % tile_n or k % tile_k or tile_k % mad_k:
        raise ValueError("fused down needs a whole rectangular tile")
    n_tiles = n // tile_n
    k_tiles = k // tile_k
    num_tokens = rows // top_k
    total = (-(-rows // tile_m) + experts) * n_tiles
    half = tile_m // 2
    npad = -(-n // 128) * 128
    nloops = npad // 128
    chunks = tile_n // 64
    tail = tile_n % 64

    @T.prim_func
    def main(
        A: T.Tensor((rows, k), dtype),
        B: T.Tensor((experts, n, k), dtype),
        Meta: T.Tensor((meta_len,), "int32"),
        Bias: T.Tensor((experts, n), dtype),
        RowToRoute: T.Tensor((rows,), "int32"),
        Weights: T.Tensor((num_tokens, top_k), "float32"),
        Out: T.Tensor((num_tokens, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((tile_n, mad_k), dtype)
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            ub = T.alloc_shared((half, tile_n), "float32")
            out_ub = T.alloc_shared((half, tile_n), out_dtype)
            tok_ub = T.alloc_shared((half,), "int32")
            w_ub = T.alloc_shared((half,), "float32")
            if has_bias:
                bias_raw = T.alloc_shared((n,), dtype)
                bias_f32 = T.alloc_shared((npad,), "float32")
            T.annotate_buffer_versions({a_l1: stages, b_l1: stages, a_l0: 2, b_l0: 2})
            tile = T.alloc_var("int32", init=bx)
            group = T.alloc_var("int32")
            row0 = T.alloc_var("int32")
            row_end = T.alloc_var("int32")
            seen = T.alloc_var("int32")
            tile_rows = T.alloc_var("int32")
            prev = T.alloc_var("int32")
            m_idx = T.alloc_var("int32")
            n_tile = T.alloc_var("int32")
            n_start = T.alloc_var("int32")
            live = T.alloc_var("int32")
            valid = T.alloc_var("int32")
            prev_group = T.alloc_var("int32", init=-2)
            while tile < total:
                m_idx = tile // n_tiles
                n_tile = tile % n_tiles
                n_start = n_tile * tile_n
                group = -1
                seen = 0
                prev = 0
                for gg in T.serial(experts):
                    if group < 0:
                        row0 = prev
                        row_end = Meta[gg]
                        tile_rows = T.ceildiv(T.max(row_end - row0, 0), tile_m)
                        if m_idx < seen + tile_rows:
                            group = gg
                            row0 = row0 + (m_idx - seen) * tile_m
                        seen = seen + tile_rows
                        prev = row_end
                if group >= 0:
                    live = T.min(row_end - row0, tile_m)
                    if live > 0:
                        T.assume(group >= 0 and group < experts)
                        T.assume(row0 >= 0 and row0 + live <= rows)
                        T.assume(n_start >= 0 and n_start + tile_n <= n)
                        # Fill the whole tile: rows past ``live`` are A rows of the next
                        # expert (or stale L1 on the last tile) and are never stored.
                        avail = T.min(tile_m, rows - row0)
                        for ki in T.Pipelined(k_tiles, num_stages=stages):
                            start = ki * tile_k
                            T.copy(
                                A[row0 : row0 + avail, start : start + tile_k],
                                a_l1[0:avail, 0:tile_k],
                            )
                            T.copy(
                                B[group, n_start : n_start + tile_n, start : start + tile_k],
                                b_l1[0:tile_n, 0:tile_k],
                            )
                            for m_slice in range(tile_k // mad_k):
                                k_slice = m_slice * mad_k
                                T.copy(
                                    a_l1[0:tile_m, k_slice : k_slice + mad_k],
                                    a_l0[0:tile_m, 0:mad_k],
                                )
                                T.copy(
                                    b_l1[0:tile_n, k_slice : k_slice + mad_k],
                                    b_l0[0:tile_n, 0:mad_k],
                                )
                                T.gemm(
                                    a_l0[0:tile_m, 0:mad_k],
                                    b_l0[0:tile_n, 0:mad_k],
                                    acc[0:tile_m, 0:tile_n],
                                    transpose_B=True,
                                    clear_accum=ki == 0 and m_slice == 0,
                                )
                        # AIV sid owns L0C rows [sid*half, (sid+1)*half); rows past the
                        # live count are stale and are masked by ``valid``.
                        valid = T.max(0, T.min(half, live - sid * half))
                        T.dual_copy(acc, ub)
                        if has_bias:
                            if group != prev_group:
                                T.copy(Bias[group, :], bias_raw[:n])
                                with T.SimdVF():
                                    m32 = T.simd.pset(32)
                                    for c in range(nloops):
                                        packed = T.simd.vld(bias_raw[c * 128])
                                        ev = T.simd.vcvt(packed, "float32", part=0)
                                        od = T.simd.vcvt(packed, "float32", part=1)
                                        blo, bhi = T.simd.vintlv(ev, od)
                                        T.simd.vsts(bias_f32[c * 128], blo, m32)
                                        T.simd.vsts(bias_f32[c * 128 + 64], bhi, m32)
                                prev_group = group
                            for r in T.serial(half):
                                if r < valid:
                                    tok_ub[r] = RowToRoute[row0 + sid * half + r] // top_k
                                    w_ub[r] = (
                                        Weights[tok_ub[r], RowToRoute[row0 + sid * half + r] % top_k]
                                        * T.float32(scaling)
                                    )
                        else:
                            for r in T.serial(half):
                                if r < valid:
                                    tok_ub[r] = RowToRoute[row0 + sid * half + r] // top_k
                                    w_ub[r] = (
                                        Weights[tok_ub[r], RowToRoute[row0 + sid * half + r] % top_k]
                                        * T.float32(scaling)
                                    )
                        with T.SimdVF():
                            m32 = T.simd.pset(32)
                            tmask = (
                                T.simd.update_mask(tail, 32) if tail else m32
                            )
                            for r in range(half):
                                if r < valid:
                                    for c in range(chunks):
                                        col = c * 64
                                        if has_bias:
                                            v = T.simd.vadd(
                                                T.simd.vld(ub[r, col]),
                                                T.simd.vld(bias_f32[n_start + col]),
                                                m32,
                                            )
                                        else:
                                            v = T.simd.vld(ub[r, col])
                                        v = T.simd.vmul(
                                            v, T.simd.vdup(w_ub[r], "float32"), m32
                                        )
                                        if out_dtype == "float32":
                                            T.simd.vsts(out_ub[r, col], v, m32)
                                        else:
                                            T.simd.vsts(
                                                out_ub[r, col],
                                                T.simd.vcvt(v, out_dtype, m32, sat=False),
                                                m32,
                                                dist="PK_B32",
                                            )
                                    if tail:
                                        col = chunks * 64
                                        if has_bias:
                                            v = T.simd.vadd(
                                                T.simd.vld(ub[r, col]),
                                                T.simd.vld(bias_f32[n_start + col]),
                                                m32,
                                            )
                                        else:
                                            v = T.simd.vld(ub[r, col])
                                        v = T.simd.vmul(
                                            v, T.simd.vdup(w_ub[r], "float32"), m32
                                        )
                                        if out_dtype == "float32":
                                            T.simd.vsts(out_ub[r, col], v, tmask)
                                        else:
                                            T.simd.vsts(
                                                out_ub[r, col],
                                                T.simd.vcvt(v, out_dtype, m32, sat=False),
                                                tmask,
                                                dist="PK_B32",
                                                extent=tail,
                                            )
                        T.set_atomic("add", out_dtype)
                        for r in T.serial(valid):
                            T.copy(
                                out_ub[r, 0:tile_n],
                                Out[tok_ub[r], n_start : n_start + tile_n],
                            )
                        T.set_atomic_none()
                tile = tile + blocks

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


class AscendMoEGroupedGemmKernel(Kernel, MGroupedGemmFwdInterface):
    """Packed-row and masked-slab M-grouped GEMM on the Ascend matrix unit."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def entry_for(cls, call: MGroupedGemmCall) -> Entry:
        return call, lambda: cls(call)

    @classmethod
    def out_width(cls, call: MGroupedGemmCall) -> int:
        """The output width: half of ``b``'s when a gated activation narrows it."""
        return call.n // 2 if call.activation is not None else call.n

    @classmethod
    def row_count(cls, call: MGroupedGemmCall) -> int:
        """The materialized row count the walk indexes."""
        return call.num_groups * call.max_m if call.kind == "masked" else call.m

    @classmethod
    def meta_entries(cls, call: MGroupedGemmCall) -> int:
        """One entry per row for a per-row layout, one per expert otherwise."""
        if call.kind == "contiguous" and call.metadata_kind == "per_row":
            return call.m
        return call.num_groups

    @classmethod
    def refusal(cls, call: MGroupedGemmCall) -> Optional[str]:
        if call.kind not in ("contiguous", "masked"):
            return "serves the contiguous and masked layouts"
        if call.ab_dtype not in _SUPPORTED:
            return "requires float16 or bfloat16 operands"
        if call.cd_dtype not in (call.ab_dtype, torch.float32):
            return "writes the operand dtype or float32"
        if call.activation is not None and call.activation not in _ACTIVATIONS:
            return f"fuses only {sorted(_ACTIVATIONS)}"
        if call.activation is not None and call.n % 2:
            return "a gated activation halves an even N"
        if call.num_groups <= 0 or call.n <= 0 or call.k <= 0:
            return "requires positive expert, N and K extents"
        if call.kind == "masked" and (call.max_m is None or call.max_m <= 0):
            return "a masked layout needs a positive max_m"
        plan = _tile_plan(cls.row_count(call), call.num_groups, call.n, call.k,
                          call.metadata_kind == "per_row")
        if plan is None:
            return "no legal tile shape for this K and N"
        if (
            call.packing == "aligned"
            and call.metadata_kind == "per_row"
            and call.alignment % plan[0]
        ):
            # The per-row walk reads one expert per tile, so a tile may not span the
            # alignment that bounds each expert's block.
            return f"alignment must be a multiple of the {plan[0]}-row tile"
        if not _epilogue_fits(call.n, cls.out_width(call), call.ab_dtype, call.cd_dtype):
            return "the epilogue's row staging does not fit the UB budget"
        return super().refusal(call)

    def __init__(self, call: MGroupedGemmCall):
        """Specialize the layout, extents and element types."""
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.ab_dtype
        self.out_n = self.out_width(call)
        self.rows = self.row_count(call)
        self.meta_len = self.meta_entries(call)
        self.plan = _tile_plan(self.rows, call.num_groups, call.n, call.k,
                               call.metadata_kind == "per_row")
        if call.tile_override:
            tm, tn, tk, mk = call.tile_override
            if (tm % 32 == 0 and tn % 16 == 0 and call.n % tn == 0
                    and call.k % tk == 0 and tk % mk == 0
                    and 2 * (tm + tn) * tk * 2 <= _L1_BUDGET
                    and 4 * tm * tn <= _L0C_BUDGET
                    and 4 * max(tm, tn) * mk <= _L0_BUDGET):
                self.plan = (tm, tn, tk, mk, self.plan[4], self.plan[5])
        self.masked = call.kind == "masked"
        self.per_row = call.kind == "contiguous" and call.metadata_kind == "per_row"
        self.tight = call.packing != "aligned"
        self.epilogue = call.has_bias or call.activation is not None
        self.simd_epilogue = (
            self.epilogue
            and not self.masked
            and not self.per_row
            and self.tight
            and (call.activation or "") in ("", "silu_and_mul", "swigluoai")
            and self.out_n % 64 == 0
            and call.n % 64 == 0
            and _simd_epilogue_fits(call.n, self.out_n, call.ab_dtype.itemsize,
                                    call.cd_dtype.itemsize)
        )
        # The no-bias gate/up path only needs a float32 activation, so the product can
        # stay in the output dtype and halve the intermediate's HBM round trip.
        self.narrow_product = (
            self.simd_epilogue
            and not call.has_bias
            and call.activation == "silu_and_mul"
        )
        # Down + b_down: the accumulator goes to the two vector cores and the final output
        # in one kernel. Only worthwhile when the expert tile is deep enough that the
        # allocation-wide fixpipe drain is not mostly stale rows; decode stays on R15.
        self.fuse_down = (
            self.epilogue
            and not self.masked
            and not self.per_row
            and self.tight
            and call.activation is None
            and call.has_bias
            and self.rows >= call.num_groups * 64
            and call.n % self.plan[1] == 0
            and self.plan[1] % 16 == 0
            and _fused_down_fits(self.plan[0], self.plan[1], call.n,
                                 call.ab_dtype.itemsize, call.cd_dtype.itemsize)
        )


    def _product_dtype(self) -> torch.dtype:
        """The dtype the GEMM writes: the output's, unless an epilogue still reads it."""
        if self.narrow_product:
            # No-bias silu reads the product once, so the output dtype is enough.
            return self.call.cd_dtype
        if self.simd_epilogue and self.call.activation is not None:
            # A bf16 product is too coarse for a bias / swigluoai epilogue: the
            # activation's clamp and the down GEMM amplify its rounding near zero.
            # fp16 keeps the same 2-byte traffic and passes 11/11.
            if self.call.cd_dtype == torch.bfloat16:
                return torch.float16
            return self.call.cd_dtype
        return torch.float32 if self.epilogue else self.call.cd_dtype

    def _shape(self, width: int) -> tuple:
        if self.masked:
            return self.call.num_groups, self.call.max_m, width
        return (self.rows, width)

    def forward(self, a, b, layout_metadata, out=None, *, bias=None):
        """Contract each expert's rows of ``a`` with its weights and return the product."""
        c = self.call
        if tuple(b.shape) != (c.num_groups, c.n, c.k):
            raise ValueError("b does not match the grouped GEMM specialization")
        if b.dtype != self.dtype or not b.is_contiguous():
            raise ValueError("b must be contiguous in the operand dtype")
        if layout_metadata.dtype != torch.int32 or not layout_metadata.is_contiguous():
            raise ValueError("layout_metadata must be contiguous int32")
        if tuple(layout_metadata.shape) != (self.meta_len,):
            raise ValueError("layout_metadata does not match the layout's metadata form")
        if tuple(a.shape) != self._shape(c.k):
            raise ValueError("a does not match the layout's row extent")
        if a.dtype != self.dtype or not a.is_contiguous():
            raise ValueError("a must be contiguous in the operand dtype")
        if (bias is not None) != c.has_bias:
            raise ValueError(f"this kernel was built with has_bias={c.has_bias}")
        if bias is not None:
            if tuple(bias.shape) != (c.num_groups, c.n):
                raise ValueError("bias must hold one value per b row")
            if bias.dtype != self.dtype or not bias.is_contiguous():
                raise ValueError("bias must be contiguous in the operand dtype")

        if out is None:
            out = torch.empty(self._shape(self.out_n), dtype=c.cd_dtype, device=a.device)
        elif tuple(out.shape) != self._shape(self.out_n) or out.dtype != c.cd_dtype:
            raise ValueError("out does not match the grouped GEMM specialization")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")

        view = out.view(self.rows, self.out_n)
        if self.fuse_down:
            fused = _gemm_bias_fused(
                self.rows,
                c.num_groups,
                c.n,
                c.k,
                self.dtype_to_str(self.dtype),
                self.dtype_to_str(c.cd_dtype),
                self.plan,
                self.meta_len,
                c.fuse_tile_m,
            )
            fused(a.view(self.rows, c.k), b, layout_metadata, bias, view)
            return out
        product_dtype = self._product_dtype()
        dest = view
        product = None
        if self.epilogue:
            product = torch.empty((self.rows, c.n), dtype=product_dtype, device=a.device)
            dest = product
        gemm = _gemm(
            self.rows,
            c.num_groups,
            c.n,
            c.k,
            self.dtype_to_str(self.dtype),
            self.dtype_to_str(product_dtype),
            self.plan,
            self.masked,
            self.per_row,
            self.tight,
            c.alignment,
            c.max_m or 0,
            self.meta_len,
        )
        gemm(a.view(self.rows, c.k), b, layout_metadata, dest)
        if not self.epilogue:
            return out
        if bias is None:
            # The kernel only reads the bias; a shared zero row avoids a ZerosLike launch
            # (and its ~800 KB fill) on every call of a no-bias case.
            zero = getattr(self, "_zero_bias", None)
            if zero is None or zero.device != a.device or zero.shape != (c.num_groups, c.n):
                zero = torch.zeros((c.num_groups, c.n), dtype=self.dtype, device=a.device)
                self._zero_bias = zero
            bias = zero
        if self.simd_epilogue:
            epilogue = _epilogue_simd(
                self.rows,
                c.num_groups,
                c.n,
                self.out_n,
                self.dtype_to_str(self.dtype),
                self.dtype_to_str(c.cd_dtype),
                self.dtype_to_str(product_dtype),
                c.activation or "",
                c.has_bias,
                min(_VEC_BLOCKS, self.rows),
            )
            epilogue(product, bias, layout_metadata, view)
            return out
        epilogue = _epilogue(
            self.rows,
            c.num_groups,
            c.n,
            self.out_n,
            self.dtype_to_str(self.dtype),
            self.dtype_to_str(c.cd_dtype),
            c.activation or "",
            self.masked,
            self.per_row,
            self.tight,
            c.alignment,
            c.max_m or 0,
            self.meta_len,
            min(_VEC_BLOCKS, self.rows),
        )
        epilogue(product, bias, layout_metadata, view)
        return out

    def forward_post(self, a, b, layout_metadata, out, *, bias, row_to_route,
                     weights, scaling=1.0):
        """Down GEMM + bias + top-k weight + inverse scatter, fused into one kernel.

        ``row_to_route[p]`` is the route index of permuted row ``p``; the kernel writes
        ``weight * (acc + bias)`` atomically into ``out[route // top_k, n_start:...]``.
        The caller must pass a zeroed ``out``; this method zeroes it to keep the contract
        local. ``row_to_route`` and ``weights`` are only read.
        """
        c = self.call
        if c.activation is not None:
            raise ValueError("forward_post serves the down GEMM (no activation)")
        top_k = int(weights.shape[1])
        num_tokens = self.rows // top_k
        if tuple(row_to_route.shape) != (self.rows,):
            raise ValueError("row_to_route must have one entry per permuted row")
        if tuple(weights.shape) != (num_tokens, top_k):
            raise ValueError("weights must match the route-major token layout")
        if out is None:
            out = torch.empty((num_tokens, c.n), dtype=c.cd_dtype, device=a.device)
        elif tuple(out.shape) != (num_tokens, c.n) or out.dtype != c.cd_dtype:
            raise ValueError("post-fused output shape/dtype mismatch")
        if bias is None:
            zero = getattr(self, "_post_zero_bias", None)
            if zero is None or zero.device != a.device or zero.shape != (c.num_groups, c.n):
                zero = torch.zeros((c.num_groups, c.n), dtype=self.dtype, device=a.device)
                self._post_zero_bias = zero
            bias = zero
        if tuple(bias.shape) != (c.num_groups, c.n) or bias.dtype != self.dtype:
            raise ValueError("post-fused bias shape/dtype mismatch")
        out.zero_()
        fused = _gemm_post_fused(
            self.rows,
            c.num_groups,
            c.n,
            c.k,
            self.dtype_to_str(self.dtype),
            self.dtype_to_str(c.cd_dtype),
            self.plan,
            self.meta_len,
            c.has_bias,
            top_k,
            float(scaling),
        )
        fused(
            a.view(self.rows, c.k),
            b,
            layout_metadata,
            bias,
            row_to_route,
            weights,
            out.view(num_tokens, c.n),
        )
        return out


if tilelang is not None:
    from tileops.backend import register_kernel_type

    register_kernel_type("MoEGroupedGemmFwdOp", "ascend", AscendMoEGroupedGemmKernel)
