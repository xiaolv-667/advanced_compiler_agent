"""Ascend (npuir) M-grouped GEMM for MoE.

Built on the repo's own grouped-GEMM schedule
(:mod:`tileops.kernels.ascend.gemm.grouped`), which already walks groups
group-major over per-group row ranges.  This module supplies the two things
that schedule does not: a tiling heuristic for the MoE shapes (its ``_CONFIGS``
table only lists the batch-GEMM cases) and the mapping from the framework's
``physical_psum`` layout metadata onto the ``(sizes, offsets)`` pair the
schedule takes.

Supported today: tight contiguous layouts with ``physical_psum`` metadata,
float16/bfloat16 operands, no fused activation and no per-expert bias.  Every
other call is refused so the selector falls back instead of computing a wrong
result.
"""

import functools
import math

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe import MGroupedGemmFwdInterface

from ..gemm.grouped import (
    _m_grouped_program,
    _m_grouped_program_bias_full,
    _m_grouped_program_bias_tail,
    _m_grouped_program_ends,
    _m_grouped_program_silu_tail,
    _m_grouped_program_swigluoai_full,
    _m_grouped_program_swigluoai_tail,
)

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:  # pragma: no cover - CPU-only environments
    tilelang = None
    T = None

_DTYPE_STR = {torch.float16: "float16", torch.bfloat16: "bfloat16"}
# One MAD step of the schedule; tile_k must be a multiple of it.
_MAD_K = 64
# Optional grid override: when set, a built kernel uses this many cube blocks
# instead of the detected core count (round-7 shared x routed overlap).  Tiling
# and every other knob are unchanged, so results stay bitwise identical.
_BLOCKS_OVERRIDE = None


@functools.lru_cache(None)
def _compact_ranges(experts):
    @T.prim_func
    def ranges(
        Ends: T.Tensor((experts,), "int32"),
        Sizes: T.Tensor((experts,), "int32"),
        Starts: T.Tensor((experts,), "int32"),
    ):
        with T.Kernel(1) as bx:
            end = T.alloc_shared((experts,), "int32")
            size = T.alloc_shared((experts,), "int32")
            first = T.alloc_shared((experts,), "int32")
            T.copy(Ends, end)
            with T.SimtVF(threads=experts):
                for i in T.Parallel(experts):
                    prev = T.Select(i == 0, T.int32(0), end[T.max(i - 1, 0)])
                    first[i] = prev
                    size[i] = end[i] - prev
            T.copy(size, Sizes)
            T.copy(first, Starts)

    return tilelang.compile(ranges, target="ascend", out_idx=[1, 2])


def _lowp_gated(call) -> bool:
    """Whether a bias-free silu_and_mul call can stage its gate/up result in operand dtype.

    swigluoai's ``up + 1`` cancellation needs fp32, and a bias path consumes the
    fp32 product before the activation; bias-free silu_and_mul tolerates the
    bf16/fp16 round trip at half the intermediate plane traffic.
    """
    return (
        call.kind == "contiguous"
        and call.activation == "silu_and_mul"
        and not call.has_bias
    )


def _cd_dtype(call) -> str | None:
    """Output dtype for the GEMM program: fp32 when the epilogue must stay fp32.

    A gated activation runs on the GEMM output in fp32 (the reference computes it
    in fp32), and ``cd_dtype=float32`` asks for an fp32 result. Returning ``None``
    keeps the operand dtype, i.e. the historical single-dtype path.
    """
    if call.activation is not None and not _lowp_gated(call):
        return "float32"
    if call.cd_dtype == torch.float32:
        return "float32"
    return None



def _cube_cores(call) -> int:
    """Cube cores this call's device reports (28 on an Ascend950PR site)."""
    from tilelang.carver.arch.driver import get_num_cube_cores

    index = call.device.index if call.device is not None else 0
    try:
        return int(get_num_cube_cores(device_id=index or 0))
    except Exception:  # noqa: BLE001 - fall back to the schedule's 32-block grid
        return 32


def _rows_per_expert(call) -> int:
    """Rows the packed layout gives an expert on average, which sizes the M tile."""
    groups = max(1, int(call.num_groups))
    return max(1, int(call.m) // groups)


def _tiles(
    n: int,
    k: int,
    cores: int,
    rows_per_expert: int,
    ragged_rows: bool = False,
    gated: bool = False,
    allow_n_tail: bool = False,
) -> tuple[int, int, int, int, int] | None:
    """Pick (tile_m, tile_n, tile_k, stages, blocks) for a MoE grouped GEMM.

    ``tile_n`` divides ``n`` so the walk has no N tail: the schedule's tail path
    narrows the L1 copy and the fixpipe pitch together, and a partial N tile is
    the one shape it does not reproduce exactly at every column.

    Constraints imposed by ``_m_grouped_program``: whole K tiles of MAD-sized
    slices, ``2 * (tile_m + tile_n) * tile_k * stages <= 512 KiB`` of L1 and
    ``4 * tile_m * tile_n <= 256 KiB`` of L0C.

    Tuned on 950PR (28 Cube cores), 2026-11-20: the schedule walks a fixed grid of
    ``blocks`` cores, so a grid wider than the device costs a second wave (41.7%
    -> 66.8% of the bandwidth roofline from ``blocks`` alone).  A tall M tile pays
    off whenever an expert holds enough rows to fill it, not only when K is long:
    gpt-oss-120b prefill (128 rows an expert, k=2880) went 45.4% -> 59.3% of the
    bandwidth roofline from ``tile_m`` 64 -> 128 alone.
    """
    blocks = max(1, min(32, cores))
    # 192 and 320 are legal whenever they divide K: k = 2880 = 64 x 45 has no 128 or
    # 256 divisor, and a 64-deep slice there means 45 stages of 40 KB copies, whose
    # issue overhead the A/B probes showed to be the gpt-oss gap (2026-11-23).
    tile_k = next(
        (t for t in (256, 320, 192, 128, 64) if k % t == 0 and t % _MAD_K == 0), None
    )
    if tile_k is None:
        return None
    # Any multiple of 16 that divides N serves; wider tiles mean fewer N tiles and
    # fewer weight re-reads (n = 2880: 64 -> 160 took the gpt-oss case from 22.6%
    # to 51.7% of the bandwidth roofline, 2026-11-20).
    tile_n = next(
        (t for t in (256, 192, 160, 128, 96, 64, 48, 32, 16) if n % t == 0), 16
    )
    # A 256-row tile holds a 256-row expert whole, so its weight tile is read once
    # instead of once per half.  It only pays while N stays wide: narrowing N to
    # fit L0C re-reads A that many more times and gives the saving straight back
    # (measured 2026-11-23: qwen3-235b up 61.0% -> 81.2% at tile_n 192, while the
    # same shape with tile_n 128 came out level).
    wide_n = next((t for t in (192, 160) if n % t == 0), None)
    if rows_per_expert >= 256 and wide_n is not None:
        tile_m, tile_n, stages = 256, wide_n, 2
        cover = (rows_per_expert + 4 * math.isqrt(rows_per_expert) + 63) // 64 * 64
        if cover > tile_m:
            # Cover the Poisson tail (four standard deviations) so groups above
            # the average do not take a second M tile re-reading the expert
            # weight, as long as N does not narrow to make room in L0C.
            cand_n = next(
                (
                    t
                    for t in (256, 192, 160, 128, 96, 64, 48, 32, 16)
                    if n % t == 0 and 4 * cover * t <= 256 * 1024
                ),
                None,
            )
            if cand_n is not None and cand_n >= tile_n:
                tile_m, tile_n = cover, cand_n
        # Same L1 trade as the ragged split-M branch: at (320,192) four 128-deep
        # K stages fill the 512 KiB L1 exactly and overlap MTE2 better than two
        # 256-deep stages; the tile_k probe below lives under this branch so it
        # can pick 128 when stages rise to 4.
        if 2 * (tile_m + tile_n) * 128 * 4 <= 512 * 1024 and k % 128 == 0:
            stages = 4
        tile_k = next(
            (
                t
                for t in (256, 320, 192, 128, 64)
                if k % t == 0
                and t % _MAD_K == 0
                and 2 * (tile_m + tile_n) * t * stages <= 512 * 1024
            ),
            tile_k,
        )
    elif ragged_rows and rows_per_expert >= 128:
        # Real top-k routing leaves group sizes Poisson around the average, so
        # groups just above 128 rows need a second M tile and re-read the whole
        # expert weight; a 256-row M tile holds them whole.  Balanced synthetic
        # layouts keep the 128-row tile since they pay only the padding there.
        # L0C stays within 256 KiB since tile_n <= 256.  Keep a K tile that
        # leaves room for double buffering in L1 (e.g. gpt-oss k=2880 prefers
        # 192 over 320 at tile_m=256).
        tile_m = 192 if rows_per_expert < 192 else 256
        stages = 2
        # A gated activation's tail splits N across two accumulators/UB halves,
        # so a wider N tile still fits L0C and UB where a plain bias epilogue
        # would overflow (gpt-oss prefill gate_up: 192x320 with n_tiles 30 -> 18
        # took the GEMM from 78.7% to 81.8% MBU, 2026-12-21).
        if gated and n % 320 == 0 and 4 * tile_m * 320 <= 256 * 1024:
            tile_n = 320
        if rows_per_expert < 192:
            # 160 rows still covers the observed 128-row Poisson tails (max
            # 157/158/159) and frees L0C for a wider N tile: gpt-oss prefill
            # gate_up 192x320 -> 160x384 (n_tiles 18 -> 15) went 3387 -> 3312 us
            # and down 192x192 -> 160x320 (n_tiles 15 -> 9) 1820 -> 1802 us;
            # ds-v3 prefill down 192x256 N-tail -> 160x320 N-tail (n_tiles 28 ->
            # 23) went 5704 -> 5615 us (measured 2026-12-21).  A plain program
            # narrows its N tail in the copies and fixpipe pitch together, so a
            # non-dividing wider tile is legal only when allow_n_tail is set;
            # prefer 320 there (384 tested slower at 5714 us).
            wide_tiles = (320, 384) if (allow_n_tail and not gated) else (384, 320)
            wide_n = next(
                (
                    t
                    for t in wide_tiles
                    if (n % t == 0 or (allow_n_tail and not gated))
                    and (gated or t % 32 == 0)
                    and 4 * 160 * t <= 256 * 1024
                ),
                None,
            )
            if wide_n is not None and wide_n > tile_n:
                tile_m, tile_n = 160, wide_n
        if allow_n_tail and rows_per_expert >= 192:
            # A plain program narrows its N tail in the copies and the fixpipe
            # pitch together, so a non-dividing tile_n is legal: a wider M tile
            # covering the Poisson tail plus a multiple-of-32 N tile removes the
            # second M tile's weight re-read (qwen3-235b prefill down: 1718 ->
            # 1651 us at 320x192 with the split-M L0A path, 2026-12-21).
            cover = (rows_per_expert + 4 * math.isqrt(rows_per_expert) + 63) // 64 * 64
            if cover > tile_m:
                wide_cand = next(
                    (
                        t
                        for t in (256, 224, 192, 160, 128, 96, 64, 32, 16)
                        if t % 32 == 0 and 4 * cover * t <= 256 * 1024
                    ),
                    None,
                )
                if wide_cand is not None:
                    tile_m, tile_n = cover, wide_cand
                    # With L1 at 2*(320+192)*128*4 = 512 KiB, four K stages beat
                    # two 256-deep stages on the split-M path (qwen3-235b prefill
                    # down 1651 -> 1608 us, 2026-12-21); the tile_k selection
                    # below re-checks k % tile_k and the L1 bound.
                    if 2 * (tile_m + tile_n) * 128 * 4 <= 512 * 1024 and k % 128 == 0:
                        stages = 4
        tile_k = next(
            (
                t
                for t in (256, 320, 192, 128, 64)
                if k % t == 0
                and t % _MAD_K == 0
                and 2 * (tile_m + tile_n) * t * stages <= 512 * 1024
            ),
            tile_k,
        )
    elif k >= 4096 or rows_per_expert >= 64:
        tile_m, stages = 128, 2
    else:
        tile_m, stages = 64, 3
    while stages > 1 and 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        stages -= 1
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        return None
    return tile_m, tile_n, tile_k, stages, blocks


@functools.lru_cache(maxsize=32)
def _build_swigluoai_epilogue(rows: int, n: int, experts: int, dtype: str):
    """Bias + swigluoai over the interleaved gate/up result, tiled in SIMD."""
    from tilelang.carver.arch.driver import get_num_vector_cores

    n_out = n // 2
    chunks = (n_out + 63) // 64
    row_tile = 4
    blocks = min(get_num_vector_cores(), -(-rows // row_tile))
    steps = -(-rows // (blocks * row_tile))

    @T.prim_func
    def main(
        X: T.Tensor((rows, n), "float32"),
        Bias: T.Tensor((experts, n), dtype),
        RowExpert: T.Tensor((rows,), "int32"),
        Y: T.Tensor((rows, n_out), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((row_tile, n + 64), "float32")
            b = T.alloc_shared((row_tile, n + 64), dtype)
            y = T.alloc_shared((row_tile, n_out + 64), dtype)
            for step in T.serial(steps):
                base = (step * blocks + bx) * row_tile
                if base < rows:
                    count = T.min(rows - base, row_tile)
                    T.copy(X[base : base + count, :], x[0:count, 0:n])
                    for r in T.serial(row_tile):
                        if base + r < rows:
                            T.copy(Bias[RowExpert[base + r], :], b[r, 0:n])
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        one = T.simd.vdup(T.float32(1.0), "float32", full)
                        for r in T.serial(row_tile):
                            for chunk in T.serial(chunks):
                                j0 = chunk * 64
                                rem = T.min(64, n_out - j0)
                                mask = T.simd.update_mask(rem, 32)
                                gate, up = T.simd.vld2(x[r, 2 * j0], dist="DINTLV_B32")
                                bpack = T.simd.vld(b[r, 2 * j0])
                                bg = T.simd.vcvt(bpack, "float32", part=0)
                                bu = T.simd.vcvt(bpack, "float32", part=1)
                                gate = T.simd.vadd(gate, bg, mask)
                                up = T.simd.vadd(up, bu, mask)
                                gc = T.simd.vmins(gate, T.float32(7.0), mask)
                                uc = T.simd.vadds(
                                    T.simd.vmaxs(
                                        T.simd.vmins(up, T.float32(7.0), mask),
                                        T.float32(-7.0),
                                        mask,
                                    ),
                                    T.float32(1.0),
                                    mask,
                                )
                                ex = T.simd.vexp(T.simd.vmuls(gc, T.float32(-1.702), mask), mask)
                                den = T.simd.vadds(ex, T.float32(1.0), mask)
                                sig = T.simd.vdiv(one, den, mask, precision="exact")
                                val = T.simd.vmul(T.simd.vmul(gc, sig, mask), uc, mask)
                                val16 = T.simd.vcvt(val, dtype)
                                T.simd.vsts(y[r, j0], val16, mask, dist="PK_B32", extent=64)
                    T.copy(y[0:count, 0:n_out], Y[base : base + count, :])

    return tilelang.compile(main, target="ascend", out_idx=[3])


@functools.lru_cache(maxsize=32)
def _build_gated_epilogue(rows: int, n: int, dtype: str, x_dtype: str = "float32"):
    """``silu(gate) * up`` over the stacked halves, tiled in SIMD."""
    from tilelang.carver.arch.driver import get_num_vector_cores

    n_out = n // 2
    chunks = (n_out + 63) // 64
    row_tile = 8
    blocks = min(get_num_vector_cores(), -(-rows // row_tile))
    steps = -(-rows // (blocks * row_tile))

    @T.prim_func
    def main(
        X: T.Tensor((rows, n), x_dtype),
        Y: T.Tensor((rows, n_out), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((row_tile, n), x_dtype)
            y = T.alloc_shared((row_tile, n_out), dtype)
            for step in T.serial(steps):
                base = (step * blocks + bx) * row_tile
                if base < rows:
                    count = T.min(rows - base, row_tile)
                    T.copy(X[base : base + count, :], x[0:count, :])
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        one = T.simd.vdup(T.float32(1.0), "float32", full)
                        for r in T.serial(row_tile):
                            for chunk in T.serial(chunks):
                                j0 = chunk * 64
                                rem = T.min(64, n_out - j0)
                                mask = T.simd.update_mask(rem, 32)
                                if x_dtype == "float32":
                                    gate = T.simd.vld(x[r, j0])
                                    up = T.simd.vld(x[r, n_out + j0])
                                else:
                                    gate = T.simd.vcvt(
                                        T.simd.vld(x[r, j0], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    up = T.simd.vcvt(
                                        T.simd.vld(x[r, n_out + j0], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                ex = T.simd.vexp(T.simd.vmuls(gate, T.float32(-1.0), mask), mask)
                                den = T.simd.vadds(ex, T.float32(1.0), mask)
                                inv = T.simd.vdiv(one, den, mask, precision="exact")
                                val = T.simd.vmul(T.simd.vmul(gate, inv, mask), up, mask)
                                val16 = T.simd.vcvt(val, dtype)
                                T.simd.vsts(y[r, j0], val16, mask, dist="PK_B32", extent=64)
                    T.copy(y[0:count, :], Y[base : base + count, :])

    return tilelang.compile(main, target="ascend", out_idx=[1])


@functools.lru_cache(maxsize=32)
def _build_bias_epilogue(rows: int, n: int, experts: int, dtype: str):
    """Add each row's expert bias and store the output, using SIMD."""
    from tilelang.carver.arch.driver import get_num_vector_cores

    row_tile = 16
    chunks = (n + 63) // 64
    blocks = min(get_num_vector_cores(), -(-rows // row_tile))

    @T.prim_func
    def main(
        X: T.Tensor((rows, n), dtype),
        Bias: T.Tensor((experts, n), dtype),
        Ends: T.Tensor((experts,), "int32"),
        Y: T.Tensor((rows, n), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((row_tile, n), dtype)
            y = T.alloc_shared((row_tile, n), dtype)
            b = T.alloc_shared((n,), dtype)
            ends = T.alloc_shared((experts,), "int32")
            T.copy(Ends, ends)
            steps = -(-rows // (blocks * row_tile))
            for step in T.serial(steps):
                base = (step * blocks + bx) * row_tile
                if base < rows:
                    count = T.min(rows - base, row_tile)
                    T.copy(X[base : base + count, :], x[0:count, :])
                    first = T.alloc_var("int32", init=0)
                    last = T.alloc_var("int32", init=0)
                    lo = T.alloc_var("int32", init=0)
                    hi = T.alloc_var("int32", init=experts)
                    while lo < hi:
                        mid = (lo + hi) >> T.int32(1)
                        if base < ends[mid]:
                            hi = mid
                        else:
                            lo = mid + T.int32(1)
                    first = T.min(lo, experts - 1)
                    lo = 0
                    hi = experts
                    while lo < hi:
                        mid = (lo + hi) >> T.int32(1)
                        if base + count - 1 < ends[mid]:
                            hi = mid
                        else:
                            lo = mid + T.int32(1)
                    last = T.min(lo, experts - 1)
                    if first == last:
                        T.copy(Bias[first, :], b)
                        with T.SimdVF():
                            full = T.simd.pset(32, "PAT_ALL")
                            for i in T.serial(row_tile):
                                for chunk in T.serial(chunks):
                                    j0 = chunk * 64
                                    rem = T.min(64, n - j0)
                                    mask = T.simd.update_mask(rem, 32)
                                    if dtype == "float32":
                                        xv = T.simd.vld(x[i, j0])
                                        bv = T.simd.vld(b[j0])
                                    else:
                                        xv = T.simd.vcvt(
                                            T.simd.vld(x[i, j0], dist="UNPK_B16"),
                                            "float32",
                                            part=0,
                                        )
                                        bv = T.simd.vcvt(
                                            T.simd.vld(b[j0], dist="UNPK_B16"),
                                            "float32",
                                            part=0,
                                        )
                                    sv = T.simd.vadd(xv, bv, mask)
                                    if dtype == "float32":
                                        T.simd.vsts(y[i, j0], sv, mask)
                                    else:
                                        T.simd.vsts(
                                            y[i, j0], T.simd.vcvt(sv, dtype), mask,
                                            dist="PK_B32", extent=64,
                                        )
                    else:
                        for r in T.serial(row_tile):
                            if base + r < rows:
                                lo = 0
                                hi = experts
                                while lo < hi:
                                    mid = (lo + hi) >> T.int32(1)
                                    if base + r < ends[mid]:
                                        hi = mid
                                    else:
                                        lo = mid + T.int32(1)
                                group = T.min(lo, experts - 1)
                                T.copy(Bias[group, :], b)
                                with T.SimdVF():
                                    full = T.simd.pset(32, "PAT_ALL")
                                    for chunk in T.serial(chunks):
                                        j0 = chunk * 64
                                        rem = T.min(64, n - j0)
                                        mask = T.simd.update_mask(rem, 32)
                                        if dtype == "float32":
                                            xv = T.simd.vld(x[r, j0])
                                            bv = T.simd.vld(b[j0])
                                        else:
                                            xv = T.simd.vcvt(
                                                T.simd.vld(x[r, j0], dist="UNPK_B16"),
                                                "float32",
                                                part=0,
                                            )
                                            bv = T.simd.vcvt(
                                                T.simd.vld(b[j0], dist="UNPK_B16"),
                                                "float32",
                                                part=0,
                                            )
                                        sv = T.simd.vadd(xv, bv, mask)
                                        if dtype == "float32":
                                            T.simd.vsts(y[r, j0], sv, mask)
                                        else:
                                            T.simd.vsts(
                                                y[r, j0], T.simd.vcvt(sv, dtype), mask,
                                                dist="PK_B32", extent=64,
                                            )
                    T.copy(y[0:count, :], Y[base : base + count, :])

    return tilelang.compile(main, target="ascend")


def _m_grouped_program_gated(
    numel: int,
    experts: int,
    n_out: int,
    k: int,
    dtype: str,
    tile_m: int,
    tile_o: int,
    tile_k: int,
    stages: int,
    blocks: int,
    l2_b=None,
    l2_d=None,
    l2_b_single=None,
    nmajor: bool = False,
):
    """M-grouped gate_up GEMM with the gated epilogue fused into the tile.

    ``B`` is ``[E, 2*n_out, k]`` with the gate rows first and the up rows second.
    Each tile computes a paired (gate, up) block of ``tile_o`` output columns in
    two fp32 L0C accumulators, copies both to the two AIVs (N split), applies
    ``silu(gate) * up`` on the vector cores and stores the operand-dtype output.
    """
    mad_k = 64
    n_tiles = n_out // tile_o
    k_tiles = k // tile_k
    itemsize = 2
    if k % tile_k or tile_k % mad_k:
        raise ValueError(f"requires whole K tiles and MAD slices, got k={k}")
    if n_out % tile_o:
        raise ValueError(f"n_out={n_out} must be divisible by tile_o={tile_o}")
    if 2 * tile_m * tile_o * 4 > 256 * 1024:
        raise ValueError("two-accumulator footprint exceeds the 256 KiB L0C capacity")
    if stages * (tile_m + 2 * tile_o) * tile_k * itemsize > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    a0_versions = 2 if 2 * tile_m * mad_k * itemsize <= 65536 else 1
    b0_versions = 2 if 2 * tile_o * mad_k * itemsize <= 65536 else 1
    if 2 * b0_versions * tile_o * mad_k * itemsize > 65536:
        b0_versions = 1

    @T.prim_func
    def main(
        A: T.Tensor((numel, k), dtype),
        B: T.Tensor((experts, 2 * n_out, k), dtype),
        Ends: T.Tensor((experts,), "int32"),
        D: T.Tensor((numel, n_out), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            bg_l1 = T.alloc_l1((tile_o, tile_k), dtype)
            bu_l1 = T.alloc_l1((tile_o, tile_k), dtype)
            a_l0 = T.alloc_l0a((tile_m, mad_k), dtype)
            bg_l0 = T.alloc_l0b((tile_o, mad_k), dtype)
            bu_l0 = T.alloc_l0b((tile_o, mad_k), dtype)
            acc_g = T.alloc_l0c((tile_m, tile_o), "float32")
            acc_u = T.alloc_l0c((tile_m, tile_o), "float32")
            ub_g = T.alloc_shared((tile_m, tile_o // 2), "float32")
            ub_u = T.alloc_shared((tile_m, tile_o // 2), "float32")
            out_ub = T.alloc_shared((tile_m, tile_o // 2), dtype)
            T.annotate_buffer_versions(
                {
                    a_l1: stages,
                    bg_l1: stages,
                    bu_l1: stages,
                    a_l0: a0_versions,
                    bg_l0: b0_versions,
                    bu_l0: b0_versions,
                }
            )
            group = T.alloc_var("int32", init=0)
            rem = T.alloc_var("int32", init=bx)
            prev_end = T.alloc_var("int32", init=0)
            while group < experts:
                g_end = Ends[group]
                rows_total = g_end - prev_end
                tiles_g = T.ceildiv(rows_total, tile_m) * n_tiles
                if rem >= tiles_g:
                    rem = rem - tiles_g
                    prev_end = g_end
                    group = group + 1
                else:
                    if nmajor:
                        m_tiles = T.ceildiv(rows_total, tile_m)
                        n_tile = rem // m_tiles
                        m_tile = rem % m_tiles
                    else:
                        m_tile = rem // n_tiles
                        n_tile = rem % n_tiles
                    row = prev_end + m_tile * tile_m
                    rows = T.min(rows_total - m_tile * tile_m, tile_m)
                    n_start = n_tile * tile_o
                    T.assume(group >= 0 and group < experts)
                    T.assume(rows > 0 and rows <= tile_m)
                    T.assume(row >= 0 and row + rows <= numel)
                    T.assume(n_start >= 0 and n_start + tile_o <= n_out)
                    if rows_total <= tile_m:
                        for ki in T.Pipelined(k_tiles, num_stages=stages):
                            start = ki * tile_k
                            T.copy(A[row : row + rows, start : start + tile_k], a_l1[0:rows, 0:tile_k])
                            T.copy(
                                B[group, n_start : n_start + tile_o, start : start + tile_k],
                                bg_l1[0:tile_o, 0:tile_k],
                                l2_cache_ctrl=l2_b_single,
                            )
                            T.copy(
                                B[group, n_out + n_start : n_out + n_start + tile_o, start : start + tile_k],
                                bu_l1[0:tile_o, 0:tile_k],
                                l2_cache_ctrl=l2_b_single,
                            )
                            for ms in range(tile_k // mad_k):
                                k_slice = ms * mad_k
                                T.copy(a_l1[0:rows, k_slice : k_slice + mad_k], a_l0[0:rows, 0:mad_k])
                                T.copy(bg_l1[0:tile_o, k_slice : k_slice + mad_k], bg_l0[0:tile_o, 0:mad_k])
                                T.copy(bu_l1[0:tile_o, k_slice : k_slice + mad_k], bu_l0[0:tile_o, 0:mad_k])
                                T.gemm(
                                    a_l0[0:rows, 0:mad_k],
                                    bg_l0[0:tile_o, 0:mad_k],
                                    acc_g[0:rows, 0:tile_o],
                                    transpose_B=True,
                                    clear_accum=(ki == 0 and ms == 0),
                                )
                                T.gemm(
                                    a_l0[0:rows, 0:mad_k],
                                    bu_l0[0:tile_o, 0:mad_k],
                                    acc_u[0:rows, 0:tile_o],
                                    transpose_B=True,
                                    clear_accum=(ki == 0 and ms == 0),
                                )
                    else:
                        for ki in T.Pipelined(k_tiles, num_stages=stages):
                            start = ki * tile_k
                            T.copy(A[row : row + rows, start : start + tile_k], a_l1[0:rows, 0:tile_k])
                            T.copy(
                                B[group, n_start : n_start + tile_o, start : start + tile_k],
                                bg_l1[0:tile_o, 0:tile_k],
                            )
                            T.copy(
                                B[group, n_out + n_start : n_out + n_start + tile_o, start : start + tile_k],
                                bu_l1[0:tile_o, 0:tile_k],
                            )
                            for ms in range(tile_k // mad_k):
                                k_slice = ms * mad_k
                                T.copy(a_l1[0:rows, k_slice : k_slice + mad_k], a_l0[0:rows, 0:mad_k])
                                T.copy(bg_l1[0:tile_o, k_slice : k_slice + mad_k], bg_l0[0:tile_o, 0:mad_k])
                                T.copy(bu_l1[0:tile_o, k_slice : k_slice + mad_k], bu_l0[0:tile_o, 0:mad_k])
                                T.gemm(
                                    a_l0[0:rows, 0:mad_k],
                                    bg_l0[0:tile_o, 0:mad_k],
                                    acc_g[0:rows, 0:tile_o],
                                    transpose_B=True,
                                    clear_accum=(ki == 0 and ms == 0),
                                )
                                T.gemm(
                                    a_l0[0:rows, 0:mad_k],
                                    bu_l0[0:tile_o, 0:mad_k],
                                    acc_u[0:rows, 0:tile_o],
                                    transpose_B=True,
                                    clear_accum=(ki == 0 and ms == 0),
                                )
                    T.dual_copy(acc_g[0:rows, :], ub_g[0:rows, :])
                    T.dual_copy(acc_u[0:rows, :], ub_u[0:rows, :])
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(tile_m, tile_o // 2):
                            g = ub_g[i, j]
                            u = ub_u[i, j]
                            out_ub[i, j] = T.cast(
                                g * (T.float32(1.0) / (T.float32(1.0) + T.exp(T.float32(-1.0) * g)))
                                * u,
                                dtype,
                            )
                    T.dual_copy(
                        out_ub[0:rows, :],
                        D[row : row + rows, n_start : n_start + tile_o],
                        l2_cache_ctrl=l2_d,
                    )
                    rem = rem + blocks

    return main


class AscendMoEGroupedGemmKernel(Kernel, MGroupedGemmFwdInterface):
    """One GEMM per expert over the rows a tight physical_psum layout assigns."""

    devices = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):
        shape_of_call = (call.kind, call.packing, call.metadata_kind)
        supported_layout = (("contiguous", "tight", "physical_psum"), ("masked", None, None))
        if shape_of_call not in supported_layout:
            return "requires a tight contiguous or masked layout, got %r" % (shape_of_call,)
        if call.activation not in (None, "silu_and_mul", "gelu_and_mul", "swigluoai"):
            return "activation %r is not implemented on this backend" % (call.activation,)
        if call.ab_dtype not in _DTYPE_STR:
            return "requires float16 or bfloat16 operands"
        if call.kind == "masked" and call.has_bias:
            return "per-expert bias is not implemented for masked layouts yet"
        if call.cd_dtype not in (None, torch.float32, call.ab_dtype):
            return "output dtype must be the operand dtype or float32"
        if tilelang is None:
            return "tilelang is not installed"
        if _tiles(
            call.n,
            call.k,
            _cube_cores(call),
            _rows_per_expert(call),
            call.ragged_rows,
            call.activation is not None,
            call.activation is None and not call.has_bias and call.kind == "contiguous",
        ) is None:
            return "no tiling serves k=%d" % (call.k,)
        return None

    @classmethod
    def entry_for(cls, call):
        reason = cls.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        return call, lambda: cls(call)

    def __init__(self, call) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.num_experts = call.num_groups
        self.n = call.n
        self.k = call.k
        self.numel = call.m
        self.activation = call.activation
        self.out_dtype = call.cd_dtype or call.ab_dtype
        self.masked = call.kind == "masked"
        self.max_m = call.max_m if self.masked else None
        # With a gated activation ``b`` carries the gate and up rows together and
        # the output keeps ``act(gate) * up``, half as wide.
        self.n_out = self.n // 2 if self.activation is not None else self.n
        # H1: a bias-only call (no gated activation) adds the expert bias inside
        # the GEMM when every group is a whole tile; otherwise one bias epilogue
        # replaces the host expansion + Add.  Activation+bias stays on the
        # existing host path.
        self.fuse_bias = bool(call.has_bias and call.activation is None)
        tile_m, tile_n, tile_k, stages, blocks = _tiles(
            call.n,
            call.k,
            _cube_cores(call),
            _rows_per_expert(call),
            call.ragged_rows,
            call.activation is not None,
            call.activation is None and not call.has_bias and call.kind == "contiguous",
        )
        if _BLOCKS_OVERRIDE is not None:
            blocks = max(1, min(32, int(_BLOCKS_OVERRIDE)))
        _rpe_geo = max(1, self.numel // self.num_experts)
        if (
            not self.masked
            and self.activation is None
            and tile_n == 256
            and self.k % 256 == 0
            and 8 <= _rpe_geo < 32
        ):
            # Round-6: for the medium-batch routed down GEMM (a few rows per
            # expert, one tile covers every expert whole) a 256x256 tile with
            # 256-deep K slices and 2 L1 stages saves the weight passes and
            # tile overhead of the 64-row tile (measured -2.8%..-6.4%).
            tile_m, tile_n, tile_k, stages = 256, 256, 256, 2
        skew_prefill = (
            call.skew_routing
            and not self.masked
            and not call.has_bias
            and self.activation in (None, "silu_and_mul")
            and 128 <= _rpe_geo < 192
            and self.n % 256 == 0
            and self.k % 256 == 0
        )
        if skew_prefill:
            # Hot experts span several M tiles. Read the weights fewer times
            # while keeping two L1 stages and a full 256 KiB L0C tile.
            tile_m, tile_n, tile_k, stages = 256, 256, 256, 2
        self.tile_m = tile_m
        self.lowp_gated = _lowp_gated(call)
        self.fuse_swigluoai = bool(
            not self.masked
            and call.has_bias
            and call.activation == "swigluoai"
            and self.n % 2 == 0
            and tile_n % 2 == 0
            and self.n_out % (tile_n // 2) == 0
        )
        if self.masked:
            program = _m_grouped_program(
                self.numel,
                self.num_experts,
                self.n,
                self.k,
                True,  # MoE weights are stored (E, N, K): b @ a^T
                _DTYPE_STR[call.ab_dtype],
                tile_m,
                tile_n,
                tile_k,
                stages,
                blocks,
                # Keep fp32 until the epilogue when a gated activation (or an fp32
                # result) runs on the GEMM output: the activation's cancellation
                # points (swigluoai's ``up + 1``) amplify a bf16 round trip past the
                # comparison's absolute tolerance (found 2026-11-20).
                cd_dtype=_cd_dtype(call),
            )
            self._base_uses_ends = False
        elif skew_prefill and self.activation is None:
            program = _m_grouped_program(
                self.numel, self.num_experts, self.n, self.k, True, _DTYPE_STR[call.ab_dtype],
                tile_m, tile_n, tile_k, stages, blocks, cd_dtype=_cd_dtype(call), reuse_b=True,
            )
            self._base_uses_ends = False
        else:
            # Round-5..7: tight contiguous metadata already carries exclusive
            # cumulative ends, so the plain schedule can walk them directly and
            # attach the L2 store/load hints tuned for the large shared-expert
            # shapes.  Masked layouts keep the explicit sizes/offsets program.
            _plain_l2_b = "NOTALLOC_CLEAN"
            _plain_l2_d = (
                "NOTALLOC_CI"
                if self.numel * self.n * 2 >= 200 * 1024 * 1024
                else None
            )
            program = _m_grouped_program_ends(
                self.numel,
                self.num_experts,
                self.n,
                self.k,
                True,  # MoE weights are stored (E, N, K): b @ a^T
                _DTYPE_STR[call.ab_dtype],
                tile_m,
                tile_n,
                tile_k,
                stages,
                blocks,
                cd_dtype=_cd_dtype(call),
                l2_b=_plain_l2_b,
                l2_d=_plain_l2_d,
                nmajor=_rpe_geo >= 40,
            )
            self._base_uses_ends = True
        # A fused SwiGLU tail covers all ragged groups. Its fallback is unreachable.
        if not (self.fuse_swigluoai and tile_n % 4 == 0):
            self._compiled = tilelang.compile(
                program,
                target="ascend",
                out_idx=-1,
                pass_configs={"tl.enable_fast_math": False},
            )
        self._compiled_bias_full = None
        self._compiled_swigluoai_full = None
        self._compiled_bias_tail = None
        self._compiled_swigluoai_tail = None
        self._compiled_silu_tail = None
        self._bucket_silu_small = None
        self._bucket_silu_large = None
        self._bucket_plain_small = None
        self._bucket_plain_large = None
        n_out_shapes = self.n // 2 if self.activation is not None else self.n
        silu_tile_o = (
            next(
                (
                    t
                    for t in (128, 96, 64, 32)
                    if t <= tile_n
                    and n_out_shapes % t == 0
                    and 8 * tile_m * t <= 256 * 1024
                    and 2 * (tile_m + 2 * t) * tile_k * stages <= 512 * 1024
                ),
                None,
            )
            if self.activation == "silu_and_mul"
            and self.n % 2 == 0
            and _rows_per_expert(call) >= 8
            else None
        )
        if (
            self.lowp_gated
            and not self.masked
            and call.cd_dtype in (None, call.ab_dtype)
            and silu_tile_o is not None
        ):
            self._compiled_silu_tail = tilelang.compile(
                _m_grouped_program_silu_tail(
                    self.numel,
                    self.num_experts,
                    self.n,
                    self.k,
                    True,
                    _DTYPE_STR[call.ab_dtype],
                    tile_m,
                    tile_n,
                    tile_k,
                    stages,
                    blocks,
                    reuse_b=skew_prefill,
                ),
                target="ascend",
                out_idx=-1,
                pass_configs={"tl.enable_fast_math": False},
            )
        if self.fuse_swigluoai:
            if self.numel >= self.num_experts * tile_m:
                self._compiled_swigluoai_full = tilelang.compile(
                    _m_grouped_program_swigluoai_full(
                        self.numel,
                        self.num_experts,
                        self.n,
                        self.k,
                        True,
                        _DTYPE_STR[call.ab_dtype],
                        tile_m,
                        tile_n,
                        tile_k,
                        stages,
                        blocks,
                    ),
                    target="ascend",
                    out_idx=-1,
                    pass_configs={"tl.enable_fast_math": False},
                )
            if tile_n % 4 == 0:
                self._compiled_swigluoai_tail = tilelang.compile(
                    _m_grouped_program_swigluoai_tail(
                        self.numel,
                        self.num_experts,
                        self.n,
                        self.k,
                        True,
                        _DTYPE_STR[call.ab_dtype],
                        tile_m,
                        tile_n,
                        tile_k,
                        stages,
                        blocks,
                    ),
                    target="ascend",
                    out_idx=-1,
                    pass_configs={"tl.enable_fast_math": False},
                )
        if self.fuse_bias:
            self._compiled_bias_full = tilelang.compile(
                _m_grouped_program_bias_full(
                    self.numel,
                    self.num_experts,
                    self.n,
                    self.k,
                    True,
                    _DTYPE_STR[call.ab_dtype],
                    tile_m,
                    tile_n,
                    tile_k,
                    stages,
                    blocks,
                    cd_dtype=_cd_dtype(call),
                ),
                target="ascend",
                out_idx=-1,
                pass_configs={"tl.enable_fast_math": False},
            )
            if not self.masked:
                self._compiled_bias_tail = tilelang.compile(
                    _m_grouped_program_bias_tail(
                        self.numel,
                        self.num_experts,
                        self.n,
                        self.k,
                        True,
                        _DTYPE_STR[call.ab_dtype],
                        tile_m,
                        tile_n,
                        tile_k,
                        stages,
                        blocks,
                        cd_dtype=_cd_dtype(call),
                    ),
                    target="ascend",
                    out_idx=-1,
                    pass_configs={"tl.enable_fast_math": False},
                )
        if (
            tile_m == 320
            and not self.masked
            and not self.fuse_swigluoai
            and not self.fuse_bias
        ):
            # Dual-bucket M schedule for ragged shapes whose mean rows sit on the
            # 256-row boundary (qwen3-235b-prefill): groups with rows <= 256 run
            # the 256-wide-N tile (fewer A re-reads), larger groups keep the
            # current 320-row tile. Both kernels receive complementary masked
            # size tables and write disjoint rows of the same output tensor.
            if self._compiled_silu_tail is not None:
                try:
                    self._bucket_silu_small = tilelang.compile(
                        _m_grouped_program_silu_tail(
                            self.numel,
                            self.num_experts,
                            self.n,
                            self.k,
                            True,
                            _DTYPE_STR[call.ab_dtype],
                            256,
                            256,
                            256,
                            2,
                            blocks,
                        ),
                        target="ascend",
                        out_idx=[],
                        pass_configs={"tl.enable_fast_math": False},
                    )
                    self._bucket_silu_large = tilelang.compile(
                        _m_grouped_program_silu_tail(
                            self.numel,
                            self.num_experts,
                            self.n,
                            self.k,
                            True,
                            _DTYPE_STR[call.ab_dtype],
                            tile_m,
                            tile_n,
                            tile_k,
                            stages,
                            blocks,
                        ),
                        target="ascend",
                        out_idx=[],
                        pass_configs={"tl.enable_fast_math": False},
                    )
                except Exception:
                    self._bucket_silu_small = None
                    self._bucket_silu_large = None
            elif self.activation is None:
                try:
                    self._bucket_plain_small = tilelang.compile(
                        _m_grouped_program(
                            self.numel,
                            self.num_experts,
                            self.n,
                            self.k,
                            True,
                            _DTYPE_STR[call.ab_dtype],
                            256,
                            256,
                            256,
                            2,
                            blocks,
                            cd_dtype=_cd_dtype(call),
                        ),
                        target="ascend",
                        out_idx=[],
                        pass_configs={"tl.enable_fast_math": False},
                    )
                    self._bucket_plain_large = tilelang.compile(
                        _m_grouped_program(
                            self.numel,
                            self.num_experts,
                            self.n,
                            self.k,
                            True,
                            _DTYPE_STR[call.ab_dtype],
                            tile_m,
                            tile_n,
                            tile_k,
                            stages,
                            blocks,
                            cd_dtype=_cd_dtype(call),
                        ),
                        target="ascend",
                        out_idx=[],
                        pass_configs={"tl.enable_fast_math": False},
                    )
                except Exception:
                    self._bucket_plain_small = None
                    self._bucket_plain_large = None
        self._bias_epilogue = (
            _build_bias_epilogue(
                self.numel, self.n_out, self.num_experts, self.dtype_to_str(self.out_dtype)
            )
            if self.fuse_bias
            else None
        )
        # A gated activation runs its whole epilogue as one vector pass.
        if self.masked:
            self._activation = None
        elif self.activation == "swigluoai":
            self._activation = _build_swigluoai_epilogue(
                self.numel, self.n, self.num_experts, _DTYPE_STR[call.ab_dtype]
            )
        elif self.activation == "silu_and_mul":
            self._activation = _build_gated_epilogue(
                self.numel,
                self.n,
                _DTYPE_STR[call.ab_dtype],
                _DTYPE_STR[call.ab_dtype] if self.lowp_gated else "float32",
            )
        else:
            self._activation = None

        # Round-2: fused gate/up epilogue (paired accumulators -> AIV silu*mul ->
        # bf16 store); keeps the fp32 plane off HBM.  Eligible only when the
        # operand pair and K tiles fit the exact layout this schedule needs.
        self._compiled_gated = None
        if (
            self._compiled_silu_tail is None
            and not self.masked
            and self.activation == "silu_and_mul"
            and call.cd_dtype in (None, call.ab_dtype)
            and not call.has_bias
            and tile_n % 2 == 0
            and (tile_n // 2) % 32 == 0
            and self.n_out % (tile_n // 2) == 0
            and tile_k % 64 == 0
        ):
            gated_tile_m, gated_tile_o = tile_m, tile_n // 2
            gated_tile_k, gated_stages = tile_k, stages
            if self.k % 256 == 0 and (tile_m + tile_n) * 256 * 2 * 2 <= 512 * 1024:
                # Wider K slices halve the per-tile DMA instruction count for the
                # fused gated walk while keeping the same L1 footprint (2 stages).
                gated_tile_k, gated_stages = 256, 2
            _rows_pe = max(1, self.numel // self.num_experts)
            if (
                self.n_out % 256 == 0
                and self.k % 128 == 0
                and (
                    (_rows_pe < 32 and self.numel >= 128 and tile_m <= 128)
                    or _rows_pe >= 32
                )
            ):
                # Round-6: a 128x256 gate/up tile (128-deep K slices, 3 stages)
                # trades more m-tile passes for half the n-tiles (half the A
                # reads); measured faster in the small-batch regime and the
                # narrow-FFN large-batch regime on 950PR.
                gated_tile_m, gated_tile_o = 128, 256
                gated_tile_k, gated_stages = 128, 3
            _gated_l2_b = None
            # Round-6: on the large-batch shapes, single-pass experts stream their
            # weights once, so their B loads skip L2 allocation like the down GEMM.
            _gated_l2_b_single = "NOTALLOC_CLEAN" if _rows_pe >= 32 else None
            _gated_nmajor = (
                self.n_out % 256 == 0 and self.k % 128 == 0 and _rows_pe >= 32
            )
            _gated_l2_d = (
                "NOTALLOC_CI"
                if self.numel >= 16384
                and self.numel * self.n_out * 2 >= 40 * 1024 * 1024
                else None
            )
            self._compiled_gated = tilelang.compile(
                _m_grouped_program_gated(
                    self.numel,
                    self.num_experts,
                    self.n_out,
                    self.k,
                    _DTYPE_STR[call.ab_dtype],
                    gated_tile_m,
                    gated_tile_o,
                    gated_tile_k,
                    gated_stages,
                    blocks,
                    l2_b=_gated_l2_b,
                    l2_d=_gated_l2_d,
                    l2_b_single=_gated_l2_b_single,
                    nmajor=_gated_nmajor,
                ),
                target="ascend",
                out_idx=-1,
                pass_configs={"tl.enable_fast_math": False},
            )

    def _ranges(self, layout_metadata):
        """Per-expert (sizes, start rows) from the layout metadata."""
        ivec = layout_metadata.to(torch.int32)
        if self.masked:
            # Masked: rows of a are grouped by expert with max_m slots each and the
            # metadata carries each expert's valid count.
            sizes = ivec
            starts = torch.arange(
                self.num_experts, dtype=torch.int32, device=ivec.device
            ) * self.max_m
            return sizes, starts
        if self.num_experts in (128, 256):
            return _compact_ranges(self.num_experts)(ivec)
        ends = ivec
        zero = torch.zeros(1, dtype=torch.int32, device=ends.device)
        starts = torch.cat((zero, ends[:-1]))
        return ends - starts, starts

    def _run_base(self, flat_in, b, sizes, starts, ends):
        """Launch the base grouped GEMM with the metadata layout it was built for."""
        if self._base_uses_ends:
            return self._compiled(flat_in, b, ends)
        return self._compiled(flat_in, b, sizes, starts)

    def forward(self, a, b, layout_metadata, out=None, *, bias=None):
        expected_a = (
            (self.num_experts, self.max_m, self.k) if self.masked else (self.numel, self.k)
        )
        if tuple(a.shape) != expected_a:
            raise ValueError("grouped GEMM operand a does not match the specialization")
        if tuple(b.shape) != (self.num_experts, self.n, self.k):
            raise ValueError("grouped GEMM operand b does not match the specialization")
        if tuple(layout_metadata.shape) != (self.num_experts,):
            raise ValueError("layout metadata must be [E]")

        ends = (
            layout_metadata
            if layout_metadata.dtype == torch.int32
            else layout_metadata.to(torch.int32)
        )
        # Plain and fused gated contiguous kernels read the cumulative ends
        # directly. Avoid launching zero-fill, concat and sub for unused ranges.
        may_be_full = self.numel >= self.num_experts * self.tile_m
        if self._compiled_swigluoai_tail is not None and not may_be_full:
            sizes = starts = None
        elif (
            self._base_uses_ends
            and not self.call.has_bias
            and bias is None
            and self._compiled_silu_tail is None
            and self._bucket_silu_small is None
            and self._bucket_plain_small is None
        ):
            sizes = starts = None
        else:
            sizes, starts = self._ranges(layout_metadata)
        flat_in = a.reshape(self.numel, self.k) if self.masked else a
        fused_swigluoai = False
        fused_silu = False
        if self._bucket_silu_small is not None or self._bucket_plain_small is not None:
            zero = torch.zeros_like(sizes)
            small = torch.where(sizes <= 256, sizes, zero)
            large = torch.where(sizes <= 256, zero, sizes)
            if self._bucket_silu_small is not None:
                result = torch.empty(
                    (self.numel, self.n_out), dtype=self.out_dtype, device=flat_in.device
                )
                self._bucket_silu_small(flat_in, b, small, starts, result)
                self._bucket_silu_large(flat_in, b, large, starts, result)
                fused_silu = True
            else:
                result = torch.empty(
                    (self.numel, self.n), dtype=self.out_dtype, device=flat_in.device
                )
                self._bucket_plain_small(flat_in, b, small, starts, result)
                self._bucket_plain_large(flat_in, b, large, starts, result)
        elif self._compiled_silu_tail is not None:
            result = self._compiled_silu_tail(flat_in, b, sizes, starts)
            fused_silu = True
        elif self.fuse_swigluoai:
            if may_be_full and bool((sizes == self.tile_m).all().item()):
                result = self._compiled_swigluoai_full(flat_in, b, sizes, starts, bias)
                fused_swigluoai = True
            elif self._compiled_swigluoai_tail is not None:
                result = self._compiled_swigluoai_tail(flat_in, b, ends, bias)
                fused_swigluoai = True
            else:
                result = self._run_base(flat_in, b, sizes, starts, ends)
        elif self.fuse_bias:
            if may_be_full and bool((sizes == self.tile_m).all().item()):
                result = self._compiled_bias_full(flat_in, b, sizes, starts, bias)
            elif self._compiled_bias_tail is not None:
                result = self._compiled_bias_tail(flat_in, b, sizes, starts, bias)
            else:
                result = self._run_base(flat_in, b, sizes, starts, ends)
                self._bias_epilogue(result, bias, layout_metadata, result)
        elif self._compiled_gated is not None and bias is None:
            # Main's ends-based fused gate/up schedule remains the fallback for
            # bias-free silu calls whose shapes the low-precision tail kernel
            # above does not cover.
            result = self._compiled_gated(flat_in, b, ends)
            fused_silu = True
        else:
            result = self._run_base(flat_in, b, sizes, starts, ends)
        # Only a gated activation needs float32.  Without one the GEMM's own dtype
        # is the answer, and upcasting here costs two full passes over the plane
        # (read plus write each way) before the store rounds it back: 1.9 ms on
        # the ds-v3 prefill down case, where the kernel itself is only 5.7 ms
        # (measured 2026-11-23).
        if fused_swigluoai or fused_silu:
            epilogue_done = True
        else:
            if self.activation is not None and not self.lowp_gated:
                result = result.float()
            epilogue_done = self.fuse_bias
            if bias is None and self._activation is not None:
                result = self._activation(result)
                epilogue_done = True
            elif bias is not None and self._activation is not None and self.activation == "swigluoai":
                row_expert = torch.repeat_interleave(
                    torch.arange(self.num_experts, dtype=torch.int32, device=result.device),
                    sizes.to(torch.int64),
                )
                result = self._activation(result, bias, row_expert)
                epilogue_done = True
            elif bias is not None and not self.fuse_bias:
                result = result + bias.repeat_interleave(sizes, dim=0)
        if epilogue_done:
            pass
        elif self.activation == "silu_and_mul":
            import torch.nn.functional as F

            gate, up = result[:, : self.n_out], result[:, self.n_out :]
            result = F.silu(gate) * up
        elif self.activation == "gelu_and_mul":
            import torch.nn.functional as F

            gate, up = result[:, : self.n_out], result[:, self.n_out :]
            result = F.gelu(gate) * up
        elif self.activation == "swigluoai":
            interleaved = result.reshape(result.shape[0], self.n_out, 2)
            # Contiguous halves first: elementwise math on every other element of a
            # 2-wide axis runs about three times slower on the NPU (measured
            # 2026-11-20, 16384 x 5760 fp32).
            gate = interleaved[:, :, 0].contiguous()
            up = interleaved[:, :, 1].contiguous()
            del interleaved
            gate = gate.clamp(max=7.0)
            result = gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7.0, 7.0) + 1.0)
        if self.masked:
            result = result.reshape(self.num_experts, self.max_m, self.n_out)
        result = result.to(self.out_dtype)
        if out is not None:
            out.copy_(result)
            return out
        return result


register_kernel_type("MoEGroupedGemmFwdOp", "ascend", AscendMoEGroupedGemmKernel)
