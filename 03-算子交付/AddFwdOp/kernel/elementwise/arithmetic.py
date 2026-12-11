"""Ascend arithmetic with persistent tiles and on-chip broadcast reuse."""

import functools
import math
from typing import ClassVar

import torch

from tileops.kernels.elementwise.call_spec import AlphaScaledBinaryFwdInterface
from tileops.kernels.kernel_base import Kernel

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    T = None


# 950PR single-core UB: 216 KiB is the measured hard ceiling (221,184 B); a
# 221,312 B image fails to compile.  Tile sizing uses a 4 KiB safety margin, and
# every builder asserts its planned allocation against the same ceiling.
UB_LIMIT_BYTES = 216 * 1024
UB_SAFETY_BYTES = 4 * 1024
UB_BUDGET_BYTES = UB_LIMIT_BYTES - UB_SAFETY_BYTES


def _check_ub(planned: int, context: str) -> None:
    """Fail the JIT build before emitting a kernel that cannot fit in UB."""
    if planned > UB_BUDGET_BYTES:
        raise RuntimeError(
            f"{context}: UB plan {planned} B exceeds budget {UB_BUDGET_BYTES} B "
            f"(hard limit {UB_LIMIT_BYTES} B)"
        )


if T is not None:

    @T.macro
    def _conv_body(a, b, c, width: int, begin, period: int, repeat: int, dtype: str, alpha: float):
        with T.SimdVF():
            mask = T.simd.pset(32)
            for i in range(width // 64):
                av = (
                    T.simd.vld(a[i * 64])
                    if dtype == "float32"
                    else T.simd.vcvt(T.simd.vld(a[i * 64], dist="UNPK_B16"), "float32", part=0)
                )
                if period and repeat > 1:
                    index = ((begin + i * 64) // repeat) % period
                    bv = (
                        T.simd.vld(b[index], dist="BRC_B32")
                        if dtype == "float32"
                        else T.simd.vcvt(T.simd.vld(b[index], dist="BRC_B16"), "float32", part=0)
                    )
                elif period:
                    # Both the tile start and broadcast period are 64-aligned.
                    # Reduce in vector units to avoid wide division lowering
                    # for a non-power-of-two period in the tail VF.
                    index = ((begin // 64 + i) % (period // 64)) * 64
                    bv = (
                        T.simd.vld(b[index])
                        if dtype == "float32"
                        else T.simd.vcvt(T.simd.vld(b[index], dist="UNPK_B16"), "float32", part=0)
                    )
                else:
                    bv = (
                        T.simd.vld(b[i * 64])
                        if dtype == "float32"
                        else T.simd.vcvt(T.simd.vld(b[i * 64], dist="UNPK_B16"), "float32", part=0)
                    )
                if alpha == 1:
                    cv = T.simd.vadd(av, bv, mask)
                elif alpha == -1:
                    cv = T.simd.vsub(av, bv, mask)
                else:
                    # Fuse alpha scaling to avoid an overflowing intermediate product.
                    accumulator = T.simd.alloc_local(1, "float32")
                    accumulator[0] = av
                    T.simd.vaxpy(accumulator[0], bv, T.float32(alpha), mask)
                    cv = accumulator[0]
                if dtype == "float32":
                    T.simd.vsts(c[i * 64], cv, mask)
                else:
                    cv16 = T.simd.vcvt(cv, dtype)
                    T.simd.vsts(c[i * 64], cv16, mask, dist="PK_B32")

    @T.macro
    def _fp16_body(a, b, c, width: int, begin, period: int, repeat: int, alpha: float):
        """Native 128-lane FP16 add: one vld/vadd/vsts per 256 B.

        The widening path above spends two vcvt and 64 lanes per operation; on
        950PR that is 2x the vector issue count and leaves half the 256 B width
        idle.  ``linear-bias-fp16`` was the visible case (hot 6.66 us vs 5.64 us
        for fp32).  The 64-lane remainder keeps the widening path so odd tails
        stay correct.
        """
        with T.SimdVF():
            mask = T.simd.pset(16)
            full = width // 128
            rem = width % 128
            for i in range(full):
                av = T.simd.vld(a[i * 128])
                if period and repeat > 1:
                    index = ((begin + i * 128) // repeat) % period
                    bv = T.simd.vld(b[index], dist="BRC_B16")
                elif period:
                    index = (begin + i * 128) % period
                    bv = T.simd.vld(b[index])
                else:
                    bv = T.simd.vld(b[i * 128])
                cv = (
                    T.simd.vadd(av, bv, mask)
                    if alpha == 1
                    else T.simd.vsub(av, bv, mask)
                )
                T.simd.vsts(c[i * 128], cv, mask, "NORM_B16")
            if rem:
                mask32 = T.simd.pset(32)
                for j in range(rem // 64):
                    off = full * 128 + j * 64
                    av = T.simd.vcvt(
                        T.simd.vld(a[off], dist="UNPK_B16"), "float32", part=0
                    )
                    if period and repeat > 1:
                        index = ((begin + off) // repeat) % period
                        bv = T.simd.vcvt(
                            T.simd.vld(b[index], dist="BRC_B16"), "float32", part=0
                        )
                    elif period:
                        index = (begin + off) % period
                        bv = T.simd.vcvt(
                            T.simd.vld(b[index], dist="UNPK_B16"), "float32", part=0
                        )
                    else:
                        bv = T.simd.vcvt(
                            T.simd.vld(b[off], dist="UNPK_B16"), "float32", part=0
                        )
                    cv = (
                        T.simd.vadd(av, bv, mask32)
                        if alpha == 1
                        else T.simd.vsub(av, bv, mask32)
                    )
                    cv16 = T.simd.vcvt(cv, "float16")
                    T.simd.vsts(c[off], cv16, mask32, dist="PK_B32")

    def _native_fp16(period: int, repeat: int, alpha: float, tile: int) -> bool:
        """Whether every 128-lane chunk sees one contiguous/broadcast FP16 operand."""
        if alpha not in (1, -1):
            return False
        if not period:
            return True
        # A tile start must be 128-aligned so a 128-lane chunk cannot straddle
        # a broadcast period.  Every tile chosen here is a power-of-two multiple
        # of 128; this guard only rejects hand-passed odd tiles.
        if tile % 128:
            return False
        if repeat == 1:
            return period % 128 == 0
        return repeat % 128 == 0

    @T.macro
    def _body(a, b, c, width: int, begin, period: int, repeat: int, dtype: str, alpha: float):
        if dtype == "float16" and _native_fp16(period, repeat, alpha, width):
            _fp16_body(a, b, c, width, begin, period, repeat, alpha)
        else:
            _conv_body(a, b, c, width, begin, period, repeat, dtype, alpha)

    @functools.lru_cache(maxsize=512)
    def build(n, dtype, period=0, repeat=1, alpha=1, tile=8192, blocks=72, stages=2):
        # Every vector body consumes whole 64-element groups; the op pads n to
        # 64, but a direct builder call must not silently drop a partial group.
        assert n % 64 == 0, f"build requires a 64-element-aligned n, got {n}"
        full, tail = divmod(n, tile)
        grid = min(blocks, full) if full else 1
        b_width = period or tile
        b_tail = period or tail
        size = getattr(torch, dtype).itemsize
        _check_ub(
            (
                (2 * tile + (0 if period else tile)) * stages
                + period
                + 2 * tail
                + b_tail
            )
            * size,
            f"build n={n} dtype={dtype} tile={tile} stages={stages}",
        )

        @T.prim_func
        def main(
            A: T.Tensor((n,), dtype), B: T.Tensor((period or n,), dtype), C: T.Tensor((n,), dtype)
        ):
            with T.Kernel(grid) as bx:
                if full:
                    a = T.alloc_shared((tile,), dtype)
                    b = T.alloc_shared((b_width,), dtype)
                    c = T.alloc_shared((tile,), dtype)
                    T.annotate_buffer_versions({a: stages, c: stages})
                    if period:
                        T.copy(B, b)
                    else:
                        T.annotate_buffer_versions({b: stages})
                    for step in T.Pipelined((full + grid - 1) // grid, num_stages=stages):
                        block = step * grid + bx
                        if block < full:
                            begin = block * tile
                            T.copy(A[begin : begin + tile], a)
                            if not period:
                                T.copy(B[begin : begin + tile], b)
                            _body(a, b, c, tile, begin, period, repeat, dtype, alpha)
                            T.copy(c, C[begin : begin + tile], l2_cache_ctrl=0)
                if tail:  # noqa: SIM102 - preserve validated TileLang DSL structure
                    if bx == 0:
                        at = T.alloc_shared((tail,), dtype)
                        bt = T.alloc_shared((b_tail,), dtype)
                        ct = T.alloc_shared((tail,), dtype)
                        T.copy(A[full * tile : n], at)
                        if period:
                            T.copy(B, bt)
                        else:
                            T.copy(B[full * tile : n], bt)
                        _body(at, bt, ct, tail, full * tile, period, repeat, dtype, alpha)
                        T.copy(ct, C[full * tile : n], l2_cache_ctrl=0)

        return tilelang.compile(main, target="ascend", out_idx=-1)

    @T.macro
    def _channel_conv_body(a, b, c, channels: int, repeat: int, dtype: str, alpha: float, b_begin):
        with T.SimdVF():
            mask = T.simd.pset(32)
            for ch in range(channels):
                bv = (
                    T.simd.vld(b[b_begin + ch], dist="BRC_B32")
                    if dtype == "float32"
                    else T.simd.vcvt(T.simd.vld(b[b_begin + ch], dist="BRC_B16"), "float32", part=0)
                )
                for i in range(repeat // 64):
                    index = ch * repeat + i * 64
                    av = (
                        T.simd.vld(a[index])
                        if dtype == "float32"
                        else T.simd.vcvt(T.simd.vld(a[index], dist="UNPK_B16"), "float32", part=0)
                    )
                    if alpha == 1:
                        cv = T.simd.vadd(av, bv, mask)
                    elif alpha == -1:
                        cv = T.simd.vsub(av, bv, mask)
                    else:
                        # Fuse alpha scaling to avoid an overflowing intermediate product.
                        accumulator = T.simd.alloc_local(1, "float32")
                        accumulator[0] = av
                        T.simd.vaxpy(accumulator[0], bv, T.float32(alpha), mask)
                        cv = accumulator[0]
                    if dtype == "float32":
                        T.simd.vsts(c[index], cv, mask)
                    else:
                        cv16 = T.simd.vcvt(cv, dtype)
                        T.simd.vsts(c[index], cv16, mask, dist="PK_B32")

    @T.macro
    def _channel_fp16_body(a, b, c, channels: int, repeat: int, alpha: float, b_begin):
        """Native 128-lane FP16 channel add; 64-lane remainder uses widening."""
        with T.SimdVF():
            mask = T.simd.pset(16)
            full = repeat // 128
            rem = repeat % 128
            for ch in range(channels):
                bv = T.simd.vld(b[b_begin + ch], dist="BRC_B16")
                for i in range(full):
                    index = ch * repeat + i * 128
                    av = T.simd.vld(a[index])
                    cv = (
                        T.simd.vadd(av, bv, mask)
                        if alpha == 1
                        else T.simd.vsub(av, bv, mask)
                    )
                    T.simd.vsts(c[index], cv, mask, "NORM_B16")
                if rem:
                    mask32 = T.simd.pset(32)
                    for j in range(rem // 64):
                        index = ch * repeat + full * 128 + j * 64
                        av = T.simd.vcvt(
                            T.simd.vld(a[index], dist="UNPK_B16"), "float32", part=0
                        )
                        bv32 = T.simd.vcvt(bv, "float32", part=0)
                        cv = (
                            T.simd.vadd(av, bv32, mask32)
                            if alpha == 1
                            else T.simd.vsub(av, bv32, mask32)
                        )
                        cv16 = T.simd.vcvt(cv, "float16")
                        T.simd.vsts(c[index], cv16, mask32, dist="PK_B32")

    @T.macro
    def _channel_body(a, b, c, channels: int, repeat: int, dtype: str, alpha: float, b_begin):
        # A channel's scalar is constant over the whole repeat run, so 128-lane
        # chunks are valid even when repeat is 64-mod-128; only the remainder
        # falls back to the widening path.
        if dtype == "float16" and alpha in (1, -1):
            _channel_fp16_body(a, b, c, channels, repeat, alpha, b_begin)
        else:
            _channel_conv_body(a, b, c, channels, repeat, dtype, alpha, b_begin)

    @functools.lru_cache(maxsize=512)
    def build_channel(n, dtype, period, repeat, alpha=1, tile=4, blocks=72, stages=2):
        width = tile * repeat
        assert width % 64 == 0, f"build_channel requires a 64-element-aligned width, got {width}"
        count = n // width
        grid = min(blocks, count)
        assert repeat % 64 == 0 and period % tile == 0 and n % width == 0
        _check_ub(
            (width * 2 * stages + period) * getattr(torch, dtype).itemsize,
            f"build_channel n={n} dtype={dtype} width={width} stages={stages}",
        )

        @T.prim_func
        def main(A: T.Tensor((n,), dtype), B: T.Tensor((period,), dtype), C: T.Tensor((n,), dtype)):
            with T.Kernel(grid) as bx:
                a = T.alloc_shared((width,), dtype)
                b = T.alloc_shared((period,), dtype)
                c = T.alloc_shared((width,), dtype)
                T.annotate_buffer_versions({a: stages, c: stages})
                T.copy(B, b)
                for step in T.Pipelined((count + grid - 1) // grid, num_stages=stages):
                    block = step * grid + bx
                    if block < count:
                        begin = block * width
                        T.copy(A[begin : begin + width], a)
                        _channel_body(a, b, c, tile, repeat, dtype, alpha, (block * tile) % period)
                        T.copy(c, C[begin : begin + width], l2_cache_ctrl=0)

        return tilelang.compile(main, target="ascend", out_idx=-1)


def layout(a_shape, b_shape):
    shape = tuple(torch.broadcast_shapes(a_shape, b_shape))
    n = math.prod(shape)
    padded = (1,) * (len(shape) - len(b_shape)) + tuple(b_shape)
    if math.prod(a_shape) == math.prod(b_shape) == n:
        return shape, 0, 1, False
    axes = [i for i, size in enumerate(padded) if size > 1]
    if math.prod(a_shape) == n and axes:
        lo, hi = axes[0], axes[-1]
        period, repeat = math.prod(padded[lo : hi + 1]), math.prod(shape[hi + 1 :])
        if (
            all(padded[i] == shape[i] for i in range(lo, hi + 1))
            and period <= 16384
            and ((repeat == 1 and period % 64 == 0) or repeat % 64 == 0)
        ):
            return shape, period, repeat, False
    return shape, 0, 1, True


class ArithmeticKernelBase(Kernel):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def refusal(cls, call):
        return None

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call.a_shape, call.b_shape, call.dtype, call.alpha)

    def __init__(self, a_shape, b_shape, dtype, alpha=1):
        super().__init__()
        self.shape, self.period, self.repeat, self.expand = layout(a_shape, b_shape)
        self.dtype, self.alpha = dtype, alpha
        self.n = math.prod(self.shape)
        self.padded = (self.n + 63) // 64 * 64
        if self.n != self.padded:
            self.period, self.repeat, self.expand = 0, 1, True
        self.floating = dtype in (torch.float16, torch.bfloat16, torch.float32)
        if self.floating and self.n:
            # The 4K/three-stage FP32 path won same-host msprof searches.
            tile = 4096 if dtype == torch.float32 else 8192
            stages = 3
            # Tail allocations coexist with pipeline buffers: bound the total
            # UB footprint, including any broadcast vector, below the measured
            # 216 KiB ceiling (with the 4 KiB safety margin).
            size = dtype.itemsize
            while (
                (2 * tile + (0 if self.period else tile)) * stages
                + self.period
                + (2 * (self.padded % tile) + (self.period or self.padded % tile))
            ) * size > UB_BUDGET_BYTES:
                tile //= 2
            dtype_name = str(dtype).removeprefix("torch.")
            self.compiled = self._compile(dtype_name, tile, stages)

    def _compile(self, dtype_name, tile, stages):
        channels = 4
        if (
            self.repeat > 1
            and self.period % channels == 0
            and (channels * self.repeat * 4 + self.period) * self.dtype.itemsize
            <= UB_BUDGET_BYTES
        ):
            return build_channel(
                self.padded, dtype_name, self.period, self.repeat, self.alpha, channels, 56, 2
            )
        return build(
            self.padded, dtype_name, self.period, self.repeat, self.alpha, tile, 56, stages
        )

    def forward(self, input, other):
        if not self.n:
            return torch.empty(self.shape, dtype=self.dtype, device=input.device)
        if not self.floating:
            # The manifest's integer/bool path follows the existing fallback
            # contract, outside the floating performance workload set.
            if self.dtype in (torch.uint8, torch.int8, torch.int16):
                bits = self.dtype.itemsize * 8
                alpha = int(self.alpha) % (1 << bits)
                return torch.add(input.to(torch.int32), other.to(torch.int32), alpha=alpha).to(
                    self.dtype
                )
            return torch.add(input, other, alpha=self.alpha)
        a = (
            input.expand(self.shape).contiguous().reshape(-1)
            if self.expand
            else input.contiguous().reshape(-1)
        )
        b = (
            other.expand(self.shape).contiguous().reshape(-1)
            if self.expand
            else other.contiguous().reshape(-1)
        )
        if self.padded != self.n:
            a = torch.nn.functional.pad(a, (0, self.padded - self.n))
            b = torch.nn.functional.pad(b, (0, self.padded - self.n))
        return self.compiled(a, b)[: self.n].reshape(self.shape)


class AscendAddKernel(ArithmeticKernelBase, AlphaScaledBinaryFwdInterface):
    def __init__(self, a_shape, b_shape, dtype, alpha=1):
        super().__init__(a_shape, b_shape, dtype, alpha)
        self.bool_impl = None
        if dtype == torch.bool:
            from tileops.kernels.ascend.elementwise._bitwise_fast import FastBitwiseBinaryBase

            class BoolAddKernel(FastBitwiseBinaryBase):
                kind = "or"

            # Boolean alpha is a truth value, not a byte multiplier. Native
            # torch_npu add can wrap noncanonical true bytes back to zero.
            shapes = (a_shape, b_shape) if alpha else (self.shape, self.shape)
            self.bool_impl = BoolAddKernel(*shapes, dtype)
            self.compiled = self.bool_impl.compiled

    def forward(self, input, other):
        if self.bool_impl is not None:
            if not self.alpha:
                expanded = input.expand(self.shape)
                return self.bool_impl(expanded, expanded)
            return self.bool_impl(input, other)
        return super().forward(input, other)


if T is not None:
    from tileops.backend import register_kernel_type

    register_kernel_type("AddFwdOp", "ascend", AscendAddKernel)
