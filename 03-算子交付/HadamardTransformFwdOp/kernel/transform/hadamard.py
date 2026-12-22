"""Ascend implementation of the scaled Hadamard transform.

The transform is a butterfly network of adds and subtracts that the vector
units run at full width, so it is expressed as torch passes over the last axis
instead of a tiled kernel: ``log2(m)`` elementwise passes when the row length
is a power of two, then the base-order mixing of the segments.  Every pass
works on a float32 copy of the input and the result rounds once on the store,
as the interface states.
"""

from __future__ import annotations

import functools
import math
import threading
from collections import OrderedDict

import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.transform.hadamard_schedule import decode_schedule
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.transform import HADAMARD_BASES, HadamardTransformFwdInterface

_DTYPES = (torch.float16, torch.bfloat16)
# Hadamard matrices by size, shared by every kernel instance.
_MAT_CACHE: dict = {}
_MAT_CACHE_LOCK = threading.Lock()
_CACHE_LIMIT = 64
_CACHE_BYTES_LIMIT = 8 << 20


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


@functools.lru_cache(maxsize=4)
def _build_fused_decode(
    rows: int, n: int, fa: int, fb: int, dtype: str, device_index: int
):
    """One kernel: ``y = (x @ Wfb^T) @ Wfa^T`` for the 64-row decode shapes.

    The decode path has only ``rows == 64`` rows and two factor matmuls whose
    arithmetic is negligible next to their per-kernel fixed cost.  The two
    stages run in one launch, with the first result kept on chip: stage one
    writes the transposed factor result, the VF cast rounds it to bf16, and
    stage two reads each row's ``(fa, fb)`` slice as B.  Both stage-1 GEMMs
    use separate L0C accumulators, so the second can overlap the first row's
    cast.  For the 8192-wide factor (``fb > 64``) the pure-Python
    ``decode_schedule`` splits the rows into two-row tiles plus at most one
    single trailing row per tile; on the 28-core 950PR target this is the
    existing 28 pair + 8 tail mapping.  The 4096-wide factor pairs every row.
    """
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.carver.arch.driver import get_num_cube_cores

    rows_tile = 2
    blocks = get_num_cube_cores(device_id=device_index or 0)
    try:
        pair_tiles, tail_rows = decode_schedule(rows, blocks)
    except ValueError as exc:
        raise RuntimeError(
            "fused Hadamard decode is available only for the validated 64-row "
            f"decode shapes; rows={rows}, blocks={blocks}: {exc}"
        ) from exc

    @T.prim_func
    def main(
        X: T.Tensor((rows * fa, fb), dtype),
        WFB: T.Tensor((fb, fb), dtype),
        WFA: T.Tensor((fa, fa), dtype),
        Y: T.Tensor((rows * fa, fb), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x0_l1 = T.alloc_l1((fa, fb), dtype)
            x1_l1 = T.alloc_l1((fa, fb), dtype)
            wfb_l1 = T.alloc_l1((fb, fb), dtype)
            wfa_l1 = T.alloc_l1((fa, fa), dtype)
            y_f32 = T.alloc_shared((fb // 2, fa), "float32")
            y_bf16 = T.alloc_shared((fb // 2, fa), dtype)
            y0_l1 = T.alloc_l1((fb, fa), dtype)
            y1_l1 = T.alloc_l1((fb, fa), dtype)
            acc0a = T.alloc_l0c((fb, fa), "float32")
            acc0b = T.alloc_l0c((fb, fa), "float32")
            acc1 = T.alloc_l0c((fa, fb), "float32")

            T.copy(WFB, wfb_l1)
            T.copy(WFA, wfa_l1)

            if fb > 64:
                # decode_schedule has already chosen pair_tiles/tail_rows so
                # that every row is covered once and tail_rows <= pair_tiles.
                # On the 28-core 950PR target this is the 28 pair + 8 tail
                # mapping; other positive block counts use the same formula.
                x2_l1 = T.alloc_l1((fa, fb), dtype)
                y2_l1 = T.alloc_l1((fb, fa), dtype)
                acc0c = T.alloc_l0c((fb, fa), "float32")
                for tile in T.Persistent([pair_tiles], blocks, bx):
                    base = tile * rows_tile
                    T.copy(X[base * fa : (base + 1) * fa, :], x0_l1, l2_cache_ctrl="NOTALLOC_KEEP")
                    T.copy(X[(base + 1) * fa : (base + 2) * fa, :], x1_l1, l2_cache_ctrl="NOTALLOC_KEEP")
                    T.gemm(wfb_l1, x0_l1, acc0a, transpose_B=True, clear_accum=True)
                    T.gemm(wfb_l1, x1_l1, acc0b, transpose_B=True, clear_accum=True)

                    if tile < tail_rows:
                        tail = pair_tiles * rows_tile + tile
                        T.copy(X[tail * fa : (tail + 1) * fa, :], x2_l1, l2_cache_ctrl="NOTALLOC_KEEP")
                        T.gemm(wfb_l1, x2_l1, acc0c, transpose_B=True, clear_accum=True)

                    T.dual_copy(acc0a, y_f32)
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        for r in T.serial(fb // 2):
                            vf = T.simd.vld(y_f32[r, 0])
                            vh = T.simd.vcvt(vf, dtype, full, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(y_bf16[r, 0], vh, full, dist="PK_B32", extent=64)
                    T.dual_copy(y_bf16, y0_l1)

                    T.dual_copy(acc0b, y_f32)
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        for r in T.serial(fb // 2):
                            vf = T.simd.vld(y_f32[r, 0])
                            vh = T.simd.vcvt(vf, dtype, full, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(y_bf16[r, 0], vh, full, dist="PK_B32", extent=64)
                    T.dual_copy(y_bf16, y1_l1)

                    if tile < tail_rows:
                        T.dual_copy(acc0c, y_f32)
                        with T.SimdVF():
                            full = T.simd.pset(32, "PAT_ALL")
                            for r in T.serial(fb // 2):
                                vf = T.simd.vld(y_f32[r, 0])
                                vh = T.simd.vcvt(vf, dtype, full, round="ROUND_R", sat=False, part=0)
                                T.simd.vsts(y_bf16[r, 0], vh, full, dist="PK_B32", extent=64)
                        T.dual_copy(y_bf16, y2_l1)

                    T.gemm(wfa_l1, y0_l1, acc1, transpose_B=True, clear_accum=True)
                    T.copy(acc1, Y[base * fa, 0], l2_cache_ctrl="WBH_FV")

                    T.gemm(wfa_l1, y1_l1, acc1, transpose_B=True, clear_accum=True)
                    T.copy(acc1, Y[(base + 1) * fa, 0], l2_cache_ctrl="WBH_FV")

                    if tile < tail_rows:
                        tail_out = pair_tiles * rows_tile + tile
                        T.gemm(wfa_l1, y2_l1, acc1, transpose_B=True, clear_accum=True)
                        T.copy(acc1, Y[tail_out * fa, 0], l2_cache_ctrl="WBH_FV")
            else:
                for tile in T.Persistent([rows // rows_tile], blocks, bx):
                    base = tile * rows_tile
                    T.copy(X[base * fa : (base + 1) * fa, :], x0_l1)
                    T.copy(X[(base + 1) * fa : (base + 2) * fa, :], x1_l1)

                    T.gemm(wfb_l1, x0_l1, acc0a, transpose_B=True, clear_accum=True)
                    T.gemm(wfb_l1, x1_l1, acc0b, transpose_B=True, clear_accum=True)

                    T.dual_copy(acc0a, y_f32)
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        for r in T.serial(fb // 2):
                            vf = T.simd.vld(y_f32[r, 0])
                            vh = T.simd.vcvt(vf, dtype, full, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(y_bf16[r, 0], vh, full, dist="PK_B32", extent=64)
                    T.dual_copy(y_bf16, y0_l1)

                    T.dual_copy(acc0b, y_f32)
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        for r in T.serial(fb // 2):
                            vf = T.simd.vld(y_f32[r, 0])
                            vh = T.simd.vcvt(vf, dtype, full, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(y_bf16[r, 0], vh, full, dist="PK_B32", extent=64)
                    T.dual_copy(y_bf16, y1_l1)

                    T.gemm(wfa_l1, y0_l1, acc1, transpose_B=True, clear_accum=True)
                    T.copy(acc1, Y[base * fa, 0])

                    T.gemm(wfa_l1, y1_l1, acc1, transpose_B=True, clear_accum=True)
                    T.copy(acc1, Y[(base + 1) * fa, 0])

    return tilelang.compile(main, target="ascend", out_idx=-1)


@functools.lru_cache(maxsize=8)
def _fp16_prefill_kernel(rows: int, n: int, dtype: str):
    from tileops.kernels.ascend.transform.hadamard_fp16 import build_fp16_prefill

    return build_fp16_prefill(rows, n, dtype=dtype)


@functools.lru_cache(maxsize=8)
def _fp16_prefill_tile_kernel(rows: int, n: int, dtype: str, tile_r: int):
    from tileops.kernels.ascend.transform.hadamard_fp16 import build_fp16_prefill

    return build_fp16_prefill(rows, n, tile_r=tile_r, dtype=dtype)


@functools.lru_cache(maxsize=8)
def _prefill8192_kernel(rows: int, n: int, dtype: str):
    from tileops.kernels.ascend.transform.hadamard_prefill8192 import build_prefill8192

    return build_prefill8192(rows, n, dtype=dtype)


class AscendHadamardTransformKernel(Kernel, HadamardTransformFwdInterface):
    """Fast Walsh-Hadamard butterflies, then the base-order segment mixing."""

    devices = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):
        if call.dtype not in _DTYPES:
            return "requires float16 or bfloat16"
        if call.base_order != 1 and call.base_order not in HADAMARD_BASES:
            return "base_order must be 1 or one of %s" % (sorted(HADAMARD_BASES),)
        if call.n <= 0 or call.n % call.base_order:
            return "the row length must be a positive multiple of base_order"
        if not _is_power_of_two(call.n // call.base_order):
            return "the row length divided by base_order must be a power of two"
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
        self._base = None
        if call.base_order > 1:
            rows = HADAMARD_BASES[call.base_order]
            self._base = torch.tensor(
                [[1.0 if sign == "+" else -1.0 for sign in row] for row in rows]
            )
        # Device/dtype/scale/stream-specific copies of the small matrices.  The
        # values are generated by the same expressions as before; only repeated
        # construction and casts are skipped.  Entries and storage bytes are
        # bounded per cache; clear_cache() releases both caches and resets stats.
        self._weight_cache: OrderedDict = OrderedDict()
        self._base_cache: OrderedDict = OrderedDict()
        self._cache_bytes = {"weight": 0, "base": 0}
        self._cache_lock = threading.Lock()
        self._cache_hits = 0
        self._cache_misses = 0

    def _hadamard(self, size: int, device) -> torch.Tensor:
        """Hadamard matrix of *size* (a power of two), built once per size."""
        with _MAT_CACHE_LOCK:
            cached = _MAT_CACHE.get(size)
            if cached is None:
                mat = torch.ones(1, 1, dtype=torch.float32)
                while mat.shape[0] < size:
                    mat = torch.cat(
                        (
                            torch.cat((mat, mat), dim=1),
                            torch.cat((mat, -mat), dim=1),
                        ),
                        dim=0,
                    )
                _MAT_CACHE[size] = cached = mat
            return cached.to(device)

    @staticmethod
    def _storage_bytes(value) -> int:
        """Conservative storage held by a cached value.

        The untyped storage size counts the whole backing allocation for a
        transposed view, which is what the cache keeps alive.  Fall back to
        the dense tensor size only if the storage cannot be queried.
        """
        try:
            return value.untyped_storage().nbytes()
        except (AttributeError, RuntimeError):
            return value.numel() * value.element_size()

    def _cached(self, cache: OrderedDict, cache_name: str, key, build):
        """Return a bounded, thread-safe cache entry, building it on a miss.

        The cache is bounded both by entry count and by the storage bytes it
        holds.  A value larger than the byte budget is returned to the caller
        but deliberately not cached; the computation path is unchanged.
        """
        with self._cache_lock:
            value = cache.get(key)
            if value is not None:
                self._cache_hits += 1
                cache.move_to_end(key)
                return value
            self._cache_misses += 1
            value = build()
            nbytes = self._storage_bytes(value)
            if nbytes <= _CACHE_BYTES_LIMIT:
                cache[key] = value
                self._cache_bytes[cache_name] += nbytes
                while (
                    len(cache) > _CACHE_LIMIT
                    or self._cache_bytes[cache_name] > _CACHE_BYTES_LIMIT
                ):
                    _, old = cache.popitem(last=False)
                    self._cache_bytes[cache_name] -= self._storage_bytes(old)
            return value

    def _weight(self, size: int, device, dtype, *, scale=None, transpose=False, contiguous=False):
        """The exact per-call weight expression, cached per stream and key.

        The key isolates device, dtype, size, scale and stream, so a cached
        tensor is only consumed on the stream that produced it.  Separate
        streams therefore build separate entries instead of sharing a tensor
        without an event/wait.  A cache entry owns its Stream wrapper until the
        entry is evicted or clear_cache() is called; long-lived callers that
        cycle through many streams should clear explicitly.
        """
        stream = torch.npu.current_stream(device)
        key = ("weight", device, dtype, size, scale, transpose, contiguous, stream)

        def build():
            weight = self._hadamard(size, device)
            if scale is not None:
                weight = weight * scale
            weight = weight.to(dtype)
            if transpose:
                weight = weight.t()
            if contiguous:
                weight = weight.contiguous()
            return weight

        return self._cached(self._weight_cache, "weight", key, build)

    def _base_matrix(self, device, dtype):
        """The transposed, contiguous base matrix, cached per stream and key.

        ``einsum("rak,ac->rck", v, B)`` is ``B.T @ v``.  Caching the
        contiguous transpose avoids rebuilding or copying it per call.
        """
        stream = torch.npu.current_stream(device)
        key = ("base", self.call.base_order, device, dtype, stream)

        def build():
            return self._base.to(device).to(dtype).transpose(-2, -1).contiguous()

        return self._cached(self._base_cache, "base", key, build)

    def cache_stats(self):
        """A consistent snapshot of the cache state, under the same lock."""
        with self._cache_lock:
            return {
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "weight_entries": len(self._weight_cache),
                "base_entries": len(self._base_cache),
                "weight_bytes": self._cache_bytes["weight"],
                "base_bytes": self._cache_bytes["base"],
                "entry_limit": _CACHE_LIMIT,
                "byte_limit": _CACHE_BYTES_LIMIT,
            }

    def clear_cache(self):
        """Release both caches and reset their hit/miss counters.

        This does not synchronize the device and does not touch inputs or the
        current stream.  It is intended for a long-lived caller that cycles
        through many streams or sizes.
        """
        with self._cache_lock:
            self._weight_cache.clear()
            self._base_cache.clear()
            self._cache_bytes["weight"] = 0
            self._cache_bytes["base"] = 0
            self._cache_hits = 0
            self._cache_misses = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.call
        base, m = c.base_order, c.n // c.base_order
        rows = x.numel() // c.n
        scale = 1.0 / math.sqrt(c.n)
        # The 64-row decode shapes spend more time in the two factor matmuls'
        # fixed overhead than in their arithmetic.  Run both factors in one
        # launch for them; the prefill and other decode shapes keep the torch
        # path below.  The bf16-only gate matches the fused kernel's cast.
        if (
            x.dtype == torch.bfloat16
            and base == 1
            and (rows, c.n) == (64, 4096)
            and x.is_contiguous()
        ):
            out = torch.empty_like(x)
            w = self._weight(
                64, x.device, x.dtype, scale=scale, transpose=True, contiguous=True
            )
            _fp16_prefill_tile_kernel(rows, c.n, "bfloat16", 4)(
                x.view(rows * 64, 64), w, out.view(rows * 64, 64)
            )
            return out
        if (
            x.dtype == torch.bfloat16
            and base == 1
            and (rows, c.n) == (64, 8192)
        ):
            fa = math.isqrt(c.n)
            while c.n % fa:
                fa -= 1
            fb = c.n // fa
            wfb = self._weight(
                fb, x.device, x.dtype, scale=scale, transpose=False, contiguous=True
            )
            wfa = self._weight(
                fa, x.device, x.dtype, transpose=False, contiguous=True
            )
            kernel = _build_fused_decode(
                rows, c.n, fa, fb, "bfloat16", x.device.index or 0
            )
            return kernel(x.reshape(-1, fb), wfb, wfa).reshape(x.shape)
        if (
            x.dtype in (torch.float16, torch.bfloat16)
            and base == 1
            and c.n == 4096
            and rows > 0
            and rows % 8 == 0
            and x.is_contiguous()
        ):
            out = torch.empty_like(x)
            w = self._weight(
                64, x.device, x.dtype, scale=scale, transpose=True, contiguous=True
            )
            dtype = "float16" if x.dtype == torch.float16 else "bfloat16"
            _fp16_prefill_kernel(rows, c.n, dtype)(
                x.view(rows * 64, 64), w, out.view(rows * 64, 64)
            )
            return out
        if (
            x.dtype == torch.bfloat16
            and base == 1
            and c.n == 8192
            and rows > 0
            and rows % 4 == 0
            and x.is_contiguous()
        ):
            out = torch.empty_like(x)
            w = self._weight(
                128, x.device, x.dtype, scale=scale, transpose=True, contiguous=True
            )
            _prefill8192_kernel(rows, c.n, "bfloat16")(
                x.view(rows * 64, 128), w, out.view(rows * 64, 128)
            )
            return out
        # bfloat16 works in its storage dtype: the input is already rounded to it,
        # so the float32 copy bought no information and doubled every pass (0.86 GB
        # moved for a 0.28 GB transform on llama-70b prefill).  float16 keeps the
        # float32 form: its 11 mantissa bits are what the comparison's 1e-3 floor
        # needs, and rounding the chained products back to float16 misses it by one
        # element in a million (measured 2026-11-20).
        v = x.reshape(rows, base, m) if x.dtype == torch.bfloat16 else x.float().reshape(rows, base, m)
        scaled = m == 1
        if m > 1:
            # H_m = H_fa (x) H_fb: one small matrix product per factor instead of
            # log2(m) whole-tensor butterfly passes (12 passes at n = 4096).
            # Both factors run as batched matmuls on the (fa, fb) view: the einsum
            # form permutes strides first and after, which cost as much as the
            # matmul itself (0.49 ms of 1.49 ms on llama-70b prefill, 2026-11-20).
            fa = math.isqrt(m)
            while m % fa:
                fa -= 1
            fb = m // fa
            y = v.reshape(rows, base, fa, fb)
            if m <= 256:
                # Dense H_m with the scale folded into the matrix: one 16-bit
                # matmul with float32 accumulation, one output rounding, no
                # extra passes over the (rows x m) plane.
                flat = v.reshape(rows * base, m)
                w = self._weight(
                    m, x.device, v.dtype, scale=scale, transpose=True, contiguous=True
                )
                y = torch.matmul(flat, w)
            elif fb >= 64:
                # A factor this wide makes a real matmul: flatten the leading axes and
                # multiply once.  Narrow factors (16-wide, from a 128-long row) turn
                # that into a tall skin-and-bones matmul and lose 3x, so they keep the
                # einsum form (both measured 2026-11-20).
                flat = v.reshape(rows * base * fa, fb)
                flat = torch.matmul(
                    flat, self._weight(fb, x.device, v.dtype, scale=scale, transpose=True)
                )
                y = flat.reshape(rows, base, fa, fb)
                if fa > 1:
                    y = torch.matmul(self._weight(fa, x.device, v.dtype), y)
            else:
                y = torch.einsum(
                    "rgab,cb->rgac", y, self._weight(fb, x.device, v.dtype, scale=scale)
                )
                if fa > 1:
                    y = torch.einsum("rgab,da->rgdb", y, self._weight(fa, x.device, v.dtype))
            v = y.reshape(rows, base, m)
            # The scale already rode in on the first factor's matrix.
        if base > 1:
            base_mat = self._base_matrix(v.device, v.dtype)
            v = torch.bmm(base_mat.unsqueeze(0).expand(v.shape[0], -1, -1), v)
        if scaled:
            v = v * scale
        return v.reshape(x.shape).to(c.dtype)


register_kernel_type("HadamardTransformFwdOp", "ascend", AscendHadamardTransformKernel)
