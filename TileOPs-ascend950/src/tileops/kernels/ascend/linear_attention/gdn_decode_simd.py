"""SIMD decode. Each core owns 64 independent columns of one FP32 state."""
from functools import lru_cache
import tilelang
import tilelang.ascend.language as T


@lru_cache(maxsize=32)
def decode(batch, heads, hv, width, dtype, scale, initial):
    if initial and width == 128 and 16 <= hv <= 128 and hv % 16 == 0 and batch * hv >= 56:
        return _decode_full(batch, heads, hv, dtype, scale)
    blocks = width // 64
    jobs = batch * hv * blocks
    grid = min(56, jobs)

    @T.prim_func
    def main(
        Q: T.Tensor((batch, 1, heads, width), dtype),
        K: T.Tensor((batch, 1, heads, width), dtype),
        V: T.Tensor((batch, 1, hv, width), dtype),
        G: T.Tensor((batch, 1, hv), dtype),
        Beta: T.Tensor((batch, 1, hv), dtype),
        State: T.Tensor((batch, hv, width, width), "float32"),
        Out: T.Tensor((batch, 1, hv, width), dtype),
        Final: T.Tensor((batch, hv, width, width), "float32"),
    ):
        with T.Kernel(grid) as bx:
            x = T.alloc_shared((width, 64), "float32")
            qu = T.alloc_shared((width,), "float32")
            ku = T.alloc_shared((width,), "float32")
            vu = T.alloc_shared((64,), "float32")
            params = T.alloc_shared((8,), "float32")
            out = T.alloc_shared((64,), dtype)
            for step in T.serial((jobs + grid - 1) // grid):
                job = step * grid + bx
                if job < jobs:
                    b = job // (hv * blocks)
                    h = job // blocks % hv
                    hk = h // (hv // heads)
                    col = job % blocks * 64
                    if initial:
                        T.copy(State[b, h, :, col:col + 64], x)
                    with T.SimtVF(threads=128):
                        for i in T.Parallel(width):
                            qu[i] = T.cast(Q[b, 0, hk, i], "float32")
                            ku[i] = T.cast(K[b, 0, hk, i], "float32")
                        for i in T.Parallel(64):
                            vu[i] = T.cast(V[b, 0, h, col + i], "float32")
                        if T.get_thread_binding() == 0:
                            params[0] = T.exp(T.cast(G[b, 0, h], "float32"))
                            params[1] = T.cast(Beta[b, 0, h], "float32")
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        zero = T.simd.vdup(T.float32(0), "float32")
                        decay = T.simd.vld(params[0], dist="BRC_B32")
                        beta = T.simd.vld(params[1], dist="BRC_B32")
                        sums = T.simd.alloc_local((4,), "float32")
                        for lane in T.unroll(4, explicit=True):
                            sums[lane] = zero
                        if initial:
                            for r in T.serial(width // 4):
                                for lane in T.unroll(4, explicit=True):
                                    i = r * 4 + lane
                                    T.simd.vmula(sums[lane], T.simd.vld(x[i, 0]), T.simd.vld(ku[i], dist="BRC_B32"), m)
                        old = T.simd.vadd(T.simd.vadd(sums[0], sums[1], m), T.simd.vadd(sums[2], sums[3], m), m)
                        update = T.simd.vmul(beta, T.simd.vsub(T.simd.vld(vu[0]), T.simd.vmul(decay, old, m), m), m)
                        for lane in T.unroll(4, explicit=True):
                            sums[lane] = zero
                        for r in T.serial(width // 4):
                            for lane in T.unroll(4, explicit=True):
                                i = r * 4 + lane
                                outer = T.simd.vmul(T.simd.vld(ku[i], dist="BRC_B32"), update, m)
                                if initial:
                                    updated = T.simd.vadd(outer, T.simd.vmul(decay, T.simd.vld(x[i, 0]), m), m)
                                else:
                                    updated = outer
                                T.simd.vsts(x[i, 0], updated, m)
                                T.simd.vmula(sums[lane], updated, T.simd.vld(qu[i], dist="BRC_B32"), m)
                        value = T.simd.vadd(T.simd.vadd(sums[0], sums[1], m), T.simd.vadd(sums[2], sums[3], m), m)
                        scaled = T.simd.vmuls(value, T.float32(scale), m)
                        T.simd.vsts(out[0], T.simd.vcvt(scaled, dtype, sat=False), m, dist="PK_B32")
                    T.copy(x, Final[b, h, :, col:col + 64])
                    T.copy(out, Out[b, 0, h, col:col + 64])
    return tilelang.compile(main, target="ascend")


def _decode_full(batch, heads, hv, dtype, scale):
    """One contiguous state per job. Both 64-column halves reuse the same Q and K."""
    jobs = batch * hv
    width = 128
    grid = 56

    @T.prim_func
    def main(
        Q: T.Tensor((batch, 1, heads, width), dtype),
        K: T.Tensor((batch, 1, heads, width), dtype),
        V: T.Tensor((batch, 1, hv, width), dtype),
        G: T.Tensor((batch, 1, hv), dtype),
        Beta: T.Tensor((batch, 1, hv), dtype),
        State: T.Tensor((batch, hv, width, width), "float32"),
        Out: T.Tensor((batch, 1, hv, width), dtype),
        Final: T.Tensor((batch, hv, width, width), "float32"),
    ):
        with T.Kernel(grid) as bx:
            x = T.alloc_shared((128, 128), "float32")
            q = T.alloc_shared((128,), dtype)
            k = T.alloc_shared((128,), dtype)
            v = T.alloc_shared((128,), dtype)
            gu = T.alloc_shared((hv,), dtype)
            bu = T.alloc_shared((hv,), dtype)
            y = T.alloc_shared((128,), dtype)
            for step in T.Pipelined((jobs + grid - 1) // grid, num_stages=2):
                job = step * grid + bx
                if job < jobs:
                    b = job // hv
                    h = job % hv
                    hk = h // (hv // heads)
                    T.copy(Q[b, 0, hk, :], q)
                    T.copy(K[b, 0, hk, :], k)
                    T.copy(V[b, 0, h, :], v)
                    T.copy(G[b, 0, :], gu)
                    T.copy(Beta[b, 0, :], bu)
                    T.copy(State[b, h, :, :], x)
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        zero = T.simd.vdup(T.float32(0), "float32")
                        decay = T.simd.vexp(T.simd.vcvt(T.simd.vld(gu[h], dist="BRC_B16"), "float32", part=0), m)
                        beta = T.simd.vcvt(T.simd.vld(bu[h], dist="BRC_B16"), "float32", part=0)
                        acc = T.simd.alloc_local((8,), "float32")
                        update = T.simd.alloc_local((2,), "float32")
                        for j in T.unroll(8, explicit=True):
                            acc[j] = zero
                        for r in T.serial(32):
                            for lane in T.unroll(4, explicit=True):
                                i = 4 * r + lane
                                ki = T.simd.vcvt(T.simd.vld(k[i], dist="BRC_B16"), "float32", part=0)
                                for half in T.unroll(2, explicit=True):
                                    T.simd.vmula(acc[half * 4 + lane], T.simd.vld(x[i, half * 64]), ki, m)
                        for half in T.unroll(2, explicit=True):
                            z = half * 4
                            old = T.simd.vadd(T.simd.vadd(acc[z], acc[z + 1], m), T.simd.vadd(acc[z + 2], acc[z + 3], m), m)
                            vi = T.simd.vcvt(T.simd.vld(v[half * 64], dist="UNPK_B16"), "float32", part=0)
                            update[half] = T.simd.vmul(beta, T.simd.vsub(vi, T.simd.vmul(decay, old, m), m), m)
                        for j in T.unroll(8, explicit=True):
                            acc[j] = zero
                        for r in T.serial(32):
                            for lane in T.unroll(4, explicit=True):
                                i = 4 * r + lane
                                ki = T.simd.vcvt(T.simd.vld(k[i], dist="BRC_B16"), "float32", part=0)
                                qi = T.simd.vcvt(T.simd.vld(q[i], dist="BRC_B16"), "float32", part=0)
                                for half in T.unroll(2, explicit=True):
                                    outer = T.simd.vmul(ki, update[half], m)
                                    row = T.simd.vadd(outer, T.simd.vmul(decay, T.simd.vld(x[i, half * 64]), m), m)
                                    T.simd.vsts(x[i, half * 64], row, m)
                                    T.simd.vmula(acc[half * 4 + lane], row, qi, m)
                        for half in T.unroll(2, explicit=True):
                            z = half * 4
                            value = T.simd.vadd(T.simd.vadd(acc[z], acc[z + 1], m), T.simd.vadd(acc[z + 2], acc[z + 3], m), m)
                            scaled = T.simd.vmuls(value, T.float32(scale), m)
                            T.simd.vsts(y[half * 64], T.simd.vcvt(scaled, dtype, sat=False), m, dist="PK_B32")
                    T.copy(x, Final[b, h, :, :])
                    T.copy(y, Out[b, 0, h, :])
    return tilelang.compile(main, target="ascend")

@lru_cache(maxsize=32)
def decode_vfirst(batch, heads, hv, dtype, scale):
    """Update 64 V-major rows per job, leaving K contiguous in state memory."""
    jobs = batch * hv * 2
    grid = min(jobs, 56)
    padded = (hv + 15) // 16 * 16
    width = 128
    @T.prim_func
    def main(
        Q: T.Tensor((batch, 1, heads, width), dtype),
        K: T.Tensor((batch, 1, heads, width), dtype),
        V: T.Tensor((batch, 1, hv, width), dtype),
        G: T.Tensor((batch, 1, hv), dtype),
        Beta: T.Tensor((batch, 1, hv), dtype),
        State: T.Tensor((batch, hv, width, width), "float32"),
        Out: T.Tensor((batch, 1, hv, width), dtype),
        Final: T.Tensor((batch, hv, width, width), "float32"),
    ):
        with T.Kernel(grid) as bx:
            x = T.alloc_shared((64, 128), "float32")
            q = T.alloc_shared((128,), dtype)
            k = T.alloc_shared((128,), dtype)
            v = T.alloc_shared((64,), dtype)
            gu = T.alloc_shared((padded,), dtype)
            bu = T.alloc_shared((padded,), dtype)
            y = T.alloc_shared((64,), dtype)
            for step in T.serial((jobs + grid - 1) // grid):
                job = step * grid + bx
                if job < jobs:
                    b = job // (hv * 2)
                    h = job // 2 % hv
                    hk = h // (hv // heads)
                    begin = job % 2 * 64
                    T.copy(Q[b, 0, hk, :], q)
                    T.copy(K[b, 0, hk, :], k)
                    T.copy(V[b, 0, h, begin:begin + 64], v)
                    T.copy(G[b, 0, :], gu[0:hv])
                    T.copy(Beta[b, 0, :], bu[0:hv])
                    T.copy(State[b, h, begin:begin + 64, :], x)
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        lanes = T.simd.vci(T.int32(0), "int32")
                        decay = T.simd.vexp(T.simd.vcvt(T.simd.vld(gu[h], dist="BRC_B16"), "float32", part=0), m)
                        beta = T.simd.vcvt(T.simd.vld(bu[h], dist="BRC_B16"), "float32", part=0)
                        k0 = T.simd.vcvt(T.simd.vld(k[0], dist="UNPK_B16"), "float32", part=0)
                        k1 = T.simd.vcvt(T.simd.vld(k[64], dist="UNPK_B16"), "float32", part=0)
                        q0 = T.simd.vcvt(T.simd.vld(q[0], dist="UNPK_B16"), "float32", part=0)
                        q1 = T.simd.vcvt(T.simd.vld(q[64], dist="UNPK_B16"), "float32", part=0)
                        values = T.simd.alloc_local((1,), "float32")
                        values[0] = T.simd.vdup(T.float32(0), "float32")
                        for r in T.serial(64):
                            v0 = T.simd.vcvt(T.simd.vld(v[r], dist="BRC_B16"), "float32", part=0)
                            a = T.simd.vld(x[r, 0])
                            b1 = T.simd.vld(x[r, 64])
                            dots = T.simd.vadd(T.simd.vmul(a, k0, m), T.simd.vmul(b1, k1, m), m)
                            old = T.simd.vdupv(T.simd.vcadd(dots, m), m)
                            residual = T.simd.vmul(T.simd.vsub(v0, T.simd.vmul(decay, old, m), m), beta, m)
                            y0 = T.simd.vadd(T.simd.vmul(decay, a, m), T.simd.vmul(k0, residual, m), m)
                            y1 = T.simd.vadd(T.simd.vmul(decay, b1, m), T.simd.vmul(k1, residual, m), m)
                            T.simd.vsts(x[r, 0], y0, m)
                            T.simd.vsts(x[r, 64], y1, m)
                            parts = T.simd.vadd(T.simd.vmul(y0, q0, m), T.simd.vmul(y1, q1, m), m)
                            result = T.simd.vdupv(T.simd.vcadd(parts, m), m)
                            one = T.simd.vcmps(lanes, T.cast(r, "int32"), m, "eq")
                            values[0] = T.simd.vsel(result, values[0], one)
                        scaled = T.simd.vmuls(values[0], T.float32(scale), m)
                        T.simd.vsts(y[0], T.simd.vcvt(scaled, dtype, sat=False), m, dist="PK_B32")
                    T.copy(x, Final[b, h, begin:begin + 64, :])
                    T.copy(y, Out[b, 0, h, begin:begin + 64])
    return tilelang.compile(main, target="ascend")
