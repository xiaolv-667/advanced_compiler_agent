"""Chunked prefill with a resident state and optional balanced head segments."""
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T


def make_prefill(B, S, H, HV, D, dtype, scale, initial, grid_=28, segmented=False):
    assert D in (64, 128) and S > 64 and HV % H == 0
    tail = S % 64
    if tail or D == 64:
        assert not segmented and B * HV >= 16
    # Value columns are independent in every state and output update.
    tiles = 2 if B * HV == 8 else 1
    W = D // tiles
    # A group shares the two ungated score matrices only. At low
    # occupancy, padding the last grid can cost more than this saves.
    ratio = HV // H
    group = 1
    if D == 128 and not tail and B >= 8 and HV % 16 == 0 and not initial and not segmented:
        candidate = 3 if ratio == 3 else (2 if ratio % 2 == 0 else 1)
        single_steps = (B * HV + grid_ - 1) // grid_
        group_steps = (B * HV // candidate + grid_ - 1) // grid_
        # In units of 65536 FLOPs per chunk: 32 shared, 125 per head.
        if group_steps * (32 + candidate * 125) < single_steps * 157:
            group = candidate
    jobs = B * HV * tiles // group
    tri_pitch = 32 if group == 3 else 64
    state_rows = D * (3 if group == 3 else 1)
    grid = min(grid_, jobs)
    R = D // 2
    quant = 1 if dtype == "float16" else 16
    span = min(HV, 16)
    # Reuse the UB fetch for head pairs and large ungrouped batches.
    shared_read = D == 64 or tail != 0 or group == 2 or (group == 1 and B * HV >= 1024)

    chunks = (S + 63) // 64
    steps = 1 if segmented else (jobs + grid - 1) // grid
    if segmented:
        assert B == 1 and HV in (32, 48, 64) and S >= 8192 and not initial

    @T.macro
    def prepare(gb, bb, gp, bp, eg, q, k, qk, raw, qgn, ken, att, cross, tri, diag, h, start, sid):
        # Gather a single head from aligned gate rows. Both
        # lanes of each pair select the same in-bounds element.
        with T.SimdVF():
            m = T.simd.pset(32)
            m16 = T.simd.pset(16)
            order = T.simd.vci(T.int16(0), "int16")
            pairs = T.simd.vshrs(order, T.int16(1), m16)
            slots = T.simd.vadds(T.simd.vmuls(pairs, T.int16(span), m16), T.cast(h - start, "int16"), m16)
            idx = T.reinterpret(slots, "uint16x128")
            gv = T.simd.vgather2(gb[0, 0], idx, m16)
            bv = T.simd.vgather2(bb[0, 0], idx, m16)
            T.simd.vsts(bp[0], T.simd.vcvt(bv, "float32", part=0), m)
            sums = T.simd.alloc_local((1,), "float32")
            sums[0] = T.simd.vcvt(gv, "float32", part=0)
            zero = T.simd.vdup(T.float32(0), "float32")
            lanes = T.simd.vci(T.int32(0), "int32")
            within = T.simd.vand(lanes, T.simd.vdup(T.int32(31), "int32"), m)
            for step2 in T.unroll(5, explicit=True):
                distance = 1 << step2
                ind = T.simd.vmaxs(T.simd.vadds(lanes, T.int32(-distance), m), T.int32(0), m)
                prior = T.simd.vselr(sums[0], ind)
                keep = T.simd.vcmps(within, T.int32(distance), m, "ge")
                sums[0] = T.simd.vadd(sums[0], T.simd.vsel(prior, zero, keep), m)
            half_sum = T.simd.vselr(sums[0], T.simd.vdup(T.int32(31), "int32"))
            carry32 = T.simd.vsel(zero, half_sum, T.simd.update_mask(32, 32))
            prefix64 = T.simd.vadd(sums[0], carry32, m)
            T.simd.vsts(gp[0], prefix64, m)
            end64 = T.simd.vselr(prefix64, T.simd.vdup(T.int32(63), "int32"))
            gain = T.simd.vexp(prefix64, m)
            T.simd.vsts(eg[0], gain, m)
            qgain = T.simd.vmuls(gain, T.float32(scale), m)
            kgain = T.simd.vexp(T.simd.vsub(end64, prefix64, m), m)
            for r in T.serial(32):
                ri = T.simd.vdup(T.cast(sid * 32 + r, "int32"), "int32")
                gq = T.simd.vselr(qgain, ri)
                gk = T.simd.vselr(kgain, ri)
                if D == 64:
                    # One 64-wide row per FP32 vector.
                    mask64 = T.simd.update_mask(64, 16)
                    row = T.simd.vld(q[r, 0], dist="UNPK_B16")
                    scaled = T.simd.vmul(T.simd.vcvt(row, "float32", part=0), gq, m)
                    bits = T.reinterpret(T.simd.vcvt(scaled, dtype, sat=False), "uint32x64")
                    packed = T.reinterpret(T.simd.vpack(bits), dtype + "x128")
                    T.simd.vsstb(packed, qgn[r * 16], (33 << 16), mask64)
                    row = T.simd.vld(k[r, 0], dist="UNPK_B16")
                    scaled = T.simd.vmul(T.simd.vcvt(row, "float32", part=0), gk, m)
                    bits = T.reinterpret(T.simd.vcvt(scaled, dtype, sat=False), "uint32x64")
                    packed = T.reinterpret(T.simd.vpack(bits), dtype + "x128")
                    T.simd.vsstb(packed, ken[r * 16], (33 << 16), mask64)
                else:
                    # One contiguous row load. Each FP32 vector operates
                    # on either the even or the odd half-precision lanes.
                    m16 = T.simd.pset(16)
                    row = T.simd.vld(q[r, 0])
                    even = T.simd.vmul(T.simd.vcvt(row, "float32", part=0), gq, m)
                    odd = T.simd.vmul(T.simd.vcvt(row, "float32", part=1), gq, m)
                    lo = T.reinterpret(T.simd.vcvt(even, dtype, sat=False, part=0), "uint16x128")
                    hi = T.reinterpret(T.simd.vcvt(odd, dtype, sat=False, part=1), "uint16x128")
                    both = T.reinterpret(T.simd.vor(lo, hi, m16), dtype + "x128")
                    T.simd.vsstb(both, qgn[r * 16], (33 << 16), m16)
                    row = T.simd.vld(k[r, 0])
                    even = T.simd.vmul(T.simd.vcvt(row, "float32", part=0), gk, m)
                    odd = T.simd.vmul(T.simd.vcvt(row, "float32", part=1), gk, m)
                    lo = T.reinterpret(T.simd.vcvt(even, dtype, sat=False, part=0), "uint16x128")
                    hi = T.reinterpret(T.simd.vcvt(odd, dtype, sat=False, part=1), "uint16x128")
                    both = T.reinterpret(T.simd.vor(lo, hi, m16), dtype + "x128")
                    T.simd.vsstb(both, ken[r * 16], (33 << 16), m16)
        with T.SimdVF():
            m = T.simd.pset(32)
            zero = T.simd.vdup(T.float32(0), "float32")
            gates = T.simd.vld(gp[0])
            betas = T.simd.vld(bp[0])
            low = T.simd.update_mask(32, 32)
            if group == 3:
                tile_cols = T.simd.vand(T.simd.vci(T.int32(0), "int32"), T.simd.vdup(T.int32(31), "int32"), m)
                tile_ix = T.simd.vadds(tile_cols, T.cast(sid * 32, "int32"), m)
            for r in T.serial(32):
                now = T.simd.vld(gp[sid * 32 + r], dist="BRC_B32")
                decay = T.simd.vexp(T.simd.vsub(now, gates, m), m)
                causal = T.simd.update_mask(sid * 32 + r + 1, 32)
                dec = T.simd.vsel(decay, zero, causal)
                score = T.simd.vmuls(T.simd.vmul(T.simd.vld(qk[r, 0]), dec, m), T.float32(scale), m)
                narrow = T.simd.vcvt(score, dtype, sat=False)
                bits = T.reinterpret(narrow, "uint32x64")
                packed = T.reinterpret(T.simd.vpack(bits), dtype + "x128")
                m64 = T.simd.update_mask(64, 16)
                T.simd.vsstb(packed, att[r * 16], (33 << 16), m64)
                corr = T.simd.vmul(T.simd.vld(raw[r, 0]), dec, m)
                # The first 32 columns of the lower half are -L10.
                # Strictly lower diagonal blocks are scaled by beta_j.
                neg = T.simd.vsub(zero, corr, m)
                T.simd.vsts(cross[r, 0], T.simd.vcvt(neg, dtype, sat=False), low, dist="PK_B32")
                strict = T.simd.update_mask(sid * 32 + r, 32)
                corr_beta = T.simd.vmul(neg, betas, strict)
                if group == 3:
                    T.simd.vsts(tri[r, 0], T.simd.vselr(corr_beta, tile_ix), low)
                else:
                    T.simd.vsts(tri[r, 0], corr_beta, m)
        # A is strictly lower. Each 8x8 tile fits one 64-lane vector.
        # Keep the unit diagonal implicit through the block products.
        with T.SimdVF():
            m = T.simd.pset(32)
            lanes = T.simd.vci(T.int32(0), "int32")
            row = T.simd.vshrs(lanes, T.int32(3), m)
            r8 = T.simd.vmuls(row, T.int32(8), m)
            col = T.simd.vsub(lanes, r8, m)
            ix = T.reinterpret(T.simd.vadd(T.simd.vmuls(row, T.int32(tri_pitch), m), col, m), "uint32x64")
            d = T.simd.alloc_local((16,), "float32")
            y = T.simd.alloc_local((16,), "float32")
            z = T.simd.alloc_local((16,), "float32")
            column = 0 if group == 3 else sid * 32
            d[0] = T.simd.vgather2(tri[0, column + 0], ix, m)
            d[4] = T.simd.vgather2(tri[8, column + 0], ix, m)
            d[5] = T.simd.vgather2(tri[8, column + 8], ix, m)
            d[8] = T.simd.vgather2(tri[16, column + 0], ix, m)
            d[9] = T.simd.vgather2(tri[16, column + 8], ix, m)
            d[10] = T.simd.vgather2(tri[16, column + 16], ix, m)
            d[12] = T.simd.vgather2(tri[24, column + 0], ix, m)
            d[13] = T.simd.vgather2(tri[24, column + 8], ix, m)
            d[14] = T.simd.vgather2(tri[24, column + 16], ix, m)
            d[15] = T.simd.vgather2(tri[24, column + 24], ix, m)
            # Within each diagonal block, add paths through the next pivot.
            for kk0 in T.unroll(6, explicit=True):
                col0 = T.simd.vadds(r8, T.int32(kk0 + 1), m)
                row0 = T.simd.vadds(col, T.int32((kk0 + 1) * 8), m)
                T.simd.vmula(d[0], T.simd.vselr(d[0], col0), T.simd.vselr(d[0], row0), m)
                T.simd.vmula(d[5], T.simd.vselr(d[5], col0), T.simd.vselr(d[5], row0), m)
                T.simd.vmula(d[10], T.simd.vselr(d[10], col0), T.simd.vselr(d[10], row0), m)
                T.simd.vmula(d[15], T.simd.vselr(d[15], col0), T.simd.vselr(d[15], row0), m)
            # Right multiply the six off-diagonal blocks by the local inverses.
            y[4] = d[4]
            y[8] = d[8]
            y[9] = d[9]
            y[12] = d[12]
            y[13] = d[13]
            y[14] = d[14]
            for kk1 in T.unroll(7, explicit=True):
                col1 = T.simd.vadds(r8, T.int32(kk1 + 1), m)
                row1 = T.simd.vadds(col, T.int32((kk1 + 1) * 8), m)
                T.simd.vmula(y[4], T.simd.vselr(d[4], col1), T.simd.vselr(d[0], row1), m)
                T.simd.vmula(y[8], T.simd.vselr(d[8], col1), T.simd.vselr(d[0], row1), m)
                T.simd.vmula(y[9], T.simd.vselr(d[9], col1), T.simd.vselr(d[5], row1), m)
                T.simd.vmula(y[12], T.simd.vselr(d[12], col1), T.simd.vselr(d[0], row1), m)
                T.simd.vmula(y[13], T.simd.vselr(d[13], col1), T.simd.vselr(d[5], row1), m)
                T.simd.vmula(y[14], T.simd.vselr(d[14], col1), T.simd.vselr(d[10], row1), m)
            # Form the lower corners of the two 16x16 inverses.
            z[4] = y[4]
            z[14] = y[14]
            for kk2 in T.unroll(7, explicit=True):
                col2 = T.simd.vadds(r8, T.int32(kk2 + 0), m)
                row2 = T.simd.vadds(col, T.int32((kk2 + 0) * 8), m)
                T.simd.vmula(z[4], T.simd.vselr(d[5], col2), T.simd.vselr(y[4], row2), m)
                T.simd.vmula(z[14], T.simd.vselr(d[15], col2), T.simd.vselr(y[14], row2), m)
            # Complete the right product for the bottom left quadrant.
            for kk3 in T.unroll(8, explicit=True):
                col3 = T.simd.vadds(r8, T.int32(kk3 + 0), m)
                row3 = T.simd.vadds(col, T.int32((kk3 + 0) * 8), m)
                T.simd.vmula(y[8], T.simd.vselr(d[9], col3), T.simd.vselr(z[4], row3), m)
                T.simd.vmula(y[12], T.simd.vselr(d[13], col3), T.simd.vselr(z[4], row3), m)
            # Apply the lower 16x16 inverse on the left.
            z[8] = y[8]
            z[9] = y[9]
            z[12] = y[12]
            z[13] = y[13]
            for kk4 in T.unroll(8, explicit=True):
                col4 = T.simd.vadds(r8, T.int32(kk4 + 0), m)
                row4 = T.simd.vadds(col, T.int32((kk4 + 0) * 8), m)
                T.simd.vmula(z[8], T.simd.vselr(d[10], col4), T.simd.vselr(y[8], row4), m)
                T.simd.vmula(z[9], T.simd.vselr(d[10], col4), T.simd.vselr(y[9], row4), m)
                T.simd.vmula(z[12], T.simd.vselr(d[15], col4), T.simd.vselr(y[12], row4), m)
                T.simd.vmula(z[13], T.simd.vselr(d[15], col4), T.simd.vselr(y[13], row4), m)
                T.simd.vmula(z[12], T.simd.vselr(z[14], col4), T.simd.vselr(y[8], row4), m)
                T.simd.vmula(z[13], T.simd.vselr(z[14], col4), T.simd.vselr(y[9], row4), m)
            zero = T.simd.vdup(T.float32(0), "float32")
            eye = T.simd.vsel(T.simd.vdup(T.float32(1), "float32"), zero, T.simd.vcmp(row, col, m, "eq"))
            z[0] = T.simd.vadd(d[0], eye, m)
            z[5] = T.simd.vadd(d[5], eye, m)
            z[10] = T.simd.vadd(d[10], eye, m)
            z[15] = T.simd.vadd(d[15], eye, m)
            m16 = T.simd.pset(16)
            # Two 8x8 tiles use alternating half lanes in the same scatter.
            l16 = T.simd.vci(T.int16(0), "int16")
            pair_lane = T.simd.vshrs(l16, T.int16(1), m16)
            rows16 = T.simd.vshrs(l16, T.int16(4), m16)
            odd = T.simd.vand(l16, T.simd.vdup(T.int16(1), "int16"), m16)
            base_ix = T.simd.vadd(pair_lane, T.simd.vmuls(rows16, T.int16(24), m16), m16)
            ofs = T.simd.vadd(base_ix, T.simd.vmuls(odd, T.int16(8), m16), m16)
            b0 = T.simd.vgather2(bp[0], T.reinterpret(T.simd.vadds(row, T.cast(sid * 32 + 0, "int32"), m), "uint32x64"), m)
            b1 = T.simd.vgather2(bp[0], T.reinterpret(T.simd.vadds(row, T.cast(sid * 32 + 8, "int32"), m), "uint32x64"), m)
            b2 = T.simd.vgather2(bp[0], T.reinterpret(T.simd.vadds(row, T.cast(sid * 32 + 16, "int32"), m), "uint32x64"), m)
            b3 = T.simd.vgather2(bp[0], T.reinterpret(T.simd.vadds(row, T.cast(sid * 32 + 24, "int32"), m), "uint32x64"), m)
            half0 = T.reinterpret(T.simd.vcvt(T.simd.vmul(b0, z[0], m), dtype, sat=False, part=0), "uint16x128")
            half1 = T.reinterpret(T.simd.vcvt(zero, dtype, sat=False, part=1), "uint16x128")
            values0 = T.reinterpret(T.simd.vor(half0, half1, m16), dtype + "x128")
            dst0 = T.reinterpret(T.simd.vadds(ofs, T.int16(0), m16), "uint16x128")
            T.simd.vscatter(values0, diag[0, 0], dst0, m16)
            half2 = T.reinterpret(T.simd.vcvt(zero, dtype, sat=False, part=0), "uint16x128")
            half3 = T.reinterpret(T.simd.vcvt(zero, dtype, sat=False, part=1), "uint16x128")
            values2 = T.reinterpret(T.simd.vor(half2, half3, m16), dtype + "x128")
            dst2 = T.reinterpret(T.simd.vadds(ofs, T.int16(16), m16), "uint16x128")
            T.simd.vscatter(values2, diag[0, 0], dst2, m16)
            half4 = T.reinterpret(T.simd.vcvt(T.simd.vmul(b1, z[4], m), dtype, sat=False, part=0), "uint16x128")
            half5 = T.reinterpret(T.simd.vcvt(T.simd.vmul(b1, z[5], m), dtype, sat=False, part=1), "uint16x128")
            values4 = T.reinterpret(T.simd.vor(half4, half5, m16), dtype + "x128")
            dst4 = T.reinterpret(T.simd.vadds(ofs, T.int16(256), m16), "uint16x128")
            T.simd.vscatter(values4, diag[0, 0], dst4, m16)
            half6 = T.reinterpret(T.simd.vcvt(zero, dtype, sat=False, part=0), "uint16x128")
            half7 = T.reinterpret(T.simd.vcvt(zero, dtype, sat=False, part=1), "uint16x128")
            values6 = T.reinterpret(T.simd.vor(half6, half7, m16), dtype + "x128")
            dst6 = T.reinterpret(T.simd.vadds(ofs, T.int16(272), m16), "uint16x128")
            T.simd.vscatter(values6, diag[0, 0], dst6, m16)
            half8 = T.reinterpret(T.simd.vcvt(T.simd.vmul(b2, z[8], m), dtype, sat=False, part=0), "uint16x128")
            half9 = T.reinterpret(T.simd.vcvt(T.simd.vmul(b2, z[9], m), dtype, sat=False, part=1), "uint16x128")
            values8 = T.reinterpret(T.simd.vor(half8, half9, m16), dtype + "x128")
            dst8 = T.reinterpret(T.simd.vadds(ofs, T.int16(512), m16), "uint16x128")
            T.simd.vscatter(values8, diag[0, 0], dst8, m16)
            half10 = T.reinterpret(T.simd.vcvt(T.simd.vmul(b2, z[10], m), dtype, sat=False, part=0), "uint16x128")
            half11 = T.reinterpret(T.simd.vcvt(zero, dtype, sat=False, part=1), "uint16x128")
            values10 = T.reinterpret(T.simd.vor(half10, half11, m16), dtype + "x128")
            dst10 = T.reinterpret(T.simd.vadds(ofs, T.int16(528), m16), "uint16x128")
            T.simd.vscatter(values10, diag[0, 0], dst10, m16)
            half12 = T.reinterpret(T.simd.vcvt(T.simd.vmul(b3, z[12], m), dtype, sat=False, part=0), "uint16x128")
            half13 = T.reinterpret(T.simd.vcvt(T.simd.vmul(b3, z[13], m), dtype, sat=False, part=1), "uint16x128")
            values12 = T.reinterpret(T.simd.vor(half12, half13, m16), dtype + "x128")
            dst12 = T.reinterpret(T.simd.vadds(ofs, T.int16(768), m16), "uint16x128")
            T.simd.vscatter(values12, diag[0, 0], dst12, m16)
            half14 = T.reinterpret(T.simd.vcvt(T.simd.vmul(b3, z[14], m), dtype, sat=False, part=0), "uint16x128")
            half15 = T.reinterpret(T.simd.vcvt(T.simd.vmul(b3, z[15], m), dtype, sat=False, part=1), "uint16x128")
            values14 = T.reinterpret(T.simd.vor(half14, half15, m16), dtype + "x128")
            dst14 = T.reinterpret(T.simd.vadds(ofs, T.int16(784), m16), "uint16x128")
            T.simd.vscatter(values14, diag[0, 0], dst14, m16)

    @T.macro
    def advance(state, native, delta, last, owner, emit):
        with T.SimdVF():
            m = T.simd.pset(32)
            factor = T.simd.vld(last[63], dist="BRC_B32")
            for i in T.serial(R):
                for p in T.serial(W // 64):
                    carry = T.simd.vmul(factor, T.simd.vld(state[owner * R + i, p * 64]), m)
                    updated = T.simd.vadd(carry, T.simd.vld(delta[i, p * 64]), m)
                    T.simd.vsts(state[owner * R + i, p * 64], updated, m)
                    if emit:
                        narrow = T.simd.vcvt(updated, dtype, sat=False)
                        bits = T.reinterpret(narrow, "uint32x64")
                        pack = T.reinterpret(T.simd.vpack(bits), dtype + "x128")
                        mask64 = T.simd.update_mask(64, 16)
                        T.simd.vsstb(pack, native[p * (R + 1) * 64 + i * 16], ((R + 1) << 16), mask64)

    @T.macro
    def read_rows(src, dst, b, pos, head):
        # A full b16 register would spill one row past a 64-wide panel.
        if pos + 32 > S:
            with T.SimdVF():
                m = T.simd.update_mask(D, 16)
                zeros = T.simd.vdup(T.cast(0, dtype), dtype)
                for r in T.serial(32):
                    T.simd.vsts(dst[r, 0], zeros, m)
        if pos < S:
            take = T.min(32, S - pos)
            T.copy(src[b, pos:pos + take, head, :], dst[:take, :])

    @T.macro
    def read_gates(G, Beta, gb, bb, b, pos, start):
        if pos + 64 > S:
            with T.SimtVF(threads=128):
                for r, c in T.Parallel(64, span):
                    gb[r, c] = 0.0
                    bb[r, c] = 0.0
        take = T.min(64, S - pos)
        T.copy(G[b, pos:pos + take, start:start + span], gb[:take, :])
        T.copy(Beta[b, pos:pos + take, start:start + span], bb[:take, :])

    @T.macro
    def run(Q, K, V, G, Beta, H0, O, HT, bx, sid, wave):
        state = T.alloc_shared((group * R, W), "float32")
        # Every scatter below already includes the row in its base
        # address. Only the block stride belongs in its upper 16 bits.
        native = T.alloc_shared(((R + 1) * W,), dtype)
        delta = T.alloc_shared((R, W), "float32")
        gb = T.alloc_shared((64, span), dtype)
        bb = T.alloc_shared((64, span), dtype)
        gp = T.alloc_shared((64,), "float32")
        last = T.alloc_shared((64,), "float32")
        eg = T.alloc_shared((64,), "float32")
        bp = T.alloc_shared((64,), "float32")
        q = T.alloc_shared((32, D), dtype)
        k = T.alloc_shared((32, D), dtype)
        v = T.alloc_shared((32, W), dtype)
        qk = T.alloc_shared((32, 64), "float32")
        tri = T.alloc_shared((32, tri_pitch), "float32")
        raw = T.alloc_shared((32, 64), "float32")
        # Padded NZ for the Cube. Each group of 16 columns has a
        # spare row in UB, and the copy drops that row on the way to L1.
        att = T.alloc_shared((33 * 64,), dtype)
        qgn = T.alloc_shared((33 * D,), dtype)
        ken = T.alloc_shared((33 * D,), dtype)
        resn = T.alloc_shared((33 * W,), dtype)
        diag = T.alloc_shared((32, 32), dtype)
        cross = T.alloc_shared((32, 32), dtype)

        ql = T.alloc_l1((64, D), dtype)
        kl = T.alloc_l1((64, D), dtype)
        hl = T.alloc_l1((state_rows, W), dtype)
        dl = T.alloc_l1((64, 32), dtype)
        xl = T.alloc_l1((64, 32), dtype)
        prod = T.alloc_l1((32, 32), dtype)
        rl = T.alloc_l1((64, W), dtype)
        zl = T.alloc_l1((64, W), dtype)
        al = T.alloc_l1((64, 64), dtype)
        qgl = T.alloc_l1((64, D), dtype)
        kel = T.alloc_l1((64, D), dtype)
        qa = T.alloc_l0a((64, D), dtype)
        ka = T.alloc_l0a((64, D), dtype)
        kea = T.alloc_l0a((64, D), dtype)
        kb = T.alloc_l0b((64, D), dtype)
        hb = T.alloc_l0b((D, W), dtype)
        da = T.alloc_l0a((32, 32), dtype)
        xb = T.alloc_l0b((32, 32), dtype)
        rb = T.alloc_l0b((32, W), dtype)
        aa = T.alloc_l0a((64, 64), dtype)
        cc = T.alloc_l0c((64, 64), "float32")
        pc = T.alloc_l0c((64, W), "float32")
        xc = T.alloc_l0c((32, 32), "float32")
        zc = T.alloc_l0c((32, W), "float32")
        lower = T.alloc_l0c((32, W), "float32")
        sc = T.alloc_l0c((D, W), "float32")
        for step in T.serial(steps):
            job = (step + wave) * grid + bx
            if step * grid + bx < jobs:
                b = 0 if segmented else job // (HV * tiles // group)
                seg_start = (job // HV) * chunks // 7 if segmented else 0
                seg_stop = (job // HV + 1) * chunks // 7 if segmented else chunks
                h = (job // tiles % (HV // group)) * group
                col_start = job % tiles * W
                hk = h // (HV // H)
                if initial or segmented:
                    T.dual_copy(H0[b, h, :, col_start:col_start + W], state)
                with T.SimdVF():
                    m = T.simd.pset(32)
                    for i in T.serial(R):
                        for p in T.serial(W // 64):
                            if initial or segmented:
                                base = T.simd.vld(state[i, p * 64])
                            else:
                                base = T.simd.vdup(T.float32(0), "float32")
                                for owner in T.unroll(group, explicit=True):
                                    T.simd.vsts(state[owner * R + i, p * 64], base, m)
                            narrow = T.simd.vcvt(base, dtype, sat=False)
                            bits = T.reinterpret(narrow, "uint32x64")
                            pack = T.reinterpret(T.simd.vpack(bits), dtype + "x128")
                            mask64 = T.simd.update_mask(64, 16)
                            T.simd.vsstb(pack, native[p * (R + 1) * 64 + i * 16], ((R + 1) << 16), mask64)
                # Carry the next K/Q in the same UB slots after their
                # gated forms have been scattered to L1.
                T.copy(K[b, seg_start * 64 + sid * 32:seg_start * 64 + sid * 32 + 32, hk, :], k)
                T.copy(Q[b, seg_start * 64 + sid * 32:seg_start * 64 + sid * 32 + 32, hk, :], q)
                T.dual_copy(k, kl)
                T.dual_copy(q, ql)
                T.copy(kl, ka)
                T.copy(kl, kb)
                T.copy(ql, qa)
                T.gemm(ka, kb, cc, transpose_B=True, clear_accum=True)
                T.dual_copy(cc, raw)
                T.gemm(qa, kb, cc, transpose_B=True, clear_accum=True)
                T.dual_copy(cc, qk)
                T.copy(V[b, seg_start * 64 + sid * 32:seg_start * 64 + sid * 32 + 32, h, col_start:col_start + W], v)
                block = 8 if group == 3 else span
                start = T.min(h // block * block, HV - span)
                T.copy(G[b, seg_start * 64:seg_start * 64 + 64, start:start + span], gb)
                T.copy(Beta[b, seg_start * 64:seg_start * 64 + 64, start:start + span], bb)
                # Prime the first score, gate, and triangular blocks.
                prepare(gb, bb, gp, bp, eg, q, k, qk, raw, qgn, ken, att, cross, tri, diag, h, start, sid)
                if group == 3:
                    # Three persistent L1 panels, backed by independent FP32 states.
                    for first in T.unroll(3, explicit=True):
                        T.ascend_nd2nz_post_copy(hl[first * D + sid * R, 0], native[0], R, W, state_rows, dtype)
                for turn in T.serial(seg_start * group, seg_stop * group):
                    n = turn // group
                    slot = turn % group
                    following = (turn + 1) % group
                    tv = ((turn + 1) // group) * 64 + sid * 32
                    t = n * 64 + sid * 32
                    if group != 3:
                        T.ascend_nd2nz_post_copy(hl[sid * R, 0], native[0], R, W, D, dtype)
                    if slot == group - 1 and turn + 1 < seg_stop * group:
                        if tail:
                            # An inactive token must contribute neither decay nor a state update.
                            read_gates(G, Beta, gb, bb, b, n * 64 + 64, start)
                            read_rows(K, k, b, t + 64, hk)
                            read_rows(Q, q, b, t + 64, hk)
                        else:
                            T.copy(G[b, n * 64 + 64:n * 64 + 128, start:start + span], gb)
                            T.copy(Beta[b, n * 64 + 64:n * 64 + 128, start:start + span], bb)
                            T.copy(K[b, t + 64:t + 96, hk, :], k)
                            T.copy(Q[b, t + 64:t + 96, hk, :], q)
                            if not shared_read:
                                T.copy(K[b, (n + 1) * 64:(n + 2) * 64, hk, :], kl)
                                T.copy(Q[b, (n + 1) * 64:(n + 2) * 64, hk, :], ql)
                    if group == 2 and turn > 0:
                        # Project this head while retiring the preceding head.
                        advance(state, native, delta, last, following, True)
                    if group == 3:
                        T.copy(hl[slot * D:slot * D + D, :], hb)
                    else:
                        T.copy(hl, hb)
                    T.gemm(ka, hb, pc, clear_accum=True)
                    if group == 3 and turn > 0:
                        # The last FP32 update was produced by turn-1. It will
                        # next be consumed by turn+2, on the same L1 panel.
                        prev = (turn + 2) % 3
                        advance(state, native, delta, last, prev, True)
                        if turn + 2 < seg_stop * group:
                            T.ascend_nd2nz_post_copy(hl[prev * D + sid * R, 0], native[0], R, W, state_rows, dtype)
                    T.dual_copy(pc, delta[:32, :])
                    T.ascend_nd2nz_post_copy(qgl[sid * 32, 0], qgn[0], 32, D, 64, dtype)
                    T.copy(qgl, qa)
                    T.gemm(qa, hb, pc, clear_accum=True)
                    if slot == group - 1 and turn + 1 < seg_stop * group:
                        if shared_read:
                            T.dual_copy(k, kl)
                            T.dual_copy(q, ql)
                        T.copy(kl, ka)
                        T.copy(kl, kb)
                        T.copy(ql, qa)
                        T.gemm(ka, kb, cc, transpose_B=True, clear_accum=True)
                        T.dual_copy(cc, raw)
                        T.gemm(qa, kb, cc, transpose_B=True, clear_accum=True)
                        T.dual_copy(cc, qk)
                    T.ascend_nd2nz_post_copy(kel[sid * 32, 0], ken[0], 32, D, 64, dtype)
                    T.ascend_nd2nz_post_copy(al[sid * 32, 0], att[0], 32, 64, 64, dtype)
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        T.simd.vsts(last[0], T.simd.vld(eg[0]), m)
                        for r in T.serial(32):
                            ge = T.simd.vld(eg[sid * 32 + r], dist="BRC_B32")
                            if W == 64:
                                for p in T.serial(W // 64):
                                    vi = T.simd.vcvt(T.simd.vld(v[r, p * 64], dist="UNPK_B16"), "float32", part=0)
                                    y = T.simd.vsub(vi, T.simd.vmul(ge, T.simd.vld(delta[r, p * 64]), m), m)
                                    narrow = T.simd.vcvt(y, dtype, sat=False)
                                    bits = T.reinterpret(narrow, "uint32x64")
                                    packed = T.reinterpret(T.simd.vpack(bits), dtype + "x128")
                                    m64 = T.simd.update_mask(64, 16)
                                    T.simd.vsstb(packed, resn[p * 33 * 64 + r * 16], (33 << 16), m64)
                            else:
                                m16 = T.simd.pset(16)
                                # Gather alternating FP32 columns in the same
                                # order as the even/odd lanes of a packed V row.
                                d0, d1 = T.simd.vld2(delta[r, 0], "DINTLV_B32")
                                vv = T.simd.vld(v[r, 0])
                                y0 = T.simd.vsub(T.simd.vcvt(vv, "float32", part=0), T.simd.vmul(ge, d0, m), m)
                                y1 = T.simd.vsub(T.simd.vcvt(vv, "float32", part=1), T.simd.vmul(ge, d1, m), m)
                                ev = T.reinterpret(T.simd.vcvt(y0, dtype, sat=False, part=0), "uint16x128")
                                od = T.reinterpret(T.simd.vcvt(y1, dtype, sat=False, part=1), "uint16x128")
                                row_y = T.reinterpret(T.simd.vor(ev, od, m16), dtype + "x128")
                                T.simd.vsstb(row_y, resn[r * 16], (33 << 16), m16)
                    T.ascend_nd2nz_post_copy(rl[sid * 32, 0], resn[0], 32, W, 64, dtype)
                    if turn + 1 < seg_stop * group:
                        if tail:
                            read_rows(V, v, b, tv, h)
                        else:
                            T.copy(V[b, tv:tv + 32, h + following, col_start:col_start + W], v)
                    T.dual_copy(diag, dl)
                    T.dual_copy(cross, xl)
                    # Z0 = D0 R0, Z1 = D1 R1 + (D1 cross) Z0.
                    T.copy(dl[0:32, :], da)
                    T.copy(rl[0:32, :], rb)
                    T.gemm(da, rb, zc, clear_accum=True)
                    T.copy(dl[32:64, :], da)
                    T.copy(xl[32:64, :], xb)
                    T.gemm(da, xb, xc, clear_accum=True)
                    # Preserve the NZ layout across Cube products. In NZ, 32 rows
                    # of one 16-column block occupy 512 half elements. The
                    # destination stride is measured in elements, so advance
                    # by the full number of rows times 16 in each NZ tile.
                    T.ascend_set_flag("M_FIX", 3)
                    # The first two products are ready for FIX. A separate
                    # accumulator allows D1 R1 to start during their writeback.
                    T.copy(rl[32:64, :], rb)
                    T.gemm(da, rb, lower, clear_accum=True)
                    T.ascend_wait_flag("M_FIX", 3)
                    T.evaluate(T.call_extern(
                        "void", "asc_copy_l0c2l1",
                        zl.access_ptr("w", offset=0), zc.access_ptr("r"),
                        W, 32, 64 * 16, 32,
                        T.call_extern("int32", "static_cast<asc_unit_flag_mode>", 0),
                        T.call_extern("int32", "static_cast<asc_quant_mode>", quant),
                        T.call_extern("int32", "static_cast<asc_relu_pre_mode>", 0),
                        False, False, False, False))
                    T.evaluate(T.call_extern(
                        "void", "asc_copy_l0c2l1",
                        prod.access_ptr("w", offset=0), xc.access_ptr("r"),
                        32, 32, 32 * 16, 32,
                        T.call_extern("int32", "static_cast<asc_unit_flag_mode>", 0),
                        T.call_extern("int32", "static_cast<asc_quant_mode>", quant),
                        T.call_extern("int32", "static_cast<asc_relu_pre_mode>", 0),
                        False, False, False, False))
                    T.ascend_set_flag("FIX_MTE1", 3)
                    T.ascend_wait_flag("FIX_MTE1", 3)
                    T.ascend_set_flag("FIX_M", 3)
                    T.ascend_wait_flag("FIX_M", 3)
                    T.copy(prod, da)
                    T.copy(zl[0:32, :], rb)
                    T.gemm(da, rb, lower, clear_accum=False)
                    T.ascend_set_flag("M_FIX", 3)
                    T.ascend_wait_flag("M_FIX", 3)
                    T.evaluate(T.call_extern(
                        "void", "asc_copy_l0c2l1",
                        zl.access_ptr("w", offset=32 * W), lower.access_ptr("r"),
                        W, 32, 64 * 16, 32,
                        T.call_extern("int32", "static_cast<asc_unit_flag_mode>", 0),
                        T.call_extern("int32", "static_cast<asc_quant_mode>", quant),
                        T.call_extern("int32", "static_cast<asc_relu_pre_mode>", 0),
                        False, False, False, False))
                    T.ascend_set_flag("FIX_MTE1", 3)
                    T.ascend_wait_flag("FIX_MTE1", 3)
                    T.ascend_set_flag("FIX_M", 3)
                    T.ascend_wait_flag("FIX_M", 3)
                    T.copy(zl, hb[0:64, :])
                    T.copy(al, aa)
                    T.gemm(aa, hb[0:64, :], pc, clear_accum=False)
                    T.copy(pc, O[b, n * 64:(n + 1) * 64, h + slot, col_start:col_start + W])
                    T.copy(kel, kea)
                    T.gemm(kea, hb[0:64, :], sc, transpose_A=True, clear_accum=True)
                    # The Cube is computing Z, O and the state increment. Prepare the
                    # next chunk and its inverse before consuming that increment.
                    if turn + 1 < seg_stop * group:
                        prepare(gb, bb, gp, bp, eg, q, k, qk, raw, qgn, ken, att, cross, tri, diag, h + following, start, sid)
                    T.dual_copy(sc, delta)
                    if group == 1:
                        advance(state, native, delta, last, slot, True)
                # Both grouped schedules finish the final state one turn late.
                if group == 2:
                    advance(state, native, delta, last, 1, False)
                if group == 3:
                    advance(state, native, delta, last, 2, False)
                if group == 1:
                    T.dual_copy(state, HT[b, h, :, col_start:col_start + W])
                else:
                    for owner in T.unroll(group, explicit=True):
                        T.copy(state[owner * R:(owner + 1) * R, :], HT[b, h + owner, sid * R:(sid + 1) * R, :])

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H, D), dtype),
        K: T.Tensor((B, S, H, D), dtype),
        V: T.Tensor((B, S, HV, D), dtype),
        G: T.Tensor((B, S, HV), dtype),
        Beta: T.Tensor((B, S, HV), dtype),
        H0: T.Tensor((B, HV, D, D), "float32"),
        O: T.Tensor((B, chunks * 64, HV, D), dtype),
        HT: T.Tensor((B, HV, D, D), "float32"),
    ):
        with T.MixedKernel(grid) as (bx, sid):
            run(Q, K, V, G, Beta, H0, O, HT, bx, sid, 0)

    @T.prim_func
    def segment(
        Q: T.Tensor((B, S, H, D), dtype),
        K: T.Tensor((B, S, H, D), dtype),
        V: T.Tensor((B, S, HV, D), dtype),
        G: T.Tensor((B, S, HV), dtype),
        Beta: T.Tensor((B, S, HV), dtype),
        O: T.Tensor((B, chunks * 64, HV, D), dtype),
        HT: T.Tensor((B, HV, D, D), "float32"),
        wave: T.int32,
    ):
        with T.MixedKernel(grid) as (bx, sid):
            # The previous segment is complete on this stream. A head has
            # at most one owner in this wave and updates only its own state.
            run(Q, K, V, G, Beta, HT, O, HT, bx, sid, wave)

    return segment if segmented else main


@lru_cache(maxsize=96)
def fused(*spec):
    b, s, heads, hv, d, dtype, scale, initial = spec
    if d == 128 and s % 64 == 0 and b == 1 and hv in (32, 48, 64) and not initial and s >= 8192:
        import torch
        kernel = tilelang.compile(make_prefill(*spec, segmented=True), target="ascend")

        def invoke(q, k, v, g, beta, unused):
            out = torch.empty_like(v)
            final = q.new_zeros((1, hv, d, d), dtype=torch.float32)
            for wave in range(hv // 4):
                kernel(q, k, v, g, beta, out, final, wave)
            return out, final

        invoke.get_kernel_source = kernel.get_kernel_source
        return invoke
    return tilelang.compile(make_prefill(*spec), target="ascend", out_idx=[6, 7])
