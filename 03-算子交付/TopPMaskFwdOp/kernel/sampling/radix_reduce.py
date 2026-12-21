"""Native-SIMD row-tile passes for radix counts, softmax mass and logit masks.

Every pass walks a row tile in 64-lane float32 registers. A full tile (a multiple
of 64 elements) takes the unguarded path; only the vocab tail evaluates a runtime
predicate. Reductions fold element-wise into one 64-lane register and reduce that
register once (``vcmax``/``vcadd``), so no scalar loop walks the lanes. A one-lane
``vsts`` must land on a 32-byte boundary, so every reduced scalar lives in its own
8-float slot (offset 0 or 8).
"""

import tilelang.ascend.language as T


def load_f32(x, off, dtype: str):
    """Load 64 logits as float32: direct for fp32, widening for the 16-bit dtypes."""
    return (
        T.simd.vld(x[off])
        if dtype == "float32"
        else T.simd.vcvt(T.simd.vld(x[off], dist="UNPK_B16"), "float32", part=0)
    )


@T.macro
def _keys(value, key, mask):
    canonical = T.simd.vsel(
        T.simd.vdup(T.float32(0), "float32"),
        value,
        T.simd.vcmps(value, T.float32(0), mask, op="eq"),
    )
    raw = T.reinterpret(canonical, "uint32x64")
    signed = T.reinterpret(canonical, "int32x64")
    negative = T.simd.vcmps(signed, T.int32(0), mask, op="lt")
    flip = T.simd.vsel(
        T.simd.vdup(T.uint32(0xFFFFFFFF), "uint32"),
        T.simd.vdup(T.uint32(0x80000000), "uint32"),
        negative,
    )
    absolute = T.simd.vand(raw, T.simd.vdup(T.uint32(0x7FFFFFFF), "uint32"), mask)
    key[0] = T.simd.vsel(
        T.simd.vdup(T.uint32(0xFFFFFFFF), "uint32"),
        T.simd.vxor(raw, flip, mask),
        T.simd.vcmps(absolute, T.uint32(0x7F800000), mask, op="gt"),
    )


@T.macro
def _max_tile(x, stats, count, dtype: str):
    """Row-tile maximum and NaN count.

    ``stats[0]`` is the largest non-NaN value (``-inf`` for an all-NaN tile),
    ``stats[8]`` the NaN count. Both slots are 32-byte aligned.
    """
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        acc = T.simd.alloc_local(1, "float32")
        nacc = T.simd.alloc_local(1, "float32")
        neg = T.simd.vdup(-T.infinity("float32"), "float32")
        zero = T.simd.vdup(T.float32(0), "float32")
        inc = T.simd.vdup(T.float32(1), "float32")
        acc[0] = neg
        nacc[0] = zero
        full = count // 64
        for j in T.serial(full):
            value = load_f32(x, j * 64, dtype)
            nan = T.simd.vcmp(value, value, mask, op="ne")
            acc[0] = T.simd.vmax(acc[0], T.simd.vsel(neg, value, nan), mask)
            nacc[0] = T.simd.vadd(nacc[0], T.simd.vsel(inc, zero, nan), mask)
        if count > full * 64:
            valid = T.simd.update_mask(count - full * 64, 32)
            value = load_f32(x, full * 64, dtype)
            nan = T.simd.vcmp(value, value, mask, op="ne")
            clean = T.simd.vsel(neg, T.simd.vsel(neg, value, nan), T.simd.pnot(valid, mask))
            acc[0] = T.simd.vmax(acc[0], clean, mask)
            nacc[0] = T.simd.vadd(
                nacc[0], T.simd.vsel(inc, zero, T.simd.pand(nan, valid, mask)), mask
            )
        T.simd.vsts(stats[0], T.simd.vcmax(acc[0], mask), one, dist="ONEPT_B32")
        T.simd.vsts(stats[8], T.simd.vcadd(nacc[0], mask), one, dist="ONEPT_B32")


@T.macro
def _zw_max_nan_u16(x16, mn_ub, count, is_fp16: int):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        one16 = T.simd.pset(16, "PAT_VL1")
        zero_u = T.simd.vdup(T.uint16(0), "uint16")
        one_u = T.simd.vdup(T.uint16(1), "uint16")
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        absmask = T.simd.vdup(T.uint16(0x7FFF), "uint16")
        inf_v = T.simd.vdup(T.uint16(0x7C00 if is_fp16 else 0x7F80), "uint16")
        acc_key = T.simd.alloc_local(1, "uint16")
        nacc = T.simd.alloc_local(1, "uint16")
        acc_key[0] = T.simd.vdup(mn_ub[0], "uint16")
        nacc[0] = T.simd.vdup(mn_ub[16], "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(x16[j * 128])
            absr = T.simd.vand(raw, absmask, mask16)
            isnan = T.simd.vcmp(absr, inf_v, mask16, op="gt")
            nacc[0] = T.simd.vadd(nacc[0], T.simd.vsel(one_u, zero_u, isnan), mask16)
            neg = T.simd.vcmp(raw, sign_v, mask16, op="ge")
            flip = T.simd.vsel(ffff_v, sign_v, neg)
            key = T.simd.vxor(raw, flip, mask16)
            clean = T.simd.vsel(zero_u, key, isnan)
            acc_key[0] = T.simd.vmax(acc_key[0], clean, mask16)
        T.simd.vsts(mn_ub[0], T.simd.vcmax(acc_key[0], mask16), one16, extent=1)
        T.simd.vsts(mn_ub[16], T.simd.vcmax(nacc[0], mask16), one16, extent=1)


@T.macro
def _rank_segment(x, off, key, total, mask, valid, pivot, shift: int, dtype: str):
    value = load_f32(x, off, dtype)
    _keys(value, key, mask)
    above = T.simd.vcmps(T.simd.vshrs(key[0], shift, mask), pivot, mask, op="ge")
    selected = T.simd.pand(valid, above, mask)
    total[0] = T.simd.vadd(
        total[0],
        T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), selected),
        mask,
    )


@T.macro
def _rank_tile(x, out, count, pivot, shift: int, dtype: str):
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        key = T.simd.alloc_local(1, "uint32")
        total = T.simd.alloc_local(1, "int32")
        total[0] = T.simd.vdup(T.int32(0), "int32")
        full = count // 64
        for j in T.serial(full):
            _rank_segment(x, j * 64, key, total, mask, mask, pivot, shift, dtype)
        if count > full * 64:
            valid = T.simd.update_mask(count - full * 64, 32)
            _rank_segment(x, full * 64, key, total, mask, valid, pivot, shift, dtype)
        result = T.simd.vcadd(total[0], mask)
        T.simd.vsts(out[0], result, one, extent=1)


@T.macro
def _mass_segment(
    x, off, key, total, mask, valid, pivot, largest, shift: int, dtype: str,
    use_k: bool, guard: bool,
):
    value = load_f32(x, off, dtype)
    if use_k:
        _keys(value, key, mask)
        above = T.simd.vcmps(T.simd.vshrs(key[0], shift, mask), pivot, mask, op="ge")
        selected = T.simd.pand(valid, above, mask)
        weight = T.simd.vexpdif(value, largest, mask)
        selected = T.simd.pand(selected, T.simd.vcmp(value, value, mask, op="eq"), mask)
        weight = T.simd.vsel(weight, T.simd.vdup(T.float32(0), "float32"), selected)
    else:
        # TopP-only: nan_seen == 0 and a finite maximum are already guaranteed, so the
        # value==value and pivot predicates are constant.  The tail keeps its valid mask.
        weight = T.simd.vexpdif(value, largest, mask)
        if guard:
            weight = T.simd.vsel(weight, T.simd.vdup(T.float32(0), "float32"), valid)
    total[0] = T.simd.vadd(total[0], weight, mask)


@T.macro
def _mass_cache_tile(
    x, ws, ws_off, w_ub, out, count, pivot, maximum, shift: int, dtype: str,
    use_k: bool, ab1, ab2, ab3, store_w: bool = True, ub_off: int = 0,
):
    """Mass above ``pivot``, stage the weights, and (TopP-only) probe 3 anchors.

    ``ab1/ab2/ab3`` are the three saturated key anchors, closest to the row maximum
    last.  Their masses are accumulated in registers alongside the total mass, so the
    anchors cost no extra DMA and no UB.  ``use_k=False`` has no pivot filter:
    ``nan_seen == 0`` and a finite maximum are guaranteed before this pass.
    """
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        if use_k:
            key = T.simd.alloc_local(1, "uint32")
        total = T.simd.alloc_local(1, "float32")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        total[0] = zero
        if not use_k:
            acc = T.simd.alloc_local(3, "float32")
            thr1 = T.simd.vexpdif(T.simd.vdup(ab1, "float32"), largest, mask)
            thr2 = T.simd.vexpdif(T.simd.vdup(ab2, "float32"), largest, mask)
            thr3 = T.simd.vexpdif(T.simd.vdup(ab3, "float32"), largest, mask)
            for j in T.Unroll(3, explicit=True):
                acc[j] = zero
        full = count // 64
        for j in T.serial(full):
            value = load_f32(x, j * 64, dtype)
            weight = T.simd.vexpdif(value, largest, mask)
            if use_k:
                _keys(value, key, mask)
                above = T.simd.vcmps(T.simd.vshrs(key[0], shift, mask), pivot, mask, op="ge")
                selected = T.simd.pand(above, T.simd.vcmp(value, value, mask, op="eq"), mask)
                weight = T.simd.vsel(weight, zero, selected)
            T.simd.vsts(w_ub[ub_off + j * 64], weight, mask)
            total[0] = T.simd.vadd(total[0], weight, mask)
            if not use_k:
                acc[0] = T.simd.vadd(
                    acc[0], T.simd.vsel(weight, zero, T.simd.vcmp(weight, thr1, mask, op="ge")), mask
                )
                acc[1] = T.simd.vadd(
                    acc[1], T.simd.vsel(weight, zero, T.simd.vcmp(weight, thr2, mask, op="ge")), mask
                )
                acc[2] = T.simd.vadd(
                    acc[2], T.simd.vsel(weight, zero, T.simd.vcmp(weight, thr3, mask, op="ge")), mask
                )
        if count > full * 64:
            off = full * 64
            valid = T.simd.update_mask(count - off, 32)
            value = load_f32(x, off, dtype)
            weight = T.simd.vexpdif(value, largest, mask)
            if use_k:
                _keys(value, key, mask)
                above = T.simd.vcmps(T.simd.vshrs(key[0], shift, mask), pivot, mask, op="ge")
                selected = T.simd.pand(
                    valid, T.simd.pand(above, T.simd.vcmp(value, value, mask, op="eq"), mask), mask
                )
                weight = T.simd.vsel(weight, zero, selected)
            else:
                weight = T.simd.vsel(weight, zero, valid)
            T.simd.vsts(w_ub[ub_off + off], weight, mask)
            total[0] = T.simd.vadd(total[0], weight, mask)
            if not use_k:
                acc[0] = T.simd.vadd(
                    acc[0],
                    T.simd.vsel(
                        weight, zero, T.simd.pand(valid, T.simd.vcmp(weight, thr1, mask, op="ge"), mask)
                    ),
                    mask,
                )
                acc[1] = T.simd.vadd(
                    acc[1],
                    T.simd.vsel(
                        weight, zero, T.simd.pand(valid, T.simd.vcmp(weight, thr2, mask, op="ge"), mask)
                    ),
                    mask,
                )
                acc[2] = T.simd.vadd(
                    acc[2],
                    T.simd.vsel(
                        weight, zero, T.simd.pand(valid, T.simd.vcmp(weight, thr3, mask, op="ge"), mask)
                    ),
                    mask,
                )
        T.simd.vsts(out[0], T.simd.vcadd(total[0], mask), one, extent=1)
        if not use_k:
            T.simd.vsts(out[8], T.simd.vcadd(acc[0], mask), one, extent=1)
            T.simd.vsts(out[16], T.simd.vcadd(acc[1], mask), one, extent=1)
            T.simd.vsts(out[24], T.simd.vcadd(acc[2], mask), one, extent=1)
    if store_w:
        T.copy(
            w_ub[ub_off : ub_off + count],
            ws[ws_off : ws_off + count],
            l2_cache_ctrl="NORMAL_FV",
        )


@T.macro
def _mass_ws_tile(ws, out, count, boundary, maximum, base: int = 0):
    """Mass of the cached weights at or above the boundary's weight (fp32 UB tile)."""
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        total = T.simd.alloc_local(1, "float32")
        zero = T.simd.vdup(T.float32(0), "float32")
        thr = T.simd.vexpdif(
            T.simd.vdup(boundary, "float32"), T.simd.vdup(maximum, "float32"), mask
        )
        total[0] = zero
        full = count // 64
        for j in T.serial(full):
            weight = T.simd.vld(ws[base + j * 64])
            above = T.simd.vcmp(weight, thr, mask, op="ge")
            total[0] = T.simd.vadd(total[0], T.simd.vsel(weight, zero, above), mask)
        if count > full * 64:
            off = full * 64
            valid = T.simd.update_mask(count - off, 32)
            weight = T.simd.vld(ws[base + off])
            above = T.simd.pand(valid, T.simd.vcmp(weight, thr, mask, op="ge"), mask)
            total[0] = T.simd.vadd(total[0], T.simd.vsel(weight, zero, above), mask)
        T.simd.vsts(out[0], T.simd.vcadd(total[0], mask), one, extent=1)


@T.macro
def _mass_ws4_tile(ws, out, count, b1, b2, b3, maximum, base: int = 0):
    """Mass of the cached weights at three increasing boundaries, one tile walk.

    Each candidate folds into its own 64-lane register and reduces once, so its
    mass is bit-identical to the single-boundary ``_mass_ws_tile`` for that
    candidate. The caller reads the three scalars from ``out[8]``, ``out[16]``
    and ``out[24]``.
    """
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        acc = T.simd.alloc_local(3, "float32")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        thr1 = T.simd.vexpdif(T.simd.vdup(b1, "float32"), largest, mask)
        thr2 = T.simd.vexpdif(T.simd.vdup(b2, "float32"), largest, mask)
        thr3 = T.simd.vexpdif(T.simd.vdup(b3, "float32"), largest, mask)
        for j in T.Unroll(3, explicit=True):
            acc[j] = zero
        full = count // 64
        for j in T.serial(full):
            weight = T.simd.vld(ws[base + j * 64])
            acc[0] = T.simd.vadd(
                acc[0], T.simd.vsel(weight, zero, T.simd.vcmp(weight, thr1, mask, op="ge")), mask
            )
            acc[1] = T.simd.vadd(
                acc[1], T.simd.vsel(weight, zero, T.simd.vcmp(weight, thr2, mask, op="ge")), mask
            )
            acc[2] = T.simd.vadd(
                acc[2], T.simd.vsel(weight, zero, T.simd.vcmp(weight, thr3, mask, op="ge")), mask
            )
        if count > full * 64:
            off = full * 64
            valid = T.simd.update_mask(count - off, 32)
            weight = T.simd.vld(ws[base + off])
            acc[0] = T.simd.vadd(
                acc[0],
                T.simd.vsel(
                    weight, zero, T.simd.pand(valid, T.simd.vcmp(weight, thr1, mask, op="ge"), mask)
                ),
                mask,
            )
            acc[1] = T.simd.vadd(
                acc[1],
                T.simd.vsel(
                    weight, zero, T.simd.pand(valid, T.simd.vcmp(weight, thr2, mask, op="ge"), mask)
                ),
                mask,
            )
            acc[2] = T.simd.vadd(
                acc[2],
                T.simd.vsel(
                    weight, zero, T.simd.pand(valid, T.simd.vcmp(weight, thr3, mask, op="ge"), mask)
                ),
                mask,
            )
        for j in T.Unroll(3, explicit=True):
            T.simd.vsts(out[(j + 1) * 8], T.simd.vcadd(acc[j], mask), one, extent=1)


@T.macro
def _mass_tile(x, out, count, pivot, maximum, shift: int, dtype: str, use_k: bool):
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        key = T.simd.alloc_local(1, "uint32")
        total = T.simd.alloc_local(1, "float32")
        largest = T.simd.vdup(maximum, "float32")
        total[0] = T.simd.vdup(T.float32(0), "float32")
        full = count // 64
        for j in T.serial(full):
            _mass_segment(
                x, j * 64, key, total, mask, mask, pivot, largest, shift, dtype, use_k, False
            )
        if count > full * 64:
            valid = T.simd.update_mask(count - full * 64, 32)
            _mass_segment(
                x, full * 64, key, total, mask, valid, pivot, largest, shift, dtype, use_k, True
            )
        result = T.simd.vcadd(total[0], mask)
        T.simd.vsts(out[0], result, one, extent=1)


@T.macro
def _mask_segment(
    x,
    y,
    off,
    key,
    mask,
    keep_mask,
    cutoff,
    shift: int,
    dtype: str,
    use_p: bool,
    use_k: bool,
    mode: int,
    guard: bool,
    largest,
    threshold,
    is_one,
    is_gt_one,
    is_zero,
    always,
    k_filter,
    halfmask,
    ninf,
):
    value = load_f32(x, off, dtype)
    if use_k:
        _keys(value, key, mask)
        keep = T.simd.vcmps(T.simd.vshrs(key[0], shift, mask), cutoff, mask, op="ge")
    else:
        keep = mask
    if use_p:
        if not use_k and mode == 1:
            # p == 1: keep exactly the tokens whose float32 exponential survives.
            # exp(value - largest) > 0 iff (value - largest) >= min normal log
            # (FTZ vexpdif boundary verified bit-exact against vexpdif > 0).
            diff = T.simd.vsub(value, largest, mask)
            keep = T.simd.vcmp(
                diff,
                T.simd.vdup(T.float32(-87.33654022216797), "float32"),
                mask,
                op="ge",
            )
        else:
            weight = T.simd.vexpdif(value, largest, mask)
            if not use_k and mode == 0:
                # Ordinary nucleus row: one compare, no predicate combination.
                keep = T.simd.vcmp(weight, threshold, mask, op="ge")
            else:
                normal = T.simd.vcmp(weight, threshold, mask, op="ge")
                top = T.simd.vcmp(weight, T.simd.vdup(T.float32(0), "float32"), mask, op="gt")
                p_ok = T.simd.por(
                    T.simd.pand(normal, T.simd.pnot(is_one, mask), mask),
                    T.simd.pand(top, is_one, mask),
                    mask,
                )
                p_ok = T.simd.por(p_ok, is_gt_one, mask)
                p_ok = T.simd.pand(p_ok, T.simd.pnot(is_zero, mask), mask)
                p_ok = T.simd.por(p_ok, always, mask)
                keep = T.simd.pand(keep, p_ok, mask)
    if use_k:
        not_nan = T.simd.vcmp(value, value, mask, op="eq")
        keep = T.simd.pand(keep, T.simd.por(T.simd.pnot(k_filter, mask), not_nan, mask), mask)
    if guard:
        keep = T.simd.pand(keep, keep_mask, mask)
    result = T.simd.vsel(value, ninf, keep)
    if dtype == "float32":
        T.simd.vsts(y[off], result, mask)
    else:
        T.simd.vsts(
            y[off],
            T.simd.vcvt(result, dtype, part=0, sat=False),
            halfmask,
            dist="PK_B32",
        )


@T.macro
def _prob_mask_tile(
    x,
    y,
    count,
    maximum,
    boundary,
    cutoff,
    shift: int,
    dtype: str,
    param,
    kval,
    vocab: int,
    nan_seen,
    use_p: bool,
    use_k: bool,
    mode: int,
):
    """Write ``x`` where the row survives, ``-inf`` elsewhere.

    ``mode`` selects the row's p semantics at compile time: 0 ordinary nucleus
    (one weight compare), 1 ``p == 1`` (positive weight), 2 general (endpoints,
    NaN/non-finite rows and top-k). The general path is the only one that pays
    for the predicate combination; a full segment skips the tail guard.
    """
    with T.SimdVF():
        mask = T.simd.pset(32)
        halfmask = T.simd.pset(16) if dtype != "float32" else mask
        key = T.simd.alloc_local(1, "uint32")
        ninf = T.simd.vdup(-T.infinity("float32"), "float32")
        full = count // 64
        largest = T.simd.vdup(maximum, "float32") if use_p else None
        threshold = (
            T.simd.vexpdif(T.simd.vdup(boundary, "float32"), largest, mask)
            if use_p and mode != 1
            else None
        )
        if use_p and mode == 2:
            pvalue = T.simd.vdup(param[0], "float32")
            is_one = T.simd.vcmps(pvalue, T.float32(1), mask, op="eq")
            is_gt_one = T.simd.vcmps(pvalue, T.float32(1), mask, op="gt")
            is_zero = T.simd.vcmps(pvalue, T.float32(0), mask, op="le")
            nan_any = T.simd.vcmp(
                T.simd.vdup(nan_seen, "float32"),
                T.simd.vdup(T.float32(0), "float32"),
                mask,
                op="gt",
            )
            nonfinite = T.simd.por(
                T.simd.vcmp(largest, T.simd.vdup(T.infinity("float32"), "float32"), mask, op="eq"),
                T.simd.vcmp(largest, T.simd.vdup(-T.infinity("float32"), "float32"), mask, op="eq"),
                mask,
            )
            always = T.simd.por(nan_any, nonfinite, mask)
        else:
            is_one = is_gt_one = is_zero = always = None
        if use_k:
            k_filter = T.simd.vcmps(T.simd.vdup(kval[0], "int32"), T.int32(vocab), mask, op="lt")
        else:
            k_filter = None
        for j in T.serial(full):
            _mask_segment(
                x,
                y,
                j * 64,
                key,
                mask,
                mask,
                cutoff,
                shift,
                dtype,
                use_p,
                use_k,
                mode,
                False,
                largest,
                threshold,
                is_one,
                is_gt_one,
                is_zero,
                always,
                k_filter,
                halfmask,
                ninf,
            )
        if count > full * 64:
            remainder = count - full * 64
            keep_mask = T.simd.update_mask(remainder, 32)
            _mask_segment(
                x,
                y,
                full * 64,
                key,
                mask,
                keep_mask,
                cutoff,
                shift,
                dtype,
                use_p,
                use_k,
                mode,
                True,
                largest,
                threshold,
                is_one,
                is_gt_one,
                is_zero,
                always,
                k_filter,
                halfmask,
                ninf,
            )


@T.macro
def _w4_pass(ws, w_ub, w_ub2, stats, above_ub, bx, padded, width, vocab, chunks, n_pair,
             b1, b2, b3, maximum):
    """Production P0-2 double-buffered W4 scan over the fp32 W row (2-step unroll)."""
    T.copy(
        ws[bx * padded : bx * padded + T.min(width, vocab)],
        w_ub[: T.min(width, vocab)],
    )
    for c2 in T.serial(n_pair - 1):
        so = (c2 * 2 + 1) * width
        co = T.min(width, vocab - so)
        T.copy(ws[bx * padded + so : bx * padded + so + co], w_ub2[:co])
        se = c2 * 2 * width
        ce = T.min(width, vocab - se)
        _mass_ws4_tile(w_ub, stats, ce, b1, b2, b3, maximum, 0)
        for j in T.Unroll(3, explicit=True):
            above_ub[(j + 1) * 8] = above_ub[(j + 1) * 8] + stats[(j + 1) * 8]
        sn = (c2 * 2 + 2) * width
        cn = T.min(width, vocab - sn)
        T.copy(ws[bx * padded + sn : bx * padded + sn + cn], w_ub[:cn])
        _mass_ws4_tile(w_ub2, stats, co, b1, b2, b3, maximum, 0)
        for j in T.Unroll(3, explicit=True):
            above_ub[(j + 1) * 8] = above_ub[(j + 1) * 8] + stats[(j + 1) * 8]
    t_o = ((chunks - 3 if chunks % 2 else chunks - 2) + 1)
    t_e = t_o - 1
    s_o = t_o * width
    c_o = T.min(width, vocab - s_o)
    T.copy(ws[bx * padded + s_o : bx * padded + s_o + c_o], w_ub2[:c_o])
    s_e = t_e * width
    c_e = T.min(width, vocab - s_e)
    _mass_ws4_tile(w_ub, stats, c_e, b1, b2, b3, maximum, 0)
    for j in T.Unroll(3, explicit=True):
        above_ub[(j + 1) * 8] = above_ub[(j + 1) * 8] + stats[(j + 1) * 8]
    if chunks % 2 == 0:
        _mass_ws4_tile(w_ub2, stats, c_o, b1, b2, b3, maximum, 0)
        for j in T.Unroll(3, explicit=True):
            above_ub[(j + 1) * 8] = above_ub[(j + 1) * 8] + stats[(j + 1) * 8]
    else:
        T.copy(
            ws[bx * padded + s_o + width : bx * padded + s_o + width
               + T.min(width, vocab - s_o - width)],
            w_ub[: T.min(width, vocab - s_o - width)],
        )
        _mass_ws4_tile(w_ub2, stats, c_o, b1, b2, b3, maximum, 0)
        for j in T.Unroll(3, explicit=True):
            above_ub[(j + 1) * 8] = above_ub[(j + 1) * 8] + stats[(j + 1) * 8]
        _mass_ws4_tile(w_ub, stats, T.min(width, vocab - s_o - width), b1, b2, b3, maximum, 0)
        for j in T.Unroll(3, explicit=True):
            above_ub[(j + 1) * 8] = above_ub[(j + 1) * 8] + stats[(j + 1) * 8]


@T.macro
def _compact_w4_tile(ws, comp, out, out_i, count, lo_x, hi_x, maximum, cap: int, base_off):
    """Filter weights in [lo_x, hi_x] into `comp` (compact UB buffer) and sum mass > hi_x.

    Vector prefix counter (vusqz + vdupv) keeps the scatter offset in a register, so
    there is no per-vector scalar extraction.  ``out[0]`` = mass above ``hi_x``,
    ``out_i[0]`` = running compact count after this tile.
    """
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        lo_v = T.simd.vexpdif(T.simd.vdup(lo_x, "float32"), largest, mask)
        hi_v = T.simd.vexpdif(T.simd.vdup(hi_x, "float32"), largest, mask)
        acc = T.simd.alloc_local(1, "float32")
        acc[0] = zero
        base = T.simd.alloc_local(1, "int32")
        base[0] = T.simd.vdup(T.cast(base_off, "int32"), "int32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        one_i = T.simd.vdup(T.int32(1), "int32")
        cap_v = T.simd.vdup(T.int32(cap - 1), "int32")
        full = count // 64
        for j in T.serial(full):
            w = T.simd.vld(ws[j * 64])
            ge = T.simd.vcmp(w, lo_v, mask, op="ge")
            le = T.simd.vcmp(w, hi_v, mask, op="le")
            inb = T.simd.pand(ge, le, mask)
            gt = T.simd.vcmp(w, hi_v, mask, op="gt")
            acc[0] = T.simd.vadd(acc[0], T.simd.vsel(w, zero, gt), mask)
            pref = T.simd.vusqz(inb, "int32")
            idx = T.simd.vadd(base[0], pref, mask)
            idx_c = T.simd.vmin(idx, cap_v, mask)
            T.simd.vscatter(w, comp[0], T.reinterpret(idx_c, "uint32x64"), inb)
            tot = T.simd.vadd(pref, T.simd.vsel(one_i, zero_i, inb), mask)
            totb = T.simd.vdupv(tot, mask, pos="POS_HIGHEST")
            base[0] = T.simd.vadd(base[0], totb, mask)
        T.simd.vsts(out[0], T.simd.vcadd(acc[0], mask), one, extent=1)
        T.simd.vsts(out_i[0], base[0], one, extent=1)


@T.macro
def _p3_scan_compact(W, w_ub, w_ub2, stats, above_ub, count_out, bx, padded, width, vocab,
                     chunks, n_pair, b1, b2, b3, maximum):
    """Pass-3 scan: UB search over the compacted buffer once it exists, else full W4."""
    if count_out[1] != 0:
        _mass_ws4_tile(w_ub, stats, T.cast(count_out[3], "int32"), b1, b2, b3, maximum, 0)
        for j in T.Unroll(3, explicit=True):
            above_ub[(j + 1) * 8] = above_ub[4] + stats[(j + 1) * 8]
    else:
        _w4_pass(W, w_ub, w_ub2, stats, above_ub, bx, padded, width, vocab, chunks,
                 n_pair, b1, b2, b3, maximum)


@T.macro
def _maybe_compact(W, w_ub, w_ub2, stats, count_out, above_ub, bx, padded, width, vocab,
                   chunks, maximum, pstep, n_psteps, compact_at: int, lo_x_c, hi_x_c):
    """After pass ``compact_at`` stream-compact [lo, hi] weights into w_ub (cap width).

    Overflow (compact count > width) simply leaves count_out[1] = 0 so every later
    pass falls back to the P0-2 double-buffered W4 full scan.
    """
    if pstep == compact_at:  # noqa: SIM102 -- TIR conditions cannot use `and`
        if n_psteps >= T.int32(compact_at + 2):  # noqa: SIM102
            if count_out[1] == 0:
                above_ub[4] = T.float32(0)
                count_out[2] = T.int32(0)
                for chunk_c in T.serial(chunks):
                    st_c = chunk_c * width
                    cnt_c = T.min(width, vocab - st_c)
                    T.copy(
                        W[bx * padded + st_c : bx * padded + st_c + cnt_c],
                        w_ub2[:cnt_c],
                    )
                    _compact_w4_tile(
                        w_ub2, w_ub, stats, count_out, cnt_c, lo_x_c, hi_x_c,
                        maximum, width, count_out[2],
                    )
                    count_out[2] = count_out[0]
                    above_ub[4] = above_ub[4] + stats[0]
                if count_out[2] <= T.int32(width):
                    cround = ((count_out[2] + T.int32(63)) // 64) * 64
                    count_out[3] = T.cast(cround, "int32")
                    if cround > count_out[2]:
                        with T.SimdVF():
                            pmask = T.simd.pset(32)
                            pbase = (count_out[2] // 64) * 64
                            nvalid = count_out[2] - pbase
                            vm = T.simd.update_mask(nvalid, 32)
                            cur = T.simd.vld(w_ub[pbase])
                            neg = T.simd.vdup(T.float32(-1.0), "float32")
                            T.simd.vsts(w_ub[pbase], T.simd.vsel(cur, neg, vm), pmask)
                    count_out[1] = T.int32(1)


# ===========================================================================
# v8 Zero-W kernels: X-domain exact-key dhistv2 passes (top_p bf16/fp16 dense)
# ===========================================================================


@T.macro
def _zw_key_of(raw, mask16, sign_v, ffff_v):
    neg = T.simd.vcmp(raw, sign_v, mask16, op="ge")
    flip = T.simd.vsel(ffff_v, sign_v, neg)
    return T.simd.vxor(raw, flip, mask16)


@T.macro
def _zw_acc4_i32(hist_i, base: int, h0, h1, mask32):
    v0 = T.simd.vunpack(h0, part=0)
    v1 = T.simd.vunpack(h0, part=1)
    v2 = T.simd.vunpack(h1, part=0)
    v3 = T.simd.vunpack(h1, part=1)
    T.simd.vsts(hist_i[base], T.simd.vadd(T.simd.vld(hist_i[base]), T.reinterpret(v0, "int32x64"), mask32), mask32)
    T.simd.vsts(hist_i[base + 64], T.simd.vadd(T.simd.vld(hist_i[base + 64]), T.reinterpret(v1, "int32x64"), mask32), mask32)
    T.simd.vsts(hist_i[base + 128], T.simd.vadd(T.simd.vld(hist_i[base + 128]), T.reinterpret(v2, "int32x64"), mask32), mask32)
    T.simd.vsts(hist_i[base + 192], T.simd.vadd(T.simd.vld(hist_i[base + 192]), T.reinterpret(v3, "int32x64"), mask32), mask32)


@T.macro
def _zw_zero_vecs(buf, nvec: int, dtype: str):
    with T.SimdVF():
        if dtype == "uint16":
            mask = T.simd.pset(16)
            z = T.simd.vdup(T.uint16(0), "uint16")
            for i in T.serial(nvec):
                T.simd.vsts(buf[i * 128], z, mask)
        else:
            mask = T.simd.pset(32)
            z = T.simd.vdup(T.int32(0), "int32")
            for i in T.serial(nvec):
                T.simd.vsts(buf[i * 64], z, mask)


@T.macro
def _zw_mass_tile(x, out, count, maximum, dtype: str, ab1, ab2, ab3):
    """Pass 2 Zero-W: total mass + 3 anchor masses from X, accumulated in-place in UB."""
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        total = T.simd.alloc_local(1, "float32")
        total[0] = zero
        acc = T.simd.alloc_local(3, "float32")
        v1 = T.simd.vdup(ab1, "float32")
        v2 = T.simd.vdup(ab2, "float32")
        v3 = T.simd.vdup(ab3, "float32")
        for j in T.Unroll(3, explicit=True):
            acc[j] = zero
        if dtype == "float32":
            full = count // 64
            for j in T.serial(full):
                val = load_f32(x, j * 64, dtype)
                weight = T.simd.vexpdif(val, largest, mask)
                total[0] = T.simd.vadd(total[0], weight, mask)
                acc[0] = T.simd.vadd(acc[0], T.simd.vsel(weight, zero, T.simd.vcmp(val, v1, mask, op="ge")), mask)
                acc[1] = T.simd.vadd(acc[1], T.simd.vsel(weight, zero, T.simd.vcmp(val, v2, mask, op="ge")), mask)
                acc[2] = T.simd.vadd(acc[2], T.simd.vsel(weight, zero, T.simd.vcmp(val, v3, mask, op="ge")), mask)
            if count > full * 64:
                valid = T.simd.update_mask(count - full * 64, 32)
                val = load_f32(x, full * 64, dtype)
                weight = T.simd.vexpdif(val, largest, mask)
                wv = T.simd.vsel(weight, zero, valid)
                total[0] = T.simd.vadd(total[0], wv, mask)
                acc[0] = T.simd.vadd(acc[0], T.simd.vsel(wv, zero, T.simd.pand(valid, T.simd.vcmp(val, v1, mask, op="ge"), mask)), mask)
                acc[1] = T.simd.vadd(acc[1], T.simd.vsel(wv, zero, T.simd.pand(valid, T.simd.vcmp(val, v2, mask, op="ge"), mask)), mask)
                acc[2] = T.simd.vadd(acc[2], T.simd.vsel(wv, zero, T.simd.pand(valid, T.simd.vcmp(val, v3, mask, op="ge"), mask)), mask)
            prev_t = T.simd.vld(out[0], dist="BRC_B32")
            T.simd.vsts(out[0], T.simd.vadd(T.simd.vcadd(total[0], mask), prev_t, mask), one, extent=1)
            for j in T.Unroll(3, explicit=True):
                prev_j = T.simd.vld(out[(j + 1) * 8], dist="BRC_B32")
                T.simd.vsts(out[(j + 1) * 8],
                            T.simd.vadd(T.simd.vcadd(acc[j], mask), prev_j, mask), one, extent=1)
        else:
            total2 = T.simd.alloc_local(2, "float32")
            acc2 = T.simd.alloc_local(6, "float32")
            for jj in T.Unroll(2, explicit=True):
                total2[jj] = zero
            for jj in T.Unroll(6, explicit=True):
                acc2[jj] = zero
            full128 = count // 128
            for j in T.serial(full128):
                raw = T.simd.vld(x[j * 128])
                ev = T.simd.vcvt(raw, "float32", part=0)
                od = T.simd.vcvt(raw, "float32", part=1)
                we = T.simd.vexpdif(ev, largest, mask)
                wo = T.simd.vexpdif(od, largest, mask)
                total2[0] = T.simd.vadd(total2[0], we, mask)
                total2[1] = T.simd.vadd(total2[1], wo, mask)
                acc2[0] = T.simd.vadd(acc2[0], T.simd.vsel(we, zero, T.simd.vcmp(ev, v1, mask, op="ge")), mask)
                acc2[1] = T.simd.vadd(acc2[1], T.simd.vsel(we, zero, T.simd.vcmp(ev, v2, mask, op="ge")), mask)
                acc2[2] = T.simd.vadd(acc2[2], T.simd.vsel(we, zero, T.simd.vcmp(ev, v3, mask, op="ge")), mask)
                acc2[3] = T.simd.vadd(acc2[3], T.simd.vsel(wo, zero, T.simd.vcmp(od, v1, mask, op="ge")), mask)
                acc2[4] = T.simd.vadd(acc2[4], T.simd.vsel(wo, zero, T.simd.vcmp(od, v2, mask, op="ge")), mask)
                acc2[5] = T.simd.vadd(acc2[5], T.simd.vsel(wo, zero, T.simd.vcmp(od, v3, mask, op="ge")), mask)
            rem = count - full128 * 128
            if rem > 0:
                n0 = T.min(rem, 64)
                valid0 = T.simd.update_mask(n0, 32)
                val0 = load_f32(x, full128 * 128, dtype)
                weight0 = T.simd.vexpdif(val0, largest, mask)
                wv0 = T.simd.vsel(weight0, zero, valid0)
                total2[0] = T.simd.vadd(total2[0], wv0, mask)
                k0 = T.simd.pand(valid0, T.simd.vcmp(val0, v1, mask, op="ge"), mask)
                k1 = T.simd.pand(valid0, T.simd.vcmp(val0, v2, mask, op="ge"), mask)
                k2 = T.simd.pand(valid0, T.simd.vcmp(val0, v3, mask, op="ge"), mask)
                acc2[0] = T.simd.vadd(acc2[0], T.simd.vsel(wv0, zero, k0), mask)
                acc2[1] = T.simd.vadd(acc2[1], T.simd.vsel(wv0, zero, k1), mask)
                acc2[2] = T.simd.vadd(acc2[2], T.simd.vsel(wv0, zero, k2), mask)
            if rem > 64:
                valid1 = T.simd.update_mask(rem - 64, 32)
                val1 = load_f32(x, full128 * 128 + 64, dtype)
                weight1 = T.simd.vexpdif(val1, largest, mask)
                wv1 = T.simd.vsel(weight1, zero, valid1)
                total2[1] = T.simd.vadd(total2[1], wv1, mask)
                l0 = T.simd.pand(valid1, T.simd.vcmp(val1, v1, mask, op="ge"), mask)
                l1 = T.simd.pand(valid1, T.simd.vcmp(val1, v2, mask, op="ge"), mask)
                l2 = T.simd.pand(valid1, T.simd.vcmp(val1, v3, mask, op="ge"), mask)
                acc2[3] = T.simd.vadd(acc2[3], T.simd.vsel(wv1, zero, l0), mask)
                acc2[4] = T.simd.vadd(acc2[4], T.simd.vsel(wv1, zero, l1), mask)
                acc2[5] = T.simd.vadd(acc2[5], T.simd.vsel(wv1, zero, l2), mask)
            prev_t = T.simd.vld(out[0], dist="BRC_B32")
            T.simd.vsts(out[0], T.simd.vadd(T.simd.vcadd(T.simd.vadd(total2[0], total2[1], mask), mask), prev_t, mask), one, extent=1)
            for jj in T.Unroll(3, explicit=True):
                prev_j = T.simd.vld(out[(jj + 1) * 8], dist="BRC_B32")
                T.simd.vsts(out[(jj + 1) * 8],
                            T.simd.vadd(T.simd.vcadd(T.simd.vadd(acc2[jj], acc2[jj + 3], mask), mask), prev_j, mask), one, extent=1)


@T.macro
def _zw_hist_coarse(buf16, hist_i, lo_val, nkey: int, shift_amt: int, count):
    """Coarse 255-bin ordered-key histogram (sentinel 255 ignored)."""
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        h0 = T.simd.alloc_local((1,), "uint16")
        h1 = T.simd.alloc_local((1,), "uint16")
        h0[0] = T.simd.vdup(T.uint16(0), "uint16")
        h1[0] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(lo_val, "uint16")
        maxoff_v = T.simd.vdup(T.uint16(nkey - 1), "uint16")
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        sent_v = T.simd.vdup(T.uint16(255), "uint16")
        cap_v = T.simd.vdup(T.uint16(254), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(buf16[j * 128])
            key = _zw_key_of(raw, mask16, sign_v, ffff_v)
            ge = T.simd.vcmp(key, lo_v, mask16, op="ge")
            off = T.simd.vsub(key, lo_v, mask16)
            le = T.simd.vcmp(off, maxoff_v, mask16, op="le")
            inb = T.simd.pand(ge, le, mask16)
            c = T.simd.vshrs(off, T.uint16(shift_amt), mask16)
            c = T.simd.vmin(c, cap_v, mask16)
            mapped = T.simd.vsel(c, sent_v, inb)
            u8 = T.reinterpret(mapped, "uint8x256")
            T.simd.dhistv2(h0[0], u8, mask16, bin=0)
            T.simd.dhistv2(h1[0], u8, mask16, bin=1)
        _zw_acc4_i32(hist_i, 0, h0[0], h1[0], mask32)


@T.macro
def _zw_hist_coarse_fast(buf16, hist_i, raw_lo, nkey: int, shift_amt: int, count):
    """Positive-window fp16 coarse histogram via raw-offset (no key_of)."""
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        h0 = T.simd.alloc_local((1,), "uint16")
        h1 = T.simd.alloc_local((1,), "uint16")
        h0[0] = T.simd.vdup(T.uint16(0), "uint16")
        h1[0] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(raw_lo, "uint16")
        maxoff_v = T.simd.vdup(T.uint16(nkey - 1), "uint16")
        sent_v = T.simd.vdup(T.uint16(255), "uint16")
        cap_v = T.simd.vdup(T.uint16(254), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(buf16[j * 128])
            off = T.simd.vsub(raw, lo_v, mask16)
            le = T.simd.vcmp(off, maxoff_v, mask16, op="le")
            c = T.simd.vshrs(off, T.uint16(shift_amt), mask16)
            c = T.simd.vmin(c, cap_v, mask16)
            mapped = T.simd.vsel(c, sent_v, le)
            u8 = T.reinterpret(mapped, "uint8x256")
            T.simd.dhistv2(h0[0], u8, mask16, bin=0)
            T.simd.dhistv2(h1[0], u8, mask16, bin=1)
        _zw_acc4_i32(hist_i, 0, h0[0], h1[0], mask32)


@T.macro
def _zw_hist_sb8(buf16, hist_i, lo_val, count):
    """Exact 256-key single pass: off<=254 bins + exact off==255 count in hist_i[256]."""
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        h0 = T.simd.alloc_local((1,), "uint16")
        h1 = T.simd.alloc_local((1,), "uint16")
        ex = T.simd.alloc_local((1,), "uint16")
        h0[0] = T.simd.vdup(T.uint16(0), "uint16")
        h1[0] = T.simd.vdup(T.uint16(0), "uint16")
        ex[0] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(lo_val, "uint16")
        maxoff_v = T.simd.vdup(T.uint16(254), "uint16")
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        sent_v = T.simd.vdup(T.uint16(255), "uint16")
        one_u = T.simd.vdup(T.uint16(1), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(buf16[j * 128])
            key = _zw_key_of(raw, mask16, sign_v, ffff_v)
            off = T.simd.vsub(key, lo_v, mask16)
            inb = T.simd.vcmp(off, maxoff_v, mask16, op="le")
            mapped = T.simd.vsel(off, sent_v, inb)
            u8 = T.reinterpret(mapped, "uint8x256")
            T.simd.dhistv2(h0[0], u8, mask16, bin=0)
            T.simd.dhistv2(h1[0], u8, mask16, bin=1)
            eq = T.simd.vcmps(off, T.uint16(255), mask16, op="eq")
            ex[0] = T.simd.vadd(ex[0], T.simd.vsel(one_u, T.simd.vdup(T.uint16(0), "uint16"), eq), mask16)
        _zw_acc4_i32(hist_i, 0, h0[0], h1[0], mask32)
        tot = T.simd.vcadd(ex[0], mask16)
        cur_ex = T.simd.vld(hist_i[256])
        T.simd.vsts(hist_i[256],
                    T.simd.vadd(cur_ex, T.reinterpret(tot, "int32x64"), mask32), mask32)


@T.macro
def _zw_hist_sb8_fast(buf16, hist_i, raw_lo, neg: int, count):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        h0 = T.simd.alloc_local((1,), "uint16")
        h1 = T.simd.alloc_local((1,), "uint16")
        ex = T.simd.alloc_local((1,), "uint16")
        h0[0] = T.simd.vdup(T.uint16(0), "uint16")
        h1[0] = T.simd.vdup(T.uint16(0), "uint16")
        ex[0] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(raw_lo, "uint16")
        maxoff_v = T.simd.vdup(T.uint16(254), "uint16")
        sent_v = T.simd.vdup(T.uint16(255), "uint16")
        one_u = T.simd.vdup(T.uint16(1), "uint16")
        zero_u = T.simd.vdup(T.uint16(0), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(buf16[j * 128])
            if neg == 1:  # noqa: SIM108
                off = T.simd.vsub(lo_v, raw, mask16)
            else:
                off = T.simd.vsub(raw, lo_v, mask16)
            inb = T.simd.vcmp(off, maxoff_v, mask16, op="le")
            mapped = T.simd.vsel(off, sent_v, inb)
            u8 = T.reinterpret(mapped, "uint8x256")
            T.simd.dhistv2(h0[0], u8, mask16, bin=0)
            T.simd.dhistv2(h1[0], u8, mask16, bin=1)
            eq = T.simd.vcmps(off, T.uint16(255), mask16, op="eq")
            ex[0] = T.simd.vadd(ex[0], T.simd.vsel(one_u, zero_u, eq), mask16)
        _zw_acc4_i32(hist_i, 0, h0[0], h1[0], mask32)
        tot = T.simd.vcadd(ex[0], mask16)
        cur_ex = T.simd.vld(hist_i[256])
        T.simd.vsts(hist_i[256],
                    T.simd.vadd(cur_ex, T.reinterpret(tot, "int32x64"), mask32), mask32)


@T.macro
def _zw_fine_mass(buf, buf16, hist_i, out, lo2_val, span, hi2_val, maximum, dtype: str, count):
    """Fine 255-bin histogram over window + exact mass above window top."""
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        h0 = T.simd.alloc_local((1,), "uint16")
        h1 = T.simd.alloc_local((1,), "uint16")
        h0[0] = T.simd.vdup(T.uint16(0), "uint16")
        h1[0] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(lo2_val, "uint16")
        span_v = T.simd.vdup(T.cast(span - 1, "uint16"), "uint16")
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        sent_v = T.simd.vdup(T.uint16(255), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(buf16[j * 128])
            key = _zw_key_of(raw, mask16, sign_v, ffff_v)
            ge = T.simd.vcmp(key, lo_v, mask16, op="ge")
            off = T.simd.vsub(key, lo_v, mask16)
            le = T.simd.vcmp(off, span_v, mask16, op="le")
            inb = T.simd.pand(ge, le, mask16)
            mapped = T.simd.vsel(off, sent_v, inb)
            u8 = T.reinterpret(mapped, "uint8x256")
            T.simd.dhistv2(h0[0], u8, mask16, bin=0)
            T.simd.dhistv2(h1[0], u8, mask16, bin=1)
        _zw_acc4_i32(hist_i, 0, h0[0], h1[0], mask32)
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        hi_v = T.simd.vdup(hi2_val, "float32")
        macc = T.simd.alloc_local((1,), "float32")
        macc[0] = zero
        for j in T.serial(count // 64):
            val = load_f32(buf, j * 64, dtype)
            weight = T.simd.vexpdif(val, largest, mask32)
            keep = T.simd.vcmp(val, hi_v, mask32, op="gt")
            macc[0] = T.simd.vadd(macc[0], T.simd.vsel(weight, zero, keep), mask32)
        prev = T.simd.vld(out[0], dist="BRC_B32")
        T.simd.vsts(out[0], T.simd.vadd(T.simd.vcadd(macc[0], mask32), prev, mask32), one, extent=1)


@T.macro
def _zw_fine_mass_fast(buf, buf16, hist_i, out, raw_lo, span, hi2_val, maximum, dtype: str, count):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        h0 = T.simd.alloc_local((1,), "uint16")
        h1 = T.simd.alloc_local((1,), "uint16")
        h0[0] = T.simd.vdup(T.uint16(0), "uint16")
        h1[0] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(raw_lo, "uint16")
        span_v = T.simd.vdup(T.cast(span - 1, "uint16"), "uint16")
        sent_v = T.simd.vdup(T.uint16(255), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(buf16[j * 128])
            off = T.simd.vsub(raw, lo_v, mask16)
            le = T.simd.vcmp(off, span_v, mask16, op="le")
            mapped = T.simd.vsel(off, sent_v, le)
            u8 = T.reinterpret(mapped, "uint8x256")
            T.simd.dhistv2(h0[0], u8, mask16, bin=0)
            T.simd.dhistv2(h1[0], u8, mask16, bin=1)
        _zw_acc4_i32(hist_i, 0, h0[0], h1[0], mask32)
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        hi_v = T.simd.vdup(hi2_val, "float32")
        macc = T.simd.alloc_local((1,), "float32")
        macc[0] = zero
        for j in T.serial(count // 64):
            val = load_f32(buf, j * 64, dtype)
            weight = T.simd.vexpdif(val, largest, mask32)
            keep = T.simd.vcmp(val, hi_v, mask32, op="gt")
            macc[0] = T.simd.vadd(macc[0], T.simd.vsel(weight, zero, keep), mask32)
        prev = T.simd.vld(out[0], dist="BRC_B32")
        T.simd.vsts(out[0], T.simd.vadd(T.simd.vcadd(macc[0], mask32), prev, mask32), one, extent=1)


@T.macro
def _zw_key_weights(kw, base_key, nkeys: int, maximum, shift: int):
    """kw[i] = exp(value_from_key(base_key + i) - maximum) for i in [0, nkeys)."""
    with T.SimdVF():
        mask = T.simd.pset(32)
        lanes = T.simd.vci(T.int32(0), "int32")
        maxv = T.simd.vdup(maximum, "float32")
        lowmask = T.simd.vdup(T.uint32((1 << shift) - 1), "uint32")
        signbit = T.simd.vdup(T.uint32(0x80000000), "uint32")
        allones = T.simd.vdup(T.uint32(0xFFFFFFFF), "uint32")
        for blk in T.serial(nkeys // 64):
            idx = T.simd.vadds(lanes, T.int32(blk * 64), mask)
            key_i = T.simd.vadds(idx, T.cast(base_key, "int32"), mask)
            key_u = T.reinterpret(key_i, "uint32x64")
            full = T.simd.vshls(key_u, T.uint32(shift), mask)
            high0 = T.simd.vcmps(full, T.uint32(0x80000000), mask, op="lt")
            full2 = T.simd.vsel(T.simd.vor(full, lowmask, mask), full, high0)
            raw = T.simd.vsel(
                T.simd.vxor(full2, allones, mask),
                T.simd.vxor(full2, signbit, mask),
                high0,
            )
            val = T.reinterpret(raw, "float32x64")
            w = T.simd.vexpdif(val, maxv, mask)
            T.simd.vsts(kw[blk * 64], w, mask)


@T.macro
def _zw_mask_inplace(buf16, count, boundary_key, neginf_bits: int):
    """Pass 4 Zero-W: integer ordered-key compare, in-place raw bit mask."""
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        bk_v = T.simd.vdup(boundary_key, "uint16")
        ninf_v = T.simd.vdup(T.uint16(neginf_bits), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(buf16[j * 128])
            key = _zw_key_of(raw, mask16, sign_v, ffff_v)
            keep = T.simd.vcmp(key, bk_v, mask16, op="ge")
            out = T.simd.vsel(raw, ninf_v, keep)
            T.simd.vsts(buf16[j * 128], out, mask16)


@T.macro
def _zw_reduce_ex(ex_ub, out_i):
    """Sum the 128-lane uint16 equality counter into out_i[0] (int32)."""
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        one32 = T.simd.pset(32, "PAT_VL1")
        ex = T.simd.vld(ex_ub[0])
        total = T.simd.vcadd(ex, mask16)
        T.simd.vsts(out_i[0], T.reinterpret(total, "int32x64"), one32, extent=1)


@T.macro
def _zw_bounds_coarse(hist_i, kw, lo, base_above, target, nkey: int, W: int, out_i):
    """Conservative candidate bucket range from coarse histogram bounds."""
    acc_hi = T.alloc_var("float32", init=base_above)
    acc_lo = T.alloc_var("float32", init=base_above)
    b1 = T.alloc_var("int32", init=-1)
    b0 = T.alloc_var("int32", init=-1)
    seen = T.alloc_var("int32", init=0)
    for it in T.serial(255):
        b = 254 - it
        cnt = T.cast(hist_i[b], "float32")
        lo_m = cnt * kw[b * W]
        hi_idx = T.if_then_else(b == 254, nkey - 1, (b + 1) * W - 1)
        hi_m = cnt * kw[hi_idx]
        if acc_hi + hi_m >= target and acc_lo <= target:
            if seen == 0:
                b1 = b
                seen = 1
            b0 = b
        acc_hi = acc_hi + hi_m
        acc_lo = acc_lo + lo_m
    if seen != 0:
        lo2 = lo + b0 * W
        hi2 = T.if_then_else(b1 == 254, lo + nkey - 1, lo + (b1 + 1) * W - 1)
        span = hi2 - lo2 + 1
        if span <= 255:
            out_i[0] = 1
            out_i[1] = b0
            out_i[2] = b1
            out_i[3] = span
            out_i[4] = lo2
            out_i[5] = hi2
        else:
            out_i[0] = 0
    else:
        out_i[0] = 0


@T.macro
def _zw_boundary_sb8(hist_i, kw, ex_ub, base_above, target, base_key, tmp_i, out_u):
    _zw_reduce_ex(ex_ub, tmp_i)
    acc = T.alloc_var("float32", init=base_above)
    found = T.alloc_var("int32", init=0)
    bkey = T.alloc_var("uint32", init=0)
    acc = acc + T.cast(tmp_i[0], "float32") * kw[255]
    if acc >= target:
        bkey = T.cast(base_key, "uint32") + T.uint32(255)
        found = 1
    for it in T.serial(255):
        if found == 0:
            idx = 254 - it
            acc = acc + T.cast(hist_i[idx], "float32") * kw[idx]
            if acc >= target:
                bkey = T.cast(base_key, "uint32") + T.cast(idx, "uint32")
                found = 1
    out_u[0] = bkey
    out_u[1] = T.cast(found, "uint32")


@T.macro
def _zw_boundary_fine(hist_i, kw, lo2, span, kw_off, mass_above, target, out_u):
    acc = T.alloc_var("float32", init=mass_above)
    found = T.alloc_var("int32", init=0)
    bkey = T.alloc_var("uint32", init=0)
    for it in T.serial(span):
        if found == 0:
            idx = span - 1 - it
            acc = acc + T.cast(hist_i[idx], "float32") * kw[kw_off + idx]
            if acc >= target:
                bkey = T.cast(lo2, "uint32") + T.cast(idx, "uint32")
                found = 1
    out_u[0] = bkey
    out_u[1] = T.cast(found, "uint32")


def _zw_vfk(key, shift: int):
    full = key << shift
    full = T.if_then_else(full >> 31 == 0, full | T.uint32((1 << shift) - 1), full)
    raw = T.if_then_else(full >> 31 == 0, ~full, full ^ T.uint32(0x80000000))
    return T.reinterpret(raw, "float32")


def _zw_vfk_vec(key_u, mask, shift: int):
    lowmask = T.simd.vdup(T.uint32((1 << shift) - 1), "uint32")
    signbit = T.simd.vdup(T.uint32(0x80000000), "uint32")
    allones = T.simd.vdup(T.uint32(0xFFFFFFFF), "uint32")
    full = T.simd.vshls(key_u, T.uint32(shift), mask)
    high0 = T.simd.vcmps(full, T.uint32(0x80000000), mask, op="lt")
    full2 = T.simd.vsel(T.simd.vor(full, lowmask, mask), full, high0)
    raw = T.simd.vsel(
        T.simd.vxor(full2, allones, mask),
        T.simd.vxor(full2, signbit, mask),
        high0,
    )
    return T.reinterpret(raw, "float32x64")


@T.macro
def _zw_row_pass2(X, row, x, y, out, maximum, ab1, ab2, ab3, vocab, width, chunks, dtype: str):
    out[0] = T.float32(0)
    out[8] = T.float32(0)
    out[16] = T.float32(0)
    out[24] = T.float32(0)
    T.copy(X[row, 0:width], x[:width])
    for p in T.serial(chunks // 2):
        odd = p * 2 + 1
        even = p * 2
        so = odd * width
        co = T.min(width, vocab - so)
        T.copy(X[row, so : so + co], y[:co])
        ce = T.min(width, vocab - even * width)
        _zw_mass_tile(x, out, ce, maximum, dtype, ab1, ab2, ab3)
        if even + 2 < chunks:
            sn = (even + 2) * width
            cn = T.min(width, vocab - sn)
            T.copy(X[row, sn : sn + cn], x[:cn])
        _zw_mass_tile(y, out, co, maximum, dtype, ab1, ab2, ab3)
    if chunks % 2 == 1:
        st = (chunks - 1) * width
        ct = T.min(width, vocab - st)
        _zw_mass_tile(x, out, ct, maximum, dtype, ab1, ab2, ab3)


@T.macro
def _zw_row_pass3_sb8(X, row, x, y, x16, y16, hist_i, ex_ub, kw, out, tmp_i, out_u,
                      maximum, nuc, base_above, target, vocab, width, chunks, shift: int,
                      key_offset: int):
    _zw_zero_vecs(hist_i, 5, "int32")
    hmode = T.alloc_var("int32", init=0)
    hraw = T.alloc_var("uint16", init=0)
    if nuc >= T.uint32(0x8000):
        hr = nuc ^ T.uint32(0x8000)
        if hr <= T.uint32(0x7C00):
            hmode = 1
            hraw = T.cast(hr, "uint16")
    else:
        hr2 = nuc ^ T.uint32(0xFFFF)
        if hr2 >= T.uint32(0x83FF):
            hmode = 2
            hraw = T.cast(hr2, "uint16")
    T.copy(X[row, 0:width], x[:width])
    for p in T.serial(chunks // 2):
        odd = p * 2 + 1
        even = p * 2
        so = odd * width
        co = T.min(width, vocab - so)
        T.copy(X[row, so : so + co], y[:co])
        ce = T.min(width, vocab - even * width)
        if hmode == 1:
            _zw_hist_sb8_fast(x16, hist_i, hraw, 0, ce)
        else:
            if hmode == 2:
                _zw_hist_sb8_fast(x16, hist_i, hraw, 1, ce)
            else:
                _zw_hist_sb8(x16, hist_i, T.cast(nuc, "uint16"), ce)
        if even + 2 < chunks:
            sn = (even + 2) * width
            cn = T.min(width, vocab - sn)
            T.copy(X[row, sn : sn + cn], x[:cn])
        if hmode == 1:
            _zw_hist_sb8_fast(y16, hist_i, hraw, 0, co)
        else:
            if hmode == 2:
                _zw_hist_sb8_fast(y16, hist_i, hraw, 1, co)
            else:
                _zw_hist_sb8(y16, hist_i, T.cast(nuc, "uint16"), co)
    if chunks % 2 == 1:
        st = (chunks - 1) * width
        ct = T.min(width, vocab - st)
        if hmode == 1:
            _zw_hist_sb8_fast(x16, hist_i, hraw, 0, ct)
        else:
            if hmode == 2:
                _zw_hist_sb8_fast(x16, hist_i, hraw, 1, ct)
            else:
                _zw_hist_sb8(x16, hist_i, T.cast(nuc, "uint16"), ct)
    hist_i[255] = hist_i[256]
    _zw_key_weights(kw, nuc + T.uint32(key_offset), 256, maximum, shift)
    _zw_boundary_vec(hist_i, kw, tmp_i, out_u, 256, T.int32(0), nuc,
                     base_above, target, T.int32(256))


@T.macro
def _zw_row_pass3_two(X, row, x, y, x16, y16, hist_i, kw, out, bounds_i, tmp_i, out_u,
                      maximum, nuc, base_above, target, vocab, width, chunks,
                      nkey: int, W: int, shift_amt: int, shift: int, dtype: str,
                      key_offset: int):
    _zw_zero_vecs(hist_i, 4, "int32")
    cmode = T.alloc_var("int32", init=0)
    craw = T.alloc_var("uint16", init=0)
    if nuc >= T.uint32(0x8000):
        cr = nuc ^ T.uint32(0x8000)
        if cr <= T.uint32(0x6C00):
            cmode = 1
            craw = T.cast(cr, "uint16")
    T.copy(X[row, 0:width], x[:width])
    for p in T.serial(chunks // 2):
        odd = p * 2 + 1
        even = p * 2
        so = odd * width
        co = T.min(width, vocab - so)
        T.copy(X[row, so : so + co], y[:co])
        ce = T.min(width, vocab - even * width)
        if cmode == 1:
            _zw_hist_coarse_fast(x16, hist_i, craw, nkey, shift_amt, ce)
        else:
            _zw_hist_coarse(x16, hist_i, T.cast(nuc, "uint16"), nkey, shift_amt, ce)
        if even + 2 < chunks:
            sn = (even + 2) * width
            cn = T.min(width, vocab - sn)
            T.copy(X[row, sn : sn + cn], x[:cn])
        if cmode == 1:
            _zw_hist_coarse_fast(y16, hist_i, craw, nkey, shift_amt, co)
        else:
            _zw_hist_coarse(y16, hist_i, T.cast(nuc, "uint16"), nkey, shift_amt, co)
    if chunks % 2 == 1:
        st = (chunks - 1) * width
        ct = T.min(width, vocab - st)
        if cmode == 1:
            _zw_hist_coarse_fast(x16, hist_i, craw, nkey, shift_amt, ct)
        else:
            _zw_hist_coarse(x16, hist_i, T.cast(nuc, "uint16"), nkey, shift_amt, ct)
    _zw_key_weights_cap(kw, nuc + T.uint32(key_offset), nkey, shift_amt, maximum, shift)
    _zw_bounds_coarse_b(hist_i, kw, T.cast(nuc, "int32"), base_above, target, nkey, W, bounds_i)
    if bounds_i[0] != 0:
        _zw_zero_vecs(hist_i, 4, "int32")
        out[0] = T.float32(0)
        span = bounds_i[3]
        lo2 = bounds_i[4]
        hi2 = bounds_i[5]
        hi2_val = _zw_vfk(T.cast(hi2, "uint32") + T.uint32(key_offset), shift)
        fmode = T.alloc_var("int32", init=0)
        fraw = T.alloc_var("uint16", init=0)
        if lo2 >= T.int32(0x8000):
            fr = T.cast(lo2, "uint32") ^ T.uint32(0x8000)
            if fr + T.cast(span - 1, "uint32") <= T.uint32(0x7BFF):
                fmode = 1
                fraw = T.cast(fr, "uint16")
        T.copy(X[row, 0:width], x[:width])
        for p in T.serial(chunks // 2):
            odd = p * 2 + 1
            even = p * 2
            so = odd * width
            co = T.min(width, vocab - so)
            T.copy(X[row, so : so + co], y[:co])
            ce = T.min(width, vocab - even * width)
            if fmode == 1:
                _zw_fine_mass_fast(x, x16, hist_i, out, fraw, span, hi2_val,
                                   maximum, dtype, ce)
            else:
                _zw_fine_mass(x, x16, hist_i, out, T.cast(lo2, "uint16"), span, hi2_val,
                              maximum, dtype, ce)
            if even + 2 < chunks:
                sn = (even + 2) * width
                cn = T.min(width, vocab - sn)
                T.copy(X[row, sn : sn + cn], x[:cn])
            if fmode == 1:
                _zw_fine_mass_fast(y, y16, hist_i, out, fraw, span, hi2_val,
                                   maximum, dtype, co)
            else:
                _zw_fine_mass(y, y16, hist_i, out, T.cast(lo2, "uint16"), span, hi2_val,
                              maximum, dtype, co)
        if chunks % 2 == 1:
            st = (chunks - 1) * width
            ct = T.min(width, vocab - st)
            if fmode == 1:
                _zw_fine_mass_fast(x, x16, hist_i, out, fraw, span, hi2_val,
                                   maximum, dtype, ct)
            else:
                _zw_fine_mass(x, x16, hist_i, out, T.cast(lo2, "uint16"), span, hi2_val,
                              maximum, dtype, ct)
        hist_i[255] = T.int32(0)
        mass_ab = T.alloc_var("float32", init=0)
        mass_ab = out[0]
        _zw_key_weights(kw, T.cast(lo2, "uint32") + T.uint32(key_offset), 256, maximum, shift)
        _zw_boundary_vec(hist_i, kw, tmp_i, out_u, 256, T.int32(0), lo2,
                         mass_ab, target, span)
    else:
        out_u[0] = T.uint32(0)
        out_u[1] = T.uint32(0)


@T.macro
def _zw_row_pass4(X, Y, row, x, y, x16, y16, bkey, neginf_bits: int, vocab, width, chunks):
    T.copy(X[row, 0:width], x[:width])
    for p in T.serial(chunks // 2):
        odd = p * 2 + 1
        even = p * 2
        so = odd * width
        co = T.min(width, vocab - so)
        T.copy(X[row, so : so + co], y[:co])
        ce = T.min(width, vocab - even * width)
        _zw_mask_inplace(x16, ce, bkey, neginf_bits)
        T.copy(x[:ce], Y[row, even * width : even * width + ce])
        if even + 2 < chunks:
            sn = (even + 2) * width
            cn = T.min(width, vocab - sn)
            T.copy(X[row, sn : sn + cn], x[:cn])
        _zw_mask_inplace(y16, co, bkey, neginf_bits)
        T.copy(y[:co], Y[row, so : so + co])
    if chunks % 2 == 1:
        st = (chunks - 1) * width
        ct = T.min(width, vocab - st)
        _zw_mask_inplace(x16, ct, bkey, neginf_bits)
        T.copy(x[:ct], Y[row, st : st + ct])


@T.macro
def _zw_boundary_vec(hist_i, kw, tmp_i, out_u, nkeys: int, kw_off, base_key,
                     above_mass, target, valid_limit):
    """Vectorized exact weighted suffix boundary over nkeys (multiple of 64).

    wm = hist * kw is stored in kw[0:nkeys]; block sums in kw[8192 + 8*blk];
    prefix scan inside the selected 64-key block finds the boundary lane.
    """
    nblocks = nkeys // 64
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        for blk in T.serial(nblocks):
            cnt = T.simd.vld(hist_i[blk * 64])
            cf = T.simd.vcvt(cnt, "float32", mask32)
            w = T.simd.vld(kw[kw_off + blk * 64])
            T.simd.vsts(kw[blk * 64], T.simd.vmul(cf, w, mask32), mask32)
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        for blk in T.serial(nblocks):
            w = T.simd.vld(kw[blk * 64])
            s = T.simd.vcadd(w, mask32)
            T.simd.vsts(kw[8192 + blk * 8], s, one, extent=1)
    carry = T.alloc_var("float32", init=above_mass)
    sel = T.alloc_var("int32", init=0)
    found = T.alloc_var("int32", init=0)
    for it in T.serial(nblocks):
        if found == 0:
            blk = nblocks - 1 - it
            bs = kw[8192 + blk * 8]
            if carry + bs >= target:
                sel = blk
                found = 1
            else:
                carry = carry + bs
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        lanes = T.simd.vci(T.int32(0), "int32")
        last = T.simd.vdup(T.uint32(63), "uint32")
        zero = T.simd.vdup(T.float32(0), "float32")
        w = T.simd.vld(kw[sel * 64])
        prefix = T.simd.alloc_local((1,), "float32")
        prefix[0] = w
        for k in T.Unroll(6, explicit=True):
            idx = T.simd.vmaxs(T.simd.vadds(lanes, T.int32(-(1 << k)), mask32), T.int32(0), mask32)
            shifted = T.simd.vselr(prefix[0], idx)
            active = T.simd.vcmps(lanes, T.int32(1 << k), mask32, op="ge")
            prefix[0] = T.simd.vadd(prefix[0], T.simd.vsel(shifted, zero, active), mask32)
        total = T.simd.vselr(prefix[0], last)
        sin = T.simd.vadd(T.simd.vsub(total, prefix[0], mask32), w, mask32)
        sglob = T.simd.vadds(sin, carry, mask32)
        cond = T.simd.vcmp(sglob, T.simd.vdup(target, "float32"), mask32, op="ge")
        one_i = T.simd.vdup(T.int32(1), "int32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        cntv = T.simd.vcadd(T.simd.vsel(one_i, zero_i, cond), mask32)
        T.simd.vsts(tmp_i[0], cntv, one, extent=1)
    if found != 0:
        off = T.alloc_var("int32", init=0)
        off = sel * 64 + tmp_i[0] - 1
        if off >= 0 and off < valid_limit:
            out_u[0] = T.cast(base_key, "uint32") + T.cast(off, "uint32")
            out_u[1] = T.uint32(1)
        else:
            out_u[0] = T.uint32(0)
            out_u[1] = T.uint32(0)
    else:
        out_u[0] = T.uint32(0)
        out_u[1] = T.uint32(0)


@T.macro
def _zw_hist_1024(buf16, hist_i, lo_val, count):
    """Exact 1024-key quad single pass: 4x256 bins via 8 dhistv2 with 0x04FF sentinel."""
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        h = T.simd.alloc_local((8,), "uint16")
        for k in T.Unroll(8, explicit=True):
            h[k] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(lo_val, "uint16")
        maxoff_v = T.simd.vdup(T.uint16(1023), "uint16")
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        sent_v = T.simd.vdup(T.uint16(0x04FF), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(buf16[j * 128])
            key = _zw_key_of(raw, mask16, sign_v, ffff_v)
            ge = T.simd.vcmp(key, lo_v, mask16, op="ge")
            off = T.simd.vsub(key, lo_v, mask16)
            le = T.simd.vcmp(off, maxoff_v, mask16, op="le")
            inb = T.simd.pand(ge, le, mask16)
            mapped = T.simd.vsel(off, sent_v, inb)
            q = T.simd.vshrs(mapped, T.uint16(8), mask16)
            u8 = T.reinterpret(mapped, "uint8x256")
            m0 = T.simd.vcmps(q, T.uint16(0), mask16, op="eq")
            T.simd.dhistv2(h[0], u8, m0, bin=0)
            T.simd.dhistv2(h[1], u8, m0, bin=1)
            m1 = T.simd.vcmps(q, T.uint16(1), mask16, op="eq")
            T.simd.dhistv2(h[2], u8, m1, bin=0)
            T.simd.dhistv2(h[3], u8, m1, bin=1)
            m2 = T.simd.vcmps(q, T.uint16(2), mask16, op="eq")
            T.simd.dhistv2(h[4], u8, m2, bin=0)
            T.simd.dhistv2(h[5], u8, m2, bin=1)
            m3 = T.simd.vcmps(q, T.uint16(3), mask16, op="eq")
            T.simd.dhistv2(h[6], u8, m3, bin=0)
            T.simd.dhistv2(h[7], u8, m3, bin=1)
        _zw_acc4_i32(hist_i, 0, h[0], h[1], mask32)
        _zw_acc4_i32(hist_i, 256, h[2], h[3], mask32)
        _zw_acc4_i32(hist_i, 512, h[4], h[5], mask32)
        _zw_acc4_i32(hist_i, 768, h[6], h[7], mask32)


@T.macro
def _zw_hist_1024_fast(buf16, hist_i, raw_lo, neg: int, count):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        h = T.simd.alloc_local((8,), "uint16")
        for k in T.Unroll(8, explicit=True):
            h[k] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(raw_lo, "uint16")
        maxoff_v = T.simd.vdup(T.uint16(1023), "uint16")
        sent_v = T.simd.vdup(T.uint16(0x04FF), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(buf16[j * 128])
            if neg == 1:  # noqa: SIM108
                off = T.simd.vsub(lo_v, raw, mask16)
            else:
                off = T.simd.vsub(raw, lo_v, mask16)
            inb = T.simd.vcmp(off, maxoff_v, mask16, op="le")
            mapped = T.simd.vsel(off, sent_v, inb)
            q = T.simd.vshrs(mapped, T.uint16(8), mask16)
            u8 = T.reinterpret(mapped, "uint8x256")
            m0 = T.simd.vcmps(q, T.uint16(0), mask16, op="eq")
            T.simd.dhistv2(h[0], u8, m0, bin=0)
            T.simd.dhistv2(h[1], u8, m0, bin=1)
            m1 = T.simd.vcmps(q, T.uint16(1), mask16, op="eq")
            T.simd.dhistv2(h[2], u8, m1, bin=0)
            T.simd.dhistv2(h[3], u8, m1, bin=1)
            m2 = T.simd.vcmps(q, T.uint16(2), mask16, op="eq")
            T.simd.dhistv2(h[4], u8, m2, bin=0)
            T.simd.dhistv2(h[5], u8, m2, bin=1)
            m3 = T.simd.vcmps(q, T.uint16(3), mask16, op="eq")
            T.simd.dhistv2(h[6], u8, m3, bin=0)
            T.simd.dhistv2(h[7], u8, m3, bin=1)
        _zw_acc4_i32(hist_i, 0, h[0], h[1], mask32)
        _zw_acc4_i32(hist_i, 256, h[2], h[3], mask32)
        _zw_acc4_i32(hist_i, 512, h[4], h[5], mask32)
        _zw_acc4_i32(hist_i, 768, h[6], h[7], mask32)


@T.macro
def _zw_row_pass3_quad(X, row, x, y, x16, y16, hist_i, kw, tmp_i, out_u,
                       maximum, nuc, base_above, target, vocab, width, chunks,
                       shift: int, key_offset: int):
    _zw_zero_vecs(hist_i, 16, "int32")
    qmode = T.alloc_var("int32", init=0)
    qraw = T.alloc_var("uint16", init=0)
    if nuc >= T.uint32(0x8000):
        qr = nuc ^ T.uint32(0x8000)
        if qr <= T.uint32(0x7C00):
            qmode = 1
            qraw = T.cast(qr, "uint16")
    else:
        qr2 = nuc ^ T.uint32(0xFFFF)
        if qr2 >= T.uint32(0x83FF):
            qmode = 2
            qraw = T.cast(qr2, "uint16")
    T.copy(X[row, 0:width], x[:width])
    for p in T.serial(chunks // 2):
        odd = p * 2 + 1
        even = p * 2
        so = odd * width
        co = T.min(width, vocab - so)
        T.copy(X[row, so : so + co], y[:co])
        ce = T.min(width, vocab - even * width)
        if qmode == 1:
            _zw_hist_1024_fast(x16, hist_i, qraw, 0, ce)
        else:
            if qmode == 2:
                _zw_hist_1024_fast(x16, hist_i, qraw, 1, ce)
            else:
                _zw_hist_1024(x16, hist_i, T.cast(nuc, "uint16"), ce)
        if even + 2 < chunks:
            sn = (even + 2) * width
            cn = T.min(width, vocab - sn)
            T.copy(X[row, sn : sn + cn], x[:cn])
        if qmode == 1:
            _zw_hist_1024_fast(y16, hist_i, qraw, 0, co)
        else:
            if qmode == 2:
                _zw_hist_1024_fast(y16, hist_i, qraw, 1, co)
            else:
                _zw_hist_1024(y16, hist_i, T.cast(nuc, "uint16"), co)
    if chunks % 2 == 1:
        st = (chunks - 1) * width
        ct = T.min(width, vocab - st)
        if qmode == 1:
            _zw_hist_1024_fast(x16, hist_i, qraw, 0, ct)
        else:
            if qmode == 2:
                _zw_hist_1024_fast(x16, hist_i, qraw, 1, ct)
            else:
                _zw_hist_1024(x16, hist_i, T.cast(nuc, "uint16"), ct)
    _zw_key_weights(kw, nuc + T.uint32(key_offset), 1024, maximum, shift)
    _zw_boundary_vec(hist_i, kw, tmp_i, out_u, 1024, T.int32(0), nuc,
                     base_above, target, T.int32(1024))


# ===========================================================================
# v9 P0: value-domain linear 255-bin dhistv2 + UB exact compact for cross-zero
# ===========================================================================


@T.macro
def _zw_lin_hist(buf, hist_i, lo_f, inv_w1, hi_f, dtype: str, count):
    """Linear 255-bin coarse histogram over [lo_f, hi_f); out-of-window -> sentinel 255."""
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        h0 = T.simd.alloc_local((1,), "uint16")
        h1 = T.simd.alloc_local((1,), "uint16")
        h0[0] = T.simd.vdup(T.uint16(0), "uint16")
        h1[0] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(lo_f, "float32")
        hi_v = T.simd.vdup(hi_f, "float32")
        inv_v = T.simd.vdup(inv_w1, "float32")
        zero = T.simd.vdup(T.float32(0), "float32")
        sent_v = T.simd.vdup(T.int32(255), "int32")
        z_i = T.simd.vdup(T.int32(0), "int32")
        cap = T.simd.vdup(T.int32(254), "int32")
        for j in T.serial(count // 64):
            val = load_f32(buf, j * 64, dtype)
            ge = T.simd.vcmp(val, lo_v, mask32, op="ge")
            lt = T.simd.vcmp(val, hi_v, mask32, op="lt")
            inb = T.simd.pand(ge, lt, mask32)
            diff = T.simd.vmul(T.simd.vsub(val, lo_v, mask32), inv_v, mask32)
            diff = T.simd.vsel(diff, zero, inb)
            bi = T.simd.vcvt(diff, "int32", mask32, round="ROUND_Z", sat=False)
            bi = T.simd.vmax(T.simd.vmin(bi, cap, mask32), z_i, mask32)
            mapped = T.simd.vsel(bi, sent_v, inb)
            u8 = T.reinterpret(mapped, "uint8x256")
            T.simd.dhistv2(h0[0], u8, mask32, bin=0)
            T.simd.dhistv2(h1[0], u8, mask32, bin=1)
        _zw_acc4_i32(hist_i, 0, h0[0], h1[0], mask32)


@T.macro
def _zw_vec_bracket(hist_i, kw, base_above, target, out_i, need_cnt: bool):
    """Vectorized conservative bucket bracket over 254 valid buckets (blocks of 64).

    Scratch in kw: [1024..1279] hi_m, [1280..1535] lo_m, [1536..] block sums.
    Writes out_i[0]=b0, out_i[1]=b1, out_i[2]=seen, out_i[3]=cnt_win (if need_cnt).
    """
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        lanes = T.simd.vci(T.int32(0), "int32")
        zero_f = T.simd.vdup(T.float32(0), "float32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        for blk in T.serial(4):
            b = T.simd.vadds(lanes, T.int32(blk * 64), mask32)
            valid = T.simd.vcmps(b, T.int32(255), mask32, op="lt")
            cnt_i = T.simd.vld(hist_i[blk * 64])
            cnt_f = T.simd.vcvt(cnt_i, "float32", mask32)
            cnt_f = T.simd.vsel(cnt_f, zero_f, valid)
            wlo = T.simd.vld(kw[blk * 64])
            nxt_off = (blk + 1) * 64 - (blk // 3) * 256
            wnext = T.simd.vld(kw[nxt_off])
            idx1 = T.simd.vmins(T.simd.vadds(lanes, T.int32(1), mask32), T.int32(63), mask32)
            w_hi0 = T.simd.vselr(wlo, idx1)
            w_first = T.simd.vselr(wnext, zero_i)
            last_lane = T.simd.vcmps(lanes, T.int32(63), mask32, op="eq")
            whi = T.simd.vsel(w_first, w_hi0, last_lane)
            hi_m = T.simd.vmul(cnt_f, whi, mask32)
            lo_m = T.simd.vmul(cnt_f, wlo, mask32)
            T.simd.vsts(kw[1024 + blk * 64], hi_m, mask32)
            T.simd.vsts(kw[1280 + blk * 64], lo_m, mask32)
            T.simd.vsts(kw[1536 + blk * 16], T.simd.vcadd(hi_m, mask32), one, extent=1)
            T.simd.vsts(kw[1536 + blk * 16 + 8], T.simd.vcadd(lo_m, mask32), one, extent=1)
    # 4-step scalar block selection for b1 (upper bucket): highest block whose hi suffix reaches target.
    sel_hi = T.alloc_var("int32", init=-1)
    carry_hi = T.alloc_var("float32", init=base_above)
    for it in T.serial(4):
        k = 3 - it
        bs = kw[1536 + k * 16]
        if sel_hi < 0 and carry_hi + bs >= target:
            sel_hi = k
        if sel_hi < 0:
            carry_hi = carry_hi + bs
    # 4-step scalar block selection for b0 (lower bucket): lowest block where above-lo <= target.
    sel_lo = T.alloc_var("int32", init=-1)
    carry_lo = T.alloc_var("float32", init=base_above)
    tot_lo = (
        kw[1536 + 0 * 16 + 8] + kw[1536 + 1 * 16 + 8]
        + kw[1536 + 2 * 16 + 8] + kw[1536 + 3 * 16 + 8]
    )
    running = T.alloc_var("float32", init=base_above + tot_lo)
    for k in T.serial(4):
        running = running - kw[1536 + k * 16 + 8]
        if sel_lo < 0 and running <= target:
            sel_lo = k
            carry_lo = running
    sh = T.if_then_else(sel_hi >= 0, sel_hi, 0)
    sl = T.if_then_else(sel_lo >= 0, sel_lo, 0)
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        lanes = T.simd.vci(T.int32(0), "int32")
        zero = T.simd.vdup(T.float32(0), "float32")
        one_i = T.simd.vdup(T.int32(1), "int32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        hiv = T.simd.alloc_local((1,), "float32")
        hiv[0] = T.simd.vld(kw[1024 + sh * 64])
        for k in T.Unroll(6, explicit=True):
            idx = T.simd.vmins(T.simd.vadds(lanes, T.int32(1 << k), mask32), T.int32(63), mask32)
            shifted = T.simd.vselr(hiv[0], idx)
            active = T.simd.vcmps(lanes, T.int32(64 - (1 << k)), mask32, op="lt")
            hiv[0] = T.simd.vadd(hiv[0], T.simd.vsel(shifted, zero, active), mask32)
        hsum = T.simd.vadds(hiv[0], carry_hi, mask32)
        cond_hi = T.simd.vcmp(hsum, T.simd.vdup(target, "float32"), mask32, op="ge")
        cnt_hi = T.simd.vcadd(T.simd.vsel(one_i, zero_i, cond_hi), mask32)
        T.simd.vsts(out_i[8], cnt_hi, one, extent=1)
        lom = T.simd.alloc_local((1,), "float32")
        lov = T.simd.alloc_local((1,), "float32")
        lom[0] = T.simd.vld(kw[1280 + sl * 64])
        lov[0] = lom[0]
        for k in T.Unroll(6, explicit=True):
            idx = T.simd.vmins(T.simd.vadds(lanes, T.int32(1 << k), mask32), T.int32(63), mask32)
            shifted = T.simd.vselr(lov[0], idx)
            active = T.simd.vcmps(lanes, T.int32(64 - (1 << k)), mask32, op="lt")
            lov[0] = T.simd.vadd(lov[0], T.simd.vsel(shifted, zero, active), mask32)
        excl = T.simd.vsub(lov[0], lom[0], mask32)
        lsum = T.simd.vadds(excl, carry_lo, mask32)
        cond_lo = T.simd.vcmp(lsum, T.simd.vdup(target, "float32"), mask32, op="le")
        cnt_lo = T.simd.vcadd(T.simd.vsel(one_i, zero_i, cond_lo), mask32)
        T.simd.vsts(out_i[0], cnt_lo, one, extent=1)
    cnt_hi_s = out_i[8]
    cnt_lo_s = out_i[0]
    b0v = T.alloc_var("int32", init=-1)
    b1v = T.alloc_var("int32", init=-1)
    if sel_hi >= 0 and cnt_hi_s > 0:
        b1v = sel_hi * 64 + cnt_hi_s - 1
    if sel_lo >= 0 and cnt_lo_s > 0:
        b0v = sel_lo * 64 + (64 - cnt_lo_s)
    seen = T.alloc_var("int32", init=0)
    if b0v >= 0 and b1v >= 0 and b1v >= b0v:
        seen = 1
    cnt_win = T.alloc_var("int32", init=0)
    if need_cnt and seen != 0:
        with T.SimdVF():
            mask32 = T.simd.pset(32)
            one = T.simd.pset(32, "PAT_VL1")
            lanes = T.simd.vci(T.int32(0), "int32")
            zero_i = T.simd.vdup(T.int32(0), "int32")
            b0_v = T.simd.vdup(b0v, "int32")
            b1_v = T.simd.vdup(b1v, "int32")
            acc = T.simd.alloc_local((1,), "int32")
            acc[0] = zero_i
            for blk in T.serial(4):
                b = T.simd.vadds(lanes, T.int32(blk * 64), mask32)
                cond = T.simd.pand(
                    T.simd.vcmp(b, b0_v, mask32, op="ge"),
                    T.simd.vcmp(b, b1_v, mask32, op="le"),
                    mask32,
                )
                cnt_i = T.simd.vld(hist_i[blk * 64])
                acc[0] = T.simd.vadd(acc[0], T.simd.vsel(cnt_i, zero_i, cond), mask32)
            T.simd.vsts(out_i[8], T.simd.vcadd(acc[0], mask32), one, extent=1)
        cnt_win = out_i[8]
    out_i[0] = b0v
    out_i[1] = b1v
    out_i[2] = seen
    out_i[3] = cnt_win


@T.macro
def _zw_lin_bounds(hist_i, kw, lo_f, hi_f, maximum, base_above, target, out_i, out_f):
    """Conservative bucket bracket with vectorized 4-block suffix scan -> narrow float window."""
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        w1_f = (hi_f - lo_f) / T.float32(255.0)
        lanes = T.simd.vci(T.int32(0), "int32")
        maxv = T.simd.vdup(maximum, "float32")
        lo_v = T.simd.vdup(lo_f, "float32")
        w1_v = T.simd.vdup(w1_f, "float32")
        for blk in T.serial(4):
            idx = T.simd.vadds(lanes, T.int32(blk * 64), mask32)
            idx_f = T.simd.vcvt(idx, "float32", mask32)
            edge = T.simd.vadd(lo_v, T.simd.vmul(idx_f, w1_v, mask32), mask32)
            wv = T.simd.vexpdif(edge, maxv, mask32)
            T.simd.vsts(kw[blk * 64], wv, mask32)
    w1 = (hi_f - lo_f) / T.float32(255.0)
    _zw_vec_bracket(hist_i, kw, base_above, target, out_i, True)
    if out_i[2] != 0:
        b0e = out_i[0]
        b1e = out_i[1]
        cnt_win = out_i[3]
        out_f[0] = lo_f + T.cast(b0e, "float32") * w1
        out_f[1] = lo_f + T.cast(b1e + 1, "float32") * w1
        if cnt_win <= T.int32(16384):
            out_i[0] = 1
            out_i[1] = cnt_win
        else:
            out_i[0] = 0
    else:
        out_i[0] = 0


@T.macro
def _zw_lin_compact(buf, w_ub, stats, cnt_i, lo2, hi2, maximum, dtype: str, count):
    """Exact compact weights + production ordered keys for x in [lo2, hi2); above mass for >=hi2."""
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        lo_v = T.simd.vdup(lo2, "float32")
        hi_v = T.simd.vdup(hi2, "float32")
        aacc = T.simd.alloc_local((1,), "float32")
        aacc[0] = zero
        base = T.simd.alloc_local((1,), "int32")
        base[0] = T.simd.vdup(cnt_i[0], "int32")
        cap = T.simd.vdup(T.int32(16383), "int32")
        one_i = T.simd.vdup(T.int32(1), "int32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        for j in T.serial(count // 64):
            val = load_f32(buf, j * 64, dtype)
            weight = T.simd.vexpdif(val, largest, mask32)
            inwin = T.simd.pand(
                T.simd.vcmp(val, lo_v, mask32, op="ge"),
                T.simd.vcmp(val, hi_v, mask32, op="lt"),
                mask32,
            )
            above = T.simd.vcmp(val, hi_v, mask32, op="ge")
            aacc[0] = T.simd.vadd(aacc[0], T.simd.vsel(weight, zero, above), mask32)
            pref = T.simd.vusqz(inwin, "int32")
            idx = T.simd.vadd(base[0], pref, mask32)
            idx_c = T.simd.vmin(idx, cap, mask32)
            idx_u = T.reinterpret(idx_c, "uint32x64")
            T.simd.vscatter(weight, w_ub[0], idx_u, inwin)
            tot = T.simd.vadd(pref, T.simd.vsel(one_i, zero_i, inwin), mask32)
            totb = T.simd.vdupv(tot, mask32, pos="POS_HIGHEST")
            base[0] = T.simd.vadd(base[0], totb, mask32)
        T.simd.vsts(stats[0], T.simd.vcadd(aacc[0], mask32), one, extent=1)
        T.simd.vsts(cnt_i[0], base[0], one, extent=1)


def _zw_key_scalar(value, shift: int):
    v = T.cast(value, "float32")
    bits = T.reinterpret(T.if_then_else(v == 0, T.float32(0), v), "uint32")
    k = T.if_then_else(
        T.isnan(v), T.uint32(0xFFFFFFFF),
        T.if_then_else(bits >> 31 != 0, ~bits, bits ^ T.uint32(0x80000000)),
    )
    return k >> shift


@T.macro
def _w4_ub_scan(w_ub, stats, cnt_i, above_mass, target, maximum, klo, khi, maxbits: int,
                shift: int, out_u):
    """4-way UB scan over compacted fp32 weights: 2 key bits per round (quarter split)."""
    span = T.cast(khi, "int32") - T.cast(klo, "int32")
    n = T.alloc_var("int32", init=0)
    n = span + T.int32(1)
    rounds = T.alloc_var("int32", init=0)
    for _k in T.serial(maxbits):
        if n > T.int32(1):
            rounds = rounds + 1
            n = (n + T.int32(3)) // 4
    full = cnt_i[0] // 64
    rem = cnt_i[0] - full * 64
    lo_off = T.alloc_var("int32", init=0)
    hi_off = T.alloc_var("int32", init=0)
    hi_off = span
    for _r in T.serial(rounds):
        width = hi_off - lo_off + 1
        if width > T.int32(1):
            p1 = T.alloc_var("int32", init=0)
            p2 = T.alloc_var("int32", init=0)
            p3 = T.alloc_var("int32", init=0)
            if width >= T.int32(4):
                p1 = lo_off + width // 4
                p2 = lo_off + width // 2
                p3 = lo_off + (3 * width) // 4
            else:
                if width == T.int32(3):
                    p1 = lo_off
                    p2 = lo_off + 1
                    p3 = hi_off
                else:
                    p1 = lo_off
                    p2 = hi_off
                    p3 = hi_off
            k1 = T.cast(klo, "int32") + p1
            k2 = T.cast(klo, "int32") + p2
            k3 = T.cast(klo, "int32") + p3
            with T.SimdVF():
                mask32 = T.simd.pset(32)
                one = T.simd.pset(32, "PAT_VL1")
                zero = T.simd.vdup(T.float32(0), "float32")
                largest = T.simd.vdup(maximum, "float32")
                th1 = T.simd.vexpdif(
                    _zw_vfk_vec(T.simd.vdup(T.cast(k1, "uint32"), "uint32"), mask32, shift),
                    largest, mask32,
                )
                th2 = T.simd.vexpdif(
                    _zw_vfk_vec(T.simd.vdup(T.cast(k2, "uint32"), "uint32"), mask32, shift),
                    largest, mask32,
                )
                th3 = T.simd.vexpdif(
                    _zw_vfk_vec(T.simd.vdup(T.cast(k3, "uint32"), "uint32"), mask32, shift),
                    largest, mask32,
                )
                acc = T.simd.alloc_local((3,), "float32")
                for jj in T.Unroll(3, explicit=True):
                    acc[jj] = zero
                for j in T.serial(full):
                    w = T.simd.vld(w_ub[j * 64])
                    acc[0] = T.simd.vadd(acc[0], T.simd.vsel(w, zero, T.simd.vcmp(w, th1, mask32, op="ge")), mask32)
                    acc[1] = T.simd.vadd(acc[1], T.simd.vsel(w, zero, T.simd.vcmp(w, th2, mask32, op="ge")), mask32)
                    acc[2] = T.simd.vadd(acc[2], T.simd.vsel(w, zero, T.simd.vcmp(w, th3, mask32, op="ge")), mask32)
                if rem > 0:
                    valid = T.simd.update_mask(rem, 32)
                    w = T.simd.vld(w_ub[full * 64])
                    acc[0] = T.simd.vadd(acc[0], T.simd.vsel(w, zero, T.simd.pand(valid, T.simd.vcmp(w, th1, mask32, op="ge"), mask32)), mask32)
                    acc[1] = T.simd.vadd(acc[1], T.simd.vsel(w, zero, T.simd.pand(valid, T.simd.vcmp(w, th2, mask32, op="ge"), mask32)), mask32)
                    acc[2] = T.simd.vadd(acc[2], T.simd.vsel(w, zero, T.simd.pand(valid, T.simd.vcmp(w, th3, mask32, op="ge"), mask32)), mask32)
                T.simd.vsts(stats[0], T.simd.vcadd(acc[0], mask32), one, extent=1)
                T.simd.vsts(stats[8], T.simd.vcadd(acc[1], mask32), one, extent=1)
                T.simd.vsts(stats[16], T.simd.vcadd(acc[2], mask32), one, extent=1)
            f1 = above_mass + stats[0]
            f2 = above_mass + stats[8]
            f3 = above_mass + stats[16]
            if f3 >= target:
                lo_off = p3
            else:
                if f2 >= target:
                    lo_off = p2
                    hi_off = p3 - 1
                else:
                    if f1 >= target:
                        lo_off = p1
                        hi_off = p2 - 1
                    else:
                        hi_off = p1 - 1
    out_u[0] = T.cast(T.cast(klo, "int32") + lo_off, "uint32")
    out_u[1] = T.uint32(1)


@T.macro
def _zw_row_pass3_linear(X, row, x, y, hist_i, w_ub, kw, stats, cnt_i, bounds_i,
                         lin_f, out_u, maximum, lo_f, hi_f, base_above, target,
                         vocab, width, chunks, dtype: str, shift: int, bits: int):
    _zw_zero_vecs(hist_i, 4, "int32")
    inv_w1 = T.float32(255.0) / (hi_f - lo_f)
    T.copy(X[row, 0:width], x[:width])
    for p in T.serial(chunks // 2):
        odd = p * 2 + 1
        even = p * 2
        so = odd * width
        co = T.min(width, vocab - so)
        T.copy(X[row, so : so + co], y[:co])
        ce = T.min(width, vocab - even * width)
        _zw_lin_hist(x, hist_i, lo_f, inv_w1, hi_f, dtype, ce)
        if even + 2 < chunks:
            sn = (even + 2) * width
            cn = T.min(width, vocab - sn)
            T.copy(X[row, sn : sn + cn], x[:cn])
        _zw_lin_hist(y, hist_i, lo_f, inv_w1, hi_f, dtype, co)
    if chunks % 2 == 1:
        st = (chunks - 1) * width
        ct = T.min(width, vocab - st)
        _zw_lin_hist(x, hist_i, lo_f, inv_w1, hi_f, dtype, ct)
    _zw_lin_bounds(hist_i, kw, lo_f, hi_f, maximum, base_above, target, bounds_i, lin_f)
    if bounds_i[0] != 0:
        lo2 = lin_f[0]
        hi2 = lin_f[1]
        cnt_i[0] = T.int32(0)
        above = T.alloc_var("float32", init=0)
        T.copy(X[row, 0:width], x[:width])
        for p in T.serial(chunks // 2):
            odd = p * 2 + 1
            even = p * 2
            so = odd * width
            co = T.min(width, vocab - so)
            T.copy(X[row, so : so + co], y[:co])
            ce = T.min(width, vocab - even * width)
            _zw_lin_compact(x, w_ub, stats, cnt_i, lo2, hi2, maximum, dtype, ce)
            above = above + stats[0]
            if even + 2 < chunks:
                sn = (even + 2) * width
                cn = T.min(width, vocab - sn)
                T.copy(X[row, sn : sn + cn], x[:cn])
            _zw_lin_compact(y, w_ub, stats, cnt_i, lo2, hi2, maximum, dtype, co)
            above = above + stats[0]
        if chunks % 2 == 1:
            st = (chunks - 1) * width
            ct = T.min(width, vocab - st)
            _zw_lin_compact(x, w_ub, stats, cnt_i, lo2, hi2, maximum, dtype, ct)
            above = above + stats[0]
        if cnt_i[0] > 0 and cnt_i[0] <= T.int32(16384):
            klo = _zw_key_scalar(lo2, shift)
            khi = _zw_key_scalar(hi2, shift)
            if klo <= khi:
                _w4_ub_scan(w_ub, stats, cnt_i, above, target, maximum, klo, khi, bits, shift, out_u)
            else:
                out_u[0] = T.uint32(0)
                out_u[1] = T.uint32(0)
        else:
            out_u[0] = T.uint32(0)
            out_u[1] = T.uint32(0)
    else:
        out_u[0] = T.uint32(0)
        out_u[1] = T.uint32(0)


@T.macro
def _zw_key_weights_cap(kw, base_key, nkey: int, shift_w: int, maximum, shift: int):
    """256 coarse boundary weights: key = base + min(idx << shift_w, nkey-1)."""
    with T.SimdVF():
        mask = T.simd.pset(32)
        lanes = T.simd.vci(T.int32(0), "int32")
        maxv = T.simd.vdup(maximum, "float32")
        lowmask = T.simd.vdup(T.uint32((1 << shift) - 1), "uint32")
        signbit = T.simd.vdup(T.uint32(0x80000000), "uint32")
        allones = T.simd.vdup(T.uint32(0xFFFFFFFF), "uint32")
        capv = T.simd.vdup(T.uint32(nkey - 1), "uint32")
        for blk in T.serial(4):
            idx = T.simd.vadds(lanes, T.int32(blk * 64), mask)
            idx_u = T.reinterpret(idx, "uint32x64")
            off = T.simd.vshls(idx_u, T.uint32(shift_w), mask)
            is_last = T.simd.vcmps(idx_u, T.uint32(255), mask, op="eq")
            off = T.simd.vsel(capv, off, is_last)
            key_u = T.simd.vadd(T.simd.vdup(base_key, "uint32"), off, mask)
            full = T.simd.vshls(key_u, T.uint32(shift), mask)
            high0 = T.simd.vcmps(full, T.uint32(0x80000000), mask, op="lt")
            full2 = T.simd.vsel(T.simd.vor(full, lowmask, mask), full, high0)
            raw = T.simd.vsel(
                T.simd.vxor(full2, allones, mask),
                T.simd.vxor(full2, signbit, mask),
                high0,
            )
            val = T.reinterpret(raw, "float32x64")
            w = T.simd.vexpdif(val, maxv, mask)
            T.simd.vsts(kw[blk * 64], w, mask)


@T.macro
def _zw_bounds_coarse_b(hist_i, kw, lo, base_above, target, nkey: int, W: int, out_i):
    """Coarse bucket bracket using 256 boundary weights (kw[b], kw[b+1])."""
    _zw_vec_bracket(hist_i, kw, base_above, target, out_i, False)
    if out_i[2] != 0:
        b0v = out_i[0]
        b1v = out_i[1]
        lo2 = lo + b0v * W
        hi2 = T.if_then_else(b1v == 254, lo + nkey - 1, lo + (b1v + 1) * W - 1)
        span = hi2 - lo2 + 1
        if span <= 255:
            out_i[0] = 1
            out_i[1] = b0v
            out_i[2] = b1v
            out_i[3] = span
            out_i[4] = lo2
            out_i[5] = hi2
        else:
            out_i[0] = 0
    else:
        out_i[0] = 0


# ===========================================================================
# v11 2D Zero-W independent builder helpers (manual schedule, explicit syncs)
# ===========================================================================

def _p2d_maxkey(rmax):
    u = T.reinterpret(rmax, "uint32")
    raw_m = T.cast(u >> 16, "uint16")
    return T.cast(
        T.if_then_else(
            raw_m >= T.uint16(0x8000), raw_m ^ T.uint16(0xFFFF), raw_m ^ T.uint16(0x8000)
        ),
        "uint32",
    )


def _p2d_sub_sat(k, d):
    return T.if_then_else(k > T.uint32(d), k - T.uint32(d), T.uint32(0))


@T.macro
def _p2d_max_nan(x, cur, st, count):
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        acc = T.simd.alloc_local(1, "float32")
        nacc = T.simd.alloc_local(1, "float32")
        neg = T.simd.vdup(-T.infinity("float32"), "float32")
        zero = T.simd.vdup(T.float32(0), "float32")
        inc = T.simd.vdup(T.float32(1), "float32")
        acc[0] = neg
        nacc[0] = zero
        for j in T.serial(count // 64):
            val = T.simd.vcvt(T.simd.vld(x[cur, j * 64], dist="UNPK_B16"), "float32", part=0)
            nan = T.simd.vcmp(val, val, mask, op="ne")
            acc[0] = T.simd.vmax(acc[0], T.simd.vsel(neg, val, nan), mask)
            nacc[0] = T.simd.vadd(nacc[0], T.simd.vsel(inc, zero, nan), mask)
        T.simd.vsts(st[0], T.simd.vcmax(acc[0], mask), one, dist="ONEPT_B32")
        T.simd.vsts(st[8], T.simd.vcadd(nacc[0], mask), one, dist="ONEPT_B32")


@T.macro
def _p2d_max_nan_u16(x16, cur, mn_ub, count):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        one16 = T.simd.pset(16, "PAT_VL1")
        zero_u = T.simd.vdup(T.uint16(0), "uint16")
        one_u = T.simd.vdup(T.uint16(1), "uint16")
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        absmask = T.simd.vdup(T.uint16(0x7FFF), "uint16")
        acc_key = T.simd.alloc_local(1, "uint16")
        nacc = T.simd.alloc_local(1, "uint16")
        acc_key[0] = T.simd.vdup(mn_ub[0], "uint16")
        nacc[0] = T.simd.vdup(mn_ub[16], "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(x16[cur, j * 128])
            absr = T.simd.vand(raw, absmask, mask16)
            isnan = T.simd.vcmps(absr, T.uint16(0x7F80), mask16, op="gt")
            nacc[0] = T.simd.vadd(nacc[0], one_u, isnan, mode="MODE_MERGING")
            neg = T.simd.vcmp(raw, sign_v, mask16, op="ge")
            flip = T.simd.vsel(ffff_v, sign_v, neg)
            key = T.simd.vxor(raw, flip, mask16)
            clean = T.simd.vsel(zero_u, key, isnan)
            acc_key[0] = T.simd.vmax(acc_key[0], clean, mask16)
        T.simd.vsts(mn_ub[0], T.simd.vcmax(acc_key[0], mask16), one16, extent=1)
        T.simd.vsts(mn_ub[16], T.simd.vcmax(nacc[0], mask16), one16, extent=1)


@T.macro
def _p2d_mass(x, cur, st, off, count, maximum, va1, va2, va3):
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        total = T.simd.alloc_local(1, "float32")
        acc = T.simd.alloc_local(3, "float32")
        total[0] = zero
        for j in T.Unroll(3, explicit=True):
            acc[j] = zero
        v1 = T.simd.vdup(va1, "float32")
        v2 = T.simd.vdup(va2, "float32")
        v3 = T.simd.vdup(va3, "float32")
        for j in T.serial(count // 64):
            val = T.simd.vcvt(T.simd.vld(x[cur, j * 64], dist="UNPK_B16"), "float32", part=0)
            w = T.simd.vexpdif(val, largest, mask)
            total[0] = T.simd.vadd(total[0], w, mask)
            acc[0] = T.simd.vadd(acc[0], w, T.simd.vcmp(val, v1, mask, op="ge"), mode="MODE_MERGING")
            acc[1] = T.simd.vadd(acc[1], w, T.simd.vcmp(val, v2, mask, op="ge"), mode="MODE_MERGING")
            acc[2] = T.simd.vadd(acc[2], w, T.simd.vcmp(val, v3, mask, op="ge"), mode="MODE_MERGING")
        T.simd.vsts(st[off], T.simd.vcadd(total[0], mask), one, extent=1)
        for j in T.Unroll(3, explicit=True):
            T.simd.vsts(st[off + (j + 1) * 8], T.simd.vcadd(acc[j], mask), one, extent=1)


@T.macro
def _p2d_hist_sb8_chunk(x16, cur, hist_i, lo_val, count):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        h0 = T.simd.alloc_local((1,), "uint16")
        h1 = T.simd.alloc_local((1,), "uint16")
        ex = T.simd.alloc_local((1,), "uint16")
        h0[0] = T.simd.vdup(T.uint16(0), "uint16")
        h1[0] = T.simd.vdup(T.uint16(0), "uint16")
        ex[0] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(lo_val, "uint16")
        maxoff_v = T.simd.vdup(T.uint16(254), "uint16")
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        sent_v = T.simd.vdup(T.uint16(255), "uint16")
        one_u = T.simd.vdup(T.uint16(1), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(x16[cur, j * 128])
            key = _zw_key_of(raw, mask16, sign_v, ffff_v)
            off = T.simd.vsub(key, lo_v, mask16)
            inb = T.simd.vcmp(off, maxoff_v, mask16, op="le")
            mapped = T.simd.vsel(off, sent_v, inb)
            u8 = T.reinterpret(mapped, "uint8x256")
            T.simd.dhistv2(h0[0], u8, mask16, bin=0)
            T.simd.dhistv2(h1[0], u8, mask16, bin=1)
            eq = T.simd.vcmps(off, T.uint16(255), mask16, op="eq")
            ex[0] = T.simd.vadd(ex[0], one_u, eq, mode="MODE_MERGING")
        _zw_acc4_i32(hist_i, 0, h0[0], h1[0], mask32)
        tot = T.simd.vcadd(ex[0], mask16)
        cur_ex = T.simd.vld(hist_i[256])
        T.simd.vsts(hist_i[256],
                    T.simd.vadd(cur_ex, T.reinterpret(tot, "int32x64"), mask32), mask32)


@T.macro
def _p2d_hist_quad_chunk(x16, cur, hist_i, lo_val, count):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        h = T.simd.alloc_local((8,), "uint16")
        for k in T.Unroll(8, explicit=True):
            h[k] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(lo_val, "uint16")
        maxoff_v = T.simd.vdup(T.uint16(1023), "uint16")
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        sent_v = T.simd.vdup(T.uint16(0x04FF), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(x16[cur, j * 128])
            key = _zw_key_of(raw, mask16, sign_v, ffff_v)
            off = T.simd.vsub(key, lo_v, mask16)
            inb = T.simd.vcmp(off, maxoff_v, mask16, op="le")
            mapped = T.simd.vsel(off, sent_v, inb)
            q = T.simd.vshrs(mapped, T.uint16(8), mask16)
            u8 = T.reinterpret(mapped, "uint8x256")
            m0 = T.simd.vcmps(q, T.uint16(0), mask16, op="eq")
            T.simd.dhistv2(h[0], u8, m0, bin=0)
            T.simd.dhistv2(h[1], u8, m0, bin=1)
            m1 = T.simd.vcmps(q, T.uint16(1), mask16, op="eq")
            T.simd.dhistv2(h[2], u8, m1, bin=0)
            T.simd.dhistv2(h[3], u8, m1, bin=1)
            m2 = T.simd.vcmps(q, T.uint16(2), mask16, op="eq")
            T.simd.dhistv2(h[4], u8, m2, bin=0)
            T.simd.dhistv2(h[5], u8, m2, bin=1)
            m3 = T.simd.vcmps(q, T.uint16(3), mask16, op="eq")
            T.simd.dhistv2(h[6], u8, m3, bin=0)
            T.simd.dhistv2(h[7], u8, m3, bin=1)
        _zw_acc4_i32(hist_i, 0, h[0], h[1], mask32)
        _zw_acc4_i32(hist_i, 256, h[2], h[3], mask32)
        _zw_acc4_i32(hist_i, 512, h[4], h[5], mask32)
        _zw_acc4_i32(hist_i, 768, h[6], h[7], mask32)


@T.macro
def _p2d_hist_sb8_fast(x16, cur, hist_i, raw_lo, neg: int, count):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        h0 = T.simd.alloc_local((1,), "uint16")
        h1 = T.simd.alloc_local((1,), "uint16")
        ex = T.simd.alloc_local((1,), "uint16")
        h0[0] = T.simd.vdup(T.uint16(0), "uint16")
        h1[0] = T.simd.vdup(T.uint16(0), "uint16")
        ex[0] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(raw_lo, "uint16")
        maxoff_v = T.simd.vdup(T.uint16(254), "uint16")
        sent_v = T.simd.vdup(T.uint16(255), "uint16")
        one_u = T.simd.vdup(T.uint16(1), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(x16[cur, j * 128])
            if neg == 1:  # noqa: SIM108
                off = T.simd.vsub(lo_v, raw, mask16)
            else:
                off = T.simd.vsub(raw, lo_v, mask16)
            inb = T.simd.vcmp(off, maxoff_v, mask16, op="le")
            mapped = T.simd.vsel(off, sent_v, inb)
            u8 = T.reinterpret(mapped, "uint8x256")
            T.simd.dhistv2(h0[0], u8, mask16, bin=0)
            T.simd.dhistv2(h1[0], u8, mask16, bin=1)
            eq = T.simd.vcmps(off, T.uint16(255), mask16, op="eq")
            ex[0] = T.simd.vadd(ex[0], one_u, eq, mode="MODE_MERGING")
        _zw_acc4_i32(hist_i, 0, h0[0], h1[0], mask32)
        tot = T.simd.vcadd(ex[0], mask16)
        cur_ex = T.simd.vld(hist_i[256])
        T.simd.vsts(hist_i[256],
                    T.simd.vadd(cur_ex, T.reinterpret(tot, "int32x64"), mask32), mask32)


@T.macro
def _p2d_hist_quad_fast(x16, cur, hist_i, raw_lo, neg: int, count):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        mask32 = T.simd.pset(32)
        h = T.simd.alloc_local((8,), "uint16")
        for k in T.Unroll(8, explicit=True):
            h[k] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(raw_lo, "uint16")
        maxoff_v = T.simd.vdup(T.uint16(1023), "uint16")
        sent_v = T.simd.vdup(T.uint16(0x04FF), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(x16[cur, j * 128])
            if neg == 1:  # noqa: SIM108
                off = T.simd.vsub(lo_v, raw, mask16)
            else:
                off = T.simd.vsub(raw, lo_v, mask16)
            inb = T.simd.vcmp(off, maxoff_v, mask16, op="le")
            mapped = T.simd.vsel(off, sent_v, inb)
            q = T.simd.vshrs(mapped, T.uint16(8), mask16)
            u8 = T.reinterpret(mapped, "uint8x256")
            m0 = T.simd.vcmps(q, T.uint16(0), mask16, op="eq")
            T.simd.dhistv2(h[0], u8, m0, bin=0)
            T.simd.dhistv2(h[1], u8, m0, bin=1)
            m1 = T.simd.vcmps(q, T.uint16(1), mask16, op="eq")
            T.simd.dhistv2(h[2], u8, m1, bin=0)
            T.simd.dhistv2(h[3], u8, m1, bin=1)
            m2 = T.simd.vcmps(q, T.uint16(2), mask16, op="eq")
            T.simd.dhistv2(h[4], u8, m2, bin=0)
            T.simd.dhistv2(h[5], u8, m2, bin=1)
            m3 = T.simd.vcmps(q, T.uint16(3), mask16, op="eq")
            T.simd.dhistv2(h[6], u8, m3, bin=0)
            T.simd.dhistv2(h[7], u8, m3, bin=1)
        _zw_acc4_i32(hist_i, 0, h[0], h[1], mask32)
        _zw_acc4_i32(hist_i, 256, h[2], h[3], mask32)
        _zw_acc4_i32(hist_i, 512, h[4], h[5], mask32)
        _zw_acc4_i32(hist_i, 768, h[6], h[7], mask32)


@T.macro
def _p2d_lin_hist_chunk(x, cur, hist_i, lo_f, inv_w1, hi_f, count):
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        h0 = T.simd.alloc_local((1,), "uint16")
        h1 = T.simd.alloc_local((1,), "uint16")
        h0[0] = T.simd.vdup(T.uint16(0), "uint16")
        h1[0] = T.simd.vdup(T.uint16(0), "uint16")
        lo_v = T.simd.vdup(lo_f, "float32")
        hi_v = T.simd.vdup(hi_f, "float32")
        inv_v = T.simd.vdup(inv_w1, "float32")
        zero = T.simd.vdup(T.float32(0), "float32")
        sent_v = T.simd.vdup(T.int32(255), "int32")
        z_i = T.simd.vdup(T.int32(0), "int32")
        cap = T.simd.vdup(T.int32(254), "int32")
        for j in T.serial(count // 64):
            val = T.simd.vcvt(T.simd.vld(x[cur, j * 64], dist="UNPK_B16"), "float32", part=0)
            ge = T.simd.vcmp(val, lo_v, mask32, op="ge")
            lt = T.simd.vcmp(val, hi_v, mask32, op="lt")
            inb = T.simd.pand(ge, lt, mask32)
            diff = T.simd.vmul(T.simd.vsub(val, lo_v, mask32), inv_v, mask32)
            diff = T.simd.vsel(diff, zero, inb)
            bi = T.simd.vcvt(diff, "int32", mask32, round="ROUND_Z", sat=False)
            bi = T.simd.vmax(T.simd.vmin(bi, cap, mask32), z_i, mask32)
            mapped = T.simd.vsel(bi, sent_v, inb)
            u8 = T.reinterpret(mapped, "uint8x256")
            T.simd.dhistv2(h0[0], u8, mask32, bin=0)
            T.simd.dhistv2(h1[0], u8, mask32, bin=1)
        _zw_acc4_i32(hist_i, 0, h0[0], h1[0], mask32)


@T.macro
def _p2d_lin_compact_chunk(x, cur, w_ub, stats, cnt_i, lo2, hi2, maximum, count):
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        lo_v = T.simd.vdup(lo2, "float32")
        hi_v = T.simd.vdup(hi2, "float32")
        aacc = T.simd.alloc_local((1,), "float32")
        aacc[0] = zero
        base = T.simd.alloc_local((1,), "int32")
        base[0] = T.simd.vdup(cnt_i[0], "int32")
        cap = T.simd.vdup(T.int32(16383), "int32")
        one_i = T.simd.vdup(T.int32(1), "int32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        for j in T.serial(count // 64):
            val = T.simd.vcvt(T.simd.vld(x[cur, j * 64], dist="UNPK_B16"), "float32", part=0)
            weight = T.simd.vexpdif(val, largest, mask32)
            inwin = T.simd.pand(
                T.simd.vcmp(val, lo_v, mask32, op="ge"),
                T.simd.vcmp(val, hi_v, mask32, op="lt"),
                mask32,
            )
            above = T.simd.vcmp(val, hi_v, mask32, op="ge")
            aacc[0] = T.simd.vadd(aacc[0], T.simd.vsel(weight, zero, above), mask32)
            pref = T.simd.vusqz(inwin, "int32")
            idx = T.simd.vadd(base[0], pref, mask32)
            idx_c = T.simd.vmin(idx, cap, mask32)
            idx_u = T.reinterpret(idx_c, "uint32x64")
            T.simd.vscatter(weight, w_ub[0], idx_u, inwin)
            tot = T.simd.vadd(pref, T.simd.vsel(one_i, zero_i, inwin), mask32)
            totb = T.simd.vdupv(tot, mask32, pos="POS_HIGHEST")
            base[0] = T.simd.vadd(base[0], totb, mask32)
        T.simd.vsts(stats[0], T.simd.vcadd(aacc[0], mask32), one, extent=1)
        T.simd.vsts(cnt_i[0], base[0], one, extent=1)


@T.macro
def _p2d_lin_compact_fast(x, cur, w_ub, cnt_i, lo2, hi2, maximum, count):
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        largest = T.simd.vdup(maximum, "float32")
        lo_v = T.simd.vdup(lo2, "float32")
        hi_v = T.simd.vdup(hi2, "float32")
        base = T.simd.alloc_local((1,), "int32")
        base[0] = T.simd.vdup(cnt_i[0], "int32")
        cap = T.simd.vdup(T.int32(16383), "int32")
        one_i = T.simd.vdup(T.int32(1), "int32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        for j in T.serial(count // 64):
            val = T.simd.vcvt(T.simd.vld(x[cur, j * 64], dist="UNPK_B16"), "float32", part=0)
            weight = T.simd.vexpdif(val, largest, mask32)
            inwin = T.simd.pand(
                T.simd.vcmp(val, lo_v, mask32, op="ge"),
                T.simd.vcmp(val, hi_v, mask32, op="lt"),
                mask32,
            )
            pref = T.simd.vusqz(inwin, "int32")
            idx = T.simd.vadd(base[0], pref, mask32)
            idx_c = T.simd.vmin(idx, cap, mask32)
            T.simd.vscatter(weight, w_ub[0], T.reinterpret(idx_c, "uint32x64"), inwin)
            tot = T.simd.vadd(pref, T.simd.vsel(one_i, zero_i, inwin), mask32)
            totb = T.simd.vdupv(tot, mask32, pos="POS_HIGHEST")
            base[0] = T.simd.vadd(base[0], totb, mask32)
        T.simd.vsts(cnt_i[0], base[0], one, extent=1)


@T.macro
def _p2d_mask_top_chunk(x, cur, count, maximum):
    with T.SimdVF():
        mask = T.simd.pset(32)
        halfmask = T.simd.pset(16)
        ninf = T.simd.vdup(-T.infinity("float32"), "float32")
        largest = T.simd.vdup(maximum, "float32")
        for j in T.serial(count // 64):
            raw = T.simd.vld(x[cur, j * 64], dist="UNPK_B16")
            value = T.simd.vcvt(raw, "float32", part=0)
            diff = T.simd.vsub(value, largest, mask)
            keep = T.simd.vcmp(
                diff,
                T.simd.vdup(T.float32(-87.33654022216797), "float32"),
                mask,
                op="ge",
            )
            result = T.simd.vsel(value, ninf, keep)
            T.simd.vsts(
                x[cur, j * 64],
                T.simd.vcvt(result, "bfloat16", part=0, sat=False),
                halfmask,
                dist="PK_B32",
            )


@T.macro
def _p2d_mask_key_chunk(x16, cur, count, bkey):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        bk_v = T.simd.vdup(bkey, "uint16")
        ninf_v = T.simd.vdup(T.uint16(0xFF80), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(x16[cur, j * 128])
            key = _zw_key_of(raw, mask16, sign_v, ffff_v)
            keep = T.simd.vcmp(key, bk_v, mask16, op="ge")
            out = T.simd.vsel(raw, ninf_v, keep)
            T.simd.vsts(x16[cur, j * 128], out, mask16)


@T.macro
def _p2d_mask_general_chunk(x, cur, count, maximum, pval, nan_seen):
    with T.SimdVF():
        mask = T.simd.pset(32)
        halfmask = T.simd.pset(16)
        ninf = T.simd.vdup(-T.infinity("float32"), "float32")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        pvalue = T.simd.vdup(pval, "float32")
        is_one = T.simd.vcmps(pvalue, T.float32(1), mask, op="eq")
        is_gt_one = T.simd.vcmps(pvalue, T.float32(1), mask, op="gt")
        is_zero = T.simd.vcmps(pvalue, T.float32(0), mask, op="le")
        nan_any = T.simd.vcmp(
            T.simd.vdup(nan_seen, "float32"), zero, mask, op="gt"
        )
        nonfinite = T.simd.por(
            T.simd.vcmp(largest, T.simd.vdup(T.infinity("float32"), "float32"), mask, op="eq"),
            T.simd.vcmp(largest, T.simd.vdup(-T.infinity("float32"), "float32"), mask, op="eq"),
            mask,
        )
        is_pnan = T.simd.vcmp(pvalue, pvalue, mask, op="ne")
        always = T.simd.por(T.simd.por(nan_any, nonfinite, mask), is_pnan, mask)
        threshold = T.simd.vexpdif(T.simd.vdup(T.float32(0), "float32"), largest, mask)
        for j in T.serial(count // 64):
            raw = T.simd.vld(x[cur, j * 64], dist="UNPK_B16")
            value = T.simd.vcvt(raw, "float32", part=0)
            weight = T.simd.vexpdif(value, largest, mask)
            normal = T.simd.vcmp(weight, threshold, mask, op="ge")
            top = T.simd.vcmp(weight, zero, mask, op="gt")
            p_ok = T.simd.por(
                T.simd.pand(normal, T.simd.pnot(is_one, mask), mask),
                T.simd.pand(top, is_one, mask),
                mask,
            )
            p_ok = T.simd.por(p_ok, is_gt_one, mask)
            p_ok = T.simd.pand(p_ok, T.simd.pnot(is_zero, mask), mask)
            p_ok = T.simd.por(p_ok, always, mask)
            result = T.simd.vsel(value, ninf, p_ok)
            T.simd.vsts(
                x[cur, j * 64],
                T.simd.vcvt(result, "bfloat16", part=0, sat=False),
                halfmask,
                dist="PK_B32",
            )


@T.macro
def _p2d_mass_ge_chunk(x, cur, st, count, maximum, pivot):
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        signc = T.simd.vdup(T.uint32(0x8000), "uint32")
        flip_hi = T.simd.vdup(T.uint32(0xFFFF), "uint32")
        piv_v = T.simd.vdup(T.cast(pivot, "uint32"), "uint32")
        acc = T.simd.alloc_local(1, "float32")
        acc[0] = zero
        for j in T.serial(count // 64):
            val = T.simd.vcvt(T.simd.vld(x[cur, j * 64], dist="UNPK_B16"), "float32", part=0)
            bits = T.simd.vshrs(T.reinterpret(val, "uint32x64"), T.uint32(16), mask)
            isneg = T.simd.vcmps(bits, T.uint32(0x8000), mask, op="ge")
            key = T.simd.vxor(bits, T.simd.vsel(flip_hi, signc, isneg), mask)
            ge = T.simd.vcmp(key, piv_v, mask, op="ge")
            w = T.simd.vexpdif(val, largest, mask)
            acc[0] = T.simd.vadd(acc[0], T.simd.vsel(w, zero, ge), mask)
        T.simd.vsts(st[0], T.simd.vcadd(acc[0], mask), one, extent=1)


@T.macro
def _p2d_boundary_vec(hist_i, kw, tmp_i, out_u, nkeys: int, kw_off, base_key,
                      above_mass, target, valid_limit):
    nblocks = nkeys // 64
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        for blk in T.serial(nblocks):
            cnt = T.simd.vld(hist_i[blk * 64])
            cf = T.simd.vcvt(cnt, "float32", mask32)
            w = T.simd.vld(kw[kw_off + blk * 64])
            T.simd.vsts(kw[blk * 64], T.simd.vmul(cf, w, mask32), mask32)
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        for blk in T.serial(nblocks):
            w = T.simd.vld(kw[blk * 64])
            s = T.simd.vcadd(w, mask32)
            T.simd.vsts(kw[1024 + blk * 8], s, one, extent=1)
    T.ascend_set_flag("V_S", 0)
    T.ascend_wait_flag("V_S", 0)
    carry = T.alloc_var("float32", init=above_mass)
    sel = T.alloc_var("int32", init=0)
    found = T.alloc_var("int32", init=0)
    for it in T.serial(nblocks):
        if found == 0:
            blk = nblocks - 1 - it
            bs = kw[1024 + blk * 8]
            if carry + bs >= target:
                sel = blk
                found = 1
            else:
                carry = carry + bs
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        lanes = T.simd.vci(T.int32(0), "int32")
        last = T.simd.vdup(T.uint32(63), "uint32")
        zero = T.simd.vdup(T.float32(0), "float32")
        w = T.simd.vld(kw[sel * 64])
        prefix = T.simd.alloc_local((1,), "float32")
        prefix[0] = w
        for k in T.Unroll(6, explicit=True):
            idx = T.simd.vmaxs(T.simd.vadds(lanes, T.int32(-(1 << k)), mask32), T.int32(0), mask32)
            shifted = T.simd.vselr(prefix[0], idx)
            active = T.simd.vcmps(lanes, T.int32(1 << k), mask32, op="ge")
            prefix[0] = T.simd.vadd(prefix[0], T.simd.vsel(shifted, zero, active), mask32)
        total = T.simd.vselr(prefix[0], last)
        sin = T.simd.vadd(T.simd.vsub(total, prefix[0], mask32), w, mask32)
        sglob = T.simd.vadds(sin, carry, mask32)
        cond = T.simd.vcmp(sglob, T.simd.vdup(target, "float32"), mask32, op="ge")
        one_i = T.simd.vdup(T.int32(1), "int32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        cntv = T.simd.vcadd(T.simd.vsel(one_i, zero_i, cond), mask32)
        T.simd.vsts(tmp_i[0], cntv, one, extent=1)
    T.ascend_set_flag("V_S", 0)
    T.ascend_wait_flag("V_S", 0)
    if found != 0:
        off = T.alloc_var("int32", init=0)
        off = sel * 64 + tmp_i[0] - 1
        if off >= 0 and off < valid_limit:
            out_u[0] = T.cast(base_key, "uint32") + T.cast(off, "uint32")
            out_u[1] = T.uint32(1)
        else:
            out_u[0] = T.uint32(0)
            out_u[1] = T.uint32(0)
    else:
        out_u[0] = T.uint32(0)
        out_u[1] = T.uint32(0)


@T.macro
def _p2d_vec_bracket(hist_i, kw, base_above, target, out_i, need_cnt: bool):
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        lanes = T.simd.vci(T.int32(0), "int32")
        zero_f = T.simd.vdup(T.float32(0), "float32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        for blk in T.serial(4):
            b = T.simd.vadds(lanes, T.int32(blk * 64), mask32)
            valid = T.simd.vcmps(b, T.int32(255), mask32, op="lt")
            cnt_i = T.simd.vld(hist_i[blk * 64])
            cnt_f = T.simd.vcvt(cnt_i, "float32", mask32)
            cnt_f = T.simd.vsel(cnt_f, zero_f, valid)
            wlo = T.simd.vld(kw[blk * 64])
            nxt_off = (blk + 1) * 64 - (blk // 3) * 256
            wnext = T.simd.vld(kw[nxt_off])
            idx1 = T.simd.vmins(T.simd.vadds(lanes, T.int32(1), mask32), T.int32(63), mask32)
            w_hi0 = T.simd.vselr(wlo, idx1)
            w_first = T.simd.vselr(wnext, zero_i)
            last_lane = T.simd.vcmps(lanes, T.int32(63), mask32, op="eq")
            whi = T.simd.vsel(w_first, w_hi0, last_lane)
            hi_m = T.simd.vmul(cnt_f, whi, mask32)
            lo_m = T.simd.vmul(cnt_f, wlo, mask32)
            T.simd.vsts(kw[1024 + blk * 64], hi_m, mask32)
            T.simd.vsts(kw[1280 + blk * 64], lo_m, mask32)
            T.simd.vsts(kw[1536 + blk * 16], T.simd.vcadd(hi_m, mask32), one, extent=1)
            T.simd.vsts(kw[1536 + blk * 16 + 8], T.simd.vcadd(lo_m, mask32), one, extent=1)
    T.ascend_set_flag("V_S", 0)
    T.ascend_wait_flag("V_S", 0)
    sel_hi = T.alloc_var("int32", init=-1)
    carry_hi = T.alloc_var("float32", init=base_above)
    for it in T.serial(4):
        k = 3 - it
        bs = kw[1536 + k * 16]
        if sel_hi < 0 and carry_hi + bs >= target:
            sel_hi = k
        if sel_hi < 0:
            carry_hi = carry_hi + bs
    sel_lo = T.alloc_var("int32", init=-1)
    carry_lo = T.alloc_var("float32", init=base_above)
    tot_lo = (
        kw[1536 + 0 * 16 + 8] + kw[1536 + 1 * 16 + 8]
        + kw[1536 + 2 * 16 + 8] + kw[1536 + 3 * 16 + 8]
    )
    running = T.alloc_var("float32", init=base_above + tot_lo)
    for k in T.serial(4):
        running = running - kw[1536 + k * 16 + 8]
        if sel_lo < 0 and running <= target:
            sel_lo = k
            carry_lo = running
    sh = T.if_then_else(sel_hi >= 0, sel_hi, 0)
    sl = T.if_then_else(sel_lo >= 0, sel_lo, 0)
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        lanes = T.simd.vci(T.int32(0), "int32")
        zero = T.simd.vdup(T.float32(0), "float32")
        one_i = T.simd.vdup(T.int32(1), "int32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        hiv = T.simd.alloc_local((1,), "float32")
        hiv[0] = T.simd.vld(kw[1024 + sh * 64])
        for k in T.Unroll(6, explicit=True):
            idx = T.simd.vmins(T.simd.vadds(lanes, T.int32(1 << k), mask32), T.int32(63), mask32)
            shifted = T.simd.vselr(hiv[0], idx)
            active = T.simd.vcmps(lanes, T.int32(64 - (1 << k)), mask32, op="lt")
            hiv[0] = T.simd.vadd(hiv[0], T.simd.vsel(shifted, zero, active), mask32)
        hsum = T.simd.vadds(hiv[0], carry_hi, mask32)
        cond_hi = T.simd.vcmp(hsum, T.simd.vdup(target, "float32"), mask32, op="ge")
        cnt_hi = T.simd.vcadd(T.simd.vsel(one_i, zero_i, cond_hi), mask32)
        T.simd.vsts(out_i[8], cnt_hi, one, extent=1)
        lom = T.simd.alloc_local((1,), "float32")
        lov = T.simd.alloc_local((1,), "float32")
        lom[0] = T.simd.vld(kw[1280 + sl * 64])
        lov[0] = lom[0]
        for k in T.Unroll(6, explicit=True):
            idx = T.simd.vmins(T.simd.vadds(lanes, T.int32(1 << k), mask32), T.int32(63), mask32)
            shifted = T.simd.vselr(lov[0], idx)
            active = T.simd.vcmps(lanes, T.int32(64 - (1 << k)), mask32, op="lt")
            lov[0] = T.simd.vadd(lov[0], T.simd.vsel(shifted, zero, active), mask32)
        excl = T.simd.vsub(lov[0], lom[0], mask32)
        lsum = T.simd.vadds(excl, carry_lo, mask32)
        cond_lo = T.simd.vcmp(lsum, T.simd.vdup(target, "float32"), mask32, op="le")
        cnt_lo = T.simd.vcadd(T.simd.vsel(one_i, zero_i, cond_lo), mask32)
        T.simd.vsts(out_i[0], cnt_lo, one, extent=1)
    T.ascend_set_flag("V_S", 0)
    T.ascend_wait_flag("V_S", 0)
    cnt_hi_s = out_i[8]
    cnt_lo_s = out_i[0]
    b0v = T.alloc_var("int32", init=-1)
    b1v = T.alloc_var("int32", init=-1)
    if sel_hi >= 0 and cnt_hi_s > 0:
        b1v = sel_hi * 64 + cnt_hi_s - 1
    if sel_lo >= 0 and cnt_lo_s > 0:
        b0v = sel_lo * 64 + (64 - cnt_lo_s)
    seen = T.alloc_var("int32", init=0)
    if b0v >= 0 and b1v >= 0 and b1v >= b0v:
        seen = 1
    cnt_win = T.alloc_var("int32", init=0)
    if need_cnt and seen != 0:
        with T.SimdVF():
            mask32 = T.simd.pset(32)
            one = T.simd.pset(32, "PAT_VL1")
            lanes = T.simd.vci(T.int32(0), "int32")
            zero_i = T.simd.vdup(T.int32(0), "int32")
            b0_v = T.simd.vdup(b0v, "int32")
            b1_v = T.simd.vdup(b1v, "int32")
            acc = T.simd.alloc_local((1,), "int32")
            acc[0] = zero_i
            for blk in T.serial(4):
                b = T.simd.vadds(lanes, T.int32(blk * 64), mask32)
                cond = T.simd.pand(
                    T.simd.vcmp(b, b0_v, mask32, op="ge"),
                    T.simd.vcmp(b, b1_v, mask32, op="le"),
                    mask32,
                )
                cnt_i = T.simd.vld(hist_i[blk * 64])
                acc[0] = T.simd.vadd(acc[0], T.simd.vsel(cnt_i, zero_i, cond), mask32)
            T.simd.vsts(out_i[8], T.simd.vcadd(acc[0], mask32), one, extent=1)
        T.ascend_set_flag("V_S", 0)
        T.ascend_wait_flag("V_S", 0)
        cnt_win = out_i[8]
    out_i[0] = b0v
    out_i[1] = b1v
    out_i[2] = seen
    out_i[3] = cnt_win


@T.macro
def _p2d_lin_bounds(hist_i, kw, lo_f, hi_f, maximum, base_above, target, out_i, out_f):
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        w1_f = (hi_f - lo_f) / T.float32(255.0)
        lanes = T.simd.vci(T.int32(0), "int32")
        maxv = T.simd.vdup(maximum, "float32")
        lo_v = T.simd.vdup(lo_f, "float32")
        w1_v = T.simd.vdup(w1_f, "float32")
        for blk in T.serial(4):
            idx = T.simd.vadds(lanes, T.int32(blk * 64), mask32)
            idx_f = T.simd.vcvt(idx, "float32", mask32)
            edge = T.simd.vadd(lo_v, T.simd.vmul(idx_f, w1_v, mask32), mask32)
            wv = T.simd.vexpdif(edge, maxv, mask32)
            T.simd.vsts(kw[blk * 64], wv, mask32)
    w1 = (hi_f - lo_f) / T.float32(255.0)
    _p2d_vec_bracket(hist_i, kw, base_above, target, out_i, True)
    if out_i[2] != 0:
        b0e = out_i[0]
        b1e = out_i[1]
        cnt_win = out_i[3]
        out_f[0] = lo_f + T.cast(b0e, "float32") * w1
        out_f[1] = lo_f + T.cast(b1e + 1, "float32") * w1
        if cnt_win <= T.int32(16384):
            out_i[0] = 1
            out_i[1] = cnt_win
        else:
            out_i[0] = 0
    else:
        out_i[0] = 0


@T.macro
def _p2d_w4_ub_scan(w_ub, stats, cnt_tot, above_mass, target, maximum, klo, khi,
                    maxbits: int, shift: int, out_u):
    span = T.cast(khi, "int32") - T.cast(klo, "int32")
    n = T.alloc_var("int32", init=0)
    n = span + T.int32(1)
    rounds = T.alloc_var("int32", init=0)
    for _k in T.serial(maxbits):
        if n > T.int32(1):
            rounds = rounds + 1
            n = (n + T.int32(3)) // 4
    full = cnt_tot // 64
    rem = cnt_tot - full * 64
    lo_off = T.alloc_var("int32", init=0)
    hi_off = T.alloc_var("int32", init=0)
    hi_off = span
    for _r in T.serial(rounds):
        width = hi_off - lo_off + 1
        if width > T.int32(1):
            p1 = T.alloc_var("int32", init=0)
            p2 = T.alloc_var("int32", init=0)
            p3 = T.alloc_var("int32", init=0)
            if width >= T.int32(4):
                p1 = lo_off + width // 4
                p2 = lo_off + width // 2
                p3 = lo_off + (3 * width) // 4
            else:
                if width == T.int32(3):
                    p1 = lo_off
                    p2 = lo_off + 1
                    p3 = hi_off
                else:
                    p1 = lo_off
                    p2 = hi_off
                    p3 = hi_off
            k1 = T.cast(klo, "int32") + p1
            k2 = T.cast(klo, "int32") + p2
            k3 = T.cast(klo, "int32") + p3
            with T.SimdVF():
                mask32 = T.simd.pset(32)
                one = T.simd.pset(32, "PAT_VL1")
                zero = T.simd.vdup(T.float32(0), "float32")
                largest = T.simd.vdup(maximum, "float32")
                th1 = T.simd.vexpdif(
                    _zw_vfk_vec(T.simd.vdup(T.cast(k1, "uint32"), "uint32"), mask32, shift),
                    largest, mask32,
                )
                th2 = T.simd.vexpdif(
                    _zw_vfk_vec(T.simd.vdup(T.cast(k2, "uint32"), "uint32"), mask32, shift),
                    largest, mask32,
                )
                th3 = T.simd.vexpdif(
                    _zw_vfk_vec(T.simd.vdup(T.cast(k3, "uint32"), "uint32"), mask32, shift),
                    largest, mask32,
                )
                acc = T.simd.alloc_local((3,), "float32")
                for jj in T.Unroll(3, explicit=True):
                    acc[jj] = zero
                for j in T.serial(full):
                    w = T.simd.vld(w_ub[j * 64])
                    acc[0] = T.simd.vadd(acc[0], T.simd.vsel(w, zero, T.simd.vcmp(w, th1, mask32, op="ge")), mask32)
                    acc[1] = T.simd.vadd(acc[1], T.simd.vsel(w, zero, T.simd.vcmp(w, th2, mask32, op="ge")), mask32)
                    acc[2] = T.simd.vadd(acc[2], T.simd.vsel(w, zero, T.simd.vcmp(w, th3, mask32, op="ge")), mask32)
                if rem > 0:
                    valid = T.simd.update_mask(rem, 32)
                    w = T.simd.vld(w_ub[full * 64])
                    acc[0] = T.simd.vadd(acc[0], T.simd.vsel(w, zero, T.simd.pand(valid, T.simd.vcmp(w, th1, mask32, op="ge"), mask32)), mask32)
                    acc[1] = T.simd.vadd(acc[1], T.simd.vsel(w, zero, T.simd.pand(valid, T.simd.vcmp(w, th2, mask32, op="ge"), mask32)), mask32)
                    acc[2] = T.simd.vadd(acc[2], T.simd.vsel(w, zero, T.simd.pand(valid, T.simd.vcmp(w, th3, mask32, op="ge"), mask32)), mask32)
                T.simd.vsts(stats[0], T.simd.vcadd(acc[0], mask32), one, extent=1)
                T.simd.vsts(stats[8], T.simd.vcadd(acc[1], mask32), one, extent=1)
                T.simd.vsts(stats[16], T.simd.vcadd(acc[2], mask32), one, extent=1)
            T.ascend_set_flag("V_S", 0)
            T.ascend_wait_flag("V_S", 0)
            f1 = above_mass + stats[0]
            f2 = above_mass + stats[8]
            f3 = above_mass + stats[16]
            if f3 >= target:
                lo_off = p3
            else:
                if f2 >= target:
                    lo_off = p2
                    hi_off = p3 - 1
                else:
                    if f1 >= target:
                        lo_off = p1
                        hi_off = p2 - 1
                    else:
                        hi_off = p1 - 1
    out_u[0] = T.cast(T.cast(klo, "int32") + lo_off, "uint32")
    out_u[1] = T.uint32(1)


@T.macro
def _p2d_classify(srow, zrow, pval, ci, cf, S: int):
    rmax = T.alloc_var("float32", init=-T.infinity("float32"))
    nanc = T.alloc_var("float32", init=0)
    for k in T.serial(S):
        rmax = T.max(rmax, srow[k, 0])
        nanc = nanc + srow[k, 1]
    z = T.alloc_var("float32", init=0)
    m1 = T.alloc_var("float32", init=0)
    m2 = T.alloc_var("float32", init=0)
    m3 = T.alloc_var("float32", init=0)
    for k in T.serial(S):
        z = z + zrow[k, 0]
        m1 = m1 + zrow[k, 1]
        m2 = m2 + zrow[k, 2]
        m3 = m3 + zrow[k, 3]
    target = T.max(z * pval, T.float32(2.0**-126))
    km = T.alloc_var("uint32", init=0)
    km = _p2d_maxkey(rmax)
    valid = T.alloc_var("int32", init=0)
    if pval > T.float32(0):  # noqa: SIM102
        if pval < T.float32(1):  # noqa: SIM102
            if nanc == T.float32(0):  # noqa: SIM102
                if rmax != T.infinity("float32"):  # noqa: SIM102
                    if rmax != -T.infinity("float32"):
                        valid = 1
    cls = T.alloc_var("int32", init=5)
    nuc = T.alloc_var("uint32", init=0)
    base = T.alloc_var("float32", init=0)
    lo_out = T.alloc_var("float32", init=0)
    hi_out = T.alloc_var("float32", init=0)
    if valid != 0:
        if pval <= T.float32(0.82):
            a3 = T.alloc_var("uint32", init=0)
            a2 = T.alloc_var("uint32", init=0)
            a1 = T.alloc_var("uint32", init=0)
            a3 = _p2d_sub_sat(km, 255)
            a2 = _p2d_sub_sat(km, 511)
            a1 = _p2d_sub_sat(km, 1535)
            if m3 >= target:
                cls = 1
                nuc = a3
                base = T.float32(0)
            else:
                if m2 >= target:
                    cls = 1
                    nuc = a2
                    base = m3
                else:
                    if m1 >= target:
                        cls = 2
                        nuc = a1
                        base = m2
                    else:
                        cls = 4
        else:
            a3 = T.alloc_var("uint32", init=0)
            a3 = _p2d_sub_sat(km, 1023)
            if m3 >= target:
                cls = 2
                nuc = a3
                base = T.float32(0)
            else:
                if m2 >= target:
                    if T.uint32(0x4380) < a3:
                        cls = 3
                        base = m3
                        lk = T.alloc_var("uint32", init=0)
                        hk = T.alloc_var("uint32", init=0)
                        lk = T.uint32(0x4380)
                        hk = a3
                        fl = T.alloc_var("uint32", init=0)
                        fr = T.alloc_var("uint32", init=0)
                        hl = T.alloc_var("uint32", init=0)
                        hr = T.alloc_var("uint32", init=0)
                        fl = lk << T.uint32(16)
                        if (fl >> T.uint32(31)) == T.uint32(0):
                            fr = ~(fl | T.uint32(0xFFFF))
                        else:
                            fr = fl ^ T.uint32(0x80000000)
                        lo_out = T.reinterpret(fr, "float32")
                        hl = hk << T.uint32(16)
                        if (hl >> T.uint32(31)) == T.uint32(0):
                            hr = ~(hl | T.uint32(0xFFFF))
                        else:
                            hr = hl ^ T.uint32(0x80000000)
                        hi_out = T.reinterpret(hr, "float32")
                    else:
                        cls = 4
                else:
                    if m1 >= target:
                        cls = 2
                        nuc = T.uint32(0x3F80)
                        base = m2
                    else:
                        cls = 4
    ci[0] = cls
    ci[1] = T.cast(nuc, "int32")
    ci[2] = T.cast(km, "int32")
    cf[0] = base
    cf[1] = lo_out
    cf[2] = hi_out
    cf[3] = rmax
    cf[4] = target
    cf[5] = nanc
    cf[6] = z


@T.macro
def _p2d_mask_write_slice(X, Y, x, x16, row, seg_start, seg_len, nchunks, kind: int,
                          bkey, maximum, pval, nan_seen, tile_span: int):
    c0 = T.min(tile_span, seg_len)
    T.copy(X[row, seg_start : seg_start + c0], x[0, :c0], l2_cache_ctrl="NORMAL_FV")
    T.ascend_set_flag("MTE2_V", 0)
    for c in T.serial(nchunks):
        cur = c % 2
        oc = (c + 1) % 2
        cnt = T.min(tile_span, seg_len - c * tile_span)
        if c + 1 < nchunks:
            if c > 0:
                T.ascend_wait_flag("MTE3_S", oc)
            ncnt = T.min(tile_span, seg_len - (c + 1) * tile_span)
            noff = seg_start + (c + 1) * tile_span
            T.copy(X[row, noff : noff + ncnt], x[oc, :ncnt], l2_cache_ctrl="NORMAL_FV")
            T.ascend_set_flag("MTE2_V", oc)
        T.ascend_wait_flag("MTE2_V", cur)
        if kind == 0:
            _p2d_mask_key_chunk(x16, cur, cnt, bkey)
        else:
            _p2d_mask_general_chunk(x, cur, cnt, maximum, pval, nan_seen)
        T.ascend_set_flag("V_MTE3", cur)
        T.ascend_wait_flag("V_MTE3", cur)
        off = seg_start + c * tile_span
        T.copy(x[cur, :cnt], Y[row, off : off + cnt])
        T.ascend_set_flag("MTE3_S", cur)
    T.ascend_wait_flag("MTE3_S", 0)
    if nchunks > 1:
        T.ascend_wait_flag("MTE3_S", 1)


@T.macro
def _p2d_mask_special_slice(X, Y, x, x16, row, seg_start, seg_len, nchunks,
                            maximum, pval, nan_seen, tile_span: int):
    spk = T.alloc_var("int32", init=1)
    if pval == T.float32(1):
        spk = 3
    if pval > T.float32(1):
        spk = 2
    if pval != pval:
        spk = 2
    if nan_seen != T.float32(0):
        spk = 2
    if maximum == T.infinity("float32"):
        spk = 2
    if maximum == -T.infinity("float32"):
        spk = 2
    c0 = T.min(tile_span, seg_len)
    T.copy(X[row, seg_start : seg_start + c0], x[0, :c0], l2_cache_ctrl="NORMAL_FV")
    T.ascend_set_flag("MTE2_V", 0)
    for c in T.serial(nchunks):
        cur = c % 2
        oc = (c + 1) % 2
        cnt = T.min(tile_span, seg_len - c * tile_span)
        if c + 1 < nchunks:
            if c > 0:
                T.ascend_wait_flag("MTE3_S", oc)
            ncnt = T.min(tile_span, seg_len - (c + 1) * tile_span)
            noff = seg_start + (c + 1) * tile_span
            T.copy(X[row, noff : noff + ncnt], x[oc, :ncnt], l2_cache_ctrl="NORMAL_FV")
            T.ascend_set_flag("MTE2_V", oc)
        T.ascend_wait_flag("MTE2_V", cur)
        if spk == 3:
            _p2d_mask_top_chunk(x, cur, cnt, maximum)
        else:
            if spk == 1:
                _p2d_mask_general_chunk(x, cur, cnt, maximum, pval, nan_seen)
        T.ascend_set_flag("V_MTE3", cur)
        T.ascend_wait_flag("V_MTE3", cur)
        off = seg_start + c * tile_span
        T.copy(x[cur, :cnt], Y[row, off : off + cnt])
        T.ascend_set_flag("MTE3_S", cur)
    T.ascend_wait_flag("MTE3_S", 0)
    if nchunks > 1:
        T.ascend_wait_flag("MTE3_S", 1)


@T.macro
def _p2d_sync_touch(out_u):
    with T.SimdVF():
        one = T.simd.pset(32, "PAT_VL1")
        zero = T.simd.vdup(T.uint32(0), "uint32")
        T.simd.vsts(out_u[0], zero, one, extent=1)


# ===========================================================================
# v12 P2: UB-resident single-read b100-fp16 helpers (auto-schedule, 1D UB)
# ===========================================================================


@T.macro
def _ub_boundary_vec(hist_i, kw, tmp_i, out_u, nkeys: int, kw_off, base_key,
                     above_mass, target, valid_limit):
    nblocks = nkeys // 64
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        for blk in T.serial(nblocks):
            cnt = T.simd.vld(hist_i[blk * 64])
            cf = T.simd.vcvt(cnt, "float32", mask32)
            w = T.simd.vld(kw[kw_off + blk * 64])
            T.simd.vsts(kw[blk * 64], T.simd.vmul(cf, w, mask32), mask32)
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        for blk in T.serial(nblocks):
            w = T.simd.vld(kw[blk * 64])
            s = T.simd.vcadd(w, mask32)
            T.simd.vsts(kw[1024 + blk * 8], s, one, extent=1)
    carry = T.alloc_var("float32", init=above_mass)
    sel = T.alloc_var("int32", init=0)
    found = T.alloc_var("int32", init=0)
    for it in T.serial(nblocks):
        if found == 0:
            blk = nblocks - 1 - it
            bs = kw[1024 + blk * 8]
            if carry + bs >= target:
                sel = blk
                found = 1
            else:
                carry = carry + bs
    with T.SimdVF():
        mask32 = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        lanes = T.simd.vci(T.int32(0), "int32")
        last = T.simd.vdup(T.uint32(63), "uint32")
        zero = T.simd.vdup(T.float32(0), "float32")
        w = T.simd.vld(kw[sel * 64])
        prefix = T.simd.alloc_local((1,), "float32")
        prefix[0] = w
        for k in T.Unroll(6, explicit=True):
            idx = T.simd.vmaxs(T.simd.vadds(lanes, T.int32(-(1 << k)), mask32), T.int32(0), mask32)
            shifted = T.simd.vselr(prefix[0], idx)
            active = T.simd.vcmps(lanes, T.int32(1 << k), mask32, op="ge")
            prefix[0] = T.simd.vadd(prefix[0], T.simd.vsel(shifted, zero, active), mask32)
        total = T.simd.vselr(prefix[0], last)
        sin = T.simd.vadd(T.simd.vsub(total, prefix[0], mask32), w, mask32)
        sglob = T.simd.vadds(sin, carry, mask32)
        cond = T.simd.vcmp(sglob, T.simd.vdup(target, "float32"), mask32, op="ge")
        one_i = T.simd.vdup(T.int32(1), "int32")
        zero_i = T.simd.vdup(T.int32(0), "int32")
        cntv = T.simd.vcadd(T.simd.vsel(one_i, zero_i, cond), mask32)
        T.simd.vsts(tmp_i[0], cntv, one, extent=1)
    if found != 0:
        off = T.alloc_var("int32", init=0)
        off = sel * 64 + tmp_i[0] - 1
        if off >= 0 and off < valid_limit:
            out_u[0] = T.cast(base_key, "uint32") + T.cast(off, "uint32")
            out_u[1] = T.uint32(1)
        else:
            out_u[0] = T.uint32(0)
            out_u[1] = T.uint32(0)
    else:
        out_u[0] = T.uint32(0)
        out_u[1] = T.uint32(0)


@T.macro
def _ub_mask_key16(x16, count, bkey, neginf_bits: int):
    with T.SimdVF():
        mask16 = T.simd.pset(16)
        sign_v = T.simd.vdup(T.uint16(0x8000), "uint16")
        ffff_v = T.simd.vdup(T.uint16(0xFFFF), "uint16")
        bk_v = T.simd.vdup(bkey, "uint16")
        ninf_v = T.simd.vdup(T.uint16(neginf_bits), "uint16")
        for j in T.serial(count // 128):
            raw = T.simd.vld(x16[j * 128])
            key = _zw_key_of(raw, mask16, sign_v, ffff_v)
            keep = T.simd.vcmp(key, bk_v, mask16, op="ge")
            out = T.simd.vsel(raw, ninf_v, keep)
            T.simd.vsts(x16[j * 128], out, mask16)


@T.macro
def _ub_mask_top(x, count, maximum, dtype: str):
    with T.SimdVF():
        mask = T.simd.pset(32)
        halfmask = T.simd.pset(16)
        ninf = T.simd.vdup(-T.infinity("float32"), "float32")
        largest = T.simd.vdup(maximum, "float32")
        for j in T.serial(count // 64):
            val = load_f32(x, j * 64, dtype)
            diff = T.simd.vsub(val, largest, mask)
            keep = T.simd.vcmp(
                diff,
                T.simd.vdup(T.float32(-87.33654022216797), "float32"),
                mask,
                op="ge",
            )
            result = T.simd.vsel(val, ninf, keep)
            T.simd.vsts(x[j * 64], T.simd.vcvt(result, dtype, part=0, sat=False),
                        halfmask, dist="PK_B32")


@T.macro
def _ub_mask_general(x, count, maximum, pval, nan_seen, dtype: str):
    with T.SimdVF():
        mask = T.simd.pset(32)
        halfmask = T.simd.pset(16)
        ninf = T.simd.vdup(-T.infinity("float32"), "float32")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        pvalue = T.simd.vdup(pval, "float32")
        is_one = T.simd.vcmps(pvalue, T.float32(1), mask, op="eq")
        is_gt_one = T.simd.vcmps(pvalue, T.float32(1), mask, op="gt")
        is_zero = T.simd.vcmps(pvalue, T.float32(0), mask, op="le")
        nan_any = T.simd.vcmp(T.simd.vdup(nan_seen, "float32"), zero, mask, op="gt")
        nonfinite = T.simd.por(
            T.simd.vcmp(largest, T.simd.vdup(T.infinity("float32"), "float32"), mask, op="eq"),
            T.simd.vcmp(largest, T.simd.vdup(-T.infinity("float32"), "float32"), mask, op="eq"),
            mask,
        )
        is_pnan = T.simd.vcmp(pvalue, pvalue, mask, op="ne")
        always = T.simd.por(T.simd.por(nan_any, nonfinite, mask), is_pnan, mask)
        threshold = T.simd.vexpdif(T.simd.vdup(T.float32(0), "float32"), largest, mask)
        for j in T.serial(count // 64):
            value = load_f32(x, j * 64, dtype)
            weight = T.simd.vexpdif(value, largest, mask)
            normal = T.simd.vcmp(weight, threshold, mask, op="ge")
            top = T.simd.vcmp(weight, zero, mask, op="gt")
            p_ok = T.simd.por(
                T.simd.pand(normal, T.simd.pnot(is_one, mask), mask),
                T.simd.pand(top, is_one, mask),
                mask,
            )
            p_ok = T.simd.por(p_ok, is_gt_one, mask)
            p_ok = T.simd.pand(p_ok, T.simd.pnot(is_zero, mask), mask)
            p_ok = T.simd.por(p_ok, always, mask)
            result = T.simd.vsel(value, ninf, p_ok)
            T.simd.vsts(x[j * 64], T.simd.vcvt(result, dtype, part=0, sat=False),
                        halfmask, dist="PK_B32")


@T.macro
def _ub_mass_ge_val(x, st, count, maximum, piv_val, dtype: str):
    with T.SimdVF():
        mask = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        zero = T.simd.vdup(T.float32(0), "float32")
        largest = T.simd.vdup(maximum, "float32")
        piv = T.simd.vdup(piv_val, "float32")
        acc = T.simd.alloc_local((1,), "float32")
        acc[0] = zero
        for j in T.serial(count // 64):
            val = load_f32(x, j * 64, dtype)
            w = T.simd.vexpdif(val, largest, mask)
            keep = T.simd.vcmp(val, piv, mask, op="ge")
            acc[0] = T.simd.vadd(acc[0], T.simd.vsel(w, zero, keep), mask)
        T.simd.vsts(st[0], T.simd.vcadd(acc[0], mask), one, extent=1)
