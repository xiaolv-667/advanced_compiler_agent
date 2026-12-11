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
        weight = T.simd.vexpdif(value, largest, mask)
        if not use_k and mode == 0:
            # Ordinary nucleus row: one compare, no predicate combination.
            keep = T.simd.vcmp(weight, threshold, mask, op="ge")
        elif not use_k and mode == 1:
            # p == 1: keep exactly the tokens whose float32 exponential survives.
            keep = T.simd.vcmp(weight, T.simd.vdup(T.float32(0), "float32"), mask, op="gt")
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
