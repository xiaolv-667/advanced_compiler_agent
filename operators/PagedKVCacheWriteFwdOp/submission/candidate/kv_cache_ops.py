"""Paged KV cache scatter write and request-range gather."""
import torch
import triton
import triton.language as tl


@triton.jit
def _write_copy(Page, Src, Slots, RW, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < RW
    slot = tl.load(Slots + n)
    ok = (slot >= 0) & m
    raw = tl.load(Src + n * RW + j, m, 0)
    tl.store(Page + slot * RW + j, raw, ok)


@triton.jit
def _write_fp8(Page, Src, Slots, Scale, RW, BLOCK: tl.constexpr, HAS_SCALE: tl.constexpr):
    n = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < RW
    slot = tl.load(Slots + n)
    ok = (slot >= 0) & m
    raw = tl.load(Src + n * RW + j, m, 0).to(tl.float32)
    sc = 1.0
    if HAS_SCALE:
        sc = tl.load(Scale)
    y = tl.minimum(tl.maximum(raw / sc, -448.0), 448.0)
    a = tl.abs(y)
    cnt = tl.zeros((BLOCK,), tl.int32)
    thr = 0.015625
    for _ in tl.static_range(15):
        cnt += (a >= thr).to(tl.int32)
        thr = thr * 2.0
    e = cnt - 7
    sub = a < 0.015625
    p = tl.exp2(e.to(tl.float32))
    mr = (a / p - 1.0) * 8.0
    mi = mr.to(tl.int32)
    frac = mr - mi.to(tl.float32)
    inc = (frac > 0.5) | ((frac == 0.5) & ((mi & 1) == 1))
    mi = mi + inc.to(tl.int32)
    e = e + (mi >= 8).to(tl.int32)
    mi = tl.where(mi >= 8, 0, mi)
    bnorm = (e + 7) * 8 + mi
    sr = a * 512.0
    ms = sr.to(tl.int32)
    fs = sr - ms.to(tl.float32)
    incs = (fs > 0.5) | ((fs == 0.5) & ((ms & 1) == 1))
    ms = ms + incs.to(tl.int32)
    bsub = tl.where(ms >= 8, 8, ms)
    bits = tl.where(sub, bsub, bnorm)
    bits = tl.where(a == 0.0, 0, bits)
    code = bits + tl.where(y < 0.0, 128, 0)
    tl.store(Page + slot * RW + j, code.to(tl.uint8), ok)


@triton.jit
def _gather_rows(Dst, Cache, Table, Cu, Starts, Scale, B, RW, PS, W,
                 BLOCK: tl.constexpr, HAS_STARTS: tl.constexpr,
                 FP8: tl.constexpr, HAS_SCALE: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < RW
    lo = tl.zeros((), tl.int32)
    hi = B - 1
    for _ in range(20):
        mid = (lo + hi + 1) // 2
        c0 = tl.load(Cu + mid)
        cond = c0 <= row
        lo = tl.where(cond, mid, lo)
        hi = tl.where(cond, hi, mid - 1)
    b = lo
    beg = tl.load(Cu + b)
    start = tl.zeros((), tl.int32)
    if HAS_STARTS:
        start = tl.load(Starts + b)
    pos = row - beg + start
    page_idx = pos // PS
    off = pos - page_idx * PS
    page = tl.load(Table + b * W + page_idx)
    src = (page * PS + off) * RW + j
    if FP8:
        bits = tl.load(Cache + src, m, 0).to(tl.int32)
        exp = (bits >> 3) & 15
        mant = bits & 7
        mult = tl.exp2((tl.maximum(exp, 1) - 10).to(tl.float32))
        val = (mant + tl.where(exp == 0, 0, 8)).to(tl.float32) * mult
        val = tl.where((bits & 127) == 127, float("nan"), val)
        val = tl.where(bits >= 128, -val, val)
        if HAS_SCALE:
            val = val * tl.load(Scale)
        tl.store(Dst + row * RW + j, val, m)
    else:
        raw = tl.load(Cache + src, m, 0).to(tl.float32)
        tl.store(Dst + row * RW + j, raw, m)


def paged_kv_write(k, v, k_pages, v_pages, slot_mapping, k_scale=None, v_scale=None):
    kc = k.contiguous()
    vc = v.contiguous()
    slots = slot_mapping.contiguous()
    n, h_kv, d = kc.shape
    rw = h_kv * d
    fp8 = k_pages.dtype == torch.float8_e4m3fn
    has_k = k_scale is not None
    has_v = v_scale is not None
    block = min(1024, triton.next_power_of_2(max(1, rw)))
    if fp8:
        ks = k_scale.contiguous() if has_k else slots
        vs = v_scale.contiguous() if has_v else slots
        grid = (n, triton.cdiv(rw, block))
        _write_kv_fp8[grid](k_pages.view(torch.uint8), v_pages.view(torch.uint8),
                            kc, vc, slots, ks, vs, rw, block, has_k, has_v)
    else:
        tpb = 4 if n >= 2048 else 1
        grid = (triton.cdiv(n, tpb), triton.cdiv(rw, block))
        _write_kv_copy[grid](k_pages, v_pages, kc, vc, slots, n, rw, block, tpb)
    return k_pages, v_pages


def paged_kv_gather(dst, cache, block_table, cu_seq_lens, seq_starts=None, scale=None,
                    out_dtype=None):
    t_q = dst.shape[0]
    rw = cache[0].numel() if cache.dim() > 1 else cache.numel()
    rw = 1
    for s in cache.shape[2:]:
        rw *= s
    if t_q == 0 or rw == 0:
        return dst
    ps = cache.shape[1]
    bt = block_table.contiguous()
    w = bt.shape[1]
    cu = cu_seq_lens.contiguous()
    b = cu.shape[0] - 1
    has_starts = seq_starts is not None
    starts = seq_starts.contiguous() if has_starts else cu
    fp8 = cache.dtype == torch.float8_e4m3fn
    cache_ptr = cache.view(torch.uint8) if fp8 else cache
    has_scale = scale is not None
    sc = scale.contiguous() if has_scale else cu
    _gather_rows[(t_q, triton.cdiv(rw, 1024))](
        dst, cache_ptr, bt, cu, starts, sc, b, rw, ps, w, 1024,
        has_starts, fp8, has_scale)
    return dst


@triton.jit
def _fp8_encode(y, BLOCK: tl.constexpr):
    yc = tl.minimum(tl.maximum(y, -448.0), 448.0)
    a = tl.abs(yc)
    cnt = tl.zeros((BLOCK,), tl.int32)
    thr = 0.015625
    for _ in tl.static_range(15):
        cnt += (a >= thr).to(tl.int32)
        thr = thr * 2.0
    e = cnt - 7
    sub = a < 0.015625
    p = tl.exp2(e.to(tl.float32))
    mr = (a / p - 1.0) * 8.0
    mi = mr.to(tl.int32)
    frac = mr - mi.to(tl.float32)
    inc = (frac > 0.5) | ((frac == 0.5) & ((mi & 1) == 1))
    mi = mi + inc.to(tl.int32)
    e = e + (mi >= 8).to(tl.int32)
    mi = tl.where(mi >= 8, 0, mi)
    bnorm = (e + 7) * 8 + mi
    sr = a * 512.0
    ms = sr.to(tl.int32)
    fs = sr - ms.to(tl.float32)
    incs = (fs > 0.5) | ((fs == 0.5) & ((ms & 1) == 1))
    ms = ms + incs.to(tl.int32)
    bsub = tl.where(ms >= 8, 8, ms)
    bits = tl.where(sub, bsub, bnorm)
    bits = tl.where(a == 0.0, 0, bits)
    return (bits + tl.where(yc < 0.0, 128, 0)).to(tl.uint8)


@triton.jit
def _write_kv_copy(PageK, PageV, SrcK, SrcV, Slots, N, RW: tl.constexpr,
                   BLOCK: tl.constexpr, TPB: tl.constexpr):
    n0 = tl.program_id(0) * TPB
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < RW
    for t in tl.static_range(TPB):
        n = n0 + t
        valid = n < N
        nc = tl.where(valid, n, 0)
        slot = tl.load(Slots + nc).to(tl.int32)
        ok = valid & (slot >= 0) & m
        lm = valid & m
        off = nc * RW + j
        kk = tl.load(SrcK + off, lm, 0)
        vv = tl.load(SrcV + off, lm, 0)
        dst = slot * RW + j
        tl.store(PageK + dst, kk, ok)
        tl.store(PageV + dst, vv, ok)


@triton.jit
def _write_kv_fp8(PageK, PageV, SrcK, SrcV, Slots, ScaleK, ScaleV,
                  RW: tl.constexpr, BLOCK: tl.constexpr,
                  HAS_SCALE_K: tl.constexpr, HAS_SCALE_V: tl.constexpr):
    n = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < RW
    slot = tl.load(Slots + n).to(tl.int32)
    ok = (slot >= 0) & m
    off = n * RW + j
    rawk = tl.load(SrcK + off, m, 0).to(tl.float32)
    rawv = tl.load(SrcV + off, m, 0).to(tl.float32)
    sck = 1.0
    scv = 1.0
    if HAS_SCALE_K:
        sck = tl.load(ScaleK)
    if HAS_SCALE_V:
        scv = tl.load(ScaleV)
    kk = _fp8_encode(rawk / sck, BLOCK)
    vv = _fp8_encode(rawv / scv, BLOCK)
    dst = slot * RW + j
    tl.store(PageK + dst, kk, ok)
    tl.store(PageV + dst, vv, ok)


@triton.jit
def _mla_write(Cache, KvC, KPe, Slots, Scale, Pos, CosSin, DC, PE, WIDTH,
               BLOCKL: tl.constexpr, BLOCKP: tl.constexpr,
               HAS_SCALE: tl.constexpr, FP8: tl.constexpr, ROPE: tl.constexpr,
               NEOX: tl.constexpr, IS_BF16: tl.constexpr):
    n = tl.program_id(0)
    slot = tl.load(Slots + n)
    ok_scalar = slot >= 0
    sc = 1.0
    if HAS_SCALE:
        sc = tl.load(Scale)
    d = tl.arange(0, BLOCKL)
    ml = (d < DC) & ok_scalar
    kv = tl.load(KvC + n * DC + d, d < DC, 0).to(tl.float32)
    if FP8:
        tl.store(Cache + slot * WIDTH + d, _fp8_encode(kv / sc, BLOCKL), ml)
    else:
        tl.store(Cache + slot * WIDTH + d, kv, ml)
    p = tl.arange(0, BLOCKP)
    half = PE // 2
    if ROPE:
        mh = (p < half) & ok_scalar
        pos = tl.load(Pos + n)
        cosv = tl.load(CosSin + pos * PE + p, p < half, 0.0).to(tl.float32)
        sinv = tl.load(CosSin + pos * PE + half + p, p < half, 0.0).to(tl.float32)
        if NEOX:
            a = tl.load(KPe + n * PE + p, p < half, 0.0).to(tl.float32)
            b = tl.load(KPe + n * PE + half + p, p < half, 0.0).to(tl.float32)
        else:
            col = 2 * p
            a = tl.load(KPe + n * PE + col, p < half, 0.0).to(tl.float32)
            b = tl.load(KPe + n * PE + col + 1, p < half, 0.0).to(tl.float32)
        r0 = a * cosv - b * sinv
        r1 = b * cosv + a * sinv
        if IS_BF16:
            r0 = r0.to(tl.bfloat16).to(tl.float32)
            r1 = r1.to(tl.bfloat16).to(tl.float32)
        else:
            r0 = r0.to(tl.float16).to(tl.float32)
            r1 = r1.to(tl.float16).to(tl.float32)
        if NEOX:
            c0 = DC + p
            c1 = DC + half + p
        else:
            c0 = DC + 2 * p
            c1 = DC + 2 * p + 1
        if FP8:
            tl.store(Cache + slot * WIDTH + c0, _fp8_encode(r0 / sc, BLOCKP), mh)
            tl.store(Cache + slot * WIDTH + c1, _fp8_encode(r1 / sc, BLOCKP), mh)
        else:
            tl.store(Cache + slot * WIDTH + c0, r0, mh)
            tl.store(Cache + slot * WIDTH + c1, r1, mh)
    else:
        mp = (p < PE) & ok_scalar
        pe = tl.load(KPe + n * PE + p, p < PE, 0).to(tl.float32)
        if FP8:
            tl.store(Cache + slot * WIDTH + DC + p, _fp8_encode(pe / sc, BLOCKP), mp)
        else:
            tl.store(Cache + slot * WIDTH + DC + p, pe, mp)


def mla_kv_write(kv_c, k_pe, kv_cache, slot_mapping, scale=None, positions=None,
                 cos_sin_cache=None, fuse_rope=False, rope_layout="neox"):
    kvc = kv_c.contiguous()
    kpe = k_pe.contiguous()
    slots = slot_mapping.to(torch.int32).contiguous()
    n, dc = kvc.shape
    pe = kpe.shape[1]
    width = dc + pe
    fp8 = kv_cache.dtype == torch.float8_e4m3fn
    has_scale = scale is not None
    sc = scale.contiguous() if has_scale else slots
    rope = bool(fuse_rope)
    pos_t = positions.to(torch.int32).contiguous() if rope else slots
    cos_t = cos_sin_cache.contiguous() if rope else kvc
    is_bf16 = kvc.dtype == torch.bfloat16
    neox = rope_layout == "neox"
    cache_ptr = kv_cache.view(torch.uint8) if fp8 else kv_cache
    bl = triton.next_power_of_2(dc)
    bp = max(1, triton.next_power_of_2(pe))
    _mla_write[(n,)](
        cache_ptr, kvc, kpe, slots, sc, pos_t, cos_t, dc, pe, width,
        bl, bp, has_scale, fp8, rope, neox, is_bf16)
    return kv_cache
