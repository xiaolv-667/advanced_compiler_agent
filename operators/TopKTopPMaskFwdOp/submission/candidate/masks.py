"""Logit masks: top-k, top-p and their composition."""
import torch
import triton
import triton.language as tl


@triton.jit
def _key(bits):
    """Signed int32 key monotone in the float32 value whose bits these are."""
    return tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)


@triton.jit
def _midpoint(lo, hi):
    """floor((lo + hi) / 2) for signed 32-bit without overflow."""
    return (lo & hi) + ((lo ^ hi) >> 1)


@triton.jit
def _kth_value(XB, KP, Out, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * V
    k = tl.load(KP + row)
    kk = tl.where(k < V, k, V)
    lo = tl.zeros((), tl.int32) - 2147483647 - 1
    hi = tl.zeros((), tl.int32) + 2147483647
    for _ in range(32):
        mid = _midpoint(lo, hi) + 1
        mid = tl.where(lo < hi, mid, lo)
        acc = tl.zeros((BLOCK,), tl.int32)
        for j in range(tl.cdiv(V, BLOCK)):
            c = j * BLOCK + tl.arange(0, BLOCK)
            valid = c < V
            bits = tl.load(XB + base + c, valid, 0)
            acc += ((_key(bits) >= mid) & valid).to(tl.int32)
        cnt = tl.sum(acc, 0)
        cond = cnt >= kk
        lo = tl.where(cond, mid, lo)
        hi = tl.where(cond, hi, mid - 1)
    tl.store(Out + row, lo)


@triton.jit
def _apply_ge(XF, XB, Thr, Out, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = col < V
    off = row * V + col
    x = tl.load(XF + off, m, 0.0)
    key = _key(tl.load(XB + off, m, 0))
    thr = tl.load(Thr + row)
    tl.store(Out + off, tl.where(key >= thr, x, -float("inf")), m)


@triton.jit
def _row_softmax(X, Probs, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * V
    mx = tl.full((BLOCK,), -float("inf"), tl.float32)
    for j in range(tl.cdiv(V, BLOCK)):
        c = j * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + base + c, c < V, -float("inf")).to(tl.float32)
        mx = tl.maximum(mx, x)
    m = tl.max(mx, 0)
    sm = tl.zeros((BLOCK,), tl.float32)
    for j in range(tl.cdiv(V, BLOCK)):
        c = j * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + base + c, c < V, -float("inf")).to(tl.float32)
        sm += tl.exp(x - m)
    z = tl.sum(sm, 0)
    for j in range(tl.cdiv(V, BLOCK)):
        c = j * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + base + c, c < V, -float("inf")).to(tl.float32)
        p = tl.exp(x - m) / z
        tl.store(Probs + base + c, p, c < V)


@triton.jit
def _topp_threshold(PF, PB, P, Out, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * V
    p = tl.load(P + row)
    best = tl.zeros((), tl.int32) - 1
    lo = tl.zeros((), tl.int32)
    hi = tl.zeros((), tl.int32) + 2147483647
    for _ in range(32):
        mid = _midpoint(lo, hi) + 1
        mid = tl.where(lo < hi, mid, lo)
        acc = tl.zeros((BLOCK,), tl.float32)
        for j in range(tl.cdiv(V, BLOCK)):
            c = j * BLOCK + tl.arange(0, BLOCK)
            pr = tl.load(PF + base + c, c < V, 0.0)
            key = _key(tl.load(PB + base + c, c < V, 0))
            acc += tl.where(key > mid, pr, 0.0)
        total = tl.sum(acc, 0)
        cond = total >= p
        best = tl.where(cond, mid, best)
        lo = tl.where(cond, mid, lo)
        hi = tl.where(cond, hi, mid - 1)
    tl.store(Out + row, best)


@triton.jit
def _topp_apply(XF, PB, Best, Out, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = col < V
    off = row * V + col
    x = tl.load(XF + off, m, 0.0)
    key = _key(tl.load(PB + off, m, 0))
    best = tl.load(Best + row)
    tl.store(Out + off, tl.where(key > best, x, -float("inf")), m)


def _block_for(v):
    return min(2048, max(32, triton.next_power_of_2(v)))


def top_k_mask(logits, k):
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {logits.dtype}")
    x = logits.contiguous()
    b, v = x.shape
    out = torch.empty_like(x)
    if b == 0 or v == 0:
        return x.clone()
    xf = x.float()
    xb = xf.view(torch.int32)
    kt = k.to(device=x.device, dtype=torch.int32).contiguous().view(b)
    keys = torch.empty(b, dtype=torch.int32, device=x.device)
    _kth_value[(b,)](xb, kt, keys, v, _block_for(v))
    _apply_ge[(b, triton.cdiv(v, 1024))](xf, xb, keys, out, v, 1024)
    return out


def top_p_mask(logits, p):
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {logits.dtype}")
    x = logits.contiguous()
    b, v = x.shape
    out = torch.empty_like(x)
    if b == 0 or v == 0:
        return x.clone()
    xf = x.float()
    pt = p.contiguous().view(b)
    probs = torch.empty((b, v), dtype=torch.float32, device=x.device)
    pb = probs.view(torch.int32)
    block = _block_for(v)
    _row_softmax[(b,)](x, probs, v, block)
    best = torch.empty(b, dtype=torch.int32, device=x.device)
    _topp_threshold[(b,)](probs, pb, pt, best, v, block)
    _topp_apply[(b, triton.cdiv(v, 1024))](xf, pb, best, out, v, 1024)
    return out


def top_k_top_p_mask(logits, k, p):
    return top_p_mask(top_k_mask(logits, k), p)
