"""Categorical sampling from per-row probability vectors."""
import torch
import triton
import triton.language as tl


@triton.jit
def _sample_prep(Probs, Totals, Partials, V, NB, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    base = b * V
    total = tl.zeros((), tl.float32)
    for j in range(NB):
        idx = j * BLOCK + tl.arange(0, BLOCK)
        p = tl.load(Probs + base + idx, idx < V, 0.0)
        s = tl.sum(p, 0)
        tl.store(Partials + b * NB + j, s)
        total += s
    tl.store(Totals + b, total)


@triton.jit
def _sample_pick(Probs, Totals, Partials, Seed, Offset, Out, V, NB, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    sd = tl.load(Seed)
    of = tl.load(Offset)
    x = b * 1597334677 + sd * 1664525 + of * 1013904223 + 12345
    x = x & 0x7FFFFFFF
    x = x ^ (x // 32768)
    x = x * 1597334677
    x = x & 0x7FFFFFFF
    x = x ^ (x // 8192)
    x = x & 0x7FFFFFFF
    h = x & 0xFFFFFF
    u = h.to(tl.float32) / 16777216.0
    total = tl.load(Totals + b)
    target = u * total
    cum = tl.zeros((), tl.float32)
    fb = tl.zeros((), tl.int32)
    base_cum = tl.zeros((), tl.float32)
    found = tl.zeros((), tl.int32)
    for j in range(NB):
        ps = tl.load(Partials + b * NB + j)
        hit = (cum + ps) > target
        first = (found == 0) & hit
        fb = tl.where(first, j, fb)
        base_cum = tl.where(first, cum, base_cum)
        found = tl.where(first, 1, found)
        cum += ps
    blen = tl.minimum(BLOCK, V - fb * BLOCK)
    acc = base_cum
    chosen = tl.zeros((), tl.int32) - 1
    lastpos = tl.zeros((), tl.int32) - 1
    bbase = fb * BLOCK
    for q in range(blen):
        pv = tl.load(Probs + b * V + bbase + q)
        lastpos = tl.where(pv > 0.0, bbase + q, lastpos)
        acc += pv
        take = (chosen < 0) & (acc > target)
        chosen = tl.where(take, bbase + q, chosen)
    chosen = tl.where(chosen < 0, lastpos, chosen)
    tl.store(Out + b, chosen)


def sampling_from_probs(probs, seed, offset):
    p = probs.contiguous()
    b_sz, v = p.shape
    nb = triton.cdiv(v, 1024)
    totals = torch.empty(b_sz, dtype=torch.float32, device=p.device)
    partials = torch.empty((b_sz, nb), dtype=torch.float32, device=p.device)
    sd = seed.to(torch.int32).contiguous()
    of = offset.to(torch.int32).contiguous()
    out = torch.empty(b_sz, dtype=torch.int32, device=p.device)
    _sample_prep[(b_sz,)](p, totals, partials, v, nb, 1024)
    _sample_pick[(b_sz,)](p, totals, partials, sd, of, out, v, nb, 1024)
    return out
