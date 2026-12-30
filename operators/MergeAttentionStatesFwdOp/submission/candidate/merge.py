"""Merge two partial attention states by their natural-log log-sum-exp."""
import torch
import triton
import triton.language as tl


@triton.jit
def _merge_states(VA, SA, VB, SB, V, S, R, D, RB: tl.constexpr, DB: tl.constexpr):
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    cols = tl.arange(0, DB)
    mr = rows < R
    mc = cols < D
    sa = tl.load(SA + rows, mr, -float("inf"))
    sb = tl.load(SB + rows, mr, -float("inf"))
    mx = tl.maximum(sa, sb)
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    a = tl.exp(sa - mx)
    b = tl.exp(sb - mx)
    total = a + b
    denom = tl.maximum(total, 1.0)
    wa = (a / denom)[:, None]
    wb = (b / denom)[:, None]
    off = rows[:, None] * D + cols[None, :]
    m = mr[:, None] & mc[None, :]
    va = tl.load(VA + off, m, 0).to(tl.float32)
    vb = tl.load(VB + off, m, 0).to(tl.float32)
    va = tl.where((sa == -float("inf"))[:, None], 0.0, va)
    vb = tl.where((sb == -float("inf"))[:, None], 0.0, vb)
    tl.store(V + off, va * wa + vb * wb, m)
    tl.store(S + rows, tl.log(total) + mx, mr)


def merge_states(v_a, s_a, v_b, s_b):
    va = v_a.contiguous()
    vb = v_b.contiguous()
    sa = s_a.contiguous()
    sb = s_b.contiguous()
    d = va.shape[-1]
    lead = va.shape[:-1]
    r = 1
    for s in lead:
        r *= s
    v = torch.empty_like(va)
    s = torch.empty(lead, dtype=torch.float32, device=va.device)
    rb = min(8, max(1, r))
    db = triton.next_power_of_2(d)
    _merge_states[(triton.cdiv(r, rb),)](va, sa, vb, sb, v, s, r, d, rb, db)
    return v, s
