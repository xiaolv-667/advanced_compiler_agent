"""Single-token linear-attention recurrences: GLA and DeltaNet decode."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gla_recurrent(Q, K, V, Gk, State, O, NewS, H, DK, DV, scale, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    base = b * H + h
    j = tl.arange(0, BLOCK)
    m = j < DV
    vvec = tl.load(V + base * DV + j, m, 0).to(tl.float32)
    ovec = tl.zeros((BLOCK,), tl.float32)
    for i in range(DK):
        qi = tl.load(Q + base * DK + i).to(tl.float32)
        ki = tl.load(K + base * DK + i).to(tl.float32)
        gi = tl.load(Gk + base * DK + i).to(tl.float32)
        srow = tl.load(State + (base * DK + i) * DV + j, m, 0).to(tl.float32)
        ns = tl.exp(gi) * srow + ki * vvec
        tl.store(NewS + (base * DK + i) * DV + j, ns, m)
        ovec += qi * ns
    tl.store(O + base * DV + j, ovec * scale, m)


def glar_recurrent(q, k, v, gk, state, scale=-1.0):
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {q.dtype}")
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    gc = gk.contiguous()
    sc = state.contiguous()
    b, h, dk = qc.shape
    dv = vc.shape[-1]
    s = float(scale)
    if s <= 0:
        s = dk ** -0.5
    o = torch.empty((b, h, dv), dtype=qc.dtype, device=qc.device)
    new_state = torch.empty(sc.shape, dtype=qc.dtype, device=qc.device)
    block = triton.next_power_of_2(dv)
    _gla_recurrent[(b, h)](qc, kc, vc, gc, sc, o, new_state, h, dk, dv, s, block)
    return o, new_state


@triton.jit
def _deltanet_recurrent(Q, K, V, Beta, State, O, NewS, H, DK, DV, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    base = b * H + h
    j = tl.arange(0, BLOCK)
    m = j < DV
    vvec = tl.load(V + base * DV + j, m, 0).to(tl.float32)
    beta = tl.load(Beta + base).to(tl.float32)
    old = tl.zeros((BLOCK,), tl.float32)
    ointer = tl.zeros((BLOCK,), tl.float32)
    qk = tl.zeros((), tl.float32)
    for i in range(DK):
        qi = tl.load(Q + base * DK + i).to(tl.float32)
        ki = tl.load(K + base * DK + i).to(tl.float32)
        srow = tl.load(State + (base * DK + i) * DV + j, m, 0).to(tl.float32)
        old += ki * srow
        ointer += qi * srow
        qk += qi * ki
    vnew = beta * (vvec - old)
    for i in range(DK):
        ki = tl.load(K + base * DK + i).to(tl.float32)
        srow = tl.load(State + (base * DK + i) * DV + j, m, 0).to(tl.float32)
        tl.store(NewS + (base * DK + i) * DV + j, srow + ki * vnew, m)
    tl.store(O + base * DV + j, ointer + qk * vnew, m)


def deltanet_recurrent(q, k, v, beta, state):
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {q.dtype}")
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    bc = beta.contiguous()
    sc = state.contiguous()
    b, h, dk = qc.shape
    dv = vc.shape[-1]
    o = torch.empty((b, h, dv), dtype=qc.dtype, device=qc.device)
    new_state = torch.empty(sc.shape, dtype=qc.dtype, device=qc.device)
    block = triton.next_power_of_2(dv)
    _deltanet_recurrent[(b, h)](qc, kc, vc, bc, sc, o, new_state, h, dk, dv, block)
    return o, new_state
