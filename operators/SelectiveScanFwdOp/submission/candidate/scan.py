"""Mamba-1 selective scan recurrence."""
import torch
import triton
import triton.language as tl


@triton.jit
def _selective_scan(U, Delta, A, Bin, Cin, Din, Z, Bias, Seq, Init, Y, Fs,
                    N, D, S, G, BLOCK: tl.constexpr,
                    HAS_D: tl.constexpr, HAS_Z: tl.constexpr, HAS_BIAS: tl.constexpr,
                    HAS_SEQ: tl.constexpr, HAS_INIT: tl.constexpr, SOFTPLUS: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1)
    n = tl.arange(0, BLOCK)
    m = n < N
    g = d // (D // G)
    avec = tl.load(A + d * N + n, m, 0.0)
    h = tl.zeros((BLOCK,), tl.float32)
    if HAS_INIT:
        h = tl.load(Init + (b * D + d) * N + n, m, 0.0)
    bias = tl.zeros((), tl.float32)
    if HAS_BIAS:
        bias = tl.load(Bias + d)
    dcoef = tl.zeros((), tl.float32)
    if HAS_D:
        dcoef = tl.load(Din + d)
    prev = tl.zeros((), tl.int32)
    for t in range(S):
        if HAS_SEQ:
            si = tl.load(Seq + b * S + t)
            restart = (si != prev) & (t > 0)
            h = tl.where(restart, 0.0, h)
            prev = si
        dval = tl.load(Delta + (b * D + d) * S + t).to(tl.float32) + bias
        if SOFTPLUS:
            dval = tl.where(dval > 20.0, dval, tl.log(1.0 + tl.exp(dval)))
        uval = tl.load(U + (b * D + d) * S + t).to(tl.float32)
        bvec = tl.load(Bin + ((b * G + g) * N + n) * S + t, m, 0.0).to(tl.float32)
        cvec = tl.load(Cin + ((b * G + g) * N + n) * S + t, m, 0.0).to(tl.float32)
        h = tl.exp(dval * avec) * h + (dval * uval) * bvec
        yv = tl.sum(h * cvec, 0)
        if HAS_D:
            yv = yv + uval * dcoef
        if HAS_Z:
            zv = tl.load(Z + (b * D + d) * S + t).to(tl.float32)
            yv = yv * (zv * tl.sigmoid(zv))
        tl.store(Y + (b * D + d) * S + t, yv)
    tl.store(Fs + (b * D + d) * N + n, h, m)


def selective_scan(u, delta, A, B_in, C_in, D_in=None, z=None, delta_bias=None,
                   seq_idx=None, initial_states=None, delta_softplus=True):
    uc = u.contiguous()
    dc = delta.contiguous()
    ac = A.contiguous()
    bc = B_in.contiguous()
    cc = C_in.contiguous()
    b, dim, seqlen = uc.shape
    n_state = ac.shape[1]
    g = bc.shape[1]
    if uc.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {uc.dtype}")
    has_d = D_in is not None
    has_z = z is not None
    has_bias = delta_bias is not None
    has_seq = seq_idx is not None
    has_init = initial_states is not None
    din = D_in.contiguous() if has_d else ac
    zt = z.contiguous() if has_z else uc
    bias = delta_bias.contiguous() if has_bias else ac
    seq = seq_idx.contiguous() if has_seq else torch.zeros(1, dtype=torch.int32, device=uc.device)
    init = initial_states.contiguous() if has_init else ac
    y = torch.empty_like(uc)
    fs = torch.empty((b, dim, n_state), dtype=torch.float32, device=uc.device)
    block = triton.next_power_of_2(n_state)
    _selective_scan[(b, dim)](
        uc, dc, ac, bc, cc, din, zt, bias, seq, init, y, fs,
        n_state, dim, seqlen, g, block,
        has_d, has_z, has_bias, has_seq, has_init, bool(delta_softplus))
    return y, fs
