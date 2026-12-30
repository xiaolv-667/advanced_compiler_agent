"""Complex-to-complex power-of-two FFT (iterative radix-2 DIF + bit-reversal)."""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fft_dif_stage(Ar, Ai, Wr, Wi, N, LEN, HALF, TWSTEP, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    grp = tl.program_id(1)
    j = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    ok = j < HALF
    base = row * N
    p1 = grp * LEN + j
    p2 = p1 + HALF
    ur = tl.load(Ar + base + p1, ok, 0.0)
    ui = tl.load(Ai + base + p1, ok, 0.0)
    vr = tl.load(Ar + base + p2, ok, 0.0)
    vi = tl.load(Ai + base + p2, ok, 0.0)
    sr = ur + vr
    si = ui + vi
    dr = ur - vr
    di = ui - vi
    kidx = j * TWSTEP
    wr = tl.load(Wr + kidx, ok, 0.0)
    wi = tl.load(Wi + kidx, ok, 0.0)
    tr = dr * wr - di * wi
    ti = dr * wi + di * wr
    tl.store(Ar + base + p1, sr, ok)
    tl.store(Ai + base + p1, si, ok)
    tl.store(Ar + base + p2, tr, ok)
    tl.store(Ai + base + p2, ti, ok)


@triton.jit
def _fft_bitrev(Ar, Ai, Rev, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = j < N
    rev = tl.load(Rev + j, ok, 0)
    base = row * N
    ar = tl.load(Ar + base + rev, ok, 0.0)
    ai = tl.load(Ai + base + rev, ok, 0.0)
    ob = (base + j) * 2
    tl.store(Out + ob, ar, ok)
    tl.store(Out + ob + 1, ai, ok)


_TABLES = {}


def _tables(n, device):
    key = (n, str(device))
    if key in _TABLES:
        return _TABLES[key]
    k = torch.arange(n // 2, dtype=torch.float64)
    ang = -2.0 * math.pi * k / n
    wr = torch.cos(ang).to(torch.float32).to(device)
    wi = torch.sin(ang).to(torch.float32).to(device)
    logn = n.bit_length() - 1
    idx = torch.arange(n, dtype=torch.int64)
    rev = torch.zeros(n, dtype=torch.int64)
    for b in range(logn):
        rev = (rev << 1) | ((idx >> b) & 1)
    rev = rev.to(torch.int32).to(device)
    _TABLES[key] = (wr, wi, rev)
    return wr, wi, rev


def fft_c2c(x):
    if x.dtype == torch.complex128:
        return torch.fft.fft(x.cpu(), dim=-1).to(x.device).contiguous()
    assert x.dtype == torch.complex64
    shape = list(x.shape)
    n = shape[-1]
    rows = 1
    for d in shape[:-1]:
        rows *= d
    if n == 1:
        return x.contiguous().clone()
    xc = x.contiguous()
    xf = torch.view_as_real(xc).reshape(rows, n, 2)
    ar = xf[..., 0].contiguous()
    ai = xf[..., 1].contiguous()
    wr, wi, rev = _tables(n, x.device)
    block = 256
    length = n
    while length > 1:
        half = length // 2
        _fft_dif_stage[(rows, n // length, triton.cdiv(half, block))](
            ar, ai, wr, wi, n, length, half, n // length, block)
        length = half
    out = torch.empty(shape, dtype=torch.complex64, device=x.device)
    out_f = torch.view_as_real(out).reshape(rows, n, 2)
    _fft_bitrev[(rows, triton.cdiv(n, block))](ar, ai, rev, out_f, n, block)
    return out
