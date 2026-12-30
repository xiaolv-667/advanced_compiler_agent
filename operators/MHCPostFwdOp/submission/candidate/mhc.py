"""MHC pre/post sequence-modeling projections."""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _mhc_proj(X, Phi, H, C, Q):
    b = tl.program_id(0)
    q = tl.program_id(1)
    acc = tl.zeros((1024,), tl.float32)
    for j in range(tl.cdiv(C, 1024)):
        c = j * 1024 + tl.arange(0, 1024)
        m = c < C
        xv = tl.load(X + b * C + c, m, 0.0).to(tl.float32)
        pv = tl.load(Phi + c * Q + q, m, 0.0)
        acc += xv * pv
    tl.store(H + b * Q + q, tl.sum(acc, 0))


@triton.jit
def _mhc_pre_mix(X, H, Bb, Hpre, Hpost, Hres, C, Q,
                 alpha_pre, alpha_post, alpha_res, eps, repeat, NEXP: tl.constexpr):
    b = tl.program_id(0)
    acc = tl.zeros((1024,), tl.float32)
    for j in range(tl.cdiv(C, 1024)):
        c = j * 1024 + tl.arange(0, 1024)
        m = c < C
        xv = tl.load(X + b * C + c, m, 0.0).to(tl.float32)
        acc += xv * xv
    r = tl.sqrt(tl.sum(acc, 0)) / tl.sqrt(tl.cast(C, tl.float32)) + 0.0001
    for i in tl.static_range(NEXP):
        hp = tl.load(H + b * Q + i)
        v = tl.sigmoid(alpha_pre * hp / r + tl.load(Bb + i))
        tl.store(Hpre + b * NEXP + i, v)
        hp2 = tl.load(H + b * Q + NEXP + i)
        v2 = 2.0 * tl.sigmoid(alpha_post * hp2 / r + tl.load(Bb + NEXP + i))
        tl.store(Hpost + b * NEXP + i, v2)
    nn = NEXP * NEXP
    for i in tl.static_range(NEXP):
        mx = tl.zeros((), tl.float32) - 1e30
        for j in tl.static_range(NEXP):
            hv = tl.load(H + b * Q + 2 * NEXP + i * NEXP + j)
            bv = tl.load(Bb + 2 * NEXP + i * NEXP + j)
            v = alpha_res * hv / r + bv
            tl.store(Hres + b * nn + i * NEXP + j, v)
            mx = tl.maximum(mx, v)
        for j in tl.static_range(NEXP):
            v = tl.load(Hres + b * nn + i * NEXP + j)
            tl.store(Hres + b * nn + i * NEXP + j, tl.exp(v - mx))
    for _ in range(repeat):
        for i in tl.static_range(NEXP):
            d = tl.zeros((), tl.float32)
            for j in tl.static_range(NEXP):
                d += tl.load(Hres + b * nn + i * NEXP + j)
            d = d + eps
            for j in tl.static_range(NEXP):
                v = tl.load(Hres + b * nn + i * NEXP + j)
                tl.store(Hres + b * nn + i * NEXP + j, v / d)
        for j in tl.static_range(NEXP):
            d = tl.zeros((), tl.float32)
            for i in tl.static_range(NEXP):
                d += tl.load(Hres + b * nn + i * NEXP + j)
            d = d + eps
            for i in tl.static_range(NEXP):
                v = tl.load(Hres + b * nn + i * NEXP + j)
                tl.store(Hres + b * nn + i * NEXP + j, v / d)


@triton.jit
def _mhc_apply(X, Hpre, Hres, Xres, Xlayer, C, c_x,
               NEXP: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < c_x
    nn = NEXP * NEXP
    for j in tl.static_range(NEXP):
        acc = tl.zeros((BLOCK,), tl.float32)
        for a in tl.static_range(NEXP):
            h = tl.load(Hres + b * nn + j * NEXP + a)
            xv = tl.load(X + b * C + a * c_x + c, m, 0.0).to(tl.float32)
            acc += h * xv
        tl.store(Xres + b * NEXP * c_x + j * c_x + c, acc, m)
    acc = tl.zeros((BLOCK,), tl.float32)
    for a in tl.static_range(NEXP):
        h = tl.load(Hpre + b * NEXP + a)
        xv = tl.load(X + b * C + a * c_x + c, m, 0.0).to(tl.float32)
        acc += h * xv
    tl.store(Xlayer + b * c_x + c, acc, m)


@triton.jit
def _mhc_post(XL, HP, XR, Out, n, c_x, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    j = tl.program_id(1)
    c = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    m = c < c_x
    h = tl.load(HP + b * n + j)
    xl = tl.load(XL + b * c_x + c, m, 0.0).to(tl.float32)
    xr = tl.load(XR + b * n * c_x + j * c_x + c, m, 0.0).to(tl.float32)
    tl.store(Out + b * n * c_x + j * c_x + c, xr + h * xl, m)


def mhc_post(x_layer_out, h_post, x_res):
    xl = x_layer_out.contiguous()
    hp = h_post.contiguous()
    xr = x_res.contiguous()
    b, c_x = xl.shape
    n = hp.shape[1]
    out = torch.empty_like(xr)
    _mhc_post[(b, n, triton.cdiv(c_x, 256))](xl, hp, xr, out, n, c_x, 256)
    return out


def mhc_pre(phi, x, b_vec, alpha_pre=1.0, alpha_post=1.0, alpha_res=1.0,
            sinkhorn_repeat=1, sinkhorn_eps=0.02):
    ph = phi.contiguous()
    xc = x.contiguous()
    bc = b_vec.contiguous()
    C, Q = ph.shape
    n = int((math.isqrt(4 + 4 * Q) - 2) // 2)
    if n * n + 2 * n != Q:
        raise ValueError("Q must equal n * n + 2 * n")
    c_x = C // n
    batch = xc.shape[0]
    H = torch.empty((batch, Q), dtype=torch.float32, device=ph.device)
    h_pre = torch.empty((batch, n), dtype=torch.float32, device=ph.device)
    h_post = torch.empty((batch, n), dtype=torch.float32, device=ph.device)
    h_res = torch.empty((batch, n * n), dtype=torch.float32, device=ph.device)
    _mhc_proj[(batch, Q)](xc, ph, H, C, Q)
    _mhc_pre_mix[(batch,)](
        xc, H, bc, h_pre, h_post, h_res, C, Q,
        float(alpha_pre), float(alpha_post), float(alpha_res),
        float(sinkhorn_eps), int(sinkhorn_repeat), n)
    x_res = torch.empty((batch, n * c_x), dtype=torch.bfloat16, device=ph.device)
    x_layer = torch.empty((batch, c_x), dtype=torch.bfloat16, device=ph.device)
    _mhc_apply[(batch, triton.cdiv(c_x, 256))](
        xc, h_pre, h_res, x_res, x_layer, C, c_x, n, 256)
    return x_res, x_layer, h_post
