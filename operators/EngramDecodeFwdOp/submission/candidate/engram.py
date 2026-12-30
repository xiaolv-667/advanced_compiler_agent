"""Engram decode step: gated RMSNorm projections, dilated conv and state update."""
import torch
import triton
import triton.language as tl
from linear import bmm


@triton.jit
def _engram_step(Kt, V, Ht, State, RmsH, RmsV, ConvW, VhatN, Y,
                 D, L, MAXL, DILATION, EPS, WK: tl.constexpr,
                 IS_BF16: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    m = d < D
    df = tl.cast(D, tl.float32)
    h = tl.load(Ht + b * D + d, m, 0.0).to(tl.float32)
    rh = tl.load(RmsH + d, m, 0.0).to(tl.float32)
    hn = h * (1.0 / tl.sqrt(tl.sum(h * h, 0) / df + EPS)) * rh
    k = tl.load(Kt + b * D + d, m, 0.0).to(tl.float32)
    kn = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) / df + EPS)) * rh
    alpha = tl.sigmoid(tl.sum(hn * kn, 0) / tl.sqrt(df))
    v = tl.load(V + b * D + d, m, 0.0)
    vhat = alpha * v
    if IS_BF16:
        vt = vhat.to(tl.bfloat16).to(tl.float32)
    else:
        vt = vhat.to(tl.float16).to(tl.float32)
    rv = tl.load(RmsV + d, m, 0.0).to(tl.float32)
    vn = vt * (1.0 / tl.sqrt(tl.sum(vt * vt, 0) / df + EPS)) * rv
    tl.store(VhatN + b * D + d, vn, m)
    cout = tl.load(ConvW + (WK - 1) * D + d, m, 0.0).to(tl.float32) * vn
    for p in tl.static_range(WK - 1):
        idx = MAXL - (WK - 1 - p) * DILATION
        r = idx - (MAXL - L)
        ok = (r >= 0) & (r < L)
        rc = tl.where(ok, r, 0)
        sv = tl.load(State + (b * L + rc) * D + d, m & ok, 0.0).to(tl.float32)
        wv = tl.load(ConvW + p * D + d, m, 0.0).to(tl.float32)
        cout += wv * sv
    yv = cout * tl.sigmoid(cout) + vhat
    tl.store(Y + b * D + d, yv, m)


@triton.jit
def _engram_ns(State, VhatN, Out, L, MAXL, D,
               IS_FULL: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    j = tl.program_id(1)
    d = tl.arange(0, BLOCK)
    m = d < D
    if IS_FULL:
        isv = j == (L - 1)
        src = j + 1
    else:
        isv = j == L
        src = j
    src_c = tl.where(src < L, src, 0)
    sv = tl.load(State + (b * L + src_c) * D + d, m, 0)
    vv = tl.load(VhatN + b * D + d, m, 0)
    val = tl.where(isv, vv, sv)
    if not IS_FULL:
        zero = j > L
        val = tl.where(zero, sv * 0, val)
    tl.store(Out + (b * MAXL + j) * D + d, val, m)


@triton.jit
def _engram_matvec(EC, WKM, WVM, KOut, VOut, DM, D,
                   BI: tl.constexpr, BD: tl.constexpr, IS_BF16: tl.constexpr):
    b = tl.program_id(0)
    od = tl.program_id(1) * BD + tl.arange(0, BD)
    mo = od < D
    ak = tl.zeros((BD,), tl.float32)
    av = tl.zeros((BD,), tl.float32)
    for c in range(tl.cdiv(DM, BI)):
        ii = c * BI + tl.arange(0, BI)
        mi = ii < DM
        e = tl.load(EC + b * DM + ii, mi, 0.0).to(tl.float32)
        mask = mi[:, None] & mo[None, :]
        wk = tl.load(WKM + ii[:, None] * D + od[None, :], mask, 0.0).to(tl.float32)
        wv = tl.load(WVM + ii[:, None] * D + od[None, :], mask, 0.0).to(tl.float32)
        ak += tl.sum(e[:, None] * wk, 0)
        av += tl.sum(e[:, None] * wv, 0)
    if IS_BF16:
        kt = ak.to(tl.bfloat16)
    else:
        kt = ak.to(tl.float16)
    tl.store(KOut + b * D + od, kt, mo)
    tl.store(VOut + b * D + od, av, mo)


@triton.jit
def _engram_step_only(Kt, V, Ht, State, RmsH, RmsV, ConvW, Y, VnBuf,
                      D, L, MAXL, DILATION, EPS, WK: tl.constexpr,
                      IS_BF16: tl.constexpr, IS_FULL: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    m = d < D
    df = tl.cast(D, tl.float32)
    h = tl.load(Ht + b * D + d, m, 0.0).to(tl.float32)
    rh = tl.load(RmsH + d, m, 0.0).to(tl.float32)
    hn = h * (1.0 / tl.sqrt(tl.sum(h * h, 0) / df + EPS)) * rh
    k = tl.load(Kt + b * D + d, m, 0.0).to(tl.float32)
    kn = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) / df + EPS)) * rh
    alpha = tl.sigmoid(tl.sum(hn * kn, 0) / tl.sqrt(df))
    v = tl.load(V + b * D + d, m, 0.0).to(tl.float32)
    vhat = alpha * v
    if IS_BF16:
        vt = vhat.to(tl.bfloat16).to(tl.float32)
    else:
        vt = vhat.to(tl.float16).to(tl.float32)
    rv = tl.load(RmsV + d, m, 0.0).to(tl.float32)
    vn = vt * (1.0 / tl.sqrt(tl.sum(vt * vt, 0) / df + EPS)) * rv
    cout = tl.load(ConvW + (WK - 1) * D + d, m, 0.0).to(tl.float32) * vn
    for p in tl.static_range(WK - 1):
        idx = MAXL - (WK - 1 - p) * DILATION
        r = idx - (MAXL - L)
        ok = (r >= 0) & (r < L)
        rc = tl.where(ok, r, 0)
        sv = tl.load(State + (b * L + rc) * D + d, m & ok, 0.0).to(tl.float32)
        wv = tl.load(ConvW + p * D + d, m, 0.0).to(tl.float32)
        cout += wv * sv
    yv = cout * tl.sigmoid(cout) + vhat
    tl.store(Y + b * D + d, yv, m)
    if IS_BF16:
        vns = vn.to(tl.bfloat16)
    else:
        vns = vn.to(tl.float16)
    tl.store(VnBuf + b * D + d, vns, m)


@triton.jit
def _engram_state_copy(State, VnBuf, NewState, L, MAXL, D,
                       IS_FULL: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    j = tl.program_id(1)
    d = tl.arange(0, BLOCK)
    m = d < D
    if IS_FULL:
        isv = j == (L - 1)
        src = j + 1
    else:
        isv = j == L
        src = j
    src_c = tl.where(src < L, src, 0)
    prev = tl.load(State + (b * L + src_c) * D + d, m, 0.0)
    vn = tl.load(VnBuf + b * D + d, m, 0.0)
    val = tl.where(isv, vn, prev)
    if not IS_FULL:
        val = tl.where(j > L, val * 0, val)
    tl.store(NewState + (b * MAXL + j) * D + d, val, m)


def engram_decode(e_t, h_t, conv_state, W_K, W_V, rms_w_h, rms_w_v, conv_w,
                  max_conv_len, dilation, eps=1e-6, batch=None, d_mem=None, d=None,
                  conv_kernel_size=None):
    ec = e_t.contiguous()
    hc = h_t.contiguous()
    st = conv_state.contiguous()
    wk = W_K.contiguous()
    wv = W_V.contiguous()
    rh = rms_w_h.contiguous()
    rv = rms_w_v.contiguous()
    cw = conv_w.contiguous()
    batch, d = hc.shape
    d_mem = ec.shape[1]
    L = st.shape[1]
    WK = cw.shape[0]
    is_bf16 = hc.dtype == torch.bfloat16
    kt = torch.empty_like(hc)
    v = torch.empty((batch, d), dtype=torch.float32, device=hc.device)
    y = torch.empty_like(hc)
    new_state = torch.empty((batch, int(max_conv_len), d), dtype=hc.dtype, device=hc.device)
    block = triton.next_power_of_2(d)
    bd = min(64, triton.next_power_of_2(max(1, d)))
    bi = min(64, triton.next_power_of_2(max(1, d_mem)))
    _engram_matvec[(batch, triton.cdiv(d, bd))](
        ec, wk, wv, kt, v, d_mem, d, bi, bd, is_bf16)
    is_full = L == int(max_conv_len)
    vn_buf = torch.empty_like(hc)
    _engram_step_only[(batch,)](
        kt, v, hc, st, rh, rv, cw, y, vn_buf,
        d, L, int(max_conv_len), int(dilation), float(eps), WK,
        is_bf16, is_full, block)
    _engram_state_copy[(batch, int(max_conv_len))](
        st, vn_buf, new_state, L, int(max_conv_len), d, is_full, block)
    return y, new_state


@triton.jit
def _engram_gf_step(H, K, V, RmsH, RmsV, VhatOut, VhatN, Alpha, RrmsH, RrmsK, RrmsV,
                    L, D, EPS, IS_BF16: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    m = d < D
    df = tl.cast(D, tl.float32)
    rh = tl.load(RmsH + d, m, 0.0).to(tl.float32)
    rv = tl.load(RmsV + d, m, 0.0).to(tl.float32)
    h = tl.load(H + idx * D + d, m, 0.0).to(tl.float32)
    rrh = 1.0 / tl.sqrt(tl.sum(h * h, 0) / df + EPS)
    hn = h * rrh * rh
    k = tl.load(K + idx * D + d, m, 0.0).to(tl.float32)
    rrk = 1.0 / tl.sqrt(tl.sum(k * k, 0) / df + EPS)
    kn = k * rrk * rh
    alpha = tl.sigmoid(tl.sum(hn * kn, 0) / tl.sqrt(df))
    v = tl.load(V + idx * D + d, m, 0.0).to(tl.float32)
    vhat = alpha * v
    if IS_BF16:
        vt = vhat.to(tl.bfloat16).to(tl.float32)
    else:
        vt = vhat.to(tl.float16).to(tl.float32)
    rrv = 1.0 / tl.sqrt(tl.sum(vt * vt, 0) / df + EPS)
    vn = vt * rrv * rv
    tl.store(VhatOut + idx * D + d, vhat, m)
    tl.store(VhatN + idx * D + d, vn, m)
    tl.store(Alpha + idx, alpha)
    tl.store(RrmsH + idx, rrh)
    tl.store(RrmsK + idx, rrk)
    tl.store(RrmsV + idx, rrv)


@triton.jit
def _engram_gf_out(VhatOut, VhatN, ConvW, Y, L, D, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    t = idx % L
    d = tl.arange(0, BLOCK)
    m = d < D
    conv = tl.zeros((BLOCK,), tl.float32)
    for k in tl.static_range(4):
        tap = t - 3 + k
        ok = tap >= 0
        pos = idx + k - 3
        pc = tl.where(ok, pos, 0)
        vv = tl.load(VhatN + pc * D + d, m & ok, 0.0)
        w = tl.load(ConvW + k * D + d, m, 0.0).to(tl.float32)
        conv += w * vv
    vhat = tl.load(VhatOut + idx * D + d, m, 0.0).to(tl.float32)
    tl.store(Y + idx * D + d, conv * tl.sigmoid(conv) + vhat, m)


def engram_gate_conv_fwd(H, k, v, rms_w_h, rms_w_v, conv_w, eps=1e-6,
                         M=None, seq_len=None, d=None):
    hc = H.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    rh = rms_w_h.contiguous()
    rv = rms_w_v.contiguous()
    cw = conv_w.contiguous()
    m_sz, t_len, d_dim = hc.shape
    rows = m_sz * t_len
    vhat = torch.empty_like(hc)
    vhat_n = torch.empty((m_sz, t_len, d_dim), dtype=torch.float32, device=hc.device)
    alpha = torch.empty((m_sz, t_len), dtype=torch.float32, device=hc.device)
    rrh = torch.empty_like(alpha)
    rrk = torch.empty_like(alpha)
    rrv = torch.empty_like(alpha)
    y = torch.empty_like(hc)
    block = triton.next_power_of_2(d_dim)
    _engram_gf_step[(rows,)](
        hc, kc, vc, rh, rv, vhat, vhat_n, alpha, rrh, rrk, rrv,
        t_len, d_dim, float(eps), hc.dtype == torch.bfloat16, block)
    _engram_gf_out[(rows,)](vhat, vhat_n, cw, y, t_len, d_dim, block)
    return y, vhat, alpha, rrh, rrk, rrv


@triton.jit
def _egb_fwd(H, K, V, RmsH, RmsV, Hn, Kn, Vh, Vn, Alpha, Rrh, Rrk, Rrv,
             D, EPS, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    m = d < D
    df = tl.cast(D, tl.float32)
    rh = tl.load(RmsH + d, m, 0.0).to(tl.float32)
    rv = tl.load(RmsV + d, m, 0.0).to(tl.float32)
    h = tl.load(H + idx * D + d, m, 0.0).to(tl.float32)
    rrh = 1.0 / tl.sqrt(tl.sum(h * h, 0) / df + EPS)
    hn = h * rrh * rh
    k = tl.load(K + idx * D + d, m, 0.0).to(tl.float32)
    rrk = 1.0 / tl.sqrt(tl.sum(k * k, 0) / df + EPS)
    kn = k * rrk * rh
    alpha = tl.sigmoid(tl.sum(hn * kn, 0) / tl.sqrt(df))
    v = tl.load(V + idx * D + d, m, 0.0).to(tl.float32)
    vhat = alpha * v
    rrv = 1.0 / tl.sqrt(tl.sum(vhat * vhat, 0) / df + EPS)
    vn = vhat * rrv * rv
    tl.store(Hn + idx * D + d, hn, m)
    tl.store(Kn + idx * D + d, kn, m)
    tl.store(Vh + idx * D + d, vhat, m)
    tl.store(Vn + idx * D + d, vn, m)
    tl.store(Alpha + idx, alpha)
    tl.store(Rrh + idx, rrh)
    tl.store(Rrk + idx, rrk)
    tl.store(Rrv + idx, rrv)


@triton.jit
def _egb_gc(Vn, ConvW, dY, Gc, L, D, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    t = idx % L
    d = tl.arange(0, BLOCK)
    m = d < D
    conv = tl.zeros((BLOCK,), tl.float32)
    for k in tl.static_range(4):
        ok = (t - 3 + k) >= 0
        pc = tl.where(ok, idx + k - 3, 0)
        vv = tl.load(Vn + pc * D + d, m & ok, 0.0)
        w = tl.load(ConvW + k * D + d, m, 0.0).to(tl.float32)
        conv += w * vv
    sig = tl.sigmoid(conv)
    dsilu = sig * (1.0 + conv * (1.0 - sig))
    dyf = tl.load(dY + idx * D + d, m, 0.0).to(tl.float32)
    tl.store(Gc + idx * D + d, dyf * dsilu, m)


@triton.jit
def _egb_dvn(Gc, ConvW, Dvn, L, D, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    t = idx % L
    d = tl.arange(0, BLOCK)
    m = d < D
    acc = tl.zeros((BLOCK,), tl.float32)
    for k in tl.static_range(4):
        ok = (t + 3 - k) < L
        qc = tl.where(ok, idx + 3 - k, 0)
        g = tl.load(Gc + qc * D + d, m & ok, 0.0)
        w = tl.load(ConvW + k * D + d, m, 0.0).to(tl.float32)
        acc += w * g
    tl.store(Dvn + idx * D + d, acc, m)


@triton.jit
def _egb_grads(H, K, V, RmsH, RmsV, dY, dH, dk, dv,
               Hn, Kn, Vh, Dvn, Alpha, Rrh, Rrk, Rrv, dDot,
               D, BLOCK: tl.constexpr):
    idx = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    m = d < D
    df = tl.cast(D, tl.float32)
    rh = tl.load(RmsH + d, m, 0.0).to(tl.float32)
    rv = tl.load(RmsV + d, m, 0.0).to(tl.float32)
    h = tl.load(H + idx * D + d, m, 0.0).to(tl.float32)
    kf = tl.load(K + idx * D + d, m, 0.0).to(tl.float32)
    vf = tl.load(V + idx * D + d, m, 0.0).to(tl.float32)
    hn = tl.load(Hn + idx * D + d, m, 0.0)
    kn = tl.load(Kn + idx * D + d, m, 0.0)
    vhat = tl.load(Vh + idx * D + d, m, 0.0)
    dvn = tl.load(Dvn + idx * D + d, m, 0.0)
    alpha = tl.load(Alpha + idx)
    rrh = tl.load(Rrh + idx)
    rrk = tl.load(Rrk + idx)
    rrv = tl.load(Rrv + idx)
    sv = tl.sum(dvn * vhat * rv, 0)
    dx = dvn * rrv * rv - (1.0 / df) * vhat * (rrv * rrv * rrv) * sv
    dyf = tl.load(dY + idx * D + d, m, 0.0).to(tl.float32)
    d_vhat = dyf + dx
    tl.store(dv + idx * D + d, alpha * d_vhat, m)
    d_alpha = tl.sum(d_vhat * vf, 0)
    d_dot = d_alpha * alpha * (1.0 - alpha) / tl.sqrt(df)
    tl.store(dDot + idx, d_dot)
    d_hn = d_dot * kn
    d_kn = d_dot * hn
    sh = tl.sum(d_hn * h * rh, 0)
    dh = d_hn * rrh * rh - (1.0 / df) * h * (rrh * rrh * rrh) * sh
    sk = tl.sum(d_kn * kf * rh, 0)
    d_k = d_kn * rrk * rh - (1.0 / df) * kf * (rrk * rrk * rrk) * sk
    tl.store(dH + idx * D + d, dh, m)
    tl.store(dk + idx * D + d, d_k, m)


@triton.jit
def _egb_weights(H, K, Hn, Kn, Vh, Dvn, dDot, Rrh, Rrk, Rrv, WH, WV,
                 Rows, D, BLOCK: tl.constexpr):
    d = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = d < D
    ah = tl.zeros((BLOCK,), tl.float32)
    av = tl.zeros((BLOCK,), tl.float32)
    for idx in range(Rows):
        dd = tl.load(dDot + idx)
        h = tl.load(H + idx * D + d, m, 0.0).to(tl.float32)
        kf = tl.load(K + idx * D + d, m, 0.0).to(tl.float32)
        hn = tl.load(Hn + idx * D + d, m, 0.0)
        kn = tl.load(Kn + idx * D + d, m, 0.0)
        vh = tl.load(Vh + idx * D + d, m, 0.0)
        dvn = tl.load(Dvn + idx * D + d, m, 0.0)
        rrh = tl.load(Rrh + idx)
        rrk = tl.load(Rrk + idx)
        rrv = tl.load(Rrv + idx)
        ah += dd * (kn * h * rrh + hn * kf * rrk)
        av += dvn * vh * rrv
    tl.store(WH + d, ah, m)
    tl.store(WV + d, av, m)


@triton.jit
def _egb_dconvw(Vn, Gc, Out, ML, L, D, BLOCK: tl.constexpr):
    d = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = d < D
    w0 = tl.zeros((BLOCK,), tl.float32)
    w1 = tl.zeros((BLOCK,), tl.float32)
    w2 = tl.zeros((BLOCK,), tl.float32)
    w3 = tl.zeros((BLOCK,), tl.float32)
    for idx in range(ML):
        t = idx - (idx // L) * L
        g = tl.load(Gc + idx * D + d, m, 0.0)
        v0 = tl.load(Vn + tl.where(t >= 3, idx - 3, 0) * D + d, m & (t >= 3), 0.0)
        v1 = tl.load(Vn + tl.where(t >= 2, idx - 2, 0) * D + d, m & (t >= 2), 0.0)
        v2 = tl.load(Vn + tl.where(t >= 1, idx - 1, 0) * D + d, m & (t >= 1), 0.0)
        v3 = tl.load(Vn + idx * D + d, m, 0.0)
        w0 += g * v0
        w1 += g * v1
        w2 += g * v2
        w3 += g * v3
    tl.store(Out + 0 * D + d, w0, m)
    tl.store(Out + 1 * D + d, w1, m)
    tl.store(Out + 2 * D + d, w2, m)
    tl.store(Out + 3 * D + d, w3, m)


def engram_gate_conv_bwd(dY, H, k, v, rms_w_h, rms_w_v, conv_w, vhat, alpha,
                         rrms_h, rrms_k, rrms_v, eps=1e-6, M=None, seq_len=None, d=None):
    dyc = dY.contiguous()
    hc = H.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    rh = rms_w_h.contiguous()
    rv = rms_w_v.contiguous()
    cw = conv_w.contiguous()
    m_sz, t_len, d_dim = hc.shape
    rows = m_sz * t_len
    block = triton.next_power_of_2(d_dim)
    hn = torch.empty((rows, d_dim), dtype=torch.float32, device=hc.device)
    kn = torch.empty_like(hn)
    vh = torch.empty_like(hn)
    vn = torch.empty_like(hn)
    al = torch.empty(rows, dtype=torch.float32, device=hc.device)
    rrh = torch.empty_like(al)
    rrk = torch.empty_like(al)
    rrv = torch.empty_like(al)
    gc = torch.empty_like(hn)
    dvn = torch.empty_like(hn)
    ddot = torch.empty_like(al)
    dh = torch.empty_like(hc)
    dk = torch.empty_like(hc)
    dv = torch.empty_like(hc)
    wh = torch.empty(d_dim, dtype=torch.float32, device=hc.device)
    wv = torch.empty_like(wh)
    dcw = torch.empty((4, d_dim), dtype=torch.float32, device=hc.device)
    _egb_fwd[(rows,)](hc, kc, vc, rh, rv, hn, kn, vh, vn, al, rrh, rrk, rrv,
                      d_dim, float(eps), block)
    _egb_gc[(rows,)](vn, cw, dyc, gc, t_len, d_dim, block)
    _egb_dvn[(rows,)](gc, cw, dvn, t_len, d_dim, block)
    _egb_grads[(rows,)](hc, kc, vc, rh, rv, dyc, dh, dk, dv,
                        hn, kn, vh, dvn, al, rrh, rrk, rrv, ddot, d_dim, block)
    _egb_weights[(triton.cdiv(d_dim, block),)](
        hc, kc, hn, kn, vh, dvn, ddot, rrh, rrk, rrv, wh, wv, rows, d_dim, block)
    _egb_dconvw[(triton.cdiv(d_dim, block),)](vn, gc, dcw, rows, t_len, d_dim, block)
    return dh, dk, dv, wh, wv, dcw
