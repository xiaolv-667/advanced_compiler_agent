"""Depthwise causal convolution: single-token update and packed prefill."""
import torch
import triton
import triton.language as tl


@triton.jit
def _conv_update(X, Wt, State, Bias, Out, D, W: tl.constexpr,
                 HAS_BIAS: tl.constexpr, SILU: tl.constexpr, BLOCK: tl.constexpr):
    d = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = tl.program_id(1)
    m = d < D
    idx = b * D + d
    xraw = tl.load(X + idx, m, 0)
    x = xraw.to(tl.float32)
    acc = tl.zeros((BLOCK,), tl.float32)
    for j in tl.static_range(W - 1):
        s = tl.load(State + idx * (W - 1) + j, m, 0).to(tl.float32)
        w = tl.load(Wt + d * W + j, m, 0).to(tl.float32)
        acc += s * w
    acc += x * tl.load(Wt + d * W + (W - 1), m, 0).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(Bias + d, m, 0).to(tl.float32)
    for j in tl.static_range(W - 2):
        nxt = tl.load(State + idx * (W - 1) + j + 1, m, 0)
        tl.store(State + idx * (W - 1) + j, nxt, m)
    tl.store(State + idx * (W - 1) + (W - 2), xraw, m)
    if SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(Out + idx, acc, m)


@triton.jit
def _conv_fwd(X, Wt, State, Cu, Bias, HasInit, Out, D, W: tl.constexpr,
              HAS_BIAS: tl.constexpr, HAS_INIT: tl.constexpr,
              SILU: tl.constexpr, BLOCK: tl.constexpr):
    s = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = d < D
    a = tl.load(Cu + s)
    e = tl.load(Cu + s + 1)
    L = e - a
    if HAS_INIT:
        flag = tl.load(HasInit + s) != 0
    else:
        flag = False
    sb = (s * D + d) * (W - 1)
    for t in range(L):
        acc = tl.zeros((BLOCK,), tl.float32)
        for k in tl.static_range(W):
            pos = t + k
            from_x = pos >= (W - 1)
            xi = tl.where(from_x, a + pos - (W - 1), a)
            xv = tl.load(X + xi * D + d, m, 0).to(tl.float32)
            spos = tl.where(from_x, 0, pos)
            sv = tl.load(State + sb + spos, m & flag, 0).to(tl.float32)
            val = tl.where(from_x, xv, sv)
            w = tl.load(Wt + d * W + k, m, 0).to(tl.float32)
            acc += val * w
        if HAS_BIAS:
            acc += tl.load(Bias + d, m, 0).to(tl.float32)
        if SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(Out + (a + t) * D + d, acc, m)
    upd = L > 0
    for k in tl.static_range(W - 1):
        newpos = L + k
        from_x = newpos >= (W - 1)
        xi = tl.where(from_x, a + newpos - (W - 1), a)
        xraw = tl.load(X + xi * D + d, m & upd, 0)
        spos = tl.where(from_x, 0, newpos)
        sraw = tl.load(State + sb + spos, m & upd & flag, 0)
        val = tl.where(from_x, xraw, sraw)
        tl.store(State + sb + k, val, m & upd)


def causal_conv1d_update(x, weight, conv_state, bias=None, activation="silu"):
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"unsupported dtype {x.dtype}")
    xc = x.contiguous()
    wc = weight.contiguous()
    b_sz, d = xc.shape
    W = wc.shape[1]
    has_bias = bias is not None
    bt = bias.contiguous() if has_bias else xc
    silu = activation is not None
    out = torch.empty_like(xc)
    _conv_update[(triton.cdiv(d, 1024), b_sz)](
        xc, wc, conv_state, bt, out, d, W, has_bias, silu, 1024)
    return out, conv_state


def causal_conv1d_fwd(x, weight, conv_state, cu_seqlens, bias=None,
                      has_initial_state=None, activation="silu"):
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"unsupported dtype {x.dtype}")
    xc = x.contiguous()
    wc = weight.contiguous()
    cu = cu_seqlens.contiguous()
    b = cu.shape[0] - 1
    d = xc.shape[1]
    W = wc.shape[1]
    has_bias = bias is not None
    bt = bias.contiguous() if has_bias else xc
    has_init = has_initial_state is not None
    it = has_initial_state.to(torch.int8).contiguous() if has_init else xc
    silu = activation is not None
    out = torch.empty_like(xc)
    _conv_fwd[(b, triton.cdiv(d, 256))](
        xc, wc, conv_state, cu, bt, it, out, d, W,
        has_bias, has_init, silu, 256)
    return out, conv_state
