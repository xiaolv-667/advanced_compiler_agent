"""Mamba-2 SSD chunk preprocessing: dt pipeline, coupling, state passing."""
import torch
import triton
import triton.language as tl
from linear import bmm


@triton.jit
def _chunk_cumsum(Dt, A, Bias, DtOut, Da, S, H, Q, DT_MIN, DT_MAX,
                  HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    c = tl.program_id(2)
    aval = tl.load(A + h)
    if HAS_BIAS:
        bias = tl.load(Bias + h)
    else:
        bias = 0.0 * aval
    in_base = (b * S + c * Q) * H + h
    out_base = (b * H + h) * S + c * Q
    cum = 0.0 * aval
    for q in range(Q):
        v = tl.load(Dt + in_base + q * H) + bias
        if SOFTPLUS:
            v = tl.where(v > 20.0, v, tl.log(1.0 + tl.exp(v)))
        v = tl.minimum(tl.maximum(v, DT_MIN), DT_MAX)
        tl.store(DtOut + out_base + q, v)
        cum += v * aval
        tl.store(Da + out_base + q, cum)


@triton.jit
def _tril_mask(X, L, BLOCK: tl.constexpr):
    g = tl.program_id(0)
    row = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    m = cols < L
    off = (g * L + row) * L + cols
    x = tl.load(X + off, m, 0.0)
    tl.store(X + off, tl.where(cols <= row, x, 0.0), m)


@triton.jit
def _state_passing(States, Da, Init, Prev, Final, N, NC, H,
                   HAS_INIT: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    nb = tl.program_id(2)
    n = nb * BLOCK + tl.arange(0, BLOCK)
    m = n < N
    bh = b * H + h
    if HAS_INIT:
        s = tl.load(Init + bh * N + n, m, 0.0)
    else:
        s = tl.zeros((BLOCK,), tl.float32)
    base = (b * NC * H + h) * N
    stride_c = H * N
    for c in range(NC):
        off = base + n + c * stride_c
        tl.store(Prev + off, s, m)
        scale = tl.exp(tl.load(Da + bh * NC + c))
        u = tl.load(States + off, m, 0.0).to(tl.float32)
        s = scale * s + u
    tl.store(Final + bh * N + n, s, m)


@triton.jit
def _ssd_recurrent(A, Dt, X, Bin, Cin, State, Y, P, N, H, G, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    p = tl.program_id(2)
    g = h // (H // G)
    n = tl.arange(0, BLOCK)
    m = n < N
    bh = b * H + h
    dtv = tl.load(Dt + bh * P + p)
    xv = tl.load(X + bh * P + p).to(tl.float32)
    a = tl.load(A + (h * P + p) * N + n, m, 0.0)
    off = (bh * P + p) * N + n
    st = tl.load(State + off, m, 0.0)
    bg = (b * G + g) * N + n
    bi = tl.load(Bin + bg, m, 0.0).to(tl.float32)
    ci = tl.load(Cin + bg, m, 0.0).to(tl.float32)
    new = tl.exp(dtv * a) * st + dtv * xv * bi
    tl.store(State + off, new, m)
    tl.store(Y + bh * P + p, tl.sum(new * ci, 0))


def ssd_recurrent(A, dt, x, B_in, C_in, state):
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"unsupported dtype {x.dtype}")
    Ac = A.contiguous()
    dtc = dt.contiguous()
    xc = x.contiguous()
    bc = B_in.contiguous()
    cc = C_in.contiguous()
    b, h, p = dtc.shape
    n_dim = state.shape[-1]
    g = bc.shape[1]
    y = torch.empty((b, h, p), dtype=torch.float32, device=dtc.device)
    block = triton.next_power_of_2(n_dim)
    _ssd_recurrent[(b, h, p)](Ac, dtc, xc, bc, cc, state, y, p, n_dim, h, g, block)
    return y, state


def _as_dtype(v):
    if isinstance(v, str):
        return getattr(torch, v)
    return torch.float32 if v is None else v


def chunk_cumsum(dt, A, dt_bias=None, chunk_len=256, out_dtype=torch.float32,
                 dt_softplus=False, dt_min=0.0, dt_max=float("inf")):
    dtc = dt.contiguous()
    Ac = A.contiguous()
    b, s_len, h = dtc.shape
    q = int(chunk_len)
    nc = s_len // q
    od = _as_dtype(out_dtype)
    has_bias = dt_bias is not None
    bt = dt_bias.contiguous() if has_bias else dtc
    dt_out = torch.empty((b, h, nc, q), dtype=od, device=dtc.device)
    da = torch.empty((b, h, nc, q), dtype=torch.float32, device=dtc.device)
    _chunk_cumsum[(b, h, nc)](
        dtc, Ac, bt, dt_out, da, s_len, h, q, float(dt_min), float(dt_max),
        has_bias, bool(dt_softplus))
    return dt_out, da


def chunk_coupling(C_mat, B_mat, chunk_len):
    C = C_mat.contiguous()
    Bm = B_mat.contiguous()
    b, s_len, g, n = C.shape
    L = int(chunk_len)
    nc = s_len // L
    cg = C.reshape(b, nc, L, g, n).permute(0, 1, 3, 2, 4).reshape(b * nc * g, L, n).contiguous()
    bg = Bm.reshape(b, nc, L, g, n).permute(0, 1, 3, 2, 4).reshape(b * nc * g, L, n).contiguous()
    cb = bmm(cg, bg, C.dtype)
    _tril_mask[(b * nc * g, L)](cb, L, triton.next_power_of_2(L))
    return cb.reshape(b, nc, g, L, L)


def state_passing(states, dA_chunk_cumsum, initial_states=None):
    st = states.contiguous()
    da = dA_chunk_cumsum.contiguous()
    b, nc, h, n = st.shape
    has_init = initial_states is not None
    it = initial_states.contiguous() if has_init else da
    prev = torch.empty((b, nc, h, n), dtype=torch.float32, device=st.device)
    final = torch.empty((b, h, n), dtype=torch.float32, device=st.device)
    block = min(1024, max(32, triton.next_power_of_2(n)))
    _state_passing[(b, h, triton.cdiv(n, block))](
        st, da, it, prev, final, n, nc, h, has_init, block)
    return prev, final
