"""Dense GQA attention forward (grouped-KV, FP32 log-sum-exp, FP8 scales, RoPE)."""
import torch
import triton
import triton.language as tl
from linear import bmm


@triton.jit
def _gqa_softmax(S, Prob, Lse, M, Groups, S_q, S_kv, q0, scale, softcap, WL, WR,
                 CAUSAL: tl.constexpr, HAS_WL: tl.constexpr, HAS_WR: tl.constexpr,
                 SOFTCAP: tl.constexpr, BLOCK: tl.constexpr):
    R = tl.program_id(0)
    block_rows = M * Groups
    bg = R // block_rows
    within = R - bg * block_rows
    sloc = within // Groups
    r = within - sloc * Groups
    s = q0 + sloc
    qpos = s + (S_kv - S_q)
    base = R * S_kv
    lo = tl.zeros((), tl.int32)
    hi = S_kv - 1
    if CAUSAL:
        hi = tl.minimum(hi, qpos)
    if HAS_WL:
        lo = tl.maximum(lo, qpos - WL)
    if HAS_WR:
        hi = tl.minimum(hi, qpos + WR)
    lo = tl.maximum(lo, 0)
    hi = tl.minimum(hi, S_kv - 1)
    mx = tl.zeros((), tl.float32) - 1e30
    for j in range(tl.cdiv(S_kv, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        ok = (k < S_kv) & (k >= lo) & (k <= hi)
        v = tl.load(S + base + k, k < S_kv, 0.0)
        if SOFTCAP:
            v = softcap * (2.0 * tl.sigmoid(2.0 * v * scale / softcap) - 1.0)
        else:
            v = v * scale
        v = tl.where(ok, v, float("-inf"))
        mx = tl.maximum(mx, tl.max(v, 0))
    sm = tl.zeros((), tl.float32)
    for j in range(tl.cdiv(S_kv, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        ok = (k < S_kv) & (k >= lo) & (k <= hi)
        v = tl.load(S + base + k, k < S_kv, 0.0)
        if SOFTCAP:
            v = softcap * (2.0 * tl.sigmoid(2.0 * v * scale / softcap) - 1.0)
        else:
            v = v * scale
        sm += tl.sum(tl.where(ok, tl.exp(v - mx), 0.0), 0)
    tl.store(Lse + (bg * Groups + r) * S_q + s, mx + tl.log(sm))
    sm_safe = tl.where(sm > 0.0, sm, 1.0)
    for j in range(tl.cdiv(S_kv, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        ok = (k < S_kv) & (k >= lo) & (k <= hi)
        v = tl.load(S + base + k, k < S_kv, 0.0)
        if SOFTCAP:
            v = softcap * (2.0 * tl.sigmoid(2.0 * v * scale / softcap) - 1.0)
        else:
            v = v * scale
        e = tl.where(ok, tl.exp(v - mx) / sm_safe, 0.0)
        tl.store(Prob + base + k, e, k < S_kv)


@triton.jit
def _dequant_rows(Bits, Scale, Out, S_len, H_rows, H_kv, D, BLOCK: tl.constexpr):
    rr = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    md = d < D
    h = rr % H_rows
    b = rr // (S_len * H_rows)
    kvh = h // (H_rows // H_kv)
    bits = tl.load(Bits + rr * D + d, md, 0).to(tl.int32)
    exp = (bits >> 3) & 15
    mant = bits & 7
    mult = tl.exp2((tl.maximum(exp, 1) - 10).to(tl.float32))
    val = (mant + tl.where(exp == 0, 0, 8)).to(tl.float32) * mult
    val = tl.where((bits & 127) == 127, float("nan"), val)
    val = tl.where(bits >= 128, -val, val)
    sc = tl.load(Scale + b * H_kv + kvh)
    tl.store(Out + rr * D + d, val * sc, md)


def _gqa_attention(q, k, v, is_causal, window_left, window_right, sm_scale, softcap):
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    b, s_q, h, d = qc.shape
    s_kv = kc.shape[1]
    h_kv = kc.shape[2]
    groups = h // h_kv
    bhkv = b * h_kv
    kh = kc.permute(0, 2, 1, 3).contiguous().reshape(bhkv, s_kv, d).float()
    vh_t = vc.permute(0, 2, 1, 3).contiguous().reshape(bhkv, s_kv, d).float()
    vh_t = vh_t.transpose(1, 2).contiguous()
    qg = qc.reshape(b, s_q, h_kv, groups, d).permute(0, 2, 1, 3, 4).contiguous().float()
    scale = float(d) ** -0.5 if sm_scale is None else float(sm_scale)
    has_sc = softcap is not None and float(softcap) > 0.0
    scv = float(softcap) if has_sc else 0.0
    wl = int(window_left)
    wr = int(window_right)
    out = torch.empty((b, s_q, h, d), dtype=qc.dtype, device=qc.device)
    lse = torch.empty((b, h, s_q), dtype=torch.float32, device=qc.device)
    bm = 128 if s_q > 128 else max(1, s_q)
    for q0 in range(0, s_q, bm):
        m_act = min(bm, s_q - q0)
        q_blk = qg[:, :, q0:q0 + m_act, :, :].contiguous().reshape(bhkv, m_act * groups, d)
        scores = bmm(q_blk, kh, torch.float32)
        probs = torch.empty_like(scores)
        _gqa_softmax[(bhkv * m_act * groups,)](
            scores, probs, lse, m_act, groups, s_q, s_kv, q0, scale, scv, wl, wr,
            bool(is_causal), wl >= 0, wr >= 0, has_sc, 1024)
        o_blk = bmm(probs.contiguous(), vh_t, torch.float32)
        o_blk = o_blk.reshape(b, h_kv, m_act, groups, d).permute(0, 2, 1, 3, 4)
        o_blk = o_blk.contiguous().reshape(b, m_act, h, d).to(qc.dtype)
        out[:, q0:q0 + m_act, :, :] = o_blk
    return out, lse


def gqa_dense_with_lse(q, k, v, is_causal=False, sm_scale=None, softcap=None,
                       window_size_left=-1, window_size_right=-1):
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    out, lse = _gqa_attention(qc, kc, vc, is_causal, window_size_left, window_size_right,
                              sm_scale, softcap)
    return out, lse


def _as_dtype(v):
    if isinstance(v, str):
        return getattr(torch, v)
    return v


def _dequant_heads(x, scale, out_dt):
    b, s_len, h_rows, d = x.shape
    h_kv = scale.shape[1]
    out = torch.empty((b, s_len, h_rows, d), dtype=out_dt, device=x.device)
    _dequant_rows[(b * s_len * h_rows,)](
        x.view(torch.uint8), scale.contiguous(), out, s_len, h_rows, h_kv, d,
        triton.next_power_of_2(d))
    return out


def _apply_dense_rope(x, positions, cos, sin, rotary_dim, layout):
    half = rotary_dim // 2
    x_rot = x[..., :rotary_dim].float()
    c = cos[positions].view(1, x.shape[1], 1, half).float()
    s = sin[positions].view(1, x.shape[1], 1, half).float()
    if layout == "neox":
        x0, x1 = x_rot[..., :half], x_rot[..., half:]
    else:
        x0, x1 = x_rot[..., 0::2], x_rot[..., 1::2]
    y0, y1 = x0 * c - x1 * s, x1 * c + x0 * s
    if layout == "neox":
        rotated = torch.cat((y0, y1), dim=-1)
    else:
        rotated = torch.stack((y0, y1), dim=-1).flatten(-2)
    return torch.cat((rotated.to(x.dtype), x[..., rotary_dim:]), dim=-1).contiguous()


def gqa_dense_fwd(q, k, v, q_scale=None, k_scale=None, v_scale=None,
                  rope_cos=None, rope_sin=None, is_causal=True,
                  window_size_left=-1, window_size_right=-1, sm_scale=None, softcap=None,
                  pos_encoding_mode="none", rotary_dim=None, rope_layout="neox",
                  out_dtype=None):
    out_dt = _as_dtype(out_dtype) if out_dtype is not None else q.dtype
    if q.dtype == torch.float8_e4m3fn:
        qr = _dequant_heads(q, q_scale, out_dt)
        kr = _dequant_heads(k, k_scale, out_dt)
        vr = _dequant_heads(v, v_scale, out_dt)
    else:
        qr = q.to(out_dt).contiguous() if q.dtype != out_dt else q.contiguous()
        kr = k.to(out_dt).contiguous() if k.dtype != out_dt else k.contiguous()
        vr = v.to(out_dt).contiguous() if v.dtype != out_dt else v.contiguous()
    if pos_encoding_mode == "rope":
        s_q = qr.shape[1]
        s_kv = kr.shape[1]
        rdim = int(rotary_dim) if rotary_dim is not None else qr.shape[-1]
        offset = s_kv - s_q
        qpos = torch.arange(offset, s_kv, device=qr.device, dtype=torch.long)
        kpos = torch.arange(0, s_kv, device=qr.device, dtype=torch.long)
        qr = _apply_dense_rope(qr, qpos, rope_cos, rope_sin, rdim, rope_layout)
        kr = _apply_dense_rope(kr, kpos, rope_cos, rope_sin, rdim, rope_layout)
    out, _ = _gqa_attention(qr, kr, vr, is_causal, window_size_left, window_size_right,
                            sm_scale, softcap)
    return out
