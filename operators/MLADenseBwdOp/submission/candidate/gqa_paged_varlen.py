"""Paged and packed-varLen GQA forward (FP8 operands, RoPE, sinks, windows)."""
import torch
import triton
import triton.language as tl
from linear import bmm
from gqa_dense import _apply_dense_rope


@triton.jit
def _gqa_fp8_decode(Bits, Out, D, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    for j in range(tl.cdiv(D, BLOCK)):
        d = j * BLOCK + tl.arange(0, BLOCK)
        md = d < D
        bits = tl.load(Bits + r * D + d, md, 0).to(tl.int32)
        exp = (bits >> 3) & 15
        mant = bits & 7
        mult = tl.exp2((tl.maximum(exp, 1) - 10).to(tl.float32))
        val = (mant + tl.where(exp == 0, 0, 8)).to(tl.float32) * mult
        val = tl.where((bits & 127) == 127, float("nan"), val)
        val = tl.where(bits >= 128, -val, val)
        tl.store(Out + r * D + d, val, md)


@triton.jit
def _gqa_sink_softmax(S, Prob, Sinks, M, Groups, S_q, S_kv, q0, scale, softcap, WL, WR,
                      CAUSAL: tl.constexpr, HAS_WL: tl.constexpr, HAS_WR: tl.constexpr,
                      SOFTCAP: tl.constexpr, HAS_SINK: tl.constexpr, BLOCK: tl.constexpr):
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
    sink_val = tl.zeros((), tl.float32)
    if HAS_SINK:
        sink_val = tl.load(Sinks + bg * Groups + r)
    mx = tl.zeros((), tl.float32) - 1e30
    for j in range(tl.cdiv(S_kv, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        ok = (k < S_kv) & (k >= lo) & (k <= hi)
        v = tl.load(S + base + k, k < S_kv, 0.0) * scale
        if SOFTCAP:
            v = softcap * (2.0 * tl.sigmoid(2.0 * v / softcap) - 1.0)
        v = tl.where(ok, v, float("-inf"))
        mx = tl.maximum(mx, tl.max(v, 0))
    if HAS_SINK:
        mx = tl.maximum(mx, sink_val)
    sm = tl.zeros((), tl.float32)
    for j in range(tl.cdiv(S_kv, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        ok = (k < S_kv) & (k >= lo) & (k <= hi)
        v = tl.load(S + base + k, k < S_kv, 0.0) * scale
        if SOFTCAP:
            v = softcap * (2.0 * tl.sigmoid(2.0 * v / softcap) - 1.0)
        sm += tl.sum(tl.where(ok, tl.exp(v - mx), 0.0), 0)
    if HAS_SINK:
        sm += tl.exp(sink_val - mx)
    sm_safe = tl.where(sm > 0.0, sm, 1.0)
    for j in range(tl.cdiv(S_kv, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        ok = (k < S_kv) & (k >= lo) & (k <= hi)
        v = tl.load(S + base + k, k < S_kv, 0.0) * scale
        if SOFTCAP:
            v = softcap * (2.0 * tl.sigmoid(2.0 * v / softcap) - 1.0)
        e = tl.where(ok, tl.exp(v - mx) / sm_safe, 0.0)
        tl.store(Prob + base + k, e, k < S_kv)


def _as_dtype(v):
    if isinstance(v, str):
        return getattr(torch, v)
    return v


def _fp8_to_fp32(x):
    shp = x.shape
    d = shp[-1]
    rows = x.contiguous().view(torch.uint8).reshape(-1, d)
    out = torch.empty((rows.shape[0], d), dtype=torch.float32, device=x.device)
    _gqa_fp8_decode[(rows.shape[0],)](rows, out, d, 128)
    return out.reshape(shp)


def _sanitize_sinks(sinks):
    if sinks is None:
        return None
    hi = torch.full_like(sinks, 1e30)
    lo = torch.full_like(sinks, -1e30)
    return torch.where(torch.isposinf(sinks), hi, torch.where(torch.isneginf(sinks), lo, sinks))


def _attention_fp32(q, k, v, is_causal, wl, wr, scale, softcap, sinks):
    # q: [s_q, H, D]; k, v: [s_kv, H_kv, D]; all fp32
    qf = q.float().contiguous()
    kf = k.float().contiguous()
    vf = v.float().contiguous()
    s_q, h, d = qf.shape
    s_kv = kf.shape[0]
    h_kv = kf.shape[1]
    groups = h // h_kv
    if s_q == 0:
        return torch.empty((0, h, d), dtype=torch.float32, device=q.device)
    if s_kv == 0:
        return torch.zeros((s_q, h, d), dtype=torch.float32, device=q.device)
    kh = kf.permute(1, 0, 2).contiguous()
    vh_t = vf.permute(1, 0, 2).transpose(1, 2).contiguous()
    qg = qf.reshape(s_q, h_kv, groups, d).permute(1, 0, 2, 3).contiguous()
    out = torch.empty((s_q, h, d), dtype=torch.float32, device=q.device)
    has_sink = sinks is not None
    sink_t = sinks if has_sink else torch.zeros(1, dtype=torch.float32, device=q.device)
    has_sc = softcap is not None and float(softcap) > 0.0
    scv = float(softcap) if has_sc else 0.0
    wl_i = int(wl)
    wr_i = int(wr)
    bm = 128 if s_q > 128 else max(1, s_q)
    for q0 in range(0, s_q, bm):
        m = min(bm, s_q - q0)
        q_blk = qg[:, q0:q0 + m, :, :].contiguous().reshape(h_kv, m * groups, d)
        scores = bmm(q_blk, kh, torch.float32)
        probs = torch.empty_like(scores)
        _gqa_sink_softmax[(h_kv * m * groups,)](
            scores, probs, sink_t, m, groups, s_q, s_kv, q0, scale, scv, wl_i, wr_i,
            bool(is_causal), wl_i >= 0, wr_i >= 0, has_sc, has_sink, 1024)
        o_blk = bmm(probs.contiguous(), vh_t, torch.float32)
        o_blk = o_blk.reshape(h_kv, m, groups, d).permute(1, 0, 2, 3)
        out[q0:q0 + m] = o_blk.contiguous().reshape(m, h, d)
    return out


def _apply_packed_rope(x, positions, cos, sin, rotary_dim, layout):
    half = rotary_dim // 2
    x_rot = x[..., :rotary_dim].float()
    c = cos[positions].view(x.shape[0], 1, half).float()
    s = sin[positions].view(x.shape[0], 1, half).float()
    if layout == "neox":
        x0, x1 = x_rot[..., :half], x_rot[..., half:]
    else:
        x0, x1 = x_rot[..., 0::2], x_rot[..., 1::2]
    y0, y1 = x0 * c - x1 * s, x1 * c + x0 * s
    if layout == "neox":
        rotated = torch.cat((y0, y1), dim=-1)
    else:
        rotated = torch.stack((y0, y1), dim=-1).flatten(-2)
    return torch.cat((rotated, x[..., rotary_dim:].float()), dim=-1).contiguous()


def gqa_paged_fwd(q, k_pages, v_pages, page_table, cache_seqlens, cu_seqlens_q,
                  q_scale=None, k_scale=None, v_scale=None, rope_cos=None, rope_sin=None,
                  sinks=None, is_causal=True, window_size_left=-1, window_size_right=-1,
                  sm_scale=None, softcap=None, out_dtype=None, pos_encoding_mode="none",
                  rotary_dim=None, rope_layout="neox"):
    out_dt = q.dtype if out_dtype is None else _as_dtype(out_dtype)
    t_q, h, d = q.shape
    h_kv = k_pages.shape[2]
    groups = h // h_kv
    ps = k_pages.shape[1]
    qf = _fp8_to_fp32(q) if q.dtype == torch.float8_e4m3fn else q.float()
    k_fp8 = k_pages.dtype == torch.float8_e4m3fn
    v_fp8 = v_pages.dtype == torch.float8_e4m3fn
    sinks_s = _sanitize_sinks(sinks)
    bounds = cu_seqlens_q.cpu().tolist()
    clens = cache_seqlens.cpu().tolist()
    scale = float(d) ** -0.5 if sm_scale is None else float(sm_scale)
    rdim = d if rotary_dim is None else int(rotary_dim)
    outs = []
    for b in range(len(bounds) - 1):
        qs, qe = int(bounds[b]), int(bounds[b + 1])
        q_len = qe - qs
        kv_len = int(clens[b])
        if q_len <= 0:
            continue
        if kv_len <= 0:
            outs.append(torch.zeros((q_len, h, d), dtype=torch.float32, device=q.device))
            continue
        n_pages = (kv_len + ps - 1) // ps
        pages = page_table[b, :n_pages].long()
        if k_fp8:
            ku = k_pages.view(torch.uint8)[pages].flatten(0, 1)[:kv_len].contiguous()
            k_b = _fp8_to_fp32(ku)
        else:
            k_b = k_pages[pages].flatten(0, 1)[:kv_len].float().contiguous()
        if v_fp8:
            vu = v_pages.view(torch.uint8)[pages].flatten(0, 1)[:kv_len].contiguous()
            v_b = _fp8_to_fp32(vu)
        else:
            v_b = v_pages[pages].flatten(0, 1)[:kv_len].float().contiguous()
        q_b = qf[qs:qe].contiguous()
        if q_scale is not None:
            q_b = q_b * q_scale[b].repeat_interleave(groups).view(1, h, 1)
        if k_scale is not None:
            ks = k_scale.view(1, 1, 1) if k_scale.dim() == 1 else k_scale[b].view(1, h_kv, 1)
            vs = v_scale.view(1, 1, 1) if v_scale.dim() == 1 else v_scale[b].view(1, h_kv, 1)
            k_b = k_b * ks
            v_b = v_b * vs
        if pos_encoding_mode == "rope":
            qpos = torch.arange(q_len, device=q.device) + kv_len - q_len
            kpos = torch.arange(kv_len, device=q.device)
            q_b = _apply_dense_rope(q_b[None], qpos, rope_cos, rope_sin, rdim, rope_layout)[0]
            k_b = _apply_dense_rope(k_b[None], kpos, rope_cos, rope_sin, rdim, rope_layout)[0]
        o = _attention_fp32(q_b, k_b, v_b, is_causal, window_size_left, window_size_right,
                            scale, softcap, sinks_s)
        outs.append(o)
    if not outs:
        return torch.empty((0, h, d), dtype=out_dt, device=q.device)
    return torch.cat(outs, dim=0).to(out_dt).contiguous()


def gqa_varlen_fwd(q, k, v, cu_seqlens_q, cu_seqlens_kv, q_scale=None, k_scale=None,
                   v_scale=None, rope_cos=None, rope_sin=None, sinks=None, is_causal=True,
                   window_size_left=-1, window_size_right=-1, sm_scale=None, softcap=None,
                   out_dtype=None, pos_encoding_mode="none", rotary_dim=None,
                   rope_layout="neox", validate_inputs=False):
    out_dt = q.dtype if out_dtype is None else _as_dtype(out_dtype)
    qf = _fp8_to_fp32(q) if q.dtype == torch.float8_e4m3fn else q.float()
    kf = _fp8_to_fp32(k) if k.dtype == torch.float8_e4m3fn else k.float()
    vf = _fp8_to_fp32(v) if v.dtype == torch.float8_e4m3fn else v.float()
    t_q, h, d = q.shape
    h_kv = k.shape[1]
    groups = h // h_kv
    scale = float(d) ** -0.5 if sm_scale is None else float(sm_scale)
    b_q = cu_seqlens_q.cpu().tolist()
    b_kv = cu_seqlens_kv.cpu().tolist()
    n_req = len(b_q) - 1
    q_lens = [int(b_q[i + 1]) - int(b_q[i]) for i in range(n_req)]
    kv_lens = [int(b_kv[i + 1]) - int(b_kv[i]) for i in range(n_req)]
    if rope_cos is not None:
        rdim = d if rotary_dim is None else int(rotary_dim)
        q_positions = torch.cat([
            torch.arange(kv_len - q_len, kv_len, device=q.device)
            for q_len, kv_len in zip(q_lens, kv_lens)])
        k_positions = torch.cat([
            torch.arange(kv_len, device=q.device) for kv_len in kv_lens])
        qf = _apply_packed_rope(qf, q_positions, rope_cos, rope_sin, rdim, rope_layout)
        kf = _apply_packed_rope(kf, k_positions, rope_cos, rope_sin, rdim, rope_layout)
    if q_scale is not None:
        q_rows = torch.repeat_interleave(
            torch.arange(n_req, device=q.device),
            torch.tensor(q_lens, device=q.device))
        k_rows = torch.repeat_interleave(
            torch.arange(n_req, device=q.device),
            torch.tensor(kv_lens, device=q.device))
        qf = qf * q_scale.repeat_interleave(groups, dim=1)[q_rows].unsqueeze(-1)
        kf = kf * k_scale[k_rows].unsqueeze(-1)
        vf = vf * v_scale[k_rows].unsqueeze(-1)
    q_all = qf.to(out_dt).float()
    k_all = kf.to(out_dt).float()
    v_all = vf.to(out_dt).float()
    sinks_s = _sanitize_sinks(sinks)
    outs = []
    for i in range(n_req):
        qs, qe = int(b_q[i]), int(b_q[i + 1])
        ks, ke = int(b_kv[i]), int(b_kv[i + 1])
        q_len = qe - qs
        kv_len = ke - ks
        if q_len <= 0:
            continue
        if kv_len <= 0:
            outs.append(torch.zeros((q_len, h, d), dtype=torch.float32, device=q.device))
            continue
        o = _attention_fp32(q_all[qs:qe], k_all[ks:ke], v_all[ks:ke], is_causal,
                            window_size_left, window_size_right, scale, softcap, sinks_s)
        outs.append(o)
    if not outs:
        return torch.empty((0, h, d), dtype=out_dt, device=q.device)
    return torch.cat(outs, dim=0).to(out_dt).contiguous()
