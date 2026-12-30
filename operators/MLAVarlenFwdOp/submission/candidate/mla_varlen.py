"""Packed MLA prefill attention with shared RoPE key half."""
import torch
import triton
import triton.language as tl
from linear import bmm


@triton.jit
def _mla_vlen_softmax(Scores, Prob, Lse, Span, R, H, StartRow, q0, scale,
                      CAUSAL: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    h = pid // R
    r = pid - h * R
    qpos = q0 + r
    base = pid * Span
    mx = tl.zeros((), tl.float32) - 1e30
    for j in range(tl.cdiv(Span, BLOCK)):
        n = j * BLOCK + tl.arange(0, BLOCK)
        ok = n < Span
        if CAUSAL:
            ok = ok & (n <= qpos)
        v = tl.load(Scores + base + n, n < Span, 0.0) * scale
        v = tl.where(ok, v, float("-inf"))
        mx = tl.maximum(mx, tl.max(v, 0))
    sm = tl.zeros((), tl.float32)
    for j in range(tl.cdiv(Span, BLOCK)):
        n = j * BLOCK + tl.arange(0, BLOCK)
        ok = n < Span
        if CAUSAL:
            ok = ok & (n <= qpos)
        v = tl.load(Scores + base + n, n < Span, 0.0) * scale
        sm += tl.sum(tl.where(ok, tl.exp(v - mx), 0.0), 0)
    out_row = StartRow + r
    tl.store(Lse + out_row * H + h, mx + tl.log(sm))
    sm_safe = tl.where(sm > 0.0, sm, 1.0)
    for j in range(tl.cdiv(Span, BLOCK)):
        n = j * BLOCK + tl.arange(0, BLOCK)
        ok = n < Span
        if CAUSAL:
            ok = ok & (n <= qpos)
        v = tl.load(Scores + base + n, n < Span, 0.0) * scale
        e = tl.where(ok, tl.exp(v - mx) / sm_safe, 0.0)
        tl.store(Prob + base + n, e, n < Span)


def mla_varlen_fwd(q, k_nope, k_pe, v, cu_seqlens, is_causal=True, sm_scale=None):
    qc = q.contiguous()
    kn = k_nope.contiguous()
    kp = k_pe.contiguous()
    vc = v.contiguous()
    t_q, h, dk = qc.shape
    dv = vc.shape[-1]
    scale = float(dk) ** -0.5 if sm_scale is None else float(sm_scale)
    out = torch.empty((t_q, h, dv), dtype=qc.dtype, device=qc.device)
    lse = torch.empty((t_q, h), dtype=torch.float32, device=qc.device)
    bounds = cu_seqlens.cpu().tolist()
    block = 1024
    for start, end in zip(bounds[:-1], bounds[1:]):
        span = int(end) - int(start)
        if span <= 0:
            continue
        ks = kn[start:end]
        kp_s = kp[start:end].unsqueeze(1).expand(-1, h, -1)
        key = torch.cat([ks, kp_s], dim=-1).contiguous()  # [span, H, DK] T
        val = vc[start:end].contiguous()
        key_h = key.permute(1, 0, 2).contiguous()  # [H, span, DK]
        val_t = val.permute(1, 0, 2).contiguous().transpose(1, 2).contiguous()  # [H, DV, span]
        # Cap score-slab memory at ~128 MiB
        cap = 128 * 1024 * 1024
        r_slab = max(1, min(span, cap // max(1, h * span * 4)))
        for r0 in range(0, span, r_slab):
            r1 = min(r0 + r_slab, span)
            m_act = r1 - r0
            q_blk = qc[start + r0:start + r1].permute(1, 0, 2).contiguous()  # [H, m, DK]
            scores = bmm(q_blk, key_h, torch.float32)  # [H, m, span] fp32
            probs = torch.empty((h, m_act, span), dtype=qc.dtype, device=qc.device)
            # only the last row offset of the slab matters for causal masking:
            # reference compares key pos within sequence <= query pos.
            # We pass StartRow = 0 and compute qpos = r0 + local_r via shifting;
            # handled by kernel below through qpos offset parameter? use wrapper offset:
            _mla_vlen_softmax[(h * m_act,)](
                scores, probs, lse, span, m_act, h, start + r0, r0, scale,
                bool(is_causal), block)
            o_blk = bmm(probs.contiguous(), val_t, torch.float32)  # [H, m, DV]
            o_blk = o_blk.permute(1, 0, 2).contiguous().to(qc.dtype)
            out[start + r0:start + r1] = o_blk
    return out, lse
