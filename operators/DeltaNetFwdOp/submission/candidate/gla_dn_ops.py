"""Inference GLA and DeltaNet forward (dense prefill, packed varlen, decode)."""
import torch
import triton
import triton.language as tl
from linear import bmm
from chunk_ops import gla_chunk_fwd, _dn_solve
from recurrent_ops import _gla_recurrent
from ssd_ops import _tril_mask


@triton.jit
def _dn_recurrent_scaled(Q, K, V, Beta, State, O, NewS, H, DK, DV, scale,
                         BLOCK: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    base = b * H + h
    j = tl.arange(0, BLOCK)
    m = j < DV
    vvec = tl.load(V + base * DV + j, m, 0).to(tl.float32)
    beta = tl.load(Beta + base).to(tl.float32)
    old = tl.zeros((BLOCK,), tl.float32)
    for i in range(DK):
        ki = tl.load(K + base * DK + i).to(tl.float32)
        srow = tl.load(State + (base * DK + i) * DV + j, m, 0).to(tl.float32)
        old += ki * srow
    vnew = beta * (vvec - old)
    ovec = tl.zeros((BLOCK,), tl.float32)
    for i in range(DK):
        qi = tl.load(Q + base * DK + i).to(tl.float32) * scale
        ki = tl.load(K + base * DK + i).to(tl.float32)
        srow = tl.load(State + (base * DK + i) * DV + j, m, 0).to(tl.float32)
        ns = srow + ki * vnew
        tl.store(NewS + (base * DK + i) * DV + j, ns, m)
        ovec += qi * ns
    tl.store(O + base * DV + j, ovec, m)


def _bounds(cu_seqlens, cu_seqlens_cpu):
    if cu_seqlens is None and cu_seqlens_cpu is None:
        return None
    t = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
    return [int(x) for x in t.cpu().tolist()]


def _gla_decode(q, k, v, g, state, scale):
    b, h, dk = q.shape
    dv = v.shape[-1]
    out = torch.empty((b, h, dv), dtype=q.dtype, device=q.device)
    ns = torch.empty_like(state, dtype=torch.float32)
    block = triton.next_power_of_2(dv)
    _gla_recurrent[(b, h)](q.contiguous(), k.contiguous(), v.contiguous(),
                           g.contiguous(), state.contiguous(), out, ns,
                           h, dk, dv, float(scale), block)
    return out, ns


def gla_fwd(q, k, v, g, initial_state=None, cu_seqlens=None, cu_seqlens_cpu=None,
            scale=None):
    qf = q.contiguous()
    kf = k.contiguous()
    vf = v.contiguous()
    gf = g.contiguous()
    b, s_len, h, dk = qf.shape
    dv = vf.shape[-1]
    sc = float(dk) ** -0.5 if scale is None else float(scale)
    bounds = _bounds(cu_seqlens, cu_seqlens_cpu)
    if bounds is None:
        if s_len == 1:
            st = (initial_state.float().contiguous() if initial_state is not None
                  else torch.zeros((b, h, dk, dv), dtype=torch.float32, device=q.device))
            o0, ns = _gla_decode(qf[:, 0], kf[:, 0], vf[:, 0], gf[:, 0], st, sc)
            return o0.unsqueeze(1).contiguous(), ns
        pad = (-s_len) % 64
        if pad:
            qp = torch.cat([qf, qf.new_zeros((b, pad, h, dk))], dim=1)
            kp = torch.cat([kf, kf.new_zeros((b, pad, h, dk))], dim=1)
            gp = torch.cat([gf, gf.new_zeros((b, pad, h, dk))], dim=1)
            vp = torch.cat([vf, vf.new_zeros((b, pad, h, dv))], dim=1)
        else:
            qp, kp, vp, gp = qf, kf, vf, gf
        st = initial_state.float().contiguous() if initial_state is not None else None
        o, hst = gla_chunk_fwd(qp, kp, vp, gp, initial_state=st, chunk_size=64, scale=sc)
        return o[:, :s_len].contiguous(), hst.float()
    n = len(bounds) - 1
    out = torch.empty_like(vf)
    fs = torch.empty((n, h, dk, dv), dtype=torch.float32, device=q.device)
    for i in range(n):
        qs, qe = bounds[i], bounds[i + 1]
        length = qe - qs
        init = (initial_state.float()[i:i + 1].contiguous() if initial_state is not None
                else torch.zeros((1, h, dk, dv), dtype=torch.float32, device=q.device))
        if length <= 0:
            fs[i] = init[0]
            continue
        if length == 1:
            o0, ns = _gla_decode(qf[0, qs:qe], kf[0, qs:qe], vf[0, qs:qe],
                                 gf[0, qs:qe], init, sc)
            out[0, qs:qe] = o0
            fs[i] = ns[0]
            continue
        pad = (-length) % 64
        qs_ = qf[0, qs:qe].unsqueeze(0)
        ks_ = kf[0, qs:qe].unsqueeze(0)
        vs_ = vf[0, qs:qe].unsqueeze(0)
        gs_ = gf[0, qs:qe].unsqueeze(0)
        if pad:
            qs_ = torch.cat([qs_, qs_.new_zeros((1, pad, h, dk))], dim=1)
            ks_ = torch.cat([ks_, ks_.new_zeros((1, pad, h, dk))], dim=1)
            gs_ = torch.cat([gs_, gs_.new_zeros((1, pad, h, dk))], dim=1)
            vs_ = torch.cat([vs_, vs_.new_zeros((1, pad, h, dv))], dim=1)
        o, hst = gla_chunk_fwd(qs_, ks_, vs_, gs_, initial_state=init,
                               chunk_size=64, scale=sc)
        out[0, qs:qe] = o[0, :length]
        fs[i] = hst[0]
    return out.contiguous(), fs


def _dn_decode(q, k, v, beta, state, scale):
    b, h, dk = q.shape
    dv = v.shape[-1]
    out = torch.empty((b, h, dv), dtype=q.dtype, device=q.device)
    ns = torch.empty_like(state, dtype=torch.float32)
    block = triton.next_power_of_2(dv)
    _dn_recurrent_scaled[(b, h)](q.contiguous(), k.contiguous(), v.contiguous(),
                                 beta.contiguous(), state.contiguous(), out, ns,
                                 h, dk, dv, float(scale), block)
    return out, ns


def _dn_l2norm(x):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype).contiguous()


def _dn_chunk_state(qn, kn, v, beta, initial_state, scale, bc=64):
    b, s_len, h, dk = qn.shape
    dv = v.shape[-1]
    nc = s_len // bc
    bh = b * h
    nch = bh * nc
    qf = qn.float() * scale
    kf = kn.float()
    vf = v.float()
    bf = beta.float()
    q_l = qf.permute(0, 2, 1, 3).contiguous()
    k_l = kf.permute(0, 2, 1, 3).contiguous()
    v_l = vf.permute(0, 2, 1, 3).contiguous()
    b_l = bf.permute(0, 2, 1).contiguous()
    kb = k_l.reshape(nch, bc, dk)
    vb = v_l.reshape(nch, bc, dv)
    betb = b_l.reshape(nch, bc)
    gram = bmm(kb, kb, torch.float32)
    w = torch.empty((nch, bc, dk), dtype=torch.float32, device=qn.device)
    u = torch.empty((nch, bc, dv), dtype=torch.float32, device=qn.device)
    _dn_solve[(nch, triton.cdiv(dk, triton.next_power_of_2(dk)))](
        kb, betb, gram, w, dk, bc, triton.next_power_of_2(dk))
    _dn_solve[(nch, triton.cdiv(dv, triton.next_power_of_2(dv)))](
        vb, betb, gram, u, dv, bc, triton.next_power_of_2(dv))
    q4 = q_l.reshape(b, h, nc, bc, dk)
    k4 = k_l.reshape(b, h, nc, bc, dk)
    w4 = w.reshape(b, h, nc, bc, dk)
    u4 = u.reshape(b, h, nc, bc, dv)
    hst = (initial_state.float().contiguous().clone() if initial_state is not None
           else torch.zeros((b, h, dk, dv), dtype=torch.float32, device=qn.device))
    outs = []
    block_c = triton.next_power_of_2(bc)
    for ci in range(nc):
        q_b = q4[:, :, ci].contiguous().reshape(bh, bc, dk)
        k_b = k4[:, :, ci].contiguous().reshape(bh, bc, dk)
        w_b = w4[:, :, ci].contiguous().reshape(bh, bc, dk)
        u_b = u4[:, :, ci].contiguous().reshape(bh, bc, dv)
        hT = hst.reshape(bh, dk, dv).transpose(1, 2).contiguous()
        v_new = (u_b - bmm(w_b, hT, torch.float32)).contiguous()
        o_part = bmm(q_b, hT, torch.float32)
        attn = bmm(q_b, k_b, torch.float32)
        _tril_mask[(bh, bc)](attn, bc, block_c)
        vnewT = v_new.transpose(1, 2).contiguous()
        o_intra = bmm(attn.contiguous(), vnewT, torch.float32)
        outs.append(o_part + o_intra)
        hU = bmm(k_b.transpose(1, 2).contiguous(), vnewT, torch.float32)
        hst = (hst.reshape(bh, dk, dv) + hU).reshape(b, h, dk, dv)
    o = torch.cat(outs, dim=1).reshape(b, h, s_len, dv).transpose(1, 2).contiguous()
    return o.to(qn.dtype), hst


def deltanet_fwd(q, k, v, beta, initial_state=None, cu_seqlens=None,
                 cu_seqlens_cpu=None, scale=None, use_qk_l2norm_in_kernel=False):
    qf = q.contiguous()
    kf = k.contiguous()
    vf = v.contiguous()
    bf = beta.contiguous()
    b, s_len, h, dk = qf.shape
    dv = vf.shape[-1]
    sc = float(dk) ** -0.5 if scale is None else float(scale)
    if use_qk_l2norm_in_kernel:
        qn = _dn_l2norm(qf)
        kn = _dn_l2norm(kf)
    else:
        qn, kn = qf, kf
    bounds = _bounds(cu_seqlens, cu_seqlens_cpu)
    if bounds is None:
        state = (initial_state.float().contiguous() if initial_state is not None
                 else torch.zeros((b, h, dk, dv), dtype=torch.float32, device=q.device))
        if s_len == 1:
            o0, ns = _dn_decode(qn[:, 0], kn[:, 0], vf[:, 0], bf[:, 0], state, sc)
            return o0.unsqueeze(1).contiguous(), ns
        pad = (-s_len) % 64
        if pad:
            qp = torch.cat([qn, qn.new_zeros((b, pad, h, dk))], dim=1)
            kp = torch.cat([kn, kn.new_zeros((b, pad, h, dk))], dim=1)
            vp = torch.cat([vf, vf.new_zeros((b, pad, h, dv))], dim=1)
            bp = torch.cat([bf, bf.new_zeros((b, pad, h))], dim=1)
        else:
            qp, kp, vp, bp = qn, kn, vf, bf
        o, hst = _dn_chunk_state(qp, kp, vp, bp, state, sc)
        return o[:, :s_len].contiguous(), hst
    n = len(bounds) - 1
    out = torch.empty_like(vf)
    fs = torch.empty((n, h, dk, dv), dtype=torch.float32, device=q.device)
    for i in range(n):
        qs, qe = bounds[i], bounds[i + 1]
        length = qe - qs
        init = (initial_state.float()[i:i + 1].contiguous() if initial_state is not None
                else torch.zeros((1, h, dk, dv), dtype=torch.float32, device=q.device))
        if length <= 0:
            fs[i] = init[0]
            continue
        if length == 1:
            o0, ns = _dn_decode(qn[0, qs:qe], kn[0, qs:qe], vf[0, qs:qe],
                                bf[0, qs:qe], init, sc)
            out[0, qs:qe] = o0
            fs[i] = ns[0]
            continue
        pad = (-length) % 64
        qs_ = qn[0, qs:qe].unsqueeze(0)
        ks_ = kn[0, qs:qe].unsqueeze(0)
        vs_ = vf[0, qs:qe].unsqueeze(0)
        bs_ = bf[0, qs:qe].unsqueeze(0)
        if pad:
            qs_ = torch.cat([qs_, qs_.new_zeros((1, pad, h, dk))], dim=1)
            ks_ = torch.cat([ks_, ks_.new_zeros((1, pad, h, dk))], dim=1)
            vs_ = torch.cat([vs_, vs_.new_zeros((1, pad, h, dv))], dim=1)
            bs_ = torch.cat([bs_, bs_.new_zeros((1, pad, h))], dim=1)
        o, hst = _dn_chunk_state(qs_, ks_, vs_, bs_, init, sc)
        out[0, qs:qe] = o[0, :length]
        fs[i] = hst[0]
    return out.contiguous(), fs
