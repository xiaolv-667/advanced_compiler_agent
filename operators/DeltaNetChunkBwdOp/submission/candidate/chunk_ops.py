"""Chunked GLA and DeltaNet forward passes (batched over chunks via fp32 bmm)."""
import torch
import triton
import triton.language as tl
from linear import bmm
from ssd_ops import _tril_mask


@triton.jit
def _gla_cumsum(G, GC, T, NC, K, BC, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    bh = pid // NC
    nc = pid - bh * NC
    k = tl.arange(0, BLOCK)
    m = k < K
    run = tl.zeros((BLOCK,), tl.float32)
    base = (bh * T + nc * BC) * K
    for t in range(BC):
        off = base + t * K + k
        gv = tl.load(G + off, m, 0.0).to(tl.float32)
        run += gv
        tl.store(GC + off, run, m)


@triton.jit
def _dn_solve(Rhs, Beta, Gram, Out, D, BC, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    md = d < D
    for i in range(BC):
        acc = tl.zeros((BLOCK,), tl.float32)
        rowg = r * BC * BC + i * BC
        for j in range(BC):
            coeff = tl.load(Gram + rowg + j)
            coeff = tl.where(j < i, coeff, 0.0)
            wj = tl.load(Out + (r * BC + j) * D + d, (j < i) & md, 0.0)
            acc += coeff * wj
        rv = tl.load(Rhs + (r * BC + i) * D + d, md, 0.0)
        beta = tl.load(Beta + r * BC + i)
        tl.store(Out + (r * BC + i) * D + d, beta * (rv - acc), md)


def gla_chunk_fwd(q, k, v, g, initial_state=None, chunk_size=64, scale=None):
    ql = q.contiguous().float()
    kl = k.contiguous().float()
    vl = v.contiguous().float()
    gl = g.contiguous().float()
    b, t_len, h, dk = ql.shape
    dv = vl.shape[-1]
    bc = int(chunk_size)
    nc = t_len // bc
    bh = b * h
    q_l = ql.permute(0, 2, 1, 3).contiguous()
    k_l = kl.permute(0, 2, 1, 3).contiguous()
    v_l = vl.permute(0, 2, 1, 3).contiguous()
    g_l = gl.permute(0, 2, 1, 3).contiguous()
    gcum = torch.empty((b, h, t_len, dk), dtype=torch.float32, device=q.device)
    _gla_cumsum[(bh * nc,)](g_l, gcum, t_len, nc, dk, bc, triton.next_power_of_2(dk))
    if initial_state is not None:
        hst = initial_state.float().contiguous().clone()
    else:
        hst = torch.zeros((b, h, dk, dv), dtype=torch.float32, device=q.device)
    sc = float(dk) ** -0.5 if scale is None else float(scale)
    outs = []
    block_c = triton.next_power_of_2(bc)
    for nc_i in range(nc):
        sl = slice(nc_i * bc, (nc_i + 1) * bc)
        q_b = q_l[:, :, sl, :].contiguous().reshape(bh, bc, dk)
        k_b = k_l[:, :, sl, :].contiguous().reshape(bh, bc, dk)
        v_b = v_l[:, :, sl, :].contiguous().reshape(bh, bc, dv)
        gc_b = gcum[:, :, sl, :].contiguous().reshape(bh, bc, dk)
        glast = gcum[:, :, (nc_i + 1) * bc - 1, :].reshape(bh, dk)
        qg = (q_b * sc * torch.exp(gc_b)).contiguous()
        kg = (k_b * torch.exp(-gc_b)).contiguous()
        a = bmm(qg, kg, torch.float32)
        _tril_mask[(bh, bc)](a, bc, block_c)
        vT = v_b.transpose(1, 2).contiguous()
        o_intra = bmm(a.contiguous(), vT, torch.float32)
        hT = hst.reshape(bh, dk, dv).transpose(1, 2).contiguous()
        o_inter = bmm(qg, hT, torch.float32)
        outs.append(o_inter + o_intra)
        decay = torch.exp(glast)
        k_adj = (k_b * torch.exp(glast.unsqueeze(1) - gc_b)).contiguous()
        U = bmm(k_adj.transpose(1, 2).contiguous(), vT, torch.float32)
        hst = (hst.reshape(bh, dk, dv) * decay.unsqueeze(-1) + U).reshape(b, h, dk, dv)
    o = torch.cat(outs, dim=1).reshape(b, h, t_len, dv).permute(0, 2, 1, 3).contiguous()
    return o.to(q.dtype), hst


def deltanet_chunk_fwd(q, k, v, beta, chunk_size=64):
    qf = q.contiguous().float()
    kf = k.contiguous().float()
    vf = v.contiguous().float()
    betf = beta.contiguous().float()
    b, h, s_len, dk = qf.shape
    dv = vf.shape[-1]
    bc = int(chunk_size)
    nc = s_len // bc
    bh = b * h
    nch = bh * nc
    kb = kf.reshape(nch, bc, dk)
    vb = vf.reshape(nch, bc, dv)
    betb = betf.reshape(nch, bc)
    gram = bmm(kb, kb, torch.float32)
    w = torch.empty((nch, bc, dk), dtype=torch.float32, device=q.device)
    u = torch.empty((nch, bc, dv), dtype=torch.float32, device=q.device)
    _dn_solve[(nch, triton.cdiv(dk, triton.next_power_of_2(dk)))](
        kb, betb, gram, w, dk, bc, triton.next_power_of_2(dk))
    _dn_solve[(nch, triton.cdiv(dv, triton.next_power_of_2(dv)))](
        vb, betb, gram, u, dv, bc, triton.next_power_of_2(dv))
    q4 = qf.reshape(b, h, nc, bc, dk)
    k4 = kf.reshape(b, h, nc, bc, dk)
    w4 = w.reshape(b, h, nc, bc, dk)
    u4 = u.reshape(b, h, nc, bc, dv)
    hst = torch.zeros((b, h, dk, dv), dtype=torch.float32, device=q.device)
    outs = []
    block_c = triton.next_power_of_2(bc)
    for nc_i in range(nc):
        q_b = q4[:, :, nc_i].contiguous().reshape(bh, bc, dk)
        k_b = k4[:, :, nc_i].contiguous().reshape(bh, bc, dk)
        u_b = u4[:, :, nc_i].contiguous().reshape(bh, bc, dv)
        w_b = w4[:, :, nc_i].contiguous().reshape(bh, bc, dk)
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
    o = torch.cat(outs, dim=1).reshape(b, h, s_len, dv)
    return o.to(q.dtype)


@triton.jit
def _dn_inv(Gram, Beta, Out, BC, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    md = d < BC
    for i in range(BC):
        acc = tl.zeros((BLOCK,), tl.float32)
        rowg = r * BC * BC + i * BC
        bi = tl.load(Beta + r * BC + i)
        for j in range(BC):
            coeff = tl.load(Gram + rowg + j)
            coeff = tl.where(j < i, bi * coeff, 0.0)
            xj = tl.load(Out + (r * BC + j) * BC + d, (j < i) & md, 0.0)
            acc += coeff * xj
        rhs = tl.where(d == i, 1.0, 0.0)
        tl.store(Out + (r * BC + i) * BC + d, rhs - acc, md)


def deltanet_chunk_bwd(do, q, k, v, beta, _S=None, _Aw=None, _Au=None, _w=None, _u=None,
                       chunk_size=64):
    qf = q.contiguous().float()
    kf = k.contiguous().float()
    vf = v.contiguous().float()
    betf = beta.contiguous().float()
    dof = do.contiguous().float()
    b, h, s_len, dk = qf.shape
    dv = vf.shape[-1]
    bc = int(chunk_size)
    nc = s_len // bc
    bh = b * h
    nch = bh * nc
    Q4 = qf.reshape(b, h, nc, bc, dk)
    K4 = kf.reshape(b, h, nc, bc, dk)
    V4 = vf.reshape(b, h, nc, bc, dv)
    DO4 = dof.reshape(b, h, nc, bc, dv)
    B4 = betf.reshape(b, h, nc, bc)
    Qb = Q4.reshape(nch, bc, dk)
    Kb = K4.reshape(nch, bc, dk)
    Vb = V4.reshape(nch, bc, dv)
    Beb = B4.reshape(nch, bc).contiguous()
    gram = bmm(Kb, Kb, torch.float32)
    ainv = torch.empty((nch, bc, bc), dtype=torch.float32, device=q.device)
    bcp = triton.next_power_of_2(bc)
    _dn_inv[(nch, triton.cdiv(bc, bcp))](gram, Beb, ainv, bc, bcp)
    wm = bmm(ainv.contiguous(), (Kb * Beb[:, :, None]).contiguous().transpose(1, 2).contiguous(),
             torch.float32)
    um = bmm(ainv.contiguous(), (Vb * Beb[:, :, None]).contiguous().transpose(1, 2).contiguous(),
             torch.float32)
    w4 = wm.reshape(b, h, nc, bc, dk)
    u4 = um.reshape(b, h, nc, bc, dv)
    hstates = []
    vnews = []
    hst = torch.zeros((b, h, dk, dv), dtype=torch.float32, device=q.device)
    for c in range(nc):
        hstates.append(hst)
        qc = Q4[:, :, c].contiguous().reshape(bh, bc, dk)
        kc = K4[:, :, c].contiguous().reshape(bh, bc, dk)
        wc = w4[:, :, c].contiguous().reshape(bh, bc, dk)
        uc = u4[:, :, c].contiguous().reshape(bh, bc, dv)
        h_flat = hst.reshape(bh, dk, dv)
        wh = bmm(wc, h_flat.transpose(1, 2).contiguous(), torch.float32)
        vnew = (uc - wh).contiguous()
        vnews.append(vnew)
        attn = bmm(qc, kc, torch.float32)
        _tril_mask[(bh, bc)](attn, bc, bcp)
        hU = bmm(kc.transpose(1, 2).contiguous(), vnew.transpose(1, 2).contiguous(),
                 torch.float32).reshape(b, h, dk, dv)
        hst = hst + hU
    dh = torch.zeros_like(hst)
    DQ4 = torch.empty((b, h, nc, bc, dk), dtype=torch.float32, device=q.device)
    DKd4 = torch.empty((b, h, nc, bc, dk), dtype=torch.float32, device=q.device)
    DW4 = torch.empty((b, h, nc, bc, dk), dtype=torch.float32, device=q.device)
    DU4 = torch.empty((b, h, nc, bc, dv), dtype=torch.float32, device=q.device)
    for c in range(nc - 1, -1, -1):
        do_c = DO4[:, :, c].contiguous().reshape(bh, bc, dv)
        qc = Q4[:, :, c].contiguous().reshape(bh, bc, dk)
        kc = K4[:, :, c].contiguous().reshape(bh, bc, dk)
        wc = w4[:, :, c].contiguous().reshape(bh, bc, dk)
        vnew = vnews[c]
        h_flat = hstates[c].reshape(bh, dk, dv)
        dh_flat = dh.reshape(bh, dk, dv)
        doT = do_c.transpose(1, 2).contiguous()
        dq_c = bmm(do_c, h_flat, torch.float32)
        dh_opart = bmm(qc.transpose(1, 2).contiguous(), doT, torch.float32)
        attn = bmm(qc, kc, torch.float32)
        _tril_mask[(bh, bc)](attn, bc, bcp)
        d_attn = bmm(do_c, vnew, torch.float32)
        _tril_mask[(bh, bc)](d_attn, bc, bcp)
        dvnew = bmm(attn.transpose(1, 2).contiguous(), doT, torch.float32)
        dq_c = dq_c + bmm(d_attn, kc.transpose(1, 2).contiguous(), torch.float32)
        dk_c = bmm(d_attn.transpose(1, 2).contiguous(), qc.transpose(1, 2).contiguous(),
                   torch.float32)
        dk_c = dk_c + bmm(vnew, dh_flat, torch.float32)
        dvnew = dvnew + bmm(kc, dh_flat.transpose(1, 2).contiguous(), torch.float32)
        DW4[:, :, c] = (-bmm(dvnew, h_flat, torch.float32)).reshape(b, h, bc, dk)
        DU4[:, :, c] = dvnew.reshape(b, h, bc, dv)
        dh_w = bmm(wc.transpose(1, 2).contiguous(), dvnew.transpose(1, 2).contiguous(),
                   torch.float32)
        dh = (dh_flat + dh_opart - dh_w).reshape(b, h, dk, dv)
        DQ4[:, :, c] = dq_c.reshape(b, h, bc, dk)
        DKd4[:, :, c] = dk_c.reshape(b, h, bc, dk)
    DWb = DW4.reshape(nch, bc, dk)
    DUb = DU4.reshape(nch, bc, dv)
    dRw = bmm(ainv.transpose(1, 2).contiguous(), DWb.transpose(1, 2).contiguous(), torch.float32)
    dRu = bmm(ainv.transpose(1, 2).contiguous(), DUb.transpose(1, 2).contiguous(), torch.float32)
    dA = -(bmm(dRw, wm, torch.float32) + bmm(dRu, um, torch.float32))
    row = torch.arange(bc, device=q.device)[:, None]
    col = torch.arange(bc, device=q.device)[None, :]
    lower = (row > col)[None]
    dM = torch.where(lower, dA, torch.zeros_like(dA))
    dbeta_M = (dM * gram).sum(-1)
    dGram = dM * Beb[:, :, None]
    dKb_gram = (bmm(dGram, Kb.transpose(1, 2).contiguous(), torch.float32)
                + bmm(dGram.transpose(1, 2).contiguous(), Kb.transpose(1, 2).contiguous(),
                      torch.float32))
    dKb_R = dRw * Beb[:, :, None]
    dbeta_R = (dRw * Kb).sum(-1)
    dVb = dRu * Beb[:, :, None]
    dbeta_u = (dRu * Vb).sum(-1)
    dbeta = (dbeta_M + dbeta_R + dbeta_u).reshape(b, h, s_len)
    dKall = (dKb_R + dKb_gram + DKd4.reshape(nch, bc, dk)).reshape(b, h, s_len, dk)
    dQall = DQ4.reshape(b, h, s_len, dk)
    dVall = dVb.reshape(b, h, s_len, dv)
    return dQall.to(q.dtype), dKall.to(q.dtype), dVall.to(q.dtype), dbeta.to(q.dtype)


def gla_chunk_bwd(q, k, v, g, h, do, dht, chunk_size=64, scale=None,
                  has_initial_state=False):
    qf = q.contiguous().float()
    kf = k.contiguous().float()
    vf = v.contiguous().float()
    gf = g.contiguous().float()
    dof = do.contiguous().float()
    b, t_len, hh, dk = qf.shape
    dv = vf.shape[-1]
    bc = int(chunk_size)
    nc = t_len // bc
    bh = b * hh
    q_l = qf.permute(0, 2, 1, 3).contiguous()
    k_l = kf.permute(0, 2, 1, 3).contiguous()
    v_l = vf.permute(0, 2, 1, 3).contiguous()
    g_l = gf.permute(0, 2, 1, 3).contiguous()
    do_l = dof.permute(0, 2, 1, 3).contiguous()
    gcum = torch.empty((b, hh, t_len, dk), dtype=torch.float32, device=q.device)
    _gla_cumsum[(bh * nc,)](g_l, gcum, t_len, nc, dk, bc, triton.next_power_of_2(dk))
    sc = float(dk) ** -0.5 if (scale is None or float(scale) <= 0) else float(scale)
    bcp = triton.next_power_of_2(bc)
    hst = h[:, 0].float().contiguous().clone()
    hstates = []
    for c in range(nc):
        hstates.append(hst.reshape(bh, dk, dv))
        sl = slice(c * bc, (c + 1) * bc)
        gc_b = gcum[:, :, sl, :].contiguous().reshape(bh, bc, dk)
        kc = k_l[:, :, sl, :].contiguous().reshape(bh, bc, dk)
        vc = v_l[:, :, sl, :].contiguous().reshape(bh, bc, dv)
        glast = gcum[:, :, (c + 1) * bc - 1, :].reshape(bh, dk)
        k_adj = (kc * torch.exp(glast.unsqueeze(1) - gc_b)).contiguous()
        decay = torch.exp(glast)
        U = bmm(k_adj.transpose(1, 2).contiguous(), vc.transpose(1, 2).contiguous(),
                torch.float32)
        hst = (hst.reshape(bh, dk, dv) * decay.unsqueeze(-1) + U).reshape(b, hh, dk, dv)
    dh = dht.float().contiguous().reshape(bh, dk, dv)
    dq_all = torch.empty_like(q_l)
    dk_all = torch.empty_like(k_l)
    dv_all = torch.empty_like(v_l)
    dg_all = torch.empty_like(g_l)
    for c in range(nc - 1, -1, -1):
        sl = slice(c * bc, (c + 1) * bc)
        qraw = q_l[:, :, sl, :].contiguous().reshape(bh, bc, dk)
        kc = k_l[:, :, sl, :].contiguous().reshape(bh, bc, dk)
        vc = v_l[:, :, sl, :].contiguous().reshape(bh, bc, dv)
        do_c = do_l[:, :, sl, :].contiguous().reshape(bh, bc, dv)
        gc_b = gcum[:, :, sl, :].contiguous().reshape(bh, bc, dk)
        glast = gcum[:, :, (c + 1) * bc - 1, :].reshape(bh, dk)
        h_b = hstates[c]
        exp_gc = torch.exp(gc_b)
        exp_neg = torch.exp(-gc_b)
        exp_last = torch.exp(glast)
        exp_diff = torch.exp(glast.unsqueeze(1) - gc_b)
        q_scaled = qraw * sc
        qg = (q_scaled * exp_gc).contiguous()
        kg = (kc * exp_neg).contiguous()
        k_adj = (kc * exp_diff).contiguous()
        a_mat = bmm(qg, kg, torch.float32)
        _tril_mask[(bh, bc)](a_mat, bc, bcp)
        d_attn = bmm(do_c, vc, torch.float32)
        _tril_mask[(bh, bc)](d_attn, bc, bcp)
        dv_intra = bmm(a_mat.transpose(1, 2).contiguous(), do_c.transpose(1, 2).contiguous(),
                       torch.float32)
        dqg = bmm(d_attn, kg.transpose(1, 2).contiguous(), torch.float32)
        dqg = dqg + bmm(do_c, h_b, torch.float32)
        dkg = bmm(d_attn.transpose(1, 2).contiguous(), qg.transpose(1, 2).contiguous(),
                  torch.float32)
        dh_inter = bmm(qg.transpose(1, 2).contiguous(), do_c.transpose(1, 2).contiguous(),
                       torch.float32)
        dh_scaled = dh * exp_last.unsqueeze(-1)
        dk_adj = bmm(vc, dh, torch.float32)
        dv_h = bmm(k_adj, dh.transpose(1, 2).contiguous(), torch.float32)
        d_glast = (h_b * dh_scaled).sum(-1) + (dk_adj * k_adj).sum(dim=1)
        d_gc = dqg * qg - dkg * kg - dk_adj * k_adj
        d_gc[:, bc - 1, :] = d_gc[:, bc - 1, :] + d_glast
        dg_b = torch.flip(torch.cumsum(torch.flip(d_gc, dims=[1]), dim=1), dims=[1])
        dk_b = dkg * exp_neg + dk_adj * exp_diff
        dq_b = (dqg * exp_gc) * sc
        dv_b = dv_intra + dv_h
        dq_all[:, :, sl, :] = dq_b.reshape(b, hh, bc, dk)
        dk_all[:, :, sl, :] = dk_b.reshape(b, hh, bc, dk)
        dv_all[:, :, sl, :] = dv_b.reshape(b, hh, bc, dv)
        dg_all[:, :, sl, :] = dg_b.reshape(b, hh, bc, dk)
        dh = dh_scaled + dh_inter
    return (dq_all.permute(0, 2, 1, 3).contiguous(),
            dk_all.permute(0, 2, 1, 3).contiguous(),
            dv_all.permute(0, 2, 1, 3).contiguous(),
            dg_all.permute(0, 2, 1, 3).contiguous())
