"""SSD chunk scan forward (history + causal intra-chunk paths)."""
import torch
import triton
from linear import bmm


def ssd_chunk_scan(x, cb, dA_cumsum, C, prev_states, dt, n_groups=None):
    xc = x.contiguous()
    cbc = cb.contiguous()
    dac = dA_cumsum.contiguous()
    cc = C.contiguous()
    ps = prev_states.contiguous()
    dtc = dt.contiguous()
    b, s_len, h, p = xc.shape
    nc = cbc.shape[1]
    q = cbc.shape[3]
    g = cc.shape[2] if n_groups is None else int(n_groups)
    hpg = h // g
    out = torch.empty((b, s_len, h, p), dtype=torch.float32, device=xc.device)
    mask = torch.tril(torch.ones((q, q), dtype=torch.bool, device=xc.device)).unsqueeze(0)
    for bi in range(b):
        for ci in range(nc):
            x_blk = xc[bi, ci * q:(ci + 1) * q]
            c_blk = cc[bi, ci * q:(ci + 1) * q].permute(1, 0, 2).contiguous()
            m_blk = c_blk.repeat_interleave(hpg, dim=0).float()
            off = bmm(m_blk, ps[bi, ci], torch.float32)
            da = dac[bi, :, ci, :].contiguous()
            off = off * torch.exp(da).unsqueeze(-1)
            cb_h = cbc[bi, ci].float().repeat_interleave(hpg, dim=0)
            decay = torch.exp(da.unsqueeze(-1) - da.unsqueeze(-2))
            lcb = torch.where(mask, cb_h * decay, torch.zeros_like(cb_h))
            lcb = lcb * dtc[bi, :, ci, :].float().unsqueeze(1)
            x_t = x_blk.permute(1, 0, 2).contiguous().transpose(1, 2).contiguous().float()
            diag = bmm(lcb.contiguous(), x_t, torch.float32)
            y_blk = off + diag
            out[bi, ci * q:(ci + 1) * q] = y_blk.permute(1, 0, 2).contiguous()
    return out


def mamba2_fwd(x, dt, A, B_in, C_in, dt_bias=None, initial_states=None,
               chunk_size=256, dt_softplus=True):
    from linear import bmm
    from ssd_ops import _tril_mask, chunk_cumsum
    xc = x.contiguous()
    dtc = dt.contiguous()
    ac = A.contiguous()
    bc = B_in.contiguous()
    cc = C_in.contiguous()
    b, s_len, h, p = xc.shape
    g = bc.shape[2]
    n_state = bc.shape[3]
    q = int(chunk_size)
    nc = s_len // q
    hpg = h // g
    dt_out, da = chunk_cumsum(dtc, ac, dt_bias, q, torch.float32, dt_softplus, 0.0, float("inf"))
    # cb = tril(C @ B^T) per chunk and group, in fp32
    cg = cc.float().reshape(b, nc, q, g, n_state).permute(0, 1, 3, 2, 4).reshape(b * nc * g, q, n_state).contiguous()
    bg = bc.float().reshape(b, nc, q, g, n_state).permute(0, 1, 3, 2, 4).reshape(b * nc * g, q, n_state).contiguous()
    cb = bmm(cg, bg, torch.float32)
    _tril_mask[(b * nc * g, q)](cb, q, triton.next_power_of_2(q))
    cb = cb.reshape(b, nc, g, q, q)
    # chunk states
    decay = torch.exp(da[:, :, :, -1:] - da)
    decay_c = decay.permute(0, 2, 3, 1)
    dt_c = dt_out.permute(0, 2, 3, 1)
    x_c = xc.float().reshape(b, nc, q, h, p)
    b_heads = bc.float().reshape(b, nc, q, g, n_state).repeat_interleave(hpg, dim=3)
    wx = x_c * (decay_c * dt_c).unsqueeze(-1)
    a_mat = wx.permute(0, 1, 3, 4, 2).contiguous().reshape(b * nc * h, p, q)
    b_mat = b_heads.permute(0, 1, 3, 4, 2).contiguous().reshape(b * nc * h, n_state, q)
    chunk_states = bmm(a_mat, b_mat, torch.float32).reshape(b, nc, h, p, n_state)
    exp_last = torch.exp(da[:, :, :, -1])
    if initial_states is not None:
        st = initial_states.float().contiguous().clone()
    else:
        st = torch.zeros((b, h, p, n_state), dtype=torch.float32, device=xc.device)
    prevs = []
    for ci in range(nc):
        prevs.append(st.unsqueeze(1))
        st = exp_last[:, :, ci].view(b, h, 1, 1) * st + chunk_states[:, ci]
    prev_states = torch.cat(prevs, dim=1)
    y = ssd_chunk_scan(xc, cb, da, cc, prev_states, dt_out, g)
    return y, st
