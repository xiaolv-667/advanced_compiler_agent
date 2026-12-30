"""Gated Delta Net forward (delta rule with per-head scalar decay)."""
import torch
import torch.nn.functional as F
import triton
from linear import bmm
from kda_ops import _kda_solve


def gdn_fwd(q, k, v, g, beta, initial_state=None, cu_seqlens=None,
            cu_seqlens_cpu=None, A_log=None, dt_bias=None, scale=None,
            use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
            allow_neg_eigval=False, state_v_first=False, use_gate_in_kernel=False):
    qf = q.contiguous()
    kf = k.contiguous()
    vf = v.contiguous()
    b_sz, s_len, h_q, d_k = qf.shape
    hv = vf.shape[2]
    d_v = vf.shape[3]
    group = hv // h_q
    dtype = torch.float32
    sc = float(d_k) ** -0.5 if scale is None else float(scale)
    gg = g.contiguous()
    if use_gate_in_kernel:
        gg = -torch.exp(A_log.float()) * F.softplus(gg.float() + dt_bias.float())
    bet = beta.contiguous()
    if use_beta_sigmoid_in_kernel:
        bet = torch.sigmoid(bet.float()) * (2.0 if allow_neg_eigval else 1.0)
    if cu_seqlens is None:
        rows = list(range(b_sz))
        starts = [0] * b_sz
        lengths = [s_len] * b_sz
    else:
        bounds = (cu_seqlens if cu_seqlens_cpu is None else cu_seqlens_cpu).cpu().tolist()
        rows = [0] * (len(bounds) - 1)
        starts = [int(x) for x in bounds[:-1]]
        lengths = [int(e) - int(s) for s, e in zip(bounds[:-1], bounds[1:])]
    n_seq = len(lengths)
    order = sorted(range(n_seq), key=lambda si: -lengths[si])
    dev = qf.device
    row_t = torch.tensor([rows[si] for si in order], dtype=torch.long, device=dev)
    start_t = torch.tensor([starts[si] for si in order], dtype=torch.long, device=dev)
    length_t = torch.tensor([lengths[si] for si in order], dtype=torch.long, device=dev)
    order_t = torch.tensor(order, dtype=torch.long, device=dev)
    if initial_state is None:
        state = torch.zeros((n_seq, hv, d_k, d_v), dtype=dtype, device=dev)
    else:
        st = initial_state.float()[order_t]
        if state_v_first:
            st = st.transpose(-1, -2).contiguous()
        state = st.contiguous()
    output = torch.empty_like(vf)
    longest = max(lengths, default=0)
    chunk = 1 if longest <= 1 else 64
    offset = torch.arange(chunk, device=dev)
    inclusive = torch.ones((chunk, chunk), dtype=torch.bool, device=dev).tril()
    strict = inclusive.tril(-1)
    running = n_seq
    lengths_ord = [lengths[si] for si in order]
    for first in range(0, longest, chunk):
        while running > 0 and lengths_ord[running - 1] <= first:
            running -= 1
        r_idx = row_t[:running, None]
        valid = first + offset < length_t[:running, None]
        t_idx = (start_t[:running, None] + first + offset).clamp(max=s_len - 1)
        mask = valid.to(dtype)[..., None]
        q_c = qf[r_idx, t_idx].to(dtype).repeat_interleave(group, dim=2)
        k_c = kf[r_idx, t_idx].to(dtype).repeat_interleave(group, dim=2)
        if use_qk_l2norm_in_kernel:
            q_c = q_c * torch.rsqrt(q_c.square().sum(-1, keepdim=True) + 1e-6)
            k_c = k_c * torch.rsqrt(k_c.square().sum(-1, keepdim=True) + 1e-6)
        live = state[:running]
        if chunk == 1:
            q_t = q_c[:, 0] * sc
            k_t = k_c[:, 0]
            decay = gg[r_idx, t_idx][:, 0].float().exp()
            old_value = torch.einsum("nhkv,nhk->nhv", live, k_t)
            v0 = vf[r_idx, t_idx][:, 0].float()
            b0 = bet[r_idx, t_idx][:, 0].float()
            value = b0.unsqueeze(-1) * (v0 - decay.unsqueeze(-1) * old_value)
            live = decay[..., None, None] * live + k_t.unsqueeze(-1) * value.unsqueeze(-2)
            out = torch.einsum("nhk,nhkv->nhv", q_t, live)[:, None]
        else:
            q_c, k_c = (x.transpose(1, 2) for x in (q_c * sc, k_c * mask[..., None]))
            v_c = (vf[r_idx, t_idx].to(dtype) * mask[..., None]).transpose(1, 2)
            log_decay = (gg[r_idx, t_idx].to(dtype) * mask).transpose(1, 2).cumsum(-1)
            step = (bet[r_idx, t_idx].to(dtype) * mask).transpose(1, 2)
            gap = log_decay[..., :, None] - log_decay[..., None, :]
            bh = running * hv
            qf2 = q_c.contiguous().reshape(bh, chunk, d_k)
            kf2 = k_c.contiguous().reshape(bh, chunk, d_k)
            live2 = live.contiguous().reshape(bh, d_k, d_v)
            live_t = live2.transpose(-1, -2).contiguous()
            kk = bmm(kf2, kf2, torch.float32).reshape(running, hv, chunk, chunk)
            system = step[..., None] * gap.masked_fill(~strict, -torch.inf).exp() * kk
            kl = bmm(kf2, live_t, torch.float32).reshape(running, hv, chunk, d_v)
            ql = bmm(qf2, live_t, torch.float32).reshape(running, hv, chunk, d_v)
            qk = bmm(qf2, kf2, torch.float32).reshape(running, hv, chunk, chunk)
            decayed = log_decay.exp()
            rhs = step[..., None] * (v_c - decayed[..., None] * kl)
            written = torch.empty((bh, chunk, d_v), dtype=torch.float32, device=dev)
            sys2 = system.contiguous().reshape(bh, chunk, chunk)
            rhs2 = rhs.contiguous().reshape(bh, chunk, d_v)
            block_v = triton.next_power_of_2(d_v)
            _kda_solve[(bh, triton.cdiv(d_v, block_v))](
                sys2, rhs2, written, chunk, d_v, block_v)
            written4 = written.reshape(running, hv, chunk, d_v)
            attention = gap.masked_fill(~inclusive, -torch.inf).exp() * qk
            w_t = written4.transpose(-1, -2).contiguous().reshape(bh, d_v, chunk)
            att_f = attention.contiguous().reshape(bh, chunk, chunk)
            aw = bmm(att_f, w_t, torch.float32).reshape(running, hv, chunk, d_v)
            out = (decayed[..., None] * ql + aw).transpose(1, 2)
            carry = (log_decay[..., -1:] - log_decay).exp()[..., None]
            kc_carry = (k_c * carry).transpose(-1, -2).contiguous().reshape(bh, d_k, chunk)
            upd = bmm(kc_carry, w_t, torch.float32).reshape(running, hv, d_k, d_v)
            live = decayed[..., -1][..., None, None] * live + upd
        state[:running] = live
        valid_exp = valid
        output[r_idx.expand_as(t_idx)[valid_exp], t_idx[valid_exp]] = out[valid_exp].to(vf.dtype)
    final = torch.empty_like(state)
    final[order_t] = state
    if state_v_first:
        final = final.transpose(-1, -2)
    return output, final.float()
