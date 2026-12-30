"""Kimi Delta Attention forward (gated delta rule with per-channel log decay)."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from linear import bmm


@triton.jit
def _kda_solve(System, RHS, Out, C, V, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    md = d < V
    for i in range(C):
        acc = tl.zeros((BLOCK,), tl.float32)
        row = r * C * C + i * C
        for j in range(C):
            coeff = tl.load(System + row + j)
            coeff = tl.where(j < i, coeff, 0.0)
            xj = tl.load(Out + (r * C + j) * V + d, (j < i) & md, 0.0)
            acc += coeff * xj
        rhs = tl.load(RHS + (r * C + i) * V + d, md, 0.0)
        tl.store(Out + (r * C + i) * V + d, rhs - acc, md)


def kda_fwd(q, k, v, g, beta, initial_state=None, cu_seqlens=None,
            cu_seqlens_cpu=None, A_log=None, dt_bias=None, scale=None,
            use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
            allow_neg_eigval=False, state_v_first=False, use_gate_in_kernel=False,
            lower_bound=None):
    qf = q.contiguous()
    kf = k.contiguous()
    vf = v.contiguous()
    gf = g.contiguous()
    bf = beta.contiguous()
    b_sz, s_len, h_q, d_k = qf.shape
    hv = vf.shape[2]
    d_v = vf.shape[3]
    group = hv // h_q
    dtype = torch.float32
    sc = float(d_k) ** -0.5 if scale is None else float(scale)
    gg = gf.to(dtype)
    if use_gate_in_kernel:
        heads = hv
        x = gg + (0.0 if dt_bias is None else dt_bias.to(dtype).view(heads, d_k))
        rate = A_log.to(dtype).exp()[:, None]
        if lower_bound is not None:
            gg = float(lower_bound) * torch.sigmoid(rate * x)
        else:
            gg = -rate * F.softplus(x)
    bet = bf.to(dtype)
    if use_beta_sigmoid_in_kernel:
        bet = torch.sigmoid(bet) * (2.0 if allow_neg_eigval else 1.0)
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
    if initial_state is None:
        state = torch.zeros((n_seq, hv, d_k, d_v), dtype=dtype, device=dev)
    else:
        st = initial_state.to(dtype)[row_t * 0 + torch.tensor(order, device=dev)]
        if state_v_first:
            st = st.transpose(-1, -2).contiguous()
        state = st.contiguous()
    output = torch.zeros_like(vf)
    longest = max(lengths, default=0)
    chunk = 1 if longest <= 1 else 16
    offset = torch.arange(chunk, device=dev)
    inclusive = torch.ones((chunk, chunk), dtype=torch.bool, device=dev).tril()
    strict = inclusive.tril(-1)
    running = n_seq
    lengths_ord = [lengths[si] for si in order]
    order_t = torch.tensor(order, dtype=torch.long, device=dev)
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
        q_c = (q_c * sc).transpose(1, 2)
        k_c = (k_c * mask[..., None]).transpose(1, 2)
        v_c = (vf[r_idx, t_idx].to(dtype) * mask[..., None]).transpose(1, 2)
        step = (bet[r_idx, t_idx] * mask).transpose(1, 2)
        log_decay = (gg[r_idx, t_idx] * mask[..., None]).transpose(1, 2).cumsum(2)
        live = state[:running]
        gap = log_decay[..., :, None, :] - log_decay[..., None, :, :]
        weight = gap.masked_fill(~inclusive[..., None], -torch.inf).exp()
        system = step[..., None] * torch.einsum("nhic,nhijc,nhjc->nhij", k_c, weight, k_c)
        system = system.masked_fill(~strict, 0.0)
        decayed = log_decay.exp()
        rhs = step[..., None] * (v_c - (k_c * decayed) @ live)
        n_run = running
        written = torch.empty(rhs.shape, dtype=rhs.dtype, device=rhs.device)
        # solve unit-lower-triangular system per (sequence, value head)
        sys2 = system.reshape(n_run * hv, chunk, chunk).contiguous()
        rhs2 = rhs.reshape(n_run * hv, chunk, d_v).contiguous()
        out2 = written.view(n_run * hv, chunk, d_v)
        block_v = triton.next_power_of_2(d_v)
        _kda_solve[(n_run * hv, triton.cdiv(d_v, block_v))](
            sys2, rhs2, out2, chunk, d_v, block_v)
        attention = torch.einsum("nhic,nhijc,nhjc->nhij", q_c, weight, k_c)
        out_step = ((q_c * decayed) @ live + attention @ written).transpose(1, 2)
        carry = (log_decay[..., -1:, :] - log_decay).exp()
        live = decayed[..., -1, :, None] * live + (k_c * carry).transpose(-1, -2) @ written
        state[:running] = live
        valid_exp = valid
        output[r_idx.expand_as(t_idx)[valid_exp], t_idx[valid_exp]] = out_step[valid_exp].to(vf.dtype)
    final = torch.empty_like(state)
    final[order_t] = state
    if state_v_first:
        final = final.transpose(-1, -2)
    return output, final.float()
