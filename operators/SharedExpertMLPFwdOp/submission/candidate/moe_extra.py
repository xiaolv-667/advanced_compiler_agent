"""MoE shared-expert MLP and expert permutation helpers."""
import torch
import triton
import triton.language as tl
from linear import bmm
from router_ops import _align_counts


@triton.jit
def _silu_mul(GU, Out, S, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < S
    g = tl.load(GU + t * 2 * S + j, m, 0.0)
    u = tl.load(GU + t * 2 * S + S + j, m, 0.0)
    tl.store(Out + t * S + j, g * tl.sigmoid(g) * u, m)


def shared_expert_mlp(hidden_states, w_gate_up, w_down):
    h = hidden_states.contiguous()
    gu = w_gate_up.contiguous()
    wd = w_down.contiguous()
    t_len, _ = h.shape
    s_len = wd.shape[1]
    gate_up = bmm(h.unsqueeze(0), gu.unsqueeze(0), torch.float32).squeeze(0)
    act = torch.empty((t_len, s_len), dtype=h.dtype, device=h.device)
    _silu_mul[(t_len, triton.cdiv(s_len, 1024))](gate_up, act, s_len, 1024)
    return bmm(act.unsqueeze(0), wd.unsqueeze(0), h.dtype).squeeze(0)


@triton.jit
def _preperm_ends(Counts, Starts, Ends, E):
    acc = tl.zeros((), tl.int32)
    for e in range(E):
        tl.store(Starts + e, acc)
        acc += tl.load(Counts + e)
        tl.store(Ends + e, acc)


@triton.jit
def _preperm_order(Ids, Starts, Order, Inverse, NK):
    e = tl.program_id(0)
    slot = tl.load(Starts + e)
    for r in range(NK):
        v = tl.load(Ids + r)
        hit = v == e
        tl.store(Order + slot, r, hit)
        tl.store(Inverse + r, slot, hit)
        slot += hit.to(tl.int32)


@triton.jit
def _preperm_gather(Hidden, Order, Out, K, H, BLOCK: tl.constexpr):
    pos = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = h < H
    r = tl.load(Order + pos)
    src = r // K
    x = tl.load(Hidden + src * H + h, m, 0)
    tl.store(Out + pos * H + h, x, m)


def pre_permute(hidden_states, local_expert_ids, num_local_experts, layout=None):
    hs = hidden_states.contiguous()
    ids = local_expert_ids.contiguous()
    t_len, k_len = ids.shape
    h_dim = hs.shape[1]
    nk = t_len * k_len
    ne = int(num_local_experts)
    flat = ids.view(-1)
    counts = torch.empty(ne, dtype=torch.int32, device=ids.device)
    starts = torch.empty(ne, dtype=torch.int32, device=ids.device)
    ends = torch.empty(ne, dtype=torch.int32, device=ids.device)
    order = torch.empty(nk, dtype=torch.int32, device=ids.device)
    inverse = torch.empty(nk, dtype=torch.int32, device=ids.device)
    expert_input = torch.empty((nk, h_dim), dtype=hs.dtype, device=hs.device)
    _align_counts[(ne,)](flat, counts, ne, nk, 1024)
    _preperm_ends[(1,)](counts, starts, ends, ne)
    _preperm_order[(ne,)](flat, starts, order, inverse, nk)
    _preperm_gather[(nk, triton.cdiv(h_dim, 1024))](hs, order, expert_input, k_len, h_dim, 1024)
    return expert_input, ends, inverse


@triton.jit
def _postpermute(EO, TW, INV, Out, K, H, scale, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = h < H
    acc = tl.zeros((BLOCK,), tl.float32)
    for k in range(K):
        w = tl.load(TW + t * K + k)
        row = tl.load(INV + t * K + k)
        x = tl.load(EO + row * H + h, m, 0).to(tl.float32)
        acc += w * x
    tl.store(Out + t * H + h, acc * scale, m)


def _as_dtype(v):
    if isinstance(v, str):
        return getattr(torch, v)
    return v


def post_permute(expert_output, topk_weights, inverse_indices, epilogue=None, out_dtype=None, layout=None):
    eo = expert_output.contiguous()
    tw = topk_weights.contiguous()
    inv = inverse_indices.contiguous()
    t_len, k_len = tw.shape
    h_dim = eo.shape[-1]
    rows = eo.reshape(-1, h_dim)
    od = eo.dtype if out_dtype is None else _as_dtype(out_dtype)
    scale = 1.0
    if epilogue is not None:
        if isinstance(epilogue, dict):
            scale = float(epilogue.get("routed_scaling_factor", 1.0))
        else:
            scale = float(getattr(epilogue, "routed_scaling_factor", 1.0))
    out = torch.empty((t_len, h_dim), dtype=od, device=eo.device)
    _postpermute[(t_len, triton.cdiv(h_dim, 1024))](
        rows, tw, inv, out, k_len, h_dim, scale, 1024)
    return out


@triton.jit
def _route_store(Route, Down, TIdx, KIdx, K, H, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < H
    t = tl.load(TIdx + r)
    k_i = tl.load(KIdx + r)
    dst = t * K + k_i
    val = tl.load(Down + r * H + j, m, 0)
    tl.store(Route + dst * H + j, val, m)


@triton.jit
def _route_reduce(Route, TW, Out, K, H, scale, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < H
    acc = tl.zeros((BLOCK,), tl.float32)
    for k in range(K):
        w = tl.load(TW + t * K + k)
        val = tl.load(Route + (t * K + k) * H + j, m, 0).to(tl.float32)
        acc += w * val
    tl.store(Out + t * H + j, acc * scale, m)


def indexed_expert_mlp(output, hidden_states, w_gate_up, w_down, topk_weights,
                       topk_ids, routed_scaling_factor=1.0, activation="silu_and_mul"):
    hs = hidden_states.contiguous()
    wgu = w_gate_up.contiguous()
    wdn = w_down.contiguous()
    tw = topk_weights.contiguous()
    t_len, h_dim = hs.shape
    k_len = tw.shape[1]
    f_dim = wdn.shape[2]
    ids_cpu = topk_ids.cpu().tolist()
    groups = {}
    for t in range(t_len):
        for k in range(k_len):
            e = int(ids_cpu[t][k])
            groups.setdefault(e, []).append((t, k))
    route = torch.empty((t_len * k_len, h_dim), dtype=torch.float32, device=hs.device)
    for e, pairs in groups.items():
        t_idx = torch.tensor([p[0] for p in pairs], dtype=torch.int64, device=hs.device)
        k_idx = torch.tensor([p[1] for p in pairs], dtype=torch.int64, device=hs.device)
        rows = hs.index_select(0, t_idx)
        gate_up = bmm(rows.unsqueeze(0), wgu[e].unsqueeze(0), torch.float32).squeeze(0)
        act = torch.empty((len(pairs), f_dim), dtype=hs.dtype, device=hs.device)
        _silu_mul[(len(pairs), triton.cdiv(f_dim, 1024))](gate_up, act, f_dim, 1024)
        down = bmm(act.unsqueeze(0), wdn[e].unsqueeze(0), torch.float32).squeeze(0)
        t32 = t_idx.to(torch.int32).contiguous()
        k32 = k_idx.to(torch.int32).contiguous()
        _route_store[(len(pairs), triton.cdiv(h_dim, 1024))](
            route, down, t32, k32, k_len, h_dim, 1024)
    _route_reduce[(t_len, triton.cdiv(h_dim, 1024))](
        route, tw, output, k_len, h_dim, float(routed_scaling_factor), 1024)
    return output
