"""Fused MoE routing + expert MLP (with optional shared expert) on Ascend."""
import torch
import torch.nn.functional as F
from linear import bmm_dyn


def _gated_activation(x, activation):
    if activation == "swigluoai":
        gate = x[..., ::2].clamp(max=7.0)
        up = x[..., 1::2].clamp(min=-7.0, max=7.0)
        return (up + 1.0) * gate * torch.sigmoid(1.702 * gate)
    gate, up = x.chunk(2, dim=-1)
    if activation == "silu_and_mul":
        return F.silu(gate) * up
    if activation == "gelu_and_mul":
        return F.gelu(gate) * up
    raise ValueError(f"unknown activation: {activation}")


def _fused_topk(gating, correction_bias, top_k, scoring_func, renormalize,
                num_expert_group, topk_group):
    logits = gating.float()
    scores = torch.softmax(logits, dim=-1) if scoring_func == "softmax" else logits.sigmoid()
    select = scores if correction_bias is None else scores + correction_bias
    if num_expert_group > 1:
        grouped = select.view(select.shape[0], num_expert_group, -1)
        if correction_bias is not None:
            group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
        else:
            group_scores = grouped.max(dim=-1).values
        kept = group_scores.sort(dim=-1, descending=True, stable=True).indices[:, :topk_group]
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, kept, True)
        expert_mask = group_mask.repeat_interleave(select.shape[-1] // num_expert_group, dim=-1)
        select = select.masked_fill(~expert_mask, float("-inf"))
    topk_ids = torch.topk(select, top_k, dim=-1, sorted=False).indices
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights, topk_ids.int()


def _gemm_rows(rows, w):
    m = rows.shape[0]
    pad = (-m) % 32
    if pad:
        rows = torch.cat([rows, rows.new_zeros((pad,) + rows.shape[1:])], dim=0)
    out = bmm_dyn(rows.contiguous().unsqueeze(0), w.contiguous().unsqueeze(0),
                  torch.float32)[0]
    return out[:m]


def _routed_experts(hidden, w_gate_up, w_down, topk_weights, topk_ids, activation,
                    scale, b_gate_up=None, b_down=None):
    out = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
    ids = topk_ids.long()
    e_count = w_gate_up.shape[0]
    for e in range(e_count):
        t_idx, k_idx = (ids == e).nonzero(as_tuple=True)
        if t_idx.numel() == 0:
            continue
        rows = hidden[t_idx]
        gate = _gemm_rows(rows, w_gate_up[e])
        if b_gate_up is not None:
            gate = gate + b_gate_up[e].float()
        act = _gated_activation(gate, activation)
        down = _gemm_rows(act.to(hidden.dtype), w_down[e])
        if b_down is not None:
            down = down + b_down[e].float()
        wt = topk_weights[t_idx, k_idx].float().unsqueeze(-1)
        out.index_add_(0, t_idx, down * wt)
    return (out * float(scale)).to(hidden.dtype)


def _shared_expert(hidden, gate_up, down):
    gu = _gemm_rows(hidden, gate_up)
    act = _gated_activation(gu, "silu_and_mul")
    out = _gemm_rows(act.to(hidden.dtype), down)
    return out.to(hidden.dtype)


def fused_moe(hidden_states, gating_output, w_gate_up, w_down, correction_bias=None,
              b_gate_up=None, b_down=None, top_k=8, scoring_func="softmax",
              renormalize=False, routed_scaling_factor=1.0, num_expert_group=1,
              topk_group=1, activation="silu_and_mul"):
    weights, ids = _fused_topk(gating_output, correction_bias, int(top_k), scoring_func,
                               bool(renormalize), int(num_expert_group), int(topk_group))
    return _routed_experts(hidden_states, w_gate_up, w_down, weights, ids, activation,
                           routed_scaling_factor, b_gate_up, b_down)


def fused_moe_shared_expert(hidden_states, gating_output, w_gate_up, w_down,
                            correction_bias=None, shared_w_gate_up=None, shared_w_down=None,
                            top_k=8, scoring_func="softmax", renormalize=False,
                            routed_scaling_factor=1.0, num_expert_group=1, topk_group=1,
                            tp_size=1, tp_rank=0, activation="silu_and_mul"):
    weights, ids = _fused_topk(gating_output, correction_bias, int(top_k), scoring_func,
                               bool(renormalize), int(num_expert_group), int(topk_group))
    routed = _routed_experts(hidden_states, w_gate_up, w_down, weights, ids, activation,
                             routed_scaling_factor)
    if shared_w_gate_up is None:
        return None, routed
    ffn = shared_w_down.shape[1]
    shard = ffn // int(tp_size)
    lo = int(tp_rank) * shard
    hi = lo + shard
    gate_up = torch.cat([shared_w_gate_up[lo:hi], shared_w_gate_up[ffn + lo:ffn + hi]],
                        dim=0).contiguous()
    shared = _shared_expert(hidden_states, gate_up, shared_w_down[:, lo:hi])
    return shared, routed


def fused_moe_experts(output, hidden_states, w_gate_up, w_down, topk_weights, topk_ids,
                      b_gate_up=None, b_down=None, routed_scaling_factor=1.0,
                      activation="silu_and_mul"):
    return _routed_experts(hidden_states, w_gate_up, w_down, topk_weights, topk_ids,
                           activation, routed_scaling_factor, b_gate_up, b_down)
