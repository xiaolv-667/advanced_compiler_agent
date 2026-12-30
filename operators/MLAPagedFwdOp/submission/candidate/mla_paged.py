"""Absorbed-form MLA decode attention over a paged latent cache."""
import torch
import triton
import triton.language as tl
from linear import bmm
from kv_cache_ops import paged_kv_gather


@triton.jit
def _mla_paged_softmax(Scores, Lse, Len, S_q, H, scale, offset,
                       CAUSAL: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    s = r // H
    qpos = Len - S_q + s
    base = r * Len
    mx = tl.zeros((), tl.float32) - 1e30
    for j in range(tl.cdiv(Len, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        m = k < Len
        if CAUSAL:
            m = m & (k <= qpos)
        v = tl.load(Scores + base + k, k < Len, 0.0) * scale
        v = tl.where(m, v, float("-inf"))
        mx = tl.maximum(mx, tl.max(v, 0))
    sm = tl.zeros((), tl.float32)
    for j in range(tl.cdiv(Len, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        m = k < Len
        if CAUSAL:
            m = m & (k <= qpos)
        v = tl.load(Scores + base + k, k < Len, 0.0) * scale
        sm += tl.sum(tl.where(m, tl.exp(v - mx), 0.0), 0)
    tl.store(Lse + offset + r, mx + tl.log(sm))
    sm_safe = tl.where(sm > 0.0, sm, 1.0)
    for j in range(tl.cdiv(Len, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        m = k < Len
        if CAUSAL:
            m = m & (k <= qpos)
        v = tl.load(Scores + base + k, k < Len, 0.0) * scale
        tl.store(Scores + base + k, tl.where(m, tl.exp(v - mx) / sm_safe, 0.0), k < Len)


def mla_paged_fwd(q, kv_cache, block_table, cache_seqlens, kv_scale=None,
                  kv_lora_rank=512, is_causal=True, sm_scale=None):
    qc = q.contiguous()
    cache = kv_cache.contiguous()
    bt = block_table.contiguous()
    lens_t = cache_seqlens.contiguous()
    b, s_q, h, dk = qc.shape
    dl = int(kv_lora_rank)
    out = torch.empty((b, s_q, h, dl), dtype=qc.dtype, device=qc.device)
    lse = torch.empty((b, s_q, h), dtype=torch.float32, device=qc.device)
    lens = lens_t.cpu().tolist()
    sc = float(dk) ** -0.5 if sm_scale is None else float(sm_scale)
    scaled = kv_scale.contiguous() if kv_scale is not None else None
    dev = qc.device
    for bi in range(b):
        length = int(lens[bi])
        if length <= 0:
            out[bi].zero_()
            lse[bi].fill_(float("-inf"))
            continue
        bt_row = bt[bi:bi + 1].contiguous()
        cu = torch.tensor([0, length], dtype=torch.int32, device=dev)
        keys = torch.empty((length, dk), dtype=torch.float32, device=dev)
        paged_kv_gather(keys, cache, bt_row, cu, None, scaled)
        q_b = qc[bi].contiguous().reshape(s_q * h, dk).float()
        scores = bmm(q_b.unsqueeze(0), keys.unsqueeze(0), torch.float32).squeeze(0)
        _mla_paged_softmax[(s_q * h,)](
            scores, lse, length, s_q, h, sc, bi * s_q * h, bool(is_causal), 1024)
        key_v = keys[:, :dl].transpose(0, 1).contiguous()
        o_b = bmm(scores.contiguous().unsqueeze(0), key_v.unsqueeze(0), torch.float32).squeeze(0)
        out[bi] = o_b.reshape(s_q, h, dl).to(qc.dtype)
    return out, lse
