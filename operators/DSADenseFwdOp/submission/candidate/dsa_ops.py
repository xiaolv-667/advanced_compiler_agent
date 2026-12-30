"""DeepSeek sparse-attention paged decode over the FP8 latent cache row format."""
import torch
import triton
import triton.language as tl
from linear import bmm


@triton.jit
def _dsa_dequant(LatentBits, Scales, Out):
    r = tl.program_id(0)
    for g in tl.static_range(4):
        d = g * 128 + tl.arange(0, 128)
        bits = tl.load(LatentBits + r * 512 + d).to(tl.int32)
        exp = (bits >> 3) & 15
        mant = bits & 7
        mult = tl.exp2((tl.maximum(exp, 1) - 10).to(tl.float32))
        val = (mant + tl.where(exp == 0, 0, 8)).to(tl.float32) * mult
        val = tl.where((bits & 127) == 127, float("nan"), val)
        val = tl.where(bits >= 128, -val, val)
        sc = tl.load(Scales + r * 4 + g)
        tl.store(Out + r * 512 + d, val * sc)


@triton.jit
def _dsa_softmax(Scores, Mask, Lse, K, scale, offset, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    base = h * K
    mx = tl.zeros((), tl.float32) - 1e30
    for j in range(tl.cdiv(K, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        m = (k < K) & (tl.load(Mask + k, k < K, 0) > 0)
        v = tl.load(Scores + base + k, k < K, 0.0) * scale
        v = tl.where(m, v, float("-inf"))
        mx = tl.maximum(mx, tl.max(v, 0))
    sm = tl.zeros((), tl.float32)
    for j in range(tl.cdiv(K, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        m = (k < K) & (tl.load(Mask + k, k < K, 0) > 0)
        v = tl.load(Scores + base + k, k < K, 0.0) * scale
        sm += tl.sum(tl.where(m, tl.exp(v - mx), 0.0), 0)
    lse_val = tl.where(sm > 0.0, mx + tl.log(sm), float("-inf"))
    tl.store(Lse + offset + h, lse_val)
    sm_safe = tl.where(sm > 0.0, sm, 1.0)
    for j in range(tl.cdiv(K, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        m = (k < K) & (tl.load(Mask + k, k < K, 0) > 0)
        v = tl.load(Scores + base + k, k < K, 0.0) * scale
        e = tl.where(m, tl.exp(v - mx) / sm_safe, 0.0)
        tl.store(Scores + base + k, e, k < K)


def dsa_paged_fwd(q, kv_cache, block_table, cache_seqlens, indices, sm_scale=None):
    qc = q.contiguous()
    cache = kv_cache.contiguous()
    bt = block_table.contiguous()
    lens_t = cache_seqlens.contiguous()
    idx = indices.contiguous()
    b, s_q, h, dk = qc.shape
    k_len = idx.shape[-1]
    ps = cache.shape[1]
    scale = float(dk) ** -0.5 if sm_scale is None else float(sm_scale)
    out = torch.empty((b, s_q, h, 512), dtype=torch.bfloat16, device=qc.device)
    lse = torch.empty((b, s_q, h), dtype=torch.float32, device=qc.device)
    flat = cache.reshape(-1, 656)
    lens = lens_t.cpu().tolist()
    dev = qc.device
    for bi in range(b):
        clen = int(lens[bi])
        for si in range(s_q):
            pos = idx[bi, si].long()
            valid = (pos >= 0) & (pos < clen)
            pos_c = pos.masked_fill(~valid, 0)
            page_idx = (pos_c // ps).clamp(max=bt.shape[1] - 1)
            page = torch.gather(bt[bi].long(), 0, page_idx)
            row = page * ps + (pos_c % ps)
            rows = flat[row]
            lat_bits = rows[:, :512].contiguous()
            scales = rows[:, 512:528].contiguous().view(torch.float32)
            rope = rows[:, 528:].contiguous().view(torch.bfloat16).float()
            val = torch.empty((k_len, 512), dtype=torch.float32, device=dev)
            _dsa_dequant[(k_len,)](lat_bits, scales, val)
            keys = torch.cat([val, rope], dim=-1).contiguous()
            q_b = qc[bi, si].float().contiguous()
            scores = bmm(q_b.unsqueeze(0), keys.unsqueeze(0), torch.float32).squeeze(0)
            mask_t = valid.to(torch.int32).contiguous()
            _dsa_softmax[(h,)](scores, mask_t, lse, k_len, scale, (bi * s_q + si) * h, 1024)
            vt = val.transpose(0, 1).contiguous()
            o_b = bmm(scores.contiguous().unsqueeze(0), vt.unsqueeze(0), torch.float32).squeeze(0)
            out[bi, si] = o_b.to(torch.bfloat16)
    return out, lse


@triton.jit
def _dsa_decode_softmax(Scores, Mask, K, G, scale, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    tok = r // G
    base = r * K
    mbase = tok * K
    mx = tl.zeros((), tl.float32) - 1e30
    for j in range(tl.cdiv(K, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        valid = (k < K) & (tl.load(Mask + mbase + k, k < K, 0) > 0)
        v = tl.load(Scores + base + k, k < K, 0.0) * scale
        v = tl.where(valid, v, float("-inf"))
        mx = tl.maximum(mx, tl.max(v, 0))
    sm = tl.zeros((), tl.float32)
    for j in range(tl.cdiv(K, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        valid = (k < K) & (tl.load(Mask + mbase + k, k < K, 0) > 0)
        v = tl.load(Scores + base + k, k < K, 0.0) * scale
        sm += tl.sum(tl.where(valid, tl.exp(v - mx), 0.0), 0)
    sm_safe = tl.where(sm > 0.0, sm, 1.0)
    for j in range(tl.cdiv(K, BLOCK)):
        k = j * BLOCK + tl.arange(0, BLOCK)
        valid = (k < K) & (tl.load(Mask + mbase + k, k < K, 0) > 0)
        v = tl.load(Scores + base + k, k < K, 0.0) * scale
        e = tl.where(valid, tl.exp(v - mx) / sm_safe, 0.0)
        tl.store(Scores + base + k, e, k < K)


def dsa_decode_fwd(q, kv, indices, dim_tail=64, stride_kv=1, q_start_index_s=None,
                   sm_scale=None, is_causal=True):
    qc = q.contiguous()
    kvc = kv.contiguous()
    idxc = indices.contiguous()
    b, s_len, h, dq = qc.shape
    s_kv = kvc.shape[1]
    h_kv = kvc.shape[2]
    group = h // h_kv
    dim = dq - int(dim_tail)
    scale = float(dq) ** -0.5 if sm_scale is None else float(sm_scale)
    if q_start_index_s is None:
        q_start = s_kv * int(stride_kv) - s_len
    else:
        q_start = int(q_start_index_s)
    k_len = idxc.shape[-1]
    out = torch.empty((b, s_len, h, dim), dtype=qc.dtype, device=qc.device)
    t_slab = max(1, min(s_len, (16 * 1024 * 1024) // max(1, group * k_len * 4), 16))
    for bi in range(b):
        for hkv in range(h_kv):
            for t0 in range(0, s_len, t_slab):
                t1 = min(t0 + t_slab, s_len)
                m = t1 - t0
                idx_s = idxc[bi, t0:t1, hkv, :].long()
                valid = idx_s < s_kv
                pos_c = idx_s.masked_fill(~valid, 0)
                qglob = (q_start + torch.arange(t0, t1, device=qc.device))[:, None]
                vis = qglob >= pos_c * int(stride_kv) + (int(stride_kv) - 1)
                valid = valid & vis
                pos_c = idx_s.masked_fill(~valid, 0)
                keys = kvc[bi, pos_c, hkv, :].float().contiguous()
                vals = keys[..., :dim]
                q_h = qc[bi, t0:t1, hkv * group:(hkv + 1) * group, :].float().contiguous()
                scores = bmm(q_h, keys, torch.float32)
                mask_t = valid.to(torch.int32).contiguous()
                _dsa_decode_softmax[(m * group,)](scores, mask_t, k_len, group, scale, 1024)
                vals_t = vals.transpose(1, 2).contiguous()
                o_b = bmm(scores.contiguous(), vals_t, torch.float32)
                out[bi, t0:t1, hkv * group:(hkv + 1) * group, :] = o_b.to(qc.dtype)
    return out
