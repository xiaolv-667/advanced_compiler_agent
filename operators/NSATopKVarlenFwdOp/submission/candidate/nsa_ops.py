"""Native Sparse Attention helpers."""
import torch
import triton
import triton.language as tl
from linear import bmm


def nsa_topk(q, k_cmp, offsets, chunk_offsets, token_indices,
             scale=1.0, selected_block_num=16, bs=32):
    qc = q.contiguous()
    kc = k_cmp.contiguous()
    t_q, h, d = qc.shape
    _, h_kv, _ = kc.shape
    group = h // h_kv
    bs = int(bs)
    sel = int(selected_block_num)
    scale = float(scale)
    result = torch.full((t_q, h_kv, sel), -1, dtype=torch.int32, device=qc.device)
    off_list = offsets.cpu().tolist()
    co_list = chunk_offsets.cpu().tolist()
    neginf = float("-inf")
    for i in range(len(off_list) - 1):
        bos, eos = int(off_list[i]), int(off_list[i + 1])
        n_token = eos - bos
        if n_token <= 0:
            continue
        boc = int(co_list[i])
        n_chunk = (n_token + bs - 1) // bs
        q_seq = (qc[bos:eos] * scale).float()
        k_seq = kc[boc:boc + n_chunk].float()
        q_g = q_seq.reshape(n_token, h_kv, group, d).permute(1, 0, 2, 3)
        q_g = q_g.contiguous().reshape(h_kv, n_token * group, d)
        k_g = k_seq.permute(1, 0, 2).contiguous()
        scores = bmm(q_g, k_g, torch.float32)
        scores = scores.reshape(h_kv, n_token, group, n_chunk).permute(1, 0, 2, 3).contiguous()
        pos_col = torch.arange(n_token, device=qc.device)[:, None]
        block_row = torch.arange(n_chunk, device=qc.device)[None, :]
        closed = (pos_col + 1) // bs
        current = pos_col // bs
        mask_closed = (block_row >= closed)[:, None, None, :]
        masked = scores.masked_fill(mask_closed, neginf)
        lse = masked.logsumexp(-1, keepdim=True)
        lse = torch.where((closed > 0)[:, None, None, :], lse, torch.zeros_like(lse))
        priority = ((block_row == 0) | (block_row == current - 1) | (block_row == current))
        priority = priority[:, None, None, :]
        prob_scores = scores.masked_fill((block_row >= current)[:, None, None, :], neginf)
        probability = torch.exp(prob_scores - lse)
        imp = torch.where(priority, torch.ones_like(probability), probability).sum(dim=2)
        imp = imp.masked_fill((block_row > current)[:, None, :], neginf)
        m = min(sel, n_chunk)
        top = torch.topk(imp, m, dim=-1)
        valid = top.values > neginf
        vals = torch.where(valid, top.indices.to(torch.int32),
                           torch.full_like(top.indices, -1, dtype=torch.int32))
        result[bos:eos, :, :m] = vals
    return result


@triton.jit
def _nsa_varlen(Q, K, V, BlockIdx, BlockCnt, Offsets, Out,
                D, H, H_kv, Groups, N, NSLOT, BS, SEL, scale,
                IS_CAUSAL: tl.constexpr, BLOCK_D: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // Groups
    bos = tl.zeros((), tl.int32)
    n_token = tl.zeros((), tl.int32)
    for i in range(N):
        o0 = tl.load(Offsets + i)
        o1 = tl.load(Offsets + i + 1)
        hit = (t >= o0) & (t < o1)
        bos = tl.where(hit, o0, bos)
        n_token = tl.where(hit, o1 - o0, n_token)
    iq = t - bos
    bcnt = tl.load(BlockCnt + t * H_kv + kvh)
    d = tl.arange(0, BLOCK_D)
    md = d < D
    qvec = tl.load(Q + (t * H + h) * D + d, md, 0.0).to(tl.float32)
    acc = tl.zeros((BLOCK_D,), tl.float32)
    mx = tl.zeros((), tl.float32) - 1e30
    lsum = tl.zeros((), tl.float32)
    for n in range(NSLOT):
        sb = n // BS
        off = n - sb * BS
        blk = tl.load(BlockIdx + (t * H_kv + kvh) * SEL + sb)
        pos = blk * BS + off
        ok = (blk >= 0) & (sb < bcnt) & (pos >= 0)
        if IS_CAUSAL:
            ok = ok & (pos <= iq)
        else:
            ok = ok & (pos < n_token)
        pc = tl.where(ok, pos, 0)
        krow = tl.load(K + ((bos + pc) * H_kv + kvh) * D + d, md & ok, 0.0).to(tl.float32)
        vrow = tl.load(V + ((bos + pc) * H_kv + kvh) * D + d, md & ok, 0.0).to(tl.float32)
        score = tl.sum(qvec * krow, 0) * scale
        newm = tl.where(ok, tl.maximum(mx, score), mx)
        alpha = tl.exp(mx - newm)
        beta = tl.where(ok, tl.exp(score - newm), 0.0)
        acc = acc * alpha + beta * vrow
        lsum = lsum * alpha + beta
        mx = newm
    out = tl.where(lsum > 0.0, acc / tl.where(lsum > 0.0, lsum, 1.0), 0.0)
    tl.store(Out + (t * H + h) * D + d, out, md)


def nsa_varlen(q, k, v, block_indices, block_counts, offsets, token_indices,
               is_causal=True, scale=None, block_size=32):
    import triton
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    bi = block_indices.contiguous()
    bc = block_counts.contiguous()
    off = offsets.contiguous()
    t_q, h, d = qc.shape
    h_kv = kc.shape[1]
    groups = h // h_kv
    sel = bi.shape[-1]
    bs = int(block_size)
    n_slot = sel * bs
    n_seq = off.shape[0] - 1
    sc = float(d) ** -0.5 if scale is None else float(scale)
    out = torch.empty_like(qc)
    _nsa_varlen[(t_q, h)](
        qc, kc, vc, bi, bc, off, out, d, h, h_kv, groups, n_seq,
        n_slot, bs, sel, sc, bool(is_causal), triton.next_power_of_2(d))
    return out
