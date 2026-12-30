"""Paged MHA decode with online softmax over block-table pages."""
import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attn(Q, K, V, Lens, BT, Out, D, H, W, PS, S_q, scale,
                CAUSAL: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    qi = tl.program_id(1)
    h = tl.program_id(2)
    dv = tl.arange(0, BLOCK)
    md = dv < D
    qv = tl.load(Q + ((b * S_q + qi) * H + h) * D + dv, md, 0.0).to(tl.float32)
    kv_len = tl.load(Lens + b)
    if CAUSAL:
        limit = tl.maximum(kv_len - S_q + qi + 1, 0)
    else:
        limit = kv_len
    m = tl.zeros((), tl.float32) - 1e30
    l = tl.zeros((), tl.float32)
    acc = tl.zeros((BLOCK,), tl.float32)
    for pos in range(limit):
        page = pos // PS
        off = pos - page * PS
        pid = tl.load(BT + b * W + page)
        row = pid * PS + off
        kvec = tl.load(K + (row * H + h) * D + dv, md, 0.0).to(tl.float32)
        vvec = tl.load(V + (row * H + h) * D + dv, md, 0.0).to(tl.float32)
        s = tl.sum(qv * kvec, 0) * scale
        newm = tl.maximum(m, s)
        alpha = tl.exp(m - newm)
        beta = tl.exp(s - newm)
        l = l * alpha + beta
        acc = acc * alpha + beta * vvec
        m = newm
    tl.store(Out + ((b * S_q + qi) * H + h) * D + dv,
             acc / tl.maximum(l, 1e-30), md)


def mha_decode_paged(q, k, v, real_seqlen_kv, block_table, page_size, is_causal=False):
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    lens = real_seqlen_kv.contiguous()
    bt = block_table.contiguous()
    b, s_q, h, d = qc.shape
    w = bt.shape[1]
    ps = int(page_size)
    out = torch.empty_like(qc)
    block = triton.next_power_of_2(d)
    _paged_attn[(b, s_q, h)](
        qc, kc, vc, lens, bt, out, d, h, w, ps, s_q, float(d ** -0.5),
        bool(is_causal), block)
    return out
