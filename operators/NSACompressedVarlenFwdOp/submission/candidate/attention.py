"""Dense MLA decode and closed-block NSA with shared FP32 softmax."""
import torch
import triton
import triton.language as tl
from linear import bmm


@triton.jit
def _normalize(X, Prob, LSE, scale, N: tl.constexpr, Q: tl.constexpr,
               BS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    length = N
    if BS > 0:
        length = (row % Q + 1) // BS
    i = tl.arange(0, BLOCK)
    # Reduce a row in bounded-size pieces even for very long KV caches.
    partial = tl.full((BLOCK,), -float("inf"), tl.float32)
    for j in range(tl.cdiv(N, BLOCK)):
        idx = j*BLOCK+i
        x = tl.load(X+row*N+idx, idx<N, -float("inf"))
        partial = tl.maximum(partial, tl.where(idx<length, x*scale, -float("inf")))
    peak = tl.where(length > 0, tl.max(partial,0), 0.)
    total = tl.full((BLOCK,), 0., tl.float32)
    for j in range(tl.cdiv(N, BLOCK)):
        idx = j*BLOCK+i
        x = tl.load(X+row*N+idx, idx<N, -float("inf"))
        total += tl.where(idx<length, tl.exp(x*scale-peak), 0.)
    denom = tl.where(length > 0, tl.sum(total,0), 1.)
    if BS > 0:
        tl.store(LSE+row, peak+tl.log(denom))
    for j in range(tl.cdiv(N, BLOCK)):
        idx = j*BLOCK+i
        x = tl.load(X+row*N+idx, idx<N, -float("inf"))
        p = tl.where(idx<length, tl.exp(x*scale-peak)/denom, 0.)
        tl.store(Prob+row*N+idx, p, idx<N)


def normalize(x, dtype, scale, bs=0):
    b,q,n = x.shape
    prob = torch.empty_like(x,dtype=dtype)
    lse = torch.empty((b,q),device=x.device,dtype=dtype) if bs else None
    _normalize[(b*q,)](x,prob,lse,float(scale),n,q,bs,min(1024,max(32,triton.next_power_of_2(n))))
    return prob,lse


def mla(q, q_pe, k, k_pe):
    b,h,d = q.shape
    _,n,g,_ = k.shape
    if n == 0:
        return torch.zeros_like(q)
    pe = q_pe.shape[-1]
    # Group consecutive query heads by their KV head. Chunk batches to bound workspace.
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    step = max(1, (32*1024*1024)//(n*h))
    for lo in range(0,b,step):
        s = slice(lo,lo+step)
        bg = min(step,b-lo)*g
        query = torch.cat((q[s],q_pe[s]),-1).reshape(bg,h//g,d+pe)
        key = torch.cat((k[s],k_pe[s]),-1).transpose(1,2).reshape(bg,n,d+pe)
        logits = bmm(query,key)
        prob,_ = normalize(logits,q.dtype,(d+pe)**-0.5)
        val = k[s].permute(0,2,3,1).reshape(bg,d,n)
        result[s].copy_(bmm(prob,val,q.dtype).reshape(-1,h,d))
    return result


def nsa(q,k_cmp,v_cmp,offsets,chunk_offsets,token_indices,block_size=32,scale=None):
    t,h,d = q.shape
    g,dv = v_cmp.shape[1:]
    out = q.new_zeros((t,h,dv))
    lse = q.new_zeros((t,h))
    # Packed metadata defines contiguous requests. Never read incomplete K/V chunks.
    seq = offsets.tolist()
    chunks = chunk_offsets.tolist()
    for start,stop,first in zip(seq,seq[1:],chunks):
        length = stop-start
        n = length//block_size
        if n == 0:
            continue
        query = q[start:stop].transpose(0,1)
        key = k_cmp[first:first+n].transpose(0,1)
        value = v_cmp[first:first+n].permute(1,2,0)
        logits = bmm(query,key)
        p,logsum = normalize(logits,q.dtype,d**-0.5 if scale is None else scale,block_size)
        lse[start:stop].copy_(logsum.transpose(0,1))
        out[start:stop].copy_(bmm(p,value,q.dtype).transpose(0,1))
    return out,lse
