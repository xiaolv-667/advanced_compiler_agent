"""Masked, block-scaled expert projections and FP8 lightning logits."""
import triton
import triton.language as tl
import torch
from linear import bmm


@triton.jit
def _unpack(X, Y, L, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    # E4M3FN bit decomposition in ordinary integer ops, including subnormals.
    bits = tl.load(X+i, i < L, 0).to(tl.int32)
    exp = (bits >> 3) & 15
    mant = bits & 7
    mult = tl.exp2((tl.maximum(exp, 1) - 10).to(tl.float32))
    value = (mant + tl.where(exp == 0, 0, 8)).to(tl.float32) * mult
    value = tl.where((bits & 127) == 127, float("nan"), value)
    tl.store(Y+i, tl.where(bits >= 128, -value, value), i < L)


def unpack(x):
    if x.dtype in (torch.float16, torch.bfloat16):
        return x.contiguous()
    if x.dtype != torch.float8_e4m3fn:
        raise ValueError("expected float8_e4m3fn")
    y = torch.empty(x.shape, device=x.device, dtype=torch.float16)
    _unpack[(triton.cdiv(x.numel(),1024),)](x.contiguous().view(torch.uint8), y, x.numel(), 1024)
    return y


@triton.jit
def _expert(A, AS, B, BS, Counts, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    group = pid // (tl.cdiv(M,32)*(N//32))
    m = pid // (N//32) % tl.cdiv(M,32)*32 + tl.arange(0,32)
    n = pid % (N//32)*32 + tl.arange(0,32)
    valid = (m < M) & (m < tl.load(Counts+group))
    acc = tl.zeros((32,32), tl.float32)
    for j in range(K//128):
        k = j*128 + tl.arange(0,128)
        a = tl.load(A + (group*M + m[:,None])*K+k[None,:], m[:,None]<M, 0.)
        b = tl.load(B + (group*N + n[:,None])*K+k[None,:])
        sa = tl.load(AS+(group*M+m)*(K//128)+j, m<M, 0.)
        sb = tl.load(BS+(group*(N//128)+(pid%(N//32))//4)*(K//128)+j)
        acc += (tl.dot(a, tl.trans(b)) * sa[:,None]) * sb
    tl.store(Out + (group*M + m[:,None])*N+n[None,:], acc, valid[:,None])


def moe(a, a_scale, b, b_scale, layout_metadata, out=None):
    groups,m,k = a.shape
    n = b.shape[1]
    if a.dtype != torch.float8_e4m3fn or b.dtype != a.dtype:
        raise ValueError("expected float8_e4m3fn")
    if k%128 or n%128 or a_scale.shape != (groups,m,k//128) or b_scale.shape != (groups,n//128,k//128):
        raise ValueError("invalid block scale layout")
    if out is None:
        out = torch.empty((groups,m,n), dtype=torch.bfloat16, device=a.device)
    if out.shape != (groups,m,n) or out.dtype != torch.bfloat16 or out.device != a.device or not out.is_contiguous():
        raise ValueError("invalid out")
    for name,src in zip(("a","a_scale","b","b_scale","layout_metadata"),(a,a_scale,b,b_scale,layout_metadata)):
        if min(src.data_ptr()+src.nbytes,out.data_ptr()+out.nbytes) > max(src.data_ptr(),out.data_ptr()):
            raise ValueError(f"out must not overlap {name}")
    if m:
        _expert[(groups*triton.cdiv(m,32)*(n//32),)](
            unpack(a), a_scale.contiguous(), unpack(b), b_scale.contiguous(),
            layout_metadata.contiguous(), out, m, n, k)
    return out


@triton.jit
def _index_reduce(S, W, Scale, Start, End, Out, H: tl.constexpr, G: tl.constexpr,
                  N: tl.constexpr, Q: tl.constexpr, Q0, HQ: tl.constexpr,
                  CLEAN: tl.constexpr, SC: tl.constexpr, BH: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (G*Q*tl.cdiv(N,32))
    g = pid // (Q*tl.cdiv(N,32)) % G
    q = pid // tl.cdiv(N,32) % Q
    n = (pid % tl.cdiv(N,32))*32 + tl.arange(0,32)
    h = tl.arange(0,BH)
    values = tl.load(S+(((b*G+g)*Q+q)*H+h[:,None])*N+n[None,:],
                     (h[:,None]<H) & (n[None,:]<N), 0.)
    weights = tl.load(W + ((q+Q0)*G+g)*H+h, h<H, 0.)
    if SC:
        scale = tl.load(Scale+(b*N+n)*G+g, n<N, 0.)
        values = values * scale[None,:]
    score = tl.sum(tl.maximum(values, 0.0)*weights[:,None], 0)
    if CLEAN:
        start = tl.load(Start+Q0+q)
        end = tl.load(End+Q0+q)
        score = tl.where((n>=start)&(n<end), score, -float("inf"))
    tl.store(Out+((b*HQ+Q0+q)*N+n)*G+g, score, n<N)


def indexer(index_q, index_k, weights, starts, ends, index_k_scale=None, clean_logits=True):
    b,s,h,d = index_q.shape
    _,n,g,_ = index_k.shape
    hg = h//g
    out = torch.empty((b,s,n,g), dtype=torch.float32, device=index_q.device)
    if not b*s*n:
        return out
    k = unpack(index_k).transpose(1,2).reshape(b*g,n,d)
    chunk = max(1, min(s, (32*1024*1024)//(b*n*h)))
    for first in range(0,s,chunk):
        qn = min(s-first,chunk)
        q = unpack(index_q[:,first:first+qn]).reshape(b,qn,g,hg,d)
        score = bmm(q.transpose(1,2).reshape(b*g,qn*hg,d), k)
        _index_reduce[(b*g*qn*triton.cdiv(n,32),)](
            score, weights.contiguous(), index_k_scale, starts, ends, out,
            hg, g, n, qn, first, s, clean_logits, index_k_scale is not None,
            max(16,triton.next_power_of_2(hg)))
    return out
