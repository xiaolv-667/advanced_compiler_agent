"""GQA backward. KV owners accumulate shared query heads without atomics."""
import torch
import triton
import triton.language as tl
from linear import bmm


@triton.jit
def _delta(DO, O, Delta, D: tl.constexpr, BD: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0,BD)
    a = tl.load(DO+r*D+c,c<D,0.).to(tl.float32)
    b = tl.load(O+r*D+c,c<D,0.).to(tl.float32)
    tl.store(Delta+r,tl.sum(a*b,0))


@triton.jit
def _grad_scores(S, DP, Delta, LSE, P, DS, scale, N: tl.constexpr,
                 LEFT: tl.constexpr, RIGHT: tl.constexpr, CAP: tl.constexpr,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    r = pid//tl.cdiv(N,BLOCK)
    i = r % N
    j = pid%tl.cdiv(N,BLOCK)*BLOCK + tl.arange(0,BLOCK)
    idx = r*N+j
    z = tl.load(LSE+r)
    delta = tl.load(Delta+r)
    score = tl.load(S+idx,j<N,0.) * scale
    dp = tl.load(DP+idx,j<N,0.)
    valid = j<N
    if LEFT >= 0:
        valid = valid & (j >= i-LEFT)
    if RIGHT >= 0:
        valid = valid & (j <= i+RIGHT)
    if CAP > 0:
        t = 2.0*tl.sigmoid(2.0*score/CAP)-1.0
        score = CAP*t
        dp_scale = scale*(1.-t*t)
    else:
        dp_scale = scale
    masked = tl.where(valid,score-z,-float("inf"))
    prob = tl.exp(tl.where(z == -float("inf"),-float("inf"),masked))
    ds = prob*(dp-delta)*dp_scale
    tl.store(P+idx,prob,j<N)
    tl.store(DS+idx,ds,j<N)


def gqa(do,q,k,v,o,lse,is_causal=True,window_size_left=-1,window_size_right=-1,
        sm_scale=None,softcap=None):
    b,n,h,d = q.shape
    g = k.shape[2]
    group = h//g
    def heads(x):
        return x.transpose(1,2).reshape(-1,n,d).contiguous()
    q,k,v,do,o = map(heads,(q,k,v,do,o))
    delta = torch.empty((b*h,n),device=q.device,dtype=torch.float32)
    _delta[(b*h*n,)](do,o,delta,d,triton.next_power_of_2(d))
    s = bmm(q,k)
    dp = bmm(do,v)
    prob = torch.empty_like(s,dtype=q.dtype)
    ds = torch.empty_like(prob)
    _grad_scores[(b*h*n*triton.cdiv(n,256),)](
        s,dp,delta,lse.contiguous(),prob,ds,float(sm_scale or d**-0.5),n,
        window_size_left,0 if is_causal else window_size_right,softcap or 0.,256)
    del s,dp
    dq = bmm(ds,k.transpose(1,2),q.dtype)
    # Contract query-head and sequence dimensions in the same reduction.
    def reduce_heads(a, x):
        a = a.reshape(b*g,group,n,n).permute(0,3,1,2).reshape(b*g,n,group*n)
        x = x.reshape(b*g,group*n,d).transpose(1,2)
        return bmm(a,x,q.dtype)
    dk = reduce_heads(ds,q)
    dv = reduce_heads(prob,do)
    return tuple(t.view(b,-1,n,d).transpose(1,2).contiguous() for t in (dq,dk,dv))
