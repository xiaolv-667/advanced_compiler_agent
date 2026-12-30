"""Shared batched contractions for Ascend OpenTile."""
import torch
import triton
import triton.language as tl


@triton.jit
def _bmm(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
         GROUP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # A[batch,M,K] @ B[batch//group,N,K].T
    pid = tl.program_id(0)
    batch = pid // (tl.cdiv(M, BM) * tl.cdiv(N, BN))
    mi = pid // tl.cdiv(N, BN) % tl.cdiv(M, BM)
    ni = pid % tl.cdiv(N, BN)
    m = mi * BM + tl.arange(0, BM)
    n = ni * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for j in range(tl.cdiv(K, BK)):
        k = j * BK + tl.arange(0, BK)
        a = tl.load(A + (batch*M+m[:, None])*K+k[None, :],
                    (m[:, None] < M) & (k[None, :] < K), 0)
        b = tl.load(B + (batch//GROUP*N+n[:, None])*K+k[None, :],
                    (n[:, None] < N) & (k[None, :] < K), 0)
        acc += tl.dot(a, tl.trans(b))
    tl.store(C + (batch*M+m[:, None])*N+n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def bmm(a, b, dtype=torch.float32):
    batch, m, k = a.shape
    g, n, kb = b.shape
    assert batch % g == 0 and k == kb and a.dtype == b.dtype
    out = torch.empty((batch, m, n), dtype=dtype, device=a.device)
    _bmm[(batch * triton.cdiv(m, 32) * triton.cdiv(n, 32),)](
        a.contiguous(), b.contiguous(), out, m, n, k, batch//g, 32, 32, 32)
    return out


@triton.jit
def _weight(X, DT, DA, Id, Out, C: tl.constexpr, H: tl.constexpr, Q: tl.constexpr,
            P: tl.constexpr, HAS_ID: tl.constexpr):
    pid = tl.program_id(0)
    h = pid % H
    c = pid // H % C
    b = pid // (H*C)
    t = tl.arange(0, 32) + tl.program_id(1)*32
    p = tl.arange(0, 32) + tl.program_id(2)*32
    i = ((b * H + h) * C + c) * Q
    end = tl.load(DA + i + Q - 1)
    da = tl.load(DA + i + t, t < Q, 0)
    dt = tl.load(DT + i + t, t < Q, 0)
    w = dt.to(tl.float32) * tl.exp(tl.minimum(end - da, 0.0))
    if HAS_ID:
        seq = tl.load(Id + (b*C+c)*Q + t, t < Q, -1)
        last = tl.load(Id + (b*C+c)*Q + Q - 1)
        w = tl.where((last >= 0) & (seq == last), w, 0.0)
    valid = (t[:, None] < Q) & (p[None, :] < P)
    x = tl.load(X + (((b*C+c)*Q+t[:, None])*H+h)*P+p[None, :], valid, 0)
    tl.store(Out + (pid*Q+t[:, None])*P+p[None, :], x.to(tl.float32)*w[:, None], valid)


def ssd(x, Bmat, dt, dA_cumsum, seq_idx=None):
    b, h, c, q = dt.shape
    p = x.size(-1)
    _, _, g, n = Bmat.shape
    weighted = x.new_empty((b*c*h, q, p))
    _weight[(b*c*h, triton.cdiv(q,32), triton.cdiv(p,32))](
        x.contiguous(), dt.contiguous(), dA_cumsum.contiguous(),
        None if seq_idx is None else seq_idx.contiguous(), weighted, c, h, q, p, seq_idx is not None)
    B = Bmat.reshape(b*c, q, g, n).permute(0,2,3,1).reshape(b*c*g, n, q)
    return bmm(weighted.transpose(1,2), B).view(b,c,h,p,n)


@triton.jit
def _bmm_dyn(A, B, C, M, N, K, GROUP):
    pid = tl.program_id(0)
    nb_m = (M + 127) // 128
    nb_n = (N + 127) // 128
    batch = pid // (nb_m * nb_n)
    mi = (pid // nb_n) % nb_m
    ni = pid % nb_n
    m = mi * 128 + tl.arange(0, 128)
    n = ni * 128 + tl.arange(0, 128)
    acc = tl.zeros((128, 128), tl.float32)
    nk = (K + 63) // 64
    for j in range(nk):
        k = j * 64 + tl.arange(0, 64)
        a = tl.load(A + (batch * M + m[:, None]) * K + k[None, :],
                    (m[:, None] < M) & (k[None, :] < K), 0)
        b = tl.load(B + ((batch // GROUP) * N + n[:, None]) * K + k[None, :],
                    (n[:, None] < N) & (k[None, :] < K), 0)
        acc += tl.dot(a, tl.trans(b))
    tl.store(C + (batch * M + m[:, None]) * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def bmm_dyn(a, b, dtype=torch.float32):
    batch, m, k = a.shape
    g, n, kb = b.shape
    assert batch % g == 0 and k == kb and a.dtype == b.dtype
    out = torch.empty((batch, m, n), dtype=dtype, device=a.device)
    grid = (batch * triton.cdiv(m, 128) * triton.cdiv(n, 128),)
    _bmm_dyn[grid](a.contiguous(), b.contiguous(), out, m, n, k, batch // g)
    return out
