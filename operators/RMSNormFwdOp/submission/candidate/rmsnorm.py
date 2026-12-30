"""RMSNorm over flattened normalized_shape rows."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm(X, W, Y, N, eps, BLOCK: tl.constexpr, HAS_W: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK,), tl.float32)
    for j in range(tl.cdiv(N, BLOCK)):
        i = j * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + row * N + i, i < N, 0.0).to(tl.float32)
        acc += x * x
    rstd = 1.0 / tl.sqrt(tl.sum(acc, 0) / tl.cast(N, tl.float32) + eps)
    for j in range(tl.cdiv(N, BLOCK)):
        i = j * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        x = tl.load(X + row * N + i, m, 0.0).to(tl.float32)
        o = x * rstd
        if HAS_W:
            o = o * tl.load(W + i, m, 0.0).to(tl.float32)
        tl.store(Y + row * N + i, o, m)


def rms_norm(x, weight=None, normalized_shape=None, eps=None):
    xc = x.contiguous()
    if normalized_shape is None:
        n = xc.shape[-1]
    else:
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        n = 1
        for s in normalized_shape:
            n *= s
    rows = xc.numel() // n
    has_w = weight is not None
    wt = weight.contiguous() if has_w else xc
    if eps is None:
        eps = torch.finfo(torch.float32).eps
    y = torch.empty_like(xc)
    _rms_norm[(rows,)](xc, wt, y, n, float(eps), 1024, has_w)
    return y
