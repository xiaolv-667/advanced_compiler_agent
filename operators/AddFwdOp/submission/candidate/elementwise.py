"""Elementwise binary add with broadcast and scalar alpha."""
import torch
import triton
import triton.language as tl


@triton.jit
def _add_flat(X, Y, Out, N, alpha, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    x = tl.load(X + i, m, 0).to(tl.float32)
    y = tl.load(Y + i, m, 0).to(tl.float32)
    tl.store(Out + i, x + alpha * y, m)


def add(x, y, alpha=1):
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {x.dtype}")
    if y.dtype != x.dtype:
        raise ValueError("input dtypes differ")
    a, b = torch.broadcast_tensors(x, y)
    a, b = a.contiguous(), b.contiguous()
    n = a.numel()
    out = torch.empty(a.shape, dtype=x.dtype, device=x.device)
    if n == 0:
        return out
    _add_flat[(triton.cdiv(n, 4096),)](a, b, out, n, float(alpha), 4096)
    return out
