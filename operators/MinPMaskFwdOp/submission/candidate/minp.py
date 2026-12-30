"""Min-p filtering. Preserve raw values on every lane that survives."""
import torch
import triton
import triton.language as tl


@triton.jit
def _row_max(X, P, Threshold, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    peak = tl.full((BLOCK,), -float("inf"), tl.float32)
    nan = tl.full((BLOCK,), 0, tl.int32)
    for tile in range(tl.cdiv(N, BLOCK)):
        col = tile * BLOCK + i
        x = tl.load(X + row * N + col, mask=col < N, other=-float("inf")).to(tl.float32)
        peak = tl.maximum(peak, x)
        nan = tl.maximum(nan, (x != x).to(tl.int32))
    p = tl.load(P + row)
    threshold = tl.max(peak, 0) + tl.log(p)
    tl.store(Threshold + row, tl.where(tl.max(nan, 0) > 0, -float("inf"), threshold))


@triton.jit
def _mask(X, Raw, Threshold, Out, N: tl.constexpr, NEG: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // tl.cdiv(N, BLOCK)
    col = (pid % tl.cdiv(N, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    off = row * N + col
    x = tl.load(X + off, col < N, 0).to(tl.float32)
    bits = tl.load(Raw + off, col < N, 0)
    cutoff = tl.load(Threshold + row)
    tl.store(Out + off, tl.where(x < cutoff, NEG, bits), col < N)


def min_p(logits, min_p):
    x = logits.contiguous()
    b, n = x.shape
    y = torch.empty_like(x)
    if b and n:
        bits, neg = {torch.float16: (torch.int16, -1024), torch.bfloat16: (torch.int16, -128),
                     torch.float32: (torch.int32, -8388608)}[x.dtype]
        t = torch.empty(b, dtype=torch.float32, device=x.device)
        _row_max[(b,)](x, min_p.contiguous(), t, n, 1024)
        _mask[(b * triton.cdiv(n, 1024),)](x, x.view(bits), t, y.view(bits), n, neg, 1024)
    return y


class MinPMaskFwdOp:
    def __call__(self, logits, p):
        self.cost = (2 * logits.numel() + 2 * logits.shape[0],
                     2 * logits.numel() * logits.element_size() + 4 * logits.shape[0])
        return min_p(logits, p)

    def eval_roofline(self):
        return self.cost
