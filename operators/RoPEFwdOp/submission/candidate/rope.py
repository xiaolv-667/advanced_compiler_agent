"""Rotary positional embedding on the OpenTile target."""
import torch
import triton
import triton.language as tl


def _tables(head_dim, seq_len, base, dtype, device):
    half = head_dim // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return (
        torch.cos(angles).to(dtype).contiguous(),
        torch.sin(angles).to(dtype).contiguous(),
    )


@triton.jit
def _rope_kernel(X, COS, SIN, Out, S, H, D, HALF,
                 FOUR_D: tl.constexpr, NEOX: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if FOUR_D:
        pos = (row // H) % S
    else:
        pos = row
    j = tl.arange(0, BLOCK)
    m = j < HALF
    base = row * D
    c = tl.load(COS + pos * HALF + j, m, 0.0).to(tl.float32)
    s = tl.load(SIN + pos * HALF + j, m, 0.0).to(tl.float32)
    if NEOX:
        a = tl.load(X + base + j, m, 0).to(tl.float32)
        b = tl.load(X + base + j + HALF, m, 0).to(tl.float32)
        tl.store(Out + base + j, a * c - b * s, m)
        tl.store(Out + base + j + HALF, b * c + a * s, m)
    else:
        e = 2 * j
        a = tl.load(X + base + e, m, 0).to(tl.float32)
        b = tl.load(X + base + e + 1, m, 0).to(tl.float32)
        tl.store(Out + base + e, a * c - b * s, m)
        tl.store(Out + base + e + 1, b * c + a * s, m)


def rope(x, rope_layout="neox", input_layout="1d", base=10000.0):
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {x.dtype}")
    if input_layout == "1d":
        if x.ndim != 2:
            raise ValueError("1d input must be [S, D]")
        s_len, d = x.shape
        h, four, rows = 1, False, s_len
    elif input_layout == "2d":
        if x.ndim != 4:
            raise ValueError("2d input must be [B, S, H, D]")
        b, s_len, h, d = x.shape
        four, rows = True, b * s_len * h
    else:
        raise ValueError("unknown input_layout")
    if d % 2:
        raise ValueError("head_dim must be even")
    if rope_layout not in ("neox", "interleaved"):
        raise ValueError("unknown rope_layout")
    xc = x.contiguous()
    cos, sin = _tables(d, s_len, float(base), x.dtype, x.device)
    out = torch.empty_like(xc)
    _rope_kernel[(rows,)](
        xc, cos, sin, out, s_len, h, d, d // 2, four, rope_layout == "neox",
        triton.next_power_of_2(d // 2))
    return out
