"""Fast Walsh-Hadamard transform on the last axis, with base-order segment mixing."""
import math
import torch
import triton
import triton.language as tl

_BASES = {
    12: (
        "+-++++++++++", "--+-+-+-+-+-", "+++-++----++", "+---+--+-++-",
        "+++++-++----", "+-+---+--+-+", "++--+++-++--", "+--++---+--+",
        "++----+++-++", "+--+-++---+-", "++++----+++-", "+-+--+-++---",
    ),
    20: (
        "+-----++++--++--+--+", "-+---+-+++---+++-+--", "--+--++-+++---+-+-+-",
        "---+-+++-+++-----+-+", "----+++++--++--+--+-", "+----+----+-++---++-",
        "-+----+----+-++---++", "--+----+--+-+-++---+", "---+----+-++-+-++---",
        "----+----+-++-+-++--", "++--+-+--++----+----", "+++--+-+---+----+---",
        "-+++--+-+---+----+--", "--+++--+-+---+----+-", "+--+++--+-----+----+",
        "+-++-++--+-+++++----", "-+-+++++--+-+++-+---", "+-+-+-+++-++-++--+--",
        "++-+---++++++-+---+-", "-++-++--++++++-----+",
    ),
    28: (
        "+--------++++--+-++-+-++--++", "-+--------+++++-+-++-+-++--+",
        "--+----+---+++-+-+-++++-++--", "---+---++---+++-+-+-+-++-++-",
        "----+--+++---+++-+-+---++-++", "-----+-++++----++-+-++--++-+",
        "------+-++++--+-++-+-++--++-", "++----++------+--++---+-++-+",
        "+++-----+------+--++-+-+-++-", "-+++-----+------+--++-+-+-++",
        "--+++-----+---+--+--++-+-+-+", "---+++-----+--++--+--++-+-+-",
        "----+++-----+--++--+--++-+-+", "+----++------+--++--++-++-+-",
        "+-+--+--++--+++------++----+", "-+-+--++-++--+-+-----+++----",
        "+-+-+--++-++----+-----+++---", "-+-+-+--++-++----+-----+++--",
        "--+-+-+--++-++----+-----+++-", "+--+-+-+--++-+-----+-----+++",
        "-+--+-+++--++-------++----++", "+--++--+-+--+---++++-+------",
        "-+--++--+-+--+---++++-+-----", "--+--+++-+-+--+---+++--+----",
        "+--+--+-+-+-+-++---++---+---", "++--+----+-+-++++---+----+--",
        "-++--+-+--+-+-++++--------+-", "--++--+-+--+-+-++++--------+",
    ),
}


@triton.jit
def _had_cast(X, Buf, L, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < L
    tl.store(Buf + i, tl.load(X + i, m, 0).to(tl.float32), m)


@triton.jit
def _had_stage(Src, Dst, N, H, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    col = (pid % (N // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    row = pid // (N // BLOCK)
    off = row * N + col
    x = tl.load(Src + off)
    in_lo = (col & H) == 0
    partner = tl.where(in_lo, col + H, col - H)
    y = tl.load(Src + row * N + partner)
    tl.store(Dst + off, tl.where(in_lo, x + y, y - x))


@triton.jit
def _had_scale(Cur, Out, L, inv, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < L
    tl.store(Out + i, tl.load(Cur + i, m, 0.0) * inv, m)


@triton.jit
def _had_base(V, Bmat, Out, M, inv, BASE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    k = tl.arange(0, BLOCK)
    m = k < M
    acc = tl.zeros((BLOCK,), tl.float32)
    for a in tl.static_range(BASE):
        bv = tl.load(Bmat + a * BASE + c)
        acc += bv * tl.load(V + ((r * BASE + a) * M) + k, m, 0.0)
    tl.store(Out + ((r * BASE + c) * M) + k, acc * inv, m)


def _base_tensor(order, device):
    rows = _BASES[order]
    data = [[1.0 if ch == "+" else -1.0 for ch in row] for row in rows]
    return torch.tensor(data, dtype=torch.float32, device=device)


def hadamard_transform(x, base_order=1):
    xc = x.contiguous()
    n = xc.shape[-1]
    base = int(base_order)
    if base == 1:
        bmat = None
    elif base in _BASES:
        bmat = _base_tensor(base, xc.device)
    else:
        raise ValueError(f"unsupported base_order {base}")
    if n % base or ((n // base) & (n // base - 1)):
        raise ValueError("n // base_order must be a power of two")
    m = n // base
    total = xc.numel()
    rows = total // n
    out = torch.empty_like(xc)
    inv = 1.0 / math.sqrt(n)
    cast_blk = min(1024, m)
    p0 = torch.empty(total, dtype=torch.float32, device=xc.device)
    p1 = torch.empty(total, dtype=torch.float32, device=xc.device)
    _had_cast[(total // cast_blk,)](xc, p0, total, cast_blk)
    cur, nxt = p0, p1
    stage_blk = min(256, m)
    h = 1
    while h < m:
        _had_stage[(total // stage_blk,)](cur, nxt, m, h, stage_blk)
        cur, nxt = nxt, cur
        h *= 2
    if base == 1:
        _had_scale[(total // cast_blk,)](cur, out, total, inv, cast_blk)
    else:
        _had_base[(rows, base)](cur, bmat, out, m, inv, base, m)
    return out
