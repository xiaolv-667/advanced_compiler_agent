"""2D convolution via im2col Triton kernel and grouped GEMM."""
import torch
import triton
import triton.language as tl
from linear import bmm_dyn


@triton.jit
def _im2col(X, Patch, N, G, Cig, H, W, OH, OW, KH, KW, SH, SW, PH, PW, DH, DW,
            CL: tl.constexpr):
    pid0 = tl.program_id(0)
    g = tl.program_id(1)
    p2 = tl.program_id(2)
    ohw = OH * OW
    n = pid0 // ohw
    rem = pid0 - n * ohw
    oh = rem // OW
    ow = rem - oh * OW
    c = p2 * CL + tl.arange(0, CL)
    mc = c < Cig
    rows = N * ohw
    k_total = Cig * KH * KW
    row_base = (g * rows + pid0) * k_total
    for kh in range(KH):
        ih = oh * SH - PH + kh * DH
        ih_ok = (ih >= 0) & (ih < H)
        ihc = tl.where(ih_ok, ih, 0)
        for kw in range(KW):
            iw = ow * SW - PW + kw * DW
            ok = mc & ih_ok & (iw >= 0) & (iw < W)
            iwc = tl.where((iw >= 0) & (iw < W), iw, 0)
            xoff = (((n * G + g) * Cig + c) * H + ihc) * W + iwc
            val = tl.load(X + xoff, ok, 0)
            poff = row_base + c * (KH * KW) + kh * KW + kw
            tl.store(Patch + poff, val, mc)


def _pair(v):
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


def conv2d_fwd(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    xc = x.contiguous()
    wc = weight.contiguous()
    n, c_in, h, w = xc.shape
    c_out, c_in_g, kh, kw = wc.shape
    groups = int(groups)
    sh, sw = _pair(stride)
    dh, dw = _pair(dilation)
    if isinstance(padding, str):
        if padding == "valid":
            ph, pw = 0, 0
        elif padding == "same":
            ph = (dh * (kh - 1)) // 2
            pw = (dw * (kw - 1)) // 2
        else:
            raise ValueError(f"unknown padding {padding}")
    else:
        ph, pw = _pair(padding)
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    rows = n * oh * ow
    cig = c_in // groups
    cg = c_out // groups
    k_total = cig * kh * kw
    patches = torch.empty((groups * rows, k_total), dtype=xc.dtype, device=xc.device)
    _im2col[(rows, groups, triton.cdiv(cig, 128))](
        xc, patches, n, groups, cig, h, w, oh, ow, kh, kw, sh, sw, ph, pw, dh, dw, 128)
    patches = patches.view(groups, rows, k_total)
    out = torch.empty((n, c_out, oh, ow), dtype=xc.dtype, device=xc.device)
    for g in range(groups):
        wg = wc[g * cg:(g + 1) * cg].contiguous().view(cg, k_total)
        res = bmm_dyn(patches[g].unsqueeze(0), wg.unsqueeze(0), torch.float32)[0]
        if bias is not None:
            res = res + bias[g * cg:(g + 1) * cg].float()[None, :]
        res = res.reshape(n, oh, ow, cg).permute(0, 3, 1, 2).contiguous()
        out[:, g * cg:(g + 1) * cg, :, :] = res.to(xc.dtype)
    return out
