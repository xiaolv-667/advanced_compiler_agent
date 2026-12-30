"""Grouped expert GEMM and fused expert MLP over MoE row layouts."""
import torch
import torch.nn.functional as F
from linear import bmm


def _layout_info(layout):
    if layout is None:
        return "contiguous", "physical_psum", 1, None
    if isinstance(layout, dict):
        if "masked" in layout:
            d = layout["masked"]
            return "masked", None, 1, int(d.get("max_m"))
        d = layout.get("contiguous", {})
        return "contiguous", d.get("metadata_kind", "physical_psum"), int(d.get("alignment", 1)), None
    kind = getattr(layout, "kind", "contiguous")
    if kind == "masked":
        return "masked", None, 1, int(getattr(layout, "max_m"))
    return ("contiguous", getattr(layout, "metadata_kind", "physical_psum"),
            int(getattr(layout, "alignment", 1)), None)


def _as_dtype(v):
    if isinstance(v, str):
        return getattr(torch, v)
    return v


def _activation(x, activation):
    if activation is None:
        return x
    if activation == "silu_and_mul":
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up
    if activation == "gelu_and_mul":
        gate, up = x.chunk(2, dim=-1)
        return F.gelu(gate) * up
    if activation == "swigluoai":
        gate = x[..., ::2].clamp(max=7.0)
        up = x[..., 1::2].clamp(min=-7.0, max=7.0)
        return (up + 1.0) * gate * torch.sigmoid(1.702 * gate)
    raise ValueError(f"unknown activation {activation}")


def _expert_product(rows, weight, bias_row, out_dtype, activation):
    prod = bmm(rows.contiguous().unsqueeze(0), weight.contiguous().unsqueeze(0),
               torch.float32).squeeze(0)
    if bias_row is not None:
        prod = prod + bias_row.float()
    n_cols = prod.shape[-1]
    if activation is not None:
        # b holds 2 * N output width; the gated activation halves it.
        prod = _activation(prod, activation)
    return prod.to(out_dtype)


def grouped_gemm(a, b, layout_metadata, bias=None, layout=None, out_dtype=None,
                 activation=None):
    ac = a.contiguous()
    bc = b.contiguous()
    meta = layout_metadata.contiguous()
    kind, meta_kind, alignment, max_m = _layout_info(layout)
    e, cols, k = bc.shape
    od = ac.dtype if out_dtype is None else _as_dtype(out_dtype)
    n_out = cols // 2 if activation is not None else cols
    if kind == "masked":
        max_m = int(max_m) if max_m is not None else ac.shape[1]
        a3 = ac.reshape(e, max_m, ac.shape[-1])
        out = torch.zeros((e, max_m, n_out), dtype=od, device=ac.device)
        counts = meta.cpu().tolist()
        for g, cnt in enumerate(counts):
            cnt = int(cnt)
            if cnt <= 0:
                continue
            brow = None if bias is None else bias[g]
            out[g, :cnt] = _expert_product(a3[g, :cnt], bc[g], brow, od, activation)
        return out
    p_rows = ac.shape[0]
    out = torch.zeros((p_rows, n_out), dtype=od, device=ac.device)
    if meta_kind == "per_row":
        ids = meta.long().cpu().tolist()
        for g in range(e):
            sel = [i for i, v in enumerate(ids) if v == g]
            if not sel:
                continue
            idx_t = torch.tensor(sel, dtype=torch.int64, device=ac.device)
            brow = None if bias is None else bias[g]
            out.index_copy_(0, idx_t, _expert_product(ac.index_select(0, idx_t), bc[g],
                                                      brow, od, activation))
        return out
    ends = meta.cpu().tolist()
    start = 0
    for g, end_v in enumerate(ends):
        end = int(end_v)
        start = -(-start // alignment) * alignment
        if end > start:
            brow = None if bias is None else bias[g]
            out[start:end] = _expert_product(ac[start:end], bc[g], brow, od, activation)
        start = end
    return out


def expert_mlp(expert_input, w_gate_up, w_down, layout_metadata, b_gate_up=None,
               b_down=None, layout=None, activation="silu_and_mul"):
    act = grouped_gemm(expert_input, w_gate_up, layout_metadata, bias=b_gate_up,
                       layout=layout, out_dtype=None, activation=activation)
    return grouped_gemm(act, w_down, layout_metadata, bias=b_down, layout=layout,
                        out_dtype=None, activation=None)
