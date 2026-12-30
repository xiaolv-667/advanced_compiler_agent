"""MLA dense/varlen backward (Triton) plus reference workloads for verification."""
import torch
from linear import bmm_dyn
from gqa_paged_varlen import _gqa_sink_softmax


def _mla_bwd_impl(q, k, v, do, bounds_q, bounds_kv, is_causal, sm_scale):
    dtype = q.dtype
    t_q, heads, d_qk = q.shape
    t_kv = k.shape[0]
    d_v = v.shape[-1]
    scale = float(d_qk) ** -0.5 if sm_scale is None else float(sm_scale)
    dq = torch.zeros_like(q)
    dk_acc = torch.zeros((t_kv, heads, d_qk), dtype=torch.float32, device=q.device)
    dv_acc = torch.zeros((t_kv, heads, d_v), dtype=torch.float32, device=q.device)
    dummy = torch.empty(1, dtype=torch.float32, device=q.device)
    cap = 256 * 1024 * 1024
    for q0, q1, k0, k1 in zip(bounds_q[:-1], bounds_q[1:], bounds_kv[:-1], bounds_kv[1:]):
        q0, q1, k0, k1 = int(q0), int(q1), int(k0), int(k1)
        q_len, kv_len = q1 - q0, k1 - k0
        if q_len <= 0 or kv_len <= 0:
            continue
        h_slab = min(heads, 8)
        rows_slab = max(1, min(q_len, cap // max(1, h_slab * kv_len * 4)))
        for h0 in range(0, heads, h_slab):
            h1 = min(heads, h0 + h_slab)
            hs = h1 - h0
            k_h = k[k0:k1, h0:h1, :].permute(1, 0, 2).contiguous()
            v_h = v[k0:k1, h0:h1, :].permute(1, 0, 2).contiguous()
            k_ht = k_h.transpose(1, 2).contiguous()
            for r0 in range(0, q_len, rows_slab):
                r1 = min(q_len, r0 + rows_slab)
                m = r1 - r0
                q_s = q[q0 + r0:q0 + r1, h0:h1, :].permute(1, 0, 2).contiguous()
                do_s = do[q0 + r0:q0 + r1, h0:h1, :].permute(1, 0, 2).contiguous()
                scores = bmm_dyn(q_s, k_h, torch.float32)
                probs = torch.empty_like(scores)
                _gqa_sink_softmax[(hs * m,)](
                    scores, probs, dummy, m, 1, q_len, kv_len, r0, scale, 0.0,
                    -1, -1, bool(is_causal), False, False, False, False, 1024)
                dprobs = bmm_dyn(do_s, v_h, torch.float32)
                dscores = probs * (dprobs - (probs * dprobs).sum(-1, keepdim=True))
                p_t = probs.to(dtype)
                dv_part = bmm_dyn(p_t.transpose(1, 2).contiguous(),
                                  do_s.transpose(1, 2).contiguous(), torch.float32)
                dv_acc[k0:k1, h0:h1, :] += dv_part.permute(1, 0, 2)
                ds_t = dscores.to(dtype)
                dk_part = bmm_dyn(ds_t.transpose(1, 2).contiguous(),
                                  q_s.transpose(1, 2).contiguous(), torch.float32)
                dk_acc[k0:k1, h0:h1, :] += dk_part.permute(1, 0, 2)
                dq_part = bmm_dyn(ds_t, k_ht, torch.float32)
                dq[q0 + r0:q0 + r1, h0:h1, :] = (dq_part * scale).permute(1, 0, 2).to(dtype)
    dk = (dk_acc * scale).to(dtype)
    dv = dv_acc.to(dtype)
    return dq, dk, dv


def mla_dense_bwd(do, q, k, v, o, lse, is_causal=False, sm_scale=None):
    b, s_q, h, d_qk = q.shape
    s_kv = k.shape[1]
    d_v = v.shape[-1]
    dq, dk, dv = _mla_bwd_impl(
        q.reshape(b * s_q, h, d_qk), k.reshape(b * s_kv, h, d_qk),
        v.reshape(b * s_kv, h, d_v), do.reshape(b * s_q, h, d_v),
        range(0, b * s_q + 1, s_q), range(0, b * s_kv + 1, s_kv),
        is_causal, sm_scale)
    return (dq.reshape(b, s_q, h, d_qk), dk.reshape(b, s_kv, h, d_qk),
            dv.reshape(b, s_kv, h, d_v))


def mla_varlen_bwd(do, q, k, v, o, lse, cu_seqlens_q, cu_seqlens_kv,
                   is_causal=False, sm_scale=None, validate_inputs=False):
    return _mla_bwd_impl(
        q, k, v, do, cu_seqlens_q.cpu().tolist(), cu_seqlens_kv.cpu().tolist(),
        is_causal, sm_scale)


# ---- reference workload helpers (from delivery examples, adapted to run_device) ----
from itertools import accumulate
from workloads.device import run_device
from workloads.workload_base import WorkloadBase
from workloads.numerics import Exact, reference_tolerance


def _ref_request_slabs(q, k, *, is_causal, scale):
    q_len, num_heads, _ = q.shape
    kv_len = k.shape[0]
    key = k.float()
    position = torch.arange(q_len, device=q.device) + (kv_len - q_len)
    key_index = torch.arange(kv_len, device=q.device)
    heads_per_slab, rows_per_slab = 8, 1024
    for h0 in range(0, num_heads, heads_per_slab):
        for r0 in range(0, q_len, rows_per_slab):
            heads, rows = slice(h0, h0 + heads_per_slab), slice(r0, r0 + rows_per_slab)
            scores = torch.einsum("shd,nhd->hsn", q[rows, heads].float(), key[:, heads]) * scale
            if is_causal:
                hidden = key_index[None, :] > position[rows, None]
                scores = scores.masked_fill(hidden[None], float("-inf"))
            lse = scores.logsumexp(-1, keepdim=True)
            yield heads, rows, torch.exp(scores - lse).nan_to_num(0.0), lse


def _ref_mla_forward(q, k, v, bounds_q, bounds_kv, *, is_causal, scale):
    o = torch.zeros(*q.shape[:2], v.shape[-1], dtype=torch.float32, device=q.device)
    lse = torch.empty(q.shape[1], q.shape[0], dtype=torch.float32, device=q.device)
    for q0, q1, k0, k1 in zip(bounds_q, bounds_q[1:], bounds_kv, bounds_kv[1:], strict=False):
        value = v[k0:k1].float()
        slabs = _ref_request_slabs(q[q0:q1], k[k0:k1], is_causal=is_causal, scale=scale)
        for heads, rows, probs, row_lse in slabs:
            o[q0:q1][rows, heads] = torch.einsum("hsn,nhd->shd", probs, value[:, heads])
            lse[heads, q0:q1][:, rows] = row_lse[..., 0]
    return o, lse


def _ref_mla_bwd(q, k, v, do, bounds_q, bounds_kv, *, is_causal, sm_scale=None):
    scale = sm_scale if sm_scale is not None else q.shape[-1] ** -0.5
    dq, dk, dv = (torch.zeros(t.shape, dtype=torch.float32, device=t.device) for t in (q, k, v))
    for q0, q1, k0, k1 in zip(bounds_q, bounds_q[1:], bounds_kv, bounds_kv[1:], strict=False):
        key, value = k[k0:k1].float(), v[k0:k1].float()
        slabs = _ref_request_slabs(q[q0:q1], k[k0:k1], is_causal=is_causal, scale=scale)
        for heads, rows, probs, _ in slabs:
            grad_out = do[q0:q1][rows, heads].float()
            dprobs = torch.einsum("shd,nhd->hsn", grad_out, value[:, heads])
            dscores = probs * (dprobs - (probs * dprobs).sum(-1, keepdim=True))
            dv[k0:k1, heads] += torch.einsum("hsn,shd->nhd", probs, grad_out)
            dk[k0:k1, heads] += torch.einsum("hsn,shd->nhd", dscores, q[q0:q1][rows, heads].float())
            dq[q0:q1][rows, heads] = torch.einsum("hsn,nhd->shd", dscores, key[:, heads])
    return dq * scale, dk * scale, dv


def _tolerance(dtype):
    rt = reference_tolerance(dtype)["atol"]
    return Exact(atol=max(5e-3, rt), rtol=rt)


class MLADenseBwdWorkload(WorkloadBase):
    def __init__(self, batch, seqlen_q, seqlen_kv, heads, dim_qk, dim_v, dtype,
                 is_causal=True, sm_scale=None):
        self.batch, self.seqlen_q, self.seqlen_kv = batch, seqlen_q, seqlen_kv
        self.heads, self.dim_qk, self.dim_v = heads, dim_qk, dim_v
        self.dtype, self.is_causal, self.sm_scale = dtype, is_causal, sm_scale

    def arguments(self):
        return {"is_causal": self.is_causal, "sm_scale": self.sm_scale}

    def gen_inputs(self):
        dev = run_device()

        def randn(*shape):
            return torch.randn(*shape, dtype=torch.float32, device=dev).to(self.dtype)

        q = randn(self.batch, self.seqlen_q, self.heads, self.dim_qk)
        k = randn(self.batch, self.seqlen_kv, self.heads, self.dim_qk)
        v = randn(self.batch, self.seqlen_kv, self.heads, self.dim_v)
        do = randn(self.batch, self.seqlen_q, self.heads, self.dim_v)
        sc = self.sm_scale if self.sm_scale is not None else self.dim_qk ** -0.5
        o, lse = _ref_mla_forward(
            q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
            range(0, self.batch * self.seqlen_q + 1, self.seqlen_q),
            range(0, self.batch * self.seqlen_kv + 1, self.seqlen_kv),
            is_causal=self.is_causal, scale=sc)
        o = o.view_as(do).to(self.dtype)
        lse = lse.view(self.heads, self.batch, self.seqlen_q).transpose(0, 1).contiguous()
        return do, q, k, v, o, lse

    def ref_program(self, do, q, k, v, o, lse):
        batch, sq = q.shape[:2]
        skv = k.shape[1]
        grads = _ref_mla_bwd(
            q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), do.flatten(0, 1),
            range(0, batch * sq + 1, sq), range(0, batch * skv + 1, skv),
            is_causal=self.is_causal, sm_scale=self.sm_scale)
        return tuple(g.reshape(t.shape).to(q.dtype) for g, t in zip(grads, (q, k, v)))

    def verification(self, *inputs):
        return _tolerance(self.dtype)


class MLAVarlenBwdWorkload(WorkloadBase):
    def __init__(self, q_lens, kv_lens, heads, dim_qk, dim_v, dtype,
                 is_causal=True, sm_scale=None):
        self.q_lens, self.kv_lens = list(q_lens), list(kv_lens)
        self.heads, self.dim_qk, self.dim_v = heads, dim_qk, dim_v
        self.dtype, self.is_causal, self.sm_scale = dtype, is_causal, sm_scale

    @property
    def total_q(self):
        return sum(self.q_lens)

    @property
    def total_kv(self):
        return sum(self.kv_lens)

    def arguments(self):
        return {"is_causal": self.is_causal, "sm_scale": self.sm_scale}

    def gen_inputs(self):
        dev = run_device()
        tq, tkv = self.total_q, self.total_kv

        def randn(*shape):
            return torch.randn(*shape, dtype=torch.float32, device=dev).to(self.dtype)

        q = randn(tq, self.heads, self.dim_qk)
        k = randn(tkv, self.heads, self.dim_qk)
        v = randn(tkv, self.heads, self.dim_v)
        do = randn(tq, self.heads, self.dim_v)
        cu_q = torch.tensor([0] + list(accumulate(self.q_lens)), dtype=torch.int32, device=dev)
        cu_kv = torch.tensor([0] + list(accumulate(self.kv_lens)), dtype=torch.int32, device=dev)
        sc = self.sm_scale if self.sm_scale is not None else self.dim_qk ** -0.5
        o, lse = _ref_mla_forward(q, k, v, cu_q.tolist(), cu_kv.tolist(),
                                  is_causal=self.is_causal, scale=sc)
        return do, q, k, v, o.to(self.dtype), lse, cu_q, cu_kv

    def ref_program(self, do, q, k, v, o, lse, cu_seqlens_q, cu_seqlens_kv):
        grads = _ref_mla_bwd(q, k, v, do, cu_seqlens_q.tolist(), cu_seqlens_kv.tolist(),
                             is_causal=self.is_causal, sm_scale=self.sm_scale)
        return tuple(g.to(q.dtype) for g in grads)

    def verification(self, *inputs):
        return _tolerance(self.dtype)


DENSE_ROWS = [
    ("mla-dense-bwd-smoke", dict(batch=1, seqlen_q=512, seqlen_kv=512, heads=8, dim_qk=192, dim_v=128, is_causal=True), ["bfloat16", "float16"]),
    ("ds-v3-4k", dict(batch=1, seqlen_q=4096, seqlen_kv=4096, heads=128, dim_qk=192, dim_v=128, is_causal=True), ["bfloat16", "float16"]),
    ("ds-v3-b2-8k", dict(batch=2, seqlen_q=8192, seqlen_kv=8192, heads=128, dim_qk=192, dim_v=128, is_causal=True), ["bfloat16"]),
    ("kimi-k2-8k", dict(batch=1, seqlen_q=8192, seqlen_kv=8192, heads=64, dim_qk=192, dim_v=128, is_causal=True), ["bfloat16"]),
    ("ds-v2-lite-3k", dict(batch=4, seqlen_q=3072, seqlen_kv=3072, heads=16, dim_qk=192, dim_v=128, is_causal=True), ["bfloat16"]),
]

VARLEN_ROWS = [
    ("mla-varlen-bwd-smoke", dict(q_lens=[256, 384], kv_lens=[256, 384], heads=8, dim_qk=192, dim_v=128, is_causal=True), ["bfloat16", "float16"]),
    ("ds-v3-8x4k", dict(q_lens=[4096] * 8, kv_lens=[4096] * 8, heads=128, dim_qk=192, dim_v=128, is_causal=True), ["bfloat16", "float16"]),
    ("ds-v3-mixed", dict(q_lens=[512, 1024, 2048, 4096, 8192, 16384], kv_lens=[512, 1024, 2048, 4096, 8192, 16384], heads=128, dim_qk=192, dim_v=128, is_causal=True), ["bfloat16"]),
    ("kimi-k2-4x8k", dict(q_lens=[8192] * 4, kv_lens=[8192] * 4, heads=64, dim_qk=192, dim_v=128, is_causal=True), ["bfloat16"]),
]


def mla_bwd_cases(name):
    rows = DENSE_ROWS if name == "mla_dense_bwd" else VARLEN_ROWS
    cls = MLADenseBwdWorkload if name == "mla_dense_bwd" else MLAVarlenBwdWorkload
    for label, kw, dtypes in rows:
        for dt in dtypes:
            yield f"{label}{{'T': '{dt}'}}", cls(dtype=getattr(torch, dt), **kw)
