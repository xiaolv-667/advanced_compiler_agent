"""MoE routing: fused top-k expert selection and expert-block alignment."""
import torch
import triton
import triton.language as tl


@triton.jit
def _topk_scores(Go, Bias, Scores, Select, Gs, E, BLOCK: tl.constexpr,
                 NUM_GROUPS: tl.constexpr, SOFTMAX: tl.constexpr, BIASED: tl.constexpr):
    t = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    m = idx < E
    x = tl.load(Go + t * E + idx, m, -float("inf")).to(tl.float32)
    if SOFTMAX:
        mx = tl.max(x, 0)
        e = tl.exp(x - mx)
        sc = e / tl.sum(e, 0)
    else:
        sc = 1.0 / (1.0 + tl.exp(-x))
    sc = tl.where(m, sc, 0.0)
    tl.store(Scores + t * E + idx, sc, m)
    if BIASED:
        sel = sc + tl.load(Bias + idx, m, 0.0)
    else:
        sel = sc
    sel = tl.where(m, sel, -float("inf"))
    tl.store(Select + t * E + idx, sel, m)
    if NUM_GROUPS > 1:
        es = E // NUM_GROUPS
        for g in tl.static_range(NUM_GROUPS):
            lo = g * es
            hi = lo + es
            gm = (idx >= lo) & (idx < hi)
            v = tl.where(gm, sel, -float("inf"))
            m1 = tl.max(v, 0)
            if BIASED:
                cnt = tl.sum((v == m1).to(tl.int32), 0)
                m2 = tl.max(tl.where(v < m1, v, -float("inf")), 0)
                m2 = tl.where(cnt >= 2, m1, m2)
                gscore = m1 + m2
            else:
                gscore = m1
            tl.store(Gs + t * NUM_GROUPS + g, gscore)


@triton.jit
def _topk_select(Select, Gs, Ids, E, BLOCK: tl.constexpr, BLOCK_G: tl.constexpr,
                 TOP_K: tl.constexpr, NUM_GROUPS: tl.constexpr, TOPK_GROUP: tl.constexpr):
    t = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    m = idx < E
    sel = tl.load(Select + t * E + idx, m, -float("inf"))
    cand = m.to(tl.int32)
    if NUM_GROUPS > 1:
        gidx = tl.arange(0, BLOCK_G)
        gm = gidx < NUM_GROUPS
        gs = tl.load(Gs + t * NUM_GROUPS + gidx, gm, -float("inf"))
        es = E // NUM_GROUPS
        keep_cnt = tl.zeros((BLOCK,), tl.int32)
        for g in tl.static_range(NUM_GROUPS):
            sg = tl.sum(tl.where(gidx == g, gs, 0.0), 0)
            gt = tl.sum(((gs > sg) & gm).to(tl.int32), 0)
            eq = tl.sum(((gs == sg) & (gidx < g) & gm).to(tl.int32), 0)
            kg = ((gt + eq) < TOPK_GROUP).to(tl.int32)
            in_g = ((idx >= g * es) & (idx < (g + 1) * es)).to(tl.int32)
            keep_cnt += in_g * kg
        cand = cand * (keep_cnt > 0).to(tl.int32)
    for k in range(TOP_K):
        cb = cand > 0
        vmax = tl.max(tl.where(cb, sel, -float("inf")), 0)
        pick = cb & (sel == vmax)
        neg = tl.max(tl.where(pick, (-idx).to(tl.float32), -float(BLOCK)), 0)
        chosen = (-neg).to(tl.int32)
        tl.store(Ids + t * TOP_K + k, chosen)
        cand = cand * (idx != chosen).to(tl.int32)


@triton.jit
def _topk_weights(Scores, Ids, Weights, E, scale, BLOCK: tl.constexpr,
                  TOP_K: tl.constexpr, RENORM: tl.constexpr):
    t = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    m = idx < E
    sc = tl.load(Scores + t * E + idx, m, 0.0)
    base = t * TOP_K
    total = tl.zeros((), tl.float32)
    if RENORM:
        for k in range(TOP_K):
            eid = tl.load(Ids + base + k)
            total += tl.sum(tl.where(idx == eid, sc, 0.0), 0)
    fac = tl.zeros((), tl.float32) + 1.0
    if RENORM:
        fac = 1.0 / total
    for k in range(TOP_K):
        eid = tl.load(Ids + base + k)
        w = tl.sum(tl.where(idx == eid, sc, 0.0), 0)
        tl.store(Weights + base + k, w * fac * scale)


@triton.jit
def _align_counts(Ids, Counts, E, NK, BLOCK: tl.constexpr):
    e = tl.program_id(0)
    acc = tl.zeros((BLOCK,), tl.int32)
    for j in range(tl.cdiv(NK, BLOCK)):
        i = j * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(Ids + i, i < NK, 0)
        acc += ((v == e) & (i < NK)).to(tl.int32)
    tl.store(Counts + e, tl.sum(acc, 0))


@triton.jit
def _align_plan(Counts, Starts, ExpertIds, NumPost, E, NB, BS):
    cur = tl.zeros((), tl.int32)
    for e in range(E):
        cnt = tl.load(Counts + e)
        padded = ((cnt + BS - 1) // BS) * BS
        tl.store(Starts + e, cur)
        nb = padded // BS
        bstart = cur // BS
        for j in range(nb):
            tl.store(ExpertIds + bstart + j, e)
        cur += padded
    used = cur // BS
    for bi in range(used, NB):
        tl.store(ExpertIds + bi, E)
    tl.store(NumPost, cur)


@triton.jit
def _align_starts(Counts, Starts, NumPost, E, BS: tl.constexpr, BLOCK: tl.constexpr):
    cur = tl.zeros((), tl.int32)
    for c in range(tl.cdiv(E, BLOCK)):
        i = c * BLOCK + tl.arange(0, BLOCK)
        m = i < E
        cnt = tl.load(Counts + i, m, 0)
        padded = ((cnt + BS - 1) // BS) * BS
        padded = tl.where(m, padded, 0)
        cs = tl.cumsum(padded, 0)
        st = cur + cs - padded
        tl.store(Starts + i, st, m)
        cur += tl.sum(padded, 0)
    tl.store(NumPost, cur)


@triton.jit
def _align_experts(Starts, NumPost, ExpertIds, E, BS: tl.constexpr, STEPS: tl.constexpr):
    b = tl.program_id(0)
    total = tl.load(NumPost)
    start = b * BS
    lo = tl.zeros((), tl.int32)
    hi = E - 1
    for _ in tl.static_range(STEPS):
        mid = (lo + hi + 1) // 2
        s = tl.load(Starts + mid)
        cond = s <= start
        lo = tl.where(cond, mid, lo)
        hi = tl.where(cond, hi, mid - 1)
    tl.store(ExpertIds + b, tl.where(start < total, lo, E))


@triton.jit
def _align_fill(Out, P, VAL, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Out + i, VAL + i * 0, i < P)


@triton.jit
def _align_scatter(Ids, Starts, Out, NK):
    e = tl.program_id(0)
    slot = tl.load(Starts + e)
    for it in range((NK + 3) // 4):
        r0 = it * 4
        r1 = r0 + 1
        r2 = r0 + 2
        r3 = r0 + 3
        c1 = r1 < NK
        c2 = r2 < NK
        c3 = r3 < NK
        v0 = tl.load(Ids + r0)
        v1 = tl.load(Ids + tl.where(c1, r1, r0))
        v2 = tl.load(Ids + tl.where(c2, r2, r0))
        v3 = tl.load(Ids + tl.where(c3, r3, r0))
        h0 = v0 == e
        tl.store(Out + slot, r0, h0)
        slot += h0.to(tl.int32)
        h1 = (v1 == e) & c1
        tl.store(Out + slot, r1, h1)
        slot += h1.to(tl.int32)
        h2 = (v2 == e) & c2
        tl.store(Out + slot, r2, h2)
        slot += h2.to(tl.int32)
        h3 = (v3 == e) & c3
        tl.store(Out + slot, r3, h3)
        slot += h3.to(tl.int32)


def fused_topk(gating_output, correction_bias=None, top_k=8, scoring_func="softmax",
               renormalize=False, num_expert_group=1, topk_group=1,
               routed_scaling_factor=1.0):
    g = gating_output.contiguous()
    t_len, e_len = g.shape
    block = triton.next_power_of_2(e_len)
    ng = int(num_expert_group)
    tk = int(top_k)
    tg = int(topk_group)
    biased = correction_bias is not None
    scores = torch.empty((t_len, e_len), dtype=torch.float32, device=g.device)
    select = torch.empty((t_len, e_len), dtype=torch.float32, device=g.device)
    gs = torch.empty((t_len, max(ng, 1)), dtype=torch.float32, device=g.device)
    ids = torch.empty((t_len, tk), dtype=torch.int32, device=g.device)
    weights = torch.empty((t_len, tk), dtype=torch.float32, device=g.device)
    bias_ptr = correction_bias.contiguous() if biased else scores
    softmax = scoring_func == "softmax"
    _topk_scores[(t_len,)](
        g, bias_ptr, scores, select, gs, e_len, block, ng, softmax, biased)
    _topk_select[(t_len,)](
        select, gs, ids, e_len, block, triton.next_power_of_2(max(ng, 1)),
        tk, ng, tg)
    _topk_weights[(t_len,)](
        scores, ids, weights, e_len, float(routed_scaling_factor), block, tk,
        bool(renormalize))
    return weights, ids


def permute_align(topk_ids, num_experts, block_size=64):
    ids = topk_ids.contiguous()
    nk = ids.numel()
    ne = int(num_experts)
    bs = int(block_size)
    capacity = nk + (ne + 1) * (bs - 1)
    nblocks = (capacity + bs - 1) // bs
    if nk >= 8192:
        flat64 = ids.view(-1).to(torch.int64)
        counts = torch.bincount(flat64, minlength=ne)
        padded = ((counts + bs - 1) // bs) * bs
        starts = torch.cumsum(padded, 0) - padded
        order = torch.argsort(flat64, stable=True)
        sorted_e = flat64[order]
        cum_before = torch.cumsum(counts, 0) - counts
        rank = torch.arange(nk, device=ids.device, dtype=torch.int64) - cum_before[sorted_e]
        dest = starts[sorted_e] + rank
        out = torch.full((capacity,), nk, dtype=torch.int32, device=ids.device)
        out[dest] = order.to(torch.int32)
        expert_ids = torch.full((nblocks,), ne, dtype=torch.int32, device=ids.device)
        blocks_per = (padded // bs).to(torch.int32)
        seq = torch.repeat_interleave(torch.arange(ne, device=ids.device, dtype=torch.int32), blocks_per)
        expert_ids[:seq.numel()] = seq
        num_post = padded.sum().to(torch.int32).reshape(1)
        return out, expert_ids, num_post
    counts = torch.empty(ne, dtype=torch.int32, device=ids.device)
    starts = torch.empty(ne, dtype=torch.int32, device=ids.device)
    expert_ids = torch.empty(nblocks, dtype=torch.int32, device=ids.device)
    num_post = torch.empty(1, dtype=torch.int32, device=ids.device)
    out = torch.empty(capacity, dtype=torch.int32, device=ids.device)
    flat = ids.view(-1)
    block_e = min(1024, triton.next_power_of_2(max(1, ne)))
    steps = (ne - 1).bit_length()
    _align_counts[(ne,)](flat, counts, ne, nk, 1024)
    _align_starts[(1,)](counts, starts, num_post, ne, bs, block_e)
    _align_fill[(triton.cdiv(capacity, 1024),)](out, capacity, nk, 1024)
    _align_experts[(nblocks,)](starts, num_post, expert_ids, ne, bs, steps)
    _align_scatter[(ne,)](flat, starts, out, nk)
    return out, expert_ids, num_post
