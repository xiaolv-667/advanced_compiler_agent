"""Device metadata-only qwen3-prefill ExpertOrder fused MegaPass.

Metadata (hist -> ordered prefix -> ordered inverse) is generated fully on
device with no weight copies.  The small (rows<=256) experts run the
256x256x256 st2 pre+gate_up mega kernel and the large experts run the
320x192x128 st4 kernel; both write into the same globally ordered activated
buffer consumed by the ordered down_post_mega kernel.
"""

import torch

try:
    import tilelang
    import tilelang.ascend.language as T
    import tilelang.ascend.transform as _ascend_transform
except Exception:  # pragma: no cover
    tilelang = None
    T = None
    _ascend_transform = None

from tileops.kernels.ascend.moe.down_post_order_mega import make_down_post_megakernel
from tileops.kernels.ascend.moe.pre_gate_up_order_mega import make_pre_gate_up_megakernel
from tileops.kernels.ascend.moe.pre_permute import (
    _wide_blocks,
    route_pass_configs,
)

_KEYS = {
    (4096, 8, 128, 4096, 1536, "float16"),
    (4096, 8, 128, 4096, 1536, "bfloat16"),
}
_TORCH_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_WS_CACHE = {}


def _compiler_ready() -> bool:
    return _ascend_transform is not None and hasattr(_ascend_transform, "MoeRingExtract")


def plan_qwen3_order_mega(pre_mega_key):
    if not _compiler_ready() or tilelang is None:
        return None
    if pre_mega_key not in _KEYS:
        return None
    return pre_mega_key


def _make_expert_order(experts: int, blocks: int, threshold: int = 256):
    # Base[bx, e] is already in sorted row space, indexed by the original expert ID.
    total_counts = blocks * experts
    chunks = experts // 64

    @T.prim_func
    def order_kernel(
        Counts: T.Tensor((total_counts,), "int32"),
        Base: T.Tensor((total_counts,), "int32"),
        Meta: T.Tensor((4,), "int32"),
        OrderSmall: T.Tensor((experts,), "int32"),
        OrderLarge: T.Tensor((experts,), "int32"),
        EndsSmall: T.Tensor((experts,), "int32"),
        EndsLarge: T.Tensor((experts,), "int32"),
        SlotSmall: T.Tensor((experts,), "int32"),
        SlotLarge: T.Tensor((experts,), "int32"),
        OrderOrd: T.Tensor((experts,), "int32"),
        EndsOrd: T.Tensor((experts,), "int32"),
        SlotOrd: T.Tensor((experts,), "int32"),
    ):
        with T.Kernel(1) as bx:
            cnt_all = T.alloc_shared((total_counts,), "int32")
            base_all = T.alloc_shared((total_counts,), "int32")
            tot_ub = T.alloc_shared((experts,), "int32")
            cur_ub = T.alloc_shared((experts,), "int32")
            os_ub = T.alloc_shared((experts,), "int32")
            ol_ub = T.alloc_shared((experts,), "int32")
            es_ub = T.alloc_shared((experts,), "int32")
            el_ub = T.alloc_shared((experts,), "int32")
            ss_ub = T.alloc_shared((experts,), "int32")
            sl_ub = T.alloc_shared((experts,), "int32")
            oo_ub = T.alloc_shared((experts,), "int32")
            eo_ub = T.alloc_shared((experts,), "int32")
            soid_ub = T.alloc_shared((experts,), "int32")
            meta_ub = T.alloc_shared((4,), "int32")

            T.copy(Counts, cnt_all)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                full = T.simd.pset(32)
                for c in range(chunks):
                    acc = T.simd.alloc_local(1, "int32")
                    acc[0] = T.simd.vdup(0, "int32", full)
                    for b in T.serial(blocks):
                        acc[0] = T.simd.vadd(
                            acc[0], T.simd.vld(cnt_all[b * experts + c * 64]), full
                        )
                    T.simd.vsts(tot_ub[c * 64], acc[0], full)
            T.ascend_set_flag("V_S", 0)
            T.ascend_wait_flag("V_S", 0)
            Es = T.alloc_var("int32", init=0)
            numelS = T.alloc_var("int32", init=0)
            for e in T.serial(experts):
                if tot_ub[e] <= threshold:
                    Es = Es + 1
                    numelS = numelS + tot_ub[e]

            si = T.alloc_var("int32", init=0)
            li = T.alloc_var("int32", init=0)
            cumS = T.alloc_var("int32", init=0)
            cumL = T.alloc_var("int32", init=0)
            for e in T.serial(experts):
                size_e = tot_ub[e]
                if size_e <= threshold:
                    cur_ub[e] = cumS
                    cumS = cumS + size_e
                    os_ub[si] = e
                    es_ub[si] = cumS
                    ss_ub[e] = si
                    sl_ub[e] = 10000
                    oo_ub[si] = e
                    eo_ub[si] = cumS
                    soid_ub[e] = si
                    si = si + 1
                else:
                    cur_ub[e] = numelS + cumL
                    cumL = cumL + size_e
                    ol_ub[li] = e
                    el_ub[li] = cumL
                    ss_ub[e] = 10000
                    sl_ub[e] = li
                    oo_ub[Es + li] = e
                    eo_ub[Es + li] = numelS + cumL
                    soid_ub[e] = Es + li
                    li = li + 1

            # Each per-block prefix now starts at the expert's ordered offset.
            T.ascend_set_flag("S_V", 0)
            T.ascend_wait_flag("S_V", 0)
            with T.SimdVF():
                full = T.simd.pset(32)
                for c in range(chunks):
                    cur = T.simd.alloc_local(1, "int32")
                    cur[0] = T.simd.vld(cur_ub[c * 64])
                    for b in T.serial(blocks):
                        T.simd.vsts(base_all[b * experts + c * 64], cur[0], full)
                        cur[0] = T.simd.vadd(
                            cur[0], T.simd.vld(cnt_all[b * experts + c * 64]), full
                        )
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(base_all, Base)
            # A final partial group reads padded ends in the gate's AIV epilogue.
            for j in T.serial(experts - Es):
                os_ub[Es + j] = 0
                es_ub[Es + j] = cumS
            for j in T.serial(Es):
                ol_ub[experts - Es + j] = 0
                el_ub[experts - Es + j] = cumL
            meta_ub[0] = Es
            meta_ub[1] = experts - Es
            meta_ub[2] = cumS
            meta_ub[3] = cumL

            T.ascend_set_flag("S_MTE3", 0)
            T.ascend_wait_flag("S_MTE3", 0)
            T.copy(meta_ub[0:4], Meta[0:4])
            T.copy(os_ub[0:experts], OrderSmall[0:experts])
            T.copy(ol_ub[0:experts], OrderLarge[0:experts])
            T.copy(es_ub[0:experts], EndsSmall[0:experts])
            T.copy(el_ub[0:experts], EndsLarge[0:experts])
            T.copy(ss_ub[0:experts], SlotSmall[0:experts])
            T.copy(sl_ub[0:experts], SlotLarge[0:experts])
            T.copy(oo_ub[0:experts], OrderOrd[0:experts])
            T.copy(eo_ub[0:experts], EndsOrd[0:experts])
            T.copy(soid_ub[0:experts], SlotOrd[0:experts])

    return order_kernel


def _make_rank_kernels(num_tokens: int, top_k: int, experts: int, blocks: int):
    chunk = (num_tokens + blocks - 1) // blocks
    capacity = (chunk * top_k + 63) // 64 * 64
    routes = num_tokens * top_k
    total_counts = blocks * experts

    @T.prim_func
    def hist_rank(
        ids: T.Tensor((routes,), "int32"),
        counts: T.Tensor((total_counts,), "int32"),
        rank: T.Tensor((routes,), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            cnt_ub = T.alloc_shared((experts,), "int32")
            ids_ub = T.alloc_shared((capacity,), "int32")
            rank_ub = T.alloc_shared((capacity,), "int32")
            r0 = bx * chunk * top_k
            take = T.min(routes - r0, chunk * top_k)
            T.copy(ids[r0 : r0 + take], ids_ub[0:take])
            T.ascend_set_flag("MTE2_S", 0)
            for e in T.serial(experts):
                cnt_ub[e] = 0
            T.ascend_wait_flag("MTE2_S", 0)
            # Before incrementing, the count is this route's stable local rank.
            for i in T.serial(take):
                e = ids_ub[i]
                prev = cnt_ub[e]
                rank_ub[i] = prev
                cnt_ub[e] = prev + 1
            T.ascend_set_flag("S_MTE3", 0)
            T.ascend_wait_flag("S_MTE3", 0)
            T.copy(cnt_ub, counts[bx * experts : bx * experts + experts])
            T.copy(rank_ub[0:take], rank[r0 : r0 + take])

    @T.prim_func
    def inv_order(
        ids: T.Tensor((routes,), "int32"),
        inverse: T.Tensor((routes,), "int32"),
        base: T.Tensor((total_counts,), "int32"),
        rank: T.Tensor((routes,), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            base_ub = T.alloc_shared((experts,), "int32")
            ids_ub = T.alloc_shared((capacity,), "int32")
            rank_ub = T.alloc_shared((capacity,), "int32")
            inv_ub = T.alloc_shared((capacity,), "int32")
            r0 = bx * chunk * top_k
            take = T.min(routes - r0, chunk * top_k)
            T.copy(ids[r0 : r0 + take], ids_ub[0:take])
            T.copy(rank[r0 : r0 + take], rank_ub[0:take])
            T.copy(base[bx * experts : bx * experts + experts], base_ub)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                for c in T.serial(T.ceildiv(take, 64)):
                    start = c * 64
                    valid = T.simd.update_mask(T.min(take - start, 64), 32)
                    idx = T.reinterpret("uint32x64", T.simd.vld(ids_ub[start]))
                    offset = T.simd.vgather2(base_ub[0], idx, valid)
                    global_rank = T.simd.vadd(offset, T.simd.vld(rank_ub[start]), valid)
                    T.simd.vsts(inv_ub[start], global_rank, valid)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(inv_ub[0:take], inverse[r0 : r0 + take])

    return hist_rank, inv_order


def _compile_manual(fn):
    return tilelang.compile(fn, target="ascend", out_idx=[], pass_configs=route_pass_configs())


def _compile_auto(fn):
    return tilelang.compile(
        fn,
        target="ascend",
        out_idx=[],
        pass_configs={
            "tl.enable_auto_schedule": True,
            "tl.disable_thread_storage_sync": False,
            "tl.enable_fast_math": False,
        },
    )


def _get_ws(key, device):
    ck = (key, device)
    ws = _WS_CACHE.get(ck)
    if ws is not None:
        return ws
    num_tokens, top_k, experts, hidden, ffn, dtype_name = key
    dtype = _TORCH_DTYPE[dtype_name]
    numel = num_tokens * top_k

    # Small experts have <=256 rows each. Any large or down superstep may
    # span the whole routing. Pad the slot pitch by the old working-set stride
    # instead of aliasing slots exactly numel rows apart.
    small_rows = 7 * 256
    large_rows = numel + 2304
    down_rows = numel + 4480
    blocks = _wide_blocks(num_tokens, hidden, top_k, experts)
    order_k = _compile_manual(_make_expert_order(experts, blocks))
    hist_rank, inv_order = _make_rank_kernels(num_tokens, top_k, experts, blocks)
    pre_s = _compile_auto(
        make_pre_gate_up_megakernel(
            num_tokens, top_k, experts, hidden, ffn, dtype_name,
            G=7, tile_m=256, tile_n=256, tile_k=256, stages=2, ring_rows=small_rows,
        )
    )
    pre_l = _compile_auto(
        make_pre_gate_up_megakernel(
            num_tokens, top_k, experts, hidden, ffn, dtype_name,
            G=7, tile_m=320, tile_n=192, tile_k=128, stages=4, ring_rows=large_rows,
        )
    )
    down = _compile_auto(
        make_down_post_megakernel(
            numel, experts, hidden, ffn, num_tokens, top_k, dtype_name, dtype_name,
            G=14, tile_m=320, tile_n=192, tile_k=128, stages=4, ring_rows=down_rows,
            has_bias=False, blocks=28, seen_init=0,
        )
    )

    def i32(shape):
        return torch.empty(shape, dtype=torch.int32, device=device)

    ws = {
        "order": order_k,
        "hist_rank": _compile_manual(hist_rank),
        "inv_order": _compile_manual(inv_order),
        "counts": i32((blocks * experts,)),
        "base": i32((blocks * experts,)),
        "rank": i32((numel,)),
        "pre_s": pre_s,
        "pre_l": pre_l,
        "down": down,
        "Meta": i32((4,)),
        "OrderSmall": i32((experts,)),
        "OrderLarge": i32((experts,)),
        "EndsSmall": i32((experts,)),
        "EndsLarge": i32((experts,)),
        "SlotSmall": i32((experts,)),
        "SlotLarge": i32((experts,)),
        "OrderOrd": i32((experts,)),
        "EndsOrd": i32((experts,)),
        "SlotOrd": i32((experts,)),
        "InvOrd": i32((numel,)),
        "ZeroOffset": torch.zeros((1,), dtype=torch.int32, device=device),
        "ringA_s": torch.empty((2, small_rows, hidden), dtype=dtype, device=device),
        "ringG_s": torch.empty((2, small_rows, 2 * ffn), dtype=dtype, device=device),
        "ringA_l": torch.empty((2, large_rows, hidden), dtype=dtype, device=device),
        "ringG_l": torch.empty((2, large_rows, 2 * ffn), dtype=dtype, device=device),
        "ring_down": torch.empty((2, down_rows, hidden), dtype=dtype, device=device),
        "activated": torch.empty((numel, ffn), dtype=dtype, device=device),
        "dummy_bias_down": torch.empty((experts, hidden), dtype=dtype, device=device),
    }
    _WS_CACHE[ck] = ws
    return ws


def run_qwen3_order_fused(key, hidden_states, w_gate_up, w_down, topk_ids, topk_weights, output):
    num_tokens, top_k, experts, hidden, ffn, dtype_name = key
    device = hidden_states.device
    ws = _get_ws(key, device)
    ids = topk_ids.reshape(-1)
    ws["hist_rank"](ids, ws["counts"], ws["rank"])
    ws["order"](
        ws["counts"], ws["base"], ws["Meta"], ws["OrderSmall"], ws["OrderLarge"],
        ws["EndsSmall"], ws["EndsLarge"], ws["SlotSmall"], ws["SlotLarge"],
        ws["OrderOrd"], ws["EndsOrd"], ws["SlotOrd"],
    )
    ws["inv_order"](ids, ws["InvOrd"], ws["base"], ws["rank"])
    ws["pre_s"](
        hidden_states, w_gate_up, ws["EndsSmall"], topk_ids, ws["InvOrd"],
        ws["OrderSmall"], ws["SlotSmall"], ws["ZeroOffset"], ws["Meta"][0:1],
        ws["ringA_s"], ws["ringG_s"], ws["activated"],
    )
    ws["pre_l"](
        hidden_states, w_gate_up, ws["EndsLarge"], topk_ids, ws["InvOrd"],
        ws["OrderLarge"], ws["SlotLarge"], ws["Meta"][2:3], ws["Meta"][1:2],
        ws["ringA_l"], ws["ringG_l"], ws["activated"],
    )
    ws["down"](
        ws["activated"], w_down, ws["dummy_bias_down"], ws["EndsOrd"], topk_ids,
        topk_weights, ws["InvOrd"], ws["OrderOrd"], ws["SlotOrd"], ws["ring_down"], output,
    )
