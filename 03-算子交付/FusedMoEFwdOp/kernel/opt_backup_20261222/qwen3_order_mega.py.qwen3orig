"""Device metadata-only qwen3-prefill ExpertOrder fused MegaPass.

Metadata (hist/prefix -> expert order -> ordered inverse) is generated fully on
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
from tileops.kernels.ascend.moe.pre_gate_up_mega import _get_meta
from tileops.kernels.ascend.moe.pre_gate_up_order_mega import make_pre_gate_up_megakernel
from tileops.kernels.ascend.moe.pre_permute import (
    _wide_blocks,
    make_route_wide,
    route_pass_configs,
)

_KEYS = {
    (4096, 8, 128, 4096, 1536, "float16"),
    (4096, 8, 128, 4096, 1536, "bfloat16"),
}
_TORCH_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_WS_CACHE = {}


def _compiler_ready() -> bool:
    return _ascend_transform is not None and hasattr(_ascend_transform, "ScopedMixExtractCube")


def plan_qwen3_order_mega(pre_mega_key):
    if not _compiler_ready() or tilelang is None:
        return None
    if pre_mega_key not in _KEYS:
        return None
    return pre_mega_key


def _make_expert_order(experts: int, threshold: int = 256):
    @T.prim_func
    def order_kernel(
        EndsOrig: T.Tensor((experts,), "int32"),
        Meta: T.Tensor((4,), "int32"),
        OrderSmall: T.Tensor((experts,), "int32"),
        OrderLarge: T.Tensor((experts,), "int32"),
        EndsSmall: T.Tensor((experts,), "int32"),
        EndsLarge: T.Tensor((experts,), "int32"),
        SlotSmall: T.Tensor((experts,), "int32"),
        SlotLarge: T.Tensor((experts,), "int32"),
        OrderOrd: T.Tensor((experts,), "int32"),
        EndsOrd: T.Tensor((experts,), "int32"),
        StartsOrd: T.Tensor((experts,), "int32"),
        StartsOrig: T.Tensor((experts,), "int32"),
        SlotOrd: T.Tensor((experts,), "int32"),
    ):
        with T.Kernel(1) as bx:
            ends_ub = T.alloc_shared((experts,), "int32")
            os_ub = T.alloc_shared((experts,), "int32")
            ol_ub = T.alloc_shared((experts,), "int32")
            es_ub = T.alloc_shared((experts,), "int32")
            el_ub = T.alloc_shared((experts,), "int32")
            ss_ub = T.alloc_shared((experts,), "int32")
            sl_ub = T.alloc_shared((experts,), "int32")
            oo_ub = T.alloc_shared((experts,), "int32")
            eo_ub = T.alloc_shared((experts,), "int32")
            so_ub = T.alloc_shared((experts,), "int32")
            sp_ub = T.alloc_shared((experts,), "int32")
            soid_ub = T.alloc_shared((experts,), "int32")
            meta_ub = T.alloc_shared((4,), "int32")

            T.copy(EndsOrig[0:experts], ends_ub[0:experts])
            T.ascend_set_flag("MTE2_S", 0)
            T.ascend_wait_flag("MTE2_S", 0)
            for e in T.serial(experts):
                ss_ub[e] = 10000
                sl_ub[e] = 10000
                soid_ub[e] = 0
                oo_ub[e] = 0
                os_ub[e] = 0
                ol_ub[e] = 0
                es_ub[e] = 0
                el_ub[e] = 0
                so_ub[e] = 0
                sp_ub[e] = 0

            Es = T.alloc_var("int32", init=0)
            numelS = T.alloc_var("int32", init=0)
            prev = T.alloc_var("int32", init=0)
            end_e = T.alloc_var("int32", init=0)
            size_e = T.alloc_var("int32", init=0)
            for e in T.serial(experts):
                end_e = ends_ub[e]
                size_e = end_e - prev
                prev = end_e
                if size_e <= threshold:
                    Es = Es + 1
                    numelS = numelS + size_e
            total = ends_ub[experts - 1]
            El = T.alloc_var("int32", init=experts - Es)
            numelL = T.alloc_var("int32", init=total - numelS)

            si = T.alloc_var("int32", init=0)
            li = T.alloc_var("int32", init=0)
            cumS = T.alloc_var("int32", init=0)
            cumL = T.alloc_var("int32", init=0)
            prev = 0
            for e in T.serial(experts):
                end_e = ends_ub[e]
                size_e = end_e - prev
                prev = end_e
                if size_e <= threshold:
                    os_ub[si] = e
                    ss_ub[e] = si
                    cumS = cumS + size_e
                    es_ub[si] = cumS
                    si = si + 1
                else:
                    ol_ub[li] = e
                    sl_ub[e] = li
                    cumL = cumL + size_e
                    el_ub[li] = cumL
                    li = li + 1
            for j in T.serial(experts):
                if j >= Es:
                    os_ub[j] = 0
                    es_ub[j] = cumS
                if j >= El:
                    ol_ub[j] = 0
                    el_ub[j] = cumL

            eid = T.alloc_var("int32", init=0)
            idx = T.alloc_var("int32", init=0)
            for slot in T.serial(experts):
                if slot < Es:
                    eid = os_ub[slot]
                    oo_ub[slot] = eid
                    eo_ub[slot] = es_ub[slot]
                    soid_ub[eid] = slot
                else:
                    idx = slot - Es
                    eid = ol_ub[idx]
                    oo_ub[slot] = eid
                    eo_ub[slot] = numelS + el_ub[idx]
                    soid_ub[eid] = slot
            for slot in T.serial(experts):
                if slot == 0:
                    so_ub[slot] = 0
                else:
                    so_ub[slot] = eo_ub[slot - 1]
            for e in T.serial(experts):
                if e == 0:
                    sp_ub[e] = 0
                else:
                    sp_ub[e] = ends_ub[e - 1]
            meta_ub[0] = Es
            meta_ub[1] = El
            meta_ub[2] = numelS
            meta_ub[3] = numelL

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
            T.copy(so_ub[0:experts], StartsOrd[0:experts])
            T.copy(sp_ub[0:experts], StartsOrig[0:experts])
            T.copy(soid_ub[0:experts], SlotOrd[0:experts])

    return order_kernel


def _make_inv_order(num_tokens: int, top_k: int, experts: int, hidden: int):
    blocks = _wide_blocks(num_tokens, hidden, top_k, experts)
    chunk_tokens = (num_tokens + blocks - 1) // blocks
    max_routes = chunk_tokens * top_k
    total_counts = blocks * experts
    routes = num_tokens * top_k

    @T.prim_func
    def inv_order(
        ids: T.Tensor((routes,), "int32"),
        inverse: T.Tensor((routes,), "int32"),
        base: T.Tensor((total_counts,), "int32"),
        SlotOrd: T.Tensor((experts,), "int32"),
        StartsOrd: T.Tensor((experts,), "int32"),
        StartsOrig: T.Tensor((experts,), "int32"),
    ):
        with T.Kernel(blocks) as bx:
            base_ub = T.alloc_shared((experts,), "int32")
            slot_ub = T.alloc_shared((experts,), "int32")
            so_ub = T.alloc_shared((experts,), "int32")
            sg_ub = T.alloc_shared((experts,), "int32")
            cnt_ub = T.alloc_shared((experts,), "int32")
            bord_ub = T.alloc_shared((experts,), "int32")
            ids_ub = T.alloc_shared((max_routes,), "int32")
            inv_ub = T.alloc_shared((max_routes,), "int32")
            t0 = bx * chunk_tokens
            if t0 < num_tokens:
                n_tok = T.min(chunk_tokens, num_tokens - t0)
                n_routes = n_tok * top_k
                r0 = t0 * top_k
                T.copy(ids[r0 : r0 + n_routes], ids_ub[0:n_routes])
                T.copy(base[bx * experts : bx * experts + experts], base_ub)
                T.copy(SlotOrd[0:experts], slot_ub[0:experts])
                T.copy(StartsOrd[0:experts], so_ub[0:experts])
                T.copy(StartsOrig[0:experts], sg_ub[0:experts])
                for e in T.serial(experts):
                    cnt_ub[e] = 0
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                for e in T.serial(experts):
                    s = slot_ub[e]
                    bord_ub[e] = so_ub[s] + base_ub[e] - sg_ub[e]
                for i in T.serial(n_routes):
                    e = ids_ub[i]
                    rank = cnt_ub[e]
                    inv_ub[i] = bord_ub[e] + rank
                    cnt_ub[e] = rank + 1
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
                T.copy(inv_ub[0:n_routes], inverse[r0 : r0 + n_routes])

    return inv_order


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

    order_k = _compile_manual(_make_expert_order(experts, 256))
    inv_order_k = _compile_manual(_make_inv_order(num_tokens, top_k, experts, hidden))
    pre_s = _compile_auto(
        make_pre_gate_up_megakernel(
            num_tokens, top_k, experts, hidden, ffn, dtype_name,
            G=7, tile_m=256, tile_n=256, tile_k=256, stages=2, ring_rows=1792,
        )
    )
    pre_l = _compile_auto(
        make_pre_gate_up_megakernel(
            num_tokens, top_k, experts, hidden, ffn, dtype_name,
            G=7, tile_m=320, tile_n=192, tile_k=128, stages=4, ring_rows=2304,
        )
    )
    down = _compile_auto(
        make_down_post_megakernel(
            numel, experts, hidden, ffn, num_tokens, top_k, dtype_name, dtype_name,
            G=14, tile_m=320, tile_n=192, tile_k=128, stages=4, ring_rows=4480,
            has_bias=False, blocks=28, seen_init=0,
        )
    )

    def i32(shape):
        return torch.empty(shape, dtype=torch.int32, device=device)

    ws = {
        "order": order_k,
        "inv_order": inv_order_k,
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
        "StartsOrd": i32((experts,)),
        "StartsOrig": i32((experts,)),
        "SlotOrd": i32((experts,)),
        "InvOrd": i32((numel,)),
        "ZeroOffset": torch.zeros((1,), dtype=torch.int32, device=device),
        "ringA_s": torch.empty((2, 1792, hidden), dtype=dtype, device=device),
        "ringG_s": torch.empty((2, 1792, 2 * ffn), dtype=dtype, device=device),
        "ringA_l": torch.empty((2, 2304, hidden), dtype=dtype, device=device),
        "ringG_l": torch.empty((2, 2304, 2 * ffn), dtype=dtype, device=device),
        "ring_down": torch.empty((2, 4480, hidden), dtype=dtype, device=device),
        "activated": torch.empty((numel, ffn), dtype=dtype, device=device),
        "dummy_bias_down": torch.empty((experts, hidden), dtype=dtype, device=device),
    }
    _WS_CACHE[ck] = ws
    return ws


def run_qwen3_order_fused(key, hidden_states, w_gate_up, w_down, topk_ids, topk_weights, output):
    num_tokens, top_k, experts, hidden, ffn, dtype_name = key
    device = hidden_states.device
    ws = _get_ws(key, device)
    meta = _get_meta(key, device)
    ids = topk_ids.reshape(-1)
    meta["hist"](ids, meta["counts"])
    meta["prefix"](meta["counts"], meta["base"], meta["ends"], meta["offsets"])
    ws["order"](
        meta["ends"], ws["Meta"], ws["OrderSmall"], ws["OrderLarge"],
        ws["EndsSmall"], ws["EndsLarge"], ws["SlotSmall"], ws["SlotLarge"],
        ws["OrderOrd"], ws["EndsOrd"], ws["StartsOrd"], ws["StartsOrig"], ws["SlotOrd"],
    )
    ws["inv_order"](
        ids, ws["InvOrd"], meta["base"], ws["SlotOrd"], ws["StartsOrd"], ws["StartsOrig"]
    )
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
