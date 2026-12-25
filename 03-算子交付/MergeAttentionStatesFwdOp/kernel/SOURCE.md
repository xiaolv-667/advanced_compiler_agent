# Kernel 来源

- 算子：`MergeAttentionStatesFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`7431a58`
- 基线 kernel commit：`2362d1e`
- **2026-12-22 ~ 12-24 优化增量（fanfangfei）**：更新 `merge_attention_states.py`（默认已含 load4/store0 + v3 body），并给出 4 个变体镜像（gate 门控，默认不生效）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/attention/merge_attention_states.py` | `src/tileops/kernels/ascend/attention/merge_attention_states.py` | `95e8ff05ca051c0cf6b62373e64e5b9e3d27cd5adbd33a2bdcb9a4a0ec68bc84` |
| `kernel/attention/merge_attention_states_cache.py` | `src/tileops/kernels/ascend/attention/merge_attention_states_cache.py` | `e31336e4cabea348e62c235664f0d4f2707c211e177541e0515ac6c60dfd76f4` |
| `kernel/attention/merge_attention_states_l2.py` | `src/tileops/kernels/ascend/attention/merge_attention_states_l2.py` | `cf29db2a6de50b9c25fe8a40ea480631c454a4167f024d6ecc96ea5a5bf66ea3` |
| `kernel/attention/merge_attention_states_v2.py` | `src/tileops/kernels/ascend/attention/merge_attention_states_v2.py` | `4fa9465f1a62f6dac914a528e96bd29eef81867d3b7784d226e921b99acea707` |
| `kernel/attention/merge_attention_states_v3.py` | `src/tileops/kernels/ascend/attention/merge_attention_states_v3.py` | `7c4f31aaf4eb5138126a17c963c794ef5e3613098b82bfa1079524bd45fae9d9` |

## 默认实现与门控

- **默认**（无 env）：`merge_attention_states.py` —— 内容：`l2_cache_ctrl=4`（Sa/Sb/Va/Vb 四条 load）、`l2_cache_ctrl=0`（V/S 两条 store）；`tile_rows(128)=98`、`_value_threads=896`、stages=2；`dim > 0 and dim % 128 == 0` 走 v3 两支（`_merge_rows_body_v3` + `_merge_values_body_v3`：T.SimdVF、`vmul(b,wb)`+`vmadd(dst=a,wa,product)` 对齐 SIMT 的 fmaA），其它 dim（37/96/576/32、dim=0）走原 SIMT；keep 缓冲只给非 128 路径分配。
- **变体（只在 `TILEOPS_MERGE_STATES_IMPL=<name>` 时生效，默认非空才装配）**：`merge_attention_states_cache.py`（l4s0/l0s8/l4s8/l0s0 等 cache 组合）、`merge_attention_states_l2.py`、`merge_attention_states_v2.py`（v2 SIMT 值体）、`merge_attention_states_v3.py`（v3 镜像）。
- ops 侧（`src/tileops/ops/attention/merge_states.py`）**未改动**，本次不随包交付。

## TileOPs-ascend950 落点

- 状态：**待合并到 `TileOPs-ascend950`（验收仓 vendored 快照为旧版）**
- 本次交付为 `TileOPs`（开发仓）快照；验收仓 `TileOPs-ascend950/src/tileops/kernels/ascend/attention/` 需按上表合入。
