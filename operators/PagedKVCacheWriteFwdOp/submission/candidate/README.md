# PagedKVCacheWriteFwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：按 `slot_mapping` 将 `k/v` 写入 paged KV 缓存 `k_pages/v_pages`，支持 FP16/BF16 与 FP8 量化缓存（带 `k_scale/v_scale`）。

## 文件与入口

- `kv_cache_ops.py`：本算子入口 `paged_kv_write(k, v, k_pages, v_pages, slot_mapping, k_scale=None, v_scale=None)` 及其 Triton 内核 `_write_copy`、`_write_fp8`；通过 `ops.py` 的 `PagedKVCacheWriteFwdOp`（staticmethod）适配层调用。同文件还包含 `paged_kv_gather`、`mla_kv_write`。
- 源码来自公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed`，文件内容未改动。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 7 例（含 2 例 `qwen3-235b-fp8-*` FP8 缓存用例）全部 `verified`，`max_abs_err` 为 0。仅做正确性验证，**未做性能计时**。

## 已知限制

正确性优先的初版实现，未针对 prefill/decode 做 tile、缓存或融合优化，未测性能。
