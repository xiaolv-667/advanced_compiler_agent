# MoEPermuteAlignFwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：MoE 路由对齐，输入 `topk_ids`，按 `num_experts`、`block_size` 输出 `sorted_token_ids`、`expert_ids`、`num_tokens_post_pad`。

## 文件与入口

- `router_ops.py`：本算子入口 `permute_align(topk_ids, num_experts, block_size=64)` 及其 Triton 内核 `_align_counts`、`_align_plan`、`_align_fill`、`_align_scatter`；通过 `ops.py` 的 `MoEPermuteAlignFwdOp(num_experts, block_size)` 适配层调用。同文件还包含无关的 `fused_topk` 实现。
- 源码来自公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed`，文件内容未改动。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 12 例（kimi-k2 / ds-v3 / qwen3-235b 的 t1/t32/t512/t4096）全部 `verified`，官方 Custom 校验通过，`max_abs_err` 为 0。仅做正确性验证，**未做性能计时**。

## 已知限制

正确性优先的初版实现：使用多个独立内核完成计数、规划、填充与散射，未按性能目标调优，也未测性能。
