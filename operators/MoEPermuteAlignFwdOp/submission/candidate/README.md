# MoEPermuteAlignFwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：MoE 路由对齐，输入 `topk_ids`，按 `num_experts`、`block_size` 输出 `sorted_token_ids`、`expert_ids`、`num_tokens_post_pad`。

## 文件与入口

- `router_ops.py`：本算子入口 `permute_align(topk_ids, num_experts, block_size=64)` 及 Triton 内核 `_align_counts`、`_align_starts`、`_align_experts`、`_align_fill`、`_align_scatter`（保留原 `_align_plan` 供离线编译清单使用）；通过 `ops.py` 的 `MoEPermuteAlignFwdOp(num_experts, block_size)` 适配层调用。同文件还包含无关的 `fused_topk` 实现。
- 源码基于公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed` 的 `router_ops.py`，并优化了 `permute_align` 的规划路径。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 12 例（kimi-k2 / ds-v3 / qwen3-235b 的 t1/t32/t512/t4096）全部 `verified`，官方 Custom 校验通过，`max_abs_err` 为 0。

## 本轮优化（开发版）

- 原 `_align_plan` 为单程序串行遍历专家并用块级标量写 `expert_ids`，在 E=128/384 时耗时 32~148µs。现拆为：
  - `_align_starts`：单程序向量化读取 `counts`、`tl.cumsum` 计算 padded 前缀和并写 `starts` 与 `num_tokens_post_pad`；
  - `_align_experts`：按输出 block 并行（grid=nblocks），每个 program 用二分查找定位所属专家，未用块写 `num_experts`。
- 开发环境 A/B（Ascend950PR_9579 / CANN 9.2.1 / Python 3.12.16，预热 3 次、采样 5 次、1 GiB 冲刷，**非仓库标准性能环境，未写入 `results.jsonl` 的 `measured` 行**）：12 例平均延迟 506.45→438.12 µs，平均 MBU 0.036%→0.092%；t4096 由约 2.26/1.64/1.01 ms 降至 2.13/1.53/0.94 ms。官方 12 例仍全部 Exact/Custom 通过。
- 试过但回退：`_align_scatter` 改为按 token 块 `tl.cumsum` 向量化（反慢约 2 倍）；`_align_scatter` 改用 `tl.atomic_add`（OpenTile/CCE 运行时触发设备错误 507035）。

## 已知限制

`_align_scatter` 仍是主要瓶颈（按专家标量扫描全部 `topk_ids`，t4096 约 0.9~2.1 ms）；正确性优先初版，标准环境 3/15 采样 S3 证据待补。
