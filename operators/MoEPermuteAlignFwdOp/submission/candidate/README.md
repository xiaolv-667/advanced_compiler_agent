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

## 第二轮优化（v2，nk>=8192 混合快路径）

- 对 `nk >= 8192`（t4096 等大形状）改走 torch `bincount + stable argsort + scatter` 快路径：`argsort(flat, stable=True)` 得到按专家分组的稳定顺序，配合 `cumsum` 计算 padded 起点与组内 rank，直接填 `sorted_token_ids` 与 `expert_ids`；小/中形状保留上面的 OpenTile/Triton plan 路径，避免额外 33 个小 torch 内核的启动开销。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 12 例 measured：12/12 Custom 校验通过，平均 MBU **0.1128%**（前一轮 0.0915%，目标 90%），单例延迟 17.9~226.1µs；t4096 三个用例延迟从 936~2129µs 降到 187~226µs（MBU 约 0.01%→0.10%）。

## 第三轮优化（v3，scatter 4 路展开）

- 小/中形状的 `_align_scatter` 从逐 token 标量循环改为每次处理 4 个 token（带尾部边界 mask），减少循环控制开销并提升 ILP；保持每个专家内 token 顺序严格升序。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 12 例 measured：12/12 Custom 通过，平均延迟 103.70µs，平均 MBU **0.1140%**（v2 0.1128%，目标 90%）；t512 三例从 ~105~224µs 降到 ~105~208µs，t4096 保持 187~226µs 快路径。

## 已知限制

小/中形状（t1/t32/t512）仍受 `_align_scatter` 单 program/专家扫描限制；t512 只有部分模型形状适配快路径，后续继续评估 8 路展开/自适应阈值。
