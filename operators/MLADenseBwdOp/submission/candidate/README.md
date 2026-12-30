# MLADenseBwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：dense MLA 反向，输入 `do,q,k,v,o,lse`，输出 `dq,dk,dv`。

## 文件与入口

- `mla_bwd_ops.py`：本算子入口 `mla_dense_bwd(do, q, k, v, o, lse, is_causal=False, sm_scale=None)`，以及同文件内的 `mla_varlen_bwd`；通过 `ops.py` 的 `MLADenseBwdOp(is_causal, sm_scale)` 适配层调用。反向按头块/行块 Python 循环调用 `bmm_dyn` 与 `_gqa_sink_softmax` 等 Triton 内核。
- `linear.py`、`gqa_paged_varlen.py`、`gqa_dense.py`：上述内核依赖的分块矩阵乘与 softmax 实现。
- 源码来自公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed`，文件内容未改动。`mla_bwd_ops.py` 后半部分保留参考 workload 辅助类，运行时需要 `workloads` 参考快照在 `PYTHONPATH`。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 5 例（`ds-v3-4k-bfloat16`、`ds-v3-4k-float16`、`ds-v3-b2-8k-bfloat16`、`kimi-k2-8k-bfloat16`、`ds-v2-lite-3k-bfloat16`）全部 `verified`，`max_abs_err` 最大 0.03125。仅做正确性验证，**未做性能计时**。

## 已知限制

正确性优先的初版实现：Python slab 循环导致单次调用产生大量内核（8k 形状约数千次），大量中间张量搬运，未做内核融合或性能优化。
