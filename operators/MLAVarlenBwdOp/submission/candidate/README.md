# MLAVarlenBwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：varlen MLA 反向，按 `cu_seqlens_q/cu_seqlens_kv` 分段处理，输入 `do,q,k,v,o,lse,cu_seqlens_q,cu_seqlens_kv`，输出 `dq,dk,dv`。

## 文件与入口

- `mla_bwd_ops.py`：本算子入口 `mla_varlen_bwd(do, q, k, v, o, lse, cu_seqlens_q, cu_seqlens_kv, is_causal=False, sm_scale=None, validate_inputs=False)`，以及同文件内的 `mla_dense_bwd`；通过 `ops.py` 的 `MLAVarlenBwdOp` 适配层调用。反向按请求/头块/行块 Python 循环调用 `bmm_dyn` 与 `_gqa_sink_softmax` 等 Triton 内核。
- `linear.py`、`gqa_paged_varlen.py`、`gqa_dense.py`：上述内核依赖的分块矩阵乘与 softmax 实现。
- 源码基于公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed`，其中 `linear.py` 的 `_bmm_dyn` 已优化为 128×128×64 分块。`mla_bwd_ops.py` 后半部分保留参考 workload 辅助类，运行时需要 `workloads` 参考快照在 `PYTHONPATH`。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 4 例（`ds-v3-8x4k-bfloat16`、`ds-v3-8x4k-float16`、`ds-v3-mixed-bfloat16`、`kimi-k2-4x8k-bfloat16`）全部 `verified`，`max_abs_err` 最大 0.03125。仅做正确性验证，**未做性能计时**。

## 本轮优化（v2，_bmm_dyn 128 分块）

- 原 `_bmm_dyn` 使用 32×32×32 小块，varlen 反向 mixed 形状单次调用产生约 2.3 万个内核；
- 将 `_bmm_dyn` 改为 **128×128×64** 分块（保持 7 参接口和 `A @ B^T` 语义，带尾部 mask），大幅减少 GEMM program 数和 K 循环次数；
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 4 例 measured：4/4 Verify 通过，平均延迟 **2214.7ms**（基线 5727.4ms，约 2.6×），平均 MFU **2.474%**（基线 0.940%，约 2.6×），平均 MBU 0.318%；单例 1495.1~4360.6ms。

## 已知限制

Python slab/头分块循环与 slab 内多次 `contiguous/permute` 仍产生大量小内核；`_bmm_dyn` 的 BK 和布局尚未进一步调优。
