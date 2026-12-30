# EngramGateConvFwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：Engram 门控卷积前向，输入 `H,k,v,rms_w_h,rms_w_v,conv_w`，输出 `Y,vhat,alpha,rrms_h,rrms_k,rrms_v`。

## 文件与入口

- `engram.py`：本算子入口 `engram_gate_conv_fwd(H, k, v, rms_w_h, rms_w_v, conv_w, eps=1e-6)` 及其 Triton 内核 `_engram_gf_step`、`_engram_gf_out`；通过 `ops.py` 的 `EngramGateConvFwdOp(M, seq_len, d, eps)` 适配层调用。同文件还包含 `engram_decode` 与 `engram_gate_conv_bwd`。
- `linear.py`：`engram.py` 依赖的分块矩阵乘内核。
- 源码基于公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed`，并优化了 `_engram_gf_step` 的归约顺序。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 4 例（`train-s32-float16`、`train-s64-float16`、`train-s128-bfloat16`、`train-s96-bfloat16`）全部 `verified`，`max_abs_err` 最大 0.001953125。

## 本轮优化（v2，step 归约重排）

- 原 `_engram_gf_step` 的依赖链为 `h→sum→rrh→hn`、`k→sum→rrk→kn`、`dot→alpha`、`vhat→cast→sum→rrv`；
- 改为一次性并行计算 `S_hh=sum(h²)`、`S_kk=sum(k²)`、`S_hk=sum(h*k*rh²)`，再统一算 `rrh/rrk/alpha`（数学等价），保留 `vt` 的 bf16/fp16 舍入及 `sum(vt²)`，输出误差与原实现一致；
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 4 例 measured：4/4 Verify 通过，平均延迟 **15.10µs**，平均 MBU **2.676%**（基线 2.417%）；单例 8.01/12.72/12.40/27.27µs。
- 试过并回退：单内核重算融合（40.1µs 变慢）、out 分块滚动窗口 R=4/R=2（17.96/17.11µs）、vhat_n 半精度存储（18.22µs）、`num_warps=1/2/8`（均持平/略慢）、`tl.rsqrt`（持平）。

## 已知限制

`_engram_gf_step` 仍按行单 program，小形状未铺满 56 核；`_engram_gf_out` 仍每行加载 4 次 `vhat_n`，尚未达到 80% MBU 目标。
