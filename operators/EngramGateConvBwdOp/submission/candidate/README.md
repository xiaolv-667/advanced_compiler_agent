# EngramGateConvBwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：Engram 门控卷积反向，输入 `dY,H,k,v,rms_w_h,rms_w_v,conv_w,vhat,alpha,rrms_h,rrms_k,rrms_v`，输出 `dH,dk,dv,drms_w_h,drms_w_v,dconv_w`。

## 文件与入口

- `engram.py`：本算子入口 `engram_gate_conv_bwd(dY, H, k, v, rms_w_h, rms_w_v, conv_w, vhat, alpha, rrms_h, rrms_k, rrms_v, eps=1e-6)` 及其 Triton 内核 `_egb_fwd/_egb_gc/_egb_dvn/_egb_grads/_egb_weights/_egb_dconvw`；通过 `ops.py` 的 `EngramGateConvBwdOp(M, seq_len, d, eps)` 适配层调用。同文件还包含 `engram_decode` 与 `engram_gate_conv_fwd`。
- `linear.py`：`engram.py` 依赖的分块矩阵乘内核。
- 源码来自公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed`，文件内容未改动。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 4 例（`train-s32-float16`、`train-s64-float16`、`train-s128-bfloat16`、`train-s96-bfloat16`）全部 `verified`，`max_abs_err` 最大 0.001953125。仅做正确性验证，**未做性能计时**。

## 已知限制

正确性优先的初版实现，未做融合与性能优化，未测性能。
