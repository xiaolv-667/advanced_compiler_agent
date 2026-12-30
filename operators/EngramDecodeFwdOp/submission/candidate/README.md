# EngramDecodeFwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：Engram decode 单步，输入 `e_t,h_t,conv_state,W_K,W_V,rms_w_h,rms_w_v,conv_w`，输出 `y_t,new_conv_state`。

## 文件与入口

- `engram.py`：本算子入口 `engram_decode(e_t, h_t, conv_state, W_K, W_V, rms_w_h, rms_w_v, conv_w, max_conv_len, dilation, eps)` 及其 Triton 内核 `_engram_step`、`_engram_ns`；通过 `ops.py` 的 `EngramDecodeFwdOp(batch, d_mem, d, max_conv_len, conv_kernel_size, dilation, eps)` 适配层调用。同文件还包含 `engram_gate_conv_fwd/backward`。
- `linear.py`：`engram.py` 依赖的分块矩阵乘内核。
- 源码来自公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed`，文件内容未改动。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 3 例（`serving-b1-float16`、`serving-b4-float16`、`serving-b8-bfloat16`）全部 `verified`，`max_abs_err` 最大 0.0078125。仅做正确性验证，**未做性能计时**。

## 已知限制

正确性优先的初版实现：每次调用约 7 个内核，未做融合与性能优化。
