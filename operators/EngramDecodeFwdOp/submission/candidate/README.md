# EngramDecodeFwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：Engram decode 单步，输入 `e_t,h_t,conv_state,W_K,W_V,rms_w_h,rms_w_v,conv_w`，输出 `y_t,new_conv_state`。

## 文件与入口

- `engram.py`：本算子入口 `engram_decode(e_t, h_t, conv_state, W_K, W_V, rms_w_h, rms_w_v, conv_w, max_conv_len, dilation, eps)` 及优化后的 Triton 内核 `_engram_matvec`、`_engram_step_ns`（保留原 `_engram_step`、`_engram_ns` 供离线编译清单使用）；通过 `ops.py` 的 `EngramDecodeFwdOp(batch, d_mem, d, max_conv_len, conv_kernel_size, dilation, eps)` 适配层调用。同文件还包含 `engram_gate_conv_fwd/backward`。
- `linear.py`：`engram.py` 依赖的分块矩阵乘内核（`bmm` 未被 decode 路径调用后保留给同文件其他算子）。
- 源码基于公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed` 的 `engram.py`，并优化了 `engram_decode`。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 3 例（`serving-b1-float16`、`serving-b4-float16`、`serving-b8-bfloat16`）全部 `verified`，`max_abs_err` 最大 0.00048828125。

## 本轮优化（开发版）

- 原路径：2 次权重转置连续化 + 2 次 `bmm` + `k.to(dtype)` 转换 + `_engram_step` + `_engram_ns`，共 7 个内核。
- 现改为 2 个内核：
  - `_engram_matvec`：把 `e_t @ W_K` 与 `e_t @ W_V` 合在一次 2D 分块矩阵乘中计算（按 d 方向分块、循环输入块），同时完成 `k` 的目标 dtype 舍入；
  - `_engram_step_ns`：把原 `_engram_step` 与 `_engram_ns` 合并，在寄存器内完成 RMSNorm/gate/conv 输出并直接写 `y` 与 `new_conv_state`，去掉中间 `vhat_n` 全局缓冲。
- 开发环境 A/B（Ascend950PR_9579 / CANN 9.2.1 / Python 3.12.16，预热 3 次、采样 5 次、1 GiB 冲刷，**非仓库标准性能环境，未写入 `results.jsonl` 的 `measured` 行**）：3 例延迟分别 29.19→18.44µs、39.35→30.54µs、30.72→21.47µs，平均 33.09→23.48µs（约 −29%），内核数 7→2；官方 3 例全部通过，最大误差 ≤0.00048828125。

## 第二轮优化（v3，matvec BD=64）

- 将 `_engram_matvec` 的输出方向分块 `BD` 从 128 降到 64，增加 program 并行度（d=256 时 grid_y 由 2 变 4；尝试 BD=32 变慢已回退）。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 3 例 measured：3/3 Verify 通过，平均延迟 19.87µs，平均 MBU **3.373%**（v2 2.834%，目标 90%）；单例延迟 15.65/25.32/18.64µs。

## 第三轮优化（v4，state copy 并行化）

- 把 `_engram_step_ns` 拆为 `_engram_step_only`（每 batch 计算 y 并把 `vn` 写入小型 `vn_buf`）与 `_engram_state_copy`（grid=`(batch, MAXL)`，每行一个 program 并行写 `new_conv_state`，按原 `_engram_ns` 语义从旧 state 移位或取 `vn_buf`），避免单 program 串行 MAXL 行写入；修复了早期双写 new_state 的 mask 问题。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 3 例 measured：3/3 Verify 通过，平均延迟 **16.14µs**，平均 MBU **4.217%**（v3 3.373%，目标 90%）。

## 已知限制

matvec 仍为每个输出块循环 `d_mem`；3 个内核的启动开销在小 batch 仍占较大比例，后续继续合并/调块。
