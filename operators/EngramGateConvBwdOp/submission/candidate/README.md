# EngramGateConvBwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：Engram 门控卷积反向，输入 `dY,H,k,v,rms_w_h,rms_w_v,conv_w,vhat,alpha,rrms_h,rrms_k,rrms_v`，输出 `dH,dk,dv,drms_w_h,drms_w_v,dconv_w`。

## 文件与入口

- `engram.py`：本算子入口 `engram_gate_conv_bwd(dY, H, k, v, rms_w_h, rms_w_v, conv_w, vhat, alpha, rrms_h, rrms_k, rrms_v, eps=1e-6)` 及优化后的 Triton 内核 `_egb_fwd/_egb_gc/_egb_dvn/_egb_grads/_egb_part/_egb_reduce`（保留原 `_egb_weights/_egb_dconvw` 供离线编译清单使用）；通过 `ops.py` 的 `EngramGateConvBwdOp(M, seq_len, d, eps)` 适配层调用。同文件还包含 `engram_decode` 与 `engram_gate_conv_fwd`。
- `linear.py`：`engram.py` 依赖的分块矩阵乘内核。
- 源码基于公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed` 的 `engram.py`，并优化了反向权重/卷积梯度归约路径。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 4 例（`train-s32-float16`、`train-s64-float16`、`train-s128-bfloat16`、`train-s96-bfloat16`）全部 `verified`，`max_abs_err` 最大 0.001953125。

## 本轮优化（开发版）

- 原 `_egb_weights` 与 `_egb_dconvw` 都是 grid=(cdiv(d,BLOCK),) 的单程序（d=256/512/768 时仅 1 个 program）串行遍历全部 rows（32~288），单核分别耗时 11~37µs，占总时间大部分。
- 现合并两者的行循环为 `_egb_part`：按 `PER=4` 行切分为 `ns` 段并沿 d 方向以 256 为块并行，每段只累加本段 rows，输出 `WHp/WVp/DCWp` 部分和；再由 `_egb_reduce` 对部分和做低 UB 占用的循环归约（`BLOCK<=256`，避免 d=768 时 2D tile 超 UB）。
- 开发环境 A/B（Ascend950PR_9579 / CANN 9.2.1 / Python 3.12.16，预热 3 次、采样 5 次、1 GiB 冲刷，**非仓库标准性能环境，未写入 `results.jsonl` 的 `measured` 行**）：4 例延迟分别 42.7→28.8µs、112.8→51.4µs、103.6→48.6µs、371.5→110.8µs，平均 157.65→59.91µs（约 −62%），平均 MBU 0.430%→1.077%；官方 4 例全部通过，最大误差 ≤0.001953125。

## 第二轮优化（v3，自适应分段 + 2D 分块归约）

- `per` 按 `rows` 自适应：`rows<=64` 用 1、`<=160` 用 2、其余用 4，提高小/中形状 `_egb_part` 的 program 并行度；
- `_egb_reduce` 从单 program 逐行循环 32~72 个部分和改为按 `CHUNK_S=8` 分块做 2D 向量化 load+`tl.sum(axis=0)`，降低 UB 占用同时提升归约吞吐。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 4 例 measured：4/4 Verify 通过，平均延迟 52.25µs，平均 MBU **1.238%**（v2 1.073%，目标 80%）；单例 26.65/44.55/41.13/96.65µs。

## 已知限制

`_egb_fwd` / `_egb_grads` 的 RMSNorm 归约仍按行单 program，小 `rows` 下未铺满 56 核；`_egb_part` 仍为分段串行累加，尚未达到 80% MBU 目标。
