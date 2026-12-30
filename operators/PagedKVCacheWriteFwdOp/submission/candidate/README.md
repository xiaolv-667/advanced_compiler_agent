# PagedKVCacheWriteFwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：按 `slot_mapping` 将 `k/v` 写入 paged KV 缓存 `k_pages/v_pages`，支持 FP16/BF16 与 FP8 量化缓存（带 `k_scale/v_scale`）。

## 文件与入口

- `kv_cache_ops.py`：本算子入口 `paged_kv_write(k, v, k_pages, v_pages, slot_mapping, k_scale=None, v_scale=None)` 及 Triton 内核 `_write_kv_copy`、`_write_kv_fp8`（保留原 `_write_copy`、`_write_fp8` 供离线编译清单使用）；通过 `ops.py` 的 `PagedKVCacheWriteFwdOp`（staticmethod）适配层调用。同文件还包含 `paged_kv_gather`、`mla_kv_write`。
- 源码基于公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed` 的 `kv_cache_ops.py`，并优化了 `paged_kv_write` 写入路径。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 7 例（含 2 例 `qwen3-235b-fp8-*` FP8 缓存用例）全部 `verified`，`max_abs_err` 为 0（官方校验为 `Exact(rtol=0, atol=0)`，逐位一致）。

## 本轮优化（开发版）

- 将 K/V 两次写入融合为单内核 `_write_kv_copy` / `_write_kv_fp8`，并直接读取 int64 `slot_mapping`，去掉类型转换内核与一次内核启动（每次调用内核数 3 → 1）。
- `RW`、`BLOCK` 改为编译期常量，按 `rw` 取 `BLOCK = min(1024, next_power_of_2(rw))`，rw=512 的 FP8 用例不再浪费一半 lane。
- 开发环境 A/B（Ascend950PR_9579 / CANN 9.2.1 / Python 3.12.16 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1；预热 3 次、采样 5 次、1 GiB 冲刷，**非仓库标准性能环境，未写入 `results.jsonl` 的 `measured` 行**）：7 例平均延迟 63.13→33.12 µs，平均 MBU 6.36%→13.22%，各例均通过 `Exact` 校验。
- 试过但回退：`BLOCK` 上限 512（rw=1024 用例回退，平均延迟 45.0 µs）；FP8 指数 bitcast、`log2/floor` 编码（当前 OpenTile 后端 `npu.cast`/`npu.floor` 无法降到 CCE）。

## 第二轮优化（v2，prefill TPB=4）

- `_write_kv_copy` 增加 `TPB` 编译期参数：当 `n >= 2048` 时每个 program 连续处理 4 个 token（小形状保持 TPB=1），减少 prefill 的 program 发射/调度开销；FP8 路径保持独立实现。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 7 例 measured：7/7 Exact 校验通过，平均 MBU **14.701%**（v1 12.279%，目标 90%），平均延迟 28.43µs；prefill 114.01→79.15µs（MBU 36.82%→53.05%），单例延迟 1.32~82.94µs，平均 MBU 提升主要来自 prefill 路径。

## 已知限制

FP8 编码中的 15 次阈值循环仍是主要瓶颈（当前 OpenTile 后端不支持 bitcast/log2 加速）；小用例（ideal 0.005~0.66µs）受启动/执行下界限制，MBU 天花板很低；标准环境官方 3/15 证据已写入 `results.jsonl`/`environment.json`。
