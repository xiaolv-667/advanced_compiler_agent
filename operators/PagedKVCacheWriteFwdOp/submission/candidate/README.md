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

## 第三轮优化（v3，小形状也启用 TPB=4）

- `_write_kv_copy` 的 token 分组阈值从 `n>=2048` 调整为 `n>=64`：decode/gpt-oss 等小形状也由每个 program 处理 4 个 token，减少 program/wave 发射开销；`odd-tokens`（n<64）保持 TPB=1。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 复测：7/7 Exact 通过，平均 MBU **16.956%**（v2 14.701%，目标 90%），平均延迟 27.87µs；llama decode 2.14/2.18µs、gpt-oss 3.86µs、prefill 79.31µs（MBU 52.9%）、FP8 83.07/23.23µs。
- 本轮尝试但回退的无收益方案：FP8 树形编码（持平）、torch FP8 快路径（内核数 17 变慢）、torch `index_copy_` prefill（114.7µs 变慢）、2D tile copy（被标量化 92ms）、TPB=8/2/1（114/80/114µs 变慢）、BLOCK=512/FP8 BLOCK=256（变慢）、copy/FP8 `num_warps`=2/8（持平）。

## 已知限制

FP8 编码中的 15 次阈值循环仍是主要瓶颈（当前 OpenTile 后端不支持 bitcast/log2 加速）；prefill 随机页写 79µs 已接近该写模式下带宽上限；极小用例 ideal 0.005µs 级，MBU 天花板很低。
