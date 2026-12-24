# perf

本算子性能按逐 case 指标做**等权算术平均**（不是全用例时间加权）。
目标指标：MBU；达标线 90%。

- `perf.json`：汇总指标及逐用例 `cases` 数组
- `per_case.json`：逐 case 延迟、MFU、MBU、达标判定与未达标原因
- `perf_records.jsonl`：数据来源记录
- `opt_log.md`：优化日志

口径公式：

- `MFU = flops / latency / 378.4704e12 × 100%`
- `MBU = declared_bytes / latency / 1.6e12 × 100%`
- 汇总值 = 逐 case 指标值的算术平均；每个 case 按目标指标是否 ≥90% 标 `met`，未达标必须写原因。

## 2026-12-24 开发复测

`r34.jsonl` 为首次全量，`r35.jsonl` 为重启后同版全量，按算子从实测记录逐行保留。`environment.json` 记录两轮共用环境、源码与计时程序指纹。每条 `samples_ms` 含 5 个计时值。汇总表使用 R35 完整一轮，`perf_records.jsonl` 另列每例取中位耗时后的 MBU 均值，便于复核。
