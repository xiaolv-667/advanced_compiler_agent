# 性能数据

- 生产报告：`20261214_060916_485646_MLAVarlenBwdOp`（`prof_mode=msprof`，4/4 有效，单次）
- 完整逐 case 数据：`perf.json`
- 调优日志：`opt_log.md`（来自 `examples/mla_varlen_bwd_perf9/perf_opt/`，perf9 p0c）
- 结构化记录：`perf_records.jsonl`（append-only，含 baseline/candidate/final）
- **口径**：T_op = 一次算子调用内全部 launch 的 kernel Task Duration 之和；MFU/MBU 按报告 acceptance。
- **限制**：仓规要求 ≥3 次取中位；本目录为现有最新单次生产报告，未重跑 3 次。`MANIFEST.yaml` 的 `perf.mfu/mbu` 取主 case 的单次值。
