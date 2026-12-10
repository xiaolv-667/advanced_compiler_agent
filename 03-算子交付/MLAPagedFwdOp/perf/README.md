# perf

MFU/MBU 数据来自 kernel-only 口径（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
分母为当卡 `peak_cal` 现场标定值 **371.4 TFLOPS / 1563.0 GB/s**。

- `perf.json`：本算子的最终指标
- `opt_log.md`：优化日志（每一步做了什么、拿到多少）
- `perf_records.jsonl`：逐次测量记录
