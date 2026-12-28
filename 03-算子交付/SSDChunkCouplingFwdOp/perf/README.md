# 性能数据

> **当前生效：perf17 L2 缓存提示（2026-12-28 采纳，kernel sha256 `11050f01…`；旧 perf13 `256677b3…` 已备份在运行时 `history_version/`）。**
> 口径：`msopprof --launch-count=1 --warm-up=0 --kernel-name=main`，同窗口交错 A/B；780m/2p7b 取 9 轮中位，grouped 取 5 轮中位；MBU = 声明字节 / 1.6 TB/s 名义 / 实测设备时间；平均值为三 case 等权算术平均。

- **perf17 逐 case 中位（base → l2）**：
  - mamba2-780m：5.164 → **5.051 µs**；MBU 50.76% → **51.90%**（range 4.990–5.105；9/9 配对更快）
  - mamba2-2p7b：7.387 → **7.162 µs**；MBU 70.97% → **73.20%**（range 6.947–7.715；7/9 配对更快）
  - mamba2-grouped-prefill：35.515 → **28.359 µs**；MBU 132.86% → **166.39%**（range 27.463–28.828；5/5 配对更快）
  - 三 case 等权算术平均 MBU **84.86% → 97.16%**（+12.30 点）；加权 MBU **114.53% → 135.69%**；平均耗时 16.022 → **13.524 µs**（−15.6%）
- 精度门：`--level all` L0 9/9、L1 8/8、L2 4/4、boundary 10/10 全过，`max_diff=0.125`。
- 逐 case 优化来源：perf10 row-panel 组合双缓冲；perf11 persistent 组合双缓冲；perf12 half-panel 重块静态展开 + 每任务 L1 staging/MTE2 预取 + 局部 zh=16；perf13 persistent 角块 SimdVF + 局部 zh=16；perf17 三路径 C/B GM→L1 L2 缓存提示（row_panel / persistent `NOTALLOC_KEEP`，half_panel C `NOTALLOC_KEEP` / B `NORMAL_PREF`）。
- 完整逐 case 数据：`perf.json`；perf17 原始 A/B、生成码核对与日志：`tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf17/perf_opt/`（`opt_log.md`、`perf_records.jsonl`、`profiles/final_mbu_summary.json`、`profiles/wl123_l2hints.json`、`profiles/wl12_l2hints_r9.json`）；调优日志：`opt_log.md`。
- 完整调优路线（Stage 3 基线 → perf17，含 perf8/9/14/15/16 无提升轮）：`../perf_opt/调优路线.md`。
- **历史 perf13（旧部署件 `256677b3…`）**：3 次生产 msprof 报告中位 5.143 / 7.336 / 35.192 µs，MBU 50.97 / 71.47 / 134.08%，算术平均 85.51%、加权 115.48%；仍保留在 git 历史与 `opt_log.md`。
- **口径与限制**：perf17 数据来自 msopprof 同窗口交错 A/B，尚未跑正式 3 次生产 msprof 与锁频 Verify；MFU 按同一 FLOPs 与 perf17 新耗时推导（MFU ∝ 1/t）；GPU 同 shape/同 dtype 参考实现对照仍缺（本机无 GPU）。
