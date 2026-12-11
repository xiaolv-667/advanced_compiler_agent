# GQAPagedFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（371.4 TFLOPS / 1563.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

CV 类，fp16、`max_share=1`、无 lcacc ⇒ 向量侧 30.6 条/行（varlen 只有 14.1），且每 task 平均 ~32 个 keys 块。

- **判定**：`failed`
- **MFU** 27.85% / **MBU** 5.07%（达标线 80%）
- 一句话原因：每 task ~32 个 keys 块的 L0C 跨块累加把 PV 变成串行链；且 M=128 下 L0A/L0B/L0C 三块全满，drain（fixpipe）物理上无法跨 stage 做重叠。

## 2. 做了什么

- **修掉静态参考路径的一行 bug**：`T.simd.vadd(accumulated, value, full)` 中 `vadd` 非原地、结果被丢弃（而 online 路径用的 `vmadd` 是原地）⇒ 此前「fp16 静态参考必红」的整套归因全部作废
- **tile-0 冻结参考**（参考值 = 第 0 个 tile 的掩码 max；margin 8→6）⇒ 3.12 → 2.866 ms
- **fp16 lcacc 重评**（参考值冻结后不再 rescale）⇒ 2.866 → 2.730 ms
- **M=128**（`M·key_tile = 128×128 = 16384` 正好等于 L0A 上限）⇒ 2.730 → **2.572 ms**
- 合计：3.5084 → **2.5200 ms**，MFU **20.00% → 27.85%**；M=128 与 M=64 逐位相同（`torch.equal`、max|d|=0）

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
