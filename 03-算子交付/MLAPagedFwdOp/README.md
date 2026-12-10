# MLAPagedFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（371.4 TFLOPS / 1563.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

CV 类，`dim_v=512` 让 PV 累加器 = 整个 L0C。

- **判定**：`failed`
- **MFU** 41.76% / **MBU** 42.97%（达标线 80%）
- 一句话原因：每 tile 3445 拍的跨单元握手（DMA 只占 359 拍）；且 tasks=128 恒为 2 的幂、28=4×7 ⇒ 8.57% 波次浪费在数学上不可回收。

## 2. 做了什么

- **把 gather 从 QK 的 macro 里拆出来重排**：`fix_score(j+1) → gather_tile(j+2) → consume_tile(j+1) → qk_tile(j+2)` ⇒ **0.5677 → 0.4713 ms（1.20x）**，两槽 L1 就够、数值逐位相同
- 被否掉的 7 条：L0B 轮转双缓冲（3 种组合全部 ≥ 基线）、3 个 L1 KV 槽（差 8,192 B）、5 页环形（+13.7%）、`scores:2`（+6.3%）、`nofix,nop`（−7.8% 但单删任一都更慢）、M=128（L0C 256 KB 顶满）、split-KV（combine ≥ 44 µs）
- 合计：0.5664 → **0.4726 ms**，MFU **34.84% → 41.76%**

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
