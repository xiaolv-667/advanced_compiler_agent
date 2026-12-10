# NSAVarlenFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（371.4 TFLOPS / 1563.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

稀疏CV 类，2048 个 task、每 task `count ~ U[1..8]` 个块。

- **判定**：`failed`
- **MFU** 6.24% / **MBU** 13.10%（达标线 50%）
- 一句话原因：剩 373 ns/pair 的跨单元流水链（~94 条 flag/pair）；且 AI=112 < 脊线 237.6 ⇒ 这个 case 本身访存受限，2.01 GFLOP 太小、cube 永远跑不满。

## 2. 做了什么

- **key_tile 32 → 64**（块迭代 7873 → 3936）⇒ 1.08x
- **`vdiv` 的 `exact` → `ftz_true`**（硬件 SFU）⇒ 0.0996 → **0.0893 ms**（最大一笔）
- **normalize 行循环 `range` → `tuple(range)`**（展开设备循环）
- **跨 task 软件流水**（epilogue 延后进下个 task 的 stage 2）⇒ 1.7~2.2%
- **causal TRIM + STAGES 3→4** ⇒ 0.0878 → **0.0867 ms**
- 合计：0.1581 → **0.0867 ms**，MFU **3.42% → 6.24%**

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
