# MergeAttentionStatesFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（371.4 TFLOPS / 1563.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

达标的 3 个之一：工作集 818 MB ≫ L2，MBU 94.40% = 贴着 HBM 峰值；代码未做改动。

- **判定**：`direct`
- **MFU** 0.20% / **MBU** 94.40%（达标线 90%）
- 一句话原因：-

## 2. 做了什么

- **代码未做任何改动**（迁移后即为该形态）；实测带宽 1487 GB/s = HBM 峰值的 94.4%
- 剩余 5.6% 是 MTE2 起停 + 边界对齐 + 最后一次写回无法完全隐藏

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
