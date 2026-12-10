# DeltaNetChunkFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（371.4 TFLOPS / 1563.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

其余类，prep（求逆 + w/u）+ walk（256 步串行）+ o（输出投影）三段。

- **判定**：`failed`
- **MFU** 0.75% / **MBU** 4.85%（达标线 90%）
- 一句话原因：34816 个 64³ 积 × 1.24 µs 的握手税（纯算术地板只需 39 ns/积，握手税 21.6×）+ walk 256 步 × 8 段串行。

## 2. 做了什么

- **prep 上 Cube**（24576 次 element store → `T.dual_copy` DMA；求逆改矩阵乘）⇒ **13.6797 → 3.44 ms**（最大一笔）
- **精确 Neumann 倍积求逆**（`(I+N)^-1 = (I-N)(I+N²)(I+N⁴)(I+N⁸)(I+N^16)(I+N^32)`，`N^64=0` 自然终止，无近似）
- **`prep6`：w/u 合成一个积**（`[w|u] = A_inv @ [βk|βv]`）⇒ prep 1.4458 → 1.4280 ms，逐位相同
- **walk 的 5 个纯 GM 喂入 buffer 1→2 版本** ⇒ walk 2312 → 2267 ns/step
- 合计：13.6797 → **2.2013 ms**，MBU **0.78% → 4.85%**

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
