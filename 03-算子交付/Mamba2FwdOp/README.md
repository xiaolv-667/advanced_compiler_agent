# Mamba2FwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（371.4 TFLOPS / 1563.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

其余类，七个 kernel：scan / weighted_x / state_gemm / passing / cumsum / coupling / slice。

- **判定**：`failed`
- **MFU** 10.78% / **MBU** 20.39%（达标线 90%）
- 一句话原因：CB/Cp 的 63× 读放大（327 MB 读 / 5.2 MB 唯一，占 59% 的 DMA），三条复用路径全封（Z3 预算 130.5 > 118 KB、G=2 实测 +27 µs、降 bm 的交换比 1:1.8）。

## 2. 做了什么

- `bp` 的 torch Transpose → **GM→L1 transpose DMA**（少一个 kernel + 67 MB）
- passing 块宽 4096 → **8192**；**composite 直调 scan 内核**（省 torch Cast 66.6 µs + 67 MB）
- **scan 的 6 条 r-不变指令 hoist** ⇒ 22 → 16 条/128 元素
- **`weighted_x` 权重按 plane 预计算** ⇒ 158.9 → 118.3 µs；**passing 换真 64-lane `SimdVF`** ⇒ 149.3 → **70.8 µs（10.2×）**
- **scan 跳过上三角 tile**（把「跳不跳」编码成 trip count 而非控制流）⇒ 502.0 → 367.6 µs
- **grid 波次平衡**（contract 32→28、weighted_x 64→56）+ **修 trip=0 的死 DMA**（CB 32 KB + Dt + a_col 白搬 67 MB）⇒ **−12.2%**，逐位相同
- 合计：1.8186 → **0.6530 ms**，MBU **7.32% → 20.39%**

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
