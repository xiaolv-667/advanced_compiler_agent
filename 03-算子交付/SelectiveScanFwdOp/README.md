# SelectiveScanFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（371.4 TFLOPS / 1563.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

Mamba2 的 S6 前向：沿 2048 个 token 串行递推；算术强度 AI = 13.4 ≪ 脊线 237.6 ⇒ 访存受限。

- **判定**：`failed`
- **MFU** 0.38% / **MBU** 6.58%（达标线 90%）
- 一句话原因：15 条向量指令 / 2 个 gather 已贴在实测 fp32 发射率 3.09 T/s（不是理论 5.9），而 90% MBU 需 19.25 TFLOP/s ⇒ 物理上差 6.2 倍。

## 2. 做了什么

- **`vgather2` 替掉 3 个 SimtVF 转置**（SimtVF 实测 7.4 拍/条）
- **lane 改 `(state, channel)` 对** ⇒ 原设计要 32 次 × 12.73 拍 = 407 拍的 UB 标量读，归零
- **`vcgadd` + `vcpadd` 归约**（23.6 拍/token）
- **B/C 复制从 2 个 `vgather2` 换成 `vld + vselr`** ⇒ **−16 拍/token（1.13x）**
- **修掉生成码里三处死代码**（结果被覆盖的 `vcvt(vgather2(...))`、写了没人读的 `dtp`、只读不写的 `bias_c`）⇒ token 环体 **33 条/4 gather → 15 条/2 gather**，**2.5883 → 1.6133 ms（1.60x）**
- 合计：9.4646 → **1.6277 ms**，MBU **1.13% → 6.58%**

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
