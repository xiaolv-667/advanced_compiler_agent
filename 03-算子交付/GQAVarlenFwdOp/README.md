# GQAVarlenFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（371.4 TFLOPS / 1563.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

CV 类，cube 与向量两条流水。

- **判定**：`failed`
- **MFU** 39.20% / **MBU** 13.37%（达标线 80%）
- 一句话原因：cube（1.0836 ms）与向量体（1.2256 ms）已完全重叠到 1.4337 ms，向量体已贴 0.6 拍/条的硬件发射率，只剩每 tile ~330 周期的 fixpipe 串行段，要动它需要更粗的跨单元同步粒度。

## 2. 做了什么

- **v5：P@V 留 L0C 跨 tile 累加**（`clear_accum=(seen_epoch==0)`）+ 冻结首块 row max ⇒ 每行条数 **23.2 → 16.2**
- **每 AIV 32 → 64 行**（`token_mult` 8→16）⇒ 固定项 **36 → 29 拍/row-step**
- **掩码 exp**（`vexpdif` 自带 mask）⇒ `vsel` **66 → 2**
- **剥 tile-0 谓词**（`-inf` 初始化使首 tile 的 rescale 恰为 0）
- **`vdiv` 的 `exact` → `ftz_true`**（共享 helper `nsa_common`）⇒ 设备周期 **−10.3%**、单笔 **−7.8%**
- **v21：三 stage 拆分**（`num_stages=3`；softmax/dual_copy/P/PV 进 `Stage(2)`；把 `T.copy(v_l1→v_l0)` 从 Stage(1) 挪到 Stage(2)）⇒ **2.1286 → 1.4294 ms（1.49x）**，每 tile 周期 **3770 → 2341**
- 合计：3.9200 → **1.4337 ms**，MFU **14.34% → 39.20%**

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
