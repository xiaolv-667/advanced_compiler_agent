# MLAKVCacheWriteFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（371.4 TFLOPS / 1563.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

达标的 3 个之一：工作集 37.88 MB < L2 128 MB，写被 L2 吸收，故 MBU >100%（合法，但不是物理带宽占用率）。

- **判定**：`direct`
- **MFU** 0.00% / **MBU** 112.83%（达标线 90%）
- 一句话原因：-

## 2. 做了什么

- **`T.copy(store_l2_cache_ctrl=8)`**（`WBH_FV`：写留 L2、回写 HBM），编译器默认 `4 = NOTALLOC` 直接穿透
- body 换 **`SimdVF`**（真 64-lane），每指令从 SimtVF 的 7.4 拍降到 0.5 拍量级
- 合计：0.0274 → **0.0213 ms**，MBU **87.67% → 112.83%**

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
