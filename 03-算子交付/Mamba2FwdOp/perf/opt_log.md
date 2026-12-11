# Mamba2FwdOp 优化日志

1. `bp` 的 torch Transpose → **GM→L1 transpose DMA**（少一个 kernel + 67 MB）
2. passing 块宽 4096 → **8192**；**composite 直调 scan 内核**（省 torch Cast 66.6 µs + 67 MB）
3. **scan 的 6 条 r-不变指令 hoist** ⇒ 22 → 16 条/128 元素
4. **`weighted_x` 权重按 plane 预计算** ⇒ 158.9 → 118.3 µs；**passing 换真 64-lane `SimdVF`** ⇒ 149.3 → **70.8 µs（10.2×）**
5. **scan 跳过上三角 tile**（把「跳不跳」编码成 trip count 而非控制流）⇒ 502.0 → 367.6 µs
6. **grid 波次平衡**（contract 32→28、weighted_x 64→56）+ **修 trip=0 的死 DMA**（CB 32 KB + Dt + a_col 白搬 67 MB）⇒ **−12.2%**，逐位相同
7. 合计：1.8186 → **0.6530 ms**，MBU **7.32% → 20.39%**
