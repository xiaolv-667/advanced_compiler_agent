# DeltaNetChunkFwdOp 优化日志

1. **prep 上 Cube**（24576 次 element store → `T.dual_copy` DMA；求逆改矩阵乘）⇒ **13.6797 → 3.44 ms**（最大一笔）
2. **精确 Neumann 倍积求逆**（`(I+N)^-1 = (I-N)(I+N²)(I+N⁴)(I+N⁸)(I+N^16)(I+N^32)`，`N^64=0` 自然终止，无近似）
3. **`prep6`：w/u 合成一个积**（`[w|u] = A_inv @ [βk|βv]`）⇒ prep 1.4458 → 1.4280 ms，逐位相同
4. **walk 的 5 个纯 GM 喂入 buffer 1→2 版本** ⇒ walk 2312 → 2267 ns/step
5. 合计：13.6797 → **2.2013 ms**，MBU **0.78% → 4.85%**
