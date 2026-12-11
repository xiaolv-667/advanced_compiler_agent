# CausalConv1dUpdateFwdOp 优化日志

1. **DMA 分块扫描**（行 4→8/16、band channels 768→1344/2688）⇒ DMA-only 地板 0.0191 → 0.0139/0.0150 ms
2. **「部分别名」`fuse=3`**（只把移位后的 state 别名回 `st_ub`，不别名 result）⇒ 0.0268 → **0.0250 ms**
3. 被否掉的：`T.Pipelined` 只做版本不预取（生成码逐字相同）、手写 ring 把 pass 提前、物理 A/B 双缓冲、SimtVF→SimdVF（慢 39%）、`ftz_true` 快速除法（商错 31%，是低精度近似）
4. 合计：0.0310 → **0.0246 ms**，MBU **45.15% → 57.05%**
