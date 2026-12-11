# NSAVarlenFwdOp 优化日志

1. **key_tile 32 → 64**（块迭代 7873 → 3936）⇒ 1.08x
2. **`vdiv` 的 `exact` → `ftz_true`**（硬件 SFU）⇒ 0.0996 → **0.0893 ms**（最大一笔）
3. **normalize 行循环 `range` → `tuple(range)`**（展开设备循环）
4. **跨 task 软件流水**（epilogue 延后进下个 task 的 stage 2）⇒ 1.7~2.2%
5. **causal TRIM + STAGES 3→4** ⇒ 0.0878 → **0.0867 ms**
6. 合计：0.1581 → **0.0867 ms**，MFU **3.42% → 6.24%**
