# GQAPagedFwdOp 优化日志

1. **修掉静态参考路径的一行 bug**：`T.simd.vadd(accumulated, value, full)` 中 `vadd` 非原地、结果被丢弃（而 online 路径用的 `vmadd` 是原地）⇒ 此前「fp16 静态参考必红」的整套归因全部作废
2. **tile-0 冻结参考**（参考值 = 第 0 个 tile 的掩码 max；margin 8→6）⇒ 3.12 → 2.866 ms
3. **fp16 lcacc 重评**（参考值冻结后不再 rescale）⇒ 2.866 → 2.730 ms
4. **M=128**（`M·key_tile = 128×128 = 16384` 正好等于 L0A 上限）⇒ 2.730 → **2.572 ms**
5. 合计：3.5084 → **2.5200 ms**，MFU **20.00% → 27.85%**；M=128 与 M=64 逐位相同（`torch.equal`、max|d|=0）
