# MergeAttentionStatesFwdOp 优化日志

1. **代码未做任何改动**（迁移后即为该形态）；实测带宽 1487 GB/s = HBM 峰值的 94.4%
2. 剩余 5.6% 是 MTE2 起停 + 边界对齐 + 最后一次写回无法完全隐藏
