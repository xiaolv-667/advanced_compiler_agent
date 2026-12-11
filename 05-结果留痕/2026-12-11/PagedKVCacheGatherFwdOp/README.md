# PagedKVCacheGatherFwdOp 结果留痕（2026-12-11）

- 正确性：7 例，pass
- 精度：rel_err，阈值 0.01，最差 0
- 性能：MFU 0.17% / MBU 61.11%，达标线 90%，met=false
- 说明：7/7 manifest case 逐位一致，容差未放宽。参考为 PyTorch golden，非 GPU。
