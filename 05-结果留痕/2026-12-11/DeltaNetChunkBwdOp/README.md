# DeltaNetChunkBwdOp 结果留痕（2026-12-11）

- 正确性：9 例，pass
- 精度：rel_err，阈值 0.01，最差 0
- 性能：MFU 3.81% / MBU 12.48%，达标线 90%，met=false
- 说明：逐位一致；autograd 参考因已知 S0 缺陷未作为 oracle。参考为 PyTorch golden，非 GPU。
