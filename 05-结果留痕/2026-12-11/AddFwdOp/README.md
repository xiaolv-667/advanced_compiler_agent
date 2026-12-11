# AddFwdOp 结果留痕（2026-12-11）

- 正确性：12 例，pass
- 精度：rel_err，阈值 0.01，最差 0
- 性能：MFU 0.36% / MBU 53.53%，达标线 90%，met=false
- 说明：逐位一致（12/12 bit-exact）。参考为 PyTorch golden，非 GPU。
