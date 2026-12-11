# DSAPagedFwdOp 结果留痕（2026-12-11）

- 正确性：3 例，pass
- 精度：rel_err，阈值 0.016，最差 0
- 性能：MFU 11.45% / MBU 8.51%，达标线 90%，met=false
- 说明：A/B 逐位一致；算子规格容差 atol=rtol=1.6e-2（bf16）。参考为 PyTorch golden，非 GPU。
