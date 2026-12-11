# MHADecodePagedWithKVCacheFwdOp 结果留痕（2026-12-11）

- 正确性：7 例，pass
- 精度：rel_err，阈值 0.005，最差 待补
- 性能：MFU 1.33% / MBU 36.66%，达标线 90%，met=false
- 说明：fp16 atol=rtol=1e-3，bf16 5e-3；完整 max_abs_err 未在报告中汇总，待补。参考为 PyTorch golden，非 GPU。
