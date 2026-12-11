# CausalConv1dFwdOp 结果留痕（2026-12-11）

- 正确性：5 例，pass
- 精度：rel_err，阈值 0.01，最差 0.00781
- 性能：MFU 3.68% / MBU 54.49%，达标线 90%，met=false
- 说明：bf16 max_abs_err=0.0078125（1 ulp），fp16 0.0；TP 三形状另由 6 个自定义 case 覆盖。参考为 PyTorch golden，非 GPU。
