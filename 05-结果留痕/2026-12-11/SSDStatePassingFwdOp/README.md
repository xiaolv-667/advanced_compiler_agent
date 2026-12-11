# SSDStatePassingFwdOp 结果留痕（2026-12-11）

- 正确性：6 例，pass
- 精度：rel_err，阈值 0.016，最差 5.96e-07
- 性能：MFU 0.81% / MBU 54.35%，达标线 90%，met=false
- 说明：A/B 逐位一致，容差未放宽；Stage 4 manifest 容差 fp32 1e-5 / fp16 1e-3 / bf16 1.6e-2，最大差 5.96e-07。参考为 PyTorch golden，非 GPU。
