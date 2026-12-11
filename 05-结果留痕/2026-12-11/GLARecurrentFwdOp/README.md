# GLARecurrentFwdOp 结果留痕（2026-12-11）

- 正确性：8 例，pass
- 精度：rel_err，阈值 0.003，最差 6.1e-05
- 性能：MFU 1.90% / MBU 45.72%，达标线 90%，met=false
- 说明：Stage 4 按 manifest 容差 fp32 3e-06 / fp16 7e-04 / bf16 3e-03；verify_manifest 8/8 max 6.1e-5。参考为 PyTorch golden，非 GPU。
