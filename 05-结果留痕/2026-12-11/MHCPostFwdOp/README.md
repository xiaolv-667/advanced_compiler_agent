# MHCPostFwdOp 结果留痕（2026-12-11）

- 正确性：3 例，pass
- 精度：rel_err，阈值 0.01，最差 0
- 性能：MFU 0.06% / MBU 3.97%，达标线 90%，met=false
- 说明：生产版 A/B 逐位一致；bf16 候选曾出现 hidden-2560 tol_pass=False，已被拒绝。参考为 PyTorch golden，非 GPU。
