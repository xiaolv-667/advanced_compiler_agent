# TopPMaskFwdOp 结果留痕（2026-12-11）

- 正确性：9 例，pass
- 精度：rel_err，阈值 0.0001，最差 0
- 性能：MFU 0.85% / MBU 14.42%，达标线 90%，met=false
- 说明：保留的 logits 逐位一致；nucleus 边界 1e-4 概率质量内掩码允许不同。参考为 PyTorch golden，非 GPU。
