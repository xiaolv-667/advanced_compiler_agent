# 精度

- 度量：`rel_err`
- 阈值：`0.016`
- 最差：`5.96e-07`
- 用例数：`6`
- 参考：`workloads.*.ref_program`（PyTorch golden，同输入、同 dtype）
- **限制**：本机无 GPU，无法按仓规跑 GPU 参考实现 vs 950PR 的逐 case 比对；当前比对对象是 PyTorch golden。GPU 侧复跑需在 GPU 机器上补。
- 复跑命令：`pytest tests/test_mamba.py --tileops-device=npu -q`

说明：A/B 逐位一致，容差未放宽；Stage 4 manifest 容差 fp32 1e-5 / fp16 1e-3 / bf16 1.6e-2，最大差 5.96e-07。参考为 PyTorch golden，非 GPU。
