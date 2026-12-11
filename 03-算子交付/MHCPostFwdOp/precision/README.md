# 精度

- 度量：`rel_err`
- 阈值：`0.01`
- 最差：`0`
- 用例数：`3`
- 参考：`workloads.*.ref_program`（PyTorch golden，同输入、同 dtype）
- **限制**：本机无 GPU，无法按仓规跑 GPU 参考实现 vs 950PR 的逐 case 比对；当前比对对象是 PyTorch golden。GPU 侧复跑需在 GPU 机器上补。
- 复跑命令：`pytest tests/test_mhc.py --tileops-device=npu -q`

说明：生产版 A/B 逐位一致；bf16 候选曾出现 hidden-2560 tol_pass=False，已被拒绝。参考为 PyTorch golden，非 GPU。
