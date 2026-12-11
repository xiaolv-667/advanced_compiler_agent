# 精度

- 度量：`rel_err`
- 阈值：`0.005`
- 最差：`待补`
- 用例数：`7`
- 参考：`workloads.*.ref_program`（PyTorch golden，同输入、同 dtype）
- **限制**：本机无 GPU，无法按仓规跑 GPU 参考实现 vs 950PR 的逐 case 比对；当前比对对象是 PyTorch golden。GPU 侧复跑需在 GPU 机器上补。
- 复跑命令：`pytest tests/test_mha.py --tileops-device=npu -q`

说明：fp16 atol=rtol=1e-3，bf16 5e-3；完整 max_abs_err 未在报告中汇总，待补。参考为 PyTorch golden，非 GPU。
