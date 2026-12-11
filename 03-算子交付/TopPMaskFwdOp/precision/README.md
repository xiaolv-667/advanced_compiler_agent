# 精度

- 度量：`rel_err`
- 阈值：`0.0001`
- 最差：`0`
- 用例数：`9`
- 参考：`workloads.*.ref_program`（PyTorch golden，同输入、同 dtype）
- **限制**：本机无 GPU，无法按仓规跑 GPU 参考实现 vs 950PR 的逐 case 比对；当前比对对象是 PyTorch golden。GPU 侧复跑需在 GPU 机器上补。
- 复跑命令：`pytest tests/test_topk_select.py --tileops-device=npu -q`

说明：保留的 logits 逐位一致；nucleus 边界 1e-4 概率质量内掩码允许不同。参考为 PyTorch golden，非 GPU。
