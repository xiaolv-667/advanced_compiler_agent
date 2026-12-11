# 精度

- 度量：`rel_err`
- 阈值：`0.003`
- 最差：`6.1e-05`
- 用例数：`8`
- 参考：`workloads.*.ref_program`（PyTorch golden，同输入、同 dtype）
- **限制**：本机无 GPU，无法按仓规跑 GPU 参考实现 vs 950PR 的逐 case 比对；当前比对对象是 PyTorch golden。GPU 侧复跑需在 GPU 机器上补。
- 复跑命令：`pytest tests/test_gla.py --tileops-device=npu -q`

说明：Stage 4 按 manifest 容差 fp32 3e-06 / fp16 7e-04 / bf16 3e-03；verify_manifest 8/8 max 6.1e-5。参考为 PyTorch golden，非 GPU。
