# 新仓正确性验证

2026-12-10 在健康物理卡 3 上完成 **32/32 项检查**：

- 14 个正式 Manifest/Workload 用例，检查全部有效输出元素。
- 7 个边界用例：max_m=0/64/65/100/128/129/1152；覆盖短 K、空专家、负计数及超过容量的计数。
- 5 个输出与输入重叠的拒绝检查、5 个相邻缓冲区检查，以及 1 个不支持的 FP8 dtype 拒绝检查。

通过新仓公开 Op 执行 C12，参考结果复用 `MoEGroupedGemmFP8Workload.ref_program`，在 CPU 上逐专家完成 FP32 反量化和矩阵乘法，再转为 BF16。比较使用原有 `workload.verification`：rtol=0.02，atol=0.02×sqrt(max(1,K/1024))；只检查契约定义的有效行，未放宽阈值。

原始结果与环境见 `../evidence/correctness-result.json`。生产内核 SHA256 与性能采样版本一致，本轮没有修改内核。GPU–NPU 精度对照仍按负责人要求不执行。

复现（从仓库根目录执行，脚本使用当前站点环境及预约工具）：

```bash
MOE_FP8_DEVICE=3 bash 03-算子交付/MoEGroupedGemmFP8FwdOp/tests/run.sh /home/db/moe-fp8-replay/correctness-01
```

脚本只允许物理卡 0～3，预约工具检查健康状态；输出目录需为框架之外的新目录。

旧仓 C12 的 18 项算子测试、14 项 baseline 用例和 14 项 benchmark 历史记录保留在 `../evidence/historical-validation.json`，与本轮补验分别记录。
