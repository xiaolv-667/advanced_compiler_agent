# KDAFwdOp 迁移与优化记录

日期：2026-12-10；本次复用旧仓 C13b，不新增 kernel 调优。

- 原始 NPU baseline：旧仓迁入，只用于同环境性能比较，未注册为公共后端。
- C13b：32-token 分块准备、Cube 状态递推、VT=64、FP32 carried state；
  保留短序列/decode 和非方形状态的原分派。
- 本次适配：Ascend 注册、模块路径、lower_bound 实际值、dt_bias 存在性和 NPU 测试入口。
- 验证范围：按用户要求跳过新的正确性与精度比较，静态接入检查及性能执行分别留痕。

28 项总中位耗时：baseline 582.863357 ms，
C13b 216.670451 ms，加速 2.6901×。
C13b MFU 1.6453%，有效逻辑 MBU 4.9606%。

瓶颈：准备阶段的门控、关联矩阵及三角求解，以及 scan 的跨块状态依赖。
历史 57 项中 prepare 占 73.95%、scan 占 25.27%；本次 28 项记录完整调用耗时。
后续方向是拆分准备阶段成本、减少中间流量和改进 scan 流水。

[完整报告](../验收报告.md) · [本次样本](../perf/results.jsonl) · [历史样本](../perf/historical_records.jsonl)
