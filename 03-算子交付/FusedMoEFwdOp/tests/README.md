# tests

`test_fused_moe.py` 与 `TileOPs-ascend950/tests/ops/test_fused_moe.py` 一致。两轮均由 `benchmarks.ascend.runner.benchmark_case` 调用 workload 的 Verify 检查全部 12 个用例。每个输出都经过检查，详情见 [R35 复测记录](../perf/r35.jsonl)。

## 在 950PR 复测

两项算子使用相同的专家计算快照和编译扩展。[按共用步骤准备独立副本](../../FusedMoEExpertsFwdOp/tests/README.md)，执行 `--op both --all` 可获得完整的 23 个用例。单独复测本算子时改用 `--op fwd --all`，并指定新的输出目录。

B1 用例的原始 `backend` 为 `unknown`。该版计时脚本未命名单 token 分支，可在 `warmup_launches` 中检查 `run_single_token`。DeepSeek 分组预填充和 Kimi 预填充按设计使用分阶段路径。
