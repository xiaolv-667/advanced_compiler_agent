# 正确性用例

- 用例：benchmarks 6/6 verified（llama-8b short/long × fp16/bf16、70b-long、long-mha，2026-11-30）；
  本机复测 `llama-8b-short-fp16`、`llama-8b-long-bf16` 的 `Runner.compare` 通过。
- 复现：`python <workspace>/gla-opt-20261210/bench_gla.py`（改用 GQADenseWithLSEFwdOp）或 `bench5 --ops GQADenseWithLSEFwdOp`。
