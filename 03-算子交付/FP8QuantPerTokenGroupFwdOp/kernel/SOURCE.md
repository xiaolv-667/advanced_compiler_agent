# kernel 来源

- 任务目录：`examples/fp8_opt_r7/`
- 交付件：`perf_opt/FP8QuantPerTokenGroupFwdOp.py`
- sha256：`1c1951f3058ab8e505060d789c63ba6f79f95d52ca75650872e74cc8af01ee7c`
- 迁移目标：交付仓已有 `src/tileops/kernels/ascend/quantization/fp8_quant.py`（本 PR 未改动）
- kernel_commit：`d5ec59a`（仓库树状态，本算子实现为既有）
- 说明：串行地板 2.9756 us；融合单 kernel 已实测 1.76x（待绑定补 dtype 分支）
