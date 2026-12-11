# kernel 来源

- 任务目录：`examples/fused_moe_shared_expert_opt/`
- 交付件：`perf_opt/FusedMoESharedExpertFwdOp.py`
- sha256：`a68294b262514ae27df0b0a6a8d37d835fb53b4916b26f6180cd4b390f628567`
- 迁移目标：routed 段为既有 `moe/grouped_gemm.py`；shared expert 为本 PR 新增 `moe/shared_expert.py`
- kernel_commit：`d5ec59a`（本 PR 的落点提交）
- 说明：未系统攻；官方 23 例中 7 例 fork 不支持
