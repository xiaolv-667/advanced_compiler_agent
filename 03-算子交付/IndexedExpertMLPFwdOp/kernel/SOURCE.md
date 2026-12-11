# kernel 来源

- 任务目录：`examples/iem_opt_r2/`
- 交付件：`perf_opt/IndexedExpertMLPFwdOp.py`
- sha256：`cd3cb6ecd1510628b02e81693750b2b93c1b642b3bf361099edc2f6c2b7a525f`
- 迁移目标：交付仓已有 `src/tileops/kernels/ascend/moe/indexed_expert.py`（本 PR 未改动）
- kernel_commit：`d5ec59a`（仓库树状态，本算子实现为既有）
- 说明：MBU 96.4% 到顶
