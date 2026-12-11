# kernel 来源

- 任务目录：`examples/top_k_mask_opt_r7/`
- 交付件：`perf_opt/TopKMaskFwdOp.py`
- sha256：`7987d1795b17941d8ab51fdaadde2d78048d4bcbf9f77f5ff63f9fe7f76e2075`
- 迁移目标：交付仓已有 `src/tileops/kernels/ascend/sampling/top_k_split.py`（本 PR 未改动）
- kernel_commit：`d5ec59a`（仓库树状态，本算子实现为既有）
- 说明：官方 9 例已测；wrapper 重编译已修（82 ms -> 0.29 ms）
