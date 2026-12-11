# kernel 来源

- 任务目录：`examples/ssd_recurrent_opt_r2/`
- 交付件：`perf_opt/SSDRecurrentFwdOp.py`
- sha256：`6dbf93647c45b7bcb6c5aac42266c0835886770e272602c13e2d2441789cba0e`
- 迁移目标：交付仓已有 `src/tileops/kernels/ascend/mamba/scans.py`（本 PR 未改动）
- kernel_commit：`d5ec59a`（仓库树状态，本算子实现为既有）
- 说明：MBU 到顶（99.9%）
