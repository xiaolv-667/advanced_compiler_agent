# kernel 来源

- 任务目录：`examples/moe_post_permute_opt_r6/`
- 交付件：`perf_opt/MoEPostPermuteFwdOp.py`
- sha256：`af7397e3fa44efbc4f08b70ff71fa94722e3dbab54258efca5ef90a2fc609e6f`
- 迁移目标：交付仓已有 `src/tileops/kernels/ascend/moe/post_permute.py`（本 PR 未改动）
- kernel_commit：`d5ec59a`（仓库树状态，本算子实现为既有）
- 说明：纯拷贝地板；11.75 us
