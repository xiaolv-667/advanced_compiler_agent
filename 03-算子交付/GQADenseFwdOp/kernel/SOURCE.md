# kernel 来源

- 任务目录：`examples/gqa_opt_r6/`
- 交付件：`perf_opt/GQADenseFwdOp.py`
- sha256：`607cea3a2aad5cdaccbe2907d6c86ef65296d1f3550eeb00c89b0154ebf3da7d`
- 迁移目标：`TileOPs-ascend950/src/tileops/kernels/ascend/attention/gqa_dense.py`（本 PR 已落点）
- kernel_commit：`d5ec59a`（本 PR 的落点提交）
- 说明：AIV bound; r6 DESIGN_LIMIT: PV 形态卡死
