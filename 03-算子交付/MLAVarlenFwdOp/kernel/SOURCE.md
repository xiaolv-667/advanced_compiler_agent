# kernel 来源

- 任务目录：`examples/mla_varlen_opt_r19/`
- 交付件：`perf_opt/MLAVarlenFwdOp.py`
- sha256：`0cf788c302a34fb3d1f313c8b6fad4e96275650c103be2e4bf802f80f056b7ee`
- 迁移目标：`TileOPs-ascend950/src/tileops/kernels/ascend/attention/mla_varlen_fwd.py`（本 PR 已落点）
- kernel_commit：`d5ec59a`（本 PR 的落点提交）
- 说明：Cube-bound; DESIGN_LIMIT 1.44x; L0A/L0B 各 65536 B 已满
