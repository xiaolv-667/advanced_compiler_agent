# kernel 来源

- 任务目录：`examples/deltanet_fwd_opt_r8/`
- 交付件：`perf_opt/DeltaNetFwdOp.py`
- sha256：`d0b3c91576af2c4ea2e9a430ff152fc93e5dc71ac53890934f06b113d3c205bd`
- 迁移目标：`TileOPs-ascend950/src/tileops/kernels/ascend/linear_attention/deltanet_fwd.py`（本 PR 已落点）
- kernel_commit：`d5ec59a`（本 PR 的落点提交）
- 说明：设计上限 0.789%（语句数受限）
