# kernel 来源

- 任务目录：`examples/gla_fwd_opt_r7/`
- 交付件：`perf_opt/GLAFwdOp.py`
- sha256：`6fcd06cab5683d40f240452f5a3e3e1af9cb0bc85151a6bf80580fa552ae4a7c`
- 迁移目标：`TileOPs-ascend950/src/tileops/kernels/ascend/linear_attention/gla_fwd.py`（本 PR 已落点）
- kernel_commit：`d5ec59a`（本 PR 的落点提交）
- 说明：AIV 等效上限 2.8%; decode/非1024 长度不支持（6 条官方用例）
