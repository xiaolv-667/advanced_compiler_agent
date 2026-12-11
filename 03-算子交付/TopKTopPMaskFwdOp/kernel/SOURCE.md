# kernel 来源

- 任务目录：`examples/top_k_top_p_mask_opt_r5/`
- 交付件：`perf_opt/TopKTopPMaskFwdOp.py`
- sha256：`8056f1ec88689a063a4223c6ab7fadfc0d7d60d75ab56cd1e714920b94319854`
- 迁移目标：交付仓已有 `src/tileops/kernels/ascend/sampling/top_k_split.py`（本 PR 未改动）
- kernel_commit：`d5ec59a`（仓库树状态，本算子实现为既有）
- 说明：W-walk 指令流 69-74%，发射率 1.25 instr/cycle
