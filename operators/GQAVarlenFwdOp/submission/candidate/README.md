# GQAVarlenFwdOp · OpenTileIR 迁移候选

- 来源：TRI 的 Triton + OpenTile 950PR 算子集（函数 `gqa_varlen_fwd`，模块 `gqa_dense.py`, `gqa_paged_varlen.py`, `linear.py`）。
- 编译链路：Triton `@triton.jit` → TTIR → OpenTileConverter → OpenTileIR → open-tile-ir-opt → opentileas（tile-opt / tile-translate / ccec）。
- 阶段：S1 迁移，仅收录实现；尚未在新仓 950PR 开发环境复验。
