# TopKTopPMaskFwdOp · OpenTileIR 迁移候选

- 来源：TRI 的 Triton + OpenTile 950PR 算子集（函数 `top_k_top_p_mask`，模块 `masks.py`）。
- 编译链路：Triton `@triton.jit` → TTIR → OpenTileConverter → OpenTileIR → open-tile-ir-opt → opentileas（tile-opt / tile-translate / ccec）。
- 阶段：S1 迁移，仅收录实现；尚未在新仓 950PR 开发环境复验。
