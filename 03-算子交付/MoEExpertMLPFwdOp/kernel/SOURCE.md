# Kernel 来源

- 算子：`MoEExpertMLPFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（本次优化提交）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/moe/grouped_gemm.py` | `TileOPs/src/tileops/kernels/ascend/moe/grouped_gemm.py` | `4ea86dd240dbb959cc75d0a0357ebc806198ac2259c4d5b6b2b0be60c06247f4` |
| `kernel/moe/pre_permute.py` | `TileOPs/src/tileops/kernels/ascend/moe/pre_permute.py` | `f22da21e577856d3fb8dd04df139b7e4d420f0d33fe7d5e92f7a93bfda9231d7` |
| `kernel/moe/post_permute.py` | `TileOPs/src/tileops/kernels/ascend/moe/post_permute.py` | `fb98d154f564254add6896ba97118ded862cb15cbb12623b42a13f16d4c07d49` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `yyttt6/TileOPs@ascend950` 的生效件快照与验收数据；验收仓内 vendored 的 `TileOPs-ascend950/` 是另一份分支快照，未在本 PR 中替换。

- 状态：**待单独移植批次**
- 说明：验收仓 `TileOPs-ascend950/src/tileops/kernels/ascend/` 下没有本算子的该版本文件；该仓基础类/注册表与 `yyttt6/TileOPs@ascend950` 不同，不能直接拷贝。
