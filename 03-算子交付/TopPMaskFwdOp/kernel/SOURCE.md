# Kernel 来源

- 算子：`TopPMaskFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（本次优化提交）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/sampling/masks.py` | `TileOPs/src/tileops/kernels/ascend/sampling/masks.py` | `5c371f1b66f419fbe2c4f40a7bc6469346466fef73e81c65e12fe85668edb223` |
| `kernel/sampling/radix_reduce.py` | `TileOPs/src/tileops/kernels/ascend/sampling/radix_reduce.py` | `076887647555f70d8de0276743957b93e0a9e0b134e6be329e1bbda389336732` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `yyttt6/TileOPs@ascend950` 的生效件快照与验收数据；验收仓内 vendored 的 `TileOPs-ascend950/` 是另一份分支快照，未在本 PR 中替换。

- 状态：**待单独移植批次**
- 说明：验收仓 `TileOPs-ascend950/src/tileops/kernels/ascend/` 下没有本算子的该版本文件；该仓基础类/注册表与 `yyttt6/TileOPs@ascend950` 不同，不能直接拷贝。
