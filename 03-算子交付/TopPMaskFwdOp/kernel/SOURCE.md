# Kernel 来源

- 算子：`TopPMaskFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（本次优化提交）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/sampling/masks.py` | `TileOPs/src/tileops/kernels/ascend/sampling/masks.py` | sha256 `b2d993eb5daf36210694845e0d5142b91ba3fd51d58e0c4cd4e26d3b6a16dfcf`（md5 `f0e17e7e10728376446f09f2280b537f`，v13） |
| `kernel/sampling/radix_reduce.py` | `TileOPs/src/tileops/kernels/ascend/sampling/radix_reduce.py` | sha256 `f42f12a55663c874c86c75c68566af21ad9b4d120c6cc1d8b61ef432e4d92205`（md5 `33e5aef8a9e7d2dac6fc65dad161c6b2`, v13） |

## TileOPs-ascend950 落点

> 本 PR 只交付 `yyttt6/TileOPs@ascend950` 的生效件快照与验收数据；验收仓内 vendored 的 `TileOPs-ascend950/` 是另一份分支快照，未在本 PR 中替换。

- 状态：**待单独移植批次**
- 说明：验收仓 `TileOPs-ascend950/src/tileops/kernels/ascend/` 下没有本算子的该版本文件；该仓基础类/注册表与 `yyttt6/TileOPs@ascend950` 不同，不能直接拷贝。
