# Kernel 来源

- 算子：`SSDStatePassingFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（本次优化提交）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/mamba/scans.py` | `TileOPs/src/tileops/kernels/ascend/mamba/scans.py` | `8429980055983c7a8efb0a0816b8dedf2abd659230565144e7f3925546743d4d` |
| `kernel/mamba/chunks.py` | `TileOPs/src/tileops/kernels/ascend/mamba/chunks.py` | `26f35d40c1da23f7d35dc653cb3be292951813417433a91e9768f016a6e11fc7` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `yyttt6/TileOPs@ascend950` 的生效件快照与验收数据；验收仓内 vendored 的 `TileOPs-ascend950/` 是另一份分支快照，未在本 PR 中替换。

- 状态：**待单独移植批次**
- 说明：验收仓 `TileOPs-ascend950/src/tileops/kernels/ascend/` 下没有本算子的该版本文件；该仓基础类/注册表与 `yyttt6/TileOPs@ascend950` 不同，不能直接拷贝。
