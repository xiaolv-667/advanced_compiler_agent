# Kernel 来源

- 算子：`DSAPagedFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（本次优化提交）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/attention/dsa_cube.py` | `TileOPs/src/tileops/kernels/ascend/attention/dsa_cube.py` | `15a3a96e22cd0c8d13e1352eddaf1fcb39fd00fefd436f5d83be335425b496d6` |
| `kernel/attention/dsa_paged.py` | `TileOPs/src/tileops/kernels/ascend/attention/dsa_paged.py` | `c0dc5120e49f329f294f9a39bdf23651856bc2062d131646e8345f3f5093b970` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `yyttt6/TileOPs@ascend950` 的生效件快照与验收数据；验收仓内 vendored 的 `TileOPs-ascend950/` 是另一份分支快照，未在本 PR 中替换。

- 状态：**待单独移植批次**
- 说明：验收仓 `TileOPs-ascend950/src/tileops/kernels/ascend/` 下没有本算子的该版本文件；该仓基础类/注册表与 `yyttt6/TileOPs@ascend950` 不同，不能直接拷贝。
