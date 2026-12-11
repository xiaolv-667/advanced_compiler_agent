# Kernel 来源

- 算子：`DeltaNetChunkBwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（本次优化提交）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/linear_attention/deltanet_bwd.py` | `TileOPs/src/tileops/kernels/ascend/linear_attention/deltanet_bwd.py` | `1fea31d1d81e1f0ef08d3df0acaf9022eacf8e51279e979315fab898a27545a4` |
| `kernel/linear_attention/deltanet_bwd_dual.py` | `TileOPs/src/tileops/kernels/ascend/linear_attention/deltanet_bwd_dual.py` | `e9704537d65ac8e514f9526cdb5e038003d3b0d46df151d9c22888b0045f9019` |
| `kernel/linear_attention/deltanet_bwd_split.py` | `TileOPs/src/tileops/kernels/ascend/linear_attention/deltanet_bwd_split.py` | `f994cdd461f21001ed48b3712c5bf34904993e51e0dbbcd9cf746538f2f72a48` |
| `kernel/linear_attention/deltanet_bwd_wide.py` | `TileOPs/src/tileops/kernels/ascend/linear_attention/deltanet_bwd_wide.py` | `1e81b69ffe46917420029d797f8ae3210b080b77fad255df89ebdfaa09747e05` |
| `kernel/linear_attention/deltanet_forward.py` | `TileOPs/src/tileops/kernels/ascend/linear_attention/deltanet_forward.py` | `80b54723d57d397cb7278155370b2b3635c1d8faffef7577e60f315bfeab40e8` |
| `kernel/linear_attention/deltanet_prepare.py` | `TileOPs/src/tileops/kernels/ascend/linear_attention/deltanet_prepare.py` | `b05370a46944d2619ea250eef3d1466877a86638d124eb6786a684a5bc946270` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `yyttt6/TileOPs@ascend950` 的生效件快照与验收数据；验收仓内 vendored 的 `TileOPs-ascend950/` 是另一份分支快照，未在本 PR 中替换。

- 状态：**待单独移植批次**
- 说明：验收仓 `TileOPs-ascend950/src/tileops/kernels/ascend/` 下没有本算子的该版本文件；该仓基础类/注册表与 `yyttt6/TileOPs@ascend950` 不同，不能直接拷贝。
