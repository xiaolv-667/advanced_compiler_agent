# Kernel 来源

- 算子：`CausalConv1dFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（本次优化提交）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/mamba/causal_conv.py` | `TileOPs/src/tileops/kernels/ascend/mamba/causal_conv.py` | sha256 `7a92aac872d9ed96dac141ed46ee68f8afd2fd2a8e51c7ce46bdddef5b0b936e`（md5 `b26b7a67504f32ef78573d01a730e936`，Round 15 final） |

## TileOPs-ascend950 落点

> 本 PR 只交付 `yyttt6/TileOPs@ascend950` 的生效件快照与验收数据；验收仓内 vendored 的 `TileOPs-ascend950/` 是另一份分支快照，未在本 PR 中替换。

- 状态：**待单独移植批次**
- 说明：验收仓 `TileOPs-ascend950/src/tileops/kernels/ascend/` 下没有本算子的该版本文件；该仓基础类/注册表与 `yyttt6/TileOPs@ascend950` 不同，不能直接拷贝。
