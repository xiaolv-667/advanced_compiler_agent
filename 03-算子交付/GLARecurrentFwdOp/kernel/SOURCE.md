# Kernel 来源

- 算子：`GLARecurrentFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（本次优化提交）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/linear_attention/gla_decode.py` | `TileOPs/src/tileops/kernels/ascend/linear_attention/gla_decode.py` | `f85f1961f664c23a1e9c8a363165f2d7ac671d4078e5e671a529db9b5aab936e` |
| `kernel/linear_attention/gla_decode_simd.py` | `TileOPs/src/tileops/kernels/ascend/linear_attention/gla_decode_simd.py` | `63f2eca6d98e0acbfcc961b10b8cebd3fed242711b69043c2f43e1fa7f06b126` |
| `kernel/linear_attention/gla_decode_multistep_simd.py` | `TileOPs/src/tileops/kernels/ascend/linear_attention/gla_decode_multistep_simd.py` | `41713ff4e4a27ebbdb750c4cb36fd173f01bffe34e4a10cee0e0a0cac4fe3b87` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `yyttt6/TileOPs@ascend950` 的生效件快照与验收数据；验收仓内 vendored 的 `TileOPs-ascend950/` 是另一份分支快照，未在本 PR 中替换。

- 状态：**待单独移植批次**
- 说明：验收仓 `TileOPs-ascend950/src/tileops/kernels/ascend/` 下没有本算子的该版本文件；该仓基础类/注册表与 `yyttt6/TileOPs@ascend950` 不同，不能直接拷贝。
