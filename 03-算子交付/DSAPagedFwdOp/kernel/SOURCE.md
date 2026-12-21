# Kernel 来源

- 算子：`DSAPagedFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（本次优化提交）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/attention/dsa_cube.py` | `TileOPs/src/tileops/kernels/ascend/attention/dsa_cube.py` | sha256 `dee263360b794fc905442afcc99496c2b4abb22529d6e6eac74447ae1956f23c`（md5 `ab13fb8d23f8c52a6c4ebf3066c8a017`，v21） |
| `kernel/attention/dsa_paged.py` | `TileOPs/src/tileops/kernels/ascend/attention/dsa_paged.py` | sha256 `3b9f06befbff9085b00ec8a6759f93bece818813ad92dce0d71da5c3600939f5`（md5 `a950e14c78692e6404583a2d00b1b73d`） |

## TileOPs-ascend950 落点

> 本 PR 只交付 `yyttt6/TileOPs@ascend950` 的生效件快照与验收数据；验收仓内 vendored 的 `TileOPs-ascend950/` 是另一份分支快照，未在本 PR 中替换。

- 状态：**待单独移植批次**
- 说明：验收仓 `TileOPs-ascend950/src/tileops/kernels/ascend/` 下没有本算子的该版本文件；该仓基础类/注册表与 `yyttt6/TileOPs@ascend950` 不同，不能直接拷贝。
