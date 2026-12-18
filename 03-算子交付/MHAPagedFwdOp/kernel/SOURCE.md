# Kernel 来源

- 算子：`MHAPagedFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950-v0.1.0`（v10 迁移）
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（原始优化提交；v10 在 `ascend950-v0.1.0` 体系下迁移并补充 host fast path）

## 快照文件

| 文件 | 来源路径 | md5 / sha256 |
|---|---|---|
| `kernel/attention/mha_paged_decode.py` | `TileOPs-yyttt6/src/tileops/_kernels/ascend/attention/mha_paged_decode.py` | md5 `29e35626023c13747eee9f8275937d94` |
| `kernel/attention/mha_paged_decode_legacy.py` | `TileOPs-yyttt6/src/tileops/_kernels/ascend/attention/mha_paged_decode_legacy.py` | 项目方 legacy 路由：长 query（`q_len > 16`）及特殊 BF16 B=1 H=1 D=128 场景 |

## 说明

- v10 将类名统一为 `AscendMHAPagedDecodeKernel`，注册键为 `MHAPagedFwdOp`，`preferred_over={"ascend_legacy"}`；
- 计算主体沿用 v8/v9 生产二进制，新增 `_mha_fast_call`、`forward_fast`、Cube 直连 executable 与 Vector 工作区缓存等 host 侧快路径；
- 详见 `TileOPs-yyttt6/MIGRATION_v10.md`。
