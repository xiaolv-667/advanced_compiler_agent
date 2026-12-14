# Kernel 来源

- 算子：`MLAVarlenBwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/attention/mla_varlen_bwd/mla_varlen_bwd.py` | `TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd.py` | `f7c57efe5deab0aba42c877072c61eb191017279e15ace0fc41323cd99713593` |
| `kernel/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/__init__.py` | `cd5721e26a2b744ef25c5108fb5ef3f2ba0de882c291e06f83670243336e4898` |
| `kernel/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py` | `TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py` | `58e66923cab1e8e9343d2d84c7bdc2bde53c1e137c5b29818ac64445b78ba551` |
| `kernel/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_delta_kernel.py` | `TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_delta_kernel.py` | `a2e3982ef7bcd612d934cbfaf2a737e9d373a0cd861f638e0b6c0325d94ec47a` |
| `kernel/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_dq_land_kernel.py` | `TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_dq_land_kernel.py` | `1060c4e5ba3166370a220cbef7c0f8f85f0e8f8935e75212b7e76f7040ea8b4e` |
| `kernel/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/__init__.py` | `TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/__init__.py` | `9d96445ee4c1a681953d440f7ff35fe3c195c448ae0b70c647c5c3bb5f797d2d` |

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**未落点（待单独集成）**
- 说明：TileOPs-ascend950 没有 MLAVarlenBwd 的 spec/Op/kernel；该仓落点需单独移植。

- perf9 p0c：第三块 L0A `a_p`（pT 专用），L0A 61,440/65,536；生产报告：`20261214_060916_485646_MLAVarlenBwdOp`