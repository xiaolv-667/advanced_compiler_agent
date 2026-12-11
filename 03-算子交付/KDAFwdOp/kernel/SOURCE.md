# KDA 来源与源码快照

- 950 优化来源：旧团队仓库 op/linear_attention/kda-fwd-liqianrui。
- 950 来源 commit：95b02f759b58d16aa944edbf5f62156aaf2d7bf6。
- 本仓基准：7431a58ecb83f3101344b8627e7d99bb70cca160。
- 本仓 kernel commit：1a436600448cbe8347498b333a98f0625dd5ca72。
- 官方 H200 GPU 参考 commit：34d165d82822d370f329b82c41bd3d33e7bf10cb。
- 采用源码快照；没有 submodule，也没有导入旧工作目录的运行时依赖。

## 迁移内容

复用 C13b 的 chunk=32 prepare/scan、VT=64 状态分块、短序列路径和通用递推。
保留 K!=V 的通用递推分派修复。适配新仓 Kernel/KDAFwdInterface 与 Ascend 注册。
KDACall 增加 lower_bound 实际数值和 has_dt_bias，公开 Op 原样传递这些调用事实。
生产代码使用本仓绝对模块导入；旧 baseline 仅保留在 perf/baseline 作为比较实现。

## 文件指纹

| 生效文件 | SHA256 |
|---|---|
| TileOPs-ascend950/src/tileops/kernels/ascend/linear_attention/kda_fwd.py | b42062f9970c1815d8cdd45752f3ef99f4c14be0a7b6aacad329204eecc7c3f5 |
| TileOPs-ascend950/src/tileops/kernels/ascend/linear_attention/_kda_chunked.py | 20f6824f545c93ab0a360bdc0506e0631cbbb6a5ee16bcc8a1228fd66409f001 |
| TileOPs-ascend950/src/tileops/kernels/ascend/linear_attention/_kda_tiled.py | 45806ecf3e1af405de8d20c41c9029ebdf69a37502423ef640513b3d0c73e0b5 |
| TileOPs-ascend950/src/tileops/kernels/ascend/linear_attention/_kda_gate.py | b2e9a878ccb97dd0235bd683bbcf3efc700cccc144c41b09ee2edfa8b906a1f2 |
| TileOPs-ascend950/src/tileops/kernels/ascend/linear_attention/_kda_recurrent.py | f0c5631aad4a3aa22ae56d15af4ddb1a420b1f62b5ec88f474d6f41538d893bc |
