# kernel 生效件

- 来源：`TileOPs-ascend950-v010/src/tileops/_kernels/ascend/attention/dsa_decode.py`
- 本包改动：
  1. `HEAD_TILE 64 → 32`：原 kernel 动态 UB 232,192 B 超过运行时上限（EE1017 起不来），
     降块后约 165 KB；
  2. dense Cube 路径在 950PR 样片上仍 507015（aicore error），默认改走**精确标量兜底**；
     `DSA_USE_CUBE=1` 可重新启用 dense 路径（待修复后）。
