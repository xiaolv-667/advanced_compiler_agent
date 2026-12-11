# 源码来源

- 新仓基线：xiaolv-667/advanced_compiler_agent，7431a58ecb83f3101344b8627e7d99bb70cca160。
- 旧优化来源：Op-Development/tilelang-ascend-npu-ops，op/convolution/conv2d-liqianrui，5bd52331b659aaf498bd080152d9e60f7de4da4b。
- 当前保留版本：027b＋030；原始 950 baseline 同时保留用于同环境对照。
- 新仓代码提交：f947d5c7e0e6b602112ee18a04935b620d1ac27f。

生产目录：TileOPs-ascend950/src/tileops/kernels/ascend/convolution/。
本目录 convolution/ 为实际执行代码快照，SHA256.json 记录每个文件哈希。
新适配层继承 Conv2dFwdInterface，以完整 Conv2dCall 作为构建缓存键，注册为 Conv2dFwdOp 的 Ascend 实现。
其他计算模块只调整包路径和导入格式。原始源哈希、AST 核对和头文件逐字节核对在 ../evidence/。
公开 Op、Manifest、Workload 和 CUDA 实现沿用新仓。
