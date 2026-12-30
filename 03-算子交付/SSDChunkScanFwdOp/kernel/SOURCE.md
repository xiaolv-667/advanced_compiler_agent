# SSDChunkScanFwdOp 内核来源

运行实现位于 `TileOPs-ascend950/src/tileops/kernels/ascend/mamba/chunks.py`，融合路径见 `_direct_scan` 和 `AscendSSDChunkScanKernel`。

本目录的 `chunks.py` 对应 2026-12-22 实测交付快照，沿用 #4 的导入路径。共享运行文件还包含上游的 SSDChunkState 优化，请勿用整份交付快照覆盖运行文件。
