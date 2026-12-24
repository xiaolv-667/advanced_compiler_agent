# 源码来源

- 团队基线：7431a58ecb83f3101344b8627e7d99bb70cca160。
- 旧 C12：695ea01716095181f19ae52a14581f664454fa56。
- 生效 NPU 源码提交：a1dc874480507f2247e3db2012c5feb5a646ac8b。
- 生效路径：TileOPs-ascend950/src/tileops/kernels/ascend/moe/grouped_gemm_fp8.py。
- SHA256：6d915e40e5cb7161d1206d57c4ccfd29874fa7a6cc7e57a720f8d15d00dfa18b（2026-12-24 duanyingjun 优化工作树；C12 原始 SHA256 为 15d442ac0ea9d4f6ff1a11a11bb1933c7afc71257a472f8c52e227066a596d26）。
- 本目录 grouped_gemm_fp8.py 是上述生效文件的逐字节快照。
- GPU 参考提交：34d165d82822d370f329b82c41bd3d33e7bf10cb；公开 nightly 快照 29dd6aee1a1c925b2345e80f738db2555f8ea984。
- baseline：perf/baseline_kernel.py，旧仓初始 NPU 实现，SHA256 e5ccc355ef9c516e769cf549cccf7764eb44843950486da830e68a5b98a91ff1。

14 个正式用例的计算 IR 保持相同；新增 CallSpec/KernelInterface 包装、ragged slab 缓冲与短 K 组大小适配。
