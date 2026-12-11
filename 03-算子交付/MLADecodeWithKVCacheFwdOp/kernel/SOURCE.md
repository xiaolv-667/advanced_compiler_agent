# 实现来源与接入

- 团队新仓基线：xiaolv-667/advanced_compiler_agent，main commit 7431a58ecb83f3101344b8627e7d99bb70cca160。
- 旧交付源码：Op-Development/tilelang-ascend-npu-ops，commit 63012cef63c6d98364c3463b0f80df01def453da。
- 旧名称 MLADenseDecodeFwdOp 对应本仓已有的 MLADecodeWithKVCacheFwdOp：四个输入 q/q_pe/k/k_pe，K 同时作为 V，输出 [B,H,D]。复用已有 Op、CallSpec、Manifest、Workload 和 benchmark 注册。
- 生产实现：TileOPs-ascend950/src/tileops/kernels/ascend/attention/mla_decode.py；通过 register_kernel_type 添加 Ascend backend。
- kernel/mla_decode.py 是生产源码的完整快照，SHA256 见 ../evidence/source_equivalence.json。
- kernel/baseline_950.py 是旧仓 baseline 的原样快照，仅供 ../perf/compare.py 提供同输入对照，生产分发不选择它。
- C101 的 7 个计算/编译函数和 forward 主体均作 AST 等价检查；改动限于 Kernel/Interface 继承、CallSpec 构造入口、dtype/device 信息和 backend 注册。
- 公开 H200 来源：tile-ai/TileOPs commit 34d165d82822d370f329b82c41bd3d33e7bf10cb；nightly snapshot commit 29dd6aee1a1c925b2345e80f738db2555f8ea984。
- GPU 公开结果的名称仍为 MLADenseDecodeFwdOp；14 条 BF16 数据已按完整 shape 和 dtype 核对。没有匹配的 FP16 数据不填充。
- kernel_commit 在 MANIFEST.yaml 中记录源码提交，验收材料另作提交；由源码 SHA256 校验实际验证的内容。
