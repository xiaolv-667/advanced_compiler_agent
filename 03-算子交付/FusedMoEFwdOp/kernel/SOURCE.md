# kernel 来源

2026-12-24 · wuzhipeng · 950PR 开发快照 R34。R35 复测使用相同源码。

以本仓 `479b66f5396335d074ea5dbf6fc25aab64c862ca` 的 `TileOPs-ascend950/` 为基线。表中列出 13 个变更文件和未改动的关联文件。复现时使用[独立副本](../tests/README.md)，共享运行时保留原实现。此前的来源与贡献记录见[原版 SOURCE.md](https://github.com/xiaolv-667/advanced_compiler_agent/blob/479b66f5396335d074ea5dbf6fc25aab64c862ca/03-算子交付/FusedMoEFwdOp/kernel/SOURCE.md)。

完整运行树指纹为 `beac8201437cd8a523463cf1f9113414e5ebb9f719400aca8e008287a409ea8c`，算法见 [prepare_r34.py](../../FusedMoEExpertsFwdOp/tests/prepare_r34.py)。编译依赖为公开 TileLang 0.1.15 加进程级 [MoE Ring 扩展](../../FusedMoEExpertsFwdOp/tests/moe_ring/)。

| 快照 | 运行树中的文件 | 内容 | SHA-256 |
|---|---|---|---|
| [gemm/grouped.py](gemm/grouped.py) | `src/tileops/kernels/ascend/gemm/grouped.py` | 变更 | `0e539303ce88c2911947dc78c8a68a3ce723f9446da86542782b2f6cf4e7f601` |
| [moe/down_post_mega.py](moe/down_post_mega.py) | `src/tileops/kernels/ascend/moe/down_post_mega.py` | 变更 | `1c0707da3d0c503ad7cbb7dd44b8015ecf2ecaf696a42fb2c6d4a752701ba52d` |
| [moe/down_post_order_mega.py](moe/down_post_order_mega.py) | `src/tileops/kernels/ascend/moe/down_post_order_mega.py` | 变更 | `77ebd1c9e19f81320f618617bbd82ff13bd5c3e98b2a02aed4baf850a3105e65` |
| [moe/grouped_gemm.py](moe/grouped_gemm.py) | `src/tileops/kernels/ascend/moe/grouped_gemm.py` | 变更 | `174170b8b32219c08d53f5da3f503103208cd870bcbaa644850f6334f25a505c` |
| [moe/post_permute.py](moe/post_permute.py) | `src/tileops/kernels/ascend/moe/post_permute.py` | 变更 | `b27b7731fa0328484e1fa8d6857ead3e55cb436ea1e57be96e4452c3a45a5a3f` |
| [moe/pre_gate_up_mega.py](moe/pre_gate_up_mega.py) | `src/tileops/kernels/ascend/moe/pre_gate_up_mega.py` | 变更 | `8f1b77ca29ce9258daa8216863cad2f9e68db8db0436e5b42cf83c6a52a8a850` |
| [moe/pre_gate_up_order_mega.py](moe/pre_gate_up_order_mega.py) | `src/tileops/kernels/ascend/moe/pre_gate_up_order_mega.py` | 变更 | `c84b67d9f0f78a796fe3039c2b57f01bd098e362bc2e2e63541d48a5e0b7bbd9` |
| [moe/pre_permute.py](moe/pre_permute.py) | `src/tileops/kernels/ascend/moe/pre_permute.py` | 变更 | `0b56d570396a81f180bb9ddf625f80d34f7a4f54be3ca325d0680e5f13aa0772` |
| [moe/qwen3_order_mega.py](moe/qwen3_order_mega.py) | `src/tileops/kernels/ascend/moe/qwen3_order_mega.py` | 变更 | `16ff6aa2fba8ceb894b537918ad29d86336a60c2cf4199fa1ca50f961da5d4d3` |
| [moe/single_token.py](moe/single_token.py) | `src/tileops/kernels/ascend/moe/single_token.py` | 变更 | `fcd0393ff67e0c6ae1341db1aec28ad488dfb7723d83bde5ddd091fc270e3b12` |
| [moe/call_spec.py](moe/call_spec.py) | `src/tileops/kernels/moe/call_spec.py` | 变更 | `c73826bdf632f6d1ec30310950cf29cf775a4228f7e269591579bb850b78a19b` |
| [ops/moe/routed_expert/fused_routed_expert.py](ops/moe/routed_expert/fused_routed_expert.py) | `src/tileops/ops/moe/routed_expert/fused_routed_expert.py` | 变更 | `437abe2062c00e17d20e0289266ceaf31d733215a8daee0847829f94123a5fdf` |
| [ops/moe/staged.py](ops/moe/staged.py) | `src/tileops/ops/moe/staged.py` | 变更 | `c1d8f17c82a7a720509e6bfe1290484ff273b1bcf4cab278e4a298c3dd9aafa6` |
| [moe/indexed_expert.py](moe/indexed_expert.py) | `src/tileops/kernels/ascend/moe/indexed_expert.py` | 沿用 | `83f8b6e38a647f5e51a354c2db1dc5fac1624becaf43e29bc400facaefd68e47` |
| [ops/moe/fused_moe.py](ops/moe/fused_moe.py) | `src/tileops/ops/moe/fused_moe.py` | 沿用 | `5f7cdf593fd06a8e77a45a650e824c9deb5000c5d0a4fb3b78cf9e0224b62eea` |
