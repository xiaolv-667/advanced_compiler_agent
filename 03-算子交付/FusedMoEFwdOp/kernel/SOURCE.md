# kernel 来源

- 基线与同步：以 `integrate/op-lvpanhao-1218`（原 `16d32241` 快照之上，对应远端 `origin/feat/op-lvpanhao-1218` 最新提交）为基线，本目录已同步本轮全部有效优化后的当前版本（与 `TileOPs-ascend950/src/tileops/...` 对应文件逐字节一致）。
- 改动前原件 / 中间版本备份：`opt_backup_20261222/`（见末尾说明）。

## 本目录收录文件（当前仓库版本 SHA256）

- `gemm/grouped.py` (源 `src/tileops/kernels/ascend/gemm/grouped.py`，SHA256 `a0524f2fded5b9c978da1dcbe56bd89e145d42cf72fd5c4f44f93c32ef57beb4`)
  - 本轮新增 `_m_grouped_program_ends` L0 版本按 `_l0_versions(tile_m/tile_n, mad_k)` 修复（tile_n=320 L0B 越界）；新增 `_m_grouped_program_swigluoai_tail_ends`（Ends 直接算 sizes/offsets，供 gpt-oss 去 torch 小算子）。
- `moe/grouped_gemm.py` (源 `src/tileops/kernels/ascend/moe/grouped_gemm.py`，SHA256 `7ab0bebc78c7faf3b80ed930a394c3c5b160d14eedd682cbcd46fc7fb922ee66`)
  - `forward` 按需计算 sizes/starts（ends 路径跳过 Zero/Cat/Sub）；b1 单行专家 gated `blocks=24`；gpt-oss `ragged_rows=True` 走 `_m_grouped_program_swigluoai_tail_ends` 跳过 `_ensure_ranges`/`.all().item()`。
- `moe/fused_topk_tuned.py` (源 `src/tileops/kernels/ascend/moe/fused_topk_tuned.py`，SHA256 `6dc5ad4c275b7fda10ec28223d85e4af7d05eeb5772e84befa969352ac66eaac`)
  - 新增 `_make_t1_simd_main`：仅 `tokens==1 & experts==128 & float32 & softmax & renormalize & 无 bias & groups=1 & scale=1.0` 的 64-lane SimdVF 快路径（其余用例保持原 SimtVF）。
- `moe/pre_gate_up_mega.py` (源 `src/tileops/kernels/ascend/moe/pre_gate_up_mega.py`，SHA256 `80fe2bf06f5ebc7bcf60fb45c47a9db5e338d7b2293b4bdf8c623c3c4a4a8a18`)
  - `_SKEW_CONFIGS` G 7→8（后被 ds/kimi 全路由 staged 取代）。
- `moe/down_post_mega.py` (源 `src/tileops/kernels/ascend/moe/down_post_mega.py`，SHA256 `2bc6c22694c9e9e2fca3af6c29adb86ab9e37a98b047d3ed26b978faecc6886d`)
  - 保持 gpt-oss `160×320×192 st2` 配置（K-tail 与 160×288 st3 实测否决）。
- `moe/skew_prefill_staged.py` (源 `src/tileops/kernels/ascend/moe/skew_prefill_staged.py`，SHA256 `d1e80c28cb1b4997c37a29ab48d6e13fd1043f8e6f4e82b6cc432454ac79d6a7`)
  - 新增：ds-v3/kimi-k2 skew prefill 专用 staged 无 Ring 双 GEMM（gated `128×256×128 st3 nmajor` + down `128×256×256 st2 nmajor`）。
- `moe/single_token_moe.py` (源 `src/tileops/kernels/ascend/moe/single_token_moe.py`，SHA256 `796018d89b15fa036f2c60a63aa763add479af97244d3ea1b17856ac1ddd7e70`)
  - 新增：56-AIV 双核 b1 GEMV（v2 双缓冲+4 路累加器），作为其他 T==1 形状回退路径保留。
- `moe/single_token_cube.py` (源 `src/tileops/kernels/ascend/moe/single_token_cube.py`，SHA256 `9493f64ef7a0c59990f6ba03da59d9f63a769ad5a1373df51b9378948ecef553`)
  - 新增：b1 Direct T=1 Cube（`gate_up_t1` 跳 pre_permute/Sizes + SimdVF epilogue 折入路由权重；`down_t1` 28 块 80/64 列静态分区、L0C 跨 8 路由累加、`tile_k=256`、一次 L0C→GM 写回）。
- `moe/qwen3_order_mega.py` (源 `src/tileops/kernels/ascend/moe/qwen3_order_mega.py`，SHA256 `b4ae67c7379aeccc2265a4f035eb764fd3ede5e390dd27bc0606f97d344ee1f6`) 与 `moe/down_post_order_mega.py` (SHA256 `65b2abf03373bae04f13d86b8f424547dccff10c3a78d8b64e95a3baf37be4a5`)：qwen3 ordered mega（保持基线配置；双桶/256 tile 变体实测否决）。
- `moe/pre_permute.py` (源 `src/tileops/kernels/ascend/moe/pre_permute.py`，SHA256 `9c180ac22daff8fba727263e173c4fd727e91633407d9178a6fffe769498f1be`)
- `moe/post_permute.py` (SHA256 `f2f86855eca2ce4956dc3a50c95a39ee886b8085a1c68ec855caec64983f165e`)
- `moe/indexed_expert.py` (SHA256 `83f8b6e38a647f5e51a354c2db1dc5fac1624becaf43e29bc400facaefd68e47`)
- `moe/call_spec.py` (源 `src/tileops/kernels/moe/call_spec.py`，SHA256 `bac759ea769bc9d09680eb06e937432bbb22fe2b7972564bc038eceaa17c833f`)
- `ops/moe/staged.py` (源 `src/tileops/ops/moe/staged.py`，SHA256 `cc2ae690cbf3a5f239d4f4f886fb2abb5a47efe3c4bf1df46c94827813e396cd`)
- `ops/moe/routed_expert/fused_routed_expert.py` (源 `src/tileops/ops/moe/routed_expert/fused_routed_expert.py`，SHA256 `6b108e61111be759fc4704ccf938a76ae364cbc47da124a9b8c5f9fc32e782d4`)
  - 本轮：单 token 分支默认 b1 Direct Cube（其他 T==1 形状回退 GEMV）；`self._skew_routing` 专用 staged 分支（ds/kimi prefill）调用 `skew_prefill_staged.py` 的 gate/down/post 组合，非 skew 均匀路由保持原路径。

## 备份目录 `opt_backup_20261222/`

- `fused_routed_expert.py.orig`、`gemm_grouped.py.orig`、`grouped_gemm.py`、`pre_gate_up_mega.py`：本轮开始前/第一轮改动前原件。
- `qwen3_order_mega.py.qwen3orig`、`down_post_order_mega.py.qwen3orig`、`down_post_order_mega.py`：qwen3 双桶实验前备份（实验已回退）。
- `grouped_gemm.py.pre_pref`、`grouped_gemm.py.pre_swigluoai_ends`、`gemm_grouped.py.pre_swigluoai_ends`：中间版本备份。
- `fused_topk_tuned.py.simd`、`single_token_cube.py.pre_simd`：SimdVF 改动前备份。

代表性能与正确性证据见 `../perf/`（`opt_log.md` §1–§16、`perf.json` 冻结旧值未覆盖）、`../perf_opt/优化方法.md`、`../专家评审材料_语义与本轮优化_20261222.md` 与 `/workspace/.tmp-fusedmoe-mbu/` 原始 run。
