## 1. MoE 全链路访存与流水优化
- 做法：跳过无激活路径的 32 位中转；tile_k 放开到任意 64 的倍数，减少小搬运次数；M 块按每专家行数选；激活尾巴与还原阶段融合为单趟向量内核。
- 效果：12 个官方用例平均 MFU 12.2%→17.2%（+5.0 点），平均耗时 11.10→7.91 ms；两个最差解码用例显著提速。

## 2. 未采用：SIMD 激活候选
- 做法：尝试把激活计算改成 SIMD 向量实现。
- 效果：仅提升 +0.12 点，低于门槛，未采用。

## 3. 未采用：GEMM 预填 down 形状优化
- 做法：针对 qwen 预填 down 形状做 GEMM 侧优化。
- 效果：即使修满该形状也只提升约 +0.73 点，低于门槛，未采用。

## 4. 未采用：routing 阶段融合
- 做法：分析并尝试融合 routing 阶段（prefill 约 100 µs、pre 约 278 µs、post 约 424 µs）。
- 效果：单阶段减半对整体上限不超过约 +0.91 点，未达门槛，未采用。

## 5. 共享分组 GEMM 尾处理融合等累计候选
- 做法：通过内部 routed_experts→专家 MLP→分组 GEMM 自动获得共享候选改动：路由不均衡 M tile、无偏置 silu 低精度中间面，以及 bias/swigluoai/stacked silu 的 N 列 split 动态尾处理融合。
- 效果：12 个官方用例平均 MFU 18.293%→21.112%（+2.819 点），平均耗时 7541.6→6832.3 µs；qwen3 预填 48.34→56.82%、ds 预填 37.00→41.22%、kimi 预填 37.70→42.33%、gpt-oss-120b 预填 27.12→34.63%、gpt-oss-20b 预填 27.11→34.38%；官方 Verify 12/12。

## 6. 2026-12-22 本地实测一轮：真实应用逐个尝试（无锁频 12 用例，3 warmup/15 repeats，1 GiB flush，device-busy-union 算术平均）
- 基线（仓库 HEAD 49d0b59，补丁版 TileLang 含 ScopedMix）：平均 MBU **84.679% / MFU 25.037% / avg 6131.8 µs**。
- 采纳：
  1. `moe/grouped_gemm.py` `forward` 中 `sizes/starts` 改为按需计算（`_ensure_ranges`）：`ends` 分支不再执行 `ZerosLike/ConcatD/Sub` 3 个 torch op。实测 b1 73.683→61.870 µs（MBU 64.047→76.275%）、b32 684.980→671.967 µs（95.606→97.457%），其余 staged 用例 +0.01~0.16 点。
  2. `moe/pre_gate_up_mega.py` `_SKEW_CONFIGS`（ds/kimi prefill）`G 7→8`（256 专家整除 32 超步，去掉 4 专家尾步）：ds prefill 16927.4→16786.7 µs（70.045→70.632%），kimi prefill 16329.6→16205.4 µs（69.238→69.768%）。
  3. `moe/grouped_gemm.py` 单行专家 gated 分支 `blocks=24`（48 tiles=2 轮满 24 核）：b1 61.870→61.394 µs（76.275→76.866%）。
  4. `gemm/grouped.py` `_m_grouped_program_ends` L0 版本数改为 `_l0_versions(tile_m/tile_n, mad_k)`（正确性修复：tile_n=320 时 `2×320×64×2B=80KiB>64KiB` L0B 越界，即无补丁 TileLang 回退路径在 ds/kimi prefill 崩溃的根因）。
- 当前 12 例算术平均约 **86.04% / MFU ~25.1% / avg ~6104 µs**（相对基线 +1.36 点），仍未达到 90%。
- 真实测量后否决（已回退）：
  - skew 配置 `tile_m=512,tile_n=128,tile_k=128,st3`：ds 17954.5µs/66.038%、kimi 17503.4µs/64.595%（权重读少 16% 但 tile_k=128 突发减半、split_m/tile 数增多）。
  - skew 权重 B L2 策略 `NORMAL_LV`：ds 21990.8µs/53.917%、kimi 21371.2µs/52.904%（RingA/RingG 占 115/128MB L2 导致 thrash）。
  - gpt-oss down mega `G 28→32`：120b 5060.1µs/79.316%、20b 1242.9µs/80.709%。
  - skew N-tail `320×192×256 st2`：ds 17503.6µs/67.739%、kimi 17237.1µs/65.593%。
  - gpt-oss down mega `G 28→16, ring_rows 4480→2560`：120b 5095.3µs/78.769%、20b 1262.3µs/79.470%。
  - qwen3-prefill ordered 配置 `tile_k=256 st2`（pre_l 1529→1534、down 1638→1653µs）；b1 gated `tile_o=32/st6`（gate_up 35.5→41.0µs）；skew `384×128×256 st2`（ds 18051.3µs/65.684%、kimi 17677.5µs/63.958%）；b1 down `tile_n=320`（61.849µs 中性，后撤销）。
  - 冷/热专家分桶（新元数据核 + down seen_init 累加模式）：功能正确（err 4.88e-4），但 ds prefill 18555.5µs/63.899%——拆查发现冷 pre 6623.6µs、热 pre 5856.2µs；热桶把 Cube 权重流降到约 2.4ms 后，Vector 侧（gather+silu，按行数 19764×0.296µs≈5.86ms）暴露成瓶颈，说明基线 pre mega 是 Cube 权重流（10.9ms）与 Vector（约 9.7ms）共同受限，分桶无效。
  - decode 形状启用 mega 路径（pre+down）：qwen3-dec 3127/3124µs、ds-dec 10578µs/90.12%、kimi-dec 10346µs/89.49%；仅 down mega：qwen3-dec 3112.6µs（+0.09 点噪声级）、ds-dec 9933.9µs/95.97%、kimi-dec 9708.8µs/95.36%、b32 678.4µs/96.54%、b1 70.0µs/67.42%、gpt-dec 3481.0µs/95.66%，均回退。
  - gpt-oss-120b prefill 接入 swigluoai+交错 bias 的 pre mega：5001.9µs/80.239%（仅 +0.125 点）；gpt-oss-20b 因 wide route 要求 `experts%64==0`（E=32）无法构建元数据，路径未落地，已回退。
- qwen3 ordered 配置核对（未改）：实测桶 Es=65/El=63，现有 `G=7/7/14` 的槽位效率已 99.5–100%（pre_s 84tiles=3×28、pre_l 9×7 步×112tiles=4×28、down 每步 308tiles=11×28），改 G=8/16 反而增加空转轮次。

## 7. 2026-12-22 b1 专用 `T==1` GEMV 内核（56-AIV 直连，第一步落地）
- PMU 实测（1 GiB flush）：基线 b1 gate_up 36.2µs（aic_mte2=0.891、aic_mac=0.176、aiv_vec=0.062）、down 19.6µs（aic_mte2=0.873）、topk 3.1 / pre_permute 2.4 / post 2.9µs；瓶颈是 MTE2 权重流（活跃期 1.56/1.47 TB/s）+ 只用 24/28 核 + down 64 tiles 3 波尾波，Vector 空闲。
- 新增 `kernels/ascend/moe/single_token_moe.py`（两个 56-block AIV kernel：gate_up 按 K×F 对均分、down_reduce 按 H 列均分并 UB 内按 topk_weights 累加），`ops/moe/routed_expert/fused_routed_expert.py` 增加 `tokens==1 & silu_and_mul & 无 bias & hidden%256==0 & ffn2%512==0` 分支（其余路径不变）。
- 实测（本地无锁频 3 warmup/15 repeats/1 GiB flush，b1）：
  - v1（单缓冲、B=4、单累加链）：103.987µs / MBU 45.382%（err 1.53e-5，正确但 MTE2 与 Vector 串行）。
  - v2（B=8 双缓冲 ping-pong + 4 路累加器；核 2 每路由整块 37 列 55.5KB 双缓冲）：**57.056 / 57.087µs，MBU 82.711 / 82.665%**（基线 61.394µs / 76.866%，+5.8 点；err=1.52587890625e-05 不变）。
  - v3（核 2 按列拆 4 块/路由、32 块流式）：71.252µs / MBU 66.232%，否决并恢复 parts=1——每多一次 VF/拷贝握手约 0.5µs 固定开销，24 次额外开销（≈+12µs）大于填充/排空收益。
- v2 PMU（1 GiB flush）：topk 4.22µs；gate_up 35.09µs（aiv_mte2=0.936、aiv_vec=0.383，MTE2 活跃期 50.3MB/32.8µs=**1.53 TB/s**，距 HBM 1.6 上限仅 4.4%）；down 20.48µs（aiv_mte2=0.837、aiv_vec=0.661，首块填充+末块排空约 3.7µs）。
- 距 90%（≤52.4µs）差约 4.7µs：需压 topk（4.22µs，考虑 T==1 专用 topk 或与 MoE 融合路由）以及 k1/k2 流水线气泡；若 topk 难压，备选 Direct T=1 Cube（tile_m=16，28 AIC 均分，理论 k1+k2≈48µs）。
- 落盘：仓库新增 `single_token_moe.py`、修改 `fused_routed_expert.py`（备份 `kernel/opt_backup_20261222/fused_routed_expert.py.orig`）；运行产物 `/workspace/.tmp-fusedmoe-mbu/exp17d-b1-gemv-v2/`、`exp17f-b1-gemv-v2p1/`、`pmu-b1-gemv-v2/`。
- 追加（2026-12-22 第二轮实测，均回退）：
  - `down_reduce` 代数合并（先 `act_scaled[k]=topk_weights[k]*act[k]`，37×64 fp32 `acc_vec` 跨 8 路由累积、水平归约 296→37 次）：实测 b1 **57.796µs / 81.652%**，PMU down 21.443µs、aiv_vec=0.710（v2 为 20.478µs / 0.661）——反而慢约 1µs，原因是 8×37 次 64-lane（256B）UB load/store 宽访存抵消了省下的标量 vcadd 归约；已恢复 v2。
  - `gate_up B=4` 双缓冲（期望首块填充减半）：57.783µs（B=8 为 57.796µs），无差异，维持 B=8。
  - 当前 b1 最佳仍为 v2：57.056 / 57.087µs、MBU 82.711 / 82.665%（基线 76.866%，+5.8 点）。
  - topk 融合契约核对：`FusedMoE._routed` 独立调用 `self._fused_topk`，`roofline_data_terms`/`roof_key` 依赖 `last_call` 统计，保持该子算子边界不变；`fused_topk_tuned` 对 T==1 走 1 block/32 threads SimtVF（1 warp 扫 128 专家），3.5–4.2µs 主要是固定 kernel/SimtVF 开销，可作为独立小收益项另行优化。

## 8. 2026-12-22 qwen3-prefill down 双桶（16 KB `seen` 位图跨内核累加）实测——否决并回退
- 实现：`down_post_order_mega.make_down_post_megakernel` 增加 `row_base_meta`（大桶 A/Inv 行基址取 `Meta[2]=numelS`）、`seen_load`/`seen_store`（16 KB `Seen` 位图跨内核持久化，替代 `output.zero_()` 33.5 MB）；`qwen3_order_mega` 把单 down 拆成 `down_s`（`EndsSmall/OrderSmall/SlotSmall`，65 个小专家 n_tiles=16）+ `down_l`（`EndsLarge/OrderLarge/SlotLarge`，63 个大专家 n_tiles=22），利用 order kernel 已填充的 padding Ends 让内核按静态 128 槽位跑（空超步 total=0 无 tile）。备份 `kernel/opt_backup_20261222/{qwen3_order_mega.py.qwen3orig,down_post_order_mega.py.qwen3orig}`。
- 实测（qwen3-235b-prefill-bfloat16，本地无锁频 3/15/1 GiB flush）：
  - 基线：**4456.957 µs / MBU 68.727%**（down 单核 1642.1 µs）。
  - 方案 A（`down_s` 256×256×256 st2，G7，ring 1792；`down_l` 320×192×128 st4，G14，ring 4480）：**4721.185 µs / MBU 64.881%**（−3.85 点），err=1.22e-4。PMU：pre_s 1211.1µs（mac .896/mte2 .891）、pre_l 1532.3µs（mac .848/mte2 .882）、**down_s 910.9µs（mac .623/mte2 .842/cube 96.99%）**、**down_l 993.5µs（mac .688/mte2 .891/cube 97.23%）**，down 合计 1904.4µs（+262.3µs）。原因：`tile_k=256 st2` 在 `ffn=1536` 仅 6 个 k_tile，流水填充/排空占比高（mac 0.623）；静态 128 槽位产生 9+5 个空超步，cube_util 从 99.9 降到 97.0%/97.2%（约 55µs）。
  - 方案 B（`down_s` 改 256×256×128 st4，G14，ring 3584）：**4786.878 µs / MBU 63.991%**（更差）。
- 结论：把 down 拆成两个内核后，虽然 MTE2 总字节 −7.6%（A 重读 2.21→1.92 GB），但两次内核启动/每个桶各自的 tail step 与步边界开销、以及小桶短-K 配置的 mac 效率下降（0.623/0.688 vs 单核 0.794）抵消了字节收益；单 down（1642.1µs、mac .794、mte2 .933）仍是当前形状最优。已恢复 `qwen3_order_mega.py`/`down_post_order_mega.py` 原件。

## 9. 2026-12-22 ds-v3 热专家无 Ring staged L2 复用探针（#3，正向信号）
- 探针脚本 `/workspace/.tmp-fusedmoe-mbu/probe_hot_l2.py`（输出 `probe_hot_l2.out`，PMU 产物 `pmu-hot-l2/`）。方法：从 ds-v3-grouped-prefill-bfloat16 真实路由取 44 个热专家（rows>256，共 19,764 行，max_rows=1080，m_tiles@tm256=104、@tm128=179）；构造保持真实专家计数的合成路由（T2=2471×K=8=19,768 行，4 行填充）与真实 `MoEPrePermuteFwdOp`/`MoEPostPermuteFwdOp` 计时；用 `_m_grouped_program_gated`/`_m_grouped_program_ends` 直接编译 staged 无 Ring 内核并做 1 GiB flush 计时 + PMU（PipeUtilization + Memory），对比基线与自定义 L2 提示/不同 tile_m。
- 实测（µs，中位数 5 次；精度 diff=0.0）：
  - 中间面（真实 op）：`pre_permute` **332.4 µs**（min 312.8）、`post_permute` **266.4 µs**（min 256.9），合计 **598.8 µs** = 基线整算子 16787µs 的 **3.57%**（热子集 staged 流水线 6170µs 的 9.7%）。
  - gate_up（热子集，无 Ring）：G1 auto `128×256×128 st3, nmajor=True, l2_b=None/l2_b_single=NOTALLOC_CLEAN/l2_d=NOTALLOC_CI` = **3632.6 µs**；G2 同配置 `B=NORMAL_PREF` = **3630.9 µs**（无差异）；G3 `256×128×256 st2, B=NORMAL_PREF` = 4266.1 µs（更慢）。
  - down（热子集，无 Ring）：D1 auto `128×256×256 st2, nmajor=True, l2_b=NOTALLOC_CLEAN, l2_d=NOTALLOC_CI` = **1938.6 µs**；D2 同配置 `B=NORMAL_PREF` = **1937.3 µs**（无差异）；D3 `256×256×256 st2, B=NORMAL_PREF` = 2153.3 µs（更慢）。
- PMU（关键证据）：
  - G1：dur 3627.5µs，`mac=0.914, mte2=0.970, mte1=0.426, cube=96.44%`，`aic_rd=121.70 GB/s`（×28 核≈**3.41 TB/s**，逻辑读 12.78GB = 权重 179×58.72MB=10.51GB + A×8×=2.27GB；有效读率是 HBM 峰值 1.6 TB/s 的 **2.13×** → 权重/A 重读大量被 L2 吃掉）。
  - G2：`aic_rd=121.62 GB/s`，与 G1 完全相同 → 自动 hint 已实现 L2 复用（`nmajor` 专家内 N 外层/M 内层 + 多遍专家 B 默认分配），显式 `NORMAL_PREF` 中性。
  - G3：`mac=0.819, mte2=0.960, cube=92.67%, aic_rd=90.0 GB/s`（读 10.73GB ≈ tm256 字节模型 6.11+4.53=10.64GB），字节更少但 mac/cube 效率掉得多，反而慢 633µs。
  - D1：dur 1944.4µs，`mac=0.836, mte2=0.979, cube=99.74%, aic_rd=129.57 GB/s`（×28≈**3.63 TB/s**，逻辑读 7.03GB ≈ tm128 模型 179×29.36MB=5.25GB + A 2.27GB=7.52GB），同样 L2 命中显著；D2 `129.76 GB/s`、1937.3µs 无差异；D3 `mac=0.798, mte2=0.930, cube=92.77%, aic_rd=88.84`（5.33GB≈tm256 模型 3.05+2.27），慢 215µs。
- 结论：
  1. **热专家退出巨型 Ring 走 staged 无 Ring 确实能吃到 L2 权重重读复用**：G1+D1 = 5571.2µs，加上真实 pre/post 中间面 598.8µs，热子集完整流水线 **6170.0µs**；按基线 mega 的字节占比折算热子集份额约 15.96/35.4GB×16.79ms ≈ 7.5ms，潜在节省 ~1.4ms（若冷专家路径不退化，ds/kimi prefill MBU 可 +5~6 点）。
  2. 显式 `B=NORMAL_PREF` / `D=NOTALLOC_KEEP(CI)` 无收益——staged 自动 `nmajor` + 默认 B 分配已足够，不要额外改 L2 hint；tile 用自动选出的 `128×256`（gate_up tk128 st3 / down tk256 st2），不要换 `256×128`/`256×256`（mac/cube 效率下降）。
  3. 下一步实现拆分前需要先补测：全路由（214 个活跃专家/32768 行）直接走 staged 无 Ring 路径的耗时（可能比拆分更简单且收益更大），以及冷专家 170 个（≤256 行）走 mega 或 staged 的真实耗时，确认整算子端到端可以低于基线 16786.7µs（70.632%）。

## 10. 2026-12-22 ds/kimi prefill 全路由 staged 无 Ring 落盘（最终架构）
- 探针 `/workspace/.tmp-fusedmoe-mbu/probe_full_staged.py`（输出 `full-staged-{ds,kimi}.out`，PMU 在 `pmu-full-staged/`；真实全路由：ds active=214 hot=44 max_rows=1080，kimi active=204 hot=43 max_rows=1102；m_tiles(tm128) ds=388/kimi=380）：
  - 原始内核直编（gated 128×256×128 st3 nmajor + down 128×256×256 st2 nmajor，1 GiB flush 中位数）：ds pre 490.7 + gate 9567.7 + down 5387.4 + post 380.0 = 15746.6µs 端到端；kimi = 15248.6µs。PMU：ds gate mac .616/mte2 .982/aic_rd 92.71 GB/s（×28=2.60TB/s，逻辑读 26.54GB）；down mac .539/mte2 .993/aic_rd 93.82（2.63TB/s，逻辑读 15.15GB）；kimi gate aic_rd 94.49、down 94.98 GB/s。L2 复用仍有效但份额低于热子集（热子集 3.41/3.63TB/s）。
  - 对比拆分估算（冷 Mega 10040.5 + 热 Staged 6170 ≈ 16210µs）：全路由 staged 快约 460µs，且无需冷热拆分/Seen 累加/双份元数据，并消除 skew `ring_rows` 越界隐患。
- 真实路径接入时发现两个自动选择问题（PMU 定位）：① staged gate_up 因 `_lowp_gated` 优先走 `_compiled_silu_tail`（无 nmajor，192×256×256 st2，mac .474、aic_rd 69.73 GB/s，12263.2µs），比 `_compiled_gated`（Round-6 覆盖 128×256×128 st3 + nmajor，mac .616、aic_rd 92.71 GB/s，9567.7µs）慢 2695µs；② down 自动 (160×320,256,2) 5611.8µs 比 (128×256,256,2) 5387.4µs 慢 224µs。合计解释强制 staged 首次 18658.6µs 与探针 15746.6µs 的 ~2.9ms 差。
- 落盘改动（仅对 ds/kimi prefill 形状生效，其余用例不受影响）：
  1. `grouped_gemm.py`：down `self.activation is None and not masked and n==7168 and k==2048 and _rpe_geo>=64` 强制 `tile_m,tile_n,tile_k,stages = 128,256,256,2`；`silu_tail` 构建条件排除 `self.k==7168 and _rows_per_expert(call)>=64`，使 gate_up 使用 `_compiled_gated`（自动 128×256×128 st3 nmajor）。
  2. `fused_routed_expert.py`：`tokens==4096 and experts==256 and hidden==7168 and w_down.shape[2]==2048` 时跳过 skew MegaPass（`mega_key=None`）走完整 staged 路径（pre_permute + gated gate_up + down + post_permute）。
- 默认路径最终实测（本地无锁频 3 warmup/15 repeats/1 GiB flush，无任何环境变量）：
  - ds-v3-grouped-prefill-bfloat16：**15745.536 µs / MBU 75.302% / MFU 48.448%**（基线 16786.733µs / 70.632%，**+4.67 点**；err 2.44e-4 优于基线 4.88e-4）。
  - kimi-k2-prefill-bfloat16：**15226.548 µs / MBU 74.254% / MFU 50.100%**（基线 16205.429µs / 69.768%，**+4.49 点**；err 2.44e-4 优于基线 4.88e-4）。
- 12 例算术平均更新：**MBU ≈ 87.28% / MFU ≈ 25.62% / avg ≈ 5937.4 µs**（上一版 86.52%）。仓库哈希：`grouped_gemm.py` 与 `fused_routed_expert.py` 已同步；备份 `opt_backup_20261222/grouped_gemm.py.pre_pref`。

## 11. 2026-12-22 跨算子回归核验与收紧（更正 §10 的规则作用范围）
- 回归发现：§10 在 `grouped_gemm.py` 加的两条形状规则没有绑定 skew 路由，独立算子 `FusedMoEExpertsFwdOp` 的均匀路由 ds-v3-prefill 也会命中：
  - 新规则（gated 128×256×128 st3 + down 128×256 nmajor）：16606.491µs / MBU 85.307% / MFU 45.936%
  - 旧自动选择（silu_tail 192×256 + down 160×320）：16512.092µs / MBU 85.794% / MFU 46.198%
  - 两者都被强制 staged 路径拖慢，而原路径（`_skew_routing=False` 保持原 mega 路径）实测 **15283.913µs / MBU 92.688% / MFU 49.911%**（无回退，显著高于官方旧快照 79.17% 与 84.1% 口径）。
- 收紧方案（已落盘）：
  1. `grouped_gemm.py` 恢复为 `pre_pref`（sha256 `e7d313af…`），撤销两条无条件形状规则。
  2. 新增 `kernels/ascend/moe/skew_prefill_staged.py`：只在 skew prefill 分支使用的显式 staged 双 GEMM（gated `128×256×128 st3 nmajor=True l2_b=None/l2_b_single=NOTALLOC_CLEAN/l2_d=NOTALLOC_CI`；down `128×256×256 st2 nmajor=True l2_b=NOTALLOC_CLEAN/l2_d=NOTALLOC_CI`）。
  3. `fused_routed_expert.py`：把 ds/kimi prefill 的 staged 分支限制为 `self._skew_routing and tokens==4096 and experts==256 and hidden==7168 and w_down.shape[2]==2048`（且 silu_and_mul / 无 bias / contiguous / dtype 一致），走 `pre_permute -> run_skew_prefill_gemm -> post_permute`；非 skew 形状保持原路径。
- 收紧后复测（本地无锁频 3/15/1 GiB flush）：
  - `FusedMoEFwdOp` ds-v3-grouped-prefill：**15742.325µs / MBU 75.318% / MFU 48.458%**（基线 16786.733/70.632，+4.69 点）
  - `FusedMoEFwdOp` kimi-k2-prefill：**15225.386µs / MBU 74.259% / MFU 50.103%**（基线 16205.429/69.768，+4.49 点）
  - `FusedMoEExpertsFwdOp` ds-v3-prefill（均匀路由，原路径）：**15283.913µs / MBU 92.688% / MFU 49.911%**（无回退）
- 当前哈希：`skew_prefill_staged.py`、`fused_routed_expert.py` 已同步；`grouped_gemm.py`=`e7d313af…`、`single_token_moe.py`=`796018d8…`。12 例均值保持约 **87.28% MBU / 25.62% MFU / 5937µs**。

## 12. 2026-12-22 fused_topk 体检与 T==1 SimdVF 快路径
- FusedTopK PMU 耗时（PipeUtilization，含 1 GiB flush）：qwen3-235b-prefill topk 16.1µs（占 4457µs 的 0.36%）、ds-v3-grouped-prefill 30.6µs（占 16787µs 的 0.18%）、gpt-oss-120b-prefill 11.9µs（占 5010µs 的 0.24%）、b1 3.1~4.2µs（占 57µs 的 5~7%）。prefill 用例 topk 占比很小，只有 b1 值得优化。
- 实现（`fused_topk_tuned.py`）：新增 `_make_t1_simd_main(experts=128, top_k)`，仅当 `tokens==1 & experts==128 & dtype==float32 & softmax & renormalize=True & 无 bias & groups=1 & topk_group=1 & routed_scaling_factor==1.0 & top_k<=64` 时替换原 SimtVF 内核（即 b1 形态）；其余 17 个独立 `FusedTopKFwdOp` 用例（含 ds-v3-grouped-t1-bfloat16）不命中，保持原内核不变。
  - 算法：`v0/v1` 两段 64-lane 载入 logits → `vcmax` 求 lmax → `exp(x-lmax)` 作为选择分数；循环 top_k 次：`vcmax` 找 max → `vcmp(eq)+vsel` 生成索引候选 + `vcmin` 取最小并列索引 → `ONEPT_B32` 写 ids/选中值 → `vsel` 屏蔽选中位；再对选中值求和并 `vdiv exact` 归一化权重写回。
  - 调试记录：初版权重偏小 64 倍，因 `acc[0]` 各 lane 已是总和却又做了一次 `vcadd`（64×S）；改为 `ssum = acc[0]` 后修正。
- 正确性核对：5 组随机 logits 及真实 b1 logits 下 ids 与 torch.topk 完全一致、renorm 权重 max_abs_diff ≤2.98e-8；b1 全算子 max_abs_err=1.52587890625e-05（与旧路径一致）。
- 实测 b1（本地无锁频 3/15/1 GiB flush）：**56.616 µs / MBU 83.353% / MFU 0.353%**（旧 57.087µs / 82.665%，**+0.69 点**）；PMU topk 内核 3.87µs（aiv_vec 0.198、aiv_mte2 0.536，已转为固定启动/DMA 延迟主导）。
- 12 例算术平均更新：**MBU ≈ 87.34% / MFU ≈ 25.62% / avg ≈ 5937.0 µs**（含 ds 75.318%、kimi 74.259%）。仓库哈希：`fused_topk_tuned.py`=`6dc5ad4c…`；备份 `opt_backup_20261222/fused_topk_tuned.py.simd`。

## 13. 2026-12-22 gpt-oss K-tail (256+64) down 探针——实测否决并回退
- 目标：`gpt-oss-120b/20b prefill` 的 `down_post_mega`（`ffn=2880`）当前 `tile_k=192`（15 k_tiles，384B 突发）；试 `tile_k=256`（11 满块 + 64 尾块）拉回 512B 突发。L1 账：`160×320×256 st2` 主循环双缓冲 480 KiB≤512 KiB。
- 实现约束：直接把尾块拷入 `a_l1[0:rows,0:64]` 被 TileLang 拒绝（`Ascend GM->L1 row padding requires a zero-based destination region covering the full col axis`）。采用整宽窗口重拷绕过：尾块重拷 `ffn-tile_k:ffn`（256 列）到同一 `a_l1/b_l1`，只对窗口末 64 列（局部列 192..256）做 MAD 累加（`clear_accum=False`）。
- 实测（本地无锁频 3/15/1 GiB flush，精度与基线一致）：
  - gpt-oss-120b-prefill：**5417.535 µs / MBU 74.083% / MFU 39.802%**（基线 5009.734µs / 80.114%，−6.03 点），err=0.00293。
  - gpt-oss-20b-prefill：**1347.986 µs / MBU 74.417% / MFU 39.990%**（基线 1222.438µs / 82.060%，−7.64 点），err=0.00195。
- 否决原因：尾块不能只拷 64 列而必须整宽 256 列重拷，K 流量 +6.7%（12×256 vs 15×192）；且尾块位于 `T.Pipelined` 之外串行执行，每个 tile 增加流水气泡，合计开销超过 384B→512B 突发收益。已恢复 `down_post_mega.py` 原件（tile_k=192）。
- `gpt-oss-20b (E=32)` 宽路由元数据：当前 20b 走 `make_route_fused`（PMU main_kernel blk=64 dur 48.6µs，占 1222µs 的 4%）；`_wide_blocks` 的 `experts%64` 限制只在 `route_metadata_mega`/pre-mega 路径需要，按 120b swigluoai pre-mega 仅 +0.125 点的实测推断收益很小；本次未改宽路由，保留为低优先级项。
- 12 例均值保持 **87.34% MBU / 25.62% MFU / 5937.0 µs**（K-tail 回退，无净变化）。

## 14. 2026-12-22 硬牌1/2 实测（均否决回退）+ gpt-oss 最新 PMU
- **硬牌2：qwen3-prefill down 单核 256×256 + nmajor**（`down_post_order_mega` 增加 nmajor；G=14/ring_rows=4480）：
  - 变体 A `256×256×256 st2 nmajor`：**5044.377 µs / MBU 60.724%**（基线 4456.957µs / 68.727%，−8.0 点）。
  - 变体 B `256×256×128 st4 nmajor`（排除短 K 流水因素）：**5035.901 µs / MBU 60.826%**（−7.9 点）。
  - 原因：`tile_m=256` 使 63 个 257~295 行大专家需要 2 个 m_tile（m_tiles 128→191），总轮次 101→110（+9%），且额外权重读 63×12.58MB=793MB；L0C 约束 `tile_m×tile_n≤65536` 又限制 tile_n=256 时 tile_m≤256，无法覆盖 295 行；`320×192×128 st4`（每专家 1 个 m_tile、n_tiles=22、split-M）仍是单核最优。已恢复原件。
- **硬牌1：ds/kimi down_post_mega 小 Ring + nmajor 融合 post**（G=4、ring_rows=1536≈44MB、tile 128×256×256 st2、nmajor=True、scale 按用例编译；`down_post_mega` 增加 nmajor；`skew_prefill_staged` 提供 gate-only 与 mega-down）：
  - 真实路由超步窗口行数上界实测：ds G=2 1329 / G=4 1522 / G=8 2030，kimi G=2 1336 / G=4 1521 / G=8 2023，因此 `ring_rows=512` 对未重排专家序不安全，取 G=4/ring_rows=1536 为安全最小档。
  - 实测：ds-v3-grouped-prefill **17608.502 µs / MBU 67.336% / MFU 43.322%**（当前 staged down+post 15742.325µs / 75.318%，**−7.98 点**）；kimi-k2-prefill **17161.721 µs / MBU 65.881% / MFU 44.450%**（当前 15225.386µs / 74.259%，**−8.38 点**）；err 4.88e-4。
  - 原因：MegaPass 每超步跨核同步 + Vector 每步扫描 token 命中（G=4 把 32 超步增到 64）+ Ring 写读 + `tile_m=128` 令 m_tiles 274→388；且基线 skew mega down（G=8、tm256、m-major）本身约 5827µs 就与 staged down+post 5767µs 持平，mega 融合 post 无结构优势。已恢复原件（默认仍走 staged gate/down/post）。
- **gpt-oss-120b-prefill 最新 PMU（PipeUtilization + Memory + L2Cache）**：
  - topk 12.4µs；hist 9.8、prefix 4.3、scatter 95.4、torch 小算子（Zero 2.3 / Cat 3.5 / Sub 2.4 / Equal 2.4 / ReduceAll 3.0）≈13.6µs。
  - gate_up staged `main_kernel`（MIX_AIC blk=28）3120.0µs：`mac=0.545, mte2=0.996, mte1=0.189, aiv_vec=0.102`，`aic_rd=61.532 GB/s`（×28=1.72TB/s；读字节 ≈5.34GB，模型 w1 4.247GB + A×n_tiles15 1.416GB=5.66GB）。
  - down mega `megakernel_kernel` 1764.1µs：`mac=0.495, mte2=0.972, mte1=0.181, aiv_vec=0.032`，`aic_rd=57.708 GB/s`（×28=1.62TB/s；读字节 ≈2.84GB，模型 w2 2.124GB + A×n_tiles9 0.85GB=2.97GB）。
  - L2 Victim Rate：gate_up 0.0176、down 0.0270（低，无 thrash）。两核均已 `mte2≈0.97~0.996` 饱和，字节模型与实测读量吻合；L0C 限制 tile_n（gate_up 384、down 320）使 A 重读难以压缩，K-tail 又因额外流量与串行尾块失败；后续若要再压 gpt-oss 需从减少 A 重读或 staged 全链路重排切入。
- 12 例均值保持 **MBU 87.34% / MFU 25.62% / 5937.0 µs**（本轮两实验均回退，仓库与临时树已同步到最佳状态）。

## 15. 2026-12-22 b1 Direct T=1 Cube（硬牌3）落盘
- 新增 `kernels/ascend/moe/single_token_cube.py`：两个纯 Cube/MIX 融合核替代 56-AIV GEMV 对。
  1. `gate_up_t1`（派生自 `_m_grouped_program_gated`）：跳过 pre_permute 与 128 专家 Sizes 扫描，直接按 `Ids[0, r]` 索引权重，把 `top_k * (ffn/tile_o) = 8*6 = 48` 个 tile 按 `tile = rnd*24 + bx` 分给 24 个 block（2 轮），`Hidden[0,:]` 每次流式读入；`tile_m=16, tile_o=128, tile_k=256, stages=3`；SimtVF 尾处理在 fp32 中计算 `silu(gate)*up*topk_weights[0,r]` 再转 bf16（把路由权重折进激活，FusedMoE 容差 `rtol=2e-2/atol=2e-2` 内；实测 b1 max_abs_err 保持 1.52587890625e-05）。
  2. `down_t1`（无原子、无 `torch.zeros`、无尾转换 kernel）：28 个 Cube block 按列静态分区（前 16 块 80 列 + 后 12 块 64 列 = 2048；`col_start=T.min(bx,16)*80+T.max(bx-16,0)*64`、`cols=T.max(64,80-(bx//16)*16)`），把 8 条路由 × k_tiles 展平成单条 `T.Pipelined(top_k*k_tiles)` 循环，`clear_accum=(it==0 and ms==0)` 在 L0C 单累加器内直接累加 8 路激活，最后一次性 L0C→GM 写 output（`l2_cache_ctrl="WBH_FV"`）。`tile_m=16, tile_n=80, tile_k=256, stages=3`。
- 调参迭代实测（b1，本地无锁频 3/15/1 GiB flush）：
  - 初版（down tk128 每路由独立 Pipelined）：56.658µs / 83.292%；展平路由×k 后 56.554µs / 83.444%。
  - down `tk128→256`（512B 突发，k_tiles=3，8 路展平为 24 迭代）：**55.006µs / 85.793%**；PMU：topk 3.72µs、gate_up 35.46µs（mte2 .931，1.52TB/s）、down 18.40µs（mte2 .939，1.46TB/s）。
  - gate_up+down `stages=2`：55.647µs / 84.804%（更慢，否决并恢复 stages=3）。
  - 最终默认路径复测：**54.745µs / MBU 86.202% / MFU 0.365%**（err 1.52587890625e-05 不变）。
- 集成：`fused_routed_expert.py` 单 token 分支对 `top_k==8 & hidden==2048 & ffn2==1536 & experts==128 & bf16` 默认走 Direct Cube，其余形状仍走 56-AIV GEMV（`single_token_moe.py` 保留）。
- 对比：b1 从 56.616µs/83.353% → **54.745µs/86.202%**（+2.85 点，较最初 61.394µs/76.866% 累计 +9.34 点）。12 例算术平均更新为约 **MBU 87.58% / MFU 25.62% / avg 5936.8 µs**。仓库哈希：`single_token_cube.py`=`5fc9876c…`、`fused_routed_expert.py`=`6b108e61…`、`single_token_moe.py`=`796018d8…`（备份 `fused_routed_expert.py.orig` 保留）。

## 16. 2026-12-22 收尾四项（b1 SimdVF、gpt-oss 去小算子、qwen3 full_staged、ds/kimi scatter 提示）
- **① b1 `gate_up_t1` SimtVF→SimdVF**（`single_token_cube.py`）：双 AIV 各 64 lane 直接向量计算 `silu(g)*u*w`（`vexp`+`vdiv exact`+`vmul`+`vcvt`+PK_B32），实测 **54.392µs / MBU 86.762% / MFU 0.367%**（SimtVF 版 54.745/86.202，**+0.56 case 点**；err 1.52587890625e-05 不变）。哈希 `9493f64e…`，备份 `opt_backup_20261222/single_token_cube.py.pre_simd`。
- **② gpt-oss 去掉 torch 小算子**：`gemm/grouped.py` 新增 `_m_grouped_program_swigluoai_tail_ends`（Ends 直接算 sizes/offsets），`grouped_gemm.py` 在 `ragged_rows=True` 时直接走 ends 尾核，跳过 `_ensure_ranges()`（Zero/Cat/Sub ≈8.2µs）与 `.all().item()`（Equal/ReduceAll ≈5.4µs）。实测：
  - gpt-oss-120b-prefill：**4984.991µs / MBU 80.512% / MFU 43.255%**（原 5009.734/80.114，**+0.40 点**，−24.7µs）
  - gpt-oss-20b-prefill：**1209.077µs / MBU 82.966% / MFU 44.585%**（原 1222.438/82.060，**+0.91 点**，−13.4µs）
  - err 分别保持 0.0029296875 / 0.001953125 不变。哈希：`grouped_gemm.py`=`7ab0bebc…`、`gemm/grouped.py`=`a0524f2f…`；备份 `*.pre_swigluoai_ends`。
- **gpt-oss down mega 快筛 `160×288×192 st3`**（L1 516KiB，n_tiles=10）：gpt120 4997.113µs/80.316%、gpt20 1217.703µs/82.379%，均比 `160×320×192 st2` 慢；stages=3 抵消不了多出来的 tile/A 重读（`128×320 st3` 还会让 >128 行专家拆分 2 个 m_tile，同类负收益），已恢复原配置（`down_post_mega.py`=`2bc6c226…`）。
- **③ qwen3-235b-prefill full_staged 探针**：pre 320.9 + gated 128×256×128 st3 2834.6 + down 128×256×256 st2 1702.0 + post 274.0，sequence 端到端 **5058.3µs**，比 `qwen3_order_mega` 4456.957µs 慢 601µs（MBU 68.73→60.6%），彻底确认 qwen3-prefill 单核 ordered mega 最优。
- **④ ds/kimi `pre_permute` scatter 写回加 `NOTALLOC_CI`**：ds 15754.359µs/75.260%（原 15742.325/75.318），kimi 15215.027µs/74.310%（原 15225.386/74.259），±0.07% 属噪声/中性；已回退默认 hint（`pre_permute.py` 保持原版）。pre_permute 的 scatter 400.9µs 已接近 HBM 写带宽，未再深挖。
- **最终 12 例算术平均**：**MBU ≈ 87.73% / MFU ≈ 25.68% / avg ≈ 5933.6 µs**（逐例：97.106/97.125/68.727/98.234/75.318/97.666/74.259/86.762/97.457/96.676/80.512/82.966）。距 90% 差约 2.27 个平均点。仓库当前有效改动均已同步，未提交 git；正式锁定频复测/官方 Verify 仍受容器 npu_guard 与设备占用阻塞。
