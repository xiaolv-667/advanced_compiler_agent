# GLA 递归前向优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-03
> 当前状态：12-03 默认切到原生 SIMD（`simd`），8 个 manifest case 冷测合计 −31.3%；fp32 与非 128×128 形状回退原 SimtVF 路径。`perf_opt`/`baseline` 仍可回滚。
> 生产 kernel：`TileOPs/src/tileops/kernels/ascend/linear_attention/gla_decode.py`（md5 `cf0bfd73`，2026-12-03 核对）；SIMD body：`gla_decode_simd.py`（md5 `8002713b`）。

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### GLA 递归前向算子优化思路

**背景**：Ascend 950PR（56 个 Vector 核）上的 GLA 门控线性注意力 decode 递归前向算子。
每个 batch×head 是一个独立任务，任务内部沿 K 维串行递推，总时延约等于调度波数乘以单块时延。
优化前算力利用率约 0.13%，访存带宽利用率约 28.8%；瓶颈是单个块内部的向量计算依赖链。

**优化思路**

1. **先用"删段探针"量出单块内各段的占比。** 把输出归约整段删掉，单块时延降 33% 到 39%；
   删掉精度收窄段降 12% 到 14%。由此确定主攻输出归约。
2. **把归约的单条累加链拆成多条独立链，并让新状态直接按输入精度存储。** 拆成 4 条链降 19% 到 22%；
   拆成 8 条链并去掉 fp32 中间缓冲和收窄段后再降 29%。8 个 case 合计下降 40% 到 45%。
3. **任务数少时把 value 列切开填满核。** 任务数乘以列数不超过 56 时按列切分，b1-h8 从 8 个任务
   变成 32 个，时延降 40%；其他 case 不受影响。
4. **逐元素状态更新段加宽通道数。** 两处 128 通道的逐元素段改为 256 通道，8 个 case 中 7 个下降
   15% 到 28%，1 个持平，结果逐位相同。

**结果**（取 15 次中位数，只计 kernel 执行时间）

| 测试 case | 优化前（µs） | 优化后（µs） | 变化 |
|---|---:|---:|---:|
| serving-b1-h8 | 14.360 | 4.74 | −67.0% |
| serving-b1-h16 | 14.636 | 4.79 | −67.3% |
| serving-b1-h32 | 15.469 | 7.25 | −53.1% |
| serving-b1-h48 | 16.244 | 7.88 | −51.5% |
| serving-b1-h64 | 28.556 | 12.32 | −56.9% |
| serving-b8-h32 | 69.517 | 31.93 | −54.1% |
| serving-b8-h48 | 97.410 | 44.87 | −53.9% |
| serving-b8-h64 | 133.108 | 58.58 | −56.0% |

优化前取自 11-23 对优化前版本的测量（当时未做缓存清空），优化后取自 12-01 的冷测（每次测量前
清空缓存，15 次中位数）。两列是不同日期的独立测量，累计值由两列折算。算力利用率加权值从
0.131% 提高到 0.166%，访存带宽利用率加权值从 28.8% 提高到 36.5%（两组数来自不同的测量）。

**经验**

- 一轮删段探针定位了最大的一段时间，比逐个试参数快：第一轮 9 个候选里 7 个无效。
- "减少遍数"不是充分条件。把收窄段塞进更新段、或者改写循环形态，都比多一个遍数更慢。
- 同一个调度方法在不同芯片上收益不同。按任务数分核在 910B 上有 6% 到 15%，在 950PR 上只有
  3.5% 到 7%，没有达到落地门槛。
- 对 4 到 12 微秒的小 kernel，事件计时的快速筛选不可信，一次"快 9%"的结果被冷测的"慢 38%"推翻。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `GLARecurrentFwdOp`（kernel_id `gla_recurrent_fwd_decode`） |
| kernel | `TileOPs/src/tileops/kernels/ascend/linear_attention/gla_decode.py`（默认 `_IMPL=perf_opt` 走 `_decode`；`_decode_baseline` 为 rollback 路径，`_BLOCKS` 只被它读取） |
| 结构 | 单 kernel，全 Vector；flat grid `T.Kernel(works)`，`works = batch × heads × nv`，`nv` 由 `_v_split` 按 `works × nv ≤ 56` 选 4 / 2 / 1 |
| 瓶颈类型 | 向量计算时延：`aiv_vec_ratio` ≈ 0.86，冲突与等待全为 0；单块时延约 13.3–14.0 µs，总时延 ≈ `ceil(B×H/56) × 单块时延` |
| 数值验收 | A/B 全程 `all_bit_exact=True`；Stage 4 精度按 manifest 容差 fp32 3e-06 / fp16 7e-04 / bf16 3e-03 |
| workload | 8 个 manifest case：serving-b1-h8/h16/h32/h48/h64、serving-b8-h32/h48/h64 |
| 测量口径 | 冷测：512 MB L2 驱逐 + 5 warm-up + 15 次中位数，kernel-only；分母 `PEAK_CUBE=378.47 TFLOP/s`、`HBM=1.4 TB/s`；落地门槛单次 ≥10% 且区间不重叠（第三轮起放宽到 ≥5%，GLA 无因此落地的项） |

### 2.2 基线（2026-11-25）

- MFU 峰值 0.159%（serving-b8-h64）、加权 0.131%；MBU 峰值 35.0%（serving-b8-h64）、加权 28.8%；AI 1.23。
- 基线表注明 GLA 行"含未冻结的优化改动（O-1/O-2）"，不是纯净的优化前基线。
- 纯净的优化前时延来自 11-23 Stage 3 kernel 的采集（`msopprof`，卡 2，5 warm-up + 15 launch，未做 L2 驱逐）：
  14.360 / 14.636 / 15.469 / 16.244 / 28.556 / 69.517 / 97.410 / 133.108 µs，8 条合计 389.300 µs。
- 来源：`reports/基线数据表-11算子-20261125.md`、`tasks/gla-recurrent-fwd/perf_opt/opt_log.md` §2

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-23 | 删段探针 `probe_nor2` / `probe_nor3` | 故意删掉 o 归约 / 收窄 pass，只测时延 | b1h8 14.360→9.659 / 12.636 µs；b8h64 133.108→81.119 / 114.054 µs；o 归约约 4.70 µs/块（33%～39%），收窄约 1.72 µs（12%～14%） | 定主攻方向为 o 归约 | gla-recurrent-fwd opt_log §4.1 |
| 11-23 | r1-ilp2 / r1-ilp4 | 归约链拆 2 / 4 个独立累加器 | ilp2 −11.4% / −14.6%；ilp4 −19.2% / −22.2%（b1h8 / b8h64） | 采用 ilp4 | opt_log §4.2 |
| 11-23 | r1-fusenarrow / r1-qpre | 更新 pass 内双 store；q 预展宽 | +42.4% / +31.1%；+26.4% / +27.9%（相对 current best 的列） | 否决 | opt_log §4.2 |
| 11-23 | r1-threads64 / threads256 / fastmath | readout 线程数 64 / 256；fast math | threads64 +115.8% / +126.4%；threads256 +26.4% / +28.2%；fastmath +25.2% / +29.0% | 否决；readout 128 线程已饱和 | opt_log §4.2 |
| 11-23 | r2-ilp8 / r2-typed | baseline 结构加 8 路 ILP；ilp4 + 新状态按输入 dtype | ilp8 −7.2% / −5.9%；typed −22.3% / −29.1% | 采用 typed | opt_log §4.2 |
| 11-23 | r3-typed8 / r3-vhoist | typed + 8 路累加；v 展宽移出 dk 循环 | typed8 相对 typed −5.8% / −5.0%（交错 A/B，p=0.25）；vhoist +39.5% / +62.2% | 采用 typed8；vhoist 否决 | opt_log §4.3、§4.2 |
| 11-23 | 最终对账（r3-typed8-merged） | O-1 + O-2 合入同一 `@T.prim_func` | 8/8 case −40.2%～−45.0%；合计 389.300→220.099 µs（−43.5%） | **落地**（Stage 4 DONE） | opt_log §5 |
| 11-26 | 复核 −43.5% | A 臂为 pre-O1/O2 版本 | b1-h8 29.7→8.2（−72.3%）、b1-h64 48.9→17.0（−65.3%）、b8-h64 271.0→70.9（−73.8%） | 确认（kept） | 优化结果-11算子 §二 |
| 11-26 | value 列切分（b1-h8 nv=8） | 按列切分填核 | 数值逐位；b1-h8 −2.7%，区间重叠；其余 nv=1 不变 | no_gain | 优化第三轮-11算子 §1 |
| 11-27 | nvfill（`_v_split`，nv 4/2/1） | `works × nv ≤ 56` | b1-h8 8.268→4.948（−40.15%）；b1-h64 −0.39%、b8-h64 +0.22%（nv=1 路径）；4/4 逐位 | **落地** `9705979f` | GLA-nvfill-20261127 |
| 11-27 | 56-block persistent loop（R4-4） | — | b8-h48 −7.0%；其余重叠或 <10% | no_gain | 第四轮-11算子、第四轮-收口 |
| 11-30 | C1 `_BLOCKS` 64→56 | 改默认路径线程块数 | 未执行 | 无效：默认 `_decode` 不读 `_BLOCKS` | gla-blocks56 opt_log C1 |
| 11-30 | C2 分核 dispatch（`_plan_blocks`，ncore=56） | 移植 910B 规则：≤56 flat；64 用 32 核×2；其余 56 核 | 8/8 逐位；b8-h48 −7.0%、b1-h64 −5.0%、b8-h32 −4.2%、b8-h64 −3.5%；小 shape +0.4%～+2.6% | 低于 10%，held；用户决定不放宽门槛 | opt_log C2、决策 |
| 11-30 | C3 rollback 路径 `_BLOCKS` 64→56 | 消除 rollback 路径尾波 | `-k decode` 20 passed 与 baseline 一致；全量 24 failed 为既有 | 结构性保留 `923798d8` | opt_log C3、收口-11算子 |
| 12-01 | state pass `_STATE_LANES` 128→256（r1_slanes） | 两处 (dim_k×dim_v) 逐元素 pass，迭代 128→64；readout 不动 | 7/8 不重叠：h16 −16.8%、h32 −26.0%、h48 −27.2%、h64 −27.8%、b8-h32 −20.1%、b8-h48 −18.9%、b8-h64 −15.1%；h8 −3.1% 重叠；`all_bit_exact=True` | **落地** `38fb8b5e`（当前生产） | opt_log 12-01、收口-第二轮 |
| 12-01 | R5 跨 head 流水（自动多缓冲） | `TL_ENABLE_AUTO_SCHEDULE` + `annotate_buffer_versions(2)` | 编译器告警拒绝为 state_ub / ns_out / o_raw 多缓冲；生成码 `& 1` 0 处 | **否决**（自动路径）；手写未做 | opt_log R5 |
| 12-02 | R6 state threads 256→512（r4_t512） | — | event 快筛：b1-h8 +13.4%、b1-h64 +118.8%、b8-h64 +136.9% | KILL | opt_log R6 |
| 12-02 | state threads 384（r5_t384） | — | 冷测 b1-h64 +38.4%；快筛曾报 −9.2% | 否决 | 收口-第三轮、复盘-第三轮（opt_log 无记录） |
| 12-02 | 尺寸特化（r6_sizespec：`works ≤ 64` 用 384） | — | 无记录 | 未记录 | 仅候选文件 |
| 12-02 | E3 启动开销审计 | event 计时 vs 冷 kernel | event 88.9 µs vs kernel 4.9 µs（b1-h8）；event 81–89 µs vs 12.6–13.3 µs（b1-h64） | 系统级未做 | 第四轮-方向化扫描 |
| 12-03 | R2 阶段 A：连续分段 + 批量预载 + 批量 decay | 连续区间、prologue 批量 q/k/gk/v、一次 V_S | 与生产 SIMD 逐位一致；但 b1-h64 +9.8%、b8-h32/h48/h64 +1.5%/+1.9%/+1.8% | **否决**；跨步映射的块间连续性更好，连续分段伤 HBM 行局部性 | GLA-SIMD-R2-优化结论-20261203 |
| 12-03 | R2 收尾：4 槽 state ring | 预取距离 3，事件 id 槽号共享 | 逐位一致；b1-h64 −0.1%、b8-h32 +0.7%、b8-h48 −0.7%、b8-h64 −0.5%，均区间重叠 | **否决**；MTE2 空闲不是预取深度不足 | GLA-SIMD-R2-优化结论-20261203 |
| 12-03 | R2 阶段 B：2×/4× 行间交错 | 8 行展开体分组加载/计算/写回 | R=2 b8 −0.1%～−0.6%（重叠）、b1-h64 −0.9%（重叠）；R=4 b1-h64 +2.1% | **否决**；冷态 MTE2 0.79，向量不是临界 pipe | GLA-SIMD-R2-优化结论-20261203 |
| 12-03 | 原生 SIMD（`simd`，默认） | `T.SimdVF`+`T.simd.*`，state 行 256 B 向量化；update+readout 同行融合；B*H>56 用 56 块三槽 ring + 精确事件 | 8/8 冷测 175.517→120.571 µs（−31.3%），区间均不重叠；b8 MBU 37–41%→57–60%；bf16 max abs o 1.22e-4 / ns 9.77e-4，fp16 1.53e-5 / 1.22e-4，均在容差内；`test_gla.py -k gla_decode` 24 passed；`verify_manifest.py` 8/8 max 6.1e-5 | **落地** `cf0bfd73` | GLA-原生SIMD与跨Head流水-20261203 |

补充说明：

- **11-23 的"vs current best"列**：opt_log §4.2 表中 r1 一组候选的百分比相对的是当轮 current best，
  r1-fusenarrow 在逐条判定里又写成 +15.0% / +2.0%，两处数字不同，本表照抄表格列。
- **910B 经验的来源**：`reports/910B-GLADecode经验-20261128.md` 给出 k_tile 16→32（−24.6%～−35.2%）、
  persistent 分核（超发 shape −6.1%～−14.8%）、`T.Pipelined(2)` 零收益、fp32 直拷路径套 persistent 会静默算错。

### 2.4 已落地改动汇总

| 改动 | 落地时间 | 数值 | 冷 A/B |
|---|---|---|---|
| O-1 读归约 8 累加器 + O-2 新状态按输入 dtype 承载 | 11-23 | Stage 4 精度通过（bf16 o `max\|d\|` 5.0e-05～8.1e-05）；A/B 逐位 | 8/8 −40.2%～−45.0%；11-26 复核 3 case −65.3%～−73.8%（A 臂口径不同，见 2.8） |
| value 列切分填核（nvfill） | 11-27 | 4/4 逐位；`test_gla_recurrent.py` 8 passed | b1-h8 −40.15%；其余 nv=1 不变 |
| rollback 路径 `_BLOCKS` 64→56 | 11-30 | decode 20/20 | 无默认路径影响 |
| state pass `_STATE_LANES` 128→256 | 12-01 | `all_bit_exact=True`；`test_gla.py` 失败集合与 baseline 相同 | 7/8 −15.1%～−27.8%；h8 −3.1% 中性 |
| 原生 SIMD（`T.SimdVF`，默认） | 12-03 | bf16 max abs 1.22e-4/9.77e-4；fp16 1.53e-5/1.22e-4（容差内）；`test_gla.py -k gla_decode` 24 passed；`verify_manifest.py` 8/8 max 6.1e-5 | 8/8 −30.7%～−40.6%；合计 −31.3%；区间均不重叠 |

Stage 3 版本到 12-01 版本的累计（11-23 与 12-01 两次独立测量折算）：8 个 case −51.5%～−67.3%。
MFU 加权 0.134→0.166%、MBU 加权 29.5→36.5%（`收口-第二轮`，取自 `ab_slanes` 的 A1/B1 两臂）。

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| readout 线程数 64 / 256 | 否决 | 64 回退 74%～76%；256 与 baseline 持平 | — |
| fast math、q 预展宽 | 否决 | 无收益 | — |
| 更新 pass 内双 store 融合收窄（fusenarrow）、v 展宽外提（vhoist） | 否决 | 回退 | — |
| value 列切分 nv=8（11-26） | 否决 | −2.7%，区间重叠 | — |
| 56-block persistent loop | 否决 | b8-h48 −7.0%，其余 <10% | 门槛放宽到 5% 以下 |
| 分核 dispatch `_plan_blocks` | held | −3.5%～−7.0%，低于 10%；用户明确不放宽门槛 | 门槛放宽；或作为"低风险、无回退"改进 |
| 默认路径 `_BLOCKS` 64→56 | 无效 | `_decode` 不读取该常量 | — |
| 跨 head 流水（自动多缓冲） | blocked | buffer 在同一迭代内先写后读，外层循环有动态上界和守卫，编译器拒绝物化 | 手写 prologue-load + 窄 event + store 延后；需要"循环复用下的手工同步"模板 |
| state threads 512 | 否决 | +13.4%～+136.9% | — |
| state threads 384 | 否决 | 冷测 b1-h64 +38.4% | — |
| 2 头交错、DV 切分、`T.Pipelined(2)` | 未做 | 910B 经验：`T.Pipelined(2)` 零收益、2 头交错估 <5% | — |
| R2 连续分段 + 批量预载 | 否决 | b1-h64 +9.8%，b8 +1.5%～+1.9% | — |
| R2 2×/4× 行间交错 | 否决 | R=2 区间重叠，R=4 b1-h64 +2.1%；冷态 MTE2 0.79，向量非瓶颈 | — |
| R2 4 槽 ring | 否决 | −0.7%～+0.7%，区间重叠；预取深度不是瓶颈 | — |

### 2.6 未尝试的方向

- 微 kernel 的启动开销：kernel 4.9 µs 对 event 88.9 µs，`reports/第四轮-方向化扫描-S1-S4-20261202.md`
  建议先量 launch 与分配的占比，再决定是否做 graph 或 persistent。
- 手写跨 head 流水（opt_log R5 给出三步写法，估 1–2 天，风险是手工事件编排未认证）。
- readout 段加宽：`reports/复盘-第三轮-20261202.md` 指出 readout 仍是 128 线程，但 extent 只有 128，收益可能为 0。
- 910B 的 k_tile 放宽（`910B-11算子映射` 标为 R、优先探针）；`tasks/gla-blocks56-opt/DESIGN.md` 写明
  950 的 kernel 没有 k_tile 循环（见 2.8）。
- 迁移到 910B 的重标定：AIV 40 核，`_v_split` 的 56 与 `_plan_blocks` 的 ncore 需改为 40；
  persistent 必须全 dtype 验证。

### 2.7 踩坑记录

1. **改之前先确认常量被谁读取。** `_BLOCKS` 只被 `_decode_baseline` 使用，默认 `_decode` 不读，
   910B 经验复盘时发现，候选未执行。
2. **BAK 必须等于当前生产。** `reports/复盘-第二轮-20261201.md` 记录 GLA 的 A/B 脚本 BAK 与生产不一致，
   先同步再跑。第三轮又发现旧 BAK。
3. **平台 A/B 工具跑不起来时，用同一协议的本地裁决器替代。** `.agents/tools/ab_test.py` 因
   torch 版本锁不一致拒绝运行，Stage 4 用 `perf_opt/ab_interleave.py` 实现交错 A/B 和符号检验，
   并把偏差写进 opt_log。
4. **同一候选跨会话的波动有 1–2 µs。** b1h8 中位数落在 7.9–9.5 µs，b8h64 落在 69.5–73.6 µs，
   对账要用同会话交替采集。
5. **小 kernel 的事件计时快筛不可信。** 384 线程快筛 −9.2%，冷测 +38.4%。
6. **融合两个 pass 不一定更快。** fusenarrow 和 vhoist 都是"少一个 pass"却更慢，必须实测。
7. **两个 boundary 用例在 baseline 上就失败。** `gate_overflow` 与 `scale_huge` 都在 manifest 之外，
   `scale_huge` 在 typed 结构下超差元素数从 4/128 增到 46/128。manifest 固定 scale=0.0884，不受影响；
   若将来需要大 scale，应保留 fp32 tile 的结构。
8. **persistent 调度必须全 dtype 验证。** 910B 上 fp32 直拷路径套 persistent 会静默算错。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | 基线表的 GLA 行不是纯净优化前基线 | `reports/基线数据表-11算子-20261125.md` 注明 GLA 行含 O-1/O-2 改动。基线 MFU 0.131% 对应的是已优化版本。 |
| 2 | 优化前时延有三组数 | 11-23 Stage 3 采集为 14.360 / 28.556 / 133.108 µs（b1-h8 / b1-h64 / b8-h64）；`reports/优化结果-11算子-20261126.md` 的 A 臂为 29.7 / 48.9 / 271.0 µs；`reports/优化方案-11算子-20261125.md` 要求"在健康卡上重测以区分真假象"。对应的降幅分别是 −43.5%～−45.0% 与 −65.3%～−73.8%。 |
| 3 | GLA 的优化后 MFU/MBU 不在指定文件里 | `reports/MFU-MBU-优化后-cold-20261130.md` 没有 GLA 行。可用的只有 `reports/收口-第二轮-20261201.md` 的 0.134→0.166%（MFU 加权）、29.5→36.5%（MBU 加权）、峰值 0.161→0.190% / 35.3→41.8%，取自 `ab_slanes` 两臂；其"前"值 0.134% 与基线表的 0.131% 不同。 |
| 4 | 512 线程的测量口径 | opt_log R6 写"event 快筛 +13.4% / +118.8% / +136.9%"；`收口-第三轮` 写"512 冷测回退 +13～137%"；`复盘-第三轮` 写"512 +137%"。是快筛还是冷测待确认。 |
| 5 | 384 线程与尺寸特化在任务日志中无记录 | `tasks/gla-blocks56-opt/perf_opt/` 下有 `GLARecurrentFwdOp_r5_t384.py`（12-02 17:56）和 `r6_sizespec.py`（12-02 17:57），opt_log 最后更新于 16:48，没有这两项的条目。384 的结果只出现在 `收口-第三轮` 与 `复盘-第三轮`；尺寸特化没有任何结果记录。 |
| 6 | E3 的比例算不通 | `第四轮-方向化扫描` 写"event 88.9 µs vs 冷 kernel 4.9 µs → 约 80% 是 launch/分配"，按这两个数 kernel 只占约 5.5%。比例的含义待确认。 |
| 7 | "线程数扫描"在两份来源里指的不是同一个 pass | `优化方案-11算子` 的 L-3 是扫 `_LANES` 64/128/256；Stage 4 日志里的 threads64/256 测的是 readout（无收益），12-01 落地的 256 是 state pass（有收益）。 |
| 8 | k_tile 放宽是否适用 | `910B-11算子映射` 把 k_tile 16→32 标为"未测，优先探针"；`tasks/gla-blocks56-opt/DESIGN.md` 写"我们的 950 kernel 没有 k_tile 循环"。 |
| 9 | BAK 注释的版本关系 | `复盘-第二轮` 写"GLA 的 A/B 脚本 BAK 是旧版（`9705979f` ≠ 生产 `923798d8`）"。按 opt_log，`9705979f` 是 11-27 nvfill 落地版，`923798d8` 是 11-30 C3 之后的版本，差的是 rollback 路径的 `_BLOCKS`。 |
| 10 | 分核 dispatch 的状态在报告间不一致 | `复盘-第二轮` 待办与 `910B-11算子映射` 记为 held / R（门槛下不落地）；`收口-11算子-20261130` 记为 no_gain。opt_log 的决策是 no_gain、不落地，与两者一致，但"held"暗示可放宽门槛后落地。 |
| 11 | 探针日志只有一次失败记录 | `tasks/gla-blocks56-opt/perf_opt/gla_lane_probe.log` 只有 12-01 08:52 的一次 `AttributeError` 失败，没有成功运行的输出；state pass 的单阶段探针数字未记录。 |
| 12 | 第三轮的落地门槛 | `收口-第三轮-20261202.md` 写明本轮门槛由 10% 放宽到 5%。GLA 在第三轮没有落地项，但 384 线程的"+38.4%"若按 5% 门槛也是回退，结论不变。 |

### 2.9 关联文件

- 任务日志：`tasks/gla-recurrent-fwd/perf_opt/opt_log.md`（Stage 4，11-23）、
  `tasks/gla-blocks56-opt/perf_opt/opt_log.md`（11-30 起）
- 候选源码：`tasks/gla-recurrent-fwd/perf_opt/GLARecurrentFwdOp_r1_*.py`、`r2_*.py`、`r3_*.py`、
  `GLARecurrentFwdOp.py`（r3-typed8-merged）；`tasks/gla-blocks56-opt/perf_opt/GLARecurrentFwdOp_r1_slanes.py`、
  `r1_blocks56.py`、`r2_dispatch.py`、`r3_pipe.py`、`r4_t512.py`、`r5_t384.py`、`r6_sizespec.py`
- 设计说明：`tasks/gla-blocks56-opt/DESIGN.md`
- 性能记录：`tasks/gla-recurrent-fwd/perf_opt/perf_records.jsonl`（Stage 4）
- 冷 A/B 数据：`tasks/gla-blocks56-opt/perf_opt/ab_slanes/`、`screen_dispatch/`；
  `tasks/gla-recurrent-fwd/perf_opt/ab.tar.zst`
- MFU/MBU 数据：`tasks/perf-baseline/optimized_mfu_mbu_20261201/GLARecurrentFwdOp/`
- 报告：`reports/GLA-SIMD-R2-优化结论-20261203.md`、`reports/GLA-SIMD-R2-静态诊断-20261203.md`、`reports/GLA-原生SIMD与跨Head流水-20261203.md`、`reports/GLA-静态诊断-20261203.md`、`reports/910B-GLADecode经验-20261128.md`、`reports/GLA-nvfill-20261127.md`、
  `reports/基线数据表-11算子-20261125.md`、`reports/优化方案-11算子-20261125.md`、
  `reports/优化结果-11算子-20261126.md`、`reports/优化第三轮-11算子-20261126.md`、
  `reports/第四轮-11算子-20261127.md`、`reports/收口-11算子-20261130.md`、
  `reports/复盘-第二轮-20261201.md`、`reports/收口-第二轮-20261201.md`、
  `reports/收口-第三轮-20261202.md`、`reports/复盘-第三轮-20261202.md`、
  `reports/第四轮-方向化扫描-S1-S4-20261202.md`、`reports/910B-11算子映射-20261202.md`、
  `reports/910B利用审计-20261202.md`

### 2.10 维护约定

每完成一轮优化，更新三处：2.3 的历程表、2.4 的落地汇总、第一部分的对外版。
`perf_records.jsonl` 和本文件要同步更新。落地后用 `md5sum` 核对生产文件，并把当前版本的绝对时延写进 opt_log。
