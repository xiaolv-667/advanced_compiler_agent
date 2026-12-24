# SSD State Passing（Mamba-2 chunk 间状态扫描）优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-03
> 当前状态：12-03 第九轮对 flat 做了 2-item 静态双缓冲的单发验证，A/B 为 78.08→79.98 µs（+2.4%，区间重叠；最好 B 臂 76.29 也只 −2.3%），未达 ≥3% / ≤75.2 µs 门槛，已回退。生产保持第八轮（flat 77.6–78.1 µs / MBU 65.7%，2p7b 14.8–15.0 µs / MBU 76.2%，加权 MBU 62.11%），正式结项，不再开启第十轮。
> 生产 kernel：`TileOPs/src/tileops/kernels/ascend/mamba/scans.py`（md5 `cac77f7f`，2026-12-03 核对）

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### SSD State Passing 算子优化思路

**背景**：Ascend 950PR（28 个 Cube 核、56 个 Vector 核）上 Mamba-2 的 chunk 间状态传递前向算子，
沿 chunk 维度做顺序扫描，每个状态元素一次乘加：

```text
s_c = exp(dA_c) * s_{c-1} + states_c
prev_states_c = s_{c-1}，final_states = s_{NC-1}
```

优化前 6 个 case 加权访存带宽利用率约 11.3%，加权算力利用率约 0.011%；所有 case 的工作集都不超过 L2。

**第一轮：分段扫描（11-26）**

1. **把逐 chunk 的搬运改成分段搬运。** 原来每个 chunk 单独设置一次片上缓冲区搬运，设置次数与 chunk 数相同。
   改成一次处理 16 个 chunk 的一段，搬运设置次数下降一个数量级；段长取 chunk 数的约数，避免尾段。
   三个测量 case 438.4→111.4、100.6→36.7、7.3→3.3 µs（−54%～−75%），逐位一致。
2. **线程块数按整波设置。** 块数不超过 56 个向量核，所有核同时开工，没有第二波。
3. **段长加倍没有收益。** 16→32 只在一个 case 快 6.2%，另外两个在 ±1% 内，不采用。

**第二轮：线程局部 carry + 每线程两列（12-03）**

1. **carry 驻留线程局部寄存器。** 原实现每个 chunk 的 `yslab` 写与 `carry` 读之间都有一次全块同步，
   16 次/段，`carry` 还要经 UB 往返。改为线程局部后，段内屏障从 16 次降到 0，carry 往返消失。
2. **每线程处理两列。** 大 case 用 tile 512，两条独立 FMA 链交错，填满向量流水；小 case 退回 tile 256，
   避免网格只剩 16 个块。tile 必须是 256 的倍数，且行宽保持 512 B 对齐，否则 DMA 会退化。
3. 全 6 case 加权 MBU 40.1%→57.5%，总时间 161.1→112.6 µs。

**第三轮：2p7b 的 8 段静态双缓冲（12-03）**

单 item、多段的 2p7b 路径（40 个 item = 40 个块，8 段）分配两套 x/y 缓冲，把 8 段在编译期展开，
下一段的输入搬运排在当前段递推之前。2p7b 19.89→16.11 µs（−19.2%），MBU 56.9→70.5%，
流水重叠度（四项之和）从 1.13 升到 1.56。

**第四轮：满宽 SIMD（12-03）**

1. **flat 单段路径改满宽 `T.SimdVF`。** 8 个 64-lane fp32 状态寄存器常驻，Init/Final 融入同一入口/出口，
   删掉每 item 的 carry 清零、同步与收尾向量指令。
2. **块内连续归属 + dA 复用。** blocks=56（1 波），每块连续处理 18–19 个 item；只有跨 head 时才搬 dA
   并做 exp，同一 head 的 15–16 个 item 复用同一组衰减。原先是跨列交织，同一块相邻 item 相隔 3.5 个 head，
   无法复用。
3. **2p7b 在双缓冲骨架上换 SIMD 递推。** fp16 用 `vlds_unpack + vcvt`，8 个 fp32 寄存器从 carry 载入后
   处理 16 个 chunk 再写回。
4. flat 81.05→77.6–78.1 µs（MBU 62.9→65.7%），2p7b 16.11→14.8–15.0 µs（MBU 70.5→76.2%）。

**负结果（12-03，均未落地）**

- **tile 384 / 368 / 160**：fp16 行字节不是 512 B 对齐，DMA 退化到约 4.8 ms；tile 必须是 256 的倍数。
- **tile 1024 / 1536**：每线程两列是甜点，更大 tile 的波次量化、UB 与寄存器压力变差。
- **threads 128 / 64、blocks 112**：均不优于 threads 256 + blocks 56。
- **`T.Pipelined` / 手动 ping-pong**：lowering 只轮换 buffer 地址，没有把下一段的搬运真正提前，无重叠收益。
- **第九轮 flat 2-item 双缓冲**：78.08→79.98 µs（+2.4%，区间重叠；最好一臂也只快 2.3%），回退并按红线结项。

**结果**（每次 launch 前 512 MB 清零驱逐 L2，kernel-only，3 warm-up + 10 launch，A/B 交错取中位数）

| 测试 case | 11-25 基线（µs） | 12-03 最终（µs） | 变化 | 带宽利用率（前→后） |
|---|---:|---:|---:|---|
| mamba2-1p3b-flat-float32 | 438.4 | 77.6–78.1 | −82.2%～−82.3% | 11.6%→65.7% |
| mamba2-2p7b-float16 | 100.6 | 14.8–15.0 | −85.1%～−85.3% | 11.3%→76.2% |
| mamba2-1p3b-float16 | 7.3 | 2.80–2.87 | −60.7%～−61.6% | 8.1%→20.5% |

另外 3 个小 case 在 11-25 没有逐 case 对比，只有 12-03 第六轮 A/B（3.34–3.52→2.90–3.02 µs）。
全 6 case 加权：总时间 573.0→104.14 µs（−81.8%），加权 MBU 11.29%→62.11%（约 5.50×），
加权 MFU_raw 0.0106%→0.0586%；每个 case 的逐位/容差验收都通过。

**经验**

- 顺序扫描里，每个 chunk 的固定搬运和同步开销可能比递推本身更贵；先加大搬运粒度，再把状态留在寄存器。
- 搬运营收和整算子收益不是一回事：更宽的 DMA 探针更好，多一趟计算循环可能把收益全部抵消。
- 双缓冲要按"段"做静态展开，不能依赖自动流水；动态 ping-pong 在 lowering 里拿不到正确的 flag 环。
- 剩余差距是 MTE 绝对时长，不是串行等待：最终两 case 的四项之和为 1.52 / 1.81，bank conflict 为 0。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `SSDStatePassingFwdOp` |
| kernel | `TileOPs/src/tileops/kernels/ascend/mamba/scans.py`（`_passing`，md5 `cac77f7f`，2026-12-03 与本地文件核对一致） |
| 结构 | 单 kernel。flat（1p3b-fp32）：blocks=56、每块连续 18–19 个 item、单 slab `T.SimdVF`（8 个 64-lane fp32 state 寄存器），同 head 复用 `decay_exp[16]`；2p7b：blocks=40、8 slab 编译期展开的静态双缓冲 + `T.SimdVF`（fp16 `vlds_unpack + vcvt`）；1p3b 小 case：blocks=32、tile 256、原 serial builder。tile = `512 if batch*ceil(heads*width/512) >= 28 else 256` |
| 瓶颈类型 | 12-03 第八轮：flat mte2 .884 / mte3 .572 / sum 1.52；2p7b mte2 .873 / mte3 .678 / sum 1.81；bank/resource conflict 0。SIMD load/store 与计算已高度重叠，剩余差距是 MTE 绝对时长。注意 `T.SimdVF` 的 `vlds_norm/vsts_norm` 在该 profiler 版本计入 MTE2/MTE3，vec 比例不能再与 SimtVF 直接比较 |
| 数值验收 | A/B 数值门禁为逐位一致，容差未放宽；12-03 每轮 `verify_cases.py` 6/6、`pytest -k ssd_state_passing` 8 passed。Stage 4 harness 按 manifest 容差 fp32 `1e-5`、fp16 `1e-3`、bf16 `1.6e-2`，最大差 5.96e-07 |
| workload | 6 个 manifest case：flat-fp32 8,388,608 元素；2p7b-fp16 2,621,440；4 个小 case 各 131,072 |
| 测量口径 | 冷测：每次 launch 前 512 MB 零化驱逐 L2，kernel-only Task Duration；11-26 为 A1/B1/A2/B2 交错取 10 次中位数；12-03 为 3 warm-up + 10 launch，A1/B1/A2/B2 交错取中位数；分母 `PEAK_CUBE=378.47 TFLOP/s`、`HBM=1.4 TB/s` |

### 2.2 基线（2026-11-25）

- MFU 峰值 0.014%（mamba2-2p7b）、加权 0.011%；MBU 峰值 11.5%（mamba2-1p3b-flat）、加权 11.3%；AI 0.26；判读"纯搬运 / launch 开销"。
- 6 个 case 的 ΣT 为 573.00 µs（MFU_raw 0.0106%、MBU 11.29%），这是后面所有"相对原始基线"的起点。
- 全部 case 的工作集不超过 L2（128 MiB）；冷测下 MBU 对全部 case 成立。
- 来源：`reports/基线数据表-11算子-20261125.md`、`reports/测量口径-MFU-MBU-20261125.md`

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-25 | 优化方案 | 合并中间缓冲、减少 chunk 间往返；先量 MBU，若已 >80% 直接出上限证明 | 立项（MBU 11.3%，未走上限证明） | 由 r2-staged-scan 覆盖 | 优化方案-11算子 §3.3 |
| 11-26 | r2-staged-scan：`_passing` 改 UB 分段扫描（depth=16，整波网格） | 减少每段的 DMA 设置次数；网格取 56 的整数倍 | 438.4→111.4（−74.6%）、100.6→36.7（−63.5%）、7.3→3.3（−54.2%）；MFU 0.010→0.040、0.014→0.038、0.010→0.021；MBU 11.62→45.70、11.28→30.94、8.09→17.66；逐位一致；8/8 pytest | **落地**，kernel sha256 `415bc779…`，任务工件 sha256 `1e825d20…` | ssd-state-passing-fwd opt_log、优化结果-11算子、`ab_round2/STATUS.md` |
| 11-26～27 | depth 16→32 | 段长加倍 | 2p7b −6.2%，flat fp32 +0.4%，1p3b −0.8% | no_gain，不改 | 优化第三轮-11算子、`ab_round3/SSDStatePassingFwdOp/run/compare.log` |
| 11-27 | R4-5：56 波次 + UB | — | `_passing` 已是 56 波次 persistent | 无需重复 | 第四轮-11算子、第四轮-收口 |
| 11-30 | 尾波审计 | — | `_passing` grid 56 / 56 核，无尾波 | 既有，无需改动 | 尾波消除-11算子 |
| 12-01 | 第二轮复盘 | pipe 签名 | 全 kernel 已 256 lane；chunk 前缀扫描是顺序链 | 有证据关闭（lane 方法不适用） | 复盘-第二轮、收口-第二轮 |
| 12-02 | 方向化扫描 S1/S4 | — | vec 0.986；`threads == extent == 256`，`ceil=1`；成本在串行 `prefetch` 递推 | 不需要加宽，也不需要尺寸特化 | 第四轮-方向化扫描-S1-S4 |
| 12-03 | 第六轮：线程局部 carry + 每线程两列 | carry 留寄存器，段内 barrier 16→0；tile 512/256 | 6 case A/B：flat 110.64→81.05（−26.8%）、2p7b 36.79→19.89（−45.9%）、4 小 case 3.34–3.52→2.87–2.93（−14%～−17%）；加权 MBU 40.14→57.46%，ΣT 161.14→112.58 µs；verify 6/6、8 passed | **落地**（第六轮 final） | `tasks/ssd-state-passing-fwd/perf_opt/round6/REPORT.md` |
| 12-03 | 第七轮：2p7b 8-slab 静态双缓冲 | 两套 x/y，编译期展开 8 slab，下一段 copy 先于当前递推 | 2p7b 19.94→16.11（A/B A 臂；第六轮值 19.89；−19.2%），MBU 56.9→70.5%；加权 MBU 57.46→59.45%，ΣT 108.80；replay sum 1.13→1.56 | **落地**（第七轮 final） | `round7/REPORT.md` |
| 12-03 | 第八轮：flat 满宽 `T.SimdVF` + 连续归属 + dA 复用；2p7b SIMD | flat 8×64-lane 寄存器、Init/Final 融合；blocks 56 且每块连续 18–19 item；2p7b 在双缓冲上换 SIMD 递推 | flat 81.05→77.6–78.1（MBU 62.85→65.7）、2p7b 16.11→14.8–15.0（70.5→76.2）；加权 MBU 59.45→62.11%，ΣT 104.14，MFU_vec 0.938%；verify 6/6、8 passed | **落地**，md5 `cac77f7f` | `round8/REPORT.md`、`10-SSDStatePassing-算子概况与pipe占比-20261203.md` |
| 12-03 | 第九轮：flat 2-item 静态双缓冲单发验证 | 两套 x/y/init/final UB（≈136 KB），步长 2，下一 item copy 先于当前 SimdVF | 冷 A/B 78.08→79.98 µs（**+2.4%**，区间重叠）；最好 B 臂 76.29 也只快 2.3%，未达 ≤75.2 µs / ≥3% | **否决/回退**；生产保持第八轮，正式结项 | `round9/REPORT.md`、`reports/SSDStatePassing-复盘-第九轮收口-20261203.md` |

补充说明：

- 第六～九轮的完整机制、逐 case 数据和回退明细分别见本文 §三～§六；对外版已把这些轮次收敛成可直接复制的主线。
- **机制描述的来源**：报告只写"UB 分段扫描（depth=16，整波网格）"。对外版中"搬运设置次数下降一个数量级""段长取 chunk 数的约数"两句来自生产 kernel `_passing` 的注释（"per-slab DMA setup count by an order of magnitude next to a depth of one"、"The slab loop has no tail path, so the depth is cut to a divisor of the scan"）。
- **11-27 Stage 5 集成**：examples 侧 `SSDStatePassingKernel` 按主仓 UB 分段 `_passing` 适配；`initial_states=None` 在 key/构造前判断 `has_initial`，避免占位 buffer 被误判为有初始状态。来源：`reports/Stage5-集成-CausalConv-SSD-20261127.md`。

### 2.4 已落地改动汇总

| 改动 | 落地时间 | 数值 | 冷 A/B（相对原始基线） |
|---|---|---|---|
| `_passing` 改 UB 分段扫描（depth=16，整波网格） | 11-26 | 逐位一致，8/8 pytest | −54.2%～−74.6%（3/3 测量 case） |
| 线程局部 carry + 每线程两列（tile 512/256） | 12-03 第六轮 | 6/6 verify，8 passed | 相对 11-26 分段版：flat −26.8%、2p7b −45.9%、4 小 case −14%～−17%；加权 MBU 40.14→57.46% |
| 2p7b 8-slab 静态双缓冲 | 12-03 第七轮 | 6/6 verify，8 passed | 2p7b 19.94→16.11（−19.2%），MBU 56.9→70.5%；加权 MBU 59.45% |
| flat 满宽 `T.SimdVF` + blocks56 连续归属 + dA 复用；2p7b SIMD 递推 | 12-03 第八轮 | 6/6 verify，8 passed | flat 81.05→77.6–78.1、2p7b 16.11→14.8–15.0；加权 MBU 59.45→62.11%，ΣT 104.14 µs |

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| depth 16→32 | 否决（no_gain） | 2p7b −6.2%，其余 ±1% | 门槛变化，或与其它改动组合后重测 |
| lane / threads 加宽 | 关闭 | 全 kernel 已 256 lane，`threads == extent` | — |
| 尺寸特化 | 不需要 | 参数甜点在各尺寸同向 | — |
| tile 384 / 368 / 160 | 否决 | fp16 行字节非 512 B 对齐，DMA 退化至约 4.8 ms；t368 挂死 profiler 会话 | 行宽/stride 能保持 512 B 对齐 |
| padded stride（tile384 + stride512） | 否决 | 修好退化，但 28.7 µs 仍慢于连续 t512 的 19.8 µs | — |
| tile 1024 / 1536 | 否决 | flat 84.4/94.5、2p7b 26.1/43.4 µs；2 列/线程是甜点 | 寄存器/UB 预算变化 |
| threads 128 / 64、blocks 112 | 否决 | 均不优于 threads 256 + blocks 56 | — |
| 整体 A staging | 否决 | 2p7b 29.6 µs；8-slab 递推重新插入 4 次 barrier/chunk | — |
| affine-scan / pairwise 递推 | 否决 / 未证实 | affine 84.7/19.8/3.10 µs，与 t512 同量级且 gate 失败；pairwise 因外部占用无有效数据 | 需要新的 scan lowering |
| `T.Pipelined` / 手动 ping-pong | 否决 | lowering 不产生 copy(next) 先于 compute(current)，无重叠收益 | 编译器支持真正的跨迭代流水 |
| flat split-copy / `NORMAL_FV` / item 双缓冲 / p27 A 预计算 / `vmula` | 否决 | 分别 +1.0% / −2.4%（区间重叠）/ +5.7% / +2.4% / +0.5% | — |
| 第九轮 flat 2-item 双缓冲 | 否决 | +2.4%，最好一臂也只快 2.3%，未达 ≥3% / ≤75.2 µs | 出现新的可用重叠窗口 |
| 9B 批量 Init/Final | 未执行 | 9A 已失败，单独预期 <3%，按收口红线止步 | 9A 前提变化 |

### 2.6 未尝试的方向

- flat 2-item 成对流水、p27 3 版本预取：第九轮已证明 2-item 没有稳定窗口，按收口红线（预期 <3%）不再执行。
- 手写 per-version MTE2/MTE3 flag：第九轮的 lowering 已确认 `gm2ub(next)` 能排在 `SimdVF(curr)` 前，但仍无净收益；继续做需要新的同步原语或编译器支持。
- 910B 迁移：AIV 为 40 核、UB 为 192 KB，网格 56/40/32、tile 512 与两套 x/y 的 UB 用量（flat ≈67.6 KB、2p7b ≈98.6 KB）需要重新验证。来源：`reports/910B-11算子映射-20261202.md`、`reports/第四轮-方向化扫描-S1-S4-20261202.md`。
- `perf_records.jsonl` 是否回写 12-03 第六～八轮的正式数据：目前加权值只落在 round8 REPORT 与算子概况文档。
- 前 2 个 case（flat/2p7b）在 11-25 与 12-03 之间没有逐 case 的分轮 A/B；只有第六轮起点与最终值。

### 2.7 踩坑记录

1. **占位 buffer 会被误判为初始状态。** `initial_states=None` 时如果只在构造后判断，占位 buffer 会被当成"有初始状态"；必须在 key/构造前判断（Stage 5 集成时修正）。
2. **Cube 门禁抓不到向量侧降速。** 11-26 复核时同批的 CausalConv 向量型 kernel 慢了约 2 倍而门禁 PASS，SSD 的搬运型 kernel 不变；由此只认同段交错 A/B，并新增 AIV 门禁。来源：`ab_round2/STATUS.md` §1.1、§6.1。
3. **段长加倍对大 case 无效。** depth 32 在 flat fp32 上 +0.4%，说明该 case 的瓶颈不在搬运设置次数。
4. **"baseline" 一词在不同轮次含义不同。** 11-27 源码审计里的 baseline md5 `5d4e213e…` 是 11-26 已落地的分段扫描版本（详见 2.8 第 1 条）。
5. **tile 不是任意倍数都能用。** fp16 的 tile 384/368/160 让行字节约 768/736/320 B，不是 512 B 的整数倍，2D DMA 直接退化到约 4.8 ms；tile 必须是 256 的倍数，才能同时保证行连续和 512 B 对齐。
6. **profiler 的 pipe 归属会随指令变化。** `T.SimdVF` 的 `vlds_norm/vsts_norm` 在当前 profiler 版本里计入 MTE2/MTE3，`aiv_vec_ratio` 从 0.9 掉到 0.04/0.21，这不是 SIMD 没在算，而是记账口径变了；判断饱和要看 `sum` 和冷测 MBU。
7. **replay 时长不能当冷测。** 第七轮 p27 的 replay 27.59 µs 远高于冷测 16 µs，是 flag 高水位触发 `RewriteFlagToBuf` 压缩/spill；冷测必须单独跑。
8. **连续归属是 dA 复用的前提。** blocks=56 如果仍用 `step*blocks+bx` 跨列交织，同一 block 的相邻 item 相隔 3.5 个 head，`decay_exp[16]` 无法复用；改成每块连续拥有 18–19 个 item 后才成立。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | "baseline" md5 实际是已优化版本 | `reports/源码审计-20261127.md` 与 `reports/第四轮-收口-20261127.md` 写 SSD 生产 kernel 与 baseline 一致（`5d4e213e…`）。经核对，该文件的 sha256 为 `415bc7792aa97ac6…`，正是 `reports/优化结果-11算子-20261126.md` §6.1 记录的落地 kernel。即第三轮的"baseline"是第二轮落地后的版本，分段扫描一直在生产中。此后 12-03 第六～八轮继续改到 md5 `cac77f7f`：`5d4e213e` 只代表 11-26 分段扫描版，不再是当前生产版。 |
| 2 | 收益数字在两处略不同 | `ab_round2/STATUS.md` 写 A1/B1 为 −75% / −63% / −55%（复核段写"−54.7～−75.3%"，B 臂 109 / 36.7 / 3.33 µs）；`reports/优化结果-11算子-20261126.md` 与任务 opt_log 写 −74.6% / −63.5% / −54.2%（111.4 / 36.7 / 3.3 µs）。本文采用 opt_log 与优化结果报告的数字。 |
| 3 | 网格对齐是哪一轮改的不清楚 | `reports/优化结果-11算子-20261126.md` 把"整波网格"列为 r2 改动的一部分；`reports/第四轮-11算子-20261127.md` R4-5 写"`_passing` 已是 56 波次 persistent"；`reports/尾波消除-11算子-20261130.md` 与 `reports/910B-11算子映射-20261202.md` 第 26 条写"grid 未改"。网格是 r2 中改的还是原本就是 56，来源没有说清。 |
| 4 | case 数不一致 | `reports/基线数据表-11算子-20261125.md` 记 6 个 case；`reports/Stage5-集成-CausalConv-SSD-20261127.md` 写 examples manifest 4 个 workload、6 个 test case；A/B 只测 3 个。 |
| 5 | 优化后 MFU/MBU 的数据源 | `reports/MFU-MBU-优化后-cold-20261130.md` 的汇总表不含 SSD，且只到 11-30。12-03 的正式加权值是 MFU_raw 0.0586%、MFU_vec 0.938%、MBU 62.11%（ΣT 104.14 µs），来自 `round8/REPORT.md` 与 `10-SSDStatePassing-算子概况与pipe占比-20261203.md` §3.2，不是 `MFU-MBU-优化后-cold` 那套批测。 |
| 6 | 优化方案中的"流式回退路径"去向不明 | `reports/优化方案-11算子-20261125.md` §3.3 提到"FP32 tile 受 UB 约束（有流式回退路径）"。r2 改为分段扫描后该回退路径是否仍存在、是否被 manifest 覆盖，来源中没有记录。 |
| 7 | 算子概况 §1.3 的 md5 是旧值 | `10-SSDStatePassing-算子概况与pipe占比-20261203.md` §1.3 写生产 md5 `b7bd092e`，但 §9 与 `round9/REPORT.md` 写 `cac77f7f`。已用本地 `TileOPs/src/tileops/kernels/ascend/mamba/scans.py` 的 `md5sum` 核对，实际为 `cac77f7fd38a9560cf787f5842531244`；`b7bd092e` 应是第六轮中间版本。引用时以 `cac77f7f` 为准，概况文件 §1.3 待回写。 |
| 8 | 第九轮 A/B 的离散度 | 第九轮 B 臂为 76.29 / 83.68 µs，A 臂 77.81 / 78.35 µs；合并中位数 79.98 µs 判 +2.4%，但最好一臂 76.29 已接近止损线。结论"无稳定收益"成立，但单看合并中位数会显得比实际更差。 |
| 9 | md5 链 | 11-26 落地 `415bc779…`（sha256）→ 12-03 第六轮 `b7bd092e`（`round6/src_final.py`）→ 第七轮 `d79c774c`（`round7/src_r7_final.py`）→ 第八轮 `cac77f7f`（`round8/src_r8_final.py`，当前生产）。第九轮无生产变更。 |

### 2.9 关联文件

- 任务日志：`tasks/ssd-state-passing-fwd/perf_opt/opt_log.md`
- 候选源码：`tasks/perf-baseline/ab_round3/SSDStatePassingFwdOp/src_candidate_depth32.py`
- 基线存档：`tasks/perf-baseline/ab_round3/SSDStatePassingFwdOp/src_baseline.py`（即第二轮落地版，md5 `5d4e213e`）；`tasks/perf-baseline/ab_round1/backups/SSDStatePassingFwdOp_scans.py.bak`
- 冷 A/B 数据：`tasks/perf-baseline/ab_round1/SSDStatePassingFwdOp/`、`tasks/perf-baseline/ab_round3/SSDStatePassingFwdOp/run/`
- 12-03 第六～九轮：`tasks/ssd-state-passing-fwd/perf_opt/round6/`、`round7/`、`round8/`、`round9/`（各含 `REPORT.md`）；最终源码 `round8/src_r8_final.py`、第九轮候选 `round9/src_r9_pair.py`
- 12-03 冷 A/B：`round6/final_ab/`、`round7/final7_p27_gated/`、`round7/final7_all_gated/`、`round7/r8simd2_vs_flat/`、`round7/r8p27simd_vs_simd2/`、`round7/r8_all_vs_r7/`、`round7/r9pair_vs_r8/`
- 12-03 pipe：`round7/pipe_r7/`、`round8/pipe_flat/`、`round8/pipe_p27/`
- 性能记录：`tasks/ssd-state-passing-fwd/perf_opt/perf_records.jsonl`（截至 11-26；12-03 是否回写见 2.6）
- 报告：`reports/优化结果-11算子-20261126.md`、`reports/优化第三轮-11算子-20261126.md`、`reports/第四轮-11算子-20261127.md`、`reports/Stage5-集成-CausalConv-SSD-20261127.md`、`reports/尾波消除-11算子-20261130.md`、`reports/复盘-第二轮-20261201.md`、`reports/第四轮-方向化扫描-S1-S4-20261202.md`、`reports/910B-11算子映射-20261202.md`、`reports/SSDStatePassing-复盘-第九轮收口-20261203.md`、`reports/算子概况与pipe占比-20261203/10-SSDStatePassing-算子概况与pipe占比-20261203.md`

### 2.10 维护约定

每完成一轮优化，更新：2.3 的历程表、2.4 的落地汇总、第一部分的对外版、2.9 的数据/报告路径；
新增的完整轮次按现有格式追加 `## 三/四/…` 小节。
并同步 `reports/算子概况与pipe占比-20261203/10-SSDStatePassing-算子概况与pipe占比-20261203.md`
和 `perf_records.jsonl`（若该轮有生产变更）。


---

## 三、第六轮（2026-12-03）：线程局部 carry + 每线程两列

完整记录：`tasks/ssd-state-passing-fwd/perf_opt/round6/REPORT.md`

### 3.1 lowering 核查结论

- 生产 `_passing` 的 `sub_N` 实际是 256（每线程一个状态坐标），16 个 chunk 是一条 16 级 FMA 链。
- 每个 chunk 的 `yslab` 写与 `carry` 读之间都插入了 `asc_syncthreads()`，16 次/slab；`carry` 每步经 UB store/load 往返。
- `exp(dA)` 已按 `(head, chunk)` 预计算，不是逐步 scalar 读回；fp16/bf16 的 cast 是内联的，没有额外 UB 缓冲。
- 生产 UB 约 34 KB（flat）/26 KB（2p7b）/17 KB（small），UB 不是限制。

### 3.2 落地改动

1. `carry` 在 slab 内驻留线程局部寄存器，递推循环内 barrier 从 16 次/slab 降到 0，carry UB 往返降到 0。
2. 大 case 每线程持 2 列（tile 512），两条独立 FMA 链交错；小 case 退回 tile 256，避免 grid 只剩 16 blocks。
3. 最终 tile：`512 if batch*ceil(heads*width/512) >= 28 else 256`；两者都保证 slab 行连续且 512 B 对齐。

### 3.3 冷测 A/B/A/B（全 6 case）

| case | 基线 µs | 优化后 µs | 变化 | MBU 前→后 |
|---|---:|---:|---:|---:|
| 1p3b-flat-float32 | 110.64 | 81.05 | −26.8% | 46.0→62.9% |
| 2p7b-float16 | 36.79 | 19.89 | −45.9% | 30.9→57.1% |
| 1p3b-float16 | 3.34 | 2.87 | −14.1% | 17.6→20.5% |
| 1p3b-bfloat16 | 3.39 | 2.91 | −14.4% | 17.3→20.2% |
| 1p3b-init-float16 | 3.45 | 2.93 | −15.0% | 17.7→20.9% |
| 1p3b-init-bfloat16 | 3.52 | 2.93 | −16.9% | 17.4→20.9% |

正确性：`verify_cases.py` 6/6；`pytest -k ssd_state_passing` 8 passed。

### 3.4 已回退

- tile 384/368/160：fp16 行字节非 512 B 对齐，DMA 退化到 ~4.8 ms（t368 还挂死了 profiler 会话）。
- padded stride：修好退化，但行间空洞仍慢于连续 t512。
- tile 1024/1536、threads 128/64、blocks 56：均无稳定收益。
- 整体 A staging：在 8-slab 的递推里重新插入 barrier，2p7b 29.6 µs。
- affine-scan / pair：scan 与 t512 同量级且 gate 失败；pair 因外部占用未测。
- `T.Pipelined` 自动/手动、手动 ping-pong：lowering 未产生正确的“copy(next) 先于 compute(current)”flag 环，回退。

### 3.5 剩余空间

flat 81.05 µs（理论 50.9 µs）、2p7b 19.89 µs（理论 11.3 µs）。降低链深度没有收益，说明 t512 下瓶颈是每 slab 的 copy-in→compute→copy-out 串行。下一轮需要手写 per-version MTE2/MTE3 flag，或把 flat 的 item 循环改成无守卫的固定 19 步（最后 40 个重复 item 写相同值），才能让搬运与递推真正重叠。


---

## 四、第七轮（2026-12-03 晚）：2p7b slab 双缓冲

完整记录：`tasks/ssd-state-passing-fwd/perf_opt/round7/REPORT.md`；更新后的算子文档：`reports/算子概况与pipe占比-20261203/10-SSDStatePassing-算子概况与pipe占比-20261203.md` §7。

### 4.1 机制

- 只对单 item、多 slab 的 2p7b 路径（40 items = 40 blocks，8 slabs）启用。
- 两套 `x0/x1、y0/y1`；把 8 个 slab 做 **Python 编译期展开**，每个 slab 的 `s+1` X/A 搬入排在 `s` 的 recurrence 之前，版本静态，避免动态 `%2` 的 malformed flag ring。
- flat / 1p3b 继续走原 serial builder，缓存 hash 与第六轮相同。

### 4.2 结果

| 项 | 第六轮 | 第七轮 | 变化 |
|---|---:|---:|---:|
| 2p7b 冷测 µs | 19.94 | **16.11** | **−19.2%** |
| 2p7b MBU | 56.9% | **70.5%** | **+13.6 pp** |
| 2p7b replay sum | 1.13 | **1.56** | +0.43 |
| flat 冷测 µs / MBU | 81.05 / 62.85% | 81.05 / 62.85% | 未改 |
| 全 6 case 加权 MBU | 57.46% | **59.49%** | +2.03 pp |
| 全 6 case 加权 MFU_vec | 0.867% | **0.898%** | +3.5% |

- 2p7b 未完全达到 ≤14 µs / MBU ≥75%，但已达 16.1 µs / 70.5%。
- AIC replay p27：vec 0.588→0.891、mte2 0.384→0.457、mte3 0.129→0.192、sum 1.13→1.56、bank conflict 0。
- replay 时长 27.59 µs 不可作冷测（flag 高水位触发 `RewriteFlagToBuf` 压缩/spill）。

### 4.3 flat 的负结果

- split-copy（tile512 拆 1 KiB burst）：flat +1.0%，回退。
- Y store `NORMAL_FV`：−2.4%，区间重叠，回退。
- flat item 级双缓冲：+5.7%，回退（10 次 carry-init barrier + flag 高水位）。
- 2p7b 整体 A 预计算：+2.4%，回退（`asc_lock/asc_unlock` 仍串行）。

### 4.4 正确性

- `verify_cases.py` 6/6；`pytest -k ssd_state_passing` 8 passed。
- flat/1p3b builder 与第六轮逐字节一致；p27 新路径通过 manifest 数值校验。


---

## 五、第八轮（2026-12-03 下午）：满宽 T.SimdVF

完整记录：`tasks/ssd-state-passing-fwd/perf_opt/round8/REPORT.md`；算子文档：`reports/算子概况与pipe占比-20261203/10-SSDStatePassing-算子概况与pipe占比-20261203.md` §8。

### 5.1 机制

- **flat**：单 slab 路径改 `T.SimdVF`，8 个 64-lane fp32 state 寄存器常驻；Init 2 KB 搬入 `init_ub` 作为 SIMD 入口，carry 作为出口再 `T.copy` 到 Final，删除 carry-init VF/barrier 与 final VF。
- **flat 网格**：blocks=56（1 波），每 block 连续 18–19 个 item；仅 head 变化时搬 dA+exp，同 head 复用 `decay_exp[16]`。
- **2p7b**：保持第七轮 8-slab 静态双缓冲，把每 slab 递推换成 `T.SimdVF`（fp16 `vlds_unpack + vcvt PART_EVEN`，8 个 fp32 寄存器从 carry 载入/写回）。
- **1p3b**：`tile > width`，仍走原 serial builder。

### 5.2 结果

| 项 | 第七轮 | 第八轮 | 变化 |
|---|---:|---:|---:|
| flat µs / MBU | 81.05 / 62.85% | **77.6 / 65.7%** | −4.3% / +2.8 pp |
| 2p7b µs / MBU | 16.11 / 70.5% | **14.9 / 76.2%** | −7.5% / +5.7 pp |
| 6-case 加权 ΣT | 108.80 µs | **104.14 µs** | −4.3% |
| 加权 MBU | 59.45% | **62.11%** | +2.66 pp |
| 加权 MFU_vec | 0.898% | **0.938%** | +4.5% |

- flat A/B：81.55→77.58 µs（−4.9%，区间不重叠）；2p7b A/B：15.77→15.02（−4.8%），全 6 A/B 16.05→14.77（−8.0%）。
- `T.SimdVF` 的 `vlds_norm/vsts_norm` 在本 profiler 里计入 MTE2/MTE3：flat vec 0.039 / mte2 0.884 / mte3 0.572 / sum 1.52；p27 vec 0.211 / mte2 0.873 / mte3 0.678 / sum 1.81；bank conflict 0。
- 未达 flat ≤68 µs/75%、2p7b ≤14.5 µs/78%；`vmula` 融合 +0.5% 已回退，flat 2-item 成对流水未执行（预期 <3%）。

### 5.3 正确性

- `verify_cases.py` 6/6；`pytest -k ssd_state_passing` 8 passed。
- fp16 `vlds_unpack + vcvt PART_EVEN` 通道排列经 manifest 数值校验。


---

## 六、第九轮（2026-12-03）：flat 2-item 双缓冲单发验证（回退）

- 候选：`tasks/ssd-state-passing-fwd/perf_opt/round9/src_r9_pair.py`
- 机制：flat 单 slab、blocks=56、连续归属、同 head dA 复用、SimdVF 均不变；新增 `x0/x1、y0/y1、init0/init1、final0/final1` 两套静态 UB（≈136 KB），步长 2 循环，下一 item 的 Init/X 先于当前 SimdVF。
- lowering：`gm2ub(next)` 确实排在 `SimdVF(curr)` 前，无 `asc_syncthreads`、无 `RewriteFlagToBuf` spill。
- 正确性：verify_cases 6/6；pytest 8 passed。
- 冷测 A/B：A 78.08 µs，B 79.98 µs（**+2.4%**，区间重叠）；B 臂 76.29/83.68，最好 76.29 也只比 A 快 2.3%，未达 ≤75.2 µs 的止损线。
- 结论：2-item 双缓冲不能稳定提供 ≥3% 收益，`vlds/sts` 与 `gm2ub` 在 950PR 上没有形成可用重叠窗口；已回退到第八轮。实验 9B（批量 Init/Final）未执行：9A 已失败，9B 单独预期 <3%，按红线直接结项。
- 第九轮不产生生产变更；生产 md5 仍为 `cac77f7f`。

- 复盘与经验沉淀：`reports/SSDStatePassing-复盘-第九轮收口-20261203.md`
- 通用方法论：`reports/Ascend950PR-TileLangAscend-纯Vector算子优化手册-20261203.md`


---

## 2026-12-22 ~ 12-24 优化续（fanfangfei，DSH 子 agent + 人工复核）

> 起点：默认 `chunks_v2.passing_v2` 算术平均 9.85%（12-22 13:55）；交付版快照 38.64%。终点：**63.65%**（median 65.84%）。

| 步骤 | 变更 | 6-case MBU |
|---|---|---:|
| 0 | `passing_v2` 默认 | 9.85% |
| 1 | `ssd_passing_simd`：整平面 UB（一条 2D DMA）+ SimdVF 递推（`vmadd`，逐位同值） | 37.42% |
| 2 | 换成 guoyihua 交付版（`scans.py`/`chunks.py`） | 38.64% |
| 3 | `ssd_passing_route`（chunks≤16→simd、2p7b→tuned）+ tuned slab **depth=32** + 小 case **32 blocks**（2 works/块一排） | 44.47% |
| 4 | L2 store `4→0`（只放行 fp32）：flat 92.5→**134.3%** | ≈50.9% |
| 5 | **MH**（1p3b 2 head/work，256 列、32 works、fast_exp 内嵌）+ **tuned L2**（2p7b Y/Final store=0） | ≈55.7–58.3% |
| 6 | **L2 load `0→4`**（NOTALLOC_KEEP，只放行 num_chunks>16 或 fp32）：2p7b 117→**151%** | 62.41% |
| 7 | flat **blocks=works//2**（512→256，每块 2 work） | **63.65%**（median 65.84%） |

**负结果/边界**：1p3b 减 grid（8/16/24，3.36/2.56/1.10+）、cols 512/1024、exp 去重、免 A DMA（SimtVF 读 GM，2.89 vs 2.49）、2-slab 重叠、flat fast_exp/cols/blocks/双缓冲、2p7b 重扫（depth16/blocks28/56/tile1024/store8 全反向）、`load=6`（会破坏输入张量，禁用）、store=8（2p7b 100%）。
**1p3b 分段**（干净窗，median）：地板 1.23 + 载入 0.47（A 128B 单值 0.20 + X 0.19）+ VF 0.59（vexp 0.23 + 其余 0.36）+ 写回 0.35（Y 0.32 + Final 0.03）；全程仅 2 个 sync——已到串行下限。
**口径**：kernel-only + read-flush，5 repeats，`peak_cal` 实测；mean 会被 1p3b 首样本（3.0~3.5µs）抬，median 更稳。
