# Paged KV Cache Gather 优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-03
> 当前状态：第一轮优化收口。P0 落地（fp8 反量化改原生 SIMD），P1/P2 实测无收益回滚；大 case 带宽 70%～72%（随机物理页的 HBM 墙）。
> 生产 kernel：`TileOPs/src/tileops/kernels/ascend/attention/paged_cache_gather.py`（md5 `22048d3d`，2026-12-03 核对）

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### Paged KV Cache Gather 算子优化思路

**背景**：Ascend 950PR 上的分页 KV cache gather 算子，按页表把分散的 KV 行搬运到连续输出，
fp8 输入还要做反量化。它是纯搬运算子，优化前带宽利用率加权约 50.5%，没有算力利用可言。

**优化思路**

1. **线程块数对齐向量核数。** 线程块数从 64 改为 56，与 Vector 核数一致，消除 8 个块的第二波调度。
   5 个 case 下降 14.9%～32.2%，只有 llama-70b-cp（−8.3%）未达门槛；约 3 µs 的小 case
   由启动开销主导，变化不构成结论。
2. **同一页内的连续行合并成一次整块拷贝。** fp8 路径原来逐行发起 576 字节的小拷贝；把同一页内
   连续的逻辑行合并为一次拷贝后，两个 fp8 case 再下降 20.5% 和 12.9%，其余 case 不变。
3. **fp8 反量化从 SIMT 换成满宽 SIMD。** 旧 lowering 是每线程 2 元素的 `float2`
   （`__e4m3x22float2` + `float2 mul` + `__float22bfloat162_rn`），热测向量 pipe 74.8%。
   改成 `T.SimdVF` 的 `UNPK4_B8 → vcvt f32 → vmul(scale) → vcvt 输出 dtype → PK_B32`
   后，每 64 元素只有 5 条满宽指令。注意 `vcvt(fp8, part=P0..P3)` 是 stride-4 去交织，
   必须先 probe 确认，不能当连续 quarter 拼。
4. **用带宽利用率判断是否继续。** 大 case 的带宽利用率已到 65%～72%，之后再试的缓存策略、
   双缓冲、页对齐 tiling、请求查找懒化都没有带来收益，有的还明显变慢，算子到此关闭。

**结果**（每次测量前清空缓存，只计 kernel 执行时间；取 10 次或 15 次中位数）

| 测试 case | 优化前（µs） | 优化后（µs） | 变化 |
|---|---:|---:|---:|
| ds-v3-chunk-fp8 | 437.22 | 228.27 | −47.8% |
| ds-v3-mixed | 347.68 | 294.92 | −15.2% |
| llama-70b-cp | 159.67 | 146.89 | −8.0% |
| mla-small | 3.01 | 2.81 | −6.6% |
| mla-chunk-fp8 | 28.56 | 15.43 | −46.0% |
| llama-cp-unaligned | 6.89 | 6.22 | −9.7% |
| mla-b256 | 402.01 | 306.23 | −23.8% |

第 1、2、5 行由三次独立测量折算（线程块对齐、整页合并、fp8 SIMD）；其余 4 行在 P0 中变化在
±2% 噪声内，取 P0 复测值。
12-03 的 P0 单独 A/B：mla-chunk-fp8 19.65→15.43 µs（**−21.5%**，MBU 51.5→65.6%），
ds-v3-chunk-fp8 234.85→228.27 µs（−2.8%，MBU 68.9→70.9%），其余 ±2% 内；7/7 逐位一致；
加权 MBU 69.8%。所有改动与优化前逐位一致，容差没有放宽。

**经验**

- 纯搬运算子的两步顺序：先把线程块数对齐核数，再把小拷贝合并成整块拷贝；两者都是只改调度、不改算术。
- 低精度反量化的第一杠杆是数据布局：先用 256 字节 probe 确认 `vcvt` 的 part 语义和
  `vld/vsts` 的 dist，再决定是否要额外 interleave；`T.Parallel` 不等于向量化。
- VEC 下降只在 L2 内/小工作集 case 上等比例反映到冷测；超过 L2 的 case 由 HBM 决定。
- 带宽利用率到 70% 左右后，缓存策略和双缓冲都不再有效，应该先量利用率再决定是否继续。
- 几微秒的小 case 受启动和噪声主导，不能用来判断候选的优劣；某次测量中它的基线区间宽到 [19.14, 33.60] µs，把 −27% 的变化吞掉了。
- 绝对时延不能跨卡、跨时段比较，只能用同一时段交错 A/B 的差值。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `PagedKVCacheGatherFwdOp`（分页 KV cache 的 gather，fp8 输入带反量化；不是 MHA） |
| kernel | `TileOPs/src/tileops/kernels/ascend/attention/paged_cache_gather.py`（`_BLOCKS=56`，`_UB_BUDGET=96 KiB`） |
| 结构 | 单 kernel，全 Vector；burst 路径按页合并拷贝，fp8 走 `T.SimdVF`（`UNPK4_B8 → vcvt f32 → vmul → vcvt 输出 dtype → PK_B32`），非 64 整倍回退 `T.SimtVF` |
| 瓶颈类型 | 纯搬运，带宽墙；12-01（P0 前）pipe：大 case mte2 .64～.86、小 case scalar .82～.97；P0 后 fp8 vec 74.8%→27.7%（ds）、58.8%→22.7%（mla-chunk）；MBU 约 70% |
| 数值验收 | 7/7 manifest case 逐位一致，容差未放宽 |
| workload | 7 个 manifest case |
| 测量口径 | 冷测（每 launch 前 512 MB L2 驱逐），kernel-only，A1/B1/A2/B2 交错；第三轮 10 次中位数，11-28 起 5 warm-up + 15 次中位数；分母 `HBM=1.4 TB/s`；落地门槛 10% 且区间不重叠（12-01 起放宽到 5%） |

### 2.2 基线（2026-11-25）

- MFU 峰值 0.046%、加权 0.015%；MBU 峰值 61.0%（ds-v3-mixed）、加权 50.5%；AI 0.08，纯搬运。
- 热测时 MBU 曾达到 94.6%（ds-v3-mixed），那是 L2 命中的假象；冷测才是真实 HBM 利用。
- 7 个 case 中 3 个的工作集超过 L2。
- 来源：`reports/基线数据表-11算子-20261125.md`、`reports/优化进展-20261125.md`

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-25 | 方案 P-1 / P-2 / P-3 | 提高 fp8 tile 行数；按 page 边界对齐调度；work 按页数均衡 | 立项 | P-2 由 R4-2 实现 | 优化方案-11算子 |
| 11-26 | 第二轮候选（内容未记录） | — | B1 相对 A1 三个 case +10.8%～+12.7%（390 vs 347、179 vs 161、452 vs 401 µs）；B2 出现 47 ms / 24 ms 尖峰；数值 7/7 逐位 | 回退，源码恢复基线（md5 `6192a73…`） | 优化结果-11算子、ab_round2/STATUS |
| 11-26/27 | r3：`_BLOCKS` 64→56 | 64 块在 56 个向量核上让 8 核跑第二波 | ds-v3-chunk-fp8 −32.2%（MBU 37.00→54.60）、ds-v3-mixed −16.2%（61.07→72.90）、llama-70b-cp −8.3%（60.05→65.45）、mla-small +6.0%（重叠）、mla-chunk-fp8 −18.9%（35.40→43.68）、llama-cp-unaligned −14.9%（43.48→51.07）、mla-b256 −24.4%（53.66→70.93）；7/7 逐位；门禁入口 0.9401/1.0355、出口 0.9317/1.0493 | **落地**，Stage 4 DONE | paged-kv-cache-gather-fwd opt_log、优化第三轮-11算子 |
| 11-26/27 | `_UB_BUDGET` 96K→128K | 更大 tile | 最好 −4.6%，其余 ±5%；数值 7/7 逐位 | no_gain | 优化第三轮-11算子 |
| 11-27 | R4-2：同 page 连续行合并 burst copy | `Cache[slot:slot+run] -> src[r:r+run]`，覆盖 bf16/fp16/fp8 | ds-v3-chunk-fp8 296.41→235.60（−20.5%，MBU 54.6→68.7）；mla-chunk-fp8 22.91→19.96（−12.9%，MBU 44.1→50.7）；其余 5 case ±0.3%～±9.6%，区间重叠；7/7 bit-exact；出口门禁 0.9324/1.0208 | **落地**，md5 `1a1577af…`→`618df227…` | 第四轮-11算子、ab_round4/STATUS |
| 11-27 | R4-2b：fp8 `rows=64`（UB 112K） | 增加每 tile 行数 | ds 335.75 µs，比 R4-2 的 235.60 µs 更慢；mla 持平 | no_gain / 回退 | 第四轮-11算子 |
| 11-28 | MFU/MBU 复测（cold，5+15） | — | 7 case Σdur 1002.6 µs，MFU_raw 0.02114%，MBU 69.70331%；逐 case MBU：ds-v3-chunk-fp8 68.95、ds-v3-mixed 72.21、llama-70b-cp 65.56、mla-small 1.71、mla-chunk-fp8 51.42、llama-cp-unaligned 48.84、mla-b256 72.17 | 全部 ≤73%，无 >100% 的缓存假象 | MFU-MBU-落地算子-cold |
| 11-28 | C1：输出 store `NOTALLOC_DROP` | 输出流式写入，L2 不分配 | 7/7 逐位；大 case ±0.4%，mla-small +24.4%、mla-chunk-fp8 +11.1%，全部区间重叠 | 拒绝，生产保持 `618df227` | paged-gather-opt opt_log |
| 11-28 | C2 `NOTALLOC_CLEAN` | 同机制 | 未跑 | 不再尝试 | paged-gather-opt opt_log |
| 12-01 | slot 计算移出每行（`r1_slotmotion`） | 64 行只算 1 次 slot | 四臂 ±1%，`all_bit_exact=True` | 关闭 | 复盘-第二轮、收口-第二轮、PENDING |
| 12-01 | R6：src 双缓冲 | `T.annotate_buffer_versions({src: 2})` | ds-v3-chunk-fp8 −3.1%、ds-v3-mixed +0.4%、llama-70b-cp +1.1%、mla-small +1.3%、mla-chunk-fp8 −27.4%（基线区间 [19.14, 33.60] 太宽）、llama-cp-unaligned −5.5%、mla-b256 +1.7%；7/7 逐位；区间全部重叠 | no_gain，不落地 | paged-gather-opt opt_log |
| 12-02 | 反量化 threads 512（`r7_t512`） | 加宽 SimtVF 线程 | fp8 +361%；512 在 fp8 / mixed / b256 全差 | KILL | 第四轮-方向化扫描 |
| 12-03 | **P0：fp8 反量化 SimtVF→SimdVF** | `UNPK4_B8` + `vcvt f32` + `vmul(scale)` + `vcvt` + `PK_B32`，每 64 元素 5 条满宽指令 | ds-v3-chunk-fp8 234.85→228.27（−2.8%，MBU 68.89→70.87）；mla-chunk-fp8 19.65→15.43（**−21.5%**，MBU 51.47→65.56）；其余 5 case ±2%；7/7 逐位；UB 96,772 B；四臂门禁 PASS | **落地**，md5 `618df227…`→`22048d3d…` | 复盘-Paged、ab_p0_final |
| 12-03 | P1：PS=16 页对齐 tiling（rows=16 / rows=32） | 整页 tile；rows=32 用 128 KiB 预算（UB 131,072 B） | llama-70b-cp 均 −1.1%；llama-cp-unaligned 落在基线区间内 | 回滚（未达门槛） | p1_screen |
| 12-03 | P2：跨请求查找懒化（`r11`） | `sequence` 跨 step 携带 + 只前向扫 | 7/7 逐位；全 7 冷 A/B `any_improved=False`，b256 −0.3% | 回滚 | ab_r11_lazy |

补充说明：

- **r3 的有效门禁组是 retry1（卡 1）**：第一次卡 3 组出口 AIV 0.8258 FAIL，按纪律整组作废，未采用其计时。
- **R4-2 的首次执行失败是卡故障**：数值 B 在 `set_device` 处报 507033，卡 2 随后报 HBMA/RAS 错误；
  候选经离线编译验证合法后改卡重跑。
- **R4-2b 的脚本曾把生产恢复成原始 baseline**，之后已恢复为 R4-2 版本（`618df227…`）。
- **R6 备注**：`DSAPaged` 的 BAK 此前是旧版（`e2ecab82` ≠ 生产 `b693f464`），本轮同步后才跑 DSA 的 A/B；
  该项属于 DSA，与本算子无关。

### 2.4 已落地改动汇总

| 改动 | 落地时间 | 数值 | 冷 A/B（相对同段基线） |
|---|---|---|---|
| `_BLOCKS` 64→56 | 11-26/27 | 7/7 逐位 | 5/7 case −14.9%～−32.2%；llama-70b-cp −8.3%；mla-small +6.0%（噪声） |
| 同 page 连续行合并 burst copy（R4-2） | 11-27 | 7/7 逐位 | ds-v3-chunk-fp8 −20.5%、mla-chunk-fp8 −12.9%；其余 5 case 无有效变化 |
| fp8 反量化 SimtVF→SimdVF（P0） | 12-03 | 7/7 逐位 | mla-chunk-fp8 −21.5%（区间不重叠，MBU 51.5→65.6%）；ds-v3-chunk-fp8 −2.8%（MBU 68.9→70.9%）；其余 5 case ±2% |

三项均为单独 A/B；三次独立测量折算后，ds-v3-chunk-fp8 437.22→228.27 µs（−47.8%），
mla-chunk-fp8 28.56→15.43 µs（−46.0%）。P0 的加权 MBU 69.82%，合计 MFU 0.0212%。

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| 第二轮候选（内容未记录） | 否决 | 三个 case +10.8%～+12.7% | 候选内容不明，无法判断 |
| `_UB_BUDGET` 128K | 否决 | 最好 −4.6%，其余 ±5% | — |
| fp8 `rows=64` | 否决 | ds case 335.75 µs，比 56 行更慢 | — |
| 输出 store `NOTALLOC_DROP` / `NOTALLOC_CLEAN` | 否决 | 大 case ±0.4%，小 case +11%/+24% | — |
| src 双缓冲 | 否决 | 7/7 逐位但区间全重叠；MBU 68%～72%，没有可隐藏的暴露延迟 | 大 case MBU 明显低于当前值 |
| slot 计算移出每行 | 否决 | ±1%，per-row 标量读已被隐藏 | — |
| 反量化 threads 512 | 否决 | fp8 +361% | — |
| 按尺寸分档 threads | 否决 | 12-02 扫描结论：甜点全局平坦，不该硬分档 | — |
| 页对齐 tiling（PS=16，rows=16/32） | 否决 | 均 −1.1%；物理页随机，整页对齐合并不了 burst | 页表物理连续或新增页内合并机制 |
| 跨请求查找懒化 | 否决 | 全部区间重叠，`any_improved=False`；标量墙是每行同步/地址 | — |

### 2.6 未尝试的方向

- 标量索引向量化（12-02 方向扫描 B2）：Paged 的 scalar pipe 占比 0.97（12-02 扫描写 `sclr 0.968`），
  与 MoE epilogue、MHCPost 同属跨算子方向，统一做法是把索引元数据预计算成向量表。未试。
- 12-01 分诊表把 Paged 的 R1 目标列为"双缓冲"（mte2 .86 大 / sclr .97 小），R6 之后没有 R2。
- 910B 迁移：AIV 为 40 核，`_BLOCKS` 需从 56 改为 40。映射表把 `GM-WAVE` 标 A、`GM-CONFIG-NEG` 标 A\*；
  `GM-BURST` 判为不适用（已是 page-run 大 burst）。
- 广播路径以外的 fp8 行宽（576 B）对齐：受外部 layout 限制，12-02 扫描归入"不可改"。

### 2.7 踩坑记录

1. **门禁失败的整组数据不能采用。** r3 的卡 3 组出口 AIV 0.8258 FAIL，整组作废后换卡重跑。
2. **卡故障要与候选失败区分。** R4-2 首次执行在 `set_device` 处失败（507033），是卡 2 的硬件问题；
   先离线编译确认候选合法，再换卡重跑，不要据此否决候选。
3. **恢复脚本可能恢复错版本。** R4-2b 的脚本把生产恢复成了原始 baseline，而不是 R4-2；
   每次 A/B 结束后核对生产文件 md5。
4. **小 case 的基线区间会吞掉收益。** R6 中 mla-chunk-fp8 的基线区间 [19.14, 33.60] µs 太宽，
   −27.4% 无法判定；同一 case 在 11-28 的 MFU/MBU 测量中是 19.66 µs。
5. **BAK 必须等于当前生产。** R6 记录了 DSA 任务 BAK 旧版的问题，Paged 自身在 12-02 复盘的
   "旧 BAK"名单中未被点名。
6. **`read-flush` 不是有效的冷测方法**（Add 任务 12-01 的结论，对所有冷测适用）：只读不驱逐，
   结果会超过 HBM 峰值。本算子的冷测使用 512 MB 写零驱逐。
7. **fp8 的 `vcvt part` 不是连续 quarter。** `vcvt(fp8x256, "float32", part=k)` 是
   `in[4m+k]` 的 stride-4 去交织；按 P0..P3 连续拼接会得到置换输出（multiset 相同，
   max abs(d)≈10.6），看起来像精度错误其实是布局错误。第一版因此 7 case 中 fp8 全错。
   正确路径是换载入分布：`UNPK4_B8` + `part=0`；写回 `PK_B32`。
8. **A/B 恢复脚本用错 BAK 会把生产写回旧版。** 本轮终版复核时，numeric 脚本的 trap 按
   BAK 恢复，曾把生产从 P0 写回 `618df227`；必须每次 A/B 后 `md5sum` 核对生产。
9. **页对齐不等于物理连续。** `block_table` 的物理页是随机分布的，按 PS 对齐 tile 只能
   减少一次小 copy 的发起，不能把两个物理页合成一次 burst（P1 实测 −1.1%）。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | 优化后的 MFU/MBU 不在指定文件中 | `reports/MFU-MBU-优化后-cold-20261130.md` 没有 Paged 行（只含 MHA、MoE、DSA、Add）。R4-2 版本的记录是 `reports/MFU-MBU-落地算子-cold-20261128.md`（MBU 加权 69.70%，MFU_raw 0.02114%）；12-03 P0 的同次四臂 A/B 记录在 `tasks/paged-gather-opt/perf_opt/ab_p0_final/compare.json`（MBU 加权 69.82%，合计 MFU 0.0212%）。 |
| 2 | 两个负结果没有写进任务日志 | "slot 计算移出每行 ±1%"和"threads 512 在 fp8 +361%"只出现在 `reports/复盘-第二轮-20261201.md`、`reports/收口-第二轮-20261201.md`、`reports/第四轮-方向化扫描-S1-S4-20261202.md`；`tasks/paged-gather-opt/perf_opt/opt_log.md` 没有对应条目，只有候选文件 `PagedKVCacheGatherFwdOp_r1_slotmotion.py`、`_r7_t512.py` 和 `ab_slotmotion/` 目录。 |
| 3 | 第二轮回退候选的内容不明 | `reports/优化结果-11算子-20261126.md` 和 `ab_round2/STATUS.md` 只记录了"+10.8%～+12.7%，回退"，没有写候选改了什么。 |
| 4 | R4-2 的 5 个非 fp8 case 没有逐 case 数值 | 报告只写"±0.3～9.6%，区间重叠"。对外表里这 5 个 case 的"优化后"只含线程块对齐的结果。 |
| 5 | `paged_cache_gather.py` 的修改时间晚于最后落地日期 | 原记录（mtime 12-02 18:17、md5 `618df227`）已被 12-03 P0 取代：当前 mtime 12-03、md5 `22048d3d`。中间出现过 numeric 脚本按旧 BAK 恢复把生产写回 `618df227` 的事故，已恢复 P0，见 §2.7 第 8 条。 |
| 6 | 测量口径在过程中变化 | 第三轮 r3 是 10 次中位数，11-28 起是 5 warm-up + 15 次中位数；落地门槛 12-01 由 10% 放宽到 5%。r3 的数字与 R4-2 的数字来自不同口径，折算时需要注意。 |
| 7 | 910B 映射表的收益表述 | `reports/910B-11算子映射-20261202.md` 写 `GM-WAVE` 在 Paged 上"5/7 −14.9～−32.2%"，与第三轮报告一致；但 llama-70b-cp 的 −8.3% 未达门槛、mla-small +6.0%，实际是 4 个 case 过门槛。 |
| 8 | R6 的基线与 11-28 的测量差异大 | R6 中 mla-chunk-fp8 基线 25.80 µs（区间 19.14～33.60），ds-v3-chunk-fp8 236.45 µs；11-28 测量分别为 19.66 和 234.65 µs。来源没有解释。 |

### 2.9 关联文件

- 任务日志：`tasks/paged-kv-cache-gather-fwd/perf_opt/opt_log.md`（r3）、`tasks/paged-gather-opt/perf_opt/opt_log.md`（C1、R6、P0/P1/P2）
- 性能记录：`tasks/paged-kv-cache-gather-fwd/perf_opt/perf_records.jsonl`（r3，截至 11-26）
- 候选源码：`tasks/paged-gather-opt/perf_opt/PagedKVCacheGatherFwdOp_r0_l2clean.py`、`_r0_l2drop.py`、`_r1_slotmotion.py`、`_r6_srcver.py`、`_r7_t512.py`、`_r9_simd.py`、`_r10a_page.py`、`_r10b_page.py`、`_r11_lazyreq.py`
- 冷 A/B 数据：`tasks/perf-baseline/ab_round3/PagedKVCacheGatherFwdOp/`、`tasks/perf-baseline/ab_round4/PagedKVCacheGatherFwdOp/`、`tasks/paged-gather-opt/perf_opt/ab_l2drop/`、`ab_r6srcver/`、`ab_slotmotion/`、`ab_p0_final/`、`ab_r9_simd/`、`ab_r11_lazy/`、`p1_screen/`
- lowering / probe：`tasks/paged-gather-opt/perf_opt/lower_base|lower_simd2|lower_final/`、`probe_vcvt_map.py`、`probe_unpack4.py`
- MFU/MBU 数据：`tasks/perf-baseline/ab_round4/cold_mfu_mbu/paged/summary.json`、`tasks/paged-gather-opt/perf_opt/ab_p0_final/compare.json`
- 报告：`reports/优化方案-11算子-20261125.md`、`reports/优化结果-11算子-20261126.md`、`reports/优化第三轮-11算子-20261126.md`、`reports/第四轮-11算子-20261127.md`、`reports/MFU-MBU-落地算子-cold-20261128.md`、`reports/复盘-11算子优化-20261130.md`、`reports/复盘-第二轮-20261201.md`、`reports/收口-第二轮-20261201.md`、`reports/收口-第三轮-20261202.md`、`reports/第四轮-方向化扫描-S1-S4-20261202.md`、`reports/910B-11算子映射-20261202.md`、`reports/优化-PagedKVCacheGatherFwdOp-P0P1P2-20261203.md`、`reports/复盘-PagedKVCacheGatherFwdOp-P0-20261203.md`、`reports/算子概况与pipe占比-20261203/08-Paged-算子概况与pipe占比-20261203.md`

### 2.10 维护约定

每完成一轮优化，更新三处：2.3 的历程表、2.4 的落地汇总、第一部分的对外版。
任务日志分在两个任务目录下，新增条目时要写明放在哪一个；`perf_records.jsonl` 和本文件要同步更新。
