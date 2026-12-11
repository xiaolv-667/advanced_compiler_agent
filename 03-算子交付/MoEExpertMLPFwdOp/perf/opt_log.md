# MoE Expert MLP 优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-02
> 当前状态：已关闭（有证据关闭：Cube 占 86% 且利用率 99.4%）。12-02 落地的收尾线程数改动之后，MFU/MBU 与 `perf_records` 尚未重测。
> 生产 kernel：`TileOPs/src/tileops/kernels/ascend/moe/grouped_gemm.py`（md5 `76663020`，2026-12-02 核对）

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### MoE Expert MLP 算子优化思路

**背景**：Ascend 950PR 上的 MoE 专家层前向算子，由两次分组矩阵乘（Cube 核）、激活和
重排组成。优化前算力利用率加权约 16.4%，访存带宽利用率加权约 54.7%，算力和带宽都没有饱和。

**优化思路**

1. **先修正对行方向分块的认识。** kernel 会把 M、N 方向的尾块收窄到有效行，所以行方向分块越大，
   分块数越少，每组权重被重复读取的次数越少。decode 专用的小分块（16、32、64 行）实测没有收益
   甚至变慢；最终把一种布局路径的行分块从 128 提到 256（另一种按行布局保持 128），prefill 收益明显。
2. **线程块数与 Cube 核数一致。** 分组矩阵乘的线程块数从 32 改为 28，消除 4 个块的第二波调度，
   decode 和 prefill 都有两位数的收益。
3. **补上 K 方向 192 的分块。** gpt-oss 的 K=2880 形状此前没有合法的分块选择，补上后 gpt-oss 的
   decode 和 prefill 分别下降 36.0% 和 27.8%。
4. **加宽收尾阶段的向量线程数。** 收尾阶段（读元数据、加偏置、写回）的线程数从 64 提到 512，
   gpt-oss prefill 下降约 21%，小尺寸不亏；提到 1024 没有进一步收益。

**结果**（每次测量前清空缓存，取 15 次中位数，只计 kernel 执行时间）

| 测试 case | 优化前（µs） | 优化后（µs） | 变化 |
|---|---:|---:|---:|
| qwen3-235b-decode fp16 / bf16 | 4994.62 / 4998.28 | 3853.51 / 3852.97 | −22.8% / −22.9% |
| qwen3-235b-prefill fp16 / bf16 | 11381.88 / 11385.08 | 6892.60 / 6889.22 | −39.4% / −39.5% |
| ds-v3-decode fp16 / bf16 | 21150.04 / 21099.24 | 15661.84 / 15665.63 | −25.9% / −25.8% |
| ds-v3-prefill fp16 / bf16 | 30168.44 / 30188.39 | 21592.41 / 21592.07 | −28.4% / −28.5% |
| gpt-oss-120b-decode bf16 | 6472.46 | 4720.75 | −27.1% |
| gpt-oss-120b-prefill bf16 | 12218.05 | 9860.40 | −19.3% |
| gpt-oss-20b-prefill bf16 | 3012.69 | 2506.19 | −16.8% |

表中"优化前"取自 11-28 的冷 A/B 基线臂，"优化后"取自 11-30 落地版本的冷 A/B 候选臂，两次测量
各自独立。gpt-oss-120b 的 decode 和 prefill 两行不含第 3 条的收益：若从 11-26 的原始基线
（10093.5 µs / 16900.6 µs）折算，累计约为 −53.2% / −41.7%。第 4 条的收益（gpt-oss prefill
再降 21.1%，decode −0.9%）是相对上表"优化后"版本的独立测量，日志没有记录绝对时延。
算力利用率加权从 16.370% 提高到 25.244%，带宽利用率加权从 54.7% 提高到 84.3%（11-30 测量，
不含第 4 条）。所有改动与优化前逐位一致。

**经验**

- 行方向分块"越小越省"的直觉是错的，关键在于先弄清尾块是否会被收窄。
- 共享卡上长时间的大矩阵乘冷测容易超时，先用少量代表 case 筛选，再跑全量，失败时只补跑失败的那一臂。
- 收尾阶段曾被估算为"上限 4%～5%，不值得做"，实测把线程数加到 512 后大尺寸收益 21%，估算的上限应复核。
- 同一个分块参数不能无差别套用到所有布局：256 行在按行布局下会跨越专家对齐块，导致回退。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `MoEExpertMLPFwdOp`（composite，叶子为 grouped GEMM） |
| kernel | `TileOPs/src/tileops/kernels/ascend/moe/grouped_gemm.py` |
| 结构 | up / down 两次 grouped GEMM 走 Cube，加激活与 permute；epilogue 走 Vector（SimtVF，`_LANES=512`） |
| 瓶颈类型 | 11-25 判为中间区（AI 80.9）；12-01 pipe 数据：Cube 占 86%、`cube_util` 99.4%，AIV 仅 14% |
| 数值验收 | 全程逐位一致（`all_bit_exact=True`），未放宽容差 |
| workload | 11 个 manifest case（qwen3-235b、ds-v3、gpt-oss-120b、gpt-oss-20b） |
| 测量口径 | 冷测：512 MB L2 驱逐 + 5 warm-up + 15 次中位数，kernel-only；分母 `PEAK_CUBE=378.47 TFLOP/s`、`HBM=1.4 TB/s`；落地门槛 10% 且区间不重叠（12-01 起放宽到 5%） |

### 2.2 基线（2026-11-25）

- MFU 峰值 28.849%、加权 16.370%；MBU 峰值 76.7%（ds-v3-decode）、加权 54.7%；AI 80.9，中间区。
- MBU 峰值是 11 个算子里最高的；11/11 case 工作集超过 L2。
- 来源：`reports/基线数据表-11算子-20261125.md`、`reports/优化进展-20261125.md`

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-25 | `moe_tilem`（grouped GEMM 单算子） | `tile_m` 128→16 | B/A = 1.0035（慢 0.3%） | 假设错误 | 优化进展-11算子 |
| 11-25 | `moe_stages`（同 case） | `stages` 2→4 | B/A = 0.9964 | 噪声 | 优化进展-11算子 |
| 11-26 | `tile_k` 候选加入 192（k=2880） | `_tile_plan` 候选列表加 192 | gpt-oss-120b-decode 10093.5→6464.1（−36.0%，MFU 0.334→0.521，MBU 45.12→70.45）；prefill 16900.6→12209.5（−27.8%）；qwen3 decode 对照 +0.0% | **落地**，sha256 `8209b3f1…`（md5 `ed72853e…`） | 优化结果-11算子 |
| 11-26 | `_tile_plan` 加 320 | — | decode −8.6%、prefill −5.7%；数值 3/3 逐位 | no_gain，低于门槛且不如 192 | 优化第三轮-11算子 |
| 11-26 | `_tile_plan` 加 288 | 288 不是 64 的倍数 | plan 未变 | no-op | 优化第三轮-11算子 |
| 11-27 | R4-1：decode `tile_m=16` | `per_expert < 128` 时 `tile_m=16` | qwen decode +62.3%（MBU 70.08→43.18）、ds decode +9.9%、gpt decode +0.7%；数值逐位 | **否决** | 第四轮-11算子、ab_round4/STATUS |
| 11-27 | per-expert 分布统计（纯 CPU） | 统计 m-tile 放大 | decode 的 tile 取整放大 300%～5446%，但作者注明缩小 tile 不减少权重字节 | 为 R4-1 提供假设，后被实测证伪 | MoE-per-expert分布-20261127 |
| 11-28 | C1：decode 专用 `tile_m`，下界 16 | `clamp(next_pow2(ceil(rows/experts)),16,128)` | 数值 9 case 逐位；B1 在 `empty_cache()` 处 `Vector core execution timed out`（507034），候选臂 0 条记录 | **blocked**（设备 fault，无性能结论） | opt_log C1 |
| 11-28 | C2：下界抬到 64 | decode 128→64 | 11 case +0.3%～+2.0%（qwen decode +2.0/+1.8），prefill ±0.4% | no_gain，拒绝 | opt_log C2 |
| 11-28 | C3：`tile_m=256` | M tile 更少，权重读取更少 | 筛选：qwen prefill −17.9%；全量四臂：qwen prefill fp16/bf16 −17.6%（MBU 33.69→40.91，区间不重叠），ds prefill −3.9/−4.0%，其余 −0.1%～−0.9% | 达到门禁；按用户指示先不自动落地 | opt_log C3 |
| 11-30 | r4：`tile_m=256` 限 psum 路径 + r5：`_BLOCKS` 32→28 | `tile_m = 128 if per_row else 256`；grid 对齐 28 个 Cube 核 | 11 case −16.8%～−39.5%（见 Final 表） | **落地**，md5 `885a4738…` | opt_log Final、复盘-11算子优化 |
| 11-30 | MFU/MBU 复测 | — | MFU 峰值 28.849→47.455%、加权 16.370→25.244%；MBU 峰值 76.7→154.5%、加权 54.7→84.3% | MBU 峰值 >100% 是 roofline 按"权重只读一次"计字节所致 | MFU-MBU-优化后-cold |
| 12-01 | epilogue lane 64→256（估算） | — | 估算上限约 4～5%，未上卡 | 关闭（后被 12-02 实测推翻） | 复盘-第二轮 |
| 12-02 | R6：epilogue `_LANES` 64→512 | 每 lane 的迭代数与屏障数下降 | 快筛 gpt-oss prefill −22.2%；冷四臂 gpt-oss prefill −21.1%（MBU 47.5→60.2），decode −0.9%，qwen3 −1.8%，区间不重叠；逐位；smoke 38 passed / 1 预存在失败 / 8 skipped | **落地**，md5 `76663020`（当前生产） | opt_log R6、收口-第三轮 |
| 12-02 | R7：`_LANES` 512→1024 | — | event 快筛 −0.1 / +0.0 / −0.6% | KILL，512 是甜点 | opt_log R7 |
| 12-02 | `tile_k=320` 复查 | — | 当前生产下 `no legal tile shape` | 关闭 | 收口-第三轮 |

补充说明：

- **C3 的全量 A/B 两次被 507034 超时打断**（B1 在 bf16 prefill 的 PREPASS、B2 在 17:42），当时卡 2/3 被他人
  进程占满。B2 于 11-28 20:22 补跑成功后才出 `ab_compare VERDICT any_improved=True`。
- **r4/r5 的分工**：Final 表的 baseline 取自 `ab_tilem256` 的 A 臂（即 `ed72853e`），final 取自
  `ab_inc_blocks28` 的 B 臂。单独 `grid 28` 的增量，复盘给出 decode −22%～−27%、prefill −17%～−28%。
- **R6 的三个 case 没有写明具体 workload**：日志只写"gpt-oss prefill / gpt-oss decode / qwen3"，
  无法判断 prefill 指 120b 还是 20b。

### 2.4 已落地改动汇总

| 改动 | 落地时间 | 数值 | 冷 A/B（相对同段基线） |
|---|---|---|---|
| `tile_k` 候选加 192（k=2880） | 11-26 | 逐位 | gpt-oss-120b decode −36.0%、prefill −27.8% |
| `tile_m` 256（仅 psum 路径）+ `_BLOCKS` 28 | 11-30 | 11/11 逐位 | 11 case −16.8%～−39.5%；单独 `tile_m=256` 对 qwen prefill −17.6% |
| epilogue `_LANES` 512 | 12-02 | 逐位 | gpt-oss prefill −21.1%、decode −0.9%、qwen3 −1.8% |

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| decode 专用小 `tile_m`（16/32/64） | 否决 | 16 行在 R4-1 实测 +0.7%～+62.3%，64 行 +0.3%～+2.0%；decode 由每组权重搬运主导，缩小 tile 不减少权重读取 | 权重读取能跨 tile 复用（例如权重常驻 L1）之后 |
| `tile_m=256` 用于 per_row（aligned）布局 | 否决 | 256 会跨越 expert 对齐块，3 个 round-trip 测试回退 | 布局对齐方式改变 |
| `tile_k` 320 / 288 | 否决 / no-op | 320 低于门槛且不如 192，当前生产下无合法 tile；288 不是 64 的倍数 | — |
| `stages` 2→4 | 否决 | B/A = 0.9964，噪声 | — |
| epilogue `_LANES` 1024 | 否决 | 快筛 −0.1%～−0.6%，余下时间在 scalar pipe（0.54）与 Cube | — |
| 纯 AIV（`GM-PURE-AIV`） | 不适用 | Cube 利用率 99.4%，是瓶颈 | — |

### 2.6 未尝试的方向

- 权重常驻 L1 / 权重复用（910B `GM-WEIGHT-RESIDENT` 先验 −93.4%）：映射表标为高优先探针，950PR 未试；
  当前靠 L2 复用，需先测命中率。
- 激活融进 up-GEMM 的 epilogue、post-permute 融进 down-GEMM 的读入（11-25 方案 E-1 / E-2）：未试。
- epilogue 的标量索引向量化（12-02 方向扫描 B2，epilogue scalar 占比 0.54）：跨算子方向，未试。
- MoE 其它 AIV 阶段的线程数加宽（12-02 复盘列为扫尾项）：未试。
- R6 之后的 MFU/MBU 复测与 `perf_records` 补录：`perf_records.jsonl` 最后一批记录为 11-30 的 r5。
- `gemm/grouped._CONFIGS` blocks=32 的尾波：非本算子 manifest 形状，挂起。
- 910B 迁移时的重标定：AIC 为 20 核，`_BLOCKS` 需从 28 改为 20；UB 192 KB。映射表把 `GM-TILE`、`GM-WAVE` 标 A，`GM-WEIGHT-RESIDENT` 标 R。

### 2.7 踩坑记录

1. **分块模型要先验证。** 11-25 的 `moe_tilem`、11-27 的 CPU 统计和 R4-1 都基于"小 tile 减少 M 维填充"
   的假设，三次实测全部证伪。真正起作用的是"M/N 尾块收窄，大 tile 减少权重读取"。
2. **共享卡上的 507034 超时。** C1 的 tile_m=16/32 在 B1 触发设备 fault，随后 A2 卡死 8 分钟以上，
   整轮计时作废；C3 的 B1、B2 各超时一次。可行做法是"任一臂失败即中止，空闲卡补跑单臂"。
   单 case 冒烟应先在独占且 Health=OK 的卡上做。
3. **候选不能无差别套用到所有布局。** 256 行在 per_row 布局下回退，最终用
   `tile_m = 128 if per_row else 256` 限定到 psum 路径。
4. **BAK 必须等于当前生产。** 12-02 复盘记录 MoE 的 A/B 脚本 BAK 是旧版，跑之前先同步。
5. **两次独立测量的基线含义不同。** Final 表的 A 臂已含 11-26 的 `tile_k=192`，不是 11-25 的原始基线
   （见 2.8 第 3 条）。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | "epilogue lane 上限 4%～5%"的结论已过时 | `reports/复盘-第二轮-20261201.md`、`reports/收口-第二轮-20261201.md`、`tasks/perf-baseline/PENDING.md`（12-01）把 MoE 列为"有证据关闭，epilogue lane 64→256 上限约 4～5%"。12-02 的 R6 实测 64→512 在 gpt-oss prefill 上 −21.1% 并已落地。 |
| 2 | 第三轮的 MFU/MBU 没有刷新 | `reports/收口-第三轮-20261202.md` 明确写 MoE 的 MFU/MBU "留到最终统一批测"，命令列出但未执行。当前可用的最新值仍是 11-30 的（不含 R6）。 |
| 3 | Final 表的 baseline 不是 11-25 原始基线 | `reports/复盘-11算子优化-20261130.md`、`reports/收口-11算子-20261130.md` 写 MoE "冷 A/B（vs 原始基线）−16.8%～−39.5%"。但 opt_log Final 表的 baseline 列对 gpt-oss-120b decode/prefill 是 6472.46 / 12218.05 µs，而 11-26 报告的同 case 基线是 10093.5 / 16900.6 µs。`perf_records.jsonl` 中 A 臂的 artifact sha256 `8209b3f1…` 与 11-26 "落地 kernel" 的 sha256 相同，说明 A 臂已含 `tile_k=192`。按两次独立测量折算，gpt-oss-120b decode/prefill 相对 11-26 基线约为 −53.2% / −41.7%（折算值，非同段测量）。 |
| 4 | 生产版本被写成"baseline" | `reports/源码审计-20261127.md` 写 MoE 生产 md5 与 baseline 一致（`ed72853e…`），`reports/第四轮-收口-20261127.md` 写"MoE `grouped_gemm.py`：`ed72853e…`"列在"其他 kernel 与各自 baseline 一致"之下。实际 `ed72853e` 已含 11-26 的 `tile_k=192` 改动，此处的"baseline"指第三轮开始时的快照。 |
| 5 | 11-26 的 kept 状态自相矛盾 | `reports/优化结果-11算子-20261126.md` 对 `tile_k=192` 写"kept / ⏸ 正式化暂缓"，同文件 §六又把它列为落地 kernel。是否做过 Stage 4 正式化未记录。 |
| 6 | R6 的 case 与绝对时延未记录 | opt_log R6 只写"gpt-oss prefill / decode / qwen3"，没有 workload 全名，也没有绝对 µs；`复盘-第三轮`、`收口-第三轮` 同样只给百分比。 |
| 7 | MBU 峰值超过 100% | 11-30 的 MBU 峰值 154.5% 来自 roofline 按"权重理想读一次"计字节，报告建议看加权值 84.3%。对外引用时需要说明。 |
| 8 | md5 记录方式不统一 | 11-26 报告用 sha256（`8209b3f1…`），11-27 审计和 11-28 日志用 md5（`ed72853e…`），两者指同一版本但无法直接比对；本文件按 `perf_records.jsonl` 的 artifact sha256 与报告 §6.1 的对应关系认定。 |

### 2.9 关联文件

- 任务日志：`tasks/moe-expert-mlp-opt/perf_opt/opt_log.md`
- 性能记录：`tasks/moe-expert-mlp-opt/perf_opt/perf_records.jsonl`（截至 11-30，r5）
- 候选源码：`tasks/moe-expert-mlp-opt/perf_opt/MoEExpertMLPFwdOp_r0_tilem.py` ～ `_r7_t1024.py`
- 冷 A/B 数据：`tasks/moe-expert-mlp-opt/perf_opt/ab_tilem/`、`ab_tilem64/`、`ab_tilem256/`、`ab_blocks28/`、`ab_inc_blocks28/`、`ab320_r5/`
- 早期 A/B 台账：`tasks/perf-baseline/ab_round3/MoEExpertMLPFwdOp/`、`tasks/perf-baseline/ab_round4/MoEExpertMLPFwdOp/`
- MFU/MBU 数据：`tasks/perf-baseline/optimized_mfu_mbu_20261130/MoEExpertMLP*/summary.json`
- 报告：`reports/优化方案-11算子-20261125.md`、`reports/优化进展-20261125.md`、`reports/优化结果-11算子-20261126.md`、`reports/优化第三轮-11算子-20261126.md`、`reports/MoE-per-expert分布-20261127.md`、`reports/第四轮-11算子-20261127.md`、`reports/复盘-11算子优化-20261130.md`、`reports/MFU-MBU-优化后-cold-20261130.md`、`reports/复盘-第二轮-20261201.md`、`reports/收口-第三轮-20261202.md`、`reports/第四轮-方向化扫描-S1-S4-20261202.md`、`reports/910B-11算子映射-20261202.md`

### 2.10 维护约定

每完成一轮优化，更新三处：2.3 的历程表、2.4 的落地汇总、第一部分的对外版。
`perf_records.jsonl` 和本文件要同步更新；最终统一批测完成后，把 2.2 与 2.3 的 MFU/MBU 行更新为含 R6 的数值。
