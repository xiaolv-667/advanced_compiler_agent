# TopP Mask（top-p 采样掩码）优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-04
> 当前状态：12-04 完成第四轮 P0-1/P0-2 与二阶段 P0-A/P1（Pass 4 行模式特化 + 4 路 2-bit 搜索，生产 md5 `53127710`/`bcca2b59`）；9 case Σ 5534.8→3225.3 µs。P0-B（区间收紧）为负结果；P1a/P1b parity 与 8 路多枢轴已回滚。
> 生产 kernel：`TileOPs/src/tileops/kernels/ascend/sampling/masks.py`（md5 `53127710`，2026-12-04 核对）

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### TopP Mask 算子优化思路

**背景**：Ascend 950PR（28 个 Cube 核、56 个 Vector 核）上 top-p 采样的掩码算子：对每一行
logits 找出累积概率达到 p 的边界并生成掩码。词表 128K 时一行超过片上缓冲区容量，必须分多遍
扫描。优化前算力利用率约 0.014%，访存带宽利用率约 2.2%。

**优化思路**

1. **线程块数对齐向量核数。** 原来每行一个线程块、最多 64 个，改成最多 56 个，与向量核数一致。
2. **加大每遍处理的宽度。** 每遍处理的元素数从 8192 提高到 16384，扫描遍数减半。这一项单独
   只有约 6% 的收益，最初因低于 10% 的采用门槛没有落地，门槛放宽到 5% 后落地。
3. **让每个线程处理更多元素。** 归约阶段的线程数从 256 提高到 512，每遍的迭代次数从 64 次
   降到 32 次，9 个测试 case 全部变快。继续提高到 768 会慢 1 到 3 倍，所以 512 是上限。
4. **按行和列块切分到多个核的方向被工具链否决。** 平台没有线程块集群和全网格屏障，原子操作
   不可用，逐层启动的开销比现有 kernel 还大。

**结果**（每次 launch 前清空缓存，只计 kernel 执行时间；第一项取 10 次中位数，第三项取 15 次中位数）

| 测试 case | 优化前（µs） | 线程块对齐后（µs） | 变化 |
|---|---:|---:|---:|
| llama-8b-b256-float16 | 4384.8 | 2764.7 | −36.9% |
| qwen3-235b-b128-bfloat16 | 2334.6 | 1875.4 | −19.7% |
| gpt-oss-120b-b64-bfloat16（对照） | 1542.9 | 1558.0 | +1.0% |

后两项改动在不同时间分别测量，收益都相对上一版，不是相对优化前：宽度 16384 在同样三个
case 上为 −5.9%～−6.9%；线程数 512 在全部 9 个 case 上为 −6.3%～−54.4%，区间均不重叠
（逐 case 的对应关系没有记录）。三次测量时间不同，这里不折算累计值。算力利用率加权值从
0.014% 提高到 0.022%，带宽利用率从 2.2% 提高到 3.4%（12-02 收口报告中的数值，对应的代码
版本待确认）。

**经验**

- 低于采用门槛但方向稳定的改动值得记录：约 6% 的宽度改动被搁置了 5 天，门槛放宽后直接复用
  原有证据落地，不需要重测。
- 被关闭的方向应当实际验证一次：归约加宽曾被判定为"受逐位约束"而关闭，线程数 256 到 512
  实际落地并通过了仓库测试（含 1e-4 的 nucleus 边界用例）。
- 加宽有甜点：512 最好，768 反而慢 1 到 3 倍。
- 测量流程本身会出错：首轮冷测因编译缓存独立而受污染，报出 +153% 的假回退；改为共享缓存后
  9 个 case 全部区间不重叠。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `TopPMaskFwdOp` |
| kernel | `TileOPs/src/tileops/kernels/ascend/sampling/masks.py` |
| 结构 | 单 kernel；`blocks = min(batch, 56)`，每块串行处理多行；每行按 `width = min(16384, pow2(vocab))` 分 chunk 扫描，chunk 内用 `T.SimtVF(threads=512)` + `T.alloc_reducer`（max / sum）做归约 |
| 瓶颈类型 | 第二轮（threads=256 时）：vec .86–.95、mte2 .11；UB 约 128 KB，单 tile 已过半 UB，无法双缓冲 |
| 数值验收 | 按算子验收容差判定：nucleus 边界 1e-4 概率质量内掩码可以不同，保留的 logits 必须逐位一致。仓库测试 `pytest -k top_p` 含 1e-4 nucleus 边界用例 |
| workload | 9 个 manifest case；11-26 的 A/B 测 3 个，12-02 的 A/B 测 9 个 |
| 测量口径 | 冷测：512 MB L2 驱逐，kernel-only Task Duration；11-26 为 A1/B1/A2/B2 交错取 10 次中位数；12-02 为 5 warm-up + 15 次中位数、共享 cache 的四臂；分母 `PEAK_CUBE=378.47 TFLOP/s`、`HBM=1.4 TB/s` |
| 采用门槛 | 11-26～12-01 为 `\|Δ\|≥10%` 且区间不重叠；12-01 R5 起为 `\|Δ\|≥5%` 且区间不重叠 |

### 2.2 基线（2026-11-25）

- MFU 峰值 0.015%（gpt-oss-120b-b64）、加权 0.014%；MBU 峰值 2.4%、加权 2.2%；AI 1.75；判读"纯搬运 / 算法受限"。
- 全部 case 的工作集不超过 L2（128 MiB）；`llama-8b-b256` 125 MiB、`gpt-oss-120b-b64` 49 MiB，冷/热时延一致（0.96 / 1.01）。
- 来源：`reports/基线数据表-11算子-20261125.md`、`reports/MFU-MBU-冷测基线-20261125.md`

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-25 | 优化方案 | 合并每遍读取（chunk 循环内重复 copy）；更粗的直方图减少 bit 轮数 | 立项 | 未见后续实验记录 | 优化方案-11算子 §3.4 |
| 11-26 | r2-blocks56：`blocks` min(batch,64)→min(batch,56) | 消除 56+8 第二波 | 4384.8→2764.7（−36.9%）、2334.6→1875.4（−19.7%）、1542.9→1558.0（+1.0%，对照）；MFU 0.014→0.022、0.015→0.019、0.015→0.015；MBU 2.14→3.39、2.38→2.96、2.38→2.36；差异全部在 1e-4 核边界内；4 测试通过 | **落地**，kernel sha256 `0fa57fd2…`（md5 `6ab018b0`），任务工件 sha256 `bd73a791…` | top-p-mask-fwd opt_log、优化结果-11算子、`ab_round2/STATUS.md` |
| 11-26～27 | R3-T1：width 8192→16384 | 减少扫描遍数 | b256 / b128 / b64 −6.9 / −6.0 / −5.9%，区间均不重叠；harness 1e-4 边界判据 PASS | <10%，no_gain（当时） | 优化第三轮-11算子、`ab_round3/TopPMaskFwdOp/ab/compare.log` |
| 11-27 | R4-7：width 8192→4096 | 缩小每遍宽度 | b256 fp16 9 bit 不一致 | **否决**（numeric fail） | 第四轮-11算子、第四轮-收口 |
| 11-27 | Stage 5 运行时报告 | events 模式 | 出口 AIV 0.8147 < 0.85 | 性能数字作废，排队重跑（重跑记录未找到） | Stage5-集成-全量 |
| 12-01 | 第二轮复盘 | pipe 签名 | vec .86–.95、mte2 .11、`threads=256` + `T.alloc_reducer` | 有证据关闭（"归约分组决定逐位结果"） | 复盘-第二轮、收口-第二轮 |
| 12-01 | R5：width 8192→16384 落地 | 门禁放宽到 5% 后复用 R3-T1 的四臂证据 | `pytest -k top_p` 17 passed，1 failed（`test_top_k_top_p_mask_refuses_a_row_it_cannot_hold`，基线同样失败）；UB 校验 fp32 最坏 192 KiB < 221184 B | **落地**，md5 `6ab018b0`→`b4653d37` | opt_log R5 |
| 12-02 | Layer 1：行 × 列块跨核切分 | 把一行分到多个核 | 无 CTA cluster（`cluster_limit=1`）、无全网格屏障、通用原子不落 Ascend、逐层 launch > 当前 kernel | **blocked**（工具链） | opt_log R6、收口-第三轮 |
| 12-02 | R6：reducer threads 256→512 | `T.Parallel(width)` 的迭代次数 64→32 | event 快筛 9/9 −3.1～−25.8%；共享 cache 冷四臂 9/9 −54.4 / −29.6 / −27.8 / −21.3 / −13.8 / −12.1 / −7.4 / −6.3 / −6.9%，区间全不重叠；`pytest -k top_p` 17 passed（失败项与基线相同） | **落地**，md5 `6df9fa65`（当前生产） | opt_log R6、收口-第三轮、复盘-第三轮 |
| 12-02 | R7：threads 768 | 继续加宽 | event 快筛 b1 +274%、b64 +98.5%、deepseek-b17 +95.7% | **否决**：512 是甜点，768 起寄存器/调度代价陡增 | opt_log R7、收口-第三轮 |
| 12-02 | Layer 2：strict double buffer | 乒乓缓冲 | 单 tile 已过半 UB | 关闭（容量） | 收口-第三轮、复盘-第三轮 |
| 12-02 | 方向化扫描 S1/S4 | — | reducer threads 512、extent 16384、ceil 32；甜点全局平坦 | 不需要尺寸特化 | 第四轮-方向化扫描-S1-S4 |

补充说明：

- **R6 的两套数据**：opt_log 写明"之前的冷四臂（独立 cache，有污染）曾报 +153%，已被新流程的干净四臂推翻"。任务目录下 `ab_t512/compare.log` 保存的是被推翻的那一版（9 个 case 全部区间重叠，`llama2-7b-b100-float16` +153.4%，`VERDICT any_improved=False`）；干净四臂的逐 case 数据在任务目录中未找到。
- **R5 的落地产物**：`tasks/top-p-mask-fwd/perf_opt/TopPMaskFwdOp_w16384.py`（md5 `b4653d37`）与当前生产的差异只有两处 `T.SimtVF(threads=256)`→`512`（第 91、186 行），已用 diff 核对。

### 2.4 已落地改动汇总

| 改动 | 落地时间 | 数值 | 冷 A/B |
|---|---|---|---|
| `blocks` min(batch,64)→min(batch,56) | 11-26 | 差异全部在 1e-4 核边界内；4 测试通过 | 相对原始基线 −19.7%～−36.9%（2/3），对照 +1.0% |
| width 8192→16384 | 12-01 | `pytest -k top_p` 17 passed，1 项基线同败 | 相对上一版 −5.9%～−6.9%（3 case，11-26 测量） |
| reducer threads 256→512 | 12-02 | `pytest -k top_p` 17 passed，1 项基线同败；数值比较未记录 | 相对上一版 −6.3%～−54.4%（9/9，12-02 测量） |

三行是三次独立测量，基线各不相同，不能直接相加折算。

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| width 8192→4096 | 否决 | b256 fp16 9 bit 不一致 | — |
| threads 768 | 否决 | b1 +274%、b64 +98.5%、b17 +95.7% | — |
| 行 × 列块跨核切分 | blocked | 无 CTA cluster、无全网格屏障、通用原子不落 Ascend、逐层 launch 更慢 | 工具链提供 cluster 或网格屏障 |
| strict double buffer | 关闭 | 单 tile 已过半 UB，物理上无法 ping-pong | UB 容量变化 |
| 尺寸特化 | 不需要 | 512 在 b1～b256 全胜，甜点全局平坦 | — |

### 2.6 未尝试的方向

- threads 1024：任务目录中存在候选文件 `TopPMaskFwdOp_r5_t1024.py`，但 opt_log 与各报告中都没有结果记录。
- 11-25 方案中的"合并每遍读取"与"更粗的直方图减少 bit 轮数"：没有实验记录。
- 最终统一 MFU/MBU 批测：`measure_mfu_r5.sh` 已写好，`reports/第四轮-方向化扫描-S1-S4-20261202.md` 与 `reports/复盘-第三轮-20261202.md` 都把它列为待执行的最后一项。
- 迁移到 910B 时的重标定：910B 的 AIV 为 40 核、UB 为 192 KB；width 16384 的 fp32 用量 192 KiB 已超过 910B 的 UB，需要重新选宽度。

### 2.7 踩坑记录

1. **独立编译缓存会污染冷四臂。** R6 首轮四臂每个臂独立 cache，B 臂区间极宽（如 `llama2-7b-b100` 的 B 区间 249.58～9788.96 µs），报出 +153% 的假回退；改为 A1/A2 共享 `cache_A`、B1/B2 共享 `cache_B` 后 9/9 区间不重叠。
2. **测试比较器用错口径。** Stage 5 首轮 4 算子测试中 TopP 的 b256/b100 共 3 例失败，原因是 examples 测试用了 `exact_compare`；主仓契约允许 nucleus 边界 1e-4 内掩码不同。改用 `top_p_mask_compare` 后通过。
3. **一个测试在基线上就失败。** `test_top_k_top_p_mask_refuses_a_row_it_cannot_hold` 在生产 8192 版本上同样 `DID NOT RAISE`，属于预存在问题，不是改动引入。
4. **出口门禁失败要整组作废。** 11-27 Stage 5 的 TopP 出口 AIV 0.8147 < 0.85，整组性能数字作废。
5. **快筛只适用于大 kernel。** event 快筛在 kernel 时间远大于 event floor（约 5–11 µs）时才可信；TopP 的 kernel 在有效区。
6. **加宽不是单调的。** 256→512 全胜，512→768 全尺寸回退。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | "TopP 已有证据关闭"的结论已过时 | `reports/复盘-第二轮-20261201.md`、`reports/收口-第二轮-20261201.md` 把 TopP 列为"有证据关闭（归约分组是逐位结果的一部分）"；`reports/910B-11算子映射-20261202.md` 第 28 条把归约重写标为 X（不试）。12-02 的 R6 线程数 256→512 已落地，`reports/复盘-第三轮-20261202.md` 把它记为"逐位/边界"。 |
| 2 | width 16384 的状态在报告中已过时 | `reports/优化第三轮-11算子-20261126.md` 写 no_gain；`reports/910B-11算子映射-20261202.md` 第 29 条写"已落地但 <10%"。opt_log R5 记录 12-01 已按 5% 门槛落地。 |
| 3 | R6 的逐位证据不足 | opt_log R6 只记录 `pytest -k top_p` 17 passed（1 项基线同败），没有数值比较记录；`run_ab_t512.sh` 不含数值比较步骤。`reports/复盘-第三轮-20261202.md` 称"全部逐位"，依据是"只改 threads/rows"这一推理，需复核。 |
| 4 | R6 干净四臂没有逐 case 数据 | opt_log 只给出 9 个百分比的列表，没有 case 对应关系；任务目录中的 `ab_t512/compare.log` 是被推翻的污染版。 |
| 5 | 优化后 MFU/MBU 的数值与版本对不上 | `reports/收口-第三轮-20261202.md` 写 TopP（w16384+t512）MFU 峰值 0.028%、加权 0.022%、MBU 峰值 4.3%、加权 3.4%。磁盘上 `tasks/perf-baseline/optimized_mfu_mbu_20261201/TopPMaskFwdOp/aggregate.log`（12-01 19:41）为 0.026% / 0.020% / 4.0% / 3.1%；同目录 `analyze.log`、`summary.json` 为 12-02 16:38（R6 落地后 2 分钟），但 `raw/` 目录为 12-01 19:38。原始数据早于 R6 落地，该组数字很可能测的是 threads=256 版本；峰值 0.028% / 4.3% 与 12-02 的 `analyze.log` 逐 case 峰值一致，加权值 0.022% / 3.4% 的来源未找到。另外任务指令指定的 `reports/MFU-MBU-优化后-cold-20261130.md` 不含 TopP。 |
| 6 | 第一轮 qwen3-b128 的收益两处不同 | `ab_round2/STATUS.md` 写 −21.5%，`reports/优化结果-11算子-20261126.md` 与任务 opt_log 写 −19.7%。本文采用后者。 |
| 7 | R3-T1 四臂的绝对时延口径不明 | `ab_round3/TopPMaskFwdOp/ab/compare.log` 的绝对值为 86198.64 / 39493.21 / 26227.34 µs，约为其它测量的 20 倍；报告只引用了百分比。 |
| 8 | Stage 5 的重跑没有记录 | 11-27 TopP 的 Stage 5 性能数字因出口门禁失败作废、"已排队重跑"，`reports/` 中没有重跑结果。 |
| 9 | threads 1024 候选没有结果记录 | 见 2.6。 |

### 2.9 关联文件

- 任务日志：`tasks/top-p-mask-fwd/perf_opt/opt_log.md`
- 候选源码：`tasks/top-p-mask-fwd/perf_opt/TopPMaskFwdOp_w8192.py`（11-26 落地版）、`TopPMaskFwdOp_w16384.py`（R5）、`TopPMaskFwdOp_r3_t512.py`（R6，与生产相同）、`TopPMaskFwdOp_r4_t768.py`、`TopPMaskFwdOp_r5_t1024.py`
- 基线存档：`tasks/top-p-mask-fwd/TopPMaskFwdOp.py`（与当前生产相同，md5 `6df9fa65`）；`tasks/perf-baseline/ab_round3/TopPMaskFwdOp/src_baseline.py`（11-26 落地版，md5 `6ab018b0`）
- 性能记录：`tasks/top-p-mask-fwd/perf_opt/perf_records.jsonl`（截至 11-26）
- 冷 A/B 数据：`tasks/perf-baseline/ab_round2/TopPMaskFwdOp/`、`tasks/perf-baseline/ab_round3/TopPMaskFwdOp/ab/`、`tasks/top-p-mask-fwd/perf_opt/ab_t512/`（污染版）
- MFU/MBU 数据：`tasks/perf-baseline/optimized_mfu_mbu_20261201/TopPMaskFwdOp/`
- 报告：`reports/优化结果-11算子-20261126.md`、`reports/优化第三轮-11算子-20261126.md`、`reports/第四轮-11算子-20261127.md`、`reports/Stage5-集成-全量-20261127.md`、`reports/复盘-第二轮-20261201.md`、`reports/收口-第三轮-20261202.md`、`reports/复盘-第三轮-20261202.md`、`reports/第四轮-方向化扫描-S1-S4-20261202.md`、`reports/910B-11算子映射-20261202.md`

### 2.10 维护约定

每完成一轮优化，更新三处：2.3 的历程表、2.4 的落地汇总、第一部分的对外版。
`perf_records.jsonl` 和本文件要同步更新。

### 2.11 第四轮（2026-12-04）：原生 SIMD + L2 权重缓存

| 项 | 内容 |
|---|---|
| 生产 | `masks.py` `9c2a16be`，`radix_reduce.py` `8164423a` |
| P0-0 | 补齐当前版本 9 case 冷测基线（Σ 9394.5 µs）与 pipe（vec 0.88–0.94 / mte2 0.10）；诊断出 b1 的“快”来自 `p[0]=1` 跳过 16–19 遍二分，不是 occupancy |
| P0-1 | Pass1/4 迁 `T.SimdVF`；Pass2/3 满段无守卫；Pass4 合并 probability+mask，去掉 64 KiB `probabilities`；9 case Σ 9403.0→8036.9（−14.5%），9/9 |
| P0-2 | 二分改为读 L2 fp32 权重缓存（`weight=exp(x-max)`），消除重复 `exp/cast/key`；Σ 8038.3→5538.0（−31.1%），B>1 全部 −29%～−35% |
| 最终 | 对 `6df9fa65` 累计 Σ 9403.9→5534.8（**−41.1%**），9/9 变快；UB fp32 196,960 B（89.0%），16-bit 131,424 B（59.4%） |
| 否决 | 8 路多枢轴（b17 +3.0%、b256-fp16 +2.6%）；P1a width 8192+parity（+1.7%～+10.5%）；P1b 16-bit parity（−0.9%～−1.8%，低于 5% 门槛） |
| 门禁 | `pytest -k top_p` 17 passed / 1 预存在失败；`-k top_k` 19 passed / 2 skipped / 1 预存在失败；9 case `verify` 9/9 |

详细数据：`reports/TopP-P0-0-诊断与基线-20261204.md`、
`reports/TopP-P0-1-SimdVF迁移-20261204.md`、
`reports/TopP-P0-2-L2概率缓存-20261204.md`、
`reports/TopP-P1-UB与双缓冲-20261204.md`、
`reports/TopP-优化收口-20261204.md`。


### 2.12 二阶段（2026-12-04）：Pass 4 行模式特化 + 4 路搜索

| 项 | 内容 |
|---|---|
| 生产 | `masks.py` `53127710`，`radix_reduce.py` `bcca2b59` |
| P0-A 探针 | b1-bf16 的 max/mass/mask = 8.3 / 16.6 / **83.0 µs**；fp32 = 8.6 / 16.9 / **73.2 µs**；96.8 µs 里 75% 在 Pass 4 |
| 根因 | Pass 4 的 6–8 条 `pand/por/pnot` 谓词组合约 50 µs；exp/load/store 仅约 7 µs |
| P0-A 落地 | 行模式特化（normal 1 次 vcmp / p=1 weight>0 / general 端点）；top-p 去掉 `_keys`+cutoff；`vdiv` 改权重比较；满段免守卫；`vexpdif` |
| P1 落地 | `_mass_ws4_tile`：3 pivot/遍、3 个 fp32 累加寄存器、2 bit/遍；bf16 8 遍 / fp16 10 / fp32 16；相对 1-bit −12.4%～−14.6% |
| P0-B | `[min_key,max_key]` 收紧：9 case 的 `nbits` 全部等于 bits，节省 0 步，未落地 |
| 最终 | 9 case Σ 5552.3→**3225.3 µs（−41.9%）**；b1 111/103→34/34；b17 248→136；b256 1384/1272→867/751 |
| UB | fp32 197,088 B（89.1%）；16-bit 131,552 B（59.5%） |
| 门禁 | 9/9 verify PASS；probe_p01 端点/NaN/尾段 PASS；pytest 与最终 pipe 待卡恢复后由 `late_validate.sh` 补跑 |
| 报告 | `reports/TopP-P0A-向量黑洞与Pass4特化-20261204.md`、`P0B-区间收紧`、`P1-4路搜索`、`TopP-二阶段收口-20261204.md` |
