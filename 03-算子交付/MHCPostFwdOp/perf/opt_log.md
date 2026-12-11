# MHCPost 前向优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-02
> 当前状态：**Kernel 内部已关闭**（有证据的负结果，两轮共 5 个候选均未达到采用门槛）；**Host/launch 层已落地 A2 fast-path（2026-12-03）**。生产 kernel 自迁移以来没有改动。
> 生产 kernel：`TileOPs/src/tileops/kernels/ascend/sequence_modeling/mhc_post.py`（md5 `b476a6af`，2026-12-02 核对）

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### MHCPost 前向算子优化思路

**背景**：Ascend 950PR（28 个 Cube 核、56 个 Vector 核）上的 MHCPost 前向算子，计算是
逐元素的 `out = h_post * x_layer_out + x_res`，隐层宽度 1280、1920、2560 三种。
单个 case 的数据量只有几十 KB，kernel 执行时间约 1.4～1.8 µs。
优化前算力利用率约 0.01%，访存带宽利用率约 4%～8%，属于典型的延迟主导型小算子。

**优化思路**

1. **先分解 kernel 内部的时间去向。** 按 pipe 利用率拆分（隐层 1280）：标量指令发射
   0.451 µs，占 44%；数据搬入搬出合计 0.455 µs，占 45%；向量计算只有 0.101 µs。
   时间花在指令发射和小块搬运的固定延迟上，不在计算本身。
2. **增加并行度没有用。** 把线程块数从不超过 16 个扩展到 32～48 个，每个线程块处理
   一段连续的通道。三个 case 的变化在 +0.1% 到 −0.7% 之间，结果与优化前逐位相同。
3. **减少指令数受到数值约束。** 把中间量改用 bf16 可以把向量指令数减少 69%，但两次舍入
   使 hidden-2560 的误差达到 0.0625，超出该算子 1e-2 的容差，不能采用。循环展开则因
   编译器栈溢出失败，并且本来也不减少指令数。
4. **减少搬运没有空间。** 三次拷贝已经合并为一次等待；每块 5 KB 的搬运时间是小块
   DMA 的固定延迟，不是带宽问题，合并块又会降低并行度。

**结果**（每次测量前清空缓存，取中位数，只计 kernel 执行时间）

| 测试 case | 优化前（µs） | 2D 切分候选（µs） | 变化 |
|---|---:|---:|---:|
| hidden-1280 | 1.69 | 1.69 | +0.1% |
| hidden-1920 | 1.84 | 1.84 | +0.1% |
| hidden-2560 | 1.68 | 1.66 | −0.7% |

上表是唯一做了完整冷 A/B 的候选。没有任何改动落地，生产 kernel 与优化前相同，
算力利用率和带宽利用率维持优化前的水平（未重测）。

**经验**

- 1～2 µs 的算子，kernel 内部的时间由指令发射和固定延迟决定，kernel 内优化没有 10% 以上
  的空间。要缩短它，只能减少 kernel 启动次数（并入上游算子）或者增大批量。
- "启动开销占 85%～99%"是用事件计时得到的结论；只计 kernel 执行时间时，看到的是
  标量指令占 44%。两种口径要说清楚，小算子的判断必须用 kernel 执行时间。
- 被数值约束挡住的路线要留下重开条件：如果将来允许单次舍入的 bf16 乘加，或者放宽容差，
  指令压缩的路线可以重新评估。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `MHCPostFwdOp` |
| kernel | `TileOPs/src/tileops/kernels/ascend/sequence_modeling/mhc_post.py` |
| 结构 | 单 kernel，逐元素 `out = h_post * x_layer_out + x_res`；grid = `batch * n_expand`（manifest 下为 4/8/16），flat grid；每块处理整行 `c_x`（1280/1920/2560），即 20/30/40 个 64 宽向量 tile |
| 瓶颈类型 | latency-bound。event 口径：固定开销占 84.8–99.2%；kernel-only pipe 口径：标量 44%、mte2+mte3 45% |
| 数值验收 | 逐位一致（A/B `bytes_equal`）。bf16 候选另按 `atol=rtol=1e-2` 判定，hidden-2560 `tol_pass=False` |
| workload | 3 个 case：hidden-1280 / hidden-1920 / hidden-2560 |
| 测量口径 | 冷测：512 MB L2 驱逐 + 5 warm-up + 15 次中位数，kernel-only；A1/B1/A2/B2 交错；分母 `PEAK_CUBE=378.47 TFLOP/s`、`HBM=1.4 TB/s` |
| 采用门槛 | `|Δ|≥10%` 且区间不重叠 |

### 2.2 基线（2026-11-25）

- MFU 峰值 0.014%（hidden-2560）、加权 0.007%；MBU 峰值 8.2%（hidden-2560）、加权 4.4%；AI 0.44。
- 判读：latency 型，1.4–1.6 µs。
- 来源：`reports/基线数据表-11算子-20261125.md`

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-25 | 方案 3.1：直接出 B4 上限证明 | 不做 kernel 调优；收益只能来自减少 launch（并入上游）或增大 batch | 立项 | "kernel 内没有可调对象" | 优化方案-11算子 §3.1 |
| 11-26 | 第一轮 | — | 1.37 / 1.48 / 1.60 µs，固定开销占 84.8–99.2% | B4（launch 主导），负结果保留 | 优化结果-11算子 §四 |
| 11-26 | 第三轮 | 无新实验 | 1.37–1.60 µs，launch 占 85–99% | no_gain/B4；"除非 API/融合变化，否则关闭" | 优化第三轮-11算子 |
| 11-27 | R4-10 | — | launch 85–99% | hold | 第四轮-11算子、第四轮-收口 |
| 11-30 | 尾波审计 | grid = `batch*n_expand`（flat），≤16 块 | 单波，无尾波 | 既有，无需改动 | 尾波消除-11算子 |
| 11-28 | launch floor 探针 | `tools/probe_launch_950pr.py`，event 口径，100 次 | `MHCPostFwdOp` 1 block：median 122.010 / min 95.157 / max 289.551 µs；`torch.add` 1 元素 median 11.432 µs | event 时间含 launch/同步，不能当 kernel-only Task Duration | 950PR-launch-floor |
| 11-30 | C1：c_x 2D 切分 | grid `B*n`（≤16）扩到 `B*n*s`；split 1280→10（40 块）、1920→6（48 块）、2560→2（32 块） | 数值 3/3 bit-exact，门禁 PASS；opt_log 冷 A/B（"正确 baseline 重跑"）：+0.1 / +0.1 / −0.7%；存档 `ab_csplit/compare.log`：+21.1 / +27.0 / +8.2%，区间重叠 | **no_gain，不落地**；生产保持 `b476a6af` | opt_log C1、复盘-11算子 §8、收口-11算子 §2 |
| 12-01 | P1：pipe 签名 | `raw_align_v2/mhcpost_pipe_v2`，hidden-1280 | aiv_time 1.02 µs：vec 0.101、scalar **0.451（44%）**、mte2 0.201、mte3 0.254；Duration 1.325 µs。生成码：3 条 DMA 已合并为一次 `MTE2→V` 等待；循环 40 次，每迭代 8 条向量指令 + 1 次 `asc_create_mask_b16` | 标量 issue 成本约 17 cycles/迭代，"标量墙"；减少指令数是唯一杠杆 | opt_log P1 |
| 12-01 | r3_unroll | `range(tiles)` → `T.unroll(tiles)` | hidden-2560 编译失败：`total stack object size (6688) exceeded vf stack size (6144)`；即使成功指令数也不变（40×8），预期 <5% | **无效**，不再重试 | opt_log R1 |
| 12-01 | r4_bf16 | bf16 域 128 lane，去掉 3 次 vcvt | 指令 40×8 → 20×5（−69%）；同 VF 内 store→load 未排序，读到上一次的值 | 实现错误，废弃 | opt_log R1 |
| 12-01 | r6_bf16bar | r4 + 两个 VF 之间 `PIPE_ALL` | `max\|d\|` 0.0312 / 0.0625 / 0.0312；hidden-2560 `tol_pass=False` | **数值出规格，拒绝** | opt_log R1 |
| 12-01 | R2：访存 | mte2+mte3 = 0.455 µs（45%），copy/compute 两级流水 | 无新增可用杠杆：DMA 已合并；每块 5 KiB，mte2 0.20 / mte3 0.25 µs 是单次小 DMA 固定延迟；MBU ~1%；2D 切分已证伪并行度 | **no_gain（证据关闭）** | opt_log R2 |
| 12-01 | 第二轮收口 | — | 1.3–1.5 µs/launch | 有证据关闭，不落地 | 复盘-第二轮 §2、收口-第二轮 §3/§6 |
| 12-02 | 910B 映射 | `C-B-01` pure AIV 判据 / `GM-FIXED-OVERHEAD` / `GM-WAVE` | 判定 R / R / X（不适用） | 迁移时先测 launch floor，不要按计算优化 | 910B-11算子映射 #33–35 |

补充说明：

- **"launch 主导"的口径**：84.8–99.2% 和 85–99% 均为 event 口径（`优化结果`、`优化第三轮`）。
  12-01 的 kernel-only pipe 分解显示最大单项是标量 44%，opt_log 据此把结论从"launch-bound"
  改为"标量墙"，同时确认"逐位 + 1e-2 容差下没有 ≥10% 的杠杆"。
- **C1 的冷 A/B 有两套数字**：opt_log 表（1.69/1.84/1.68 对 1.69/1.84/1.66）与存档
  `ab_csplit/compare.log`（两次 attempt 均为候选更慢、区间重叠）不一致，见 2.8 第 1 条。
  两套数字的结论相同，都是 no_gain。

### 2.4 已落地改动汇总

无。生产 kernel 自 11-25 迁移以来没有改动，md5 `b476a6af`（2026-12-02 核对），
与 `tasks/mhcpost-2d-opt/MHCPostFwdOp.py`（BAK）、opt_log 和 `收口-第二轮` §6 的记录一致。

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| c_x 2D 切分（C1） | no_gain | kernel 时间由 launch/短 kernel 主导；grid 扩到 40/48/32 换不来时间 | kernel 时间变为 body 主导且线程块数欠订（例如 batch 大幅增大） |
| 循环展开（r3_unroll） | 无效 | VF 栈溢出（6688 > 6144），且向量指令数不变 | 编译器放宽 VF 栈上限，同时指令数能被展开消除 |
| bf16 128 lane（r6_bf16bar） | 数值拒绝 | 两处舍入使 hidden-2560 `max\|d\|` 0.0625，超 `atol=rtol=1e-2` | 允许更宽容差，或改用单次舍入的 bf16 FMA（已有 r6 骨架） |
| r4_bf16 | 实现错误 | 同 VF 内 store→load 未排序 | 加排序后即 r6，见上一行 |
| 减少指令数 / 减少循环控制 / 合并 DMA（R1 三路线） | 关闭 | 逐位前提下没有可用的指令压缩；DMA 已合并为一次等待 | 同 bf16 路线的条件 |
| 访存流水（R2） | no_gain | 单次小 DMA 的固定延迟，MBU ~1%，不是带宽；没有可减少的字节，也没有可增加的并行 | 数据量增大到带宽成为瓶颈 |
| 910B `GM-WAVE` | 不适用 | launch-bound，grid 不是瓶颈 | — |

### 2.6 未尝试的方向

- launch/图下沉：把 MHCPost 并入上游算子以减少 kernel 启动次数（`优化方案` §3.1、opt_log C1 的机制结论都指向这里，但没有立项）。
- 增大 batch：`batch*n_expand` 超过 56 后并行度才可能成为瓶颈，未测。
- `C-B-01` pure AIV 判据（`launch_gap/TaskDur > 15–20%` 且 Cube 空闲）在 950PR 上的复核（`910B-11算子映射` #33 标 R）。
- `perf_opt/MHCPostFwdOp_r5_vmuls.py` 文件存在，但 opt_log 中没有对应记录，内容与结果未知。
- 910B 迁移后的 launch floor 测量（`910B-11算子映射` #34，910B 无数据）。

### 2.7 踩坑记录

1. **event 时间不能当 kernel 时间。** `MHCPostFwdOp` 1 block 的 event 时间是 122 µs 量级，
   包含 launch、同步和 op 自身工作；kernel-only Task Duration 只有 1～2 µs。小算子的"慢"必须用
   kernel-only 判断（`950PR-launch-floor`）。
2. **"launch 占 85–99%"只是 event 口径的结论。** 用 kernel-only 的 pipe 分解后，最大单项变成标量 44%。
   写结论时要注明口径。
3. **1～2 µs 的 kernel 测量离散度大。** A 臂的 dispersion 为 0.13～0.32，B 臂为 0.42～0.54
   （`ab_csplit/*.summary.json`），区间容易重叠，±0.1% 级别的差异不能当收益。
4. **共享卡争用会导致门禁失败。** C1 的 A/B 脚本两次在卡 0 拿不到门禁读数、在卡 2 得到 attain 0.058，
   都自动重试到卡 3 才通过（`ab_csplit/retry.log`）；失败尝试的计时不采用。
5. **同一 VF 内 store 后立刻 load 不会自动排序。** r4_bf16 因此读到上一次的值，需要显式 `PIPE_ALL`。
6. **`T.unroll` 会触发编译器全展开。** 40 次展开使 VF 栈对象达到 6688 B，超过 6144 B 上限。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | C1 冷 A/B 有两套数字 | opt_log C1 结果表写"冷 A/B（正确 baseline 重跑）"：base 1.69 / 1.84 / 1.68 µs，cand 1.69 / 1.84 / 1.66 µs，Δ +0.1 / +0.1 / −0.7%。存档 `tasks/mhcpost-2d-opt/perf_opt/ab_csplit/compare.log`（11-30 18:22，最后一次 attempt）为：base 1.36 / 1.46 / 1.61 µs，cand 1.65 / 1.85 / 1.74 µs，Δ +21.1 / +27.0 / +8.2%，区间重叠；前一次 attempt（18:08）也是 `any_improved=False`。两套数字的结论都是 no_gain，但 opt_log 表的原始数据在存档中没有找到。 |
| 2 | 报告引用的是哪一套数字 | `复盘-11算子优化` §8、`收口-11算子` §2 写"±0.1%～−0.7%（launch-bound）"，与 opt_log 表一致，与存档 compare.log 不一致。 |
| 3 | 绝对时延有多个说法 | `基线数据表` 1.4–1.6 µs；`优化结果` 1.37 / 1.48 / 1.60 µs；`复盘-第二轮`、`收口-第二轮` 1.3–1.5 µs/launch；opt_log C1 表 1.69 / 1.84 / 1.68 µs；pipe 签名的 Duration 1.325 µs。不同批次、不同口径的值，没有一个被指定为"当前值"。对外版写的是 1.4～1.8 µs 的范围。 |
| 4 | 优化方案中的量级疑为笔误 | `优化方案-11算子` §3.1 标题写"AI 0.44，16–22 µs"，其他所有来源都是 1～2 µs。 |
| 5 | 数据量说法不同 | `优化方案` §3.1 写"数据 18–184 KB"；opt_log R2 写"数据量 23–184 KiB"。 |
| 6 | case 数不同 | `基线数据表` 记 3 个 case（hidden-1280/1920/2560）；`算子迁移结项` 写"✅ 4/4"。 |
| 7 | 关闭理由前后不同 | `收口-第二轮`（12-01）写 MHCPost"1.3–1.5 µs/launch，launch-bound"并列入有证据关闭；同日 opt_log 的最终理由是"标量墙确认，但逐位 + 1e-2 容差下没有 ≥10% 的杠杆"。`reports/` 中没有 R1/R2 五个候选的记录。 |
| 8 | r5 没有记录 | `perf_opt/MHCPostFwdOp_r5_vmuls.py` 存在（12-01 16:19），opt_log 的变体表只有 r3、r4、r6。 |
| 9 | "launch 85–99%"的来源未写明口径 | `优化结果`、`优化第三轮`、`第四轮` 都直接写"固定开销占 84.8–99.2%"或"launch 占 85–99%"，没有注明是 event 口径；只有 opt_log P1 指出"此前 launch 85–99% 是 event 口径"。 |
| 10 | 优化后 MFU/MBU 未重测 | `MFU-MBU-优化后-cold-20261130.md` 没有 MHCPost 条目。由于没有改动落地，基线值仍适用，但没有文件明确说明这一点。 |
| 11 | 910B 的 `C-B-01` 判据未在 950PR 复核 | `910B-11算子映射` #33 建议"用 C-B-01 判据复核是否值得 pure AIV / 固定开销优化"，目前没有复核记录。 |

### 2.9 关联文件

- 任务日志：`tasks/mhcpost-2d-opt/perf_opt/opt_log.md`
- 任务设计：`tasks/mhcpost-2d-opt/DESIGN.md`
- 候选源码：`tasks/mhcpost-2d-opt/perf_opt/MHCPostFwdOp_r1_csplit.py`、`_r3_unroll.py`、`_r4_bf16.py`、`_r5_vmuls.py`、`_r6_bf16bar.py`
- 基线存档：`tasks/mhcpost-2d-opt/MHCPostFwdOp.py`（md5 `b476a6af`，与生产相同）
- 冷 A/B 数据：`tasks/mhcpost-2d-opt/perf_opt/ab_csplit/`（11-30，含 `compare.log`、`retry.log`、`num_diff.json`）；
  `tasks/mhcpost-2d-opt/perf_opt/ab_r3unroll/`（12-01，仅数值阶段，`NUM B rc=1` 即编译失败）
- 报告：`reports/基线数据表-11算子-20261125.md`、`reports/优化方案-11算子-20261125.md`、
  `reports/优化结果-11算子-20261126.md`、`reports/优化第三轮-11算子-20261126.md`、
  `reports/第四轮-收口-20261127.md`、`reports/950PR-launch-floor-20261128.md`、
  `reports/复盘-11算子优化-20261130.md`、`reports/收口-11算子-20261130.md`、
  `reports/尾波消除-11算子-20261130.md`、`reports/复盘-第二轮-20261201.md`、
  `reports/收口-第二轮-20261201.md`、`reports/910B-11算子映射-20261202.md`、
  `reports/910B利用审计-20261202.md`、`reports/算子迁移结项-20261125.md`

### 2.10 维护约定

本算子的 **kernel 内部**已关闭；Host/launch 层已有 A2 fast-path（2026-12-03）。只有在 2.5 所列的重开条件成立时（容差放宽、允许单次舍入的 bf16 乘加、
batch 规模变化、迁移到 910B）才重新打开，并在 2.3 追加条目、同步更新第一部分的对外版。
若重新做冷 A/B，把 `compare.log` 的数字同步写进 opt_log，避免再出现两套数字。


---

## 2026-12-03 A2 Host fast-path（kernel 内部仍关闭）

- 问题：完整 `op(...)` 端到端 event 60–79 µs（11-28 采集 95–120），其中 Host enqueue 44.8–46.6 µs；kernel-only 仅 1.33–1.60 µs。
- 拆解：通用 `Op.__call__` 校验/记录约 29 µs（63%），`mhc.py` 包装 5.5 µs，TileLang JIT 5.1–6.9 µs，kernel 1.2 µs。
- 方案 A2：`MHCPostFwdOp` 首次完整校验后，对同一组真实、连续、同 dtype/device 的 NPU 张量直接调用缓存的 `kernel._run.torch_function`；shape/dtype/device 变化、非连续、空张量、编译态、诊断读取均回慢路径。kernel 零改动。
- 结果：Host 44.8–46.6 → 9.5–10.9 µs（CPU 争用偶发 ~16）；端到端 event 60–79 → 16.7–25.1 µs（安静 16.7–17.1）；kernel-only 与 MFU/MBU 不变（加权 0.007466% / 4.5428%）。
- 回归：MHCPost 4/4、fast-path 5/5、roofline/signature 87、roofline oracle 30、compile-boundary mhc-post 2。
- 详细报告：`reports/MHCPost-A2-FastPath-20261203.md`；概况与 pipe：`reports/算子概况与pipe占比-20261203/06-MHCPost-算子概况与pipe占比-20261203.md`。
- Kernel 内部仍按原结论关闭：整行 r8 FMA 8→7 条、逐位一致，但冷 A/B −1.7%/−0.6%/+1.8%，未过 15% 门禁。
