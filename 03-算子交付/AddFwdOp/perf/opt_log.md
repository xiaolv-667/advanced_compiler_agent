# Add 优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-02
> 当前状态：已关闭（带宽墙）。12-02 的静态审计确认广播复用已是默认实现，不再有"打开广播复用"这一候选。
> 生产 kernel：`TileOPs/src/tileops/kernels/ascend/elementwise/arithmetic.py`（md5 `66aa9e7a`，2026-12-02 核对）

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### Add 算子优化思路

**背景**：Ascend 950PR 上的逐元素加法算子，支持一个操作数按周期广播（例如偏置相加）。
优化前带宽利用率加权约 61.2%，工作集只有十几到一百多 MB，单个 case 只有 60～150 µs。

**优化思路**

1. **线程块数对齐向量核数。** 线程块数从 64 改为 56，与 Vector 核数一致，消除第二波调度。
   现有测试 case 上变化只有 −0.5%～−3.5% 且区间重叠；在 1.28 亿元素的大输入上下降 6.9%，
   但 3200 万元素时反而慢 5.3%，收益不是单调的。最终以"无回退、结构正确"落地，而不是以性能收益落地。
2. **核对广播复用是否已经生效。** 静态检查编译路径：广播向量整块搬进片上缓冲区一次，再按周期广播；
   四个测试形状都能在核内表达，没有回退到主机侧展开。结论是广播复用本来就是默认行为，不是可做的优化。
3. **先证明算子到了硬件上限。** 测量时用来驱逐缓存的那次 512 MB 写零会在 L2 留下脏行，使被测 kernel
   额外承担写回流量。用不驱逐的大输入测量，Add 的带宽是 1466 GB/s，与同一口径下的 copy 和框架自带加法
   持平（101.6% 和 100.3%）。在真正受 HBM 限制的区间，算子已经没有可挖的空间。

**结果**（每次测量前清空缓存，取 15 次中位数，只计 kernel 执行时间）

| 测试 case | 优化前（µs） | 优化后（µs） | 变化 |
|---|---:|---:|---:|
| 12 个测试 case（4 种形状 × fp16 / bf16 / fp32） | 逐 case 数值未记录 | 逐 case 数值未记录 | −0.5%～−3.5%，区间重叠 |
| 8M 元素，bf16 | 24.9 | 24.7 | −0.7% |
| 32M 元素，bf16 | 119.6 | 126.0 | +5.3% |
| 128M 元素，bf16 | 603.7 | 561.9 | −6.9% |

测试集的 12 个 case 没有达到 10% 门槛的收益；三行大输入是单独的直接探针（20 次中位数），
只测了 bf16。算力利用率加权从 0.033% 变为 0.034%，带宽利用率加权从 61.2% 变为 61.8%，基本不变。
所有改动与优化前逐位一致。

**经验**

- 测试 case 太小时，波次损失会被启动和带宽掩盖，"测不出收益"不等于"改动无意义"，但也不能写成性能收益。
- 单臂离群值会伪装成回退：一次 +51.6% 来自单独一臂的 125.5 µs，其余三臂都是 61～62 µs，要看逐臂数值和区间。
- 测量协议本身会压低带宽读数：驱逐缓存的方式会引入额外的 L2 写回，判断"是否到硬件上限"时要和 copy、框架自带算子同口径对比。
- 先确认一个优化点是不是早已默认启用，再决定是否为它开实验。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `AddFwdOp` |
| kernel | `TileOPs/src/tileops/kernels/ascend/elementwise/arithmetic.py`（`_compile()` 默认 `blocks=56, stages=2`） |
| 结构 | persistent tile kernel；三条路径：`build`（无广播 / `period` 广播）、`build_channel`（`repeat > 1` 按通道分组）、主机侧 `expand` 回退（4 个 manifest workload 均不触发） |
| 瓶颈类型 | 纯搬运，带宽墙；12-01 pipe 数据：mte2 .88–.95、mte3 .37–.81、sum 1.7–2.3 |
| 数值验收 | 逐位一致（12/12 bit-exact；回归 `test_binary_arith.py` 180 passed） |
| workload | 12 个 case：hidden-state-prefill、cnn-feat-broadcast、llama-7b-ffn、linear-bias × fp16 / bf16 / fp32 |
| 测量口径 | 冷测：512 MB L2 驱逐 + 5 warm-up + 15 次中位数，kernel-only；分母 `HBM=1.4 TB/s`；落地门槛 10% 且区间不重叠 |

### 2.2 基线（2026-11-25）

- MFU 峰值 0.056%、加权 0.033%；MBU 峰值 67.0%（hidden-state-prefill-float32）、加权 61.2%；AI 0.15，纯搬运。
- 12 个 case 的工作集为 16～135 MB，全部不超过 L2（128 MiB）的量级；冷测把这些 case 的 MBU 从热测的
  329.2%（cnn-feat-bfloat16）拉回 60.3%。
- 来源：`reports/基线数据表-11算子-20261125.md`、`reports/MFU-MBU-冷测基线-20261125.md`

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-25 | 方案 A-1 / A-2 / A-3 | `blocks` 72→56/112；`tile` 8192→16384；确认 `l2_cache_ctrl=0` | 立项 | A-1 由后续两轮实现 | 优化方案-11算子 |
| 11-26 | A-1：`blocks` 64→56（`ab_round1/AddFwdOp/ab_add.sh`、`ab_round2/add_ab.sh`） | 消除第二波 | 门禁 0.9286→0.9241 PASS；逐位一致；15 测试通过；A1/A2 vs B1/B2：fp16 −1.7%、fp32 −1.8%～−2.5%、bf16 −3.5% | no_gain，源码恢复基线 | ab_round2/STATUS、优化结果-11算子（−2.0～−3.5%） |
| 11-26/27 | R3-A1：广播/对齐的向量化路径 | — | 未做（`tile=4096/8192, stages=3` 已贴近 UB 上限，无新方向） | 列为待做 | ab_round3/STATUS、优化第三轮-11算子 |
| 11-27 | R4-9 | — | UB 上限，no_gain | hold | 第四轮-11算子、第四轮-收口 |
| 11-30 | C1：grid 64→56（`add-blocks56-opt`） | `build(..., 56, stages)`、`build_channel(..., 56, 2)` | 12/12 bit-exact；多数 case −0.5%～−3.5%（区间多重叠）；hidden-state-prefill-fp16 +51.6%（B2 单臂 125.5 µs，A1/B1/A2 为 60.9/61.3/62.3）；四臂原始结论 `any_improved=False` | 先判 no_gain，后改判落地 | add-blocks56-opt opt_log |
| 11-30 | 决策修订：按结构性正确落地 | grid = 物理核数 | 无回退；manifest 只有 60～120 µs，波次损失被掩盖 | **落地**，md5 `66aa9e7a…` | add-blocks56-opt opt_log、尾波消除-11算子 |
| 11-30 | 大 shape 探针 | 直接加载 grid64 / grid56 kernel，bf16，20 次中位数 | 8M：24.9→24.7（−0.7%）；32M：119.6→126.0（+5.3%）；128M：603.7→561.9（−6.9%） | 非单调；保留 grid56 | add-blocks56-opt opt_log |
| 11-30 | 回归 | `pytest tests/ops/test_binary_arith.py --tileops-device=npu` | 180 passed（出口门禁因时钟未达 0.85 失败，只影响计时） | 通过 | add-blocks56-opt opt_log |
| 11-30 | MFU/MBU 复测 | — | MFU 峰值 0.056→0.058%、加权 0.033→0.034%；MBU 峰值 67.0→68.8%、加权 61.2→61.8% | manifest 中性 | MFU-MBU-优化后-cold |
| 12-01 | E1：核数扫描 + A1 tile 相位 | 56/28/14 核；tile 5504 / 11008 / 8320 | 冷测总带宽与核数无关（llama-fp16 830/829/826 GB/s）；热测每核 105–120 GB/s；tile 相位全在 ±1% 内；10/10 bit-exact | 核内路径（MTE2/UB/流水深度）不是冷测瓶颈 | add-blocks56-opt opt_log |
| 12-01 | 冷测口径核对 | 三种 flush × 三种 kernel | write-flush：Add 81.26 µs / 832 GB/s；read-flush：30.01 / 2253；no-flush（n=128M）：549.39 / **1466**；`torch.add` no-flush 1461、copy 1442 | write-flush 下三种 kernel 同比例塌陷，是协议假象；Add 在 HBM 受限区已到上限 | add-blocks56-opt opt_log |
| 12-01 | tile/stages 探针（`add_tile_probe.py`，event 计时） | t16k_s2、t8k_s4 | hidden-state-prefill-float16：t16k_s2 −4.3%、t8k_s4 +2.2%；float32：+2.9% / −3.9%；cnn-feat-float16：+0.8% / +0.3%；全部 bit-exact | 均低于 10%，不落地 | add_tile_probe.log、复盘-第二轮 |
| 12-02 | `C-A-01` 广播复用审计（静态，未上卡） | 核对 `layout()` / `_compile()` / `build()` / `build_channel()` 与 4 个 manifest workload | 4/4 workload `expand=False`；linear-bias 走 `build` + `period` 广播，cnn-feat-broadcast 走 `build_channel`，两个同形 workload 不需要广播；`blocks=56` 已是默认值，无 `BCAST_ENABLED` 开关 | 判定 A\*，不再作为候选，Add 保持关闭 | Add-C-A-01审计-20261202 |
| 12-02 | 方向化扫描 | — | 主导 pipe mte2 .954；tile/blocks/stages 8192/56/2，带宽墙；不需要按尺寸分档 | 关闭 | 第四轮-方向化扫描 |

### 2.4 已落地改动汇总

| 改动 | 落地时间 | 数值 | 冷 A/B（相对原始基线） |
|---|---|---|---|
| grid 64→56（`build` 与 `build_channel` 两处） | 11-30 | 12/12 逐位；180 passed | manifest case −0.5%～−3.5%，区间重叠，无确认收益；128M 元素探针 −6.9%，32M +5.3% |

本算子只有这一项生产改动，且是以"无回退 + 结构性正确"为理由落地的，不是以 10% 收益门槛落地。
广播复用（`build` 的 `period` 分支与 `build_channel`）是迁移时就有的默认实现，不是本轮改动。

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| `C-A-01`（打开广播复用开关） | 不适用（A\*） | 950PR 代码里没有这个开关，广播复用已是默认行为 | 出现 `period > 16384` 或 `repeat` 非 64 对齐的 Add workload，触发 `expand=True` 回退时，重新评估核内广播覆盖 |
| tile 16384 / stages 2（t16k_s2） | 否决 | 最好 −4.3%，fp32 +2.9% | 低于 10%，作为 910B `GM-STATIC-EXTENT` 的参数先验保留 |
| tile 8192 / stages 4（t8k_s4） | 否决 | −3.9%～+2.2% | 同上 |
| 调整 tile 相位（5504 / 11008 / 8320） | 否决 | 全在 ±1% 噪声内 | — |
| 按核数缩放（56 / 28 / 14） | 否决 | 冷测总带宽与核数无关 | — |
| 按尺寸分档 tile / blocks / stages | 否决 | 12-02 扫描：甜点全局平坦 | — |

### 2.6 未尝试的方向

- 融合或改变布局（`ab_round3/STATUS.md` 写"保留后续大改：融合/不同布局"）：未试。
- 广播路径（`build_channel`）在 no-flush 口径下的带宽：12-01 的口径核对只测了无广播路径，
  日志明确写"广播路径未在 no-flush 下测"。
- 大 shape 探针只测了 bf16；fp32 等 dtype 的大 shape 未测。任务日志待补的"n=32M/64M 直接探针"
  只做了 bf16 的 8M / 32M / 128M。
- 910B 迁移：AIV 为 40 核，grid 需从 56 改为 40；UB 192 KB，tile 预算需重算。
  映射表把 `GM-WAVE` 标 A、`GM-CONFIG-NEG` 标 A\*、`GM-STATIC-EXTENT` 标 R。
- 与上游算子融合以减少一次全量读写（12-01 分诊表把 Add 的 R1 目标列为"字节/带宽"）：未试。

### 2.7 踩坑记录

1. **单臂离群会伪装成回退。** hidden-state-prefill-fp16 的 +51.6% 来自 B2 单臂的 125.5 µs，
   其余三臂 60.9 / 61.3 / 62.3 µs。裁决前要逐臂看数值和区间。
2. **驱逐缓存的方式会改变被测 kernel 的带宽。** `flush.zero_()` 在 L2 留下脏行，被测 kernel 每读进一行
   都要先写回一行；write-flush 下 Add、`torch.add`、copy 同比例塌陷到 0.56×～0.64×。
   按no-flush 带宽反推，被测 launch 多出约 51 MB 流量（反推值，非计数器实测）。
3. **read-flush 不是有效的冷测方法。** `flush.sum()` 只读不驱逐，结果 2253 GB/s 超过 HBM 峰值，
   说明 A/B 仍驻留 L2。
4. **探针脚本把脚本异常当成卡故障重试。** 口径核对的首次运行因解析代码的 TypeError 在 4 张卡上
   重复跑了 12 次，约 17 分钟共享卡时间；已改为脚本异常立即停止。
5. **默认参数不等于实际调用值。** `build()` 的签名默认 `blocks=72`，而 `_compile()` 实际传入 56；
   11-25 的方案表按签名写成了 `blocks=72`。改之前先确认调用链。
6. **出口门禁的时钟项失败不一定影响正确性。** 回归那次出口门禁因时钟未达 0.85 失败，
   只影响计时，180 个测试全部通过。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | 同一改动在两轮得到相反的结论 | 11-26 的 `blocks` 64→56 判为 no_gain（−1.7%～−3.5%，低于门槛，源码恢复）；11-30 的 `add-blocks56-opt` 对同一改动先判 no_gain，再以"无回退 + 结构性正确"落地。`reports/收口-11算子-20261130.md` 把它列为已落地，同时写"manifest 中性"。对外说明时需要写清楚落地理由不是性能收益。 |
| 2 | 11-26 的收益数字有两种写法 | `tasks/perf-baseline/ab_round2/STATUS.md` 写 fp16 −1.7%、fp32 −1.8%～−2.5%、bf16 −3.5%；`reports/优化结果-11算子-20261126.md` 概括为"−2.0～−3.5%"。 |
| 3 | 初始 `blocks` 值不一致 | `reports/优化方案-11算子-20261125.md` 写 `tile=8192, blocks=72, stages=2`；任务日志与 A/B 脚本写 64→56。当前源码 `build()` 签名默认值是 72，`_compile()` 传 56。11-25 时的 `_compile()` 实际传的是 64 还是 72，来源没有写明。 |
| 4 | `stages` 的写法不一致 | `tasks/perf-baseline/ab_round3/STATUS.md` 写"`tile=4096/8192, stages=3` 已贴近 248 KiB UB 上限"；`add_tile_probe.log` 的 default 组合是 8192/3 与 4096/3；`reports/第四轮-方向化扫描-S1-S4-20261202.md` 和 `Add-C-A-01审计` 写默认 `stages=2`。12-02 审计引用的 `_compile()` 代码段是 `build(..., tile, 56, stages)`，其中 `stages` 的取值来源未写明。 |
| 5 | 12 个 manifest case 的逐 case 冷 A/B 时延未记录 | 任务日志只给"多数 case −0.5%～−3.5%"和一个离群 case 的四臂数值，没有逐 case 表。对外表只能给范围。 |
| 6 | "HBM 上限"的分母问题 | no-flush 实测 1466 GB/s 对名义 1.4 TB/s 的 MBU 为 104.7%，超过 100%。11-25 的校准（copy 1441.7 GB/s）和 11-28 的校准（copy 1.436 TB/s）都说明 1.4 TB/s 分母略低于实测 copy 带宽。报告中"硬件上限"的说法是相对同口径 copy / `torch.add` 的，不是相对名义分母。 |
| 7 | 大 shape 探针的收益方向不一致 | 32M 元素 +5.3%，128M 元素 −6.9%；任务日志写"可能是噪声/流水与核数交互"，没有进一步验证。 |
| 8 | 910B 映射表的 Add 行已更新，但 11-27 的迁移清单未更新 | `reports/910B-11算子映射-20261202.md` 已把 `C-A-01` 改为 A\*；`reports/910B经验库-950PR迁移清单-20261127.md` 仍写"`C-A-01` 广播复用/开关；先审计 950PR wrapper 开关与别名"。审计已完成，该清单未回写。 |

### 2.9 关联文件

- 任务日志：`tasks/add-blocks56-opt/perf_opt/opt_log.md`
- 审计：`reports/Add-C-A-01审计-20261202.md`
- 候选源码：`tasks/add-blocks56-opt/perf_opt/AddFwdOp_r1_blocks56.py`、`tasks/add-blocks56-opt/perf_opt/arith_r1_envtile.py`
- 探针脚本与数据：`tasks/add-blocks56-opt/perf_opt/add_core_sweep.py`、`add_flush_regime.py`、`add_tile_probe.py`、`core_sweep/20261201-085735/`、`flush_regime/20261201-090138/`、`add_tile_probe.log`
- 冷 A/B 数据：`tasks/add-blocks56-opt/perf_opt/ab_blocks56/`、`tasks/perf-baseline/ab_round1/AddFwdOp/`
- MFU/MBU 数据：`tasks/perf-baseline/optimized_mfu_mbu_20261130/AddFwd*/summary.json`
- 报告：`reports/优化方案-11算子-20261125.md`、`reports/优化结果-11算子-20261126.md`、`reports/优化第三轮-11算子-20261126.md`、`reports/第四轮-11算子-20261127.md`、`reports/MFU-MBU-冷测基线-20261125.md`、`reports/复盘-11算子优化-20261130.md`、`reports/收口-11算子-20261130.md`、`reports/尾波消除-11算子-20261130.md`、`reports/MFU-MBU-优化后-cold-20261130.md`、`reports/复盘-第二轮-20261201.md`、`reports/收口-第二轮-20261201.md`、`reports/第四轮-方向化扫描-S1-S4-20261202.md`、`reports/910B-11算子映射-20261202.md`、`reports/910B利用审计-20261202.md`

### 2.10 维护约定

每完成一轮优化，更新三处：2.3 的历程表、2.4 的落地汇总、第一部分的对外版。
本算子没有 `perf_records.jsonl`；新增测量结果直接写进任务日志和本文件。
