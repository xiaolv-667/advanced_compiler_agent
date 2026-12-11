# DSA Paged 前向优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-02
> 当前状态：已收口。12-02 落地 softmax 行分组 4→7 后生产为 `fd5e43c7`；该版本的绝对时延和 MFU/MBU 尚未补测。
> 生产 kernel：`TileOPs/src/tileops/kernels/ascend/attention/dsa_cube.py`（md5 `fd5e43c7`，2026-12-02 核对）；
> 回退路径 `attention/dsa_paged.py`（md5 `cdf1519c`，manifest 不经过）

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### DSA Paged 前向算子优化思路

**背景**：Ascend 950PR（28 个 Cube 核、56 个 Vector 核）上，带分页 KV cache 的 DSA 稀疏注意力
前向算子。它分四段执行：向量核从缓存收集并反量化 key，Cube 核算 score，向量核做 softmax，
Cube 核算 value。优化前算力利用率约 1.1%，访存带宽利用率约 1.0%，时间主要花在向量核的
收集（约 56%）和 softmax（约 34%）上，Cube 核只占约 10%。

**优化思路**

1. **线程块数对齐物理核数。** 向量段的线程块数从 64 改为 56，Cube 段从 32 改为 28，
   消除多出的一轮调度。三个测试 case 时延下降 31% 到 42%，Cube 段利用率达到 97% 到 99%。
2. **逐元素向量计算要把通道数加宽到能整除元素数。** 收集段的反量化原来每条指令只覆盖 64 个通道，
   一行 576 个元素要迭代 9 次，每次迭代都带一次线程块内同步。先加宽到 256，再改为 288（迭代 2 次），
   两步合计让三个 case 再降 22% 到 25% 和 18% 到 20%，结果逐位相同。
3. **softmax 多行合并。** 每个通道负责一行时要等 32 步串行归约，向量单元大量空等。把 4 行
   （后来 7 行）放进同一个线程块区域，每行各自的计算顺序不变，几条依赖链互相填补空闲。
   4 行下降 19% 到 25%，改成 7 行再降 5% 到 7%。
4. **减少拷贝次数、预取索引、换更轻的同步原语都没有收益。** 这些改动实测在正负 1% 以内或明显
   变慢，说明成本在指令条数，不在搬运和同步。

**结果**（每次测量前清空缓存，取 15 次中位数，只计 kernel 执行时间）

| 测试 case | 优化前（µs） | 优化后（µs） | 变化 |
|---|---:|---:|---:|
| ds-v32-32k | 10465.4 | 1923.19 | −81.6% |
| ds-v32-mtp-128k | 5257.8 | 1017.92 | −80.6% |
| ds-v32-tp2-1k | 4261.1 | 913.47 | −78.6% |

优化前取自 11-26 对提交版本的测量，优化后取自 12-01 通道数改为 288 之后的测量，两列是不同
日期的独立测量，累计值由两列折算。12-02 又落地了 softmax 7 行合并，三个 case 再降 5.3% 到 7.2%，
但这一版的绝对时延没有记录。算力利用率加权值从 1.118% 提高到 4.399%，访存带宽利用率加权值
从 1.0% 提高到 3.8%（前者来自基线表，后者来自第二轮收口，同样不是同一次测量）。

**经验**

- 先按阶段拆时间，再按流水线签名看每一段卡在哪条管线，比直接猜参数有效。
- "每条指令覆盖多少元素"是这个算子最大的杠杆。元素数除以通道数不为 1 时，先量通道宽度。
- 两个成本模型被实验推翻：同步屏障不是 softmax 的主因，拷贝次数也不是收集段的主因。
- 改常量之前先确认它被实际执行的路径读取。第一轮改了回退路径的线程块数，三个 case 都是 0%。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `DSAPagedFwdOp`（kernel_id `dsa_paged_fwd`） |
| kernel | `TileOPs/src/tileops/kernels/ascend/attention/dsa_cube.py`（复合流水：gather / scores / softmax / value）；`attention/dsa_paged.py` 为 `_scalar` 回退路径 |
| 结构 | 多 kernel：AIV gather → AIC scores → AIV softmax → AIC value；score 以 fp32 落 GM 再由 softmax 读回 |
| 瓶颈类型 | 向量/标量发射受限（gather vec .755 / sclr .167 / mte2 .141）；Cube 已到墙（`cube_util` 96.8%–98.9%） |
| 数值验收 | A/B 全程 `all_bit_exact=True`（sha256 逐位相等）。P7 查证：算子规格为 `Exact(atol=rtol=1.6e-2)`（bf16），逐位相等是本项目自己的 A/B 卫生约定 |
| workload | 3 个 manifest case：ds-v32-32k、ds-v32-mtp-128k、ds-v32-tp2-1k |
| 测量口径 | 冷测：512 MB L2 驱逐 + 5 warm-up + 15 次中位数，kernel-only；分母 `PEAK_CUBE=378.47 TFLOP/s`、`HBM=1.4 TB/s`；落地门槛单次 ≥10% 且区间不重叠（第三轮起放宽到 ≥5%） |

### 2.2 基线（2026-11-25）

- MFU 峰值 1.230%（ds-v32-32k）、加权 1.118%；MBU 峰值 1.1%（ds-v32-tp2-1k）、加权 1.0%；AI 310.7。
- 基线表注明 DSA 行"含未冻结的优化改动"（11-25 的三项，另一对话未提交），不是纯净的优化前基线。
- 纯净度最高的优化前时延是 11-26 用 `git archive` 解出的提交版本（HEAD=350d620）：
  10465.4 / 5257.8 / 4261.1 µs。该版本已含 2 个更早的 perf 提交（bca6be8、350d620），未单独拆分。
- 来源：`reports/基线数据表-11算子-20261125.md`、`reports/优化结果-11算子-20261126.md` §五

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-25 | `dsa_gather` | 每行独立缓冲 + 批量发 DMA，屏障 32→2 次/块 | 三 case −13.77% / −13.83% / −13.33%；gather 单阶段 5900→4793 µs | 落地（源码） | 优化方案-11算子 §1.0 |
| 11-25 | `dsa_softmax` | exp 只算一次；mask 与 max 合并 | −3.48% / −3.62% / −3.31% | 落地（源码） | 优化方案-11算子 §1.0 |
| 11-25 | `dsa_rope_dma` | rope 尾部 64 元素由逐元素全局读改为 DMA | −12.49% / −12.87% / −9.02% | 落地（源码） | 优化方案-11算子 §1.0 |
| 11-25 | `dsa_smtail` | softmax 尾部屏障 4→2 | −0.59% / −0.60% / −0.39% | 收益极小，已落地；证伪"屏障是主因" | 优化方案-11算子 §1.0c |
| 11-25 | `dsa_tilerows32` | tile 行数 16→32 | −0.96% / −0.88% / +41.84% | 拒绝 | 优化方案-11算子 §1.0 |
| 11-25 | 三项累计（阶段拆分） | — | whole_op 10806.8→8246.6 µs（−23.7%）；gather −34.7%、softmax −7.4% | 记录 | 优化方案-11算子 §1.0a |
| 11-26 | 复核提交版本 vs 工作区 | `git archive` HEAD=350d620 做A 臂 | 10465.4→6955.1（−33.5%）、5257.8→3503.7（−33.4%）、4261.1→2735.0（−35.8%） | 确认有效，无需回退 | 优化结果-11算子 §五 |
| 11-25 | 方案 D-1～D-6（融合 softmax 进 epilogue、Cube tile 调整） | — | 无执行记录 | 未执行 | 优化方案-11算子 §1.1；第三轮/第四轮记为"只读 / hold" |
| 11-30 | `dsa_paged._BLOCKS` 64→56 | 改回退路径常量 | 三 case 0.0%；3/3 bit-exact | 无效：manifest 走 `dsa_cube` 复合流水 | dsa-grid-opt opt_log、dsa-cube-opt C1 |
| 11-30 | `dsa_cube` grid 56/28 | `_BLOCKS` 64→56、`_CUBE_BLOCKS` 32→28 | 6973.75→4036.31（−42.1%）、3515.05→2083.01（−40.7%）、2734.32→1893.87（−30.7%）；3/3 bit-exact | **落地** `835d8739` | dsa-cube-opt opt_log C2 |
| 11-30 | 回退路径 `_BLOCKS` 64→56（结构性） | 消除回退路径尾波 | 无 manifest 影响；`test_dsa_paged.py` 4 passed | 结构性保留 `cdf1519c` | dsa-cube-opt C3 |
| 11-30 | C1 gather 整 tile 单 VF 区域（r3） | 每行一个 SimtVF 改为整 tile 一个 | 3/3 bit-exact；`any_improved=False` | no_gain | dsa-gather-opt C1 |
| 11-30 | C2 整行单 copy + 位重组（r4） | 656 B 行 3 次 copy 改 1 次，scale/rope 按字节重组 | 3/3 bit-exact；+158%～+162% | **拒绝**：逐元素 ALU 增加 | dsa-gather-opt C2 |
| 11-30 | C3 2 次 copy + 每行 4 个 scale 预解（r6） | 打包按行一次 | 3/3 bit-exact；+1.6% / +1.7% / +2.8% | no_gain | dsa-gather-opt C3 |
| 11-30 | slot 扫描探针 | slot 解析替换为常量 | 4026 vs 2614 µs，更慢 | slot 扫描不是瓶颈 | dsa-gather-opt 诊断探针 |
| 11-30 | 判定"本轮无 ≥10% 剩余杠杆" | pipe 签名 `dsa_pipe_v2` | gather 2252.8 µs（56.1%）、softmax 1387.4 µs（34.6%）；cube_util 96.8%–98.9% | 收口（当天 P1 即被推翻） | dsa-gather-opt P0 |
| 11-30 | P1 gather lane 探针 | 64 / 128 / 256 | mtp 1077.3→788.9→644.5 µs；tp2 1049.6→762.6→577.4 µs；三变体逐位 | 选 256 做四臂 | dsa-gather-opt P1 |
| 11-30 | gather `_GATHER_LANES` 64→256 | 迭代 9→3，每迭代一次 SIMT 屏障 | 4026.35→3115.32（−22.6%）、2078.69→1615.70（−22.3%）、1891.29→1423.50（−24.7%）；`all_bit_exact=True` | **落地** `c9a9d532`（日志记 12-01 落地） | dsa-gather-opt P1 结果 |
| 11-30 | P2 softmax 4 行合并（r8） | 4 行并入一个 256-lane 区域，行内顺序不变 | 3114.69→2350.93（−24.5%）、1615.80→1238.19（−23.4%）、1423.35→1148.21（−19.3%）；逐位 | **落地** `e2ecab82` | dsa-gather-opt P2 |
| 12-01 | P3 gather lane 256→288 | 576 = 2×288，迭代 3→2 | 探针 32k 1296.7→858.5（−33.8%）、mtp 616.4→407.8、tp2 578.0→339.8；冷四臂 2356.34→1923.19（−18.4%）、1239.56→1017.92（−17.9%）、1145.88→913.47（−20.3%）；逐位 | **落地** `b693f464`；MFU 加权 2.121→4.399%、MBU 1.8→3.8% | dsa-gather-opt P3 |
| 12-01 | P4 跨 tile 双缓冲（r10） | 两套 staging 预取下一 tile | gather −18.6% / −9.6% / −1.6%，折算全 op 上限 −8.3%；探针 `equal=False` | no-go | dsa-gather-opt P4 |
| 12-01 | P5(1) Index/Lens/Table 由 MTE2 预取（r11） | 整 tile 一次 64 B DMA，Table 按页缓存 | +6.3% / +7.7% / +12.9%；逐位 | **否决** | dsa-gather-opt P5 |
| 12-01 | P5(2) r12 softmax 跨行打包（保序） | combine 改为 lane 外 / 行内 | softmax −5.2% / −5.4% / −6.7%，折算全 op −1.7% / −1.8% / −2.4%；逐位 | 低于门槛，候选保留 | dsa-gather-opt P5 |
| 12-01 | P5(3) PIPE_ALL→点对点 event | — | 未投入（见 P8） | — | dsa-gather-opt P5 |
| 12-01 | P6 r13 gather 块状映射 + 2 KiB burst 预取 | 单核拥有连续 Index 段 | +42.7% / +36.1% / +42.4%，且逐位有 bug | **否决** | dsa-gather-opt P6 |
| 12-01 | P6 r13c 四处屏障收窄 | V→S 处 `PIPE_V` | softmax −36.9%～−35.6%，但 `max\|dLse\|` 27.5 | 竞态，不可用 | dsa-gather-opt P6、P7 |
| 12-01 | P7 数值门禁性质查证 | — | 业务容差 1.6e-2；r14 向量域 combine 的 `max\|dP\|` 7.6e-06 属规格内 | 记录 | dsa-gather-opt P7 |
| 12-01 | P8 r16 / r17 V→S 换 event | `asc_sync_notify/wait` | r16 −0.5% / +0.8% / −0.5%；r17 +0.3% / +0.7% / +0.6%；4 卡一致 | 无收益；撤回 P7"没有更便宜的 V→S 原语" | dsa-gather-opt P8 |
| 12-01 | P10 r16 gather 16 次 VF→1 次 | `T.Parallel(tile_rows*_EMBED)` | +7.5% / +8.3% / +9.8%（出口门禁 FAIL，方向一致）；逐位 | **拒绝** | dsa-gather-opt P10 |
| 12-01 | P11 r18 纯 SimdVF 反量化 | `vld`→`vcvt`→`vmul`→`vcvt`→`vsts` | `max\|d\|` 0.3657 / 0.3359 / 0.4143；偶数 lane 有效、奇数 lane 为 0 | **数值失败** | dsa-gather-opt P11 |
| 12-01 | P12 r19 gather 合并 VF 的 2-D 写法 | `T.Parallel(tile_rows, _EMBED)` | +7.7% / +7.9% / +10.6%；逐位 | **拒绝**，定案 | dsa-gather-opt P12 |
| 12-02 | P13 softmax rows 4→7（448 lane） | `_ROWS_MAX 4→8`，UB 预算给出 7 | event 快筛 −6.8% / −9.1% / −5.8%；冷四臂 32k −7.2%、mtp −6.3%、tp2 −5.3%，区间不重叠；逐位 | **落地** `fd5e43c7`（当前生产；按第三轮 5% 门槛） | dsa-gather-opt P13、收口-第三轮 |
| 12-02 | P14 gather lane 288→576 | 唯一能降到 1 次迭代的宽度 | 编译失败 `Literal value 4294967296 exceeds maximum of int32` | lowering 上限 | dsa-gather-opt P14 |
| 12-02 | P15 softmax rows 7→8 | 去掉 16 KB 预留，UB 用到 164 KB | event 快筛 +2.0% / +0.6% / +0.9% | KILL | dsa-gather-opt P15 |

补充说明：

- **P0 判定与 P1 的关系**：11-30 的 P0 结论是"隐藏 MTE2 上限 −7.9%、隐藏标量不可行、无 ≥10% 杠杆"，
  同一天 P1 从生成码数出"每行 9 次 `asc_syncthreads`"，用 lane 宽度拿到了 −22%～−25%。
- **P7 → P8 的撤回**：P7 按 `SetFlag`/`set_flag` 字符串计数判"event 生成码 0 处、被静默丢弃"，
  P8 发现 codegen 发出的是 `asc_sync_notify/wait`，并补做了设备验证。`ascend_pipe_barrier("PIPE_V")`
  在 codegen 中被丢弃，`"PIPE_S"` 生成的也是全栅栏。
- **P13 的绝对时延**：opt_log 只记了相对变化，没有记 `fd5e43c7` 的三 case 时延。

### 2.4 已落地改动汇总

| 改动 | 落地时间 | 数值 | 冷 A/B |
|---|---|---|---|
| gather 批量 DMA；softmax exp 复用 + 尾部屏障合并；rope 改 DMA | 11-25 | 逐位（`max\|d\|` 0） | 相对提交版本 −33.4%～−35.8%（11-26 复核） |
| `dsa_cube` grid 56 / 28 | 11-30 | 逐位 | −30.7%～−42.1%（相对上一版） |
| gather lane 64→256；softmax 4 行合并；gather lane 256→288 | 11-30～12-01 | 逐位 | 三步分别 −22.3%～−24.7%、−19.3%～−24.5%、−17.9%～−20.3% |
| softmax 行分组 4→7 | 12-02 | 逐位 | −5.3%～−7.2%（相对上一版） |
| `dsa_paged` 回退路径 `_BLOCKS` 64→56 | 11-30 | 4 passed | 无 manifest 影响 |

提交版本到 lane 288 版本的累计（两次独立测量折算）：32k −81.6%、mtp −80.6%、tp2 −78.6%。
当前生产版本 `fd5e43c7` 的绝对时延未记录。

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| gather 整行单 copy + 位重组（C2） | 否决 | +158%～+162%，逐元素打包的 ALU 开销 | — |
| gather 2 次 copy + scale 预解（C3） | 否决 | +1.6%～+2.8% | — |
| gather 整 tile 单 VF 区域（C1） | 否决 | 无收益 | — |
| Index/Lens/Table 预取（r11）、块状映射 + burst（r13） | 否决 | +6%～+43%，破坏跨核访问局部性 | — |
| gather 16 次 VF 合并为 1 次（r16 / r19） | 否决 | +7.5%～+10.6%，合并破坏逐行局部性 | — |
| 纯 SimdVF 向量化反量化（r18） | blocked | fp8 `vcvt` 的 `PART` 交织、收窄结果需 `PK_B32` 打包；数值失败 | 解决 fp8 向量转换的 layout 映射，作为独立课题 |
| gather lane 288→576 | blocked | 索引展平溢出 int32，编译失败 | 编译器修复 |
| 跨 tile 双缓冲（r10） | no-go | 全 op 上限 −8.3%；prologue 后缺 `PIPE_ALL` | — |
| V→S 栅栏换窄 event（r16 / r17） | 否决 | −0.5%～+0.8%，栅栏不在关键路径 | — |
| softmax 固定树状规约 | 否决 | 改变求和顺序，逐位不等；按 1.6e-2 容差的写法（r14）也仅 softmax −5% 量级 | — |
| softmax 跨行交错（r12） | 暂缓 | softmax −5%～−7%，全 op −1.7%～−2.4% | 改到同一循环时一并带上 |
| softmax rows 7→8 | 否决 | +0.6%～+2.0% | — |
| tile 行数 16→32 | 否决 | 一个 case +41.84% | — |
| gather→score 融合进 L1 | 未做 | 手册估 −10%～15%，无实测 | 先做单 page 探针 |

### 2.6 未尝试的方向

- gather→score 融合，省掉 dense keys 的 GM 写读（`reports/优化攻略-对照检查表-20261130.md` 标为 P0，
  `reports/910B-11算子映射-20261202.md` 建议先用 910B 的 −2.5% 校准预期）。
- softmax `index_ub` 降为 int16（`reports/收口-第三轮-20261202.md` 挂起项 1）；同一文件的第四轮扫描
  判定 int16 在 128k 上下文不安全（索引最大 131071 超出 int16）。
- 当前生产 `fd5e43c7` 的三 case 绝对时延与 MFU/MBU 复测。
- 迁移到 910B 的重标定：AIV 40 核、AIC 20 核，grid 56/28 需改为 40/20；gather 288 lane、softmax 448 lane
  需重新扫。来源：`reports/910B-11算子映射-20261202.md`。

### 2.7 踩坑记录

1. **改常量前先确认调用链。** `dsa_paged._BLOCKS` 只被 `_scalar` 回退路径读取，manifest 走
   `dsa_cube` 复合流水，改完三个 case 都是 0.0%。
2. **探针首个变体不可信。** gather lane 探针的首块测量出现 60.7 ms（真实 1–2 ms），
   后续加末位复测。正式四臂复测正常。
3. **出口门禁 FAIL 时绝对值不能进报告。** P10 的四臂出口门禁 FAIL，只用了三 case 方向一致的相对值否决。
4. **按符号名数生成码会数错。** P7 数 `SetFlag` 得 0 处，实际 codegen 发出 `asc_sync_notify`。
   核对生成码要按 lowering 后的实际名字。
5. **`ascend_pipe_barrier("PIPE_V")` 被静默丢弃，`"PIPE_S"` 生成的也是全栅栏。**
   V→S 的可见性只能靠 `PIPE_ALL` 或 `set_flag/wait_flag("V_S")`。
6. **删掉栅栏得到的加速是竞态。** r13c 的 −37% 伴随 `Lse` 偏差 27.5，用 event 保留依赖后收益消失。
7. **UB 侧 copy 尺寸必须 32 B 对齐。** 656 B 触发 507035，544 B 合法。
8. **BAK 必须等于当前生产。** 第三轮又发现旧 BAK（含 DSA），先同步再跑。
9. **两个早期成本模型都被证伪。** 11-25 推测屏障是 softmax 主因，砍掉 2 次屏障只有 0.5%；
   11-30 推测 copy 条数是 gather 主因，减少 copy 反而更慢。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | 基线表的 DSA 行不是纯净优化前基线 | `reports/基线数据表-11算子-20261125.md` 注明 DSA 行含未提交的优化改动；`reports/优化方案-11算子-20261125.md` 记录同一晚做了 `dsa_gather` / `dsa_softmax` / `dsa_rope_dma`。基线 MFU 1.118% 对应的源码状态待确认。 |
| 2 | DSA 优化后 MFU/MBU 有两组数 | 指定的 `reports/MFU-MBU-优化后-cold-20261130.md` 给出 MFU 峰值 2.407% / 加权 2.120%、MBU 峰值 1.9% / 加权 1.8%，对应 grid 56/28 之后；`reports/收口-第二轮-20261201.md` 给出 5.031% / 4.399%、3.9% / 3.8%，对应 lane 288 之后。12-02 的 rows=7 版本没有 MFU/MBU 记录。 |
| 3 | `收口-第二轮` 内部的版本与时延对不上 | 落地表写生产 md5 `b693f464`（lane 288 版），同文 §6 生产状态写 `dsa_cube.py c9a9d532`（lane 256 版）；同文单 case 时延 3117.2 / 1616.8 / 1424.4 µs 与 `tasks/perf-baseline/optimized_mfu_mbu_20261201/DSAPagedFwdOp/analyze.log` 一致，都是 lane 256 版本的时延，而加权 MFU 4.399% 的时间比与 lane 288 版本相符。 |
| 4 | 11-30 "无剩余杠杆"的结论已过时 | `reports/复盘-11算子优化-20261130.md` §8 写"本轮不再继续 gather/softmax，最后一个未试杠杆是 softmax 多行合并"；`reports/收口-11算子-20261130.md` §7 写"唯一可能的下一步是纯 SimdVF 向量化反量化，`dsa_cube.py` 保持 `835d8739`"。此后 opt_log 的 P1/P2/P3 落地三项，P11 的 SimdVF 尝试数值失败。 |
| 5 | softmax 多行合并被报告写成"未做" | `reports/复盘-第二轮-20261201.md` 待办与 `收口-11算子` 挂起项都写"DSA softmax 多行合并（未做）"，opt_log P2 已于 11-30～12-01 落地（`e2ecab82`）。 |
| 6 | 910B 映射的否决理由已变 | `reports/910B-11算子映射-20261202.md` 把归约重写标为 X，理由是"softmax 归约顺序受 bit-exact 约束"。opt_log P7 查证逐位相等是本项目的 A/B 约定，业务容差是 1.6e-2。不过按容差口径的 r14 实测也只有 softmax −5% 量级。 |
| 7 | 落地门槛在第三轮变了 | 前两轮是 ≥10%，`reports/收口-第三轮-20261202.md` 写明本轮放宽到 ≥5%。rows 4→7 的 −5.3%～−7.2% 按 10% 门槛不会落地。 |
| 8 | "rows 再提高需要 int16"的说法与 P15 不一致 | `收口-第三轮` 挂起项 1 说 rows 再提高需把 `index_ub` 转 int16；opt_log P15 去掉 16 KB 预留后 8 行可编译，实测 +0.6%～+2.0% 后 KILL。 |
| 9 | 当前生产版本的记录缺口 | `fd5e43c7` 的三 case 绝对时延未记录；`tasks/dsa-cube-opt/perf_opt/perf_records.jsonl` 只到 11-30 的 grid 版本；`dsa-gather-opt` 没有 `perf_records.jsonl`。 |
| 10 | 11-25 两个累计值不同 | `优化方案` 用阶段拆分得到 whole_op −23.7%，`优化结果` 用 A/B 得到 −33.4%～−35.8%，后者注明"报告里的 −23.7% 是保守值"。两者口径不同。 |
| 11 | 阶段占比有多个版本 | 11-25 阶段拆分：gather 56.0% / softmax 36.9%；11-30 阶段拆分：56.0% / 34.3%；pipe 签名：56.1% / 34.6%；`tasks/dsa-gather-opt/DESIGN.md`：56.0% / 34.3% / Cube 9.7%；`收口-11算子` §3：Cube 5.6% + 4.1%。 |
| 12 | DSA 引用了不存在的知识库条目 | `reports/910B利用审计-20261202.md` 指出 DSA opt_log 引用的 `CONST-dyn-row-gather` 实际不存在。 |
| 13 | lane 256 的落地日期 | opt_log 标题写"2026-11-30 21:34 A/B，12-01 落地"，`收口-11算子-20261130`（11-30 20:19 成文）不含此项，`复盘-第二轮` 列为 12-01 落地。 |

### 2.9 关联文件

- 任务日志：`tasks/dsa-gather-opt/perf_opt/opt_log.md`（主要）、`tasks/dsa-cube-opt/perf_opt/opt_log.md`、
  `tasks/dsa-grid-opt/perf_opt/opt_log.md`
- 候选源码：`tasks/dsa-gather-opt/perf_opt/DSAPagedFwdOp_r3_*.py` 至 `r22_*.py`、
  `tasks/dsa-cube-opt/perf_opt/DSAPagedFwdOp_r2_grid56_28.py`、`tasks/dsa-grid-opt/perf_opt/DSAPagedFwdOp_r1_blocks56.py`
- 基线存档：`tasks/dsa-cube-opt/perf_opt/DSAPagedFwdOp.py`（grid 前的 A 臂）
- 性能记录：`tasks/dsa-cube-opt/perf_opt/perf_records.jsonl`（截至 11-30）
- 冷 A/B 数据：`tasks/dsa-cube-opt/perf_opt/ab_grid56_28/`、`tasks/dsa-gather-opt/perf_opt/ab_lane256/`、
  `ab_lane288/`、`ab_softrows2/`、`ab_r16onevf/`、`ab_r19twoD/`
- 探针与生成码：`tasks/dsa-gather-opt/perf_opt/dump_gather_source.py`、`gather_lane_probe.py`、
  `softmax_probe.py`、`LANE_WIDTH.md`
- MFU/MBU 数据：`tasks/perf-baseline/optimized_mfu_mbu_20261130/DSAPagedFwdOp/`、
  `tasks/perf-baseline/optimized_mfu_mbu_20261201/DSAPagedFwdOp/`
- pipe 签名：`tasks/perf-baseline/raw_align_v2/dsa_pipe_v2/`、`dsa_pipe_v3`、`dsa_pipe_v4`
- 报告：`reports/基线数据表-11算子-20261125.md`、`reports/优化方案-11算子-20261125.md`、
  `reports/优化进展-20261125.md`、`reports/优化结果-11算子-20261126.md`、
  `reports/收口-11算子-20261130.md`、`reports/MFU-MBU-优化后-cold-20261130.md`、
  `reports/尾波消除-11算子-20261130.md`、`reports/收口-第二轮-20261201.md`、
  `reports/收口-第三轮-20261202.md`、`reports/第四轮-方向化扫描-S1-S4-20261202.md`、
  `reports/910B-11算子映射-20261202.md`

### 2.10 维护约定

每完成一轮优化，更新三处：2.3 的历程表、2.4 的落地汇总、第一部分的对外版。
`perf_records.jsonl` 和本文件要同步更新。落地后用 `md5sum` 核对生产文件，并把当前版本的绝对时延写进 opt_log。
