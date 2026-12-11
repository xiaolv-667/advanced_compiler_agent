# DeltaNet Chunk 反向优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-04
> 当前状态：已落地三轮线程数加宽（64→128→256→512）。12-03/04 新增三阶段 split + 双 AIV + B3（S2/S3 全 `T.SimdVF`）路径，B3 相对 legacy **10.9×–11.3×**（16k 1009.6 µs）；**第三轮 P2 已把默认实现切换为 `IMPL=split`（B3A+B3B 默认开启）**，`IMPL=legacy` 为回滚路径。
> **12-04 新增：`DK=DV=128`（`deltanet-1.3b-train`）由 split 的独立 wide kernel 打通**，bf16 worst 1.98e-3 / fp16 2.44e-4，冷测 73.73 µs、MFU 4.90%；64×64 编译产物逐字节不变，legacy 仍拒绝 128。
> split 64 路径 8/8 逐位相等；B3 的 `dq/dv` 逐位相等、`dk` 1 ulp、`dbeta` ≤4.9e-4，manifest autograd 9/9（含 128）。
> 生产 kernel：`deltanet_bwd.py`（md5 `8b9d2dbf`）；三阶段调度 `deltanet_bwd_split.py`（`e7191302`）、64 双 AIV 子 kernel `deltanet_bwd_dual.py`（`278528b2`）、128 wide kernel `deltanet_bwd_wide.py`（`5f5bf7a4`）

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### DeltaNet Chunk 反向算子优化思路

**背景**：Ascend 950PR（28 个 Cube 核、56 个 Vector 核）上的 DeltaNet 反向算子（chunk 形式，
head 维 64×64）。单个 kernel 内含 23 处矩阵乘和 120 处拷贝，片上缓冲区占用 97.5%。
优化前算力利用率约 0.22%，访存带宽利用率约 0.8%，两者都极低，说明瓶颈既不在矩阵乘，
也不在内存带宽，而在 Vector 核内的循环和同步。

**优化思路**

1. **先确认瓶颈类型，再决定动什么。** 算力和带宽利用率同时很低，说明调整 tile 大小
   这类针对矩阵乘或搬运的手段无效；问题在 Vector 核内部的串行循环。
2. **加宽 Vector 核内的线程数。** 每个线程处理一个元素，线程数从 64 提高到 128、256、512，
   循环迭代次数和线程同步次数随之减半。元素到线程的对应关系不影响任何一次运算，
   所以结果与优化前逐位相同。
3. **在收益归零前停下。** 线程数提高到 1024 后，寄存器和调度开销超过了循环次数减少带来
   的好处，时延反而增加 0.3%～0.8%，因此 512 是这个算子的上限。
4. **其余方向受硬件或正确性约束，暂不可行。** 把 V、DK 的 tile 切到 32 或 16 宽被 Cube 核
   的 64 宽限制拒绝；合并 16 个全局内存中转区需要跨线程块同步，风险高，没有尝试。

**结果**（每次测量前清空缓存，取中位数，只计 kernel 执行时间）

| 测试 case | 优化前（µs） | 线程 128（µs） | 线程 256（µs） | 变化 |
|---|---:|---:|---:|---:|
| train-2k-float16 | 2172.7 | 1687.3 | 1506.06 | 相对优化前 −30.7%（折算） |
| train-8k-bfloat16 | 8668.3 | 6735.5 | 6007.18 | 相对优化前 −30.7%（折算） |
| train-16k-float16 | 17344.4 | 13474.9 | 12013.90 | 相对优化前 −30.7%（折算） |
| train-2k-bfloat16 | 未测 | 1688.12 | 1506.10 | 相对线程 128 −10.8% |
| train-4k-float16 | 未测 | 3376.64 | 3009.38 | 相对线程 128 −10.9% |
| train-4k-bfloat16 | 未测 | 3382.36 | 3009.59 | 相对线程 128 −11.0% |
| train-8k-float16 | 未测 | 6735.28 | 6006.49 | 相对线程 128 −10.8% |
| train-16k-bfloat16 | 未测 | 13500.95 | 12013.79 | 相对线程 128 −11.0% |

"折算"表示该值由两次独立测量相乘得到（线程 64 对 128 一次，128 对 256 一次），不是同一批测量。
后一步覆盖全部 8 个 case，降幅 10.8%～11.0%，区间不重叠。第三步（256 对 512）在 train-2k、
train-8k、train-16k 上再降 6.0%～6.2%，低于项目采用的 10% 门槛，只做了部分 case 的数值比较，
完整的回归测试还没有做。
算力利用率（加权）从 0.221% 提高到 0.284%（线程 128），再到 0.319%（线程 256），之后未重测。
所有落地的改动都与优化前逐位相同。

**经验**

- 算力和带宽利用率同时很低，是"瓶颈在核内循环"的信号；这种情况下调 tile 没有用。
- 逐元素运算加宽线程数是安全的：只改变元素到线程的分配，不改变任何一次运算。
- 收益逐级递减：64 到 128 降 22.3%，128 到 256 降约 11%，256 到 512 降约 6%，1024 转为变慢。
  每加宽一倍，循环次数减半，但固定开销不变。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `DeltaNetChunkBwdOp` |
| kernel | `TileOPs/src/tileops/kernels/ascend/linear_attention/deltanet_bwd.py` |
| 结构 | 单 kernel，Cube 与 Vector 混合（MIX 核）；23 处 gemm、120 处 copy；16 个独立的 GM 暂存区（XG1..XG16）；UB 计费 215536 B / 221184 B（97.5%） |
| 服务形状 | 仅 `dim_k = dim_v = chunk = 64`；`dim_k=dim_v=128` 被 `plan()` 明确拒绝 |
| 瓶颈类型 | 第二轮 pipe 读数：MIX 核 vec .863、cube 28.5%、scalar .006（`复盘-第二轮`）；基线判读为"瓶颈在标量/同步/UB" |
| 数值验收 | 逐位一致（A/B 同一组输入比较 `dq/dk/dv/dbeta`，`max|d|=0`）；autograd 参考因已知 S0 缺陷未作为 oracle |
| workload | 主仓 manifest 9 个；可服务 9 个（8 个 64×64 + 1 个 128×128，128 走 split wide） |
| 测量口径 | 冷测，kernel-only。第一轮（11-26）：每 launch 前驱逐 L2，10 次中位数；第二轮起（12-01）：512 MB L2 驱逐 + 5 warm-up + 15 次中位数。分母 `PEAK_CUBE=378.47 TFLOP/s`、`HBM=1.4 TB/s` |
| 采用门槛 | `|Δ|≥10%` 且区间不重叠（12-02 的 R6 低于此门槛，见 2.8 第 1 条） |

### 2.2 基线（2026-11-25）

- MFU 峰值 0.222%（train-16k-bf16）、加权 0.221%；MBU 峰值 0.8%（train-2k）、加权 0.8%；AI 71.9。
- 判读：算力与带宽都远未饱和，瓶颈在标量/同步/UB；128×128 当时为 refusal（12-04 已由 split wide 打通）。补测 8/9 workload，
  门禁 0.9396 → 0.9342。
- 来源：`reports/基线数据表-11算子-20261125.md`

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-25 | 方案 N-1 / N-2 / N-3 | N-1 合并 16 个 staging 区；N-2 先测 MBU 定性；N-3 释放 UB（降中间量精度） | 立项 | 正确顺序是 N-2 → 再决定；N-1 同步风险高，N-3 会动数值 | 优化方案-11算子 §1.4 |
| 11-25 | N-2 结论 | 基线 MBU 判读 | MFU 0.22% / MBU 0.8% | 瓶颈不在搬运，tile 参数不是杠杆 | 基线数据表-11算子 |
| 11-26 | r1：threads 64→128 | SimtVF 线程数翻倍，不改变任何逐元素运算 | train-2k-f16 2172.7→1687.3、train-8k-bf16 8668.3→6735.5、train-16k-f16 17344.4→13474.9，均 −22.3%；单 case MFU 0.221→0.284、MBU 0.83→1.07 | **落地**，sha256 `b08f1d1e…`；逐位 `maxabs=0.0`（2 个 case） | opt_log 候选表、优化结果-11算子 |
| 11-26 | 第三轮 | 无新实验 | — | 保留 Stage 4 DONE | 优化第三轮-11算子 |
| 11-27 | R4-8：V/DK 切片 | `plan(64,64,32/16)` | `plan` 返回 None，Cube 64 宽 tile 不允许 32/16 | **blocked** | 第四轮-11算子、第四轮-收口 |
| 11-27 | Stage 5 集成 | 接入 examples `TileOPs` | `py_compile` 通过，32 tests collected，CPU 自检四个输出 finite | 代码集成完成；msprof 运行因卡不可用未做 | Stage5-集成-GLA-DeltaNetBwd |
| 11-30 | 尾波审计 | grid = `min(works,28)` | 28 核，无尾波 | 既有，无需改动 | 尾波消除-11算子 |
| 11-30 | N-1 | 合并 staging 区 | 未做 | 明确挂起（同步/标量，UB 97.5%） | 收口-11算子 §5 |
| 12-01 | lanes256：`threads=min(128,2ck)` → `min(256,4ck)` | 线程数再加倍 | 8/8 case −10.8%～−11.0%，区间全不重叠；MFU 加权 0.284→0.319%（峰值 0.285→0.320%）；MBU 加权 1.1→1.2%（峰值 1.1→1.2%） | **落地**，md5 `8ed6b272`；`all_bit_exact=True`；`test_deltanet.py` 38 failed / 5 passed，失败集合与 baseline 相同 | ab_lanes256/compare.log、收口-第二轮 §1/§5 |
| 12-02 | R6：threads 256→512 快筛 | `min(512, 8*ck)`，event 口径 | train-8k-bfloat16 −8.7%、train-16k-bfloat16 −4.2% | 判 GO，进入冷测 | opt_log R6 |
| 12-02 | R6：threads 256→512 落地 | 子集冷四臂（2k 对照 / 8k / 16k，共享 cache） | −6.2 / −6.0 / −6.2%，区间全不重叠；数值 train-2k-bfloat16 单 case `all_bit_exact=True`（A/B dump sha 相同） | **落地**，md5 `51b2ecb1`（当前生产）；低于 10% 门槛，按用户要求不做全 8 case / 全量回归 | opt_log R6 |
| 12-02 | R7：threads 512→1024 | `min(1024, 16*ck)` | event 快筛 2k/8k/16k：+0.8 / +0.4 / +0.3% | **KILL**：512 是甜点 | opt_log R7 |
| 12-03 | 三阶段 split + 双 AIV | S1 并行 / S2 串行 dS / S3 并行；`T.MixedKernel(sids=2)`；`L0C→UB` 直连；删 16 个 XG、73 个 `PIPE_ALL` | 2k–16k **4.56×–4.80×**；8/8 逐位相等；UB 28.12/28.25/98.06 KiB | **保留**（`IMPL=split, DUAL=1`） | DeltaNetBwd-Tier3-StageA/StageBC |
| 12-03 | B2：去 G13/G06t/VF17 | `transpose_A=True`；`dk += beta·tk` 在 UB 内完成 | 2k–16k **275/534/1056/2100 µs**，相对 split −10.7%；`dk` 1 ulp，autograd 8/8 | **保留**（`B2=1`），默认仍 legacy | DeltaNetBwd-Round2-StageAB |
| 12-03 | 阶段 A / B1 | S2 瘦身 / 纯 SimtVF 融合 | 16k +2.3% / S3 +2.0% | **回滚**（负收益） | DeltaNetBwd-Round2-StageAB |
| 12-03 | B3-a：S2 SimdVF | 5 个 SimtVF 改 SimdVF；cast 用 `vcvt+vdintlv` | 2k–16k 再 −7.7%～−8.5%；S2 570→393 µs（16k）；8/8 逐位相等 | **保留**（`B3A=1`） | DeltaNetBwd-Round2-StageAB |
| 12-04 | P1-a：S2 `Mt@do` 预取 | 下一 chunk 的 `Mt@do` 提前到当前 `dS` 更新窗口 | S2 0.1521→0.2065 ms（+35.8%）；SimdVF 边界同步，预取变串行 | **回滚**（`S2PF=0`） | DeltaNetBwd-Round3-P0P1c |
| 12-04 | P1-b Step 1：S3 VF 融合 | 相邻 SimdVF 合并（17→12） | 逐位相等；S3 0.2011→0.2013 ms；同步 69→68 | **不采用**（`B3BF=0`，仅实验） | DeltaNetBwd-Round3-P0P1c |
| 12-04 | P1-c：S1 SimdVF | S1 3 个 SimtVF 改 SimdVF | 8 case ≤0.4%，区间全重叠；S1 受 `aic_mte2=0.511` 限制 | **不采用**（`S1S=0`） | DeltaNetBwd-Round3-P0P1c |
| 12-04 | P2：默认切换 | `IMPL` 默认 legacy→split；B3A/B3B 默认 1 | 最终 2k/4k/8k/16k **129.5/251.5/509.7/1009.6 µs**；10.90×–11.31×；8/8 autograd | **保留** | DeltaNetBwd-Round3-P0P1c |
| 12-04 | 128×128 wide | 新增 `deltanet_bwd_wide.py`；NBK=NBV=2、64×64 tile、fp32 跨 tile 累加 | bf16 worst 1.98e-3、fp16 2.44e-4；冷测 **73.73 µs**、MFU **4.90%**、MBU **14.74%**；S1/S2/S3=25.9/17.0/30.7 µs | **保留**（split 默认） | DeltaNetBwd-128-Wide |
| 12-04 | 清理实验开关 | 删除 `B3BF`/`S2PF`/`S1S` 及 `_stage1_dual_simd`/`_stage3_dual_b3f`/`_stage2_dual_simd_pf` | 64 编译产物 md5 不变 | **保留** | DeltaNetBwd-128-Wide |
| 12-04 | B3-b：S3 全量 SimdVF | 20 个 VF 改 SimdVF；6 级 `vcadd` rowsum；mask `vci+vcmps+vsel` | 2k–16k **130/250/509/1008 µs**；S3 1329→412 µs（16k）；dk 1 ulp、dbeta ≤4.9e-4；autograd 8/8 | **保留**（`B3B=1`） | DeltaNetBwd-Round2-StageAB |

逐 case 的 8 case 冷 A/B（12-01 lanes256，`tasks/deltanet-chunk-bwd/perf_opt/ab_lanes256/compare.log`）：

| case | base µs（threads 128） | cand µs（threads 256） | Δ | 区间重叠 |
|---|---:|---:|---:|---|
| train-2k-float16 | 1688.28 | 1506.06 | −10.8% | no |
| train-2k-bfloat16 | 1688.12 | 1506.10 | −10.8% | no |
| train-4k-float16 | 3376.64 | 3009.38 | −10.9% | no |
| train-4k-bfloat16 | 3382.36 | 3009.59 | −11.0% | no |
| train-8k-float16 | 6735.28 | 6006.49 | −10.8% | no |
| train-8k-bfloat16 | 6737.33 | 6007.18 | −10.8% | no |
| train-16k-float16 | 13473.35 | 12013.90 | −10.8% | no |
| train-16k-bfloat16 | 13500.95 | 12013.79 | −11.0% | no |

补充说明：

- **为什么线程数是杠杆**：`T.Parallel(n)` 在 `threads=T` 下展开为 `ceil(n/T)` 次迭代，每次一条向量
  指令加一条 SIMT 线程屏障；逐元素 pass 的元素→lane 映射不影响算术，加宽逐位安全
  （`收口-第二轮` §4）。DeltaNet 的 pipe 读数是 vec .863 且元素/cycle 远低于 lane 数，属于"先量 lane 宽度"的类型（`复盘-第二轮` §0）。
- **R6 的数值覆盖**：只比较了 train-2k-bfloat16 一个 case，四个输出全部逐位相同；其余 7 个 case 未做数值比较。
- **R6 的时延覆盖**：冷四臂只跑了 2k / 8k / 16k 三个 case，opt_log 没有记录这三个 case 的 dtype，也没有记录绝对 µs。

### 2.4 已落地改动汇总

| 改动 | 落地时间 | 数值 | 冷 A/B（相对上一版） | 相对原始基线 |
|---|---|---|---|---|
| SimtVF threads 64→128 | 11-26 | `maxabs=0.0`（2 个 case） | 3 case −22.3% | −22.3%（3 case） |
| threads 128→256（`min(128,2ck)`→`min(256,4ck)`） | 12-01 | 8 case `all_bit_exact=True`；回归失败集合与 baseline 相同 | 8/8 case −10.8%～−11.0% | 3 case 折算 −30.7%；其余 5 case 无原始基线 |
| threads 256→512（`min(256,4ck)`→`min(512,8*ck)`） | 12-02 | 单 case 逐位相同 | 2k/8k/16k −6.0%～−6.2%（低于 10% 门槛） | 未测 |
| 三阶段 split + 双 AIV | 12-03 | 8/8 逐位相等 | 相对 legacy 4.56×–4.80× | 4.56×–4.80× |
| B2（去 G13/G06t/VF17） | 12-03 | `dq/dv/dbeta` 逐位；`dk` 1 ulp；autograd 8/8 | 相对 split −10.7% | **5.12×–5.37×** |
| B3-a（S2 SimdVF） | 12-03 | 8/8 逐位相等；autograd 8/8 | 相对 B2 −7.7%～−8.5% | **5.56×–5.87×** |
| B3-b（S3 全量 SimdVF） | 12-04 | dq/dv 逐位；dk 1 ulp；dbeta ≤4.9e-4；autograd 8/8 | 相对 B3-a −47.3%～−49.4% | **10.9×–11.3×** |
| P2（默认 split，B3） | 12-04 | 同上，全 8 case 对 legacy 复测 | 同 B3-b | **10.90×–11.31×**（16k 1009.6 µs） |

当前生产文件 md5 `51b2ecb1`（2026-12-02 核对），与 opt_log R6 记录一致；
`tasks/deltanet-chunk-bwd/DeltaNetChunkBwdOp.py` 与 `perf_opt/DeltaNetChunkBwdOp_r4_t512.py` 同为 `51b2ecb1`。
12-03 的 split/B2 代码新增在 `deltanet_bwd_split.py` / `deltanet_bwd_dual.py`，
`deltanet_bwd.py` 只增加环境变量分支，默认仍走原 `_bwd`（md5 变为 `8ea2dea3`）。

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| R4-8 V/DK 切片（32/16 宽） | blocked | `plan` 要求 dim_v/dim_k 为 64 的倍数；Cube tile 不支持 64 以下的宽度 | 重写 64 宽 Cube tiling，或编译器支持更窄的 Cube tile |
| N-1 合并 16 个 GM staging 区 | 未做（挂起） | 同步错会静默算错；tilelang 0.1.15 的 pipe 握手 bug 未修；UB 97.5% | 先做 live-range 分析，并有跨 block 同步方案 |
| N-3 释放 UB（中间量降精度） | 未做 | 会动数值，破坏 64×64 六项 0 违例 | 放宽容差，或找到不改精度的压缩方式 |
| DeltaNet chunk 并行 | 未做 | 需要重写 64 宽 Cube tiling 和新的同步设计 | 同 R4-8 |
| threads 512→1024 | 否决 | +0.3%～+0.8%，寄存器/调度代价超过迭代数下降 | 编译器降低高线程数的寄存器代价，或 chunk 大小变化 |
| 128×128 形状（legacy） | **split 已打通，legacy 仍拒绝** | legacy 单体 16-bit 暂存仍不满足 Exact；split wide 用 fp32 跨 tile 累加后通过 | legacy 若也要服务，需重做单体 staging |

### 2.6 未尝试的方向

- N-1：按 block 复用 16 个 staging 区并加显式同步（`收口-11算子` 列为挂起；`910B-11算子映射` 判 R、高风险）。
- DeltaNet chunk 并行 / 64 宽 Cube tiling 重写（`第四轮-11算子` 列为两个"需要重写"的方向之一）。
- ~~128×128 的精度方案~~：12-04 已由 `deltanet_bwd_wide.py` 完成（fp32 跨 tile 累加，bf16 worst 1.98e-3）。
- threads 512 版本的 8 case 冷 A/B、全量回归和 MFU/MBU 复测（opt_log R6 明确未做）。
- 910B 迁移时的重标定：`910B-11算子映射` 把 DeltaNet 的 `GM-UB-NEG`、`GM-WAVE`、`GM-NSPLIT` 都标为 R（需重标定），`GM-SYNC-NEG` 标为 X/R。线程数与 chunk 宽度绑定（`threads=min(512, 8*ck)`），换平台后 ck 和寄存器预算都要重验。

### 2.7 踩坑记录

1. **manifest 含有后端拒绝的形状。** `dim_k=dim_v=128` 的 case 当时被 Ascend 后端按设计拒绝，
   数值步必须 `--only` 到可服务子集，否则 A 臂自己失败，表现为连续 `no compare`（`复盘-第二轮` §4）。
   **12-04 起 split 已服务 128**，manifest_verify 已改为跑全部 9 个 case。
2. **"能编译、能 launch"不等于正确。** 128×128 曾能编译也能运行，但 dbeta 在 fp16 下 4 个违例、
   bf16 下 54 个违例，dk 在 bf16 下 68 个违例；属于 16-bit 中间暂存的精度极限（`算子迁移结项` §三）。
   **12-04 已修复**：split wide 把跨 `bk`/`bv` 的规约全程留在 fp32，bf16 worst 1.98e-3。
3. **回归测试要看失败集合，不看通过数。** `test_deltanet.py` 在 baseline 和候选上都是 38 failed / 5 passed，
   `cmp_tests.sh` 比对后确认失败集合相同，才算"未引入新失败"。
4. **autograd 参考不可用作 oracle。** `deltanet_autograd_bwd_torch` 忽略初始状态 S0，数值判定只能用 A/B 逐位比较。
5. **`num_dump.py` 内部会 `chdir` 到 `TileOPs`。** `--out` 必须传绝对路径，否则 dump 落到 `TileOPs/tasks/...` 下（opt_log R6 流程注记）。
6. **A/B 脚本的 EXIT trap 会把生产恢复成 BAK。** 落地后要显式再拷一次并核对 md5（`复盘-第二轮` §4）。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | R6 低于采用门槛却已落地 | opt_log R6 的冷四臂是 −6.2 / −6.0 / −6.2%，低于项目约定的 ≥10%。opt_log 写明"按用户要求不做全 8 case / 全量回归"，但没有记录豁免门槛的依据。对外说明时不应把它算作一次达标的改动。 |
| 2 | 任务日志缺 lanes256 一节 | 12-01 落地的 threads 128→256（md5 `8ed6b272`）在 opt_log 中没有条目，只出现在 `收口-第二轮` 和 `ab_lanes256/compare.log`。opt_log 的"Final Performance Test Data"仍停在 r1。 |
| 3 | 候选编号与文件名不一致 | opt_log 把 12-02 的两次改动记为 R6 / R7，对应文件是 `DeltaNetChunkBwdOp_r4_t512.py` / `_r5_t1024.py`；12-01 的 lanes256 文件叫 `_r1_lanes256.py`，与 11-26 的 r1 同名不同物。 |
| 4 | 报告中的生产 md5 已过时 | `收口-第二轮` §6 记录 `deltanet_bwd.py 8ed6b272`；当前生产是 `51b2ecb1`（12-02）。`reports/` 中检索不到 `51b2ecb1`。 |
| 5 | 最新 MFU/MBU 不是当前版本的 | `MFU-MBU-优化后-cold-20261130.md` 没有 DeltaNet 条目；最新的 MFU 加权 0.319% / MBU 加权 1.2% 来自 `收口-第二轮` §5，对应 threads 256 版本。threads 512 版本未重测（opt_log："全量 MFU/MBU 暂缓"）。 |
| 6 | "有证据关闭"与"进行中"同时出现 | `复盘-第二轮` §2 把 DeltaNet 放在"有证据关闭"表里，但状态栏写"进行中"；同日的 `收口-第二轮` 已把 lanes256 列为落地。 |
| 7 | grid/尾波的判定 | `910B-11算子映射`（12-02）把 DeltaNet 的 `GM-WAVE` 标为 R，建议"先测 grid/尾波"；`尾波消除-11算子`（11-30）已审计 grid = `min(works,28)`、无尾波。两处对"是否已测"的说法不同。 |
| 8 | 128×128 被拒的原因 | `基线数据表` 写"UB 需求 221,312 B > 221,184 B 上限；精度上 dk 68 / dbeta 54 个元素超差"；`算子迁移结项` §三写"计费 203376 B、`bv=16`"，原因是精度而非 UB，并明确说"不是 UB 装不下"。**12-04 split wide 已打通**。 |
| 9 | 第一轮 case 名不带 dtype | `优化结果-11算子` 写 train-8k / train-16k；opt_log 写 train-8k-bfloat16 / train-16k-float16。本文按 opt_log。 |
| 10 | 两轮测量口径不同 | 11-26 第一轮是"每 launch 前驱逐 L2，10 次中位数"；12-01 起是"512 MB 驱逐 + 5 warm-up + 15 次中位数"。对外版的 −30.7% 是两套口径下的两次测量相乘得到的。 |
| 11 | R6 的快筛与冷测 case 不对应 | 快筛记录的是 train-8k-bfloat16 −8.7%、train-16k-bfloat16 −4.2%；冷四臂只写"2k / 8k / 16k"，没有 dtype，也没有绝对值。两者无法逐 case 对上。 |
| 12 | examples manifest 与主仓 manifest 不同 | `Stage5-集成` 说 128×128"未放进 examples manifest"；`收口-第二轮` §7 说"manifest 覆盖与实现能力不一致，需产品侧确认"。指的是两份不同的 manifest。 |

### 2.9 关联文件

- 任务日志：`tasks/deltanet-chunk-bwd/perf_opt/opt_log.md`
- 候选源码：`tasks/deltanet-chunk-bwd/perf_opt/DeltaNetChunkBwdOp_r1_lanes256.py`、`_r4_t512.py`、`_r5_t1024.py`
- 基线存档：`tasks/deltanet-chunk-bwd/perf_opt/DeltaNetChunkBwdOp.py`（md5 `f106e019`，11-26 的 threads 128 版）；
  `tasks/perf-baseline/ab_round2/landed_snapshot/deltanet_bwd.py`（同为 `f106e019`）
- 性能记录：`tasks/deltanet-chunk-bwd/perf_opt/perf_records.jsonl`（最后更新 11-26，不含 12-01、12-02 的改动）
- 冷 A/B 数据：`tasks/deltanet-chunk-bwd/perf_opt/ab_lanes256/`（12-01，含 `compare.log`、`num_diff`）；
  `tasks/deltanet-chunk-bwd/perf_opt/num_t512/`（12-02，仅数值 dump，无冷 A/B 原始数据）
- 回归对比：`tasks/deltanet-chunk-bwd/perf_opt/{cmp_tests.log,fail_base.txt,fail_cand.txt}`
- 第二轮报告：`reports/DeltaNetBwd-Tier3-Step1-20261203.md`、
  `reports/DeltaNetBwd-Tier3-StageA-20261203.md`、
  `reports/DeltaNetBwd-Tier3-StageBC-20261203.md`、
  `reports/DeltaNetBwd-Round2-Step1-20261203.md`、
  `reports/DeltaNetBwd-Round2-StageAB-20261203.md`
- 报告：`reports/基线数据表-11算子-20261125.md`、`reports/优化方案-11算子-20261125.md`、
  `reports/优化结果-11算子-20261126.md`、`reports/优化第三轮-11算子-20261126.md`、
  `reports/第四轮-11算子-20261127.md`、`reports/Stage5-集成-GLA-DeltaNetBwd-20261127.md`、
  `reports/收口-11算子-20261130.md`、`reports/尾波消除-11算子-20261130.md`、
  `reports/复盘-第二轮-20261201.md`、`reports/收口-第二轮-20261201.md`、
  `reports/910B-11算子映射-20261202.md`、`reports/算子迁移结项-20261125.md`

### 2.9 收口与复盘（2026-12-04）

- **64×64 默认 split**：2k/4k/8k/16k = **129 / 251 / 509 / 1009 µs**，相对 legacy
  **10.9×–11.3×**；MFU 3.8% / MBU 14.3%；64 编译产物与第三轮逐字节一致。
- **128×128 已打通**：`deltanet-1.3b-train` 冷测 **73.7 µs**，MFU **4.90%** /
  MBU **14.74%**；bf16 worst 1.98e-3、fp16 2.44e-4；manifest **9/9**。
- **回滚**：`TILEOPS_DELTANET_BWD_IMPL=legacy` 保留；legacy 仍显式拒绝 128。
- **清理**：`B3BF`/`S2PF`/`S1S` 及对应死函数已删除。
- **复盘**：`reports/复盘-DeltaNet-128打通与四轮优化-20261204.md`
  （含 64→128 移植清单、`dual_copy`/L0C 约束、精度分治方法）。
- 128 验收：`reports/DeltaNetBwd-128-Wide-20261204.md`；
  静态诊断：`reports/DeltaNetBwd-128-StaticDiagnosis-20261204.md`。

### 2.10 维护约定

每完成一轮优化，更新三处：2.3 的历程表、2.4 的落地汇总、第一部分的对外版。
`opt_log.md` 要补上每一轮的条目（12-01 的 lanes256 目前缺失），`perf_records.jsonl` 和本文件要同步更新。
每次落地后核对生产文件的 md5，并同步更新 `reports/收口-*` 中的生产状态表。
