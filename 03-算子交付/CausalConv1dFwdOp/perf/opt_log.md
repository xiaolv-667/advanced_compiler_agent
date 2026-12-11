# CausalConv1d（因果一维卷积）优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-03
> 当前状态：已最终收口。11-26 落地主 kernel 网格对齐（三个 case −41% 左右），11-30 落地两处辅助 kernel 的结构性对齐；**12-03 完成 SIMD 重写并落地**，5 个 manifest case 同会话冷测 4.96×～8.24×，官方口径加权 MFU 0.034%→0.460%、MBU 4.60%→64.68%。同日第二轮 A1（寄存器滑窗）/A2（快速倒数）/A3（权重 prologue 复用）均为负结果；第三轮 P0-1（2-token 复用 + 半行流式加载）正确但 32k 慢 0.5%–1.7%，P0-2 无原生 `vtanh`，P1 未触发。**12-03 晚些时候新增 TP 尾通道 SIMD 支持**：`D=2688/1344/672` 相对 SIMT 加速 6.10×–7.44×，MBU 39.5%–54.1%；`D=5376/8192` 的 `_prefill_simd` 生成码逐字节不变，5 个 manifest case 零回退。**TP 形状不在 manifest，官方加权 MFU/MBU 仍按 5 个 manifest case 为 0.460%/64.68%；若把 TP 三形状正式加入 manifest，按同一规则约为 0.434%/61.09%（会拉低头条），需先确认 workload 归属。**
> 生产 kernel：`TileOPs/src/tileops/kernels/ascend/mamba/causal_conv.py`（md5 `0e4cefeb`，2026-12-03 核对；新增 `_prefill_simd_tail`）

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### CausalConv1d 算子优化思路

**背景**：Ascend 950PR（28 个 Cube 核、56 个 Vector 核）上的因果一维卷积前向算子，用于
Mamba2 的 prefill。2026-11-25 的基线算力利用率约 0.034%，访存带宽利用率约 4.6%，
时间几乎全部花在向量核上。

**第一轮：网格对齐（11-26）**

1. **让线程块数等于向量核数。** 主体计算原来启动 64 个线程块，而芯片只有 56 个向量核，
   多出的 8 个块要等第一波全部跑完才能开始，整个 kernel 的时间因此接近翻倍。改成 56 个块后
   每个核恰好一个块，这是第一轮性能收益的来源，结果与优化前逐位相同。
2. **把两个辅助 kernel 也对齐到 56 个块。** 输入收集和状态收尾原来同样是 64 个块；它们不在
   关键路径上，时延只变化 ±0.1%，但消除了同样的调度浪费，作为结构性改动保留。
3. **放大 tile 的尝试因为数值错误放弃。** 把每次处理的 token 数从 32 加到 64，或把通道数从
   256 减到 128，结果都会出错；加显式同步屏障也不能修复。这些参数与边界（halo）和状态处理
   耦合，单独改一个就会破坏计算。

**第二轮：SIMD 重写（12-03）**

1. **边界/内部拆分。** 每个序列前 `W-1` 个 token 交给 `_finish_state` 用 state halo 计算；
   主体 prefill 只处理内部 token，不再引用 `has_initial_state`。原来 `has_initial_state`
   在逐 token、逐拍的热循环里多一个 state 分支，使 4k 从 626.9 µs 涨到 825.5 µs（+31.7%）；
   拆分后两个 4k case 都是约 127 µs，劣化消失。
2. **一次 256-channel 满宽 SIMD。** 把"每 channel 一个标量 lane"的 `T.SimtVF` 主体换成
   `T.SimdVF`：一个 token 的 256 个 channel 用 4 个 fp32 向量寄存器，4 拍显式展开为
   `vmula` 融合乘加；输入 bf16/fp16 用 `vcvt` 的 EVEN/ODD 两半展开，写回前只做一次窄化。
3. **权重/bias 常驻寄存器。** 4 拍权重（16 个 fp32 寄存器）和 bias（4 个）在每个 token tile
   开始时从 UB 装入寄存器，token 循环内不再重读；这是 SIMD 版从 2002 µs 降到 928 µs 的关键。
4. **token tile 64→128。** 减少每工作项的 metadata、权重转换和同步次数；32k 从 927 µs
   降到 809 µs，qwen 32k 从 1308 µs 降到 1163 µs。
5. **SiLU 全程 fp32 向量。** `vexp(-acc)`、`vadds(1)`、硬件 `vdiv`，只在写回前做一次
   fp32→bf16/fp16 窄化。

**第二轮下午的负结果（12-03，均未落地）**

- **A1 寄存器滑窗 / 分组复用**：把每行输入的 `vld+vcvt` 从 4 次降到 1 次，理论指令数从
  64 条/token 降到约 50 条；但 128-channel 两趟扫描损失了向量流水需要的 ILP，最好的 A1g
  32k 冷测 1187 µs，仍慢于 809 µs；一次 256-channel 的 4 行窗口需要约 40 个向量寄存器，
  超过 32 个，反汇编出现 spill。
- **A2 快速倒数**：TileLang 0.1.15 没有暴露 `vrec`；现有 `vdiv` 已经是硬件 SFU，
  用 `vdiv(1,den)*acc` 模拟反而慢 1%–2%。
- **A3 权重 prologue 复用**：32k bf16 813.9 vs 808.4 µs（−0.7%），qwen 32k
  1141.5 vs 1156.6 µs（+1.3%），净收益在 ±2% 内，低于 3% 红线。

**第三轮：SiLU 与 TP 尾通道（12-03）**

1. **先量 SiLU 的上限。** 拆分卷积与激活后，mamba2 32k 的卷积本体 101.9 cyc/token、
   SiLU 4.7；qwen 32k 为 97.3 / 3.5。SiLU 只占约 4%，不值得单独重写。
2. **2-token 复用没有净收益。** 5 行输入供 2 个 token、128-channel 半行流式、8 个累加器，
   反汇编零 spill、指令少约 14%；但 32k 811.6 vs 807.4 µs（0.99×）、qwen 32k
   1176.5 vs 1156.7 µs（0.98×），全 5 case 冷测 qwen 32k 还慢 4.5%，否决。
3. **`vtanh` 不可用。** TileLang 0.1.15 / CANN 9.2.0 头文件没有 `vtanh`/`asc_tanh`；
   即使有，SiLU 也只有 3.5–4.7 cyc 的空间，blocked。
4. **补 TP 尾通道。** 原实现要求 `D % 256 == 0`，`D=2688/1344/672` 会整张量回退到
   SIMT（约 8× 慢）。改为"完整 256 块 + 尾块"：尾块只搬/写有效列，权重和 bias 的无效
   slot 置 0，仍用同一个满宽 SIMD 主体。相对 SIMT 加速 6.10×–7.44×，MBU 39.5%–54.1%；
   5 个 manifest case 的生成码逐字节不变，零回退。

**结果**（2026-12-03 同会话冷测，每次 launch 前清空 L2，只计 kernel 时间）

| 测试 case | 官方 11-25 基线（µs） | grid56 后基线（µs） | 12-03 SIMD（µs） | 相对官方 | 相对 grid56 |
|---|---:|---:|---:|---:|---:|
| mamba2-2.7b-prefill-4k-bfloat16 | 1402.3 | 826.5 | 130.4 | 10.75× | 6.34× |
| mamba2-2.7b-pf4k-nost-bfloat16 | 1071.1 | 627.1 | 126.4 | 8.48× | 4.96× |
| mamba2-2.7b-prefill-32k-bfloat16 | 11180.4 | 6491.1 | 810.5 | 13.80× | 8.01× |
| qwen3-next-pf4k-ragged-float16 | 2082.9 | 1233.8 | 179.0 | 11.64× | 6.89× |
| qwen3-next-prefill-32k-float16 | 16452.9 | 9547.5 | 1158.5 | 14.20× | 8.24× |

官方口径加权（`aggregate.py`）：MFU 0.034%→0.460%，MBU 4.60%→64.68%（两个 32k case，
>L2 口径）；全 5 case 的 MBU 为 62.23%。TP 三个形状不在 manifest，不进入这个加权；
若按同规则加入，约为 MFU 0.434% / MBU 61.09%。

**经验**

- 线程块数超过物理核数时，多出的块会整波等待，这是成本最低、收益最大的一项。
- 与边界处理耦合的 tile 参数不能单独调整；先拆边界，再改 tile。
- 向量核的瓶颈不只看指令数：950PR 的 AIV 只有 32 个向量寄存器，减少 `vld/vcvt` 但
  拆成两趟 128-channel 会损失 ILP，实测反而慢 50%。一次 256-channel、权重常驻寄存器
  是这台机器的甜点。
- 尾块只写有效列即可，不必把尾块起点前移或用更宽 burst；512-wide 的 DMA 探针更好，
  但整算子多一趟 256 计算循环，反而更慢。
- 继续压 32k 的 MBU 需要框架级 `vrec`/SFU 内建或可接受的低精度卷积（bf16 累加已因精度
  失败），当前 64.7% 已接近该实现的实际极限。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `CausalConv1dFwdOp` |
| kernel | `TileOPs/src/tileops/kernels/ascend/mamba/causal_conv.py` |
| 结构 | 生产为两个 kernel：`_prefill_simd`（`D % 256 == 0` 主体卷积，`T.SimdVF`，56 blocks，128-token × 256-channel 工作项）和 `_finish_state`（写每个序列前 `W-1` 个 token 的输出并更新 `conv_state`，`T.Kernel(56)`）。`D % 256 != 0` 且 `D >= 256` 走 `_prefill_simd_tail`（完整 256 块 + 尾块，尾块只搬/写 `c_valid` 列，权重/bias 无效 slot 置 0）；`D < 256` 的 16 对齐 dim 走 `_prefill_simt`，非 16 对齐走 `_prefill_gather`；decode 走 `_update`（`T.Kernel(64)`） |
| 瓶颈类型 | 12-03 SIMD 版 prefill：vec 98.1%～99.3%、scalar 1.1%～1.9%、MTE2+MTE3 15%～20%。瓶颈是向量指令发射/ILP，不是单纯的 vcvt 数量：A1g 指令少 22% 但慢 50%；A3 消掉权重 prologue 只有 ±2% |
| 数值验收 | 21 个仓库测试通过；5 个 benchmark case 直接对 `causal_conv1d_ref` 比较输出和 `conv_state`，bf16 `max_abs_err=0.0078125`（1 ulp）、fp16 `0.0`；TP 三形状另由 6 个自定义 case 覆盖（不在 21 个测试内） |
| workload | 5 个 manifest case；12-03 全部冷测，A/B 逐 case 交错 |
| 测量口径 | 冷测：每次 launch 前 512 MB 驱逐 L2，kernel-only Task Duration；12-03 为 3 warm-up + 10 launch，A/B 5 轮 × 4 launch 交错取中位数；官方加权用 `aggregate.py`（MFU 全 case、MBU 只统计 >1.05×L2 的 case），分母 `PEAK_CUBE=378.47 TFLOP/s`、`HBM=1.4 TB/s` |

### 2.2 基线（2026-11-25）

- MFU 峰值 0.043%（mamba2-2.7b-pf4k）、加权 0.034%；MBU 峰值 5.9%、加权 4.6%；AI 2.00；判读"纯搬运，未饱和"。
- 5 个 case 中有 2 个的工作集超过 L2（128 MiB）；`qwen3-next-prefill-32k` 工作集 1024 MiB，冷/热时延一致（16452.5 对 16452.9 µs）。
- 来源：`reports/基线数据表-11算子-20261125.md`、`reports/优化进展-20261125.md`、`reports/MFU-MBU-冷测基线-20261125.md`

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-25 | 方案 C-1 / C-2 / C-3 | token tile 32→64；`coalesced_width` 放大到向量宽度；权重/偏置按 channel tile 常驻 | 立项，预期"小"到"小-中" | 后由 r2-grid56 与第三轮实验覆盖 | 优化方案-11算子 §3.2 |
| 11-26 | r2-grid56：`_prefill` 网格 64→56 | 64 块在 56 个向量核上跑成 56+8 两波；56 块一波完成 | 1402.3→825.5（−41.1%）、11181.4→6493.6（−41.9%）、2083.7→1233.8（−40.8%）；MFU 0.033→0.056/0.057，MBU 4.50→7.65/7.76/7.80；逐位一致；7/7 pytest | **落地**，kernel sha256 `a8520c87…`，任务工件 sha256 `289d9772…` | causal-conv1d-fwd opt_log、优化结果-11算子、`tasks/perf-baseline/ab_round2/STATUS.md` |
| 11-26～27 | tokens 32→64；channels 256→128 | 放大 / 收窄 tile | 两组均 5/5 数值失败，`max\|d\|` 5.0–7.4 | **否决**，保持 Stage 4 DONE | 优化第三轮-11算子 |
| 11-27 | C1：tokens=64 + 显式 PIPE_ALL barrier | 用同步屏障修复 tokens=64 的数值错误 | 5/5 `bytes_equal=False`，`max\|d\|` 5.29–7.18；未进入 A/B | **否决**，不重跑；生产恢复为 `a8b934cf…` | `reports/CausalConv-tokens64-barrier-20261127.md` |
| 11-27 | R4-3：`_finish_state` 融合 | 把状态收尾融进主体 kernel | 未测：State 写回与 prefill 读 initial State 竞争 | **blocked**：需要未认证的跨 block barrier | 第四轮-11算子、第四轮-收口 |
| 11-30 | C1（causalconv-opt）：`_finish_state` grid 64→56 | 同步改步长 `64*256`→`56*256`，元素映射不变 | 5/5 bit-exact；两臂冷测 5 case 全部 ±0.1%（825.89→826.11、6492.13→6488.58 等） | no_gain：`_finish_state` 不是瓶颈（主体已是 56），生产不改 | causalconv-opt opt_log |
| 11-30 | C2（causalconv-opt）：结构性尾波消除 | `_prefill_gather` blocks 64→56；`_finish_state` `T.Kernel(64)`→56 并同步步长与索引 | `test_causal_conv1d.py` 21 passed；manifest 性能 ±0.1% | **落地**，落地理由是消除 8 块尾波（用户确认按结构性保留，不以 manifest 收益为门槛），md5 `60645b4a`（12-03 SIMD 重写前的生产版） | causalconv-opt opt_log、尾波消除-11算子、收口-11算子 |
| 12-01 | 第二轮复盘 | pipe 签名 | vec .998 饱和，主路径已 256 lane | 有证据关闭 | 复盘-第二轮、收口-第二轮 |
| 12-02 | 方向化扫描 S1/S4 | `ceil(extent/threads)`=32，vec 0.999 | 向量管已满，加宽不减少向量周期 | 关闭；不需要尺寸特化 | 第四轮-方向化扫描-S1-S4 |
| 12-03 | P0+P1：SIMD 重写 | 边界/内部拆分；一次 256-channel `T.SimdVF`；权重/bias 常驻 16+4 个寄存器；`vmula`；token tile 128 | 冷测 4k 128.6、nost 127.1、32k 808.4、ragged 179.1、qwen 32k 1156.8 µs；相对官方基线 8.4×～14.2×；21 passed；5 case 数值通过 | **落地**，md5 `50f25185`；官方加权 MFU 0.460%、MBU 64.68% | `reports/CausalConv1d-SIMD优化-20261203.md`、`p1/v5_final` |
| 12-03 | A1：寄存器滑窗/分组复用 | 4/6 行窗口、7 行分组重载；128-channel 两趟扫描 | A1g 32k 1187.2、qwen 32k 1758.4 µs；A1c/A1f 更慢；一次 256ch 窗口 40+ 寄存器 spill | **否决**：指令少 22% 但慢 50%，损失 ILP；回退 | `reports/CausalConv1d-第二轮深度优化-20261203.md` |
| 12-03 | A2：SiLU 快速倒数 | `vdiv(1,den)*acc`，试图替代 `vdiv(acc,den)` | 32k 823.3 vs 808.8（−1.8%）、qwen 1168.9 vs 1153.9（−1.3%） | **否决**：`vrec` 未暴露，`vdiv` 已是硬件 SFU | 同上 |
| 12-03 | A3：权重/bias 跨 tile 复用 | 只在 channel slice 变化时做 256 线程转换 | 32k 813.9 vs 808.4（−0.7%）、qwen 1141.5 vs 1156.6（+1.3%） | no_gain（<3%），回退 | 同上 |
| 12-03 | `T.Pipelined` 2-stage + buffer versions | 试图重叠 gm2ub 与向量计算 | lowering 只换 buffer 地址，没有 prologue；T=64 32k 985 vs 928 µs | **否决**：无重叠收益，回退 | `reports/CausalConv1d-SIMD优化-20261203.md` §4 |
| 12-03 | 第三轮诊断：`activation=None` vs `silu` | 拆分 T_conv / T_silu | mamba2 32k T_conv 101.9、T_silu 4.7 cyc/token；qwen 32k 97.3 / 3.5 cyc/token | SiLU 仅占 ~4%，P0-2 上限不足 | `reports/CausalConv1d-第三轮最终决断-20261203.md` §1 |
| 12-03 | 第三轮 P0-1：2-token 复用 + 128-ch 半行流式 | 5 行输入供 2 token；8 acc；bias 不常驻；边界回退单 token | 反汇编 max V25、零 spill；5 case 数值通过；冷 A/B 32k 811.6 vs 807.4（0.99×）、qwen 1176.5 vs 1156.7（0.98×）；全 5 case 冷测 qwen 32k 1209.0 vs 1156.4（+4.5%） | **否决**：指令少 ~14% 但慢 0.5%–1.7%，低于 3% | 同上 §2 |
| 12-03 | 第三轮 P0-2：`vtanh` SiLU | 单 SFU 替代 `vexp+vdiv` | TileLang/CANN 头文件无 `vtanh`/`asc_tanh`，不可执行 | **blocked**：无原生指令；且 SiLU 上限仅 3.5–4.7 cyc | 同上 §1.1 |
| 12-03 | 第三轮 P1：原地 UB + 静态双缓冲 | 输出写回 data；data0/data1 步长 2 | P0-1/P0-2 未达 ≥10% 触发条件；非重叠 MTE 仅 2.5%–3.5% | **未触发**，按规则不执行 | 同上 §3 |
| 12-03 | TP 尾通道 SIMD（Plan A） | `channel_tiles=ceil(D/256)`；完整 256 块不变；尾块搬/写 `c_valid` 列，权重/bias 无效 slot 置 0 | D=2688 3459.8→464.9 µs（7.44×，54.1%）、D=1344 1893.5→268.3（7.06×，46.9%）、D=672 970.8→159.2（6.10×，39.5%）；6 个 TP case 数值通过 | **落地**，md5 `0e4cefeb`；`D=5376/8192` 生成码逐字节不变 | `reports/CausalConv1d-TP尾块SIMD-20261203.md` |
| 12-03 | TP 尾通道 512-wide 分组 | group 512、token 64、两个 256 pass | D=2688 562.8（44.7%）、D=1344 293.6（42.9%）、D=672 222.2（28.3%） | **否决**：多一趟 token 循环/prologue，抵消 DMA 收益 | 同上 §3 |

补充说明：

- **11-26 的复核发现 AIV 侧降速**：落地源码复核时三个 case 测得 1621 / 12935 / 2416 µs，约为早先 B 臂的 1.97–1.99 倍，而同时段 SSD 的搬运型 kernel 不变；同段输入生成 kernel 也慢了 1.91 倍。Cube 门禁 PASS 不能排除向量侧降速，因此只认同段交错 A/B，并由此新增 AIV 门禁。来源：`ab_round2/STATUS.md` §1.1、§6.1。
- **`_prefill_gather` 的路径**：尾波审计标注它服务"非 16 对齐 dim"的形状，manifest 中是否覆盖该路径没有记录。

### 2.4 已落地改动汇总

| 改动 | 落地时间 | 数值 | 冷 A/B（相对原始基线） |
|---|---|---|---|
| `_prefill` 网格 64→56 | 11-26 | 逐位一致，7/7 pytest | −40.8%～−41.9%（3/3 测量 case） |
| `_prefill_gather` blocks 64→56；`_finish_state` 网格 64→56 | 11-30 | 逐位一致，21 passed | ±0.1%（相对上一版，结构性保留） |
| `_prefill_simd`：边界拆分 + 256-channel SIMD + 权重/bias 常驻寄存器 + `vmula` + token 128 | 12-03 | 21 passed；5 case 对参考输出/`conv_state` 通过 | 相对 grid56 后基线：4k 826.5→130.4（6.34×）、nost 627.1→126.4（4.96×）、32k 6491.1→810.5（8.01×）、ragged 1233.8→179.0（6.89×）、qwen 32k 9547.5→1158.5（8.24×） |
| `_prefill_simd_tail`：TP 尾通道 256-wide Plan A | 12-03 | 21 passed（仓库）；另 6 个 TP case 数值通过 | 相对 SIMT：D=2688 7.44×（54.1% MBU）、D=1344 7.06×（46.9%）、D=672 6.10×（39.5%）；5 个 manifest case 零回退 |

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| tokens 32→64 | 否决 | 5/5 数值失败，`max\|d\|` 5.0–7.4 | 先重写 halo/状态处理（优化第三轮 §6 第 4 条） |
| channels 256→128 | 否决 | 5/5 数值失败，`max\|d\|` 5.0–7.4 | 同上 |
| tokens=64 + 显式 barrier | 否决 | 加屏障后仍 5/5 不一致 | 同上 |
| `_finish_state` 融合 | blocked | 写回 State 与读取 initial State 竞争，无跨 block barrier | 平台或编译器提供跨 block 屏障 |
| lane / threads 加宽 | 关闭 | vec .998 饱和，主路径已 256 lane | 向量占比结构改变 |
| A1 寄存器滑窗 / 7 行分组重载 | 否决 | 指令少 22% 但损失 ILP，32k 1187 µs vs 809 µs；一次 256ch 窗口 40+ 寄存器 spill | 需要 >32 个向量寄存器，或换一种不拆 128-channel 的复用方式 |
| A2 SiLU 快速倒数 | 否决 | `vrec` 未暴露；`vdiv` 已是硬件 SFU；`vdiv(1,den)*acc` 慢 1%～2% | 框架提供 `vrec`/SFU 内建 |
| A3 权重/bias 跨 tile 复用 | no_gain | 32k −0.7%、qwen +1.3%，净收益 <3% | 不需要重开 |
| `T.Pipelined` 2-stage + buffer versions | 否决 | lowering 只换地址，无 prologue；T=64 32k 985 vs 928 µs | TileLang 支持 VF 循环真正软件流水 |
| P0-1 2-token 复用 + 半行流式 | 否决 | 正确、零 spill、指令少 ~14%，但 32k 慢 0.4%–1.7%、qwen 32k 慢 4.5% | 需要更大的寄存器预算或更短的跨 token 依赖 |
| P0-2 `vtanh` SiLU | blocked | TileLang/CANN 无原生 `vtanh`；SiLU 上限 3.5–4.7 cyc | 框架提供 `vtanh` SFU 内建 |
| P1 原地 UB + 静态双缓冲 | 未触发 | P0 未达 ≥10%；非重叠 MTE 仅 2.5%–3.5% | VEC 先降到 80% 以下 |

### 2.6 未尝试的方向

- 原生 dtype / 指令数分析（910B 映射中的 `GM-NATIVE-OP`，先验 −27.2%，950PR 未试）。
- 重写 halo/状态处理后再调 tokens/channels。
- 生产文件中的 decode kernel `_update`（`T.Kernel(64)`）是否需要同样对齐到 56：尾波审计没有提到它。
- 框架级 `vrec`/SFU 内建：TileLang 0.1.15 没有暴露 `vrec`，CANN 的 `asc_rcp` 未注册为 SIMD 内建；这是 A2 无法继续的唯一原因。
- 可接受的低精度卷积：bf16 累加在 `start-mid-chunk-fp16`、`ragged` 上超容差；如果后续容差放宽或改用混合精度，可重开 A1 类指令削减。
- TP 尾块用更宽的 burst 一次搬完多个 256 块：512-wide 分组已验证，DMA 探针更好但整算子更慢（多一趟 token 循环/prologue）；只有编译器能把多块合成一次搬运时才值得重开。
- TP 三形状是否正式进 manifest、官方加权是否重算：目前只由 `tasks/causalconv-opt/tail/verify_tail.py` 覆盖，归属未定。
- 迁移到 910B 时的重标定：910B 的 AIV 为 40 核，网格 56 需改为 40；TP 尾块的 `D % 256` 分支和 512 B 行对齐需要重新验证。来源：`reports/910B-11算子映射-20261202.md`、`reports/910B经验库-950PR迁移清单-20261127.md`。

### 2.7 踩坑记录

1. **数值失败不一定是同步问题。** tokens=64 的数值错误加显式 `PIPE_ALL` barrier 后没有任何改善，说明根因在参数与边界处理的耦合，不在同步。
2. **Cube 门禁抓不到向量侧降速。** 11-26 复核时向量型 kernel 整体慢了约 2 倍，门禁仍然 PASS；只认同段交错 A/B，并新增了 AIV 门禁（`tools/calib_card.py`）。
3. **"baseline" 一词在不同轮次含义不同。** 11-27 源码审计里的 baseline md5 `a8b934cf…` 是 11-26 已落地的网格 56 版本，不是优化前的原始基线（详见 2.8 第 1 条）。
4. **结构性改动不能只按 manifest 收益判定。** `_finish_state` 单独改是 no_gain，与 `_prefill_gather` 一起作为尾波消除保留，落地理由要单独写明。
5. **尾块不能把起点前移或加宽写回。** TP 尾块只搬/写 `c_valid` 列，避免跨核重叠写；`T.SimdVF` 仍算满 256 通道，无效通道的 data 是旧值、权重置 0，输出丢弃。
6. **窄行不要进 SIMD builder。** `D < 256`（48/96/128）的 2D DMA 行太窄，保持 `_prefill_simt`；否则尾块 DMA 退化会抵消 SIMD 收益。512-wide 分组虽然 DMA 探针更好（60.0/56.1/54.2%），但整算子多一趟 256 计算循环，实测 562.8/293.6/222.2 µs，已回退。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | "baseline" md5 实际是已优化版本 | `reports/源码审计-20261127.md` 与 `reports/第四轮-收口-20261127.md` 写 CausalConv 生产 kernel 与 baseline 一致（`a8b934cf…`）。经核对，该文件的 sha256 为 `a8520c874a97f099…`，正是 `reports/优化结果-11算子-20261126.md` §6.1 记录的落地 kernel；12-03 之前的 60645b4a 与它的差异只有 11-30 的两处 64→56；12-03 SIMD 重写后生产为 `50f25185`，TP 尾块后为 `0e4cefeb`（md5 链见第 9 条）。即第三轮的"baseline"是第二轮落地后的版本，−41% 的改动一直在生产中。 |
| 2 | 910B 映射表低估了网格对齐的收益 | `reports/910B-11算子映射-20261202.md` 第 23 条把 CausalConv 的 `GM-WAVE` 写成"finish_state/prefill 64→56 ±0.1% 结构性，不是性能杠杆"。但 11-26 的 `_prefill` 64→56 实测 −40.8%～−41.9%，是本算子唯一的性能收益；±0.1% 只属于 11-30 的两处辅助 kernel。 |
| 3 | 数值口径的表述不一 | `reports/优化第三轮-11算子-20261126.md` §5.3 写"CausalConv 用 dtype 容差"，而任务 opt_log 与 `ab_round2/STATUS.md` 写 A/B 逐位一致、harness 按 manifest 容差判定。两者是否指同一件事待确认。 |
| 4 | 优化后 MFU/MBU 的版本与口径 | 12-03 已有正式加权：MFU 0.460%、MBU 64.68%（`aggregate.py` 只统计 >1.05×L2 的两个 32k case），全 5 case MBU 62.23%，对应生产 `0e4cefeb` 的 `_prefill_simd`。`MFU-MBU-优化后-cold-20261130.md` 只到 11-30，不含本轮 SIMD/TP；不能再用它的 0.056%/7.7% 描述当前版本。TP 三形状不在 manifest，不进入官方加权；若加入，按同规则约 0.434%/61.09%，需先确认 workload 归属。 |
| 5 | 两个 case 缺少中间轮次数据 | `mamba2-2.7b-pf4k-nost-bfloat16` 与 `qwen3-next-prefill-32k-float16` 在 11-26 的 A/B 中没有测；11-25 官方基线（1071.1 / 16452.9 µs）和 12-03 最终值（126.4 / 1158.5 µs）都有，但中间的 grid56 后基线只有 11-30 的绝对值（626.88 / 9548.06 µs），不能拼成同一会话的分轮对比。 |
| 6 | 不同轮次的测量口径不同 | 11-26 为四臂交错取 10 次中位数，11-30 为 5 warm-up + 15 次中位数、两臂。两轮的绝对值不能直接拼接。 |
| 7 | 第 215 行的 64 网格 kernel 未被审计 | 生产文件中仍有一个 `T.Kernel(64)` 的 kernel（输入为 `X (batch, dim)`、`State (batch, dim, width-1)`）。它是否在 manifest 覆盖的路径上、是否产生尾波，来源中没有记录。 |
| 8 | tokens=64 两次失败的 `max\|d\|` 范围略不同 | 第三轮报告写 5.0–7.4，11-27 的 barrier 报告写 5.29–7.18。两者是不同候选（无 barrier 与有 barrier），不是矛盾，引用时需注明。 |
| 9 | md5 链没有在一处写全 | 11-26 落地 `a8520c87…`（文件 sha256），11-30 两处 64→56 后为 `60645b4a`，12-03 SIMD 为 `50f25185`，12-03 TP 尾块为 `0e4cefeb`。2.3 与 2.8 第 1 条混用了 md5 前缀和 sha256 前缀，引用时先看是哪一种。当前生产以 `0e4cefeb01b74bbf55b2b3597817cbfa`（本地 `md5sum`）为准。 |
| 10 | TP 形状的测试覆盖 | TP 三形状（D=2688/1344/672）不在 manifest，也不在仓库 21 个测试里；目前只由 `tasks/causalconv-opt/tail/verify_tail.py` 的 6 个自定义 case 覆盖（bf16/fp16、有/无 bias、有/无 initial、ragged、short、no-act）。对外说"21 passed"时不能声称覆盖了 TP。 |

### 2.9 关联文件

- 任务日志：`tasks/causal-conv1d-fwd/perf_opt/opt_log.md`（11-26，r2-grid56）、`tasks/causalconv-opt/perf_opt/opt_log.md`（11-30，C1/C2）、`tasks/causalconv-opt/a1/opt_log.md`（12-03，A1/A2/A3 负结果）
- 候选源码：`tasks/causalconv-opt/perf_opt/CausalConv1dFwdOp_r1_finish56.py`、`tasks/perf-baseline/ab_round3/CausalConv1dFwdOp/src_candidate_tokens64.py`、`src_candidate_tokens64_barrier.py`、`src_candidate_ch128.py`
- 基线存档：`tasks/perf-baseline/ab_round3/CausalConv1dFwdOp/src_baseline.py`（即第二轮落地版，md5 `a8b934cf`）；`tasks/perf-baseline/ab_round2/backups/causal_conv.py.pre-round2`
- 性能记录：`tasks/causal-conv1d-fwd/perf_opt/perf_records.jsonl`（截至 11-26）
- 冷 A/B 数据：`tasks/perf-baseline/ab_round1/CausalConv1dFwdOp/`、`tasks/perf-baseline/ab_round2/CausalConv1dFwdOp/`、`tasks/causalconv-opt/perf_opt/screen_finish56/`
- 12-03 SIMD 数据：`tasks/causalconv-opt/p1/v5_final/`（冷测）、`tasks/causalconv-opt/p1/pipe_final/`（pipe）、`tasks/causalconv-opt/ab/`（A/B 与 5 case 数值）
- 12-03 第二轮数据：`tasks/causalconv-opt/a1/`（A1 各变体源码/汇编/pipe、A2/A3 A/B 日志）
- 12-03 第三轮数据：`tasks/causalconv-opt/a3/`（`ab_silu.py`、P0-1 源码/汇编、A/B 日志）
- 12-03 TP 尾块数据：`tasks/causalconv-opt/tail/`（DMA 探针、`verify_tail.py`、`ab_tail.py`、`opt_log.md`）
- 报告：`reports/CausalConv-tokens64-barrier-20261127.md`、`reports/优化结果-11算子-20261126.md`、`reports/优化第三轮-11算子-20261126.md`、`reports/第四轮-11算子-20261127.md`、`reports/尾波消除-11算子-20261130.md`、`reports/收口-11算子-20261130.md`、`reports/复盘-第二轮-20261201.md`、`reports/第四轮-方向化扫描-S1-S4-20261202.md`、`reports/910B-11算子映射-20261202.md`、`reports/CausalConv1d-SIMD优化-20261203.md`、`reports/CausalConv1d-第二轮深度优化-20261203.md`、`reports/CausalConv1d-第三轮最终决断-20261203.md`、`reports/CausalConv1d-TP尾块SIMD-20261203.md`、`reports/复盘-CausalConv1d-三轮优化-20261203.md`、`reports/Ascend950PR-TileLangAscend-纯Vector算子优化手册-20261203.md`、`reports/算子概况与pipe占比-20261203/11-CausalConv-算子概况与pipe占比-20261203.md`

### 2.10 维护约定

每完成一轮优化，更新：2.3 的历程表、2.4 的落地汇总、第一部分的对外版、2.9 的数据/报告路径；
并同步 `reports/算子概况与pipe占比-20261203/11-CausalConv-算子概况与pipe占比-20261203.md`
和 `perf_records.jsonl`。
