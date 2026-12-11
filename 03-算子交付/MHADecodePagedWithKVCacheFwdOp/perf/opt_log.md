# MHA Decode（分页 KV Cache）优化历程

> 平台：Ascend 950PR（28 Cube 核 / 56 Vector 核）
> 最后更新：2026-12-02
> 当前状态：进行中。Cube 分流版已于 12-02 落地生产，MFU/MBU 复测和 `perf_records` 尚未补。
> 生产 kernel：`TileOPs/src/tileops/kernels/ascend/attention/mha_paged_decode.py`（md5 `0ab2dd59`，2026-12-02 核对）

本文分两部分。**第一部分是对外版优化思路**，自成一体，可以直接复制给别人。
**第二部分是内部记录**，含任务号、版本标识、来源和待确认事项。

---

## 一、优化思路（对外版，可直接复制）

<!-- ===== 对外版开始 ===== -->
### MHA Decode 算子优化思路

**背景**：Ascend 950PR（28 个 Cube 核、56 个 Vector 核）上，KV cache 分页存储的 MHA decode
算子。优化前算力利用率约 0.01%，访存带宽利用率约 2.4%，瓶颈是单个任务内部的串行计算。

**优化思路**

1. **先测各阶段占比，再定方向。** score（query 与 key 的点积）占 63%，softmax 的指数运算
   只占约 2%。因此放弃并行化指数运算，主攻 score。
2. **先做不改变计算顺序的改动。** 调整 key 在片上缓冲区中的行跨距，消除访问冲突；
   把并行通道数从 64 提高到 128；把线程块数从 64 改为 56，与 Vector 核数一致，
   消除多出的一轮调度。这三项的结果与优化前逐位相同。
3. **小批量时把矩阵乘交给 Cube 核。** Cube 核与 Vector 核交换数据必须经过全局内存，
   这份开销固定。任务数不超过 8 时收益大于开销，更多时反而变慢，所以按任务数分流。

**结果**（每次测量前清空缓存，取 15 次中位数，只计 kernel 执行时间）

| 测试 case | 优化前（µs） | 优化后（µs） | 变化 |
|---|---:|---:|---:|
| serving-p128 | 163.57 | 99.30 | −39.3% |
| serving-b2 | 211.54 | 170.45 | −19.4% |
| serving-kv1k | 211.16 | 115.83 | −45.1% |
| serving-kv512 | 106.84 | 59.41 | −44.4% |
| speculative-decode | 413.44 | 331.18 | −19.9% |
| opt-1.3b-b1 | 856.74 | 348.14 | −59.4% |
| opt-1.3b-b16 | 6832.78 | 3433.13 | −49.8% |

kv1k、kv512 两行由两次独立测量折算。算力利用率从 0.010% 提高到 0.018%（第一轮优化后的
测量值，第二轮后未重测）。

**经验**

- 各阶段占比的测量推翻了直觉：看起来最值得优化的指数运算只占 2%。
- 线程块数等于物理核数，是收益最大的一项。
- 被否决的方向要复核否决依据。Cube 方向最初因"不能逐位一致"被否决，按算子实际允许的
  1e-3 误差重新评估后，带来了第二轮的收益。

<!-- ===== 对外版结束 ===== -->

---

## 二、内部记录

### 2.1 概况

| 项 | 内容 |
|---|---|
| 算子类 | `MHADecodePagedWithKVCacheFwdOp` |
| kernel | `TileOPs/src/tileops/kernels/ascend/attention/mha_paged_decode.py` |
| 结构 | 单 kernel，原路径全 Vector（SimtVF 串行点积）；12-02 起按 `works <= 8` 分流到 Cube 路径 |
| 瓶颈类型 | latency-bound；单 work 串行 |
| 数值验收 | fp16 `atol=rtol=1e-3`，bf16 `5e-3` |
| workload | 7 个 manifest case |
| 测量口径 | 冷测：512 MB L2 驱逐 + 5 warm-up + 15 次中位数，kernel-only；分母 `PEAK_CUBE=378.47 TFLOP/s`、`HBM=1.4 TB/s` |

### 2.2 基线（2026-11-25）

- MFU 峰值 0.011%、加权 0.010%；MBU 峰值 2.8%、加权 2.4%；AI 1.08。
- 7 个 case 中只有 1 个的工作集超过 L2（128 MiB），MBU 基本反映的是 L2 带宽而非 HBM。
- 来源：`reports/基线数据表-11算子-20261125.md`、`reports/优化进展-20261125.md`

### 2.3 优化历程

| 日期 | 候选 | 机制 | 结果 | 结论 | 来源 |
|---|---|---|---|---|---|
| 11-25 | 方案 M-1 / M-2 / M-3 | lanes 64→128；blocks 按 `B×H` 重算；KV 读取合并 | 立项 | 后由 11-28 的候选覆盖 | 优化方案-11算子 |
| 11-26 | 第一轮候选（内容待确认） | — | 7 case `max\|d\|` 0.19–0.40 | 数值失败，回退 | 优化结果-11算子 |
| 11-26 | head-group 3D 切片 | K 按 head 分组拷贝 | 7/7 数值失败，`MHA_HEAD_GROUP=1` 也失败 | **blocked**：TileLang 对两个维同时变化的切片拷贝不可用 | 优化第三轮-11算子 |
| 11-28 | 阶段拆分 | 8 页，event 中位数 | full 381 / score 241 / PV ~135 / exp ~6 µs | score 占 63%，定为主攻方向 | opt_log |
| 11-28 | 单页 QK^T 改 Cube | Cube vs Vector | 1.067× | <10%，暂缓 | opt_log |
| 11-28 | `_BLOCKS` 64→56 | 消除尾波 | 首测 7/7 数值失败；加种子后重验 7/7 逐位一致 | 数值可用；单独的时延收益未记录 | opt_log |
| 11-28 | K 行跨距 +16（padk16） | 打断 UB bank 冲突 | score-only 145→108 µs（1.35×）；整 kernel 单独 −3.4%～−9.2% | 单独不足 10%，组合落地 | opt_log |
| 11-28 | `_LANES` 64→128 | 每 lane 一行 / 一通道 | 单独未测 | 组合落地 | opt_log |
| 11-28 | padk16 + lanes128 组合 | — | 7/7 case −19.4%～−39.3%，区间不重叠，7/7 逐位一致 | **落地**，sha256 `0b774644…` | opt_log |
| 11-30 前 | + grid 56 | 消除尾波 | 相对上一行：b1 −49.3%，b16 −37.3% | **落地**，md5 `4ff37f61` | opt_log Final 表、复盘-11算子 |
| 11-28 | 并行 exp | exp 拆到 64 lane | 需要跨 lane 共享 `prob_ub`；`T.sync_threads()` 生成不存在的 `asc_syncthreads` | **否决** | opt_log |
| 11-28 | K 转置装载 | `T.copy(..., transpose=True)` | GM→UB 不产生逻辑转置，值错 | **否决** | opt_log |
| 11-30 | MFU/MBU 复测 | — | MFU 0.010%→0.018%，MBU 2.4%→4.6%；`aiv_vec` 0.63–0.85 | 仍为 latency-bound | MFU-MBU-优化后-cold |
| 12-01 | Cube page-GEMM 数值重判 | 按 MHA 规格 `1e-3` 判 | 超差点 0 | 数值阻塞解除 | opt_log R5 |
| 12-01 | r5：Cube score 直接接入 | L0C→UB 直接拷 | `max\|d\|` 0.19–0.70，含 NaN | 失败 | opt_log R5 |
| 12-01 | r6：改走 GM scratch | L0C→GM→UB | 4 个 case NaN | 失败 | opt_log R5b |
| 12-02 | r7：QK 走 GM→L1 | M=1 Cube QK，页尾 `asc_fill_l1` 补零 | `max\|d\|` ≤ 3.05e-5 | 数值 PASS | opt_log R5c |
| 12-02 | r8：QK + PV 全 Cube | prob 经 GM 进 L1；V 转置进 L1 | `max\|d\|` ≤ 1.22e-4；kv1k −31.7%、kv512 −31.4%；p128 +29.3%、b2 +31.6%、opt +36.4% / +29.9% | 不能整包落地 | opt_log R5d |
| 12-02 | r9：Cube staging 流水化 | `annotate_buffer_versions` + `T.Pipelined(2)` | 设备死锁，错误码 507015 | **否决** | opt_log R5e |
| 12-02 | r10：路由 `works <= 8` | `_build_simt` / `_build_cube` 分流 | kv1k −31.8%、kv512 −31.2%，其余 5 个 case 0%（区间重叠） | 落地 | opt_log R5g/R5h |
| 12-02 | r11：PV 不满页保护 | `use_cube_pv` 要求满页且 `rows_max % 64 == 0` | 回归 12 passed / 1 skipped | **落地**，md5 `0ab2dd59`（当前生产） | opt_log R5i |

补充说明：

- **r5/r6 失败的根因**：`main_kernel` 被拆成 AIC / AIV 两段，Cube 的 L1 不能从 AIV 的 UB
  取数，两段只能通过 GM 通信。r7 起 Q、K 都改为 GM→L1。
- **r8 不能按形状分流的原因**：b2 与 kv1k 的 page、length、dim、heads 完全相同，
  r8 却一个 +31.6%、一个 −31.7%。差异来源（`block_table` 的 slot 分布）没有解释。
- **r9 的事故**：`kill -9` 使脚本 trap 未执行，生产一度被留成 r9，已从 BAK 恢复为 `4ff37f61`。
  随后发现数值比较器读的是上一次留下的 dump，打印了假的 PASS；`run_num_r5_cubeqk.sh`
  已改为跑前清空 A/B 目录。
- **r10 的时间去向**：多出的时间在向量 pipe（vec .85，mac .012），随 `works` 线性放大。
  head 融合和拆成两个 kernel 都不可行（在线 softmax 跨页）。

### 2.4 已落地改动汇总

| 改动 | 落地时间 | 数值 | 冷 A/B（相对原始基线） |
|---|---|---|---|
| K 行跨距 +16；lanes 128；grid 56 | 11-28～11-30 | 逐位一致 | −19.2%～−59.4%（7/7） |
| Cube 路径，`works <= 8` 时启用 | 12-02 | `1e-3` 口径 0 超差，`max\|d\|` ≤ 1.22e-4 | kv1k、kv512 相对上一版 −31.8% / −31.2% |

### 2.5 被否决或阻塞的候选

| 候选 | 类型 | 原因 | 重新打开的条件 |
|---|---|---|---|
| head-group 3D 切片 | blocked | TileLang 切片拷贝语义不支持 | 编译器支持多变维切片拷贝 |
| 并行 exp | 否决 | 收益仅约 2%，且缺向量核内 lane 屏障 | 平台提供向量核内屏障，且收益结构改变 |
| K 转置装载 | 否决 | `transpose=True` 不生效 | 编译器修复 |
| 全 kernel Cube（不分流） | 否决 | 大批量回退 30%～36% | 能解释 b2 与 kv1k 的差异并找到选择器 |
| Cube staging 自动流水 | 否决 | 设备死锁 | 编译器修复多缓冲与 SimtVF 屏障的组合 |
| 单页 QK^T 改 Cube | 暂缓 | 1.067×，低于 10% | — |

### 2.6 未尝试的方向

- b2 与 kv1k 差异的诊断（slot 分布 / 访存局部性）。这是把 Cube 路径扩大到更多 case 的前提。
- Cube 路径的 MFU/MBU 复测。
- 迁移到 910B 时的重标定：AIV 为 40 核，grid 需从 56 改为 40；UB 为 192 KB，
  K 行跨距 +16 是否可行需要重新验证。910B 先验表把 MHA 的 grid 方向标为 R（需重标定），
  K 行 padding 标为 A\*（已使用但未记账）。来源：`reports/910B-11算子映射-20261202.md`。

### 2.7 踩坑记录

1. **数值门禁必须固定随机种子。** `num_dump.py` 最初未设种子，`workload.materialize()`
   用 `torch.randn` 生成输入，A/B 两次进程拿到的输入不同，baseline 自比都有 0.18–0.40 的差异。
   已加 `--seed 1235`。任何"数值失败"都应先跑一次 baseline 对 baseline。
2. **数值比较器可能读到陈旧结果。** B 臂运行失败时，比较器会读上一次留下的 dump 并打印
   PASS。跑之前要清空输出目录。
3. **`kill -9` 会跳过恢复生产文件的 trap。** 强杀之后要核对生产文件的 md5。
4. **改之前先确认调用链。** 本轮其他算子出现过改了不被默认路径读取的常量、测出 0% 才发现的情况。
5. **UB→L1 的 ND→NZ scatter 要求静态 shape。** `rows` 动态会报
   `ND->NZ scatter requires static shape`，要改用 `rows_max`。

### 2.8 来源不一致与待确认

| # | 事项 | 说明 |
|---|---|---|
| 1 | 数值门禁口径在两轮之间变了 | 第一轮按逐位一致（`bytes_equal`）判定；第二轮 Cube 路径按算子验收容差 `1e-3` 判定。Cube 路径不是逐位一致的。对外说明时需要写清楚用的是哪个标准。 |
| 2 | Cube 方向的结论已过时 | `reports/复盘-11算子优化-20261130.md`、`reports/收口-11算子-20261130.md`、`reports/910B-11算子映射-20261202.md` 仍把 Cube page-GEMM 记为"非 bit-exact，拒绝 / X"。12-02 的 r10/r11 已按 `1e-3` 口径落地。 |
| 3 | "grid 56 不能单独改"的说法可能有误 | `910B-11算子映射` 和 `910B入队草稿` 写的是"`_BLOCKS=56` 单独 7/7 数值失败，必须与 padding/lane 联动"。opt_log 在 11-28 已确认那次失败是未设种子的假阴性，重验 7/7 逐位一致。 |
| 4 | "MHA 已有证据关闭"的结论已被推翻 | `reports/复盘-第二轮-20261201.md` 把 MHA 列为"有证据关闭"，同一时间段 R5 开始的 Cube 工作又拿到了 −31%。 |
| 5 | 11-26 第一轮候选的内容不明 | 只知道 7 case `max\|d\|` 0.19–0.40、已回退。差异幅度与未设种子问题的表现一致，是否同一原因待确认。 |
| 6 | Cube 路径的收尾记录缺失 | opt_log 写"回归与 cold MFU/MBU 随后补"。回归已补；MFU/MBU 复测在 `reports/` 中没有记录。`perf_records.jsonl` 最后更新于 11-30，不含 Cube 路径的结果。 |
| 7 | Cube 路径落地没有进入任何报告 | `reports/` 中检索不到 `0ab2dd59`、`r11`、`works <= 8`。 |

### 2.9 关联文件

- 任务日志：`tasks/mha-page-gemm-opt/perf_opt/opt_log.md`
- 候选源码：`tasks/mha-page-gemm-opt/perf_opt/MHADecodePagedWithKVCacheFwdOp_r*.py`
- 基线存档：`tasks/mha-page-gemm-opt/perf_opt/MHADecodePagedWithKVCacheFwdOp.baseline.py`
- 性能记录：`tasks/mha-page-gemm-opt/perf_opt/perf_records.jsonl`（截至 11-30）
- 冷 A/B 数据：`tasks/mha-page-gemm-opt/perf_opt/ab_padk16_lanes128/`、`ab_r10router/`
- MFU/MBU 数据：`tasks/perf-baseline/optimized_mfu_mbu_20261130/MHADecodePaged*/summary.json`
- 报告：`reports/优化方案-11算子-20261125.md`、`reports/优化第三轮-11算子-20261126.md`、
  `reports/优化结果-11算子-20261126.md`、`reports/复盘-11算子优化-20261130.md`、
  `reports/MFU-MBU-优化后-cold-20261130.md`、`reports/尾波消除-11算子-20261130.md`、
  `reports/复盘-第二轮-20261201.md`、`reports/910B-11算子映射-20261202.md`

### 2.10 维护约定

每完成一轮优化，更新三处：2.3 的历程表、2.4 的落地汇总、第一部分的对外版。
`perf_records.jsonl` 和本文件要同步更新。
