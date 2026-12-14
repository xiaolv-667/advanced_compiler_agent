# MLAVarlenBwdOp — Stage 4 task perf9：BN=64 + L0A 第二版本（P0）／BN=32（P1）

- 算子：`MLAVarlenBwdOp`（packed/THD MLA prefill backward）。一次调用 = `Range`×2 + `ZerosLike` +
  N×`_bwd_main`（按 head slab 多次 launch）+ `_delta_main` + `_dq_land_main`。
- 本轮唯一合法基线 = **当前部署件**（wrapper 实际 import 的文件）
  `examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py`，
  sha256 **`e48c8c956557841acd6c37871e2a5671afac87faba1c9c232808e1a34abf3645`**（= perf8 `final-tile-inner`）。
  该文件逐字节复制为 `perf_opt/baseline_deployed.py`，`make_candidates.py` 每次生成候选前断言此 sha。
  `_delta_kernel.py`（`a2e3982e…`）/ `_dq_land_kernel.py`（`1060c4e5…`）为部署体逐字节副本，本轮不改。
- 平台 / 口径：`ascend-950pr-9579`（cube 28 / vector 56，UB 253 952 / L1 524 288 / L0C 262 144 /
  L0A 65 536 / L0B 65 536 B），tilelang 0.1.15 / CANN 9.2.1 / compiler 12.3.0，单卡串行；
  **msopprof kernel `Task Duration(us)`**，`T_op` = 一次调用全部 launch 之和（= 生产 `t_op_us`），独立进程 2 次取中位，
  最终 winner 3 轮冷测（每轮 1 GiB cache flush）取中位。
- 本轮任务书：`examples/mla_varlen_bwd/AUDIT_PERF9.md`。判决阈值：相对 current best **≥3%** 才算 gain，
  <3% 按 `no_gain` 记录（与 perf8 同口径）；任何“变快但门禁红”作废；任何 sample >2× median 整趟作废。
- 任务预算：`max_stage4_experiments=3`、1 次子代理调度；本文件逐分支记录，未做项如实列在 §5。
- 本任务目录**没有** DESIGN.md（`.stage_state.json` 指向的 `examples/mla_varlen_bwd_perf9/DESIGN.md` 不存在）：
  设计依据取 perf8 `perf_opt/opt_log.md` 与本轮 `AUDIT_PERF9.md`，故无「设计期估算 vs 实测」偏差行可回填。

## 0. Phase 0 — 上下文与首轮必查项

- 算子类型：**mix**（Cube 5 GEMM + Vector epilogue（SimdVF） + L0C→UB `dual_copy` + dQ store-atomic）。
- 当前体结构（部署件）：`BLOCK_N=96`、`_BM=64`、`_HN=48`、`_STAGES=2`（= **3 个静态半体** A/B/C 的
  `n_third` 循环，UB 半区按 A→`st_u0`、B→`st_u1`、C→`st_u0` 轮转），tile-inner 网格解码，
  L0A/L0B/L0C **全部单版本**（L0A 49,152/65,536；L0B 61,440/65,536；L0C 221,184/262,144）。
- 首轮必查（pattern-library 命中，`kb_search "L0A 双缓冲 alloc_l0a 多版本"`）：
  - `CONST-950-cube-queryloop-stages3-knee`（origin_task `mla_varlen_bwd-…20261125T063532Z`）：
    同族「5 GEMM + 向量 epilogue + 原子 store」形态，每迭代 cube 0.80 / mte1 0.68 / mte2 1.18 份额，
    **L0 单版本 + L0B 只剩 4 KiB** 的边界已被记录；其单价与拐点**只对 head 内层网格成立**（条目内已有更正）。
  - `TRAP-950-l0-region-zero-origin`（origin_task `mla_dense_bwd-…20261207T025656Z`）：
    一个 L0 buffer 只能一种 layout（`transpose_A` 决定）、`T.gemm` 的 L0 region 必须零原点、
    L0C→UB `dual_copy` 两轴均需零原点 ⇒ **P0 必须用两个独立的 `T.alloc_l0a`，不能切片复用**（本实现照此）。
  - `VP-2026-0193/0194`（pending，dense bwd）：`BN` 上界由 L0A 决定；改 tile 参数前先做三级预算审计。
- 版本失效核对：本轮 `toolchain_stamp = 7a52f2f1…` 与上述条目一致 ⇒ 无需 `kb_stale_check` 重验。

### 0.1 L0 三级预算（本轮 P0/P1 的容量前提）

| 缓冲 | BN=96（当前体） | BN=64（P0） | BN=64 ×2 | BN=32（P1） | BN=32 ×2 |
|---|---:|---:|---:|---:|---:|
| L0A `a_k`（BN×192×2） | 36,864 | 24,576 | — | 12,288 | — |
| L0A `a_t`（BN×64×2） | 12,288 | 8,192 | — | 4,096 | — |
| **L0A 合计 / 65,536** | **49,152（75%）** | **32,768（50%）** | **65,536（100%）** | 16,384（25%） | 32,768（50%） |
| L0B `b_lo`（**BM×192×2，与 BN 无关**） | 24,576 | 24,576 | — | **24,576** | — |
| L0B `b_hi`（192×BN×2） | 36,864 | 24,576 | — | 12,288 | — |
| **L0B 合计 / 65,536** | **61,440（94%）** | **49,152（75%）** | **98,304（✗ 150%）** | 36,864（56%） | 73,728（✗ 113%） |
| L0C 合计 / 262,144 | 221,184（84%） | 163,840（63%） | 327,680（✗ 125%） | 81,920（31%） | — |

**审计勘误（本轮实现前发现）**：`AUDIT_PERF9.md` §3 的 L0B 表把 `b_lo` 写成 `BN×192×2`（BN=32 记 12,288），
但本 kernel 的 `b_lo = T.alloc_l0b((_BM, dim_qk), dt)` = `(64,192)`，**与 BN 无关 = 24,576 B**。因此：
- BN=64：L0B 双版本 98,304 B ✗（审计结论不变）；
- **BN=32：L0B 双版本 73,728 B ✗（审计表所写的 49,152 ✓ 不成立）**——P1 若要做，只能双 `b_lo`
  （24,576×2 + 12,288 = 61,440，94%），`b_hi` 必须保持单版本。
- L0C 双版本在 BN=64 也要 327,680 ✗（审计的「L0C 245,760 可放」按 2×221,184 之外的算法也不成立；
  实际 L0C 单版本已够，本轮不动）。

### 0.2 编译探针（探针阶梯第 1 级：compile-only）

`perf_opt/probe_compile.py`（batch=8/H=32/D_qk=192/D_v=128/total_kv=32768，token 数与 8x4k workload 同量级）：

| 变体 | build | 生成码 L0A 偏移（bf16 元素） | 结论 |
|---|---|---|---|
| `baseline_deployed.py` | OK 39.0 s，1541 行 | `l0a+0`（a_k）、`l0a+24576`（a_t） | 基线 |
| `c_p0a.py`（BN=64 + 2 版本） | **OK 37.5–38.0 s，1563 行** | `+0` a_k0、`+12288` a_k1、`+24576` a_t0、`+28672` a_t1 = **32,768 元素 = 65,536 B = 100% L0A** | **编译接受 100% L0A**，无需回退 |
| `c_p0b.py`（P0b，体内乒乓） | OK 37.5 s，1549 行 | 同上 | 编译接受 |
| `c_p0ctl.py`（BN=64 单版本） | OK 40.4 s，1541 行 | 同基线布局 | 对照组可编译 |

三个候选的编译告警与基线**逐条相同**（`Z3 scheduling failed … falling back to topological sort`、
`flag-id high-water mark 11/10/9 > 8`）⇒ 本轮没有引入新的调度降级。
生成码核验（`logs/r0_probe/{p0a,ctl}_src.cce`）：p0a 中 `a_k0/a_k1/a_t0/a_t1` 四个区域各有独立偏移，
body B 的首个 `asc_copy_l12l0a` 使用 `l0a+12288`（a_k1）且其前驱 M 事件与 body A 的 `l0a+0` 链**不同 id**，
即两个版本在事件图上确实是解耦的（拓扑序仍决定实际重叠量，见 §2 实测）。

## 1. Baseline（本会话实测，逐 tune workload）

`perf_records.jsonl` `phase=baseline`、`candidate_id=baseline-prod`，2 次独立进程中位（`profiles/r0_base/`）。
基线件 sha256 `e48c8c95…`（= 部署件 = perf8 `final-tile-inner`），`make_candidates.py` 生成候选前断言该 sha。

| workload_id | dtype | T_op(µs) | main(µs) | ZerosLike | delta | land | us/迭代 | spread |
|---|---|---|---|---|---|---|---|---|
| ds-v3-mixed-bfloat16 | bf16 | 216 643.0 | 210 203.9 | 1 930.7 | 1 384.2 | 3 148.4 | 1.5610 | 0.02% |
| ds-v3-8x4k-bfloat16 | bf16 | 96 359.6 | 89 813.6 | 1 960.4 | 1 410.0 | 3 208.2 | 1.7442 | 0.07% |
| ds-v3-8x4k-float16 | fp16 | 96 379.9 | 89 807.0 | 1 959.5 | 1 417.8 | 3 212.2 | 1.7441 | 0.03% |
| kimi-k2-4x8k-bfloat16 | bf16 | 83 955.1 | 80 650.0 | 958.2 | 752.3 | 1 603.4 | 1.5902 | 0.02% |

与 perf8 final（216 644.1 / 96 356.8 / 96 378.5 / 83 945.0）差 ≤0.02% ⇒ **跨 session 基线成立**，可直接对账。

| workload_id | cube | mte1 | mte2 | fixpipe | scalar | mte1 活跃带宽 | mte2 活跃带宽 | aiv_mte2 |
|---|---|---|---|---|---|---|---|---|
| ds-v3-mixed | 0.4974 | **0.4370** | 0.4376 | 0.3606 | 0.0896 | **300.6 GB/s** | 118.6 GB/s | 0.0774 |
| ds-v3-8x4k-bf16 | 0.4617 | 0.4034 | 0.4412 | 0.3517 | 0.0934 | 298.9 | 116.8 | 0.0701 |
| ds-v3-8x4k-fp16 | 0.4617 | 0.4032 | 0.4409 | 0.3505 | 0.0934 | 299.1 | 116.9 | 0.0697 |
| kimi-k2-4x8k | 0.4917 | 0.4347 | 0.4120 | 0.3422 | 0.0905 | 300.4 | 124.8 | 0.0726 |

**本轮的现象读数（决定 P0 的两个数）**：
1. `aic_mte1_active_bw ≈ 300 GB/s` 已顶到 per-core L1→L0 roofline（与 perf8 §4.2 一致）⇒ **MTE1 的字节数就是它的时间**：
   每迭代 mixed 217 088 B（a_k 86 016 + a_t 12 288 + b_lo 40 960 + b_hi 77 824）= 0.682 µs；
   BN=64 时每迭代 172 032 B = 0.572 µs，但**迭代数 ×1.5** ⇒ 归一化到 96 key 行 = **258 048 B（+18.9%）**。
2. 每迭代墙钟 1.561 = cube 1.15 + **mte1 的 0.41（60% 暴露）** + 其余重叠。P0 要成立，双版本必须把暴露量从
   0.41 压到 **≤0.24 µs（≤42%）** 才能抵掉 BN=64 的 +18.9% 字节代价（+3% 需要 ≤0.242）。这是本轮的先验判据。

### 1.1 本轮候选（严格按 AUDIT_PERF9 §4，不扩项）

| 分支 | 单一优化点 | 与 base 的差异 | 状态 |
|---|---|---|---|
| **P0 `p0a`** | BN=64 + L0A 第二版本（**半体轮转** A→a_k0/a_t0、B→a_k1/a_t1、C→a_k0/a_t0） | `BLOCK_N 96→64`、`a_k/a_t` 各两个静态版本、6 个 `_gradients` + 3 个 `_scores` 调用点按半体选版本；tile-inner / dq store-atomic / SimdVF epilogue / `head_slab=32` / `a2_fast` 全部不变 | **已实测** |
| P0b `p0b` | 同一机制的最大实现：两个版本在**半体内部**乒乓（k→v0、v→v1、pT→v0、dsT→v1） | 同上 + `_scores/_gradients` 体内部换缓冲 | 备选（仅当 P0 <3%） |
| P0ctl `p0ctl` | 对照：只改 `BLOCK_N 96→64`（L0A 单版本） | 一行常数 | 备选（归因用） |
| P1 | BN=32 + L0A 双版本 + **b_lo** 双版本（审计表勘误见 §0.1） | — | 仅当 P0 ≥3% 才做 |

已按任务书判死、本轮**不重试**：dq 原子 head-major/rank-2、qT/doT 填充流/k-major-B、query-stationary、两遍 dq、
BN=128、ZerosLike 消除、首个写回非原子、块尾 SIMD 窄化、原子只搬 AIV/UB、删 EP、V=1、kT 常驻 L0B、
(64,64) 三槽、rank-2 地址改写、`T.Pipelined`/自动多缓冲、手写 L1 双缓冲（第 4 块活 L1 的 GM→L1 写已知 SIGSEGV）。

### 1.2 测试侧常量随 `BLOCK_N` 的联动（首轮实测撞到，已披露）

第一次跑 `c_p0a.py --level L0` 时 **L0-11b store-atomic-multi-launch 两条手臂 FAIL**：

```
[L0][FAIL] L0-11b store-atomic-multi-launch-prefilled -- max_diff=nan
           launch plan: tiles=17 != expected 11 (batch=1, total_kv=1024, heads=64)
```

这不是数值失败：`_case_atomic_contract` 的 `expect={"tiles": 11, "max_grid": 352}` 是按 **BN=96** 写死的
（`1024//96+1=11`、`11*32=352`），BN=64 时同一公式给 `17 / 544`，而**被检查的契约本身（2 个 launch、
prefilled dq_acc 只清一次、逐请求对比）完全不变**。同类写死量共 11 处（L0-11b / L0-24 / L0-17/18/19 /
G1 / G2 / G3a / G3b / L1-7 / L1-8 的 `tiles`、`max_grid`、`idle`），全部是 `tile_upper_bound(total_kv, batch)`
与 `tiles*slab` 的算术副本。

**处理（与 perf8 §6 第 3 条同一纪律）**：把 11 处字面量替换为**与内核 plan 同一个公式**
（`tile_upper_bound(总kv, batch)`、`*slab`、`idle=(launches*slab-H)*tiles`），不改任何数值判据、不放松阈值、
不删用例（`make_candidates.py::patch_test_plan_constants`，每个替换都断言锚点唯一）。**此改动只在测试侧**，
kernel 体（`_bwd_main`）与 perf 无关；`_GRID_MAX_MS=45.0` 的 G4 tripwire 不动（BN=64 体实测仍在 ~90–100 ms 量级，
保 2× 余量）。教训与 perf8 的 `_GRID_MAX_MS` 同类：**凡是内嵌"本体会 / 不会这么快"常数的 guard，
在 tile 参数变更后必须与被测体重新绑定**。

> 补充：`_case_launch_plan`（L0-20）另有 3 处同类字面量（"最大合法 token 数" `(65,535-8)*96`、
> 自动缩 slab 的 `(31, 65_348, 5)`、多 launch 几何 `(11, 32, 352, 2)`），一并改成
> `(65_535 - 8) * BLOCK_N` / 由 `tile_upper_bound` 与 cap 派生的结构式。合计 **14 处**测试侧常量。

## 2. Round 1 — P0（BN=64 + L0A 第二版本）

### 2.1 候选 vs current best（平台 `T_op`，2 次独立进程中位；同一 harness、同会话）

| workload_id | current best（baseline `e48c8c95`） | **r1 `p0a` = BN=64 + L0A ×2** | Δ | L0 |
|---|---|---|---|---|
| ds-v3-mixed-bfloat16 | 216 643.0 | **241 465.4** | **+11.46%（回退）** | 29/29 PASS |
| ds-v3-8x4k-bfloat16 | 96 359.6 | **105 108.4** | **+9.08%（回退）** | 29/29 PASS |

精度：`c_p0a.py --level L0` **29/29 PASS**，`max_diff=0.127985`（与基线同值，数值等价：
L0A 只换缓冲身份，GEMM 顺序与累加器不变）。**门禁绿、性能回退 ⇒ 按判决规则不采纳。**

### 2.2 机制归因（逐管道，`profiles/{r0_base,p0a_cand}/`）

每迭代口径（BN=64 的迭代数是 1.49–1.50×）：

| 指标（每迭代） | baseline BN=96 | p0a BN=64 | Δ |
|---|---:|---:|---:|
| wall | 1.5610 | **1.1702** | **−25.0%** |
| cube | 0.776 | 0.517 | −33.4%（= 2/3 key 行，**线性于工作量**） |
| mte1（L1→L0） | 0.682 | 0.578 | −15.2%（字节 −20.7%，但带宽 300.6→279.4 GB/s **−7.1%**） |
| mte2（GM→L1 填充） | 0.683 | **0.700** | **+2.5%（几乎不随 BN 缩小）** |
| fixpipe（L0C→UB/落盘） | 0.563 | 0.545 | −3.2%（也几乎不随 BN 缩小） |
| scalar 份额 | 0.0896 | 0.1167 | +30% |
| 迭代数（mixed） | 3 770 496 | 5 623 296 | **×1.491** |

- **总时间账**：每迭代省 25%，迭代数 ×1.49 ⇒ 净 **+11.5%**。
- **机制读数 1（决定性）：每迭代成本里有一大块不随 `_BN` 缩小。** q/do 的 GM→L1 填充（每迭代 81 920 B）
  与 `fixpipe`（L0C→UB `dual_copy` + UB→L1 + 尾块落盘）都是**按查询块（`_BM=64` 行）计费**，与 key 行数无关；
  BN 减半 ⇒ 这些字节的**总量 ×1.5**。实测 mte2 份额 0.4376→0.5985、fixpipe 0.3606→0.4654，
  **mte2 在 BN=64 下成为最长管道**（0.700 µs/迭代 > cube 0.517）。
- **机制读数 2：L0A 第二版本没有兑现重叠。** baseline 的「wall − cube」= 1.561−0.776 = **0.785 µs**，
  p0a = 1.170−0.517 = **0.653 µs**；两边的 mte1 时间分别是 0.682 / 0.578 —— 即 **mte1 基本全程串行在
  cube 之后**，第二版本只让每个半体的**第一次** fill（k）有机会与前一半体的 GEMM 重叠，其余 3 次 fill
  （v / pT / dsT）仍是同缓冲 WAR。绝对暴露只降 0.13 µs，**相对暴露没变**。
  这与 perf8 §4.2「MTE1 未重叠的 0.41 µs 来自 L0A 单缓冲容量墙」的归因**不符**（§4 给更正）。
- 裁决：`no_gain`（负向）。按预算用余下 2 个实验做**归因**（§3）：`p0ctl`（只改 BN=64、L0A 单版本）
  分离「BN=64 的代价」与「第二版本的收益」；`p0b`（同 BN=64，但两版本在**半体内部**乒乓，机制的最大实现）
  判定「L0A 双缓冲在此结构能否兑现」。

## 3. Round 2 — 归因分支 `p0ctl`（BN=64、L0A 单版本）

### 3.1 候选 vs current best（同会话，2 次独立进程中位）

| workload_id | current best | r1 `p0a`（BN=64 + L0A×2） | r2 `p0ctl`（BN=64 单版本） | `p0ctl` vs best | **`p0a` vs `p0ctl`（= 第二版本的价值）** | L0 |
|---|---|---|---|---|---|---|
| ds-v3-mixed-bfloat16 | 216 643.0 | 241 465.4 | **259 905.0** | **+19.97%** | **−7.10%** | 29/29 PASS |
| ds-v3-8x4k-bfloat16 | 96 359.6 | 105 108.4 | **111 627.4** | **+15.85%** | **−5.84%** | 29/29 PASS |

`c_p0ctl.py --level L0`：**29/29 PASS**，`max_diff=0.127985`。

### 3.2 结论：第二版本确实值 6–7%，但 BN=64 自身要 +20%

| 量 | mixed | 8x4k-bf16 |
|---|---:|---:|
| BN=64 的代价（`p0ctl` vs baseline） | +19.97% | +15.85% |
| L0A 第二版本的价值（`p0a` vs `p0ctl`，同 BN 的干净 A/B） | **−7.10%** | **−5.84%** |
| 净效果（`p0a` vs baseline） | +11.46% | +9.08% |

- **机制成立**：同一 `_BN` 下，把 `a_k/a_t` 各加一个静态版本（半体轮转）确实拿回 5.8–7.1%，
  与 `AUDIT_PERF9.md` §4 给该机制的预期区间（5–10%）一致。**这条推翻了"L0A 双版本无效"的可能读法**：
  它在 BN=64 下有效，只是被 BN 的代价吃掉。
- **账本对得上**：每迭代 wall 1.2619（`p0ctl`）→ 1.1702（`p0a`），差 **0.092 µs**；
  半体第一次 fill（k，24,576 B @300 GB/s ≈ 0.082 µs）刚好可以藏进前一半体的 GEMM（§2.2 机制读数 2）。
- **BN 的代价不是可调的 tiling 参数，而是"每查询块固定成本"**：`mte2`（q/do 的 GM→L1 填充 81 920 B/迭代）
  与 `fixpipe` 按 `_BM=64` 查询块计费，BN 减半 ⇒ 这部分总量 ×1.5；`p0ctl` 的 mte2 份额 0.4376→0.5947
  （mixed），成为最长管道。**BN=64 不可能靠 L0A 缓冲赢回来。**

### 3.3 P1（BN=32 + L0A/L0B 双版本）—— 按预算与判据**不执行**（用实测代价模型排除）

任务书规定 P1 仅在 P0 ≥3% 时进行；P0 为 **+11.46%（负向）**，已触发"不继续参数级候选"的条件。另用本轮
实测的代价模型给出量化预期（**这是外推，不是实测**）：BN=32 时迭代数 ×2（相对 BN=96 为 ×2.98），
每查询块固定成本（mte2 0.70 + fixpipe 0.55 + scalar）总量 ×2.98，必然落在 BN=64 的 +20% 之外更远，
且 L0B 双版本在 BN=32 也只有 `b_lo` 可双（§0.1 勘误），`b_hi` 仍单版本 ⇒ 结构上不可能翻盘。
若后续任务要重估该点，必须先把"每查询块填充字节"降下来（例如把 q/do 填充移出内层循环或复用跨 tile 的 L2 命中），
而不是继续缩小 BN。

## 4. Round 3 — 扩展分支 `p0c`：同一机制用在 BN=96（**任务书清单之外，附理由**）

### 4.1 为什么值得第 3 个实验（偏离任务书候选清单的披露）

任务书的候选清单是 P0（BN=64 + L0A×2）与 P1（BN=32）。本轮的实测把这两条都判死后，出现了一个
**清单未预料到的组合**：第二版本本身值 6–7%（§3.2 的干净 A/B），代价全部来自 BN=64。
于是唯一还没有被实验排除、且**有可能赢**的点是：**在部署体 BN=96 上给 L0A 加一块 `(BN,64)` 缓冲**。

- 容量：`a_k 36,864 + a_t 12,288 + a_p 12,288 = 61,440 B（94%）` ⇒ 不需要减 BN；
- 机制：`a_k` 在同一半体内被 k / v / pT / dsT 依次复用，每次 fill 都要等前一个 GEMM（同缓冲 WAR）。
  把 **pT（dV 的 A 操作数）** 挪到独立 `a_p`，则 pT 的 fill 与前两个 GEMM 解耦；`a_k` 的最后一个读者
  也随之退到 dP GEMM，**dsT 的 fill 可与 dV GEMM 并行** ⇒ 每半体 4 次 L0A fill 里有 2 次（而非 1 次）被解耦。
- 预期（按 §3.2 的单次 fill 0.04 µs 量级外推）：**−3…−5%**，刚够噪声门槛 3%。**这是外推，判定以实测为准。**
- 纪律：仍是"L0A 多版本把 MTE1 与 cube 重叠"这一个优化点（与 P0 同一机制、同一 `T.alloc_l0a` 形态），
  没有引入第二个机制；改的是应用点（BN=96）而不是优化点。故记为 **P0 的扩展点 `p0c`**，不改变 P1 的结论。

### 4.2 实测（WINNER）

| workload_id | current best | **`p0c`** | Δ | L0 |
|---|---|---|---|---|
| ds-v3-mixed-bfloat16 | 216 643.0 | **193 427.2** | **−10.72%** | 29/29 PASS |
| ds-v3-8x4k-bfloat16 | 96 359.6 | **87 913.0** | **−8.76%** | 29/29 PASS |

精度：`c_p0c.py --level L0` **29/29 PASS**，`max_diff=0.127985`（与基线逐位同值 ⇒ `dk/dv` 逐位、
`dq_acc` 同值——只换了缓冲身份，GEMM 顺序与累加器完全不变）。

**机制归因（每迭代，管道时间几乎不变、只有重叠变好）**：

| 指标（每迭代，mixed） | baseline | p0c | Δ |
|---|---:|---:|---:|
| wall | 1.5610 | **1.3880** | **−11.1%** |
| cube | 0.776 | 0.779 | +0.4%（工作量不变） |
| mte1 | 0.682 | 0.687 | +0.7%（字节不变，299 GB/s 仍顶 roofline） |
| mte2 | 0.683 | 0.692 | +1.3% |
| fixpipe | 0.563 | 0.591 | +5.0% |
| **五管道忙时之和** | 2.704 | 2.749 | +1.7% |
| **重叠率（1 − wall/管道和）** | **42.3%** | **49.5%** | **+7.2 pt** |
| cube 份额 | 0.4974 | 0.5610 | +12.8% |

- **每一条管道忙时都没变，wall 掉了 11%**：这是"去掉串行化"而不是"少做工作"的干净证据。
  8x4k 同形（1.7442→1.5796，−9.4%；cube 0.805→0.811、mte1 0.704→0.710、mte2 0.770→0.778，
  份额 0.4617→0.5133）。
- **比外推更赚的原因**：原估计只算"pT 的 fill 0.041 µs + dsT 的 fill 0.041 µs"，实测每迭代省 0.173 µs
  （mixed）。多出来的部分是**事件链本身变短**：pT 不再与 score/dP 两条 GEMM 共用 M→MTE1 事件，
  dV GEMM 也不再被 `a_k` 的 WAR 拖在 dP GEMM 之后，dK/dQ 两条 GEMM 因此可以更早进入 M 管道
  （生成码核对：`logs/r0_probe/p0c_src.cce` 中 pT 的 `asc_copy_l12l0a(... +24576 …)` 前**没有**
  `asc_sync_wait(PIPE_M, PIPE_MTE1, …)`，而基线同位置有）。
- **L0A 用量 61,440/65,536（94%）**，L0B/L0C 未动 ⇒ 与 perf8「L0B 剩 4,096 B」的结论不冲突。

### 4.3 与 §2/§3 的关系（为什么前两个分支都负向而这一支为正）

| 分支 | BN | L0A fill 解耦次数/半体 | BN 代价 | 净 |
|---|---:|---:|---:|---:|
| `p0ctl` | 64 | 0 / 4 | +20.0% | +19.97% |
| `p0a` | 64 | 1 / 4 | +20.0% | +11.46% |
| **`p0c`** | **96** | **2 / 4** | **0** | **−10.72%** |

三行构成一个完整的价格表：**解耦一次 fill 值 5.8–7.1%（§3.2）/ 两次值 10.7%（本行），
而 BN 减半要付 20%**。所以正确方向是"在部署 BN 上挤重叠"，不是"缩 BN 换缓冲"。
（`p0b` 体内乒乓因此不再需要跑：它必须在 BN=64 上做，起跳点已经是 +20%，即使拿满也无法越过 0。）

## 5. 最终产物与门禁

### 5.1 完整精度门（`--level all`，61 例，在 winner 体 `c_p0c.py` 上）

| 层 | 结果 | 证据 |
|---|---|---|
| L0（含 manifest smoke 几何 L0-1/L0-2、store-atomic 契约 L0-11/11b、arm 等价 L0-12、launch-plan L0-20） | **29/29 PASS** | `logs/l0_p0c/L0.log` |
| L1 | **8/8 PASS** | `logs/l0_p0c/all.log` |
| L2 | **4/4 PASS** | 同上 |
| boundary（len=1/63/65/129/200、shift±、fp16、零 dout、len_q=0、多请求） | **12/12 PASS** | 同上 |
| G（G1 8x4k H=128 逐请求 / G2 mixed / G3a slab 映射 / G3b H=127 尾 slab / G4 tripwire） | **8/8 PASS** | 同上 |
| 合计 | **61/61 PASS，`[PRECISION_PASS] max_diff=0.127985`（= 基线同值），`[TIME] 1395.7 s`** | `logs/p0c_all.out` |

- **测试侧常量联动（已在 §1.2 披露）**：14 处 `tiles / max_grid / idle` 字面量改成与内核 plan 同一公式；
  G4 tripwire 阈值 `_GRID_MAX_MS=45.0` **未改**（p0c 的 8x4k 体仍在 ~82 ms，1.8× 余量），G4 PASS。
- `dk/dv` 逐位、`dq_acc` 同值：由 61 例中的逐请求/arm 等价对比承担（L0 的 `max_diff` 与基线逐位同值）。

### 5.2 最终文件

`perf_opt/MLAVarlenBwdOp.py`，sha256 **`58e66923cab1e8e9343d2d84c7bdc2bde53c1e137c5b29818ac64445b78ba551`**，
与 `c_p0c.py` **逐字节相同**（`diff -q` 空）。`_delta_kernel.py`（`a2e3982e…`）/`_dq_land_kernel.py`
（`1060c4e5…`）与部署体逐字节相同、本轮未改。
相对部署体（`e48c8c95…`）的全部差异 = **12 行**：

```diff
-            # ---- L0A/L0B: explicit operands, one version (L0B has 4 KiB left) --
-            a_k = T.alloc_l0a((_BN, dim_qk), dt)  # K-major: k / v / pT / dsT
+            # ---- L0A: three buffers (p0c); L0B: one version ----------------
+            a_k = T.alloc_l0a((_BN, dim_qk), dt)  # K-major: k / v / dsT
+            # task perf9 p0c: a third K-major (_BN,_BM) buffer for pT ...
+            a_p = T.alloc_l0a((_BN, _BM), dt)  # K-major: pT (dV operand)
-        T.copy(pT_p, a_k[0:_BN, 0:_BM])
+        # pT owns ``a_p``: this fill overlaps the dP GEMM instead of waiting on it.
+        T.copy(pT_p, a_p)
-        T.gemm(a_k[0:_BN, 0:_BM], b_hi[0:dim_v, 0:_BM], dv_c, transpose_B=True,
+        T.gemm(a_p, b_hi[0:dim_v, 0:_BM], dv_c, transpose_B=True,
+    def _gradients(pT_p, dsT_p, doT_p, qT_p, kT_s, a_k, a_t, a_p, b_hi, dq_c,   # + 6 个调用点传 a_p
```
（其余为解释性注释与 14 处测试侧 `expect` 常量的公式化。）

### 5.3 陈旧脚本说明

`perf_opt/{final_round.sh, round2.sh, l0_rest.sh, codegen_atomic.py, fix_l0_flags.py}` 是任务目录初始化时
从 perf8 复制的脚本，**本轮未使用**（其中前三个把路径写死到 `mla_varlen_bwd_perf8`，误跑会写进 perf8 的目录）。
本轮实际使用：`make_candidates.py`、`probe_compile.py`、`run_exp.sh`、`run_l0.sh`、`run_bench.py`、
`collect.py`、`mla_bwd_case.py`、`write_records.py`、`env.sh`。

## 6. Final Summary

### 6.1 最终产物与逐 workload 提升

最终文件 `perf_opt/MLAVarlenBwdOp.py`（sha256 `58e66923…`，与 `c_p0c.py` 逐字节相同），
一次调用 = `_delta_main` + 4×`_bwd_main`（H=128 时 head slab 32）+ `ZerosLike` + `_dq_land_main`。
final 记录 = **同一最终候选**、**3 个独立进程**、每次前写 1 GiB 驱逐 L2（`--flush-gib 1`）取中位。

## Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---|---|---|
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-mixed-bfloat16 | 216643.0 | 193400.8 | p0c-bn96-l0a-p |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-8x4k-bfloat16 | 96359.6 | 87902.8 | p0c-bn96-l0a-p |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-8x4k-float16 | 96379.9 | 87937.5 | p0c-bn96-l0a-p |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-4x8k-bfloat16 | 83955.1 | 75281.9 | p0c-bn96-l0a-p |

| workload_id | baseline_us | final_us | Δ |
|---|---|---|---|
| ds-v3-mixed-bfloat16 | 216 643.0 | 193 400.8 | **−10.73%** |
| ds-v3-8x4k-bfloat16 | 96 359.6 | 87 902.8 | **−8.78%** |
| ds-v3-8x4k-float16 | 96 379.9 | 87 937.5 | **−8.76%** |
| kimi-k2-4x8k-bfloat16 | 83 955.1 | 75 281.9 | **−10.33%** |

（4 行的 `duration_us` 与 `perf_records.jsonl` 的 `phase=final` 四行逐项一致；3 次重复的 spread
≤0.06%。候选轮（2 次重复）的 193 427.2 / 87 913.0 与 final 差 ≤0.03% ⇒ 冷测无系统性偏移。）

### 6.2 逐 workload 主 pass 与管道（final，`profiles/final/`）

| workload_id | main(µs) | ZerosLike | delta | land | us/迭代 | cube | mte1 | mte2 | fixpipe | aiv_mte2 |
|---|---|---|---|---|---|---|---|---|---|---|
| ds-v3-mixed | 186 938.9 | 1 925.0 | 1 387.1 | 3 149.9 | 1.3882 | 0.5610 | 0.4945 | 0.4995 | 0.4244 | 0.0967 |
| ds-v3-8x4k-bf16 | 81 308.8 | 1 959.3 | 1 416.4 | 3 211.7 | 1.5790 | 0.4961 | 0.4343 | 0.4764 | 0.3906 | 0.0906 |
| ds-v3-8x4k-fp16 | 81 345.7 | 1 961.1 | 1 405.3 | 3 212.1 | 1.5798 | 0.5131 | 0.4494 | 0.4939 | 0.4059 | 0.0913 |
| kimi-k2-4x8k | 71 972.9 | 957.7 | 727.0 | 1 603.7 | 1.4192 | 0.5531 | 0.4908 | 0.4667 | 0.4023 | 0.0899 |

- **MFU（按 perf8 §4.2 的同一换算）**：mixed `T_op` 193.4 ms ⇒ MFU ≈ 50.96% × 198.5/193.4 = **≈52.3%**
  （基线 46.7% ⇒ 已**超过**同族 dense 的 50.96% 参考线）；8x4k 87.9 ms（等价目标 68.6 ms）⇒ ≈39.8%（基线 36.3%）。
- **剩余空间**：每迭代 1.388 µs 中 cube 0.779（56%），mte1 0.687 / mte2 0.692 / fixpipe 0.591 全部仍 ≥0.59，
  重叠率 49.5%。下一层的杠杆是 **L0B 单缓冲**（每半体 3 次 `b_hi` fill 全部同缓冲 WAR：doT→qT→kT）与
  **`a_k` 的 2 次剩余 WAR**（v 与 dsT）；L0B 只剩 4,096 B、L0A 只剩 4,096 B ⇒ 两者都要**减缓冲尺寸或换布局**，
  属设计层（见 §7 建议）。

### 6.3 smoke / skip

| workload | 结论 |
|---|---|
| mla-varlen-bwd-smoke-bfloat16 / float16 | 精度：manifest smoke 几何由 L0-1/L0-2 覆盖，最终 `--level all` **61/61 PASS**；无性能记录 |
| skipped | 无 |

### 6.4 中止条件

`success`：最终候选在**全部 4 个 tune workload** 上非回退且都 ≥3%（−8.76…−10.73%），完整精度门 61/61，
实验分支 3 个（`p0a` / `p0ctl` / `p0c`）+ 1 个基线，未超 `max_stage4_experiments=3`。
`p0b`（同机制在 BN=64 体内的最大实现）**未跑**：`p0ctl`→`p0a` 已量出该机制 5.8–7.1% 的上限，
而 BN=64 的 +20% 起跳点使其不可能越过基线（§4.3 价格表），故把预算用在 `p0c`（同机制在 BN=96）。

### 6.5 `[DESIGN_LIMIT]` 判定：**不产出** `perf_feedback.md`

按 `_shared/standards/perf-feedback.md` §1 的双条件逐条核对：
- 条件①（设计层归因）：剩余空间（L0B 单缓冲、`a_k` 残余 WAR）确实指向 **L0 容量与操作数布局**这一设计层，
  但它**不是**本轮的性能天花板 —— 本轮已拿到 −8.8…−10.7%，且分解出的下一层（L0B 3 次 fill、a_k 2 次 fill）
  在现有容量下无合法解，属"下一轮设计裁决"而非"当前不可改进"。
- 条件②（结构性加速 >2x 或与设计假设直接矛盾）：**不满足**。最乐观上界 = 把 mte1/mte2/fixpipe 全部藏掉
  后的 1.388/0.779 = **1.78×**（<2×），且 mte2/fixpipe 是真实工作量，不可能全藏；
  也没有任何 DESIGN.md 假设被推翻（本任务目录无 DESIGN.md；perf8 §4.2 的"MTE1 未重叠来自 L0A 单缓冲"
  已被本轮的 `p0ctl→p0a` 干净 A/B **部分证实**：加一个版本确实拿回 5.8–7.1%，只是不足以补偿 BN）。
- ⇒ 双条件不成立，**禁止产出** `perf_feedback.md`。相关设计层信息以 §7 的"下一步建议"交付。

## 7. 下一步建议（给 conductor / 后续任务）

1. **采纳**：把 `perf_opt/MLAVarlenBwdOp.py`（sha `58e66923…`）作为 `_bwd_kernel.py` 放进
   `tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/`（wrapper 的 baseline/perf_opt
   切换块已指向 perf_opt，无需改动）；`_delta_kernel.py`/`_dq_land_kernel.py` 不变。随后跑
   `pytest tests/ops/test_mla_varlen_bwd.py -sv` 与 `TILEOPS_TASK_DIR=… python -m tileops.reporting.cli run
   --op MLAVarlenBwdOp --prof-mode msprof`（注意 `CG-950-msopprof-dbi-sigsegv`：mixed/kimi 的 report
   可能 exit -11/超时，遇阻记录并改用等价采集）。
2. **同族交叉校验（重要，且修正了本节的初稿）**：`MLADenseBwdOp` 的 L0A 在 BN=96 已经是
   **三块**（`a_k 36,864 + a_p 12,288 + a_t 12,288 = 61,440`，见 `VP-2026-0193` 的三级预算表与
   dense `opt_log` §3.1 的"`a_p` 与 `a_t` 不能共用（layout 由 `transpose_A` 决定）"）——即 **dense 一直
   把 pT 放在独立的 `a_p` 里，本轮 `p0c` 是让 varlen 收敛到 dense 的同族形态**。这从两个方向支撑本结论：
   ① 同一"5 GEMM + 向量 epilogue + 原子 store"形态在两份 kernel 上独立得到同一 L0A 布局；
   ② **dense 的 pT 早已独立，说明它没有"再摘一个操作数"的空间**（L0A 只剩 4,096 B），
   所以本轮的 −10.7% 是 varlen 补上了 dense 已有的解耦，而**同族真正未解的仍是 L0B 的 3 次 `b_hi` WAR**
   （dense 的 L0B 也是 61,440/65,536）。下一轮应对 L0B 做与本轮同一格式的"最小操作数缓冲"审计。
3. **本算子的下一层（设计层）**：剩余 1.388 µs/迭代中，`b_hi` 每半体 3 次 fill（doT→qT→kT）**全部同缓冲 WAR**，
   `a_k` 还剩 2 次（v、dsT）。L0B 只剩 4,096 B、L0A 只剩 4,096 B ⇒ 要再解耦必须**改布局或减尺寸**：
   - `b_hi`：`(192,96)` 可拆成 `(192,64)` + `(64,96)`？两段都是零原点的独立 K-major 区，
     dK 的 K 方向不切（切 K 会打断 L0C 累加），只有 dV（`dim_v=128`）与 dQ（`dim_qk=192`）的 B 是不同 K 段；
   - 或把 `doT/qT` 的两条转置填充换成 K-major B（perf8 r2b 已判 no_gain，但那是"减字节"视角；
     在本轮"解耦 fill"视角下它同时能去掉 `b_hi` 的两次 reload，**值得按新视角重测一次**——待验证假设）。
4. **不要重试**（本轮新增负向结论）：`BN=64 + L0A 双版本`（+11.46%）、`BN=64` 单版本（+19.97%）、
   `BN=32`（按 §3.3 的实测代价模型外推只会更差）。**缩 BN 换缓冲这条路在本算子关闭**；
   要拿 MTE1 重叠就在 BN=96 上加缓冲（本轮 −10.7%）。
5. **测试侧常量**：任何改 `BLOCK_N` 的后续任务必须同步 §1.2 列出的 14 处 `tiles/max_grid/idle`
   （`make_candidates.py::patch_test_plan_constants` 可直接复用）。

## 8. Skill Retrospective

### 8.1 流程问题

1. **「L0 容量墙」的两种解法必须一起估价：缩 tile 换缓冲 vs 原地加缓冲。**
   本轮任务书（以及 perf8 §5 的建议）把候选写成"BN=64 + L0 双缓冲"，隐含假设是"缓冲需要空间 ⇒ 必须缩 BN"。
   实测把这条假设拆开：**缩 BN 的代价（+20%，每查询块固定成本 ×1.5）比重叠收益（−7%）大一个量级**，
   而"在部署 BN 上再加一块小操作数缓冲"（`a_p`，12,288 B，用的是 BN=96 时 L0A 剩下的 16,384 B 里的 12,288）
   直接给了 −10.7%。**教训**：报"容量墙"之前，先把"要加的缓冲的**最小尺寸**"算出来
   （本例只需要一个 `(BN,_BM)` 的 pT 缓冲，不是整个 `a_k` 的副本），再比较两种解法的代价。
   这与 `VP-2026-0194`（先做三级预算审计）互补：审计"装不装得下"之外，还要审计"**装哪一块最赚**"。
2. **一个候选的"正/负"判决会掩盖机制的"有效/无效"判决。** `p0a`（BN=64+双版本）单独测是 +11.46%，
   若就此收手会写下"L0A 双版本无效"——而 `p0ctl`（同 BN、单版本）证明它值 6-7%。
   **教训**：当一个分支同时改了"容量前提"和"机制"两件事时，必须配一个只改前提的对照组，
   否则机制层面的结论会反向。本轮 3 个实验里专门花 1 个买这条归因，直接导出了 `p0c`。
3. **guard/期望常量与 tile 参数解耦不足（第二次实证）。** `BLOCK_N` 一改，内核自带测试套的
   **14 处** `tiles/max_grid/idle` 字面量全部失效（L0-11b 与 L0-20 各报一次假失败，各吃掉一轮 10-20 min 的 gate）。
   perf8 已经在 `_GRID_MAX_MS` 上踩过一次。建议把这类量**在源码里就写成公式**（本轮已改成
   `tile_upper_bound(...)` 形式并作为候选补丁保留），或给测试套加一条"所有 plan 期望值必须由
   `tile_upper_bound` 派生"的自检。
4. **`T.macro` 的缓冲参数是显式列表**：新加一块 L0 缓冲必须同时改宏签名与 6 个调用点
   （首次编译即 `NameError: a_p is not defined`，30 s 内定位，无浪费）。这条算工具链的良性反馈。
5. 无并发抢卡、无基线找错（每次生成候选前断言基线 sha `e48c8c95…`），同会话基线复测与 perf8 final 差 ≤0.02%，
   候选与 final 差 ≤0.03%，spread ≤0.07% —— 单卡串行 + 前台单进程纪律有效。

### 8.2 价值点提案（vp_type / 证据三件套）

| vp | vp_type | 内容 | evidence | repro | toolchain_stamp |
|---|---|---|---|---|---|
| CONST-950-l0a-third-buffer-mte1-overlap | **D** | MLA-varlen-bwd 主 pass（BN=96，5 GEMM/迭代，L0A/L0B/L0C 单版本）：把 dV 的 A 操作数 pT 挪到独立的第三块 `(BN,_BM)` K-major L0A 缓冲后，**每迭代 wall 1.561→1.388 µs（−11.1%）而五条管道忙时之和 2.704→2.749（+1.7%，不变）** ⇒ 收益全部来自重叠率 42.3%→49.5%。`T_op` mixed 216.6→193.4 ms（−10.73%）、8x4k-bf16 96.36→87.90（−8.78%）、fp16 −8.76%、kimi 83.96→75.28（−10.33%）。L0A 用量 61,440/65,536（94%） | `perf_records.jsonl`（baseline-prod vs p0c-bn96-l0a-p，phase=final 四行）、`profiles/{r0_base,p0c_cand,final}/`、`logs/l0_p0c/all.log`（61/61）、`logs/r0_probe/p0c_src.cce`（pT fill 前无 `asc_sync_wait(PIPE_M, PIPE_MTE1,…)`） | 本任务 `perf_opt/c_p0c.py` vs `baseline_deployed.py` 的 12 行 diff（待最小化为单 tile 探针） | `7a52f2f1…` |
| CONST-950-bn-shrink-vs-l0-multibuffer | **D** | 同一 kernel 的价格表（同会话 A/B）：BN 96→64 的**代价 +19.97%（mixed）/ +15.85%（8x4k）**（每查询块固定成本：q/do 的 GM→L1 填充 81,920 B/迭代 + fixpipe，迭代数 ×1.49）；L0A 第二版本（半体轮转）在同 BN 下值 **−7.10% / −5.84%**；两者叠加仍为 **+11.46% / +9.08%** | `perf_records.jsonl`（p0a-bn64-l0a-db、p0ctl-bn64-only 行）、`profiles/{p0a_cand,p0ctl_cand}/` | 同上（`c_p0a.py`/`c_p0ctl.py`） | `7a52f2f1…` |
| PL-950-l0-multibuffer-before-tile-shrink | **P** | 撞 L0 容量墙时，先算"要加的缓冲的**最小操作数尺寸**"再决定：能只加一块小操作数缓冲（本例 `(BN,_BM)`=12,288 B，占剩余空间 12,288/16,384）就**不要**缩 tile —— 缩 tile 会把所有"按查询块计费"的搬运/落盘成本按比例放大 | 上两条 D + §4.3 价格表 | 同上 | `7a52f2f1…` |
| BP_guard_constants_from_body_constants | **R** | tile 参数（`BLOCK_N`）变更必须同步测试侧所有由它派生的期望值（本例 14 处 `tiles/max_grid/idle`）；建议在源码中直接写成 `tile_upper_bound(...)` 公式而不是字面量，`--level all` 之前先 grep 数字常量 | §1.2 + perf8 `_GRID_MAX_MS` 的同类事故 | — | `7a52f2f1…` |
| BP_single_mechanism_pair_with_control | **R** | 一个分支同时改"容量前提"与"机制"时，必须配一个只改前提的对照组，否则机制层面的正/负结论会反向（本轮 `p0a` +11.46% 掩盖了机制 −7%） | §3.2 | — | `7a52f2f1…` |
| CASE-batch2-mla-varlen-l0a-third-buffer | **C** | MLA varlen bwd 的 L0A 第三缓冲案例（含"缩 BN 换缓冲"被证伪的价格表与 perf8 网格顺序案例的衔接） | 本文件 | — | `7a52f2f1…` |

**回写位置**：`knowledge/constants.md`（两条 D）、`knowledge/patterns-950pr-verified-forms.md`（P）、
`knowledge/cases.md`（C）。repro 的最小化（把主 pass 裁成 1 tile：相同 7 次 L1→L0 fill + 4 个 GEMM，
跑 `a_k` 复用 vs `a_k`+`a_p` 两版）**本轮未做**，已在条目中标注 `repro-missing`（待补）。

### 8.3 追加对拍：候选 vs **部署体**（`verify_parity.py`，同进程同输入；与 §5.1 的 golden 门互补）

`--level all` 是与 CPU golden 对比；这一组是**与部署体逐位对拍**（dk/dv 逐位、dq_acc ≤1e-3），
覆盖两套几何（`logs/parity/`）：

| 几何 | dk | dv | dq_acc | 判定 |
|---|---|---|---|---|
| smoke bf16 q=[256,384] kv=[256,384] H=8 | **逐位相同** | **逐位相同** | **逐位相同**（max_abs_diff=0） | `[PARITY_PASS]` |
| ragged bf16 q=[300,512,64] kv=[700,96,64] H=6 | **逐位相同** | **逐位相同** | max_abs_diff=3.05e-05，超容差格 0（基线自身 run-to-run 地板为 1.22e-04/7 格） | `[PARITY_PASS]` |

即：本轮只改 L0 缓冲身份，**数值与部署体完全一致**（含 dq 原子的到达顺序）；ragged 几何的
3.05e-05 小于基线自身重复运行的噪声地板。
