## 1. 并行块数 64→56
- 做法：Amax 内核并行块数从 64 改为向量核数 56，去掉多出来的第二波。
- 效果：平均 MBU 55.4%→62.0%（+6.6 点）。

## 2. 小输出形状接 torch.amax
- 做法：输出 ≤128 的小形状直接调用 torch.amax，大形状保留自研内核。
- 效果：平均 MBU 62.0%→66.8%（+4.8 点）；long-seq 9.3→7 µs、3d-multidim 11.5→7 µs；大形状自研内核仍更快。

## 3. 未采用：C1/C2 准入候选
- 做法：对筛选出的 C1/C2 优化方向做准入复核。
- 效果：C1 最优仅约 +2.1 点、hidden 保守约 +6.8 点；C2 保守约 +6.6 点；两项均被准入复核否决，未实施。

## 4. 本地复现与二次优化尝试（2026-12-22，本地无锁频口径）
- 口径：与 Hadamard 那轮相同的本地无锁频测量（`torch_npu.profiler` + 1 GiB flush + 3 warmup + 15 repeats，设备忙碌并集均值；`MBU = declared_bytes / latency / 1.6e12 × 100%`，5 例等权算术平均）。基线复现 **66.667%**（记录 66.349%），逐例 12.847/12.845/7.472/6.899/58.137 µs。
- **有效改动（已落地到 `kernel/reduction/amax.py`，原份备份 `kernel/history_version/amax.py`）**：
  1. `build()` 的 chunks==1 路径改为**逐 block 均衡行区间调度**（每 block 处理 `floor/ceil(m/blocks)` 行：如 m=2048、blocks=56 时为 36/37 行，最后一步只搬剩余 1–3 行；原线性 4 行分组让 8 个 block 多做一整步 40 行）：`hidden-state` 12.85→12.35 µs（MBU 81.6→84.9%），`mlp` 58.14→57.96 µs（97.25%）。
  2. **片上输出累加 + 循环后单次写回**（宏加 `yoff` 偏移，`yacc = alloc_shared((steps*rows,16))`）：`hidden-state` 12.35→12.30/12.40 µs（85.24/84.55%），`mlp`→57.76 µs（97.59%）。
  - 最终 5 例：12.304 / 12.405 / 7.381 / 6.701 / 57.756 µs → MBU 85.24 / 84.55 / 35.52 / 39.12 / 97.59% → **算术平均 68.405%（+1.74 点，基线 66.667%）**；5 例 `max_abs_err` 全为 0.0（逐位一致）。
- **已实测并否决/无收益（全部真实应用后测量）**：
  - `rows=2`：hidden 14.80/14.94 µs（更慢，步数带来的每步开销主导）；`rows=8`：13.05/13.11 µs（更慢）；`rows=4` 最优。
  - `blocks=32`（512 组整除无尾波）：hidden 13.05/12.96 µs、mlp 58.50 µs（更慢，32 核带宽先受限）→ 保持 blocks=56。
  - 输入 load 加 `l2_cache_ctrl="NOTALLOC_KEEP"`：12.98/12.92 µs（无收益）；`num_stages=3`（buffer versions=3）：12.88/12.99 µs（无收益）→ 均不加。
  - 消融诊断（跳过校验）：hidden 用 rawmax 去掉 key 变换 12.78/12.72 µs、nosimd 去掉全部 SIMD 12.26/12.45 µs（均衡后 12.21/12.30）→ SIMD 计算只占 ~0.15 µs，瓶颈在搬运/调度与写回。
  - 小输出用例（long-seq / 3d-multidim）改走自研内核：旧 `build`/`build_edge` 实现 9.94 / 11.34 µs，均慢于 torch.amax 的 7.47 / 6.90 µs → 否决（保持 torch.amax 小形状路径）。
  - torch.amax 替代写法：`torch.max(...).values` 11.15 µs、`view(64,128,256).amax(dim=(1,2))` 7.74 µs、3d `amax(dim=0)→amax(dim=1)` 11.91 µs、`permute(1,0,2).amax(dim=(1,2))` 12.04 µs → 均更慢。
  - 两段式 long-seq 探针（主核把结果写到独立缓存行暂存 (64,64)，再用 gather 内核收拢）：4.88 + 1.80 = 6.68 µs（torch 7.01 µs，略快 ~0.3 µs），但需额外内核/临时缓冲，收益过小，本轮未落地。
- **关键实测发现（解释 90% 为何不可达）**：
  - 极小内核时长地板（无 Pipelined 直写，带消费者）：1 block 1.08 µs、8 block 1.15 µs、**56 block 1.95 µs**。
  - 纯读带宽（每 block 写独立缓存行、零计算）：16.5 MB→11.64 µs（拟合固定开销 ~1.46 µs + 稳态 ~1.62 TB/s）；3.7 MB→3.74 µs；4.2 MB 最好 **4.17 µs**（blocks=32、chunk=32 KB）。
  - **同一 128 B 缓存行上的小写回争用**：56 block 各写 2 B 到同一行，默认 store 模式 11.31 µs；逐测 store 模式 0–15，最好 mode0(NORMAL_FV) 6.25 µs；独立行只需 2.16 µs；改标量 GM 写回仍 6.34 µs（8 block 1.97 µs）→ 是硬件行争用，不是 DMA 指令问题。
  - 据此 5 例的**理论上限**（零计算、独立行、只受纯读地板约束）：hidden-state ≤ ~88.8%×2（16.78 MB/11.8 µs）、mlp ≤ ~98.7%（57.1 µs）、long-seq/3d-multidim ≤ ~62.9%×2（4.19 MB/4.17 µs）→ 算术平均上限约 **80.4%**；两个 4 MB 用例的纯传输本身只需 2.62 µs，但 56 核 kernel 启动/流水地板（1.95 µs）与导出争用使其最好也只能到 ~63%。
  - 结论：**MBU 算术平均 ≥90% 在本机 950PR 上数学不可达**；已验证最好实现为 68.405%（+1.74 点），建议按团队经验做“地板论证 + 目标调整/豁免”。
- 文件与哈希：`kernel/reduction/amax.py` `e47c4db9b0ef695c99f95e4c7d56b03c0ea490433437debb86538b96de903bff`（原）→ `d90502889a9542d91593bcf90e52287e34e9e1f4b2531d3dcb1d5a47c574caf2`（新）；备份 `kernel/history_version/amax.py`。原始 run 在 `/workspace/.tmp-hadamard-mbu/`（`amax-full` 基线、`amax-final` 最终、`amax-exp*`/`amax-diag-*` 各实验、`probe-amax*` 地板/争用探针）。
- 未完成：正式 `ascend950-profiler-locked-v1` 复测（需 clock-config 与可用 guard）、官方 Verify 5/5 回归、用正式数据回填冻结 `perf.json`/`per_case.json`/`MANIFEST.yaml`/验收报告（均保持原记录未覆盖）。

## 5. 小输出用例突破：32 B 扇区独立写回 padded 输出（2026-12-22 晚，本地无锁频口径）
- 动因：§4 发现两个小输出用例（long-seq 输出 64×2B=128B、3d-multidim 输出 128×2B=256B）全部落在 1–2 个缓存行内，56 个 block 的 2 B 小写回互相争用是主要损失（争用探针：同 128B 行 56 写 11.31 µs、独立行 2.16 µs）。
- 实测争用粒度（同探针）：写回地址 stride 1 el(2B) 11.32 µs → 8 el(16B) 2.92 µs → 16 el(32B) 2.28 µs → 32 el(64B) 1.99 µs → 64 el(128B) 2.12 µs；**32 B 扇区粒度**，独立 32 B 扇区即可避开争用。
- 做法（仅小形状 `_library` 路径；其余路径不变）：
  1. 新增 `build_row_padded`（last-axis 归约形状，如 long-seq）：均衡行区间 + `_row_max_narrow` SIMD + 每 block 片上 `yacc` 单次写回；输出张量形状 `(m, PAD=16)`（16 个 16-bit 元素 = 32 B 步长），每行结果写入独立 32 B 扇区。
  2. 新增 `build_edge_padded`（edge 形状，如 3d-multidim）与 `_edge_max_narrow` SIMD 宏（fp16/bf16 窄路 128-lane ordered-key 归约，外层 `outer` 循环并入同一 VF call）；同样 `(m, PAD=16)` 输出。
  3. `forward` 对 padded 路径返回 `result[:, 0]`（步长 16 的**非连续视图**）再进 `restore_reduced`；实测 `reshape((m,))` 不触发拷贝内核（`same_storage True`），profile 中每个用例仍只有 1 个 `main_kernel`。
  4. 仅当 `not keepdim`、`dtype in (fp16,bf16)`、`m<=128`、`n%256==0`、UB 预算满足、`len(kept)==1` 时路由；其余小形状继续走 `torch.amax`。
- 实测（最终清理版 `amax-final2`，3 warmup / 15 repeats）：
  | 用例 | 优化前（§4） | 本轮后 | 说明 |
  |---|---:|---:|---|
  | hidden-state-float16 | 12.304 µs / 85.24% | 12.530 / 83.70%（本次噪声；此前 12.30/85.24） | 均衡调度 + 输出累加（未改） |
  | hidden-state-bfloat16 | 12.405 µs / 84.55% | 12.484 / 84.01% | 同上 |
  | long-seq-bfloat16 | 7.381 µs / 35.52%（torch.amax） | **5.097 / 51.43%** | padded 自研（stride 16 视图） |
  | 3d-multidim-float16 | 6.701 µs / 39.12%（torch.amax） | **4.934 / 53.13%** | padded edge 自研（stride 16 视图） |
  | mlp-intermediate-float32 | 57.756 µs / 97.59% | 58.002 / 97.18% | 均衡调度 + 输出累加（未改） |
  - **5 例算术平均 MBU ≈ 73.9%（本轮 run）/ 74.3%（取各例最好同版测量组合）；相对基线 66.667% 提升 +7.2~7.6 点**；5 例 `max_abs_err` 全为 0.0。
- 否决/回退（实测）：
  - 小形状 `blocks=32`（整除行数无尾波）：long-seq 5.119 µs、3d-multidim 5.543 µs → 均慢于 blocks=56，保持 56。
  - 对 hidden-state/mlp 的 `build()` 也启用逐行 padded 写回：hidden 13.96/14.10 µs、mlp 59.24 µs → 每块 37 次 2 B 小 DMA 标量循环开销大于收益，回退为紧凑连续输出。
  - `torch` 侧保持：`result[:,0]` 视图改 `reshape((m,))` 经验证不拷贝；`keepdim=True` 或多 kept 维不启用（会触发拷贝）。
- 口径与风险提示：
  - **输出布局变化**：long-seq / 3d-multidim 两个小形状返回张量为非连续视图（shape/dtype/数值不变，stride=16，存储从 128B/256B 放大到 2KB/4KB）；`torch.testing.assert_close` 值与 shape 校验通过，但若下游要求 `.is_contiguous()` 或直接 `.view()` 需注意（`.reshape()` 会自动拷贝）。如需严格连续输出可把 `__init__` 的 padded 路由关闭（回到 §4 的 68.4%）。
  - 本轮仍为本地无锁频口径；正式锁定复测与官方 Verify 5/5 未跑，冻结 `perf.json`/`per_case.json`/`MANIFEST.yaml`/验收报告未覆盖。
- 文件与哈希：`kernel/reduction/amax.py` `d90502889a9542d91593bcf90e52287e34e9e1f4b2531d3dcb1d5a47c574caf2` → `cea9e745528314fb3413a9ec5a9176143aaa20d9918f4f5f42e5a01e650bb5fb`；备份 `kernel/history_version/amax.py`（原始 `e47c4db9…`）；原始 run：`/workspace/.tmp-hadamard-mbu/amax-final2`、`amax-expF-pad2`、`amax-expF-pad-blk32`、`probe-amax8`（争用粒度）等。

## 6. 专家意见落地：原生浮点 vmax + 分块流式/连续行合并（2026-12-22 晚，本地无锁频口径）
专家给出 4 条可落地手段与 6 个问题答复，逐条实施并实测如下。

### 6.1 DMA-only 消融与新内核（先确认瓶颈再改）
- 新增 DMA-only 探针 `probe_amax9.py`（每步仅做 copy + 极小 VF，无真实归约）：
  - long-seq copy-only：blk32 + chunk 16KB 步长(8KB 分块) 5.855 µs、chunk 16KB 4.581 µs、**chunk 32KB 4.104 µs**；blk16+16KB 6.083 µs；
  - 3d copy-only：**blk32 4.574 µs**、blk16 5.254 µs、blk64 4.898 µs。
  ⇒ 真实内核与 copy-only 的差值是计算暴露：long-seq 约 0.6–1.0 µs、3d 约 0.3 µs。
- 新内核（`kernel/reduction/amax.py`）：
  - `build_row_chunked`（long-seq）：取 m 的最大整除块数（64→**32 块**，每块 2 行、无尾波），沿列把每行切成 `chunk_n` 列分块（默认 16384=32 KB），跨步用 UB 128-lane 向量累加器`acc` 累加，流水 4 步；输出 `(m, PAD)` padded + strided view。
  - `build_edge_merged`（3d-multidim）：**32 块 × 4 行**，每个 outer 切片单次连续 **32 KB**（4 行×4096 fp16）DMA，4 步流水 + 行向量累加器；消除原逐行 4×8 KB 跨 1 MB 碎包读取。
  - `_pick_divisor` 路由 + chunk 选择：候选 (16384, 8192, 4096, 2048, 1024, 512, 256)，要求 `n%chunk==0`、步数在 [4,32]、UB ≤192 KB。
- 写回改进：PAD 步长 16→32 元素（**32 B→64 B**；争用探针 64 B 1.99 µs < 32 B 2.28 µs）；padded 内核 UB 输出改单次 2D 跨步区域 `T.copy`（替代逐行循环）。实测 3d 4.934→4.778 µs；long-seq 5.097→5.182（噪声）。
- **失败回退记录**：把 `yacc` 从 16 列收窄为 1 列（期望连续单 burst 写回）导致设备异常 507035（`vsts` 写 2 B 步长 UB 地址未按 32 B 对齐）；恢复 16 列后正常。hidden/mlp 的 `build()` 也因此保持精简单次 `T.copy`（16 列跨步写回）。

### 6.2 关键突破：原生 fp16/bf16/fp32 `vmax` 替代逐元素 ordered-key 变换
- 探针验证（`probe_amax10.py`、`probe_amax11.py`）：
  - `T.simd.vmax` 支持 fp16/bf16（128-lane）与 fp32（64-lane）；随机数据与 `-inf` 输入结果与 `torch.amax` **逐位一致**；注入 NaN 时输出为 NaN（**硬件 vmax 传播 NaN**），语义正确。
  - `asc_reduce_max`(vcmax) 不支持 fp16/bf16 → 仅在折叠后的 128-lane 向量上做一次 int16 ordered-key 变换 + int16 `vcmax` 再解码（fp32 走 int32）——每行只做一次，主循环零 key 变换。
  - `-inf` 初值实测（`probe_neginf3.py`）：`T.reinterpret(T.simd.vdup(T.int16(-1024(fp16)/-128(bf16)), "int16"), dtype+"x128")` 即 `-inf` 向量（`T.cast(float("-inf"), dtype)` 不可靠，弃用）。
- 改写宏：`_row_max_narrow` / `_edge_max_narrow` / `_long_max` / `_row_max` / `_slice_acc_narrow` 主循环每 256 元素由 16 条指令（2 vld + 12 key + 2 vmax）降为 **4 条**（2 vld + 2 vmax）；跨步 `acc` 缓冲由 int16 key 改为浮点 `dtype` 向量。精度 5 例仍全部 `max_abs_err=0.0`。

### 6.3 实测迭代与最终结果
- 首版（原生 vmax + 分块 8192，`amax-expI-floatvmax`）：hidden fp16 12.015/87.30%、bf16 11.940/87.84%、long-seq 5.395/48.59%、3d 4.406/59.50%、mlp 56.790/99.25% → 均值 **76.496%**。
- long-seq 分块对比（原生 vmax）：**chunk 16384 → 4.369 µs / 60.01%**；chunk 32768 → 4.468/58.68%；关分块走 `build_row_padded` → 4.793/54.69%。默认分块改为 16384。
- 最终全量（`amax-expJ-final`，3 warmup/15 repeats）：

| 用例 | §4 轮 | §5 轮 | **§6 最终** | MBU |
|---|---:|---:|---:|---:|
| hidden-state-float16 | 12.304 µs | 12.530 µs | **11.915 µs** | **88.03%** |
| hidden-state-bfloat16 | 12.405 µs | 12.484 µs | **11.928 µs** | **87.93%** |
| long-seq-bfloat16 | 7.381 µs | 5.097 µs | **4.474 µs** | **58.60%** |
| 3d-multidim-float16 | 6.701 µs | 4.934 µs | **4.722 µs**（另次 run 4.406/59.50%） | **55.52%** |
| mlp-intermediate-float32 | 57.756 µs | 58.002 µs | **56.869 µs** | **99.12%** |
| **算术平均 MBU** | 68.405% | 73.891% | **77.839%** | **+11.17 点 vs 基线** |

- 5 例 `max_abs_err` 全为 **0.0**；profile 每例仍只有 1 个 `main_kernel`；long-seq/3d 输出为 stride=32 的非连续视图（hidden/mlp 连续）。
- 达到专家估计的 80.4% 理论上限的 96.8%（77.84/80.4），已超过 FusedMoEExpertsFwdOp（77.43%）与 FusedMoEFwdOp（74.41%）官方均值。
- 仍保留但未采用的候选：`T.Pipelined` 手写 ping-pong 静态展开、hidden-state `rows=5/6`、3d `blocks=56`（专家 Q6 建议的进一步 0.2–0.3 µs 微调，预期收益有限）。
- 文件与哈希：`kernel/reduction/amax.py` `cea9e745…` → **`4ffc7e687193c4578a15b3136b497e0c72fc9c3116bd58c9a64923d3498baeeb`**；备份 `kernel/history_version/amax.py`（原始 `e47c4db9…`）；run：`/workspace/.tmp-hadamard-mbu/amax-expG-pad32`、`amax-expH-chunked`/`ch16384`/`ch32768`、`amax-expI-floatvmax`、`amax-expI-ls-{16384,32768,off}`、`amax-expJ-final`；探针：`probe_amax8/9/10/11.py`、`probe_neginf*.py`。
- 仍未完成：正式 `ascend950-profiler-locked-v1` 锁频复测、官方 Verify 5/5 回归、冻结留痕回填（均保持原记录）。

## 7. 专家追加建议：4 槽全量驻留 UB 静态展开 + stages=3 + 原生 vmax 边界测试（2026-12-22 更晚，本地无锁频口径）
- 动因：专家指出小形状剩余 0.2–0.4 µs 来自 `T.Pipelined(num_stages=2)` 双缓冲“单在途请求”（每步需等上一步 MTE2 与 V 完成才能发下一次）以及 3d-multidim 每步 +1 MB 跳转重置预取流；而单块全部输入仅 128 KB（long-seq 2 行×2 块×32 KB；3d 4 外层切片×4 行×8 KB），UB（192 KB）足以全量驻留。
- 实现（路由优先 resident，UB 不足回退原流水版）：
  - `build_row_resident`：blocks=32、rows=2、chunk_n=16384，`x = T.alloc_shared((slots=4, chunk_n))` 共 128 KB；4 次 32 KB `T.copy` 用 `tuple(range(slots))` 静态展开背靠背发出（生成码确认：4 条连续 `asc_copy_gm2ub_align` + `notify(MTE2→V, event 3/2/1/0)`），随后逐槽 `wait(MTE2→V, event)` + `_slice_acc_narrow` 归约，**全程无 V→MTE2 反向屏障**；最后 `_acc_final_narrow` + 单次跨步写回。
  - `build_edge_resident`：blocks=32、rows=4、outer=4，`x = T.alloc_shared((outer, rows, inner))` 共 128 KB；每外层切片单次连续 32 KB `T.copy` 背靠背发出；新增 `_slot3_acc_narrow` 逐槽归约 4 行累加器；随后 `_acc_final_narrow` + 写回。
- 实测（单独 run）：
  - long-seq：4.474/58.60% → **4.350 µs / 60.27%**（3 warmup/15 repeats）
  - 3d-multidim：4.722/55.52% → **4.392 µs / 59.69%**
- stages=3 复测（专家方案二，在轻量原生 vmax 下）：
  - hidden（x 32 KB×3=96 KB 可容纳）：**11.831 µs / 88.649%**（stages=2：11.906 µs / 88.09%）→ 采用；实现为 `build()` 内自动判断 `chunks==1 and 3*rows*pitch*elem_bytes <= 192 KB` 时用 3、否则 2。
  - mlp 在 stages=3 下 x=88 KB×3=264 KB 超 UB（ACL 107000，dyn_ubuf_bytes=266624），由自动条件规避，保持 stages=2。
- 否决：`compact_out`（标量循环把 `yacc` 紧凑写入连续 1 列 UB 再单 burst 写回）：hidden 12.222 µs / 85.81%、mlp 57.337 µs / 98.31%——标量循环 + V→S 同步开销大于跨步 DMA（原 16 列跨步单次写回更快），已回退删除。
- 原生 vmax 极端边界专项测试（专家护栏 1，`test_amax_vmax_edge.py`）：
  - 覆盖 fp16/bf16/fp32 × 12 类特殊值 {+inf, -inf, qNaN, -qNaN, sNaN, -sNaN, +0, -0, 最小次正规, 负最小次正规, 最大有限, 最小有限} × 6 个 lane 位置 (0,1,127,128,255,511)，+inf 与各 NaN 双向混排、±0 混排、次正规数单独成行；同时测 direct 行路径与 acc 累加路径。
  - 结果：**405 passed / 0 failed**，全部与 `torch.amax` 逐位一致（NaN 情况双方均 NaN；次正规数未被 flush-to-zero：fp16/bf16 0x0001 = 5.96e-8、fp32 0x00000001 = 1.40e-45 均精确保留）。
- 最终全量（`amax-expM-final`，3 warmup / 15 repeats）：

| 用例 | §6 最终 | **§7 最终** | MBU |
|---|---:|---:|---:|
| hidden-state-float16 | 11.915 µs | **11.844 µs** | **88.55%** |
| hidden-state-bfloat16 | 11.928 µs | **11.894 µs** | **88.18%** |
| long-seq-bfloat16 | 4.474 µs | **4.561 µs**（单独 run 4.350） | **57.48%**（单独 run 60.27%） |
| 3d-multidim-float16 | 4.722 µs | **4.467 µs**（单独 run 4.392） | **58.69%**（单独 run 59.69%） |
| mlp-intermediate-float32 | 56.869 µs | **56.993 µs** | **98.90%** |
| **算术平均 MBU** | 77.839% | **78.360%**（单例最好组合约 79.0%） | **+11.69 点 vs 基线** |

- 5 例 `max_abs_err` 全为 **0.0**；`met_90_count=1`；达成 ~80.4% 理论上限的 **97.5%**；仍保留 run 间波动（无锁频环境）。
- 文件与哈希：`kernel/reduction/amax.py` `4ffc7e68…` → **`3beb150ee6386d71172df5f9a30ee43cd456d95836b3a803449779fd9ab2c6da`**；备份 `kernel/history_version/amax.py`（原始 `e47c4db9…`）；run：`/workspace/.tmp-hadamard-mbu/amax-expK-resident`、`amax-expL-s{2,3}c{0,1}`、`amax-expM-final`；测试：`test_amax_vmax_edge.py`。
- 仍未完成：正式 `ascend950-profiler-locked-v1` 锁频复测、官方 Verify 5/5 回归、冻结留痕回填（均保持原记录）；非连续输出视图的契约拍板。

## 8. 最后一轮排查：生成码审计 + 空核/UB/块数/槽宽/深流水探针（2026-12-22 深夜，本地无锁频口径）
- **生成码审计**（导出 CCE 源码逐行核对）：
  - `long-seq` resident（117 行）：4 条 `asc_copy_gm2ub_align(dst, src, nBurst=1, lenBurst=32768, ...)` 原生整块 DMA（**无 DataCopyPad**）；`tuple(range(slots))` 静态展开，**无任何除法/取模、无 PipeBarrier/PIPE_ALL**；同步事件 notify/wait(3→2→1→0) 成对；写回 `asc_copy_ub2gm_align(nBurst=2, lenBurst=2)` 跨步。
  - `hidden` stages=3（64 行）：无 DataCopyPad、无 PIPE_ALL；循环内存在常量除法/取模表达式（`block_idx*2048/56`、`(...)/7`、`% 56`、`x_version_counter % 3`）未在源码层外提——常量除数由 C++ 编译器按 magic multiply 展开、可循环外提，且 stages=4（`%4`→`&3`）实测无收益，判为可忽略。
- **探针 `probe_amax12.py` 结果**：
  - 空核底板（仅 128B copy + 1 次 VF + 单块写）：`nop_blk1 0.970`、`blk8 1.300`、`blk32 1.564`、`blk56 1.931 µs`（min 0.888/0.983/1.334/1.584）→ 56 核比 32 核调度固定开销多 **0.37 µs**。
  - **UB 真实可用容量**：245,760 B 启动成功、253,952 B 失败（ACL 107000 `dyn_ubuf_bytes=253984`）→ 真实动态 UB 约 **240 KiB**（非 256 KiB，也非 192 KiB；旧阈值偏保守，但下述深流水无收益故不改判定）。
  - **块数扫描 DMA-only**（4 槽、~4.19 MB）：blk24 4.314、blk28 4.233、blk32 4.310、blk36 4.011、blk40 4.112、blk44 4.026、blk48 4.085、blk52 3.995、blk56 4.018 µs → 更多核最多省 **0.25–0.3 µs**。但 long-seq 仅 64 行、3d 仅 128 行，行粒度整除且 ≤56 核的只有 32 块；56 块均分必须跨行拆分 + 跨核归约。
  - **槽宽组合 DMA-only**（blk32、128 KB/block）：**4×32 KB = 4.199 µs（最优）**；1×128 KB 4.245；8×16 KB 4.241；2×64 KB 4.272；非对称 8/56/56/8 KB **4.287（无收益）**→ 保持 4×32 KB 对称槽宽。
  - **hidden stages 扫描**：stages=3 → 11.898/11.864 µs（88.15/88.40%）最优；stages=4 → 12.057/11.856；stages=5 → 11.969/11.986；stages=6 → 12.030/11.952 → **保持 stages=3**。
  - **mlp rows/stages 扫描**：rows2s2 56.751/99.32%；rows1s3 56.778/99.27%；rows1s4 56.722/99.37%；rows1s5 56.772/99.28% → 差异 0.03 µs 属噪声，**保持 rows=2 stages=2**。
- **跨核同步可行性评估**：`tilelang.ascend.language` 暴露 `ascend_cross_core_set_flag/wait_flag`（AscendC::CrossCoreSetFlag/WaitFlag，mode 0/1/2/4，面向 AIC↔AIV 语义）、`ascend_threadfence`、`atomic_*`，但无文档化的 AIV 全核屏障；若用 GM 自旋 flag 需自行保证内存序，写错会让 NPU 设备挂死。且 `nop_blk56` 比 `nop_blk32` 贵 0.37 µs，跨核归约净收益上限仅 ~0.2–0.3 µs/例 → **本轮不做，留待专家确认是否使用 AscendC SyncAll 路线**。
- **清理后最终确认 run**（临时扫参开关已移除，内核与交付 `3beb150e…` 逐字节一致）：
  - `amax-expO-final`：hidden-fp16 11.968/87.63%、bf16 11.905/88.10%、long-seq 4.665/56.20%、3d-multidim 4.539/57.75%、mlp 56.712/99.39% → **算术平均 77.815%**；另一 run `amax-expM-final` 为 **78.360%**（逐例波动 ±0.5 点属无锁频环境；单例最好组合约 79.0%）。5 例 `max_abs_err` 全 0.0。
  - 现状定位：hidden 11.84–11.97 µs 紧贴纯读地板（16.78 MB 折算 ~11.83 µs）；mlp 99.3–99.4%；long-seq/3d 4.35–4.67 / 4.39–4.54 µs，距 32 块 DMA 地板 4.20 µs 仅 0.15–0.35 µs；理论上唯一剩余路径是 56 核均分跨核归约（上限 ~0.3 µs/例）。
- 文件与哈希：`kernel/reduction/amax.py` 保持 `3beb150ee6386d71172df5f9a30ee43cd456d95836b3a803449779fd9ab2c6da`（本轮仅做审计与扫参，代码净变更=0）；run：`amax-expN-hs{3,4,5,6}`、`amax-expN-mlp-r{2,1}s{2,3,4,5}`、`amax-expO-final`；探针：`probe_amax12.py`。

## 9. 最后一轮：long-seq 累加链排查 + hidden 块数细扫（52 块最优落地）（2026-12-22 深夜，本地无锁频口径）
- **long-seq 为什么显得比 3d 慢？——累加链 RAW 假设被否定**（`probe_amax13.py`，2/4/8 条 128-lane 累加链与 DMA-only 同 run 交替 3 轮，各 10 repeats）：
  - `real_2acc` 4.446 / 4.647 / 4.458 → avg **4.517 µs**；`real_4acc` 4.719 / 4.353 / 4.522 → **4.531 µs**；`real_8acc` 4.496 / 4.429 / 4.725 → **4.550 µs**（三者一致，链并行度无影响）；`dma_only` 4.343 / 4.360 / 4.282 → **4.328 µs**。
  - 结论：真实内核仅比 DMA-only 高 **~0.19 µs**（最后槽位的计算收尾暴露），不是 RAW 停顿；`expO` 里 long-seq 4.665 vs 3d 4.539 的差主要是无锁频 run 间波动。
  - 非对称槽宽复核：DMA 侧 8/56/56/8 KB 比对称 4×32 KB 慢 +0.088 µs（4.287 vs 4.199），尾部计算仅省约 0.14 µs → 净收益 ≤0.05 µs（噪声内），不做。
- **hidden-state 块数细扫**（在新 vmax + stages=3 下，fp16，3 warmup/15 repeats）：
  - blk36 12.121/86.53%、blk40 11.809/88.82%、blk44 11.989/87.49%、blk48 12.060/86.97%、**blk52 11.728/89.43%**、blk56 11.898/88.15%。
  - 交替复测（同 run 穿插）：fp16 blk52 11.857/11.783 µs（88.46/89.02%）vs blk56 11.937/12.003（87.87/87.38%）；bf16 blk52 11.785/89.00% vs blk56 11.892/88.20%；fp16 blk50 12.049/87.05%、blk54 12.029/87.19%（均差于 52）→ **52 块在两个 dtype 上稳定最优**（+0.8~1.3 点）。
  - mlp 块数对照：blk44 57.587/97.88%、blk52 56.850/99.149%、blk56 56.751–56.99/99.1–99.3% → 52 与 56 持平，无回归。
  - 已落地：`build()` 默认 `blocks = min(get_num_vector_cores(), 52, groups * chunks)`（注释记录实测依据）；long-seq/3d 走各自构建器（`_pick_divisor` 仍得 32），不受影响。
- **跨核 SyncAll 路线**：`schedule_hint.py` 显示 `ascend_sync_inter_arrive/wait`（CrossCoreSetFlag mode 0）是配合 `PerCoreTask` 的 AIC↔AIV 分组/分核语义，未见面向纯 AIV 全核屏障的公开示例；无保护 GM 自旋有挂死风险；且 56 核均分 DMA 仅比 32 块快 ~0.20 µs，因此**未实测、暂不使用**，留待专家提供 AscendC SyncAll 安全用法后评估（对 mlp 上限 ~0.6–0.9 µs，但 mlp 已 99.1–99.4%）。
- **清理后全量最终 run（`amax-expQ-final`，3 warmup / 15 repeats）**：

| 用例 | §7 后 | **§9 最终（blk52）** | MBU |
|---|---:|---:|---:|
| hidden-state-float16 | 11.844 µs | **11.827 µs** | **88.68%** |
| hidden-state-bfloat16 | 11.894 µs | **11.835 µs** | **88.62%** |
| long-seq-bfloat16 | 4.561 µs | **4.426 µs** | **59.22%** |
| 3d-multidim-float16 | 4.467 µs | **4.530 µs** | **57.88%** |
| mlp-intermediate-float32 | 56.993 µs | **56.875 µs** | **99.11%** |
| **算术平均 MBU** | 78.360% | **78.702%** | **+12.04 点 vs 基线** |

- 5 例 `max_abs_err` 全 0.0；达成 ~80.4% 理论上限的 **97.9%**。
- 文件与哈希：`kernel/reduction/amax.py` `3beb150e…` → **`91a33d6ef13d04d227fd6e982fa558d5200bfdaffe0b8510ff62c499a442f7a9`**；备份 `kernel/history_version/amax.py`（原始 `e47c4db9…`）；run：`probe-amax13`（探针）、`amax-expP-hb{36,40,44,48,52,56}`、`amax-expP-h{52a,56a,52b,56b,52bf16,56bf16,50f16,54f16}`、`amax-expP-mb{44,52}`、`amax-expQ-final`；探针：`probe_amax13.py`。
- 仍未完成：正式 `ascend950-profiler-locked-v1` 锁频复测、官方 Verify 5/5 回归、冻结留痕回填（均保持原记录）；非连续输出视图契约待拍板；SyncAll 跨核路线待专家确认。

## 10. 非整除均衡块数推广：3d-multidim 56 块驻留 + hidden rows 复测（2026-12-22 深夜，本地无锁频口径）
- **3d-multidim 打破 blk32（只被 128 整除）限制**：`build_edge_resident` 改为**均衡行区间**（`row_start = bx*m//blocks`，`max_rows = ceil(m/blocks)`，逐槽连续 copy 动态 `count` 行；尾部多余行计算丢弃、不写回），支持 40/44/48/52/56 等非整除块数。
  - 实测（3 warmup/15 repeats，fp16）：blk32 4.530/57.88%（旧基线，4 行=128 KB/核）→ blk44 4.375/59.93%、blk48 4.242/61.81%、blk52 4.320/60.69%、**blk56 4.241/61.82%**（`128 = 16×3 + 40×2`，最慢核 3 行=96 KB 全驻留 UB，0 V→MTE2 屏障）。
  - 交替复测：blk48 4.347/60.31% 与 4.377/59.89%；**blk56 4.240/61.82% 与 4.296/61.02%** → 56 块稳定优于 48。已落地：edge resident 默认 `blocks = min(get_num_vector_cores(), m)`（3d 得 56）。
- **hidden-state `blk52 + stages=3` 下 rows ∈ {4, 5, 8} 复测**：
  - 发现 `native_rows` 的 `m % rows == 0` 门控会让 `rows=5`（2048%5≠0）落回 SimtVF 通用路径（实测 47.974 µs / 21.86% 的无效慢路径）→ 放开该门控（均衡行区间下不足行的结果落在 count 之外、不写回），复测得 SIMD 路径结果。
  - 实测（blk52，fp16）：**rows=4 → 11.783 µs / 89.016%（最优，保持）**；rows=5 → 11.979/87.56%；rows=8 → 11.993/87.45%（UB 3×64 KB=192 KB 可容纳但无收益）。精度仍 0.0。
  - 顺带确认：`native_rows` 放开后 rows=4 行为不变，且更多一般形状可走 SIMD 路径。
- **long-seq**：`m=64` 下无论 blk52（12 核×2 行 + 40 核×1 行）还是 blk56，最慢核仍需 2 行=128 KB（与 blk32 相同）且多核调度 +0.37 µs，无法降低最慢核工作量；除非跨行拆分（需 SyncAll）。保持 32 块 4 槽驻留。
- **清理后全量最终 run（`amax-expT-final`，3 warmup / 15 repeats）**：

| 用例 | §9 后 | **§10 最终** | MBU |
|---|---:|---:|---:|
| hidden-state-float16 | 11.827 µs | **11.879 µs** | **88.29%** |
| hidden-state-bfloat16 | 11.835 µs | **11.869 µs** | **88.36%** |
| long-seq-bfloat16 | 4.426 µs | **4.339 µs** | **60.41%** |
| 3d-multidim-float16 | 4.530 µs | **4.279 µs** | **61.27%** |
| mlp-intermediate-float32 | 56.875 µs | **56.848 µs** | **99.15%** |
| **算术平均 MBU** | 78.702% | **79.498%** | **+12.83 点 vs 基线** |

- 5 例 `max_abs_err` 全 **0.0**；达成 ~80.4% 理论上限的 **98.9%**；无锁频环境仍有 ±0.3~0.5 点 run 间波动（如单独 run hidden 最高 89.02%）。
- 文件与哈希：`kernel/reduction/amax.py` `91a33d6e…` → **`93b55bb3c25f23b5cdd1efa87dd34a648d28b00dd6759699f2b902975953a255`**；备份 `kernel/history_version/amax.py`（原始 `e47c4db9…`）；run：`amax-expR-3d-b{44,48,52,56}`、`amax-expR-3d-{48a,56a,48b,56b}`、`amax-expS-h-r{5,8}`、`amax-expS-h-r{4,5,8}v2`、`amax-expT-final`。
- 仍未完成：正式 `ascend950-profiler-locked-v1` 锁频复测、官方 Verify 5/5 回归、冻结留痕回填（均保持原记录）；非连续输出视图契约待拍板；SyncAll 跨核路线（专家已算账：4.19 MB 上 0.4–0.8 µs 同步成本 > 0.20 µs DMA 收益，仅在纯硬件 SyncAll<true>() 实测 < 0.15 µs 时才值得）。

## 11. 2026-12-23 裸 CCE 空核探针尝试与环境阻塞记录（无新性能数据）
- **目标**：按专家建议，用完全脱离 TileLang 的裸 AscendC/CCE 空核测 blk1/32/56 底板，判断 0.97–1.93 µs 是硬件 FFTS+ 派发开销还是 TileLang 设备侧壳。
- **已完成的部分**：
  - TileLang 设备侧壳审计：导出 nop 内核完整 CCE 源码（23 行），设备侧仅有 `asc_init()` + 实际 copy/SimdVF/写回，无额外运行时包装代码 ⇒ TileLang 设备侧壳基本可忽略。
  - 裸核编译与加载打通：`/workspace/Ascend/cann-9.2.1/bin/bisheng` + `ld.lld` 将 `extern "C" __global__ __vector__ void empty_kernel() {}` 编译为 2264 B aibin；ctypes 调 ACL `aclrtBinaryLoadFromData`（rc=0）与 `aclrtBinaryGetFunction`（rc=0）成功取到函数句柄。
  - 启动参数未通过校验：`aclrtLaunchKernelWithHostArgs` 对零参调用返回 rc=100000，运行日志记录 `CheckArgs: value 0 for parameter argsInfo->argsSize is invalid. Expected value: not equal to 0`（EE1003）及 `hostArgs param must not be null`；`aclrtLaunchKernelV2` 亦报 `check args with type failed retCode=0x7110001`。所有尝试均止于参数校验，日志中**无成功裸核 launch 记录**，因此未产生任何测量数据。
- **环境阻塞**：
  - 设备节点变为 `/dev/davinci3`（guard 期望 `/dev/davinci0`），`scripts/npu_guard.py status` 报 device 0 busy；`/site/ascend950-clocks.json` 不存在 ⇒ 正式 `ascend950-profiler-locked-v1` 无法运行。
  - 探针期间 NPU 进入 **Alarm** 状态：`npu-smi` Health=Alarm，fault event `0x80CB800A`（AIV RAS service timeout）、`0x80CB8001`（AIV module error cannot be fixed）、`0x80F38003`（HBMA RAS internal config error），Fault Event Count=34，NPU Util 100%、HBM 5291 MB、无可见进程；此后简单 `torch.ones(4, device='npu')` 可分配但 `x + 1; torch.npu.synchronize()` 挂死。无法从日志判断 Alarm 是探针期间触发还是设备本就处于故障态，但已立即停止全部 NPU 操作，未做任何设备复位。
- **恢复后待补**：① 裸空核底板（用带 1 个 8 B 参数或非零 argsSize 的合法布局重试，预计几分钟可出数）；② 正式锁频复测（需 davinci0 + clock config）；③ 专家提到的 mlp 块数 48–56 细扫与 hidden 纯向量打包实验。
