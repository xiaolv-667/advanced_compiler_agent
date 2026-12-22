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
