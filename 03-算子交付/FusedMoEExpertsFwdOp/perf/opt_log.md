## 1. 小路由路径重排、还原与阈值优化
- 做法：小路由路径不再整表读权重（qwen3-30b 单 token 4.26 ms→0.114 ms）；重排阶段用 float32 排序加一趟 gather；还原阶段不再升 32 位；触发阈值收紧到 1–2 条路由。
- 效果：11 个用例平均 MFU 15.1%→21.1%（+6.0 点），平均耗时 13.58→10.71 ms。

## 2. post_permute 加权归约改 64 元素 SIMD
- 做法：把 post_permute 加权归约改成 64 元素 SIMD：bf16/fp16 输入、fp32 累加、缩放后转回输出；只改 post_permute.py。
- 效果：11 个官方用例平均 MFU 21.444%→23.257%（+1.813 点），平均耗时 10.49→9.96 ms；qwen3/ds-v3 预填形状的后处理归约快 3.73×/3.72×/3.07×/3.07×，最大端到端回退 +0.031%。

## 3. 未采用：pre_permute 并行块数 64→56
- 做法：把 pre_permute 路由内核的并行块数从 min(num_tokens, 64) 改为 min(num_tokens, 向量核数 56)。
- 效果：11 个官方用例平均 MFU 23.287%→23.25%（−0.04 点），耗时基本不变（多数在 ±0.4% 噪声内），无收益，未采用。

## 4. 路由不均衡 M tile、低精度 silu 中间面与尾处理融合（共享候选累计）
- 做法：按每专家实际行数选 M tile（均匀形状保持 256，路由不均衡形状用 192 避免尾块浪费）；无偏置 silu 中间面改存 bf16/fp16；把 bias-only、swigluoai+bias 与 stacked silu_and_mul 融进分组 GEMM 尾处理，按 N 列 split 到两个向量核并用动态行数区域双拷贝写回；full_tile 同步改为按需惰性检查。
- 效果：11 个官方用例平均 MFU 23.242%→27.589%（+4.347 点），平均耗时 9974.6→8688.6 µs；qwen3 预填 48.53→55.50%、ds 预填 33.88→42.64%、gpt-oss 预填 27.50→34.94~34.98%；官方 Verify 11/11。

## 5. ragged 行数余量：tile_m 覆盖泊松尾部（开发测试口径，待正式 A/B）
- 做法：`moe/grouped_gemm.py::_tiles` 对 `rows_per_expert >= 256` 的 ragged 形状按均值 + 4σ（向上取 64 的倍数）扩大 M tile（qwen3-235b-prefill gate_up：256→320），仅在不缩窄 tile_n 时接受；`gemm/grouped.py` 新增 `_mad_k_for`/`_l0_versions`，`mad_k` 固定 64、L0A 单版本即可装下 320×64——改动前 2 版本 80 KiB 超 L0A 64 KiB 会触发 aicore 越界。down 因 tile_n 会从 256 缩到 128 被保护条件拒绝，保持 256/256。
- 效果（开发机 2026-12-21，无锁频，1 GiB flush，5 样本）：qwen3-235b-prefill 5946/5992→5675/5681 µs（-4.6%/-5.2%），MBU 51.49/51.11→53.95/53.90%（+2.5/+2.8 点），MFU 54.99/54.57→57.62/57.55%；gate_up 3371→3182 µs（MBU 66.6→70.5%），down 基本不变（1711→1715 µs）。其余 9 例配置未变、结果在 ±0.5 点噪声内。11 例平均 MBU 77.24→77.85%，MFU 27.41→27.98%。官方 Verify 11/11 通过。`gpt-oss-120b-decode` 一次采样 MBU 102.75%（>100%，他人占卡干扰）已复测为 95.26%。
- 未采用（否决）的候选：gpt-oss prefill tile_k=192/stages=3（78.1% vs 79.1%）；qwen3 down tile_m=320/tile_n=128（67.0% vs 72.1%）；qwen3 decode tile_k=128/stages=4（84.7% vs 97.5%）；tile_m=320 配合 mad_k=32（mad_k 减半导致 L1→L0 搬运翻倍，gate_up 3371→3612 µs）。

## 6. post_permute SIMD 归约覆盖扩宽（开发测试口径，待正式 A/B）
- 做法：`moe/post_permute.py::forward` 去掉「hidden>=4096 且 tokens>=4096」门控，凡 `_simd_fits` 成立（hidden%64==0 且 top_k 行可驻 UB）的形状都走 64 元素 SIMD 归约核，host torch 链仅作兜底。gpt-oss（hidden=2880）、所有 decode（T=512）与 prefill 一起进入融合归约。
- 效果（开发机 2026-12-22，无锁频，1 GiB flush，5 样本）：11 例平均 MBU 77.85→78.83%（+0.98 点），MFU 27.98→28.35%；分阶段 post：qwen3-decode 122/104→69/71 µs、ds-v3-decode 276/273→116/119 µs、gpt-oss-120b-decode 31→7 µs、gpt-oss-120b-prefill 620→192 µs（总耗时 6192→5741 µs，MBU 65.0→69.9%）、gpt-oss-20b-prefill 83→54 µs（MBU 65.3→66.7%）；qwen3-prefill、ds-v3-prefill 不变。官方 Verify 11/11 通过。
- 说明：该核也服务 `MoEPostPermuteFwdOp` 其他调用方，改动对 hidden%64==0 的所有形状生效，非 `_simd_fits` 形状行为不变。

## 7. MBU 导向 tile A/B：未发现更优参数（2026-12-21）
- 仅按 MBU 评判对分组 GEMM 做单边覆盖 A/B（开发口径，2 样本）：
  - qwen3-prefill gate_up tile_k=128/stages=4：3177.4 µs（70.6%）与现配置 3178–3182 µs（70.5%）持平；
  - qwen3-prefill down tile_k=128/stages=4：1761.1 µs（70.3%）差于 1715 µs（72.1%）；tile_m=320/tile_n=128/tile_k=192/stages=3：2070.9 µs（59.7%）明显更差；
  - qwen3-decode down tile_k=384/stages=2：1140.1 µs（90.8%）对 1146.7 µs（90.3%）在噪声内；tile_k=128/stages=4：1154.5 µs（89.7%）更差；
  - gpt-oss-120b-prefill down tile_n=160：1809.1 µs（79.9%）对 1822 µs（79.3%）在噪声内；gate_up tile_n=160 触发 aicore 设备错误（507015），否决。
- 结论：保持 §5/§6 后的现配置；当前 11 例平均 MBU 78.83%。剩余 MBU 差距集中在需结构性改动的点：qwen3-prefill down 的 tile_m=256 导致 48% 专家跨两个 M tile 整份重读权重（需 tile_m×tile_n>L0C 限制下的多 M tile 权重复用），以及 pre_permute 大 routes torch 回退路径。

## 8. pre_permute 路由核工作量预算（开发测试口径，待正式 A/B）
- 做法：`moe/pre_permute.py` 把 `_TILE_ROUTES` 1024→4096，并在 `_tiled` 增加工作量预算 `routes * num_experts <= 131072`。小 E 形状（gpt-oss-20b prefill，E=32，routes=4096）走编译路由核；decode（E=128/256，routes=4096）维持 torch 路径（实测走核反而慢：qwen3-decode pre 64→92 µs、ds-v3-decode 70→174 µs）。
- 效果（开发机 2026-12-21，无锁频，5 样本）：gpt-oss-20b-prefill pre 58.8→47.2 µs，总耗时 1504→1476–1478 µs，MBU 66.68→67.9%（+1.2 点）；其余 10 例不受影响。11 例平均 MBU 78.83→78.96%（dev，含 gpt-oss-20b 复测均值）。官方 Verify 11/11 通过。
- 否决并回退的候选：
  - `gemm/grouped.py::_m_grouped_program` 组内 tile 遍历改为 n_tile 外层/m_tile 内层（意图让同 n_tile 的两个 M tile 共享权重）：qwen3-prefill down 1715→2092–2100 µs，MBU 72.1→59.1%，A 局部性丢失代价更大，已回退；
  - `post_permute.py::_build_reduce_simd` 重写（连续 token 分块 + 权重/逆索引预取到 UB）：设备报错 507035（UB 标量索引驱动的 DMA 缺同步/动态行宽小 DMA），已回退，保留 §6 版本。

## 9. 专家路线图 P0/P1 落地（2026-12-21，开发测试口径，待正式 A/B）
- 做法：
  1. `moe/grouped_gemm.py::_tiles` 增加 `gated` / `allow_n_tail` 参数。`gated`（有门控激活）在 ragged 分支优先取 `tile_n=320`（需 `n % 320 == 0` 且 L0C 装下）→ gpt-oss prefill gate_up 变为 `192×320×192, stages=2`（`tile_out=160`，n_tiles 30→18）。
  2. `allow_n_tail`（仅 `activation is None and not has_bias and kind == contiguous` 的 plain 程序）允许 `tile_n` 不整除 n：`rows_per_expert>=192` 时按 `mean+4σ` 抬 `tile_m` 并选 32 倍数的宽 `tile_n` → qwen3-prefill down 变为 `320×192×256, stages=2`（N-tail 尾块 64 列，4096=21×192+64）。
  3. `gemm/grouped.py::_m_grouped_program` 增加 split-M L0A 双缓冲：`_l0_versions(tile_m, mad_k)==1`（tile_m=320 时 2×320×64×2B=80KiB>64KiB）时把 M 拆两半 `sub_m=160`，分配两个零起始 L0C 累加器 `acc0/acc1`（非零起始 L0C 切片会被后端拒绝：“Ascend compact L0 region C requires zero origin on trailing axis -2”），L0B 一次加载给两半复用，`a_l0` 以 `(160,64)` 双缓冲。`_m_grouped_program_silu_tail` 的同类改动试过后已回退（qwen3 gate_up 未受益且改动风险高）。
- 效果（开发机 2026-12-21，无锁频，1 GiB flush，5 样本）：11 例平均 MBU **78.96 → 79.44%**（原始基线 77.24%）。gate_up（120b prefill）3521→3387 µs（GEMM MBU 78.7→81.8%），gpt-oss-120b-prefill 5754.8→5614.6 µs（MBU 69.72→71.46%），gpt-oss-20b-prefill 1477→1439.2 µs（67.9→69.69%）；qwen3-prefill down 1718→1651 µs（GEMM MBU 72.0→74.9%），两例总耗时 5670→5580 µs（MBU 54.1/53.9→54.84/54.93%）；其余 9 例配置未变。官方 Verify 11/11 通过。
- 否决/未采用：gpt-oss down `tile_n=240`（`bias_tail` dual_copy 要求 tile_n%32==0，240 不满足）；`tile_n=160`（down 1915.6 µs 更差）；`tile_n=288`（1810.3 µs，与 1821.5 噪声内）；`tile_n=320`（UB 溢出 258496>253952）；`_m_grouped_program_silu_tail` split-M（非零 L0C 切片不允许，两累加器版本收益未验证且复杂度高，回退）。

## 10. post_permute SIMD 核流水化尝试（未采用，2026-12-21）
- 尝试 1（H 分块摊平任务 + `T.Pipelined(0, steps, num_stages=2)` + `annotate_buffer_versions` 双缓冲）：qwen3-prefill post 460→503.9 µs、ds-v3-prefill 786→871.5 µs，变慢，回退。
- 尝试 2（每 block 连续 token 区间 + `Inverse` 整段预取到 UB，补 `MTE2_S` 显式 flag 同步）：不再触发 507035（说明旧重写的崩溃点确实是 MTE2→S 缺同步），但 qwen3-prefill post 460→446.2 µs、ds-v3-prefill 786→788.4 µs，收益在噪声内，回退。
- 结论：当前 460/786 µs（约 40% 带宽）不是标量 `Inverse` 读取瓶颈；简单 `T.Pipelined` 反而增加同步开销。需要手工双缓冲（token 级 ping-pong + 显式 MTE2_V/V_MTE3/V_MTE2/MTE3_V flags）或按 hidden 切半以适配 ds 的 UB 容量，否则保持 §6 内核。

## 11. 专家第二轮意见核验（2026-12-21，未改代码）
- 核验 1（动态行/列裁剪）：查看 `tl-cache` 生成代码，`_m_grouped_program` / split-M / bias_tail / silu_tail 的 `asc_mmad` 都是动态维度，例如 `asc_mmad(..., rows, 64, ...)`、split-M 的 `min(rows, 160)` 与 `rows - 160`、N-tail 的 `4096 - max(n_tile*192, 3904)`；A 的 L1 拷贝也按 `rows` 收窄（`T.copy(A[row:row+rows,...], a_l1[0:rows,...])`）。即 MAD 已经按实际 rows/cols 裁剪，**不存在“320 静态整块空算”**；按实际 32768 行算 qwen3-prefill gate_up 约 260 TFLOPS（68.5% 峰值），down 约 250 TFLOPS（66% 峰值），专家按 320×128 算出的 323 TFLOPS 是假设满 tile 计算得到的上限口径。因此「128+128+48 非对称分块 / 动态 m_valid 零起始切片」在当前代码上无额外收益；`acc1[0:rows1,...]` 已经就是零起始动态切片。
- 核验 2（b_down 挪进 post_permute / bias_tail CV 气泡）：A/B（`/workspace/moe_opt/down_nobias_ab.py`，gpt-oss-120b-prefill-bfloat16，2 样本）：
  - 默认 tile (192,192,320,2)：`bias_tail` 带 bias 1819.7µs（MBU 79.4%）vs plain 无 bias 1786.4µs（80.9%），差 **33.3µs（1.8%）**，不是预期的 ~375µs；
  - plain 换 tile_n=240, tile_k=192, stages=2：1797.3µs（80.4%），反而不如 plain 192 tile；bias_tail 在 240 仍因 dual_copy 要求 N%32==0 报错；
  - 结论：`bias_tail` 的 CV 气泡代价很小，挪 b_down 到 post_permute 最多省 33µs，还要在 post 里按 route 增读 bias（gpt-oss 约 94MB L2 量级）并改调用契约，性价比不成立，不实施。
- 核验 3（post_permute 核数）：`get_num_vector_cores()` 返回 56，生成核为 `__vector__`，`blocks=min(56, rows)`，是 56 个 AIV block（不是 28）；带宽 41% 不是 AIV 核数少一半造成的。
- 结论：本轮不改代码，保持 11 例平均 MBU 79.44%（§5/§6/§8/§9 状态，官方 Verify 11/11）。

## 12. post_permute SIMD 核 vaxpy 优化尝试（未采用，2026-12-21）
- 做法：把内层 `vdup(wv[r]) + vmula(acc, v, w)` 换成 `T.simd.vaxpy(acc, v, wv[r], full)`，去掉每个 chunk × route 的 `vdup`（约 25% 向量指令）。
- 结果：qwen3-prefill post 460→450.5 µs、ds-v3-prefill post 786→783.5 µs，均在噪声内；确认 41% 带宽不是向量指令数量瓶颈，而是 MTE2→Vector→MTE3 串行 DMA 流水问题。已回退，保持 §6 内核。
- 另：从生成代码 `device_kernel.asc` 核对，post_permute 核为 `__vector__`、`blocks=min(56, rows)`（56 AIV 全用上）；`_m_grouped_program` 生成的 `asc_mmad` 使用动态 `rows` 与动态 N 尾长（`min(rows,160)` / `rows-160` / `4096-max(n_tile*192,3904)`），不存在静态 320 行空算。

## 13. SetAtomicAdd 微基准：down+post_permute 融合可行性（不采用，2026-12-21）
- 脚本 `/workspace/moe_opt/atomic_microbench.py`，FP32 原子散射写到 `[T,H]`，写字节 = routes×H×4：
  - ds-v3-prefill (T=4096,H=7168,K=8)：`atomic_tile`（每 route 每 256 列 1024B 一块）2791.2 µs = 336.6 GB/s；`plain_tile` 2791.5 µs（原子加无额外开销，瓶颈是 917k 次小 DMA）；`atomic_row`（整行 28.7KB）1258.8 µs = 746 GB/s；`plain_row` 733.1 µs = 1282 GB/s。
  - qwen3-prefill：`atomic_tile` 1584.7 µs = 338.8 GB/s；gpt-oss-120b-prefill：`atomic_tile` 738.0 µs = 255.8 GB/s。
- 结论：按 down GEMM 尾处理能拿到的 tile 粒度（192/256 列）做原子散射写，光写中间面就比现在的 `down_out 写(bf16)+post 786µs` 慢得多（2791 vs ~786+写），且 fp32 中间面让写流量翻倍；**down+post_permute 融合不实施**。

## 14. post_permute 手工 K-流式 Ping-Pong（失败回退，2026-12-21）
- 做法：`in0/in1` 两行 UB 缓冲 + `acc_ub`(fp32) + `yr`，`K` 用 Python tuple 编译期展开，显式 `MTE2_V/V_MTE2/V_MTE3/MTE3_V` 旗标让 `MTE2(r+1)` 与 `SimdVF(r)` 重叠。
- 结果：编译期先遇到前端限制（`range()` 被转成 TIR 循环、`buf if cond else buf` 触发 `_OpIfThenElse` 对 Buffer 的 TypeError），改为 tuple 展开 + 语句 if/else 后编译通过，但运行时 **Vector core execution timed out (507034)**。查看生成 `device_kernel.asc`：编译器调度器把显式旗标与自动 sync（event id 6/7 等）打乱交错，循环体开头就出现 40+ 行 wait/notify，日志还有 `Z3 scheduler failed: unsat, falling back to topological sort`，旗标失衡死锁。已回退，保持 §6 内核。
- 经验：当前 TileLang 前端下不要在核里混用显式 `ascend_set_flag/wait_flag` 与自动同步（除非有办法关闭自动 sync pass）；手工双缓冲必须另寻途径（例如关闭调度 pass 的配置、或改用编译器认可的 `T.Pipelined`/buffer 版本机制）。

## 15. post_permute 手工 K-流式双缓冲落地（采用，2026-12-21）
- 关键修复：`post_permute.py` 新增 `_simd_pass_configs()`，照搬 `pre_permute.py::route_pass_configs()`：`TL_ENABLE_AUTO_SCHEDULE=False`、`TL_DISABLE_SHARED_MEMORY_REUSE=True`、`TL_DISABLE_THREAD_STORAGE_SYNC=True`。关闭自动调度与自动同步后，上一节 §14 的显式旗标不再被编译器调度器打乱，K-流式核正常执行（此前死锁根因就是默认 pass 下 AutoSchedule/InsertSync 与手工旗标冲突）。
- 实现：`_build_reduce_simd` 改为 `in0/in1` 两行 UB 缓冲 + `acc_ub`(fp32) + `yr`；`K` 用 Python tuple 编译期展开（`range()` 会变成 TIR 循环，条件表达式对 Buffer 不合法，均改用元组展开与语句 if/else）；显式旗标 `V_MTE2{0,1,2}`、`MTE2_V{0,1}`、`MTE3_V{0}`、`V_MTE3{0}`：MTE2 搬 route r+1 与 SimdVF 算 route r 重叠，上一 token 的 MTE3 写回与当前 token 归约重叠。k=0 用 `vmul` 初始化 acc，其余 `vld acc_ub + vmula` 后写回。
- 效果（开发机，2 样本分阶段）：qwen3-prefill post 460→369.8 µs（−20%）、ds-v3-prefill post 786→600.1 µs（−24%）、gpt-oss-120b-prefill post 192→175.4 µs（−9%）。
- 全量 11 例（5 样本）平均 MBU **79.44→79.84%**（MFU 28.98%）；逐 case MBU：qwen3-decode 88.85/88.81、qwen3-prefill 55.57/55.57、ds-decode 96.20/96.27、ds-prefill 80.02/80.05、gpt-oss-120b-decode 95.49、gpt-oss-120b-prefill 71.67、gpt-oss-20b-prefill 69.72。官方 Verify 11/11 通过。

## 16. PMU 定位后的 tile 调整（2026-12-21，开发测试口径，待正式 A/B）
- PMU 采集（`torch_npu.profiler`，`PipeUtilization` + `Memory` + `l2_cache`；脚本 `/workspace/moe_opt/pmu_prof.py`）：
  - qwen3-prefill gate_up：3180µs，`aic_mac_ratio=0.800`、`aic_mte2_ratio=0.828`、`aic_mte1=0.262`、`scalar=0.045`、`aiv_vec=0.101`（aiv_time≈3120µs，AIV 尾处理几乎贯穿全程）、`aic_main_mem_read=80.0 GB/s`；
  - qwen3-prefill down：1641µs，`mac=0.779`、`mte2=0.864`、`mte1=0.254`、`scalar=0.122`、`fixpipe=0.059`、`main_mem_read=78.0 GB/s`、`write=5.47 GB/s`（写 D 268MB 吻合）；
  - gpt-oss-120b gate_up：3409µs，`mac=0.512`、`mte2=0.996`、`mte1=0.184`、`aiv_vec=0.112`、`main_mem_read=58.9 GB/s`；
  - gpt-oss-120b down：1818µs，`mac=0.440`、`mte2=0.995`、`mte1=0.214`、`scalar=0.072`、`main_mem_read=65.1 GB/s`。
  - 结论：gpt-oss 两 GEMM 是 MTE2 饱和（99.5%+）；qwen3 两 GEMM 的 MAC 与 MTE2 同时 ~80%；`aic_main_mem_read` 按 28 核折算的读取量 ≈ 权重一次 + A 按 n_tiles 的 L2 重读（qwen3 down 3.61GB vs 权重 1.61 + A 0.10 + L2 重读），说明 HBM 侧接近理想流量、剩余差距在 MTE2 读取效率（gpt-oss 的 384B/640B 行突发）与 MAC/流水利用率。
- 采纳的改动（`moe/grouped_gemm.py::_tiles`）：
  1. ragged 分支 `rows_per_expert < 192` 时尝试 `tile_m=160` + 更宽 `tile_n`（从 (384,320) 选能整除 n、非门控需 32 倍数且 `4*160*t ≤256KiB` 的，且要求比当前 tile_n 更宽才改）。gpt-oss prefill gate_up 192×320→**160×384×192, stages=2**（tile_out=192，n_tiles 18→15）：3521→3387→**3312.3µs（83.7%）**；down 192×192→**160×320×192, stages=2**（n_tiles 15→9）：1820→**1801.9µs（80.2%）**。ds-v3 prefill 等无更宽整除候选的保持 192 不变。
  2. `allow_n_tail`（qwen3-prefill down）在覆盖到 `tile_m=320,tile_n=192` 后，若 `2*(tile_m+tile_n)*128*4 ≤512KiB` 且 `k%128==0` 则 `stages=4`（后续 tile_k 选择自动落在 128）：1651→**1608.5µs（76.9%）**。
- 否决：qwen3 gate_up `256×256×256, st2`（tile_o=128，n_tiles 12）3366.5µs/66.7%，差于现配置 3183/70.5%；qwen3 down `k=64, stages=8` 2101.9µs，更差；qwen3 gate_up plain(无激活，输出 2F) 3031.3µs vs 融合 silu 3182.3µs，差 151µs 但独立激活核需要额外 ~300MB 读写（>200µs），不拆分。
- 全量 11 例（5 样本）平均 MBU **79.84→80.05%**（MFU 29.14%）；逐 case MBU：qwen3-decode 88.81/88.68、qwen3-prefill 55.93/55.98、ds-decode 96.22/96.23、ds-prefill 80.16/80.11、gpt-oss-120b-decode 95.64、gpt-oss-120b-prefill 72.92、gpt-oss-20b-prefill 69.93。官方 Verify 11/11 通过。

## 17. post_permute chunk 4 路展开（采用，2026-12-21）
- 背景：§15 后 post 核虽已双缓冲，但 ds-v3-prefill post 仍 600µs（529MB 对应 881 GB/s，仅 55% 峰值）；估算每 chunk 的 `vld→vcvt→vld acc→vmula→vsts` 依赖链在顺序循环里约 15 cycles × 65k chunk 迭代 ≈ 600µs，实际已从 DMA 瓶颈转为 **VPU 依赖延迟瓶颈**。
- 做法：`_build_reduce_simd` 的累加 SimdVF 与 cast SimdVF 改为每 4 个 64 元素 chunk 一组（`for g in T.serial(groups)`，组内 4 条独立链先 vld/vcvt 再 vmula 再 vsts 交错，隐藏依赖延迟；`chunks%4` 的尾块用尾循环处理，覆盖 2880/4096/7168 等 hidden）；权重 `vdup(wv[r])` 从 chunk 循环内提到 SimdVF 开头（每 route 只做一次）；cast 段同样 4 路展开。
- 效果（分阶段 2 样本）：qwen3-prefill post 369.8→**270.3µs**（−27%）、ds-v3-prefill 600.1→**422.8µs**（−30%）、gpt-oss-120b-prefill 175.4→**130.5µs**（−26%）。
- 全量 11 例（5 样本）平均 MBU **80.05→80.54%**（MFU 29.44%）；逐 case MBU：qwen3-decode 89.07/89.02、qwen3-prefill 56.84/56.88、ds-decode 96.44/96.49、ds-prefill 80.86/80.87、gpt-oss-120b-decode 95.72、gpt-oss-120b-prefill 73.49、gpt-oss-20b-prefill 70.28。官方 Verify 11/11 通过。
- 本轮同期否决：gpt-oss prefill `tile_k=320, stages=1`（gate_up 4124.5µs、down 2110µs，更差）；qwen3-prefill gate_up `tile_k=64, stages=8`（4902.9µs，更差）；qwen3 down `tile_k=64, stages=8`（2101.9µs，更差）。

## 18. 单调专家游标 + qwen3 gate_up silu_tail 4 累加器 split-M（采用，2026-12-21）
- 背景（PMU 线索）：4 个 GEMM 的 `aic_scalar_ratio × 耗时 / 单核 tile 数` 都约 1.9~2.0µs/tile；源码里 `while tile < total` 每个 tile 从 `Sizes[g]` 全局标量扫描全部 experts 找当前 tile 所属 group（qwen3 E=128 / gpt-oss E=128），且编译器把 `Sizes[g]` 读放在条件外，每 tile 128~256 次 GM 标量读。
- 改动 1（`gemm/grouped.py` 全部 6 个 m-grouped 程序，含 plain/silu_tail/bias_full/bias_tail/swigluoai_full/swigluoai_tail）：把每 tile 重扫改为**单调 group 游标**——块内维护 `group/g_base/g_tiles`，每个 tile 只向前推进越过已结束的 group（`while tile >= g_base + g_tiles: ...`），`rem = tile - g_base`。全核只读一遍 `Sizes`。A/B：qwen3-prefill down 1608.5→1599.8µs，gate_up 3183→3172.5µs，gpt-oss gate_up 3312.3→3309.7µs、down 1801.9→1797.4µs（收益很小，scalar 与 MTE2/MMA 多数可重叠；但改动干净保留）。官方 Verify 11/11 通过。
- 改动 2（`gemm/grouped.py::_m_grouped_program_silu_tail` + `moe/grouped_gemm.py::_tiles`）：对 `tile_m=320` 的 gate_up（原 L0A 单缓冲 + stages=2）做 split-M：`sub_m=160`，4 个零起始 L0C 累加器 `acc_g0/acc_u0/acc_g1/acc_u1`（合计仍 240KiB ≤256KiB），`a_l0` 以 `(160,64)` 双缓冲；epilogue 按两半分别 dual_copy + SimdVF（复用 `c_ub/g_ub/d_ub` 的零起始行区间，第二半用 `D[row+sub_m : ...]`）；`_tiles` 的 rows≥256 分支增加 stages=4/tile_k=128 选择（L1=2*(320+192)*128*4=512KiB 恰好）。A/B：qwen3-prefill gate_up 3172.5→**3098.4µs**（GEMM MBU 70.7→72.4%），down 1603.6µs（噪声内）。
- 全量 11 例（5 样本）平均 MBU **80.54→80.77%**（MFU 29.63%）；逐 case MBU：qwen3-decode 89.15/89.09、qwen3-prefill 57.66/57.59、ds-decode 96.50/96.55、ds-prefill 81.18/81.19、gpt-oss-120b-decode 95.71、gpt-oss-120b-prefill 73.52、gpt-oss-20b-prefill 70.33。官方 Verify 11/11 通过。

## 19. gpt-oss down tile_k=256（K-tail 64）尝试：被前端限制阻断（未采用，2026-12-21）
- 动机：gpt-oss prefill down 用 `160×320×192, st2`，B 权重行突发 384B（非 2 的幂），MTE2 已 99.5% 饱和但有效带宽 ~80%；`tile_k=256` 可给 512B 对齐突发，`2880=11×256+64`，尾块 64=mad_k。
- 实现尝试：在 `_m_grouped_program_bias_tail` / `_m_grouped_program` 中把 K 循环拆为 `full_tiles=k//tile_k` 主循环 + `tail_k=k%tile_k` 尾步骤（尾步骤用更窄的 `a_l1[0:rows, 0:64]` / `b_l1[0:cols, 0:64]` 拷贝并执行 1 个 mad slice），并在 `grouped_gemm.py` 于 `k%tile_k!=0` 时跳过 `bias_full` 编译、dispatch 回落到 `bias_tail`。
- 阻断点：编译时报 `Ascend GM->L1 row padding requires a zero-based destination region covering the full col axis; got destination ranges (..., I.Range(0, 64))`——TileLang Ascend GM→L1 拷贝要求目标 L1 区域覆盖完整列轴，不能只拷 `tile_k=256` 布局的 0:64；单独为 tail 分配 `(tile_m, 64)` L1 缓冲则 L1 容量超限（`2*(160+320)*256*2 + (160+320)*64*2 = 540 KiB > 512 KiB`）。因此该 512B 突发方案在当前前端不可实现。
- 已全部回退（`gemm/grouped.py`、`moe/grouped_gemm.py` 与 §18 已验证快照逐字节一致），保持平均 MBU 80.77%。
- 追加验证（专家提示的 504 KiB 破局）：把 gpt-oss down 的 `tile_n` 从 320 降到 288（`2880/288=10`，`288%32==0`），主 L1 448KiB（stages=2, tile_k=256）+ 独立 tail L1 56KiB = 504KiB ≤512KiB；按「GM→L1 目标必须覆盖其布局完整列轴」的要求为 tail 分配独立 `(tile_m,64)/(tile_n,64)` L1 缓冲后**编译运行成功**，实测 down **1799.5µs**（当前 `160×320×192,st2` 为 1801.9µs，差 −2.4µs 在噪声内）。结论：512B 对齐突发对 gpt-oss down 的 MTE2 饱和没有实际增益，仍不采用；相关 K-tail 代码已回退。

## 20. 改动后 PMU 对比、核间均衡与跨 tile 流水诊断（2026-12-21）
- 改动后 PMU（`pmu_prof.py`，PipeUtilization，目录 `/workspace/moe_opt/pmu-after-1797834500`）：

| kernel | 耗时 µs（前→后） | mac（前→后） | mte2（前→后） | mte1（前→后） | scalar（前→后） | fix（前→后） | aiv_vec | L2 Hit Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| qwen3 gate_up | 3177.9→3092.2 | 0.800→**0.824** | 0.828→**0.919** | 0.262→0.280 | 0.045→0.050 | 0.016→0.018 | 0.105 | N/A |
| qwen3 down | 1641.1→1609.7 | 0.779→**0.804** | 0.864→**0.967** | 0.254→0.270 | **0.122→0.045** | 0.059→0.062 | 0 | N/A |
| gpt-oss gate_up | 3408.8→3314.9 | 0.512→0.512 | 0.996→0.996 | 0.184→0.174 | **0.045→0.012** | 0.010→0.010 | 0.096 | N/A |
| gpt-oss down | 1818.5→1799.6 | 0.440→0.484 | 0.995→0.994 | 0.214→0.174 | **0.072→0.015** | 0.010→0.010 | 0.071 | N/A |

  - 单调游标确实消掉了每个 tile 的 scalar 扫描：qwen3 down scalar 时间 200µs→72µs（−128µs），gpt gate_up 153µs→40µs（−113µs），gpt down 131µs→27µs（−104µs）；但 scalar 与 DMA/MMA 大部分重叠，端到端只兑现为 qwen3 down −31µs（且混入 k128/st4 改动）、gpt gate_up −94µs（混入 160×384 改动）。
  - qwen3 gate_up 恢复 L0A 双缓冲后 mac 0.800→0.824（+2.4pt），同时 mte2 0.828→0.919（+9.1pt）→ 现在更受 MTE2 限制；qwen3 down mte2 0.967 几乎饱和，scalar 降到 0.045。
  - L2：分别用 PipeUtilization 和 `AiCMetrics.L2Cache` 采两次（`/workspace/moe_opt/pmu-after-1797834500`、`pmu-l2-1797834567`），该 CANN/torch_npu 版本的 `l2_cache.csv` **Hit Rate 列恒为 `N/A`**，只有 `Victim Rate`（0.140~0.148）和 `TLB Hit Rate≈1.0`；无法给出真实 L2 命中率。`aic_main_mem_read_bw` 按 28 核折算仍与「权重读一次 + A 按 n_tiles 的 L2 重读」一致，说明 L2 命中存在且 A 主要命中，但拿不到官方 hit rate 数值。
- 28 核负载均衡（模拟真实路由 sizes + 当前 tile 分配，脚本 `/workspace/moe_opt/balance_sim.py`）：
  - qwen3-prefill：gate_up 2048 tiles，每核 73/73.1/74（+1.2%）；down 2816 tiles，100/100.6/101（+0.4%）；行数加权 +2.2%/+0.9%。
  - ds-v3-prefill：4096 tiles，146/146.3/147（+0.5%/+1.3%）。
  - gpt-oss-120b-prefill：gate_up 1920 tiles（+0.6%/+1.5%），down 1152 tiles（+2.1%/+2.1%）。
  - gpt-oss-20b-prefill：gate_up 480 tiles（**+5.0%/行数 +6.7%**），down 288 tiles（**+6.9%/行数 +8.8%**）——确实存在尾波不均，但实测调均衡 tile 无收益：gate_up tile_n=288（nt=20，模拟降到 +0.6%）**设备报错 507015**（swigluoai tail tile_out=144/local_out=72 不满足约束或编译生成问题，未能运行）；down tile_n=288（nt=10）466.1µs、tile_n=160 485.0µs，对比当前 down tile_n=320（nt=9）465.7µs 无改善。说明该 kernel 受共享 HBM/MTE2 带宽约束，最大核尾波并未显著拉长总墙钟时间。
- 跨 tile 流水检查（`device_kernel.asc`）：
  - qwen3 gate_up（4 累加器 split-M，文件 `72c23d2af845.../device_kernel.asc`）：无 `pipe_barrier`；每个累加器的 `asc_sync_wait(PIPE_FIX, PIPE_M, id)` 只在 `(ki==0 && m_slice==0)` 执行，`notify(PIPE_M, PIPE_FIX)` 只在 `(ki==31 && m_slice==1)` 执行 → 下一个 tile 的首个 MAD 要等上一个 tile 的 Epilogue Fixpipe（L0C→UB dual_copy）释放累加器；但下一个 tile 的 `ki=0` MTE2 拷贝在 wait 之前发出，可与上一 tile 尾处理重叠。AIV 侧有 `asc_sync_intra_wait/arrive(PIPE_FIX, ...)` 做 CV 握手。
  - qwen3 down（plain split-M，文件 `d50ba82c984e.../device_kernel.asc`）：同样只在 `(ki==0 && m_slice==0)` wait FIX_M0、`(ki==11 && m_slice==1)` notify M_FIX0；epilogue 两次 `asc_copy_l0c2gm` 后 `notify(PIPE_FIX, PIPE_M)`。按 PMU，fixpipe ratio 0.059→0.062（约 100µs/1609µs），gate_up fixpipe 0.018（约 56µs/3092µs）→ 跨 tile L0C drain 的直接上限只有几十~100µs，不是 1.4ms 缺口的主体。
- qwen3-prefill 1.4ms 缺口分解（PMU 口径）：gate_up+down 实际 4702µs，其中 MAC 有效时间 2548+1294=3842µs（对比理论 FLOPs/378TF=3268µs，MAC 活动时效率约 85%，形状尾块/N-tail/16 行对齐损失约 574µs），MAC 空闲 860µs（MTE2 活跃 2842+1557=4399µs，占 94%，主要是等 MTE2 数据）；剩余约 1.4ms 缺口 ≈ 574µs 形状效率损失 + 860µs MTE2 等待，跨 tile 排空和核间不均各占很小。

## 21. 大 routes pre_permute 宽路由核 + ds-v3 down 160×320（采用，2026-12-21）
- **大 routes pre_permute 三阶段宽路由核**（`moe/pre_permute.py::make_route_wide`）：
  - `hist`（56 blocks）：各块只对自己 token chunk 的 routes 做标量直方图（ids/base 先搬 UB，`MTE2_S` 同步后标量读；空闲块必须清零并写回 counts 全零行，否则 workspace 残留 `torch.empty` 垃圾会让 prefix/base 越界触发 507035），写 `counts[bx, E]`；
  - `prefix`（1 block）：把 `[B,E]` counts 一次搬 UB，SimdVF 按列累加求 totals → scalar 前序求 `offsets/ends`（`cur_ub` 直接 scalar 写入 + `S_V` 同步，避免 offsets 经 GM MTE3→MTE2 回绕的 507035 风险）→ SimdVF 计算每块 `base[b,:]` 并写回 GM；
  - `scatter`（56 blocks）：读 `base[bx,:]`/本块 ids 到 UB，标量求本块 `inverse`（`S_MTE3` 后写 inverse），再逐 token 读一次 hidden 行、按 K 路由散射写 `y[dest,:]`（沿用原 fused 核的 `MTE3_MTE2`/`MTE2_MTE3` flag 模式与 `MTE3_S` 收尾）。
  - 生效条件 `_wide_blocks`：`E % 64 == 0` 且 UB 预算满足（prefix counts+base ≤160KiB、scatter chunk ids/inv+row ≤200KiB、blocks≤56）；否则保持原 torch 回退。
  - 正确性：分段脚本 `test_wide_pre.py` 逐段对比 torch（hist/ends/base/inverse/y 全过）；官方 Verify 11/11 通过。
  - 效果：分阶段 pre ds-v3-prefill 493→**426.2µs**、qwen3-prefill 260.8→**255.4µs**；全量 11 例平均 MBU **80.77→81.56%**（MFU 29.94%），逐 case：qwen3-decode 90.94/91.11、qwen3-prefill 58.37/58.35、ds-decode 97.01/97.00、ds-prefill 81.83/81.87、gpt-oss-120b-decode 95.62、gpt-oss-120b-prefill 74.59、gpt-oss-20b-prefill 70.45。
- **ds-v3-prefill down 160×320 N-tail**（`_tiles` rows<192 分支）：`allow_n_tail and not gated` 时允许非整除的宽 N 候选（优先 320，其次 384）并要求 32 倍数与 `4*160*t ≤256KiB`；`tile_k` 选择沿用 256/st2。A/B：down 5704→**5614.7µs**（MBU 89.1→90.4%）；gate_up 保持 192×256×256,st2（试 160×256×128,st4 为 10809.7µs，略差于 10722）。
- 全量 11 例（5 样本）平均 MBU **81.56→81.61%**（MFU 29.97%）；逐 case：qwen3-decode 91.05/91.09、qwen3-prefill 58.36/58.39、ds-decode 96.98/97.01、ds-prefill 82.19/82.22、gpt-oss-120b-decode 95.66、gpt-oss-120b-prefill 74.37、gpt-oss-20b-prefill 70.41。官方 Verify 11/11 通过。
- 同期否决：qwen3-decode down 宽 N `64×512,k128,st3` 1150.2µs / `64×384,k192,st3` 1145.2µs，与当前 `64×256,k256,st3` ~1147µs 无差异（qwen3-decode 本轮提升来自宽路由 pre_permute，pre 63→约 20µs 量级）；ds-v3 gate_up `160×256,k128,st4` 10809.7µs 略差；qwen3-prefill 双桶 M 分流（small rows≤256 用 tile_m=256、large 用 320）需要两套 kernel 共享输出 buffer 的架构改造，本轮未实施。

## 22. L2 缓存提示：权重 B GM→L1 读取 `NOTALLOC_KEEP`（采用，2026-12-21）
- 灵感来源：mamba2 第二轮经验（仅给输入 GM→L1 读取加 L2 缓存控制提示，不改计算/掩码/输出契约；grouped prefill MBU +38 点；输出写回加 L2 提示反而变慢未采用）。
- 做法：`gemm/grouped.py` 全部 6 个 m-grouped 程序（plain / bias_full / bias_tail / swigluoai_full / swigluoai_tail / silu_tail）的**权重 B GM→L1 读取**统一加 `l2_cache_ctrl="NOTALLOC_KEEP"`（共 14 处 T.copy），让 GB 级权重流不占用 L2；A 读取保持默认策略。
- A/B（`gemm_prof.py`，同机前后对比）：
  - qwen3-prefill gate_up 3098.4→3086.7µs、down 1603.6→1583.9µs；
  - ds-v3-prefill gate_up 10743→10437.5µs（−306µs，GEMM MBU 93.6%）、down 5614.7→5485.3µs（−129µs）；
  - gpt-oss-120b-prefill gate_up 3312.3→3138.2µs（−174µs，MBU 88.3%）、down 1801.9→1669.8µs（−132µs）。
- 尝试 A 读取加 `NORMAL_PREF`：qwen3-prefill gate_up 3089.3µs vs 仅 B 提示 3086.7µs，无进一步收益（噪声内略差），已回退为默认。
- 全量 11 例（5 样本）：平均 MBU **81.61→84.50%**（+2.89 点），MFU 30.86%；逐 case MBU：qwen3-decode 96.50/96.47、qwen3-prefill 58.35/58.37、ds-decode 99.51/99.54、ds-prefill 83.94/83.84、gpt-oss-120b-decode 96.69、gpt-oss-120b-prefill 77.83、gpt-oss-20b-prefill 78.45。官方 Verify 11/11 通过。
- 说明：这是全局性收益（11 例中 9 例提升，gpt-oss-20b-prefill +8.0 点、qwen3-decode +5.4 点），验证了 mamba2 的第二轮经验；输出写回 L2 提示未尝试（mamba2 已证明会变慢）。

## 23. post_permute X 读取 L2 提示 + 宽路由 scatter 双缓冲（采用，2026-12-21）
- **post_permute**：`_build_reduce_simd` 与简化 SimtVF 路径中 `X[Inverse[...], :]` 的大输入读取加 `l2_cache_ctrl="NOTALLOC_KEEP"`（X 为 routes×F 流式读一次；W 小权重保持默认缓存；输出写回不加提示——mamba2 经验已证明写提示会变慢）。A/B（stage_prof）：qwen3-prefill post 270.3→263.3µs、ds-v3 post 422.8→420.5µs、gpt-oss-120b post 130.5→126.3µs。
- **宽路由 scatter**：`make_route_wide` 的 scatter 增加 `row0/row1` 双缓冲 + 预取下一 token 行（显式 `MTE3_MTE2`/`MTE2_MTE3` 旗标，slot flag 初始 prime、结束时双槽 drain 保持平衡），X 读取加 `NOTALLOC_KEEP`；上一 token 的 K 次散射写回与下一 token 的 hidden 行加载重叠。A/B（stage_prof）：qwen3-prefill pre 255.4→252.7µs、ds-v3 pre 426.9→423.8µs、gpt-oss-120b pre 111.2→107.1µs（收益很小，说明 scatter 已贴近带宽上限）。
- 全量 11 例（5 样本）平均 MBU **84.50→84.58%**（MFU 31.00%）；逐 case：qwen3-decode 96.17/96.12、qwen3-prefill 59.00/59.01、ds-decode 99.38/99.34、ds-prefill 84.13/84.09、gpt-oss-120b-decode 96.70、gpt-oss-120b-prefill 78.10、gpt-oss-20b-prefill 78.40；官方 Verify 11/11 通过。
- 已同步 `moe/pre_permute.py`（`dc25028f...`）与 `moe/post_permute.py`（`7121fdec...`）快照及 `kernel/SOURCE.md`；工作树未提交。

## 24. qwen3-prefill 双桶 M 分流（采用，2026-12-21）
- 背景：qwen3-prefill 是 11 例唯一短板（58.4~59.0%）；48% 专家 rows 257~295，52% 专家 rows ≤256，全用 `tile_m=320,tile_n=192` 让 52% 小专家也被迫承受窄 N 的 A MTE2 重读（gate_up 16 次/tile_o=96、down 22 次/tile_n=192）。
- 做法（`moe/grouped_gemm.py`，仅当 `tile_m==320 && not masked && not fuse_swigluoai && not fuse_bias`）：
  - 小桶（rows ≤256）：gate_up 用 silu_tail `256×256×256,st2`（tile_o=128，n_tiles 16→12）；down 用 plain `256×256×256,st2`（n_tiles 22→16）；
  - 大桶（rows >256）：沿用现有 `320×192×128,st4` 的 gate_up/down 核（silu_tail split-M 4 累加器 / plain split-M 双累加器）；
  - 两套核均以 `tilelang.compile(..., out_idx=[])` 编译，forward 用 `torch.where(sizes<=256, sizes, 0)` 与互补 mask 生成两张 Sizes 表（starts 保持原值），两次 launch 写同一 `torch.empty` 输出张量的互不重叠行，无运行时分支。
  - 条件不满足/编译异常时自动回落原路径；E 等非目标形状不触发。
- 效果（5 样本 + 官方 Verify 11/11）：qwen3-prefill f16 5190.2→**4955.6µs**、bf16 5189.3→**4958.2µs**，MBU **59.00/59.01→61.79/61.76%**（单 case +2.8 点）。
- 全量 11 例平均 MBU **84.58→85.10%**（MFU 31.54%）；逐 case：qwen3-decode 96.16/96.26、qwen3-prefill 61.79/61.76、ds-decode 99.32/99.31、ds-prefill 84.08/84.14、gpt-oss-120b-decode 96.86、gpt-oss-120b-prefill 78.24、gpt-oss-20b-prefill 78.12；官方 Verify 11/11 通过。
- 已同步 `moe/grouped_gemm.py`（`58daddeb...`）快照与 `kernel/SOURCE.md`；工作树未提交。

## 25. rows≤128 双桶候选与 qwen3 小桶 k128/st4 实测（均否决，2026-12-21）
- 专家提议把双桶扩展到 rows≤128（ds-v3/gpt-oss）以解锁 `tile_m=128` 宽 N；用 `tile_ab.py` 实测候选（repeats=2/warmup=1）：
  - ds-v3 down 小桶 `128×512×128,st3`：**7856.9µs**（当前 `160×320×256,st2` 5485.3µs，差 +43%，L0B 退化为单缓冲 + tile_m=128 尾块效应）；`128×448×128,st3` **8076.3µs**，更差。
  - gpt-oss-120b gate_up 小桶 `128×480×192,st2`：device error 507015（swigluoai_tail 的 dual_copy/tile_o=240 约束不支持，与专家预判一致）。
  - gpt-oss-120b down 小桶 `128×480×192,st2`：**2309.6µs**（当前 `160×320×192,st2` 1669.8µs，+38%）。
  - ds-v3 gate_up 小桶的 `tile_o=256` 在当前 silu_tail 核上被 `local_out = tile_o//2 > 64` 约束直接拒绝（候选仅 128/96/64/32），无法获得 n_tiles 减半。
- qwen3-prefill 小桶改 `256×256×128,st4`：4984.8µs / MBU 61.43%，比当前 `256×256×256,st2` 的 4956µs / 61.79% 更慢（+29µs），已回退恢复 `256×256×256,st2`。
- 结论：rows≤128 双桶不成立（L0B 单缓冲/尾部约束/小专家 m_tiles 增加抵消了 A 流量收益），qwen3 小桶维持原配置；worktree 与已验证快照（85.10%，Verify 11/11）一致，未提交。

## 26. 实验 A：qwen3-down L1 A-Stationary 原型（独立脚本，未达预期，2026-12-21）
- 原型脚本 `/workspace/moe_opt/astationary_proto.py`：qwen3-down 形状（numel=32768,E=128,n=4096,k=1536,fp16,uniform 256 rows/组）；`A[304,768]` 常驻 L1、K 切 2 段、每段横扫 22 个 n_tile，`B[192,64]`×2 双缓冲，输出两份 fp32 部分和 C0/C1；与现有 plain 核（320×192×128,st4, cd_dtype=float32）同张量同时钟对比。
- 结果：
  - v1（单 304×192 累加器 + 单 L0A/L0B）：astat 2978.6µs vs plain 1811.3µs（**1.644×**）；
  - v2（split-M sub_m=160 双累加器 + a_l0/b_l0 2 版本 + b_l1 2 版本）：astat **2477.0µs** vs plain **1793.9µs**（**1.381×**），仍慢 38%；
  - 数值：C0+C1 与 plain fp32 输出 max_abs=1.07e-4，fp16 舍入后 close_frac=1.000。
- 归因：A 的 L2→L1 重搬（约 2.1GB）虽被省掉，但 (1) 两份 fp32 部分和写回 1.07GB（即使未计后续 AIV 读回/归约；plain 只写 0.54GB）(2) K 切 2 段后每 B 拷贝仅 64 深（24KB）搬运效率低、外层 12 步 Pipelined 太短 (3) block 独占 group 的 128/28 负载尾波 +9.4%。因此“2 段部分和写 GM”的朴素 A-Stationary 不成立；若要可行必须做 L2 ring + AIV 逐 tile 即时归约（避免整张 C_part 落 HBM）+ 更深 B 搬运 + 跨组均衡调度，工程量与风险大，本轮先记录负结果。
- 生产内核未改动，仍为已验证 85.10%（Verify 11/11）状态。

## 27. 实验 A v3 探针：按专家 4 条修正（K/3、512 任务、L2 私有 C_part、NOTALLOC_KEEP；仍慢，2026-12-21）
- 改动（`astationary_proto.py` v3）：K 分 3 段各 512，`A_l1[304,512]`（304KiB）常驻、`B_l1[192,256]` 双版本（192KiB，GM→L1 加 `NOTALLOC_KEEP`），合计 496KiB；任务切为 512 个 `(expert, n_group)`（G=4，每组 5~6 个 n_tile）分给 28 核；前两段 kc=0,1 写 37.4MiB 核私有 L2 环 `C_part[28,6,304,192]` fp32，kc=2 写最终 fp16 D；基线改为 fp16 输出的现有 plain 核（`320×192×128,st4, cd_dtype=None`）。
- 结果（同张量、同 torch event 计时）：
  - 含 kc=0,1 写 C_part：astat **2493.3µs** vs plain **1579.9µs**（**1.578×**）；
  - 诊断变体（跳过 kc=0,1 的 C_part 写回，只剩 A-stationary 计算 + 最终 fp16 写）：astat **2270.7µs** vs plain **1591.5µs**（**1.427×**）；
  - 编译报告：`Ascend auto-schedule reached an intra-core flag-id high-water mark of 16 for M_MTE1 ... limit 8; RewriteFlagToBuf ... get_buf/rls_buf`，编译耗时 75.6s/72.6s。
- 归因：4 条修正后 C_part 写回只解释约 220µs（2493→2271）；主因是每个 n_tile 的 3 个 kc 各自用 2 步 `T.Pipelined(2,st2)` 嵌套（每个 n_tile 3 次流水填充/排空）叠加自动调度 M_MTE1 旗标溢出 spilling，即使省掉 ~1.7GB A MTE2 流量，内核流水本身仍比 plain 慢 43%。因此 TileLang 这种嵌套写法下的 A-Stationary 不成立；要继续必须把 (n_tile, K_sub) 展平为长流水/手工旗标（像 post_permute K-streaming 那样）+ AIV 实时归约，属于大改，本轮记录证据。
- 说明：v3 是纯 AIC timing 探针（kc=0,1 部分和未做最终求和，未做数值校验；v1/v2 已验证数值 fp16 100% close）。生产内核保持 85.10%（Verify 11/11）未动。

## 28. 实验 A v4（展平流水）与实验 A 关闭（2026-12-21）
- 按专家建议把 `(nt, sb)` 展平为单层长流水 `for step in T.Pipelined(n_cnt * 2, num_stages=2)`（`nt=step//2, sb=step%2`），仍为跳过 kc=0,1 C_part 写的诊断版；编译 57.1s，仍有 `M_MTE1 flag-id high-water 9 > 8` 溢出警告（提示从 16 降到 9 但未消失）。
- 结果：**astat 2215.1µs vs plain 1598.9µs（1.385×）**，距专家判定线 `<1250µs` 很远（仍慢 616µs）。
- 结论：按专家规则**正式关闭实验 A**。证据链：v1 1.644× → v2 1.381× → v3 含 C_part 1.578× / 诊断 1.427× → v4 展平诊断 1.385×；即使省掉 C_part 写、展平流水，TileLang 自动调度下 A-Stationary 仍慢 38%+，且 v3 实测 C_part 私有 L2 写回本身要 +222µs（会吃掉 qwen3 down 约 260µs A 重读收益的大半）。继续需手工旗标/CCE 重写，回报低，关单。
- 生产内核保持 85.10%（Verify 11/11）未动。

## 29. 实验 B Stage B0：双 Stream 硬件并发探针（2026-12-21）
- 脚本 `/workspace/moe_opt/stream_probe.py`：ds-v3-prefill fp16 shapes；NPU event 计时（3 次均值）；测 pre(AIV-only wide 3-kernel) 与 down(AIC-only plain) / gate_up(MIX silu_tail) 各组合。
- 结果：pre_alone 407.9µs；down_alone 5595.2µs；pre||down wall **6000.4µs**（并发内 pre 504.3 / down 5957.0；相对单独顺序相加 6003.1 净省 **2.7µs**，91.4% 重叠但带宽争用抵消）；gate_alone 10474.8µs；pre||gate wall **10878.0µs**（pre 425.3 / gate 10840.7；相对单独相加 10882.7 净省 **4.7µs**，91.2% 重叠）。
- 结论：硬件支持双 Stream 时间线重叠（MIX_AIC 也不阻塞另一条流 AIV），但 pre 的 408µs 几乎等量转嫁给 down(+362µs)/gate(+366µs) 的 HBM/L2 争用；双 Stream 藏 pre/post 净收益≈0，否决。

## 30. 实验 B 单流单缓冲 Expert-Wave L2 驻留原型（ds-v3 W=8 / qwen3 W=4，2026-12-21，否决）
- 脚本 `/workspace/moe_opt/wave_proto.py`：每波 32 专家；ds W=8 wave_rows=4096（waveA 58.7MB + waveAct 16.8MB = 75.5MB）；qwen3 W=4 wave_rows=8192（67.1+25.2=92.3MB）；元数据 torch.argsort 得 src_tokens（计时计入）；波内 gather（56 AIV 搬 hidden→wave_A）、gate_up（复用生产 silu_tail builder，numel=wave_rows, experts=32, B 切片）、down（复用生产 plain builder，输出切片）；post 仍最后跑一次未计时。
- 实测（同事件计时，3 次均值）：ds-v3 基线 meta 43.5 + pre 435.5 + gate 10477.8 + down 5588.0 = **16501.2µs**，Wave=**17200.0µs（+698.8µs）**；单波 gather 50.0、gate 1264.1、down 639.1，组件估算 15669.2µs；正确性 gather exact=True、gate/down maxdiff=0。qwen3 基线 meta 42.2 + pre 259.0 + gate 2604.6 + down 1548.4 = **4412.0µs**，Wave=**4682.5µs（+270.5µs）**；单波 gather 58.7、gate 620.8、down 321.8，估算 4047.6µs；正确性 maxdiff=0。
- 结论：波次化 gather 没比原 pre 快（443 vs 435µs）；波内 GEMM 组件估算虽省 ~0.84ms/0.36ms，但单流 25 次 kernel launch（每波 gather 仅 ~50µs 小核）+ 波内尾波使实际 wall 比组件估算多 1.53ms/0.63ms，彻底吃掉 L2 收益并倒亏；加 post 后总耗时劣于官方基线。单流单缓冲 Expert-Wave 方案否决。
- 实验 B 三个形态（双 Stream / MIX 跨核 ring 需 CCE 手写且 268MiB>L2 / 单流单缓冲波次）均已实测或核算判负；生产内核保持 **85.10% MBU / MFU 31.54% / Verify 11/11** 未动，未提交。

## 31. 实验 B 单流波次：官方 device-busy-union 重测与 Host 空隙证伪（2026-12-21）
- 用官方 `ProfilerTimer`（1GiB flush，WARMUP=1/REPEATS=2）重测 `wave_proto.py`：ds-v3-prefill 基线 busy_union **16342.1µs** vs wave_fast **17009.1µs（+667.0µs）**；qwen3-prefill 基线 **4297.3µs** vs wave_fast **4565.0µs（+267.7µs）**。官方口径下波次同样更慢。
- Host 空隙证伪：预构造切片的 WAVE_FAST `event_wall=17148.0µs`（与原 wave 17148.3 一致），整轮 25 次 kernel 的 CPU 提交总耗时仅 **135.8µs**（qwen3 13 次仅 **78.0µs**），不是 1.53ms/0.63ms 的 Host 空泡；组件和估算不具可加性（单波重复计时把同一 `down_out` 切片反复热留 L2、未算 470MB 最终写回与工作集驱逐），真实 8 波下官方 busy_union 已证实更慢。按专家判定不再做 NPUGraph/静态化 launch 优化，也不继续 gpt-oss W=4。
- 修正 §30 归因：主因不是 launch 次数，而是单波重复测量假象（同一 58.7MB down_out 切片热覆盖）叠加真实多波 L2 工作集 134MB>128MiB 的脏行驱逐/写回；结论仍是单流波次否决。

## 32. 牌 1/牌 2：L0C FP16 累加不可用 + 最新 PMU 复核（2026-12-21）
- **牌 1（L0C FP16 累加）不成立**：`/workspace/moe_opt/test_l0c_f16.py` 用 `T.alloc_l0c((64,64),"float16")` + fp16 gemm 编译，bisheng 报 `error: no matching function for call to 'asc_mmad'`（`__cc__ half*` 累加器无硬件指令），TileLang/CANN 不支持 L0C fp16 累加；关闭。
- **牌 2（最新 PMU，`/workspace/moe_opt/pmu-final-1797840156`，PipeUtilization）**：
  - qwen3 gate_up 双桶（按调用顺序 task66=小桶、task67=大桶）：小桶 dur1345.9µs、mac 0.847、mte1 0.255、mte2 **0.987**、scalar 0.018、fix 0.014、aiv 0.088；大桶 dur1570.0µs、mac 0.826、mte1 0.275、mte2 **0.902**、scalar 0.050、fix 0.018、aiv 0.106。
  - qwen3 down 双桶：task98 小桶 dur783.1µs，但其 PMU 行 mac 0.145/mte2 0.198 与 FLOPs（201.7GFLOP/783µs=258TF≈68% 峰值）矛盾，属 profiler 计数异常；task99 大桶 dur792.8µs、mac 0.818、mte2 0.944。down 两 kernel 合计 1575.9µs。
  - 双桶 mask torch 算子开销：每次 down 的 tasks90-97 共约 14.3µs（其中 `_ranges` cat/sub/zero 基线约 7.0µs，bucket 专属 zeros/le/where/le/where 约 7.4µs/stage；gate_up 同，整体约 15µs/次 ≤0.3% case）。
  - gpt-oss-120b-prefill：gate_up dav3248µs、mac 0.523、mte2 **0.996**、scalar 0.013、fix 0.011、aiv 0.097；down dur1757µs、mac 0.497、mte2 **0.994**、scalar 0.015、fix 0.010、aiv 0.072；两者 MTE2 均已 99.4~99.6% 饱和（访存权重上限），无新缺口。
- 评估：qwen3 大桶 gate_up mte2 0.902 略有余量，但 `320×192` 下一档 N=208 超 L0C（4*320*208=266240>262144），tile_m=304 既不能解锁更大 tile_o（8*304*128>262144）又使 split-M sub_m=152 非 16 倍数，无可行更优 tile；bucket mask ~15µs 属微小量（qwen3-prefill 约 0.3% 时间，均值贡献约 +0.03 点），不值得改核。swigluoai_tail vs plain 未测（plain 需额外激活读写，已有融合尾处理不会更慢）。牌 1/牌 2 均无实质增量。
- 生产内核保持 **85.10% MBU / MFU 31.54% / Verify 11/11** 未动，未提交。

## 33. Phase 1 正式锁频验收尝试与阻塞记录（2026-12-21）
- 按 `ascend950-profiler-locked-v1` 尝试：`scripts/benchmark_ascend.py` 正式口径要求 `--clock-config` 且 `benchmarks/ascend/runner.py` 明文禁止无锁回退（`formal benchmark requires --clock-config; no unlocked fallback`）；同时 `ClockPolicy` 需要站点 `component_mhz/lock/restore` JSON。
- 本机阻塞两项：
  1. 站点时钟配置缺失：`/site` 目录不存在，`/site/ascend950-clocks.json` 不存在，全盘未找到可用时钟策略配置；无已验证锁频命令即不能做正式测量（docs/ascend950/development.md:101-106）。
  2. 预留 guard 不可用：`python scripts/npu_guard.py status` 报 `device 0: busy`，errors `expected only /dev/davinci0; found ['/dev/davinci7']`，无法获取 host reservation（全卡锁为 cooperative，且不得删锁/重置设备）。
- 因此**未刷新冻结的 `perf/perf.json`/`per_case.json`/`perf_records.jsonl`**（保持原正式基线 MFU 27.589% / MBU 77.429%）；开发口径当前候选 85.10% MBU / MFU 31.54% / 官方 Verify 11/11 不变。待提供 `/site/ascend950-clocks.json` 与可用 `/dev/davinci0` host guard/预留后执行命令：
  `python scripts/benchmark_ascend.py --owner <owner> --run-dir <new_dir> --clock-config /site/ascend950-clocks.json --op FusedMoEExpertsFwdOp`。
- 已登记编译器能力缺口 `CG-2026-0018`（`.agents/evolution/capability-gaps.md`）并起草 `0.1.15` 源码/构建环境申请（见 `编译器能力补齐申请_0.1.15_MIXCV.md`）。

## 34. Phase 2 源码闭环：tile-ai/tilelang v0.1.15 纯上游验证与源码构建成功（2026-12-21）
- **上游来源确认**：`https://github.com/tile-ai/tilelang` tag `v0.1.15` = commit `a35f8ddf45eba16c21211ec8822d56ce5363036f`；克隆至 `/workspace/lvpanhao/advanced_compiler_agent/tilelang-upstream-v0.1.15`（含 `3rdparty/tvm` 403MB、`3rdparty/cutlass` 150MB 子模块）。
- **纯上游核对**：上游 390 个 `.py` 文件与 venv 安装包 `tilelang 0.1.15` 逐文件 SHA256 完全一致（same 390 / diff 0 / only_up 0；安装包多出的 747 个文件为 bundled 3rdparty/tvm Python 与 cutlass 头文件等）；无内部 Python 补丁。上游源码确认 **0 命中** `T.Scope`/`T.rs`/`sync_block_set`/`sync_block_wait`（CG-2026-0018 仍成立），但 C++ 源码完整可见：
  - L0C zero-origin：`tilelang/ascend/op/gemm/gemm_mad.py:182-183`；GM→L1 零起始 destination：`src/ascend/op/oob_padding.cc:290`；
  - dual_copy N-split 32 倍数：`src/ascend/transform/rewrite_dual_copy.cc:177-178`；
  - M_MTE1 flag 上限：`src/tl_templates/ascend/gemm.h:13`；
  - Ascend 后端 `src/ascend/{codegen,op,transform,layout,runtime,target.cc}` + `tilelang/ascend/{language,op}` 齐全（transform 40 个 pass 含 assign_core/auto_schedule/insert_sync/rewrite_dual_copy 等）。
- **构建环境**：venv 安装 `cmake 4.5.1 / ninja 1.13.2 / cython 3.3.2 / scikit-build-core 1.2.1 / patchelf 0.19.3 / build / wheel`；命令：`USE_ASCEND=ON USE_CUDA=OFF USE_ROCM=OFF USE_METAL=OFF USE_LLVM=OFF CMAKE_BUILD_PARALLEL_LEVEL=48 python -m pip wheel . --no-deps --no-build-isolation -w tilelang-upstream-wheels -v`。
- **首次全量构建**：成功生成 `tilelang-0.1.15+cpu.gita35f8ddf-cp39-abi3-linux_x86_64.whl`（46,522,443 B，sha256 `4d786bf46556bd0e9b0fe68ca302eb12acf3e2e68942a94029e7742128554024`）；安装到独立 target `tilelang-built-install`（PYTHONPATH 前置）后运行官方 `verify_official.py`：**passed 11 / failed 0**（run `verify-upstream-built-1797842062`）。
- **增量闭环**：在 `src/ascend/target.cc` 加一行注释后重跑 `pip wheel`，仅 **8s** 完成新 wheel（46,522,493 B，sha256 `80ca5ac3884d1b24b5428eda4eaffce8692a2aa9b53caf83dcddd02dac350658`）；重新安装并跑官方 Verify：**passed 11 / failed 0**（run `verify-upstream-incr-1797842416`）。测试注释已还原，源码树保持上游 tag 干净。
- 结论：不需要向他人申请 0.1.15 源码；Phase 2 编译器改动所需的「改一行 C++ → 增量重建 wheel（8s）→ 官方 Verify 11/11」闭环已打通，可在此基础上直接实现 MIX 独立 Cube/Vector scope + 持久 AIV 循环原语。

## 35. Phase 2 编译器能力：局部手动双 Scope（Scoped Mix，方案 2，已完成，2026-12-21）
- **改动（`tilelang-upstream-v0.1.15`，本地未提交）**：
  - 新增 `src/ascend/transform/scoped_mix.cc`：`ScopedMixExtractCube()` 在自动调度前识别 `tilelang_root` 下显式并列的 `SBlock("CUBE")` / `SBlock("VECTOR")`；把 CUBE 的 body 与 alloc_buffers 提升为纯 Cube `tilelang_root`（与普通自动调度内核同形），把 VECTOR 块标记 `tl.scoped_mix_stashed_vector` 后暂存到 `tilelang_root` 之外，使 AutoSchedule 链不访问它。`ScopedMixStitch()` 在 `RestoreWhileLoops` 之后把 VECTOR 块摘回 `tilelang_root` 内，与 LowerScheduledTIR 生成的 CUBE 块并列，codegen 自动发 `__mix__(1, 2)` 与 `if ASC_IS_AIC / if ASC_IS_AIV`。
  - 新增跨核同步硬屏障：`SpecialRegister::kCrossCoreBarrier = 1 << 12`，所有调度节点默认读取该位，`SpecialRegisterWriteAnalyzer` 对 `ascend_cross_core_set_flag/wait_flag` 写入该位；AutoSchedule 特殊寄存器排序因此把显式跨核 set/wait 当硬屏障，不跨超级步边界重排。
  - `tilelang/ascend/pipeline.py` 在 auto_schedule 分支前后接入 Extract/Stitch；`tilelang/ascend/transform/__init__.py` 暴露两个 Pass；重新构建 wheel 并安装到 `tilelang-built-install`（增量构建 8s，含全部改动的 wheel 构建约 8s）。
- **验证（`/workspace/moe_opt/scoped_mix_verify.py`，改造版 Probe A/B）**：
  - Probe A：`T.Cube()` 内 `T.Pipelined` + `T.gemm`（不手写核内 MTE2/MTE1/M 旗标），`T.Vector()` 手写显式旗标；编译出 `__mix__(1, 2)`；NPU 实测 `ring_equal=True max_abs=9.15527e-05 rel=8.34645e-07`，`avg_us=9.0`。
  - Probe B：Cube 侧每个超级步 `mode0 + mode2` 乒乓 + 真实 `T.Pipelined` GEMM，Vector 独立手动持久循环；NPU 实测 `max_abs=0.000396729 rel=9.51268e-07`（无死锁）。
  - 官方 Verify（`verify_official.py`，独立 run `verify-scoped-mix-2-1797845911`）：**passed 11 / failed 0**，既有 11 例路径无回归。

## 36. Phase 2 Step 3 原型：ds-v3-prefill down+post 持久 MIX Megakernel（2026-12-21）
- **脚本**：`/workspace/moe_opt/megakernel_proto.py`（原型，未改生产内核/未提交）。单次 launch 的 `__mix__(1, 2)` 持久核：
  - Cube（自动调度）：`G=8` 专家/超级步（256 整除），tile `160×256×256, stages=2`；`tile_n=256` 使 `n_tiles=7168/256=28` 等于 AIC 核数，每专家 tile 数始终是 28 的倍数 → 每个超级步跨 28 核完美整除、0 尾波；每步写 L2 驻留双槽 `Ring[2,1280,7168]` FP16（36.7MB），步末 `mode0` 全 AIC 屏障 + `mode2` ready 信号。
  - Vector（手动显式旗标）：等待 ready 后 56 AIV 按步从 L2 读 Ring 行，64-lane SIMD 乘权重，`T.set_atomic("add","float16")` 整行原子加到 `Out`（59MB，与 Ring 合计 ~96MB 留在 128MiB L2 内）；每步 `mode0` 全 AIV 屏障后释放槽位，核末恢复原子模式并关闭。
- **正确性（合成同形状数据，与生产 `down + post_permute` 同一 A/B/路由元数据对比）**：`max_abs=0.000244141 rel=0.00090171 close_frac=1.000000 nse=3.08e-07`（官方容差：逐元素 atol/rtol 1e-2、NSE ≤ 1e-4，远优）。
- **性能（官方 `ProfilerTimer`，1 GiB flush，2 样本，busy_union）**：
  - 生产基线：`down=5534.5µs`、`post=421.7µs`、`down+post=5962.4µs`；
  - 原型 `mega`（含输出清零 kernel 23.8µs，kernel-only ~5665µs）：**`5700.8µs`**，相对同机基线 **−261.5µs（−4.4%）**；torch event 口径 `down+post=6140.2µs`、`mega=5721.5µs` 同向。
- **关键结论/否决项**：
  - 旧设想的 FP32 `SetAtomicAdd` 写 `OutF32`（117MB）反而更慢（event mega ~6514µs）：117MB fp32 输出面 + 36.7MB ring 超 128MiB L2，且写流量翻倍；改用 **FP16 原子累加** 后 Out 59MB 可驻留 L2、砍掉 fp32 cast 与一半写流量，才拿到正收益。
  - Cube-only 诊断（Vector 只做握手不发原子写）kernel ~`4930.6µs`（event），已逼近 down 权重读的 HBM roofline（256×7168×2048×2B = 7.516GB ÷ 1.6TB/s ≈ 4697µs，约 95% 峰值）；剩余约 735µs 是原子/输出面的 L2/HBM 争用，属该架构下限，故旧目标 `<5400µs` 在本方案下未达到。
  - `G=4`（ring 减半）实测 event kernel=5711µs，略慢于 G=8（5665µs），保留 G=8。
  - 生产内核仍为 85.10% MBU / Verify 11/11 状态；编译器改动与原型脚本尚未提交，待验收后再决定是否集成进 `FusedMoEExpertsFwdOp` down stage。

## 37. Step 3 v2：零原子 Token 分区 L2 热累加原型（2026-12-21）
- **脚本**：`/workspace/moe_opt/megakernel_v2.py`（未改生产内核）。Vector 去掉 `SetAtomicAdd`：56 个 AIV 按连续 token 分区（每核 74 token，无写冲突），核启动时把自有 token 的 `topk_ids/topk_weights/inverse` 分块 DMA 进 UB；每个超级步扫描 ids 跳过未命中 token，仅对命中 token 做普通 `MTE2` 读 `Out[t]`（L2 热）+ 读 `Ring[r]` → UB 内 FP32 累加 → 普通 `MTE3` 写回 `Out[t]`。直接接收 `TopkIds/TopkW/Inv`，不再需要 `RowTok/RowW` 预处理，`out_dtype` 可参数化（bf16 尚未实测）。
- **调试发现**：首版精度错误（`nse=1.72`）根因是 `Out` 读回用 MTE2、写回用 MTE3，`MTE3_V` 只阻塞 V 管道，不能保证 MTE3 写完成后才发起 MTE2 读/覆盖 UB；改为 `MTE3_S` 标量等待（写后 set、下个命中 token 读前 wait，首尾配平）后正确。
- **正确性（同形状合成数据，对比生产 down+post_permute）**：`max_abs=0.00012207 rel=0.000450855 close_frac=1.000000 nse=2.12e-07`（官方容差通过）。
- **性能（ProfilerTimer，1 GiB flush，2 样本，busy_union）**：
  - 同机基线：`down=5521.9µs`、`post=420.5µs`、`down+post=5946.7µs`；
  - v2 零原子 mega：**`5694.6µs`**，相对基线 **−252.1µs（−4.2%）**；
  - 对比 v1 fp16 原子 mega `5700.8µs`（−261.5µs）：**基本持平（差 6µs，噪声内）**；torch event kernel-only v1=5665.1µs vs v2=5678.9µs，同样持平。
- **结论（重要修正）**：删除 `SetAtomicAdd` **没有**拿回 `Cube-only 4930µs → 5700µs` 之间的 ~735–756µs 差距，说明该开销并非原子单元冲刷 L2/HBM 造成。v2 按命中 token-superstep 反复 `Out` 读改写（总计约 29.4k 次 ×28KB ≈ 823MB L2/内存流量）比 v1 fp16 原子每次路由 470MB 写还多；Cube 侧权重读已贴 HBM roofline（7.5GB÷1.6TB/s≈4697µs，Cube-only 4930µs 约 95% 峰值），剩余差值是共享内存子系统带宽争用，不是原子指令专属。旧预期「零原子直接进 ~5050–5150µs」未复现。
- **后续若要继续压缩**：需减少输出面与 ring 的总访存（例如减少 `Out` 反复读改写次数、降低每路由输出写流量，或调整超级步/缓存提示），仅换原子方式无法突破；qwen3/gpt-oss 的推广与小 step 测试尚未开始，不能据此外推其收益。

## 38. 动作 1：v2 零原子 down+post 推广到全 prefill case（2026-12-21）
- **脚本**：`/workspace/moe_opt/megakernel_v2.py` 增加全 prefill case 表（`PREFILL_CASES`）、bf16/out_dtype、可选 `b_down` bias、部分超级步（`experts % G != 0`）支持、split-M L0A 双缓冲（qwen3 tile_m=320）。
- **配置**：
  - ds-v3-prefill bf16：`G=8, 160×256×256 st2`（与 f16 相同）；
  - qwen3-prefill f16/bf16：`G=14, 320×192×128 st4`（生产同款 tile，split-M；初始 `G=7,320×128×256 st2` 变慢后废弃）；
  - gpt-oss-120b/20b：`G=28, 160×320×192 st2`，`b_down` 在原路由 FP32 累加前叠加（Vector 按路由读取 Bias[eid] 行）。
- **精度（合成数据，对比生产 down+post_permute；全部 `close_frac=1.0`）与 ProfilerTimer（1 GiB flush, busy_union, 2 样本）**：

| case | nse | 生产 down+post | v2 mega | delta |
|---|---:|---:|---:|---:|
| ds-v3-prefill bf16 | 1.39e-05 | 5952.7 µs | 5700.3 µs | **−252.4 µs** |
| qwen3-prefill f16 | 1.81e-07 | 1799.7 µs | 1842.3 µs | +42.6 µs（回退） |
| qwen3-prefill bf16 | 9.63e-06 | 1801.6 µs | 1833.7 µs | +32.1 µs（回退） |
| gpt-oss-120b prefill bf16 | 1.33e-05 | 1776.7 µs | 1738.3 µs | **−38.4 µs** |
| gpt-oss-20b prefill bf16 | 1.17e-05 | 448.2 µs | 427.4 µs | **−20.8 µs** |

  - 参考：ds-v3-prefill f16 之前测过 5946.7→5694.6 µs（−252.1 µs）。
  - 结论：ds-v3 两 dtype 稳定 −252µs；gpt-oss 两 case 小幅正收益；**qwen3 两个 dtype 在 ProfilerTimer 同口径下反向回退 +32~43µs**（event 口径看似略快，但 busy_union 更可靠），说明 qwen3 down 偏算力受限、融合的 Vector 读写开销未像预期被隐藏；推广收益远小于旧预估，绝不能据此宣称 87.8%~89%。

## 39. 动作 2：ds-v3-prefill pre+gate_up ScopedMix Megakernel 原型（2026-12-21）
- **脚本**：`/workspace/moe_opt/megakernel_pre_gateup.py`（未改生产内核）。单次 launch `__mix__(1,2)`：
  - Vector（手动）：按 token 分区扫描 `TopkIds/Inv`，只把当前超级步命中的 hidden 行经 UB 收集到双缓冲 L2 `RingA[2,1344,7168]` FP16（替代 HBM xi 面 470MB 写+读）；同时从上一超级步的 `RingG[2,1344,4096]` 读 raw gate/up，64-lane SIMD 做精确 `silu_and_mul`，写回 `Activated[32768,2048]`；无原子、无输出 RMW。
  - Cube（自动调度）：纯 Cube plain gate/up GEMM（`G=7, 192×256×256 st2`）从 L2 RingA 读 A、权重 NOTALLOC_KEEP，输出 raw gate/up 到 RingG；`mode0` AIC 屏障后用 `mode2` flags 0..9 做 AIV↔AIC 双向双缓冲握手（RingA ready/free、RingG ready/free），首尾配平无死锁。
- **正确性（同形状合成数据，对比生产 `pre + gate_up`；meta ends/inv 完全一致）**：`max_abs=0.000488281 rel=0.00052521 close_frac=1.000000 nse=1.36e-07`。
- **性能（ProfilerTimer，1 GiB flush，2 样本，busy_union）**：生产 `pre=419.0µs`、`gate_up=10406.6µs`、`pre+gate_up=10859.9µs`；原型 **`10586.6µs`**，**delta = −273.4µs（−2.5%）**（event 口径 11000.4→10569.6µs，−430.8µs）。
- **偏差与风险**：
  - 未达旧预估 −400~500µs：原型把 gate/up 原始面（numel×4096 fp16 = 268MB）经 L2 RingG 中转并由 Vector 做 silu，而非 Cube epilogue 直接融合，多出 RingG 写读；若后续把激活直接融进 Cube epilogue（`_m_grouped_program_silu_tail` 路线）可能再省，但需适配 ScopedMix 中 Cube 自动调度产生 Vector epilogue 的问题。
  - 编译该原型时 AutoSchedule 出现一次 `Z3 scheduling failed: solver returned unsat, falling back to topological sort` 告警（代码生成正确且精度/性能均通过，但 Cube 调度可能非最优，需后续排查屏障位/跨核同步对 Z3 约束的影响）。
  - 尚未在 bf16 ds-v3、qwen3、gpt-oss 上做 pre+gate_up，也未改生产内核/重跑官方 Verify 11/11；上述收益不能直接折算为 11 例 MBU 均值。

## 40. pre+gate_up 统一握手与全 prefill 推广（2026-12-21）
- **握手合并**：把 RingA/RingG 的 4 组独立 mode2 握手（8 个 flag + 2 个 mode0 = 10 flag）合并为「每槽一对 ready/free」：Vector 收集完 step s 的 RingA 并做完 silu(s-2) 后一次全 AIV 屏障 + 发 mode2 ready(0/1)；Cube 等 ready、算完写 RingG 后一次全 AIC 屏障 + 发 mode2 ready(2/3)；不再需要独立 free 预置与末尾 drain。编译时原有的 `Z3 scheduling failed … falling back to topological sort` 告警消失。
- **ds-v3-prefill f16 复测**：统一握手版正确性不变（`nse=1.36e-07`），ProfilerTimer 约 `−262µs`（与旧 10-flag 版 `−273.4µs` 基本持平）；说明 Z3 退化不是那 200~300µs 偏差的主因，主要在 raw gate/up 经 RingG 中转与 Vector 激活的额外访存。
- **推广结果（同形状合成数据对比生产 pre+gate_up；精度全部通过）**：

| case | nse | 生产 pre+gate_up | 原型 mega | delta (ProfilerTimer) |
|---|---:|---:|---:|---:|
| qwen3-prefill f16 | 1.37e-07 | 3147.3 µs | 3190.6 µs | +43.4 µs（回退） |
| qwen3-prefill bf16 | 7.09e-06 | 3148.8 µs | 3184.9 µs | +36.1 µs（回退） |
| gpt-oss-120b prefill bf16 | 8.79e-06 | 3235.9 µs | 3423.2 µs | +187.3 µs（回退） |
| gpt-oss-20b prefill bf16 | 7.74e-06 | 815.0 µs | 874.2 µs | +59.2 µs（回退） |

  - gpt-oss 两个 case 用 interleaved `(gate, up)` raw 列 + `vcvt part=0/1` 解交织 + gate bias 做了 swigluoai；精度通过（`close_frac=1.0`），但 ProfilerTimer（busy_union）下均回退，event 口径的“正收益”不成立。
  - 结论修正：用户预期「qwen3/gpt-oss pre+gate_up 是真正的天菜、可把均值推到 87.8%~89%」**不被实测支持**；在 ProfilerTimer 同口径下只有 ds-v3-prefill 的 down+post 与 pre+gate_up 明确正收益（各约 −252µs / −273µs），其余推广 case 多数回退或噪声。
  - 未执行第 3 步生产接入：当前净正收益集中在 ds-v3，且接入生产需要修改算子调度/工作区/部署带 `scoped_mix.cc` 的编译器构建，而 qwen3/gpt-oss 新结果不达预期；贸然接入风险和收益不匹配，保持生产 85.10% / Verify 11/11 原状。

## 41. 生产接入：down+post MegaPass + ds-v3 全融合 pre+gate_up（2026-12-21）
- **新增生产内核模块**（TileOPs-ascend950/src/tileops/kernels/ascend/moe/）：
  - `down_post_mega.py`：零原子 token 分区 down+post 持久 MIX Megakernel；支持 Ends-only 元数据（kernel 内从 Ends 推导 starts/sizes）、可选 b_down bias、f16/bf16；仅对实测净正收益的精确形状启用（ds-v3-prefill f16/bf16、gpt-oss-120b/20b prefill bf16），其余形状回落到原 staged 路径；检测不到补丁版 TileLang（`ScopedMixExtractCube`）时 `plan_down_post_mega` 返回 None 安全回退。
  - `pre_gate_up_mega.py`：ds-v3-prefill f16/bf16 的 pre+gate_up ScopedMix Megakernel（统一双缓冲握手，Vector gather→RingA + RingG silu_and_mul，Cube plain gate/up 自动调度，Ends-only）；元数据路径新增 `inv_only` 内核，只跑 hist/prefix/inv_only（不写 xi HBM），避免调用完整 pre_permute；未命中形状回退。
  - `FusedMoEExpertsFwdOp`：对 ds-v3 全融合路径用 metadata-only 路由 + pre_gate_up mega + down_post mega 直接写 output；对 gpt-oss 保留原 pre_permute + gate_up（通过 Fused 的 `delegate_for("gate_up")` 持有以满足 call ledger），再走 down_post mega；qwen3 不接入（实测回退），走原 staged 路径。
- **官方 Verify 11/11 通过**（run `/workspace/moe_opt/runs/verify-mega-full-1797848430`，11 个 case 全部 verified）。
- **全量 bench_mbu（5 样本，1 GiB flush，dev 口径；run `/workspace/moe_opt/runs/bench-mega-full-*`，结果 `/workspace/moe_opt/bench_mega_full.json`）**：
  - 平均 MFU **31.54%→31.951%**，平均 MBU **85.10%→85.866%（+0.766 点）**，avg latency 7913.2µs。
  - 逐 case MBU（旧→新）：qwen3-decode 96.16/96.26→96.21/96.15；qwen3-prefill 61.79/61.76→61.75/61.72；ds-v3-decode 99.32/99.31→99.35/99.37；**ds-v3-prefill f16 84.08→87.01（+2.93，16281.1µs）**；**ds-v3-prefill bf16 84.14→87.15（+3.01，16256.0µs）**；gpt-oss-120b-decode 96.86→96.78；**gpt-oss-120b-prefill 78.24→79.45（+1.21，5050.1µs）**；**gpt-oss-20b-prefill 78.12→79.59（+1.47，1260.2µs）**。
  - 结论：真机全量收益约 +0.77 点，远低于旧预估 87.5~89%；与逐 stage 预估之外的其他 case 噪声/回退一致；qwen3 两 case 保持原状。
- **部署约束（未解决）**：生产接入依赖带 `scoped_mix.cc` + `kCrossCoreBarrier` 的补丁版 TileLang；当前开发验证用 `PYTHONPATH=/workspace/lvpanhao/advanced_compiler_agent/tilelang-built-install`。若运行环境使用未打补丁 TileLang，会自动回退到原 staged 路径（85.10% MBU 行为不变）。已同步 `03-算子交付/FusedMoEExpertsFwdOp/kernel/` 下 `down_post_mega.py`、`pre_gate_up_mega.py`、`ops/moe/routed_expert/fused_routed_expert.py` 快照；工作树未提交。

## 42. 85.866% 快照提交 + qwen3 双桶 / gpt-oss pre+gate_up 复核（均判负，2026-12-21）
- **快照提交**：tilelang 补丁提交 `6375d2b`（detached `v0.1.15`）；生产仓库提交 `1c0f637`（`feat/op-lvpanhao-1218`，仅含 MegaPass/交付快照 8 文件；其他 SSDRecurrent 已暂存文件已恢复原暂存状态）。
- **qwen3-prefill 双桶过滤式融合原型**（`/workspace/moe_opt/test_qwen3_doublebucket.py` / `test_qwen3_pre_gateup_doublebucket.py`；同一 layout 上小桶 `256×256×256 st2` + 大桶 `320×192×128 st4`，过滤 Sizes + TopkIds 哨兵 -1 + RowMask，两次顺序 launch；精度全部 `close=1.0`、nse 1.4e-7~2.0e-7）：
  - down+post G=20：ProfilerTimer 生产 down+post `1796.4µs` vs 双桶 mega `1902.8µs`（**+106.4µs**）；
  - down+post G=16：生产 `1795.6µs` vs 双桶 mega `1941.5µs`（**+145.9µs**）；
  - pre+gate_up G=14：生产 `3141.9µs` vs 双桶 mega `3340.6µs`（**+198.6µs**）。
  - 原因：桶归属按运行时 `rows≤256` 过滤、在超步内随机分布，每个超步的 active tile 数不再整除 28 核产生严重尾波（plus 两次 launch），且 pre+gate_up 双桶 RingA 60.8MB + RingG 45.6MB + hidden 33MB 超出 128MiB L2；单桶融合仍是 qwen3 最好结果（down+post +42.6µs / pre+gate_up +43.4µs，仍不及生产双桶 staged）。
- **gpt-oss pre+gate_up 参数复核**：生产 `_tiles` 为 `(160,384,192,2,28)`，旧原型误用 `160×192×320 st2`；按生产同款 `160×384×192 st2, G=14, ring_rows=2240` 复测：
  - gpt-oss-120b bf16：ProfilerTimer 生产 pre+gate_up `3227.0µs` vs 原型 `3361.2µs`（**+134.2µs**，比旧 +187.3µs 改善但仍负）；nse `8.79e-6`；
  - gpt-oss-20b bf16：生产 `819.0µs` vs 原型 `866.3µs`（**+47.3µs**，旧 +59.2µs）；nse `7.74e-6`。
  - 原因：即便 tile 对齐，raw gate/up 经 RingG（120b 约 189MB write + 189MB read）中转再由 Vector 做 swigluoai+bias，额外 L2/HBM 流量大于 Cube 直接融合 swigluoai_tail 的收益；G=28 会令 RingA+RingG 超 L2。
- **结论**：本轮未产生新的净正收益。qwen3 双桶融合与 gpt-oss pre_gate_up 均不接入生产；生产代码保持提交 `1c0f637` 的 `85.866% MBU / MFU 31.951% / 官方 Verify 11/11`。锁频正式验收仍未跑（缺 `/site/ascend950-clocks.json` 与可用 host guard/预留）。

## 43. 85.87% 版本 PMU 补采 + 缓存提示新发现 + tile/split-M 复核（2026-12-21）
- **PMU 采集命令**：`python3 /workspace/moe_opt/pmu_current.py --case-regex 'ds-v3-prefill-float16|qwen3-235b-prefill-float16|gpt-oss-120b-prefill-bfloat16' --metrics PipeUtilization,Memory,L2Cache --out-dir /workspace/moe_opt/pmu-current-1797852414`（该 CANN L2 `Hit Rate` 仍恒为 N/A，只有 Victim Rate）。
- **PMU 主要数字**：
  - ds-v3-prefill f16：`pre_gate_up mega 10727.4µs`（aic_mac .524 / mte1 .221 / **mte2 .995** / scalar .014，aiv_vec .027 / mte2 .096 / mte3 .029，L2 victim **0.71%**，aic_read 69.9GB/s）；`down_post mega 5700.5µs`（mac .495 / mte1 .208 / **mte2 .999** / scalar .022，aiv_vec .038 / mte2 .166 / mte3 .032，L2 victim **1.32%**，aic_read66.2/write2.76GB/s）；zero kernel L2 victim 24.4%。
  - qwen3-prefill f16：scatter(pre) 232.7µs（aiv_mte2 .539 / mte3 .784）；gate_up 小桶 1383.9µs（mac .819 / mte2 .988 / mte1 .244 / scalar .017 / aiv_vec .085 / aiv_mte3 .013），大桶 1571.3µs（mac .825 / **mte2 .899** / mte1 .275 / scalar .050 / aiv_vec .106 / aiv_mte3 .043）；down 小桶 745.8µs（mac .760 / mte2 .990 / mte1 .221 / fixpipe .046），大桶 792.4µs（mac .817 / mte2 .941 / mte1 .272 / scalar .049 / fixpipe .061）；post 208.5µs + 50.0µs InplaceCopy；L2 victim：gate_up .036/.037、down .055/.048、post .0012。
  - gpt-oss-120b-prefill bf16：scatter(pre) 93.6µs；gate_up 3216.2µs（mac .528 / **mte2 .996** / mte1 .181 / scalar .013 / aiv_vec .098 / aiv_mte3 .031，L2 victim 1.71%，aic_read59.0GB/s）；down_post mega 1808.1µs（mac .489 / **mte2 .986** / mte1 .177 / scalar .019 / aiv_vec .031 / aiv_mte2 .140，L2 victim 2.53%，aic_read56.1GB/s）；zero kernel victim 30.3%。
- **动作 2：down_post_mega 缓存提示 A/B（`/workspace/moe_opt/test_ds_l2hints.py`、`test_hints_all.py`）**：
  - A 读提示：`a_l2_ctrl="NOTALLOC_KEEP"` **严重变慢**（ds-f16 5688→7775~7860µs，+1.8~1.9ms），证明 A 必须留 L2 复用；`NORMAL_PREF` 中性（5690µs）。
  - 有效提示：Vector `Ring` 读 / `Out` 读用 `NOTALLOC_KEEP`，`Out` 写回用 `NORMAL_RED` 或 `NORMAL_FV`（`WBH_FV` 次之）。最优组合 `ring/out_load=NOTALLOC_KEEP + out_store=NORMAL_FV`（ds-f16 `5475.4µs`，默认 `5688.3µs`，**再省 212.9µs**；相对生产 down+post `5956.0µs` 为 **−480.6µs**）；ds-bf16 `5695.4→5513.7µs`（再省 181.7µs，基线 −441.5）；gpt-120b `1750.4→1734.2µs`（再省 16.2µs，基线 −54.0）；gpt-20b `432.1→417.4µs`（再省 14.7µs，基线 −32.1）；精度 nse 不变。
  - 结论：L2 victim 低并不代表缓存策略无收益；Out 写回策略与 Ring/Out 读提示是真实净正收益（本轮先报原型数据，未改生产）。
  - **Z3 unsat 复核**：生产 `pre_gate_up_mega.py` 按 ds-v3 key 重新编译无 `Z3 scheduling failed` 告警，统一握手修复有效。
- **动作 3：qwen3 / gpt-oss tile 复核**：
  - `_m_grouped_program_silu_tail` 的 **split-M 四零起始 L0C 累加器已存在且已启用**（`gemm/grouped.py` L902-925、L1009-1075：`acc_g0/u0/g1/u1`，sub_m=160，L0A 双缓冲）；qwen3 双桶配置在 `moe/grouped_gemm.py` L739-833：小桶 `256×256×256 st2` silu_tail，大桶沿用 `320×192×128 st4`，即 `tile_k=128/st4` 与 4 累加器已是当前生产路径，无需新增；qwen3 PMU 即反映这两项。
  - gpt-oss-120b gate_up A/B（`test_gpt_tilek.py`）：现款 `160×384×192 st2` ProfilerTimer **3133.5µs**（PMU 3244.7µs：mac .523 / mte2 .996 / mte1 .179 / aiv_vec .097）；`160×192×320 st2` **3356.2µs**（PMU 3447.7µs：mac .462 / mte2 .997 / mte1 .223 / scalar .021，编译还触发 3 次 Z3 unsat fallback），慢 **+222.7µs**，不采用。
- **动作 4：可行性评估（仅源码分析，未改生产）**：
  - **废掉 RingG**：生产 `_m_grouped_program_silu_tail` / `_m_grouped_program_swigluoai_tail` 依赖正常 auto-scheduled 混合核里的 `T.dual_copy(L0C→UB)` + `SimdVF` 原生尾段；ScopedMix 当前只抽取显式 `T.Cube()` 并将 `T.Vector()` 作为单一手动块拼接，无法直接容纳按 tile 耦合的 AIV epilogue。最小可行路线：改 `scoped_mix.cc` + pipeline 支持“外层手动 pre-gather Vector 块 + 内层自动调度 Cube/Coupled epilogue”的混合核（或在正常 T.Kernel 内把 pre gather 作为跨核 producer task，靠 `kCrossCoreBarrier` 约束），并保留 RingA double buffer 握手；预计编译器改造 3–5 天、原型调试与精度/Verify 2–3 天，风险高（需处理双 AIV body 同步与 buffer versions）。若不改编译器，也可用现有 auto-scheduler 写单 T.Kernel 版本做 PoC，但 Gather 的散列 GM 写与 GEMM 的数据依赖证明、Z3 规模是主要不确定性。
  - **qwen3 按桶排序超步**：在 metadata 阶段按运行时 `rows<=256` 生成 `ExpertOrder[E]`（小桶专家在前、大桶在后，桶内保持稳定序）、有序 `Starts/Sizes/Ends` 与 `Inv`（路由→有序 packed row）；Cube 侧用 `ExpertOrder[group]` 取权重、按有序布局读 A；小桶超步 G=14（gate_up silu_tail n_tiles12 →14*12=168=6×28；down n_tiles16 →14*16=224=8×28），大桶 G=14（gate_up 16→224=8×28；down 22→308=11×28），全满步无随机尾波，每桶最多一个尾部步。需新增元数据重排核（1 天）、ScopedMix mega 支持 ExpertOrder/有序 Ends（各 1 天）、两桶分阶段或两次 launch 的原型与 Verify（2–3 天），总计约 4–6 天，仅对 qwen3 全融合路径启用并保留 staged 回退。

## 44. 低成本收益批次落地：L2 提示 + seen 去清零 + post 直写（2026-12-21）
- **down_post_mega L2 提示（`down_post_mega.py`）**：
  - A 读 `NOTALLOC_KEEP` 实测 +1.8~1.9ms 严重回退（A 复用必须留 L2），`NORMAL_PREF` 中性；最终采用：Cube 写 Ring `WBH_FV`、Vector 读 Ring/Out `NOTALLOC_KEEP`、写 Out `NORMAL_FV`。
  - Cube 写 Ring store 提示 A/B（ds-f16）：默认 mega 5688.3µs；`hints_base` 5474.3µs；`ring_store=NORMAL_FV` 5471.7；`NORMAL_RED` 5484.1；`NOTALLOC_CI` 5891.3（差）；`WBH_FV` **5403.5µs**（最优；相对生产 down+post 5946.6 为 −543.1µs）；`NORMAL_PERS` 5786.6。
  - 接入后 PMU：ds mega 5700.5→**5459.1µs**（−241.4），gpt-oss-120b mega 1808.1→**1780.0µs**（−28.1）；`aic_main_mem_write_bw` 基本不变（ds 2.76→2.88、gpt 1.78→1.80 GB/s/核）——说明 440MB/90MB 并非异常换出，而恰好是 RingD 全超步总写量（ds `numel*hidden*2=469.8MB`、gpt `94.4MB`），`WBH_FV` 的收益来自写回 L2 策略/延迟而非减少写流量。
- **pre_gate_up_mega L2 提示（`pre_gate_up_mega.py`）**：ds-f16 扫描结果（Prod 基线10857.2µs）：default 10575.7；`ring_a_store=WBH_FV` 10257.5；`+ring_g_store=WBH_FV` 10192.1；`+ring_g_load=NOTALLOC_KEEP` **10133.9µs（−723.3 vs 基线，较 default 再省 441.8µs）**；`+activated_store` 反而回退。生产已接入 `RingA store WBH_FV + RingG store WBH_FV + RingG load NOTALLOC_KEEP`。
- **qwen3 down_post_mega 翻正**：staged down+post 1796.0µs，旧默认提示 mega 1859.8µs（+63.7）；新提示组合 **1678.9µs（−117.1µs）**，`all_best`（含 ring_store WBH_FV）1679.3µs 持平。已把 qwen3 f16/bf16 配置 `(G=14,320×192×128 st4, ring_rows=4480)` 与 split-M 支持加入生产 down_post_mega。
- **staged gate_up 输出 store 提示**：`_m_grouped_program_silu_tail`/`_m_grouped_program_swigluoai_tail` 的最终 D 写 `dual_copy` 加 `l2_cache_ctrl="WBH_FV"`：stage_prof qwen3-prefill total 4760.4→4732.9µs（mlp 4429.5→4408.8），gpt-oss-120b total 5023.4→4960.1µs（mlp 4897.3→4843.8）；已保留。
- **seen 位图去 Out 清零核**：`down_post_mega.py` Vector 每 AIV 为自有 token 维护 `seen[chunk]`；首轮命中初始化 `acc=0` 并跳过 Out 读，直接写整行；后续命中才读回累加；移除 Python 侧 `output.zero_()`。消除 ds 19.8µs / gpt-oss 9.5µs 清零核及 24.4%~30.3% L2 victim 污染，且跳过首轮 Out 读；精度/Verify 通过。
- **qwen3 post 50µs InplaceCopy 根因与修复**：`post_permute.py` `out.copy_(result)`（L361/L377）把 kernel 结果再拷到 caller out，触发 49.982µs `aclnnInplaceCopy`。改为 shape/dtype/contiguous 且与输入无重叠时直接把 kernel 写入 `out`，否则回退旧拷贝；qwen3-decode 随之省约 30µs。
- **全量 bench_mbu（5 样本，1 GiB flush，dev 口径；run `/workspace/moe_opt/runs/bench-wins-full-1797853747`，结果 `/workspace/moe_opt/bench_mega_wins.json`）**：
  - 平均 **MFU 31.951%→33.335%**，平均 **MBU 85.866%→88.081%（+2.215 点）**，平均延迟 7913.2→**7664.5µs**。
  - 逐 case（旧→新 MBU）：qwen3-decode 96.21/96.15→**97.18/97.09**；qwen3-prefill 61.75/61.72→**64.72/64.73**（4731.0/4730.7µs，+2.97/+3.01）；ds-v3-decode 99.35/99.37→**99.54/99.59**；ds-v3-prefill 87.01/87.15→**93.08/92.53**（15220.1/15310.5µs，+6.07/+5.38）；gpt-oss-120b-decode 96.78→**96.95**；gpt-oss-120b-prefill 79.45→**81.06**（4950.0µs）；gpt-oss-20b-prefill 79.59→**82.43**（1216.9µs）。
- **官方 Verify 11/11 通过**（run `/workspace/moe_opt/runs/verify-wins-full-1797853817`，11/11 verified，exit 0）。已同步 `03-算子交付/FusedMoEExpertsFwdOp/kernel/` 下 `gemm/grouped.py`、`moe/post_permute.py`、`moe/down_post_mega.py`、`moe/pre_gate_up_mega.py` 快照与 SOURCE.md SHA256；本轮改动未提交 git。

## 45. 88.081% 后追加轮：qwen3 pre_gate_up 全融合 + 剩余 L2 枚举扫描（2026-12-21）
- **L2 `l2_cache_ctrl` 完整枚举（`tilelang/ascend/language/copy_op.py`）**：
  - Load（GM→L1 / GM→UB）：`NORMAL_FV/LV/PERS/PREF`(0–3)、`NOTALLOC_KEEP/CLEAN/DROP`(4–6)、`IDS_FV/LV/PERS/PREF`(8–11)、`EXCLUSIV_FV/LV/PERS/PREF`(12–15)；
  - Store（UB→GM / L0C→GM）：`NORMAL_FV/LV/PERS/RED`(0–3)、`NOTALLOC_CI/PW/PI/RED`(4–7)、`WBH_FV/LV/PERS/RED`(8–11)、`WTS_FV/LV/PERS/RED`(12–15)。名称大小写不敏感、支持后缀匹配；`T.copy`/`T.dual_copy` 均可传。
- **pre_gate_up_mega 带 WBH_FV+NOTALLOC_KEEP 复测（原型 ProfilerTimer A/B）**：
  - qwen3-prefill f16 单桶 `320×192×128 st4`：`G=7` + 提示组合相对 staged pre+gate_up 翻正（约 −200µs；G=14 因 RingA+RingG+hidden 工作集超 L2 收益明显更小）；`Activated store WBH_*`/`hidden load` 无额外增益，`RingA load NOTALLOC_KEEP` 反而回退。生产已接入 qwen3 f16/bf16 配置（`G=7, 320×192×128 st4, ring_rows=2304`）、split-M 与 base hints，并启用 metadata-only + pre_gate_up_mega + down_post_mega 全融合；全量实测 qwen3-prefill 4731.0/4730.7→**4617.2/4613.1µs**，MBU 64.72/64.73→**66.32/66.38**。
  - gpt-oss-120b/20b `160×384×192 st2`：加提示后仍为负/中性——120b 最优 G14+hints 仍约 +21µs（G28 +145µs）、20b G28+hints 约 +3µs；原 raw RingG 额外流量大于融合尾段收益，**不接入**。
  - ds-v3 追加 `hidden_load=NORMAL_PERS + RingA load=NOTALLOC_KEEP` 在原提示上原型 A/B 显示可再省，但生产全量 ds-prefill 15220/15310→**15256.9/15253.9µs**（均值持平，未复现额外收益）；保留无害，DS 成绩主要由前轮 RingA/RingG store `WBH_FV` + RingG load `NOTALLOC_KEEP` 与 down_post 提示贡献。
- **down_post_mega Out store 升级 `WBH_FV`**：原型 A/B ds-f16 `base_best` 5407.9→5350.3µs（再 −57.6µs）；qwen3 down+post 1696.8→1684.1µs（再 −12.7µs）；生产已把 Out 写回从 `NORMAL_FV` 改为 `WBH_FV`。其余枚举：Out store `WBH_RED` 接近，`NORMAL_FV` 保留位，`NOTALLOC_CLEAN/DROP` 读提示与 `WTS_FV` 均无明显收益或回退；pre_gate_up Activated WBH_* 全部回退。
- **decode staged 输出写提示 A/B**：
  - plain down 输出写 `WBH_FV`、post_permute 输出写 `WBH_FV`、pre_permute 输出写 `WBH_FV` 一起加后 decode 子集：qwen3-decode 3113→3077.2µs（+1.13 MBU），ds-decode 14166→14222µs（−0.38），gpt-decode 基本不变；
  - 回退 `pre_permute` 输出 WBH_FV 后：qwen3-decode 约 3098µs/97.63、ds-decode 14112.4µs/99.93、gpt-oss-120b-prefill 4939.6µs/81.23；说明 **pre_permute 写 WBH_FV 对 ds/gpt 有害，已回退；plain down 输出写和 post_permute 写 WBH_FV 保留**（最终 decode：qwen3 97.66/97.57、ds 99.89/99.81、gpt-decode 97.02）。
  - G 复核：qwen3 pre_gateup G7 优于 G14（G7 每满步 7×16=112=4×28 无尾波且 RingA/RingG+hidden <128MiB）；gpt pre_gateup G14 仍略优 G28（但两者都负于 staged）；ds down G7×n_tiles28 / G8×28 均无核尾波，继续 G7/G8、qwen3 down G14×22=308=11×28，G 加倍会使 ring 工作集超 L2，不再扩大。
- **任务 3 复核**：
  - ds-v3-prefill f16/bf16 90µs 差：最终全量 5 样本 15256.9 / 15253.9µs（差 3µs），子集重测 15256.9 / 15254.9µs，**确认为采样/时钟噪声，无代码差异**。
  - 最终 PMU 分阶段（`pmu-r3-1797857251`，PipeUtilization；PMU kernel 之和略高于端到端 bench）：
    - qwen3-prefill f16：hist17.3+prefix4.3+inv_only19.5=**41.1µs** 元数据；pre_gate_up mega **3006.2µs**（mac .837 / mte2 .923 / mte1 .281 / aiv_vec .074 / aiv_mte2 .159 / aiv_mte3 .099）；down_post mega **1634.6µs**（mac .793 / mte2 .930 / aiv_vec .075 / aiv_mte2 .192 / aiv_mte3 .048）。pre 从 staged 253µs 降到约 41µs，是 qwen3-prefill +1.6 点主要来源。
    - gpt-oss-120b-prefill bf16：metadata+small torch ≈34µs，scatter(pre)95.1µs，gate_up main_kernel **3221.4µs**（mac .528 / mte2 .996 / aiv_vec .098），down_post mega **1740.8µs**（mac .504 / mte2 .985 / aiv_vec .033 / aiv_mte2 .080）。
    - ds-v3-prefill f16：hist17.6+prefix6.1+inv_only20.0=**43.7µs**；pre_gate_up mega **9995.3µs**（mac .562 / mte2 .990 / mte1 .236 / aiv_vec .029 / aiv_mte2 .099）；down_post mega **5304.1µs**（mac .532 / mte2 .999 / aiv_vec .040 / aiv_mte2 .088）。
- **最终全量 bench_mbu（5 样本，1 GiB flush，dev 口径；run `/workspace/moe_opt/runs/bench-r3-full-1797857159`，结果 `/workspace/moe_opt/bench_mega_r3.json`）**：
  - 平均 **MFU 33.669%**，平均 **MBU 88.528%（相对 88.081% 再 +0.447 点）**，平均延迟 **7630.9µs**。
  - 逐 case（旧 88.081%版→新 MBU）：qwen3-decode 97.18/97.09→**97.66/97.57**；qwen3-prefill 64.72/64.73→**66.32/66.38**；ds-v3-decode 99.54/99.59→**99.89/99.81**；ds-v3-prefill 93.08/92.53→**92.85/92.87**（两 dtype 拉平）；gpt-oss-120b-decode 96.95→**97.02**；gpt-oss-120b-prefill 81.06→**81.18**；gpt-oss-20b-prefill 82.43→**82.25**（±噪声内）。全部 Verify 11/11。
- **最终官方 Verify**：`/workspace/moe_opt/runs/verify-r3-full-1797857216`，**11/11 verified**。
- 已同步交付快照与 SOURCE.md SHA256：`down_post_mega.py 94d547...`、`pre_gate_up_mega.py aeceed...`、`grouped.py 55b625...`、`post_permute.py f2f868...`；本轮改动未提交 git。下一步仍建议去 RingG 原生激活尾段 / qwen3 bucket-pure 排序冲击 89%~90%。

## 46. 88.528% 后：gpt-oss 剥离消融 + qwen3 设备端 metadata-only ExpertOrder（2026-12-21）
- **L2/突发微基准（`bw_burst_bench.py`，28 核 GM→L1 NOTALLOC_KEEP）**：gpt stride5760B 下 384B=1557.0GB/s（97.3%）、512B=1571.7、1024B=1584.9（512B 仅比384B +0.9%）；256B=1491.7；split 2×128行 1559 vs 单256 1557 无差异；qwen3 stride8192B 256B 已 1616.8GB/s。**突发宽度不是 gpt-oss 瓶颈**；历史 §19 已试过 gpt down tile_k=256/K-tail（1799.5 vs 1801.9µs，−2.4µs 噪声内）。
- **gpt-oss-120b 剥离消融（`gpt_ablation.py`，PMU 主 kernel）**：
  - gate_up（权重理论 4.247GB/1557=2728µs）：B-only 2826.4µs（mte2 .997，仅比纯权重多 ~98µs）；B+A 3107.0µs（+280.6）；plain 3348.2µs（mac .509/mte2 .998/mte1 .173）；生产 swigluoai_tail 3165.0µs（mac .537/mte2 .996/mte1 .184/aiv_vec .100，ProfilerTimer 3063.3）——A 读取（15 个 n_tile 复用 + 与 B 共享 MTE2）占主要增量，compute+epilogue 基本被掩盖；没有 ~500µs 单点 bug。
  - down（权重理论 2.123GB/1557=1364µs）：B-only 1476.9µs（mte2 .996）；B+A 1585.8µs（+108.9）；plain 1741.2µs（mac .503/mte2 .996）；生产 down_post mega 1730.1µs（mac .507/mte2 .977/aiv_vec .033/aiv_mte2 .078）。缺口来自 A/输出/Vector post 与 B-only 自身 ~113µs 开销，量产两 GEMM 合计相对 B-only 的额外 ~590µs 属必要 A/输出/epilogue 流量，非突发或单点损耗。
- **ds-v3 down_post G 变体**：G=16 ring_rows=2560 mega 5664.3µs vs G=8 5435.1µs（+229.2，RingD 73MB+Out58.7MB 逼近 L2）；G=8 仍最优；down 权重效率低于 pre_gate_up 是 RingD 470MB 写读 + Out 多超步 RMW ~0.8GB + Activated L2 重读所致，无 G/L2 可再挤 100~200µs。
- **qwen3 ExpertOrder 桶排序原型**：
  - 物理重排原型（`qwen3_expertorder_proto.py`，仅验证量级）：Es=59/El=69，pre 小桶 256×256×256 st2 G7 / 大桶 320×192×128 st4 G7 → pre_gate_up 2948.0→2819.8µs（−128.2，nse=0/max_abs=0）；down 大/小拆桶仅 1629.8→1625.7µs（−4.1），且需清零/两阶段，不拆 down。
  - **设备端 metadata-only 全链路原型**（`qwen3_order_device_proto.py`，不搬权重，ExpertOrder/ExpertSlot 间接索引 + BaseOffset/ActiveCount 标量张量）：
    - 初版对两桶都固定跑满 19 步（共 38 步），空超步向量扫描/屏障使端到端 4626.5→4835.8µs（+212.9）失败；
    - 增加 runtime `ActiveCount` 空超步剪枝（gather scan_tokens=0、epilogue row_count=0，保留握手）后：端到端 **4626.5→4541.6µs（−84.9µs）**，其中 metadata 39.0→60.1µs（+21.1），down 有序索引后 nse=1.79e-7/max_abs=0.00390625。
  - **生产接入**：
    - 新增 `moe/pre_gate_up_order_mega.py`（有序 pre_gate_up，支持 ExpertOrder/ExpertSlot/BaseOffset/ActiveCount）、`moe/down_post_order_mega.py`（有序 down_post，支持 ExpertOrder/ExpertSlot 与 `seen_init`）、`moe/qwen3_order_mega.py`（设备端 `order_kernel` + `inv_order` 元数据内核 + 缓存/编排）；
    - `fused_routed_expert.py` 在 qwen3-prefill f16/bf16 全融合分支优先走 `plan_qwen3_order_mega`/`run_qwen3_order_fused`，ds-v3/gpt-oss 原路径不变，补丁编译器缺失自动回退；
    - 子集 Verify qwen3-prefill f16/bf16 通过；子集 bench（5 样本）qwen3-prefill 4489.3/4497.9µs，MBU **68.21/68.08**（原 66.32/66.38）。
- **最终全量 bench_mbu（5 样本，1 GiB flush，dev 口径；run `/workspace/moe_opt/runs/bench-r4-full-1797863421`，结果 `/workspace/moe_opt/bench_mega_r4.json`）**：
  - 平均 **MFU 34.033%**，平均 **MBU 88.876%（相对 88.528% 再 +0.348 点；相对 77.24% +11.64 点）**，平均延迟 **7606.8µs**。
  - 逐 case：qwen3-decode 97.64/97.67；qwen3-prefill **68.18/68.14**（4490.9/4494.0µs）；ds-v3-decode 99.89/99.86；ds-v3-prefill 92.99/92.81；gpt-oss-120b-decode 96.87；gpt-oss-120b-prefill 81.21；gpt-oss-20b-prefill 82.39。
- **官方 Verify 11/11 通过**：`/workspace/moe_opt/runs/verify-r4-full-1797863477`（11/11 verified）。
- 已同步交付快照与 SOURCE.md SHA256：`pre_gate_up_order_mega.py 0f83a0...`、`down_post_order_mega.py 65b2ab...`、`qwen3_order_mega.py b4ae67...`、`fused_routed_expert.py 87bd16...`；最新生产改动已做 git commit 安全检查点。

## 47. asc_mmad 动态 M 核查与 split_m 192/128 切分（2026-12-21）
- **asc_mmad 源码核查（生产 ordered）**：
  - `pre_s`：`asc_mmad(acc, a_l0, b_l0, rows, 64, 256, ...)`，M=`rows` 动态；
  - `pre_l` / `down`：两次调用分别为 `M=min(rows,160)` 与 `M=(rows-160)`（动态），N 为动态尾部裁剪（down 最后 tile N=64），代码中**没有固定静态 tile_m 的 ghost MAC**；
  - 生成代码中 B copy 为循环内单个 `asc_copy_gm2l1_nd2nz` 模板、`b_l1_version_counter & (stages-1)`，源端 `NOTALLOC_KEEP` 未漏加。
- **硬件 M 粒度 microbenchmark（`mmad_m_probe.py`，动态 M，512 次 T.gemm，N192/K64）**：M=127/128 同为 126.05µs，129→141.27µs；160→156.06、161→170.92；192→186.10、193→200.99；224→216.20；256→245.96、257→260.92；288→276.01、289→290.77；320→305.95µs。**时间严格按 16 行粒度阶梯上升，dynamic M=256 比 M=320 快约 20%（245.96 vs 305.95µs，线性比例≈256/320）**，证明硬件按动态 M 执行、粒度 16，而非静态 tile_m 或 64 粒度。
- 之前“按真实行数 TFLOPS 低 13% / 按 tile_m 对齐 386~396TF”是错觉：qwen3 路由尺寸恰好让实际 ceil16 后有效行数接近小/大桶范围（small ceil16=14672 vs 静态15104；large/down 同理），且静态假设的 395TF 超过该 N/K 配置 microbenchmark 峰值 ~368TF。
- **split_m 192/128 A/B（`pre_order_split192.py` / `down_order_split192.py`，nse=0/max_abs=0）**：
  - pre_large：1697.8→1680.3µs（−17.5µs；首轮 1701.6→1680.6 −21.0µs），稳定正收益；
  - down：1600.9→1599.1µs（中性，首轮 1597.6→1599.8 +2.2µs），不接入；
  - 说明：硬件的 16 行粒度下 160/192 都是 16 对齐，收益不是 64 取整；实测是 L0A/L0C 布局与流水的小幅调度增益，按实测接入仅 `pre_gate_up_order_mega`。
- **生产接入 `pre_gate_up_order_mega.py` split 192/128**：
  - 官方 Verify 11/11 通过：`/workspace/moe_opt/runs/verify-r5-full-1797866054`；
  - 全量 bench_mbu（5 样本；run `/workspace/moe_opt/runs/bench-r5-full-1797866109`，结果 `/workspace/moe_opt/bench_mega_r5.json`）：平均 **MFU 34.065% / MBU 88.889%**（+0.013 点；较 77.24% **+11.65 点**），平均延迟 7606.3µs；
  - 逐 case：qwen3-prefill **68.39/68.36**（4477.0/4479.1µs，原 68.18/68.14）；qwen3-decode 97.60/97.64；ds-v3-decode 99.83/99.91；ds-v3-prefill 92.93/92.79；gpt-oss-120b-decode 96.86；gpt-oss-120b-prefill 81.12；gpt-oss-20b-prefill 82.35。
  - 新快照 SHA256：`pre_gate_up_order_mega.py 5d3cb591cd829c77a6aba792ce30b7d5ba5db9d241a3adda540f3e4a094b21f8`。

## 48. 88.889% 后全部探索归档：六项盲区 + RingG-free 复核 + 四阶段融合止损（2026-12-22）
- **背景**：`5d83556`（88.889% MBU / MFU 34.065% / Verify 11/11）为当前最高基线。后续在不改生产代码前提下完成全部低成本盲区与结构原型；失败/否决项全部归档到新文档 `算子优化复用手册.md` §4，确保其他算子复用不再重走。
- **六项盲区实测（均未接入）**：
  1. **v1 整行 `SetAtomicAdd` + 新提示（`v1_atomic_ab.py`）**：RingD store `WBH_FV`、RingD load `NOTALLOC_KEEP`、Out store `WBH_FV`；ds-v3 f16：v1 zero+kernel 5334.3µs vs v2_cur zero+kernel 5371.3µs（nse 3.09e-7/2.12e-7），但生产 v2 seen 已免清零约5304µs，v1 无净收益；qwen3 f16 v1 1755.0 vs v2 1672.9µs（+82.1，nse 2.77e-7/1.81e-7）；gpt-oss-120b 无 bias 口径 v1 G32 1728.4 vs v2 G28 1688.0µs（+40.4，nse 1.19e-5/6.74e-6）。
  2. **gpt-oss-20b 专属 L2 提示 + G（`gpt20_hints.py`）**：staged down+post 441.2µs；当前 G28 + Ring store WBH_FV/Ring load NOTALLOC_KEEP/Out store WBH_FV = **415.6µs（−25.5）**；G28 WBH_PERS/NORMAL_PERS 454.2（+38.6）；G28 WBH_PERS/NORMAL_PREF 452.2（+36.6）；G32 WBH_FV 444.6（+29.0）；G32 WBH_PERS 478.9（+63.3）。
  3. **28 核 per-core 负载不均 + 按 rows 排序（`qwen3_sorted_ab.py`）**：模拟 worst-step rows 不均 ds 0%、qwen3 preS 5.5%、preL 2.8%、down 2.1%、gpt120 5.6%，排序后 waste 可降；但实测 qwen3（nse=0/max_abs=0）pre 2794.0→2811.3µs（+17.3），down 1604.4→1597.2µs（−7.2），合计 4398.4→4408.5µs（**+10.1µs 净负**）；gpt 排序需 staged ExpertOrder 间接寻址，收益预期更低，未推进。
  4. **qwen3 split_m 延伸 / 288×224 / mad_k=128 / M_MTE1（`qwen3_split_variants.py`、`qwen3_mad128_proto.py`）**：pre_large 当前 192/128 **1689.2µs**；160/160 1692.2、224/96 1731.5、240/80 1863.3、256/64 1936.9（均更慢，nse=0）；down 当前 160/160 **1631.6µs**；224/96 1707.8、240/80 1769.7、256/64 1817.5、288×224 2586.6µs（rows>288 专家数=3，触发第二 m_tile/尾部回退）；mad_k=128：pre_large 1679.6→1987.1（+307.5）、down 1613.9→1817.2（+203.3），因 L0A/L0B 版本降为1失双缓冲；`M_MTE1=8` 经查 gemm.h 仅为事件 ID 契约注释，无暴露可调参数。
  5. **gpt-oss-120b-decode tile_m=16/32 + 宽 tile（`gpt_decode_tile_ab.py`、`gpt_decode_down_ab.py`）**：路由 max_rows=6/sum=256；gate_up 当前 64×192×320 st3 **2243.8µs**；16×192×576 st2 2293.0（+49.2）、32×192×576 st2 2294.4（+50.6）、16×128×576 st3 2345.3（+101.5）；down 当前 64×192×320 st3 **1068.6µs**；16×320×320 st2 1074.9（+6.3）、16×192×320 st3 1076.3（+7.7）、32×192×320 st3 1077.8（+9.2）、32×320×320 st2 1082.1（+13.5）、16×160×320 st3 1087.2（+18.6）、16×192×576 st2 1105.0（+36.4）、16×160×576 st2 1113.3（+44.7）；nse=0。另：tile_n=360 因 dual_copy 要求 source N%32==0 被前端拒绝；部分极小 tile_m 组合触发设备启动错误，不合法。
  6. **qwen3 metadata 四核合一评估**：单核 busy 之和 hist16.3+prefix3.4+order17.1+inv_order23.0=**59.8µs**，连续总耗时 **60.1µs**，核间 launch gap 仅约 **0.3µs**；合并成1~2核最多省启动间隙，不存在 20~35µs 空间；仅算法重写 order 单核 scalar/减少 inv 遍历有 ~10~15µs 理论上限，ROI 低未做原型。
- **RingG-free 复核归档**：ds-v3 v2 已试（nse=0/max=0，AIV MTE2 990→422µs，但 AIC MTE2 仍 .989，kernel +112.6µs）；qwen3 经 PMU/对比确认 pre_small 已快于 Plain、pre_large 仅慢 Plain 39µs，UB 余量仅8KiB，收益上限 ≤40~60µs；gpt v1 串行版 nse=0 但 +178.8µs（mte2 .841）；均不推进。
- **四阶段超步融合原型（`fused4_kernel.py` + `qwen3_fused4_proto.py`）**：
  - 设计：小桶256×256×256 st2（ring_s=1739）/大桶320×192×128 st4 split192/128（ring_l=1896）；**RingA单槽 + RingG单槽 + RingD双槽 + Act双槽** 错峰复用；小桶 seen_init=0、大桶 seen_init=1，一次 Out 清零；Activated 仅超步小缓冲驻留 L2 不写全局；估算 L2 热面小桶131.2MB、大桶137.0MB（大桶略超128MiB）。
  - 正确性：**nse=6.70559e-08, max_abs=0.00195312**（≤1e-4）。
  - ProfilerTimer：第1轮 base_kernels 4466.4 vs fused(zero+2核) 4541.4µs（**+75.0**，估算 full 4527.6→4612.5 +85.0）；第2轮 base 4525.9 vs fused 4555.4（**+29.5**，估算 full 4586.5→4626.0 +39.5）；zero=9.6µs；分核 fused_s(zero+small)=1852.0µs、fused_l=2702.5µs。
  - PMU：fused小桶1852.7µs（mac .809 / mte2 .881 / mte1 .253 / scalar .020 / aiv_vec .084 / aiv_mte2 .203 / aiv_mte3 .082）；fused大桶2713.1µs（mac .794 / mte2 .858 / mte1 .261 / scalar .045 / aiv_vec .074 / aiv_mte2 .183 / aiv_mte3 .064）；生产 pre_small1130.1 + pre_large1701.8 + down1605.4 =4437.3µs；融合两核合计4565.8µs（**+128.5µs**）。AIC MTE2 未恶化（.881/.858 vs .867/.866），损失来自 mac 利用率下降、超步握手/屏障、AIV 额外活跃、大桶超 L2 及 zero 9.6µs；未达 ≥100µs 净收益止损线，**不接入**。
- **文档归档**：新增 `算子优化复用手册.md`（编译器 ScopedMix 补丁 `6375d2b`、构建命令、踩坑清单、调优流程、L2/tile/fusion 配方、全部否决案例与脚本索引）；同步更新 `优化经验总结.md` §5.7、证据索引及本 §48；生产代码/快照保持 `5d83556` 最高基线不变。

## 49. 2026-12-24 · wuzhipeng · 950PR 开发验证

按专家实际行数分桶，将门控投影和下投影的工作量分配给不同核。解码融合下投影、路由还原及加权归约，减少中间写回。预填充让 Cube 复用输入块，Vector 在同步边界内消费结果，保持 top-k 累加次序。

- 同一代码 `3ba54eba` 首次全量平均 MBU 91.1837%，重启复测 91.1656%，复测 MFU 35.7466%。两轮各 11/11 例通过正确性检查。
- 公开版开发起点为 85.9831%，复测提高 5.1825 个百分点。平均设备时间从 7944.14 µs 降至 7475.84 µs。两端为不同轮次，增量包含测量波动。
- 两种 dtype 的 DeepSeek-V3 预填充均走 pre_down_mega，MBU 均超过 94%。
- 公开 TileLang 0.1.15 通过临时目录加载 MoE Ring 扩展。详见[复现步骤](../tests/README.md)和[逐例记录](../perf/per_case.json)。未锁频，未确认宿主机独占。
