## 1. 去掉转置、缩放折入因子矩阵与小 m 稠密乘
- 做法：去掉 einsum 转置、把缩放折进因子矩阵、bf16 全程存储精度；m≤256 的行改成一次稠密 H_m 矩阵乘。
- 效果：7 个用例平均 MBU 27.7%→46.8%；head-dim 375.9→56 µs（MBU 22.3%→149.4%）；non-pow2 111.1→73 µs。

## 2. H2 权重/基矩阵缓存
- 做法：缓存权重与基矩阵变换结果，避免每次重复构造。
- 效果：7 个用例平均 MBU 46.920%→53.757%（+6.837 点）。

## 3. H3 基矩阵布局
- 做法：调整基矩阵的矩阵乘布局。
- 效果：7 个用例平均 MBU 53.727%→56.289%（+2.562 点）。

## 4. v8 decode 融合
- 做法：把 64 行 bf16 decode 的两次因子矩阵乘融合：第一阶段算 W_FB @ x^T 并转 bf16，第二阶段乘 W_FA；28 核调度。
- 效果：7 个用例平均 MBU 56.24%→58.00%（+1.76 点）；8B decode 6.697→4.530 µs，70B decode 7.841→5.387 µs；保护集最大回退 −0.13 点。

## 5. fp16 预填融合（Cube + SIMD）
- 做法：Cube 计算第一段因子矩阵乘，第二段 H64 在 UB 内用 64 路 SIMD 的 H8 寄存器蝶形完成，f32 中间结果不离片。
- 效果：7 个用例平均 MBU 55.44%→61.07%（+5.62 点）；目标 fp16 用例 287.27→83.38 µs（MBU 14.60%→50.31%）。

## 6. 叠加 v8 与 fp16 融合
- 做法：组合 v8 decode 融合与 fp16 预填融合。
- 效果：7 个用例平均 MBU 55.43%→63.12%（+7.69 点），平均延迟下降 20.39%。

## 7. 叠加基矩阵 bmm 路径优化
- 做法：在 v8 + fp16 基础上，把 base_order>1 的基矩阵乘改成批量矩阵乘路径。
- 效果：7 个用例平均 MBU 55.47%→65.62%（+10.15 点），平均延迟下降 24.73%；fp16 目标用例 286.94→83.52 µs，non-pow2 35.08→23.52 µs（MBU 37.37%→55.73%）。

## 8. 未采用：L2 缓存策略优化
- 做法：评估用 L2 缓存策略继续提升 Hadamard 收益。
- 效果：只读审计判定证据不足，未推进。

## 9. 持久化预填充融合（覆盖 fp16 / bf16）
- 做法：把 fp16 预填充融合内核的 512 个混合块改成 28 个持久化 block 循环处理 8 行块，权重只加载一次，并扩展到 bfloat16。
- 效果：7 例平均 MBU 55.47%→74.11%（+18.64 点），平均延迟下降 30.59%；fp16 预填 287.17→49.53 µs（MBU 14.61%→84.68%），bf16 预填 71.20→50.04 µs（MBU 58.91%→83.81%）；7 例延迟均无回退。

## 10. 8B decode 切融合预填充内核
- 做法：8B decode（rows=64,n=4096,bf16）从 v8 两段融合 GEMM decode 切到持久化融合预填充内核（tile_r=4：Cube 算 H_64，UB 内 fp32 SIMD 蝶形完成 H_64，一次读入一次写出）；70B decode 保持 v8 融合内核。
- 效果：8B decode 延迟 4.06→3.39 µs、MBU 16.13%→19.31%；7 例平均 MBU 76.05%→76.44%（+0.38 点）；相对正式基线 55.37%→76.44%（+21.07 点），官方 Verify 7/7。

## 11. 复用团队经验：L2 缓存提示 + 行密度（2026-12-22，本地无锁频口径）
- 依据（逐个读过全部 43 份 `perf/opt_log.md`、`团队算子优化经验-总汇.md` 与各 `perf_opt/优化方法.md` 后挑出的可复用杠杆）：
  - `WBH_FV(8)` 输出写回 L2 提示：MLAKVCacheWriteFwdOp（MBU 87.67→112.83%）、PagedKVCacheWriteFwdOp（prefill MBU 96.4→131.4%，16-bit 写回切 DMA + WBH_FV）。
  - `NOTALLOC_KEEP(4)` 流式输入读提示：FusedMoEExpertsFwdOp（权重 GM→L1 读，MBU 77.24→85.10%）。
  - 行密度/尾波重扫：PagedKVCacheWrite（32→16 行 −5.5%）、EngramGateConv（rows 一波最优）。
- 做法（仅改 3 个内核文件的 `T.copy` 提示与 1 个 tile 参数；算术与逐元素顺序零改动）：
  - `hadamard_fp16.py`（8B 预填 fp16/bf16 与 8B decode 共用）：输入 `T.copy(X→a_l1)` 加 `l2_cache_ctrl="NOTALLOC_KEEP"`；输出 `T.copy(o_ub→O)` 加 `l2_cache_ctrl="WBH_FV"`。
  - `hadamard_prefill8192.py`（70B 预填 bf16）：同样加输入 `NOTALLOC_KEEP` + 输出 `WBH_FV`；`tile_r` 默认 4→2（L0A 仍是 32KB，1024→2048 个 tile，尾波从 16/28 降到 4/28，单步同步摊薄）。
  - `hadamard.py` 的 `_build_fused_decode`（70B decode，`fb>64` 分支）：X 的 3 处 `T.copy(GM→L1)` 加 `NOTALLOC_KEEP`；Y 的 3 处 `T.copy(acc1→Y)` 加 `WBH_FV`。
- 生成码核对：默认 load `asc_load_l2_cache_mode(0)`、store `asc_store_l2_cache_mode(4, NOTALLOC_CLEAN)`；改后确认 store 变 `(8)`、load 变 `(4)`（fixpipe 由 L0C→GM 的 `T.copy` 也接受该注解并生效）。
- 测量（本地无锁频，`torch_npu.profiler` + 1 GiB flush + 3 warmup + 15 repeats，设备忙碌并集均值；非正式 `ascend950-profiler-locked-v1` 口径；7 例等权算术平均 MBU）：
  - 基线（同一脚本、同一台卡，改动前）：7 例算术平均 MBU **76.940%**（1/7 达标）。
  - 逐步单变量（同用例子集，MBU%）：输出 `WBH_FV` 后 8B prefill fp16 84.66→118.34、bf16 85.32→121.34、70B prefill 86.53→111.18、8B decode 19.16→19.49、70B decode 未改内核（噪声）；叠加输入 `NOTALLOC_KEEP` 后 8B prefill fp16→125.54、bf16→130.08、8B decode→20.22、70B prefill 110.94（基本持平）；再叠 `prefill8192 tile_r=2` 后 70B prefill→122.78；`fused decode` L2 提示后 70B decode→31.85（无提示对照 28.90，带提示 30.8–31.9）。
  - 最终组合（`tile_r=8` for n=4096、`tile_r=2` for n=8192、三个融合内核全部加 L2 提示）7 例复测：
    | 用例 | 延迟 µs | MBU % | 相比基线 MBU |
    |---|---:|---:|---:|
    | llama-8b-prefill-float16 | 33.06 | 126.86 | +42.21 |
    | llama-8b-prefill-bfloat16 | 32.27 | 129.97 | +44.65 |
    | llama-8b-decode-bfloat16 | 3.36 | 19.51 | +0.35 |
    | llama-70b-prefill-bfloat16 | 69.08 | 121.43 | +34.43 |
    | llama-70b-decode-bfloat16 | 4.28 | 30.63 | −0.69（该用例小、±5% 噪声；带提示同会话 A/B 30.8–31.9 vs 28.9） |
    | llama3-head-dim-bfloat16（torch 路径，未改） | 47.51 | 176.58 | +0.51（同一日基线 175.47） |
    | non-pow2-order20-bfloat16（torch 路径，未改） | 23.56 | 55.64 | −0.48 |
    - **7 例算术平均 MBU = 94.376%**（基线 76.940%，+17.44 点）；达标（≥90%）从 1/7 例升到 4/7 例；7 例精度全部与基线逐位一致（max_abs_err 完全相同：9.77e-4 / 4.88e-4 / 0 / 0.03125 / 0.015625 / 0.03125 / 0.03125）。
- 已尝试但**否决/无收益**（保留证据，不采纳）：
  - `unit_flag_ctrl=3`（gemm+dual_copy，DeltaNetFwd 经验）：同会话 A/B 32.28/32.43/3.29/67.66 vs 32.30/32.38/3.29/68.32 µs，落在 ±1% 噪声内 → 不加。
  - `hadamard_fp16.py` 的 `tile_r` 8→4：33.41/32.24 µs（tile_r=8）→ 33.97/34.01 µs（tile_r=4），更慢 → 保持 8（L0A 上限也正好是 8）。
  - 70B decode 改走 `prefill8192` 内核（tile_r=2）：4.90 µs / MBU 26.74%，比 fused decode 的 4.1–4.4 µs 慢 → 不切。
  - non-pow2 的 `torch.bmm(base_mat.unsqueeze(0).expand(...), v)` 改 `torch.matmul(base_mat, v)`：34.86 µs / 37.60% vs 23.36 µs / 56.12%，反而更慢 → 回退。
  - （经验里已证伪、未重复浪费：`T.Pipelined`/自动多缓冲在混合 VF 内核惰性；`vdiv exact/ftz` 本算子无除法；SimdVF 已是 64-lane；`vgather2` 无随机取数。）
- 口径说明：本轮数字为本地无锁频测量（容器内 `/dev/davinci2` 与 `npu-exporter` 导致 `npu_guard` 无法取得 host reservation、无站点 `clock-config`，无法走正式 `ascend950-profiler-locked-v1`），`perf.json` / `per_case.json` / `MANIFEST.yaml` / 验收报告等冻结正式留痕**未覆盖**，待正式环境按 `ascend950-profiler-locked-v1` 复测后回填。原始备份见 `kernel/history_version/`。
- 测量环境与协议：Ascend 950PR_9579（28 cube / 56 vector），CANN 9.2.1（runtime 9.1.0），torch 2.13.0+cpu、torch_npu 2.13.0rc1、tilelang 0.1.15；脚本 `measure_hadamard_mbu.py` 复用与 `benchmarks/ascend/timing.py` / `profile_parser.py` 相同的计时与解析逻辑（`torch_npu.profiler` Level1/PipeUtilization、每 repeat 前 1 GiB flush、3 warmup、15 独立 repeat、raw `ffts_profile` 设备忙碌并集均值），无 guard/锁频；7 例等权算术平均口径与 `perf/README.md` 一致，`MBU = declared_bytes / latency / 1.6e12 × 100%`。
- 逐轮实验明细（每一步只改单一变量；数字为各自 run 的实测）：
  | 实验/run | 单一变量 | 影响用例（延迟 µs / MBU%） | 裁决 |
  |---|---|---|---|
  | `run-full`（基线） | — | 8B 预填 fp16 49.54/84.66；bf16 49.16/85.32；8B decode 3.42/19.16；70B 预填 96.95/86.53；70B decode 4.18/31.32；head-dim 47.81/175.47；non-pow2 23.36/56.12 → mean **76.940%** | 基线 |
  | `run-exp1-wbh` | 仅输出 `WBH_FV` | 8B 预填 fp16 35.44/118.34；bf16 34.57/121.34；8B decode 3.36/19.49；70B 预填 75.45/111.18；70B decode 未改内核 4.37/29.97（噪声） | **采用**（+33.7 / +36.0 / +0.3 / +24.7 点） |
  | `run-exp2-notalloc` | +输入 `NOTALLOC_KEEP` | 8B 预填 fp16 33.41/125.54；bf16 32.24/130.08；8B decode 3.24/20.22；70B 预填 75.61/110.94 | **采用**（8B 再 +7~9 点） |
  | `run-exp3b-tiler2` | `prefill8192` `tile_r` 4→2 | 70B 预填 68.32/122.78 | **采用**（+11.8 点） |
  | `run-exp8-70bprefill-no-notalloc` | 70B 预填去掉输入提示（tile_r=2 下） | 70B 预填 71.25/117.74 | 保留输入提示（+5.0 点） |
  | `run-exp3a-tiler4` | `hadamard_fp16` `tile_r` 8→4 | 8B 预填 fp16 33.97/123.46；bf16 34.01/123.32 vs tile_r=8 的 33.41/125.54、32.24/130.08 | 否决，回退 8（L0A 上限恰为 8） |
  | `run-exp4/4b/4c` | `unit_flag_ctrl=3`（gemm+dual_copy） | 带 32.28/32.43/3.29/67.66 µs vs 不带 32.30/32.38/3.29/68.32 µs | 落在 ±1% 噪声内，不采用 |
  | `run-exp5-70bdecode-prefill8192` | 70B decode 改走 prefill8192 | 4.90/26.74 | 否决，回退 fused decode（4.1–4.4 µs） |
  | `run-exp6/6b/6c` | fused decode L2 提示 vs 无提示 | 带 4.115/31.85、4.251/30.84；无提示 4.536/28.90 | 采用（小用例有波动，同会话 A/B 方向一致） |
  | `run-exp7-nonpow2-matmul` | non-pow2 `bmm+expand` → 广播 `matmul` | 34.86/37.60 vs 23.36/56.12 | 否决，回退 |
  | `run-final-full`（最终组合） | exp1+2+3b+6 合并，7 例全量 | 7 例延迟 33.06 / 32.27 / 3.36 / 69.08 / 4.28 / 47.51 / 23.56 µs，MBU 126.86 / 129.97 / 19.51 / 121.43 / 30.63 / 176.58 / 55.64% → mean **94.376%**；4/7 达标；误差逐位同基线 | **采纳为当前最优** |
- 生成码核对（`get_kernel_source()`，逐条核实 L2 提示落地）：
  - `hadamard_fp16.py`（8B 预填）：改前 `asc_copy_gm2l1_nd2nz(..., asc_load_l2_cache_mode>(0), ...)`、`asc_copy_ub2gm_align(..., asc_store_l2_cache_mode>(4), ...)`；改后 load `(4)`、store `(8)`。
  - `hadamard_prefill8192.py`：同位置改后 load `(4)`、store `(8)`。
  - `hadamard.py::_build_fused_decode`（rows=64, n=8192, fa=64, fb=128）：X 的 3 处 `asc_copy_gm2l1_nd2nz(..., asc_load_l2_cache_mode>(4))`、Y 的 3 处 `asc_copy_l0c2gm(..., asc_store_l2_cache_mode>(8), ...)`；权重 WFB/WFA 读取保持 `(0)`（不误伤权重缓存）。
- 原始数据（本机临时目录，未纳入交付）：`/workspace/.tmp-hadamard-mbu/run-full/`（基线 7 例）、`run-final-full/`（最终 7 例），以及 `run-exp1-wbh/`、`run-exp2-notalloc/`、`run-exp3a-tiler4/`、`run-exp3b-tiler2/`、`run-exp4-unitflag/`、`run-exp4b-unitflag-repeat/`、`run-exp4c-nounitflag/`、`run-exp5-70bdecode-prefill8192/`、`run-exp6-70bdecode-hints/`、`run-exp6b-70bdecode-hints-r2/`、`run-exp6c-70bdecode-nohints/`、`run-exp7-nonpow2-matmul/`、`run-exp8-70bprefill-no-notalloc/`；每个 run 含 `results.json`（逐例 `samples_ms` / `median_ms` / `latency_us_mean` / `mbu_pct` / `mfu_pct` / `max_abs_err`）与 `summary.json`；脚本 `/workspace/.tmp-hadamard-mbu/measure_hadamard_mbu.py`；被测临时树 `/workspace/.tmp-hadamard-mbu/TileOPs-ascend950/`（交付仓的副本 + 交付 kernel 快照，其 `tileops.kernels.ascend` 存在与本算子无关的 GLAChunkFwdOp 重复注册冲突，本地脚本仅做容错去重、未改交付仓）。
- 落盘文件与哈希（优化后；备份在 `kernel/history_version/`）：
  - `kernel/transform/hadamard.py`：`4936439125df0d80…` → `cd54d21415a495448c456475ce320901976ff3be674c1a2f2b3b7947bd1ffb57`
  - `kernel/transform/hadamard_fp16.py`：`ed5c0fc89a0c8b2f7…` → `bfde4d99e7e52160049d71aeec478b96ac0fac4304e28d8573f1637a65eaf6a2`
  - `kernel/transform/hadamard_prefill8192.py`：`a84220a79e635030…` → `f07d24592ae20c42eadc3d64d60f92062f543afab7624dd2ef6bd7f3c3a31b9d`
  - `kernel/transform/hadamard_schedule.py`：未改（`b38cdb800d80ee6c…`）
- 未完成 / 后续：① 正式 `ascend950-profiler-locked-v1` 复测（需站点 clock-config 与可用的 npu_guard host reservation）；② 官方 Verify 7/7 回归（本轮只做 7 例对参考实现的误差核对，误差与基线逐位相同；容器内 guard 与后端 import 冲突阻断未跑测试套件）；③ 用正式数据回填 `perf/perf.json` / `per_case.json` / `MANIFEST.yaml` / `验收报告.md`（均保持 2026-12-17 冻结的 76.436% / failed，未用本地数字覆盖）；④ 若复核通过，按 `kernel/SOURCE.md` 的新旧哈希核对归档。`perf_opt/优化方法.md` 有本轮方法汇总。
