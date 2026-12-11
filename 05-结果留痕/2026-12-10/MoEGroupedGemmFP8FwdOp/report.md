# MoEGroupedGemmFP8FwdOp 迁移与性能报告

负责人：liqianrui。分类：other，MFU 目标 >90%。本次完成 C12 在新仓的源码接入和性能留痕，提交到独立分支，不创建 PR。

## 交付状态

- 新仓沿用 `MoEGroupedGemmFP8FwdOp` 命名；旧仓名称为 `MoEGroupedGEMMFP8FwdOp`。
- 新仓 main 原来没有此算子的 NPU FP8 baseline。下文 baseline 是从旧仓导入的初始 NPU 实现；H200 是独立的官方 GPU 性能参考。
- 已补跑新仓算子自身正确性：32/32 项通过，包含 14 个正式用例和 18 项边界/接口检查。参考结果由仓库现有 PyTorch CPU FP32 实现计算。GPU–NPU 精度对照按要求不执行，precision 状态仍为 not_run_at_user_request。
- 14 个正式用例的迁移内核 IR 与旧 C12 结构一致。数值验证与 IR 一致性分开记录。
- MFU 未达到 90%，因此保留 `verdict: failed`；结构检查 PASS 仅代表交付材料齐全。

## 来源和环境

- 新仓基线：`7431a58ecb83f3101344b8627e7d99bb70cca160`；NPU 源码提交：`a1dc874480507f2247e3db2012c5feb5a646ac8b`。
- C12 来源：`695ea01716095181f19ae52a14581f664454fa56`；旧源码 SHA256：`57a2a77039c6c7933fd25143e16980889319dce99b2d96890e42d42fc9ba6aaf`。
- 新实现 SHA256：`15d442ac0ea9d4f6ff1a11a11bb1933c7afc71257a472f8c52e227066a596d26`；源码快照见 `kernel/`。
- 硬件：Ascend 950PR 9579，28 Cube / 56 Vector；FP8 稠密峰值 756.9408 TFLOP/s；HBM 参考峰值 1.6 TB/s（十进制）。
- 环境：TileLang 0.1.15，torch 2.13.0+cpu，torch-npu 2.13.0rc1；CANN 9.2 编译器与 CANN 9.1 运行时。完整路径和版本见 evidence/timing-environment.json。
- 0 号卡首次计时没有输出 ffts_profile 设备记录，该次失败已留痕且未纳入统计。后续使用健康 1 号卡，遵守该物理卡的预约锁；没有修改公共 guard、时钟或计时器代码。
- 使用平台默认时钟；保留频率读数、健康和进程快照。采样允许共享环境，不声明满足独占锁频协议。

## 新仓正确性补验（2026-12-10）

使用健康物理卡 3，通过新仓公开 Op 执行当前 C12。32/32 项通过：14 个正式 workload、7 个行数/短 K/空输出边界、5 个重叠输出拒绝检查、5 个相邻缓冲区检查，以及 1 个 FP8 dtype 拒绝检查。生产内核与已测性能版本的 SHA256 相同，本次没有修改内核。

参考程序采用仓库 MoEGroupedGemmFP8Workload.ref_program，在 CPU 上逐专家反量化并执行 FP32 GEMM，按原语义输出 BF16。逐专家执行只限制 CPU 内存占用，不修改参考公式。有效行按 clamp(metadata, 0, max_m) 选取，使用原有 workload.verification 检查全部有效元素。

容差保持为 rtol=0.02、atol=0.02×sqrt(max(1,K/1024))；最大归一误差为 max(|got-ref|/(atol+rtol×|ref|))，不超过 1 才通过。没有放宽阈值。

| 正式用例 | 最大绝对误差 | 最大归一误差 | 结果 |
|---|---:|---:|---|
| ds-v3-e8-up-masked | 0.062500 | 0.291831 | 通过 |
| ds-v3-e8-down-masked | 0.031250 | 0.283680 | 通过 |
| ds-v3-dec-b64-up | 0.062500 | 0.238855 | 通过 |
| ds-v3-dec-b64-down | 0.031250 | 0.249682 | 通过 |
| ds-v3-dec-b256-up | 0.062500 | 0.283556 | 通过 |
| ds-v3-dec-b256-down | 0.031250 | 0.268449 | 通过 |
| qwen3-235b-dec-b64-up | 0.031250 | 0.242718 | 通过 |
| qwen3-235b-dec-b64-down | 0.031250 | 0.226877 | 通过 |
| qwen3-235b-dec-b256-up | 0.062500 | 0.295858 | 通过 |
| qwen3-235b-dec-b256-down | 0.031250 | 0.239942 | 通过 |
| kimi-k2-dec-b64-up | 0.062500 | 0.222555 | 通过 |
| kimi-k2-dec-b64-down | 0.062500 | 0.279912 | 通过 |
| kimi-k2-dec-b256-up | 0.062500 | 0.277266 | 通过 |
| kimi-k2-dec-b256-down | 0.031250 | 0.285299 | 通过 |

边界覆盖 max_m=0/64/65/100/128/129/1152、K=128/256/512，以及零/负/超过容量的专家计数；检查 out 返回、尾部保护区与相邻输入不被写坏。逐项结果、种子和环境见 evidence/correctness-result.json，复现入口为 tests/run.sh。

首轮有 5 项在测试输入构造时遇到运行时不支持的 FP8 DLPack 导入或 dtype 转换，尚未进入算子调用。测试改用 uint8 DLPack 桥接和 dtype 字节视图后，重新完成全套 32 项检查；内核和误差阈值均未修改。尝试记录见 evidence/correctness-attempts.json。

历史 timing/HBM 环境记录中的 numerical_validation=not_run_at_user_request 保留其采集当时状态；本节与 correctness-result.json 是后续补验结果。GPU–NPU 精度对照仍未执行，整体性能判定仍为 failed。

## 测量口径

**时延与 MFU**：从新仓 Manifest/Workload 生成输入，固定每个 case 的随机种子。baseline 与 C12 使用同一组 NPU 输入。每个实现预热 3 次，再采样 15 次，每次先在计时窗口外刷 1 GiB 缓存。使用新仓 `benchmarks.ascend.profile_parser` 解析真实设备执行区间并集，取中位数，保存全部样本、最小值、最大值和时钟读数。C12 通过公开 Op 调用，包含其实际设备工作。

**实际 MBU**：使用 `hbm.data → HBMOriginalData` 的整卡 HBM 读写计数。一个计数单位 32 B，汇总 8 个 HBM 单元的 read/write；计数已是相邻采样间的增量，不再二次差分。去重，排除首个无时长样本、通道不全及异常计数，异常原始数据保留。

MBU 在固定输入的 graph replay 中单独采集：每张 graph 包含 32 次算子调用，每批 4 次 replay，单窗口约 2 s。每个实现首轮采集 5 个窗口，缺少合格窗口的实现再补采；跨批次按时间先后取前 3 个合格窗口的 MBU 中位数。资格要求：有效时间覆盖 >=95%，连续有效区间 >=0.5 s；前后 idle 各至少 3 个有效样本且带宽均不超过 active 的 2%。不做背景流量扣除，不用理想流量补缺失值。没有 3 个合格窗口时记为未知。

MBU 是低背景下的整卡物理 HBM 利用率，不是进程独占流量。它与冷缓存 MFU 属于两种采样协议，不能拿 HBM replay 的流量除以冷缓存的单次时延。

## MFU、MBU 与上界公式

令有效行数 T = Σ clamp(m_g, 0, max_m)，有效 FLOPs F = 2TNK。P = 28 × 16384 × 1.65×10^9 = 756.9408×10^12 FLOP/s，B = 1.6×10^12 B/s。

- MFU = F / (median(t_bench) × P)。
- 实际 MBU = median_3[(Q_HBM_read + Q_HBM_write) / (Δt_valid × B)]。
- 同一协议、固定实际流量 Q 的两资源模型：t_min = max(F/P, Q/B)，MFU_upper = min(1, FB/(QP))，MBU_upper = min(1, QP/(FB))。
- 冷权重的乐观上界：令 W = E_active × N × K B（FP8），忽略其余开销，则 MFU_upper,cold = min(1, FB/(WP))。这要求每个有效专家的权重至少从 HBM 读取一次，只适用于冷权重前提，不能作为缓存命中时的绝对上界。
- HBM 参考上限为 1.6 TB/s，对应参考 MBU 100%；这不是把理想流量假设成 100%，实际值始终来自硬件计数。对于该冷权重模型下的 14 个用例，带宽项限制 MFU，MBU 模型上界均为 100%。

## 14 个用例的结果

时延单位 µs。MFU、MBU 均为百分比；MFU 使用冷缓存设备计时，MBU 使用独立的低背景 graph replay 采集。

| 用例 | baseline µs | C12 µs | 加速比 | baseline MFU% | C12 MFU% | 冷权重 MFU 上界% | baseline 实际 MBU% | C12 实际 MBU% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ds-v3-e8-up-masked | 219.381 | 187.814 | 1.168× | 27.157 | 31.722 | 40.584 | 43.383 | 46.312 |
| ds-v3-e8-down-masked | 105.140 | 88.980 | 1.182× | 28.333 | 33.478 | 40.584 | 16.942 | 18.169 |
| ds-v3-dec-b64-up | 596.749 | 530.951 | 1.124× | 0.832 | 0.935 | 0.966 | 59.240 | 79.248 |
| ds-v3-dec-b64-down | 308.670 | 276.626 | 1.116× | 0.804 | 0.897 | 0.966 | 58.222 | 79.060 |
| ds-v3-dec-b256-up | 806.456 | 612.298 | 1.317× | 2.463 | 3.243 | 3.382 | 42.442 | 81.302 |
| ds-v3-dec-b256-down | 423.435 | 317.618 | 1.333× | 2.345 | 3.126 | 3.382 | 44.620 | 79.521 |
| qwen3-235b-dec-b64-up | 147.008 | 135.126 | 1.088× | 1.447 | 1.575 | 1.691 | 53.709 | 69.407 |
| qwen3-235b-dec-b64-down | 75.022 | 77.634 | 0.966× | 1.418 | 1.370 | 1.691 | 40.348 | 1.389 |
| qwen3-235b-dec-b256-up | 179.397 | 136.712 | 1.312× | 4.744 | 6.226 | 6.764 | 42.470 | 74.144 |
| qwen3-235b-dec-b256-down | 94.745 | 71.464 | 1.326× | 4.492 | 5.955 | 6.764 | 34.528 | 5.395 |
| kimi-k2-dec-b64-up | 745.438 | 662.607 | 1.125× | 0.666 | 0.749 | 0.773 | 57.014 | 80.693 |
| kimi-k2-dec-b64-down | 388.333 | 345.549 | 1.124× | 0.639 | 0.718 | 0.773 | 57.318 | 80.672 |
| kimi-k2-dec-b256-up | 1201.948 | 914.058 | 1.315× | 1.652 | 2.173 | 2.255 | 43.032 | 81.712 |
| kimi-k2-dec-b256-down | 632.187 | 483.660 | 1.307× | 1.571 | 2.053 | 2.255 | 44.424 | 80.743 |

本轮 13/14 个用例的 C12 中位数低于 baseline；qwen3-235b-dec-b64-down 为 77.634 µs，baseline 为 75.022 µs，C12 慢约 3.48%。该结果完整保留。独立复测的 baseline / C12 中位数为 73.858 / 72.090 µs；两轮方向不同，主表不替换数据，补充样本见 evidence/supplemental-result.json。

MANIFEST 的单值选取最小 MFU 用例 `kimi-k2-dec-b64-down`；各 case 的时延先取 15 次中位数，MBU 取该 case 的 3 个合格窗口中位数。单值不代替上面的全量结果。

## 官方 H200 性能参考

按负责人要求引用 TileOPs 官方 nightly，不另跑 GPU。来源：[固定快照](https://github.com/tile-ai/TileOPs-nightly/tree/29dd6aee1a1c925b2345e80f738db2555f8ea984)，GPU 源码提交 `34d165d82822d370f329b82c41bd3d33e7bf10cb`，运行日期 2026-12-09，NVIDIA H200 / CUDA 13.2 / torch 2.14.0+cu132 / TileLang 0.1.16。

官方 XML 提供每项 200 次 CUPTI device_busy 样本的结果、p10/p90、时钟及缓存清理方式。case 名称、FP8 运算语义与有效 FLOPs 对齐；本次没有证明两端逐字节输入相同。以下仅作已发布性能参考，未用它宣称完成 GPU–NPU 数值对照或豁免验收。

| 用例 | H200 TileOPs µs | H200 DeepGEMM µs | NPU C12 / H200 TileOPs 时延 |
|---|---:|---:|---:|
| ds-v3-e8-up-masked | 66.354 | 67.522 | 2.830× |
| ds-v3-e8-down-masked | 37.569 | 42.817 | 2.368× |
| ds-v3-dec-b64-up | 205.734 | 209.606 | 2.581× |
| ds-v3-dec-b64-down | 107.363 | 115.747 | 2.577× |
| ds-v3-dec-b256-up | 235.863 | 239.126 | 2.596× |
| ds-v3-dec-b256-down | 122.036 | 130.643 | 2.603× |
| qwen3-235b-dec-b64-up | 53.970 | 56.177 | 2.504× |
| qwen3-235b-dec-b64-down | 30.321 | 30.849 | 2.560× |
| qwen3-235b-dec-b256-up | 54.721 | 56.225 | 2.498× |
| qwen3-235b-dec-b256-down | 30.801 | 31.009 | 2.320× |
| kimi-k2-dec-b64-up | 255.751 | 269.720 | 2.591× |
| kimi-k2-dec-b64-down | 132.339 | 142.147 | 2.611× |
| kimi-k2-dec-b256-up | 348.905 | 364.074 | 2.620× |
| kimi-k2-dec-b256-down | 182.917 | 186.692 | 2.644× |

## 优化方法与五段评估

1. **现象**：有效 MFU 未超过新仓 other 类的 90% 目标，所有正式用例逐项列出。
2. **数据证据**：evidence/timing-result.json 保存所有冷缓存原始时延，evidence/hbm-result.json 保存合格与不合格 HBM 窗口及原因；perf/results.csv 为并列表。历史 C12 结果另存，不混入本次中位数。
3. **GPU 持平对比**：上表引用官方 H200 性能结果；本次未运行同输入 GPU–NPU 对照，不据此填写 exempt。
4. **根因**：冷缓存下少 token 专家的权重读取复用低；缓存驻留时，每个 128-K 分组的 Cube→UB 搬运、Vector 缩放与累加仍限制有效 MFU。
5. **下一步**：在统一协议下验证更细的专家调度、缩放融合及搬运重叠；现有局部候选须完成全 14 用例验证后再替换 C12。

C12 保留 decode M=16/32、有效行 A 加载、满足 UB 限制时 N=256，以及两级流水和 28 个常驻 block。新仓只增加必要的接口、ragged slab 和短 K 适配。详情见 perf_opt/opt_log.md。

## 复现与文件

```bash
# 健康物理卡 1，使用站点预约；输出必须放在框架外
MOE_FP8_DEVICE=1 bash 03-算子交付/MoEGroupedGemmFP8FwdOp/perf/run.sh /home/db/moe-fp8-replay/perf-01
bash 03-算子交付/MoEGroupedGemmFP8FwdOp/perf/hbm.sh /home/db/moe-fp8-replay/hbm-01
MOE_FP8_DEVICE=3 bash 03-算子交付/MoEGroupedGemmFP8FwdOp/tests/run.sh /home/db/moe-fp8-replay/correctness-01
python 04-一键验收/check_manifest.py MoEGroupedGemmFP8FwdOp
python 04-一键验收/generate_report.py
git diff --check
```

原始 trace、输入环境和日志保存在 `/home/db/moe-grouped-gemm-fp8-team-20261209/newrepo-20261210`。正式小体积结果归档到 `05-结果留痕/2026-12-10/MoEGroupedGemmFP8FwdOp/`，不把编译缓存或原始 trace 放进框架代码。
