# C12 迁移与优化记录

来源：旧团队仓提交 `695ea01716095181f19ae52a14581f664454fa56` 的 C12。
本次交付沿用已验证候选，不把局部试验 C25/C38 当成完整 14 用例最佳实现。

## 保留的优化

- decode 的 M 分块从 64/128 降到 32（E=16）或 16（E>=32），减少少 token 专家的无效计算。
- A 按实际有效行数加载，跳过空专家；metadata 按原语义裁剪到合法容量。
- 当 UB 容量允许时将 N 分块从 128 扩到 256，复用 A 和 scale。
- E=8 宽 N 路径每次处理两个 128-K 分组；decode 路径沿用四组。
- UB 容量检查包含 partial、FP32 accumulator、BF16 output 与两份 scale 缓冲。
- 保留已有 28 个常驻 block 和两级加载流水。这两项是沿用的结构。

## 新仓接口适配

- 注册到 `MoEGroupedGemmFP8FwdOp` 的 `MGroupedGemmFP8FwdInterface`，复用现有 Op、Manifest、Workload。
- 保留可选 `out` 的返回身份和输入/输出别名检查。
- 14 个正式用例的内核 IR 与原 C12 逐项结构相同，证据为 `../evidence/kernel-ir-equivalence.json`。
- 非 64 对齐的 slab 使用临时对齐缓冲；复制、metadata 裁剪与回写属于这些边界输入的实际执行成本。
- 短 K 使用 `gcd(K/128, k_group)`，覆盖完整契约中的 K=128 等情况。
- 本次按负责人要求未重跑数值验证；边界适配不宣称已经通过新的数值验收。

## 瓶颈

小批量 decode 的每个专家只有少量有效 token，权重读取缺乏行间复用；
每个 128-K 分组又需要 Cube 结果搬到 UB，经 Vector 乘 scale 并累加，限制有效算力利用率。

## 下一步方向

优先在相同测量协议下验证稀疏专家调度、K 分组缩放融合及更细的 UB/FIXPIPE 流水重叠；
已有局部候选需要完成全部用例验证后才能替换 C12。本次迁移不启动新的持续调优循环。

---

## 2026-12-24 优化（duanyingjun）

### 问题定位（实际 HBM MBU，而非逻辑字节/时间）

验收的 MBU 是 **graph replay（32 次调用/图）下 msprof 硬件 HBM 读写计数的整卡实际带宽 / 1.6 TB/s**。
C12 默认 `l2_cache_ctrl=None`（=NORMAL_FV）会把 B 权重放入 L2；replay 的后续调用命中 L2，
实际 HBM 流量大幅下降，导致 MBU 均值只有 61.27%：
`qwen3-235b-dec-b64-down` 1.39%、`qwen3-235b-dec-b256-down` 5.40%、
`ds-v3-e8-down-masked` 18.17%、`ds-v3-e8-up-masked` 46.31%，其余 decode 69–82%。
（冷缓存 MFU 计时每次刷 1 GiB，因此看不到这个差异。）

### 改动（`TileOPs-ascend950/src/tileops/kernels/ascend/moe/grouped_gemm_fp8.py`）

1. **B 权重 GM→L1 加载加 `l2_cache_ctrl="NOTALLOC_KEEP"`**（流式权重只读一次；
   保留 L2 给跨 n_tile 复用的 A 与 scales）。与同仓 MoEExpertMLP / FusedMoE / SSD 的 L2 策略一致。
2. 自适应 K 流水：`num_stages = 3 if (num_groups < 16 or k <= 2048) else 2`
   （L1 a_l1/b_l1 versions 同步）；预填充与短 K decode 的流水重叠略好。
3. E=16 且 `max_m <= 64` 时 `tile_m=16`（qwen b64 每个专家只有 5/3 行，32 行 tile 一半为空）。
4. 新 kernel SHA256：`6d915e40e5cb7161d1206d57c4ccfd29874fa7a6cc7e57a720f8d15d00dfa18b`。

### 验证

- 工程正确性：`python 03-算子交付/MoEGroupedGemmFP8FwdOp/tests/run.py --run-dir /tmp/moe_tests_new`
  在本机（950PR，l1-align 环境，卡 0）**32 passed / 0 failed**（14 formal + 18 boundary/contract），
  与修改前逐位一致（改动仅 cache hint / stages / tile_m）。
- 冷缓存 Representative A/B（同进程 profiler，1 GiB flush）：
  `ds-v3-e8-up-masked` 187.9→177.5 µs（−5.5%）、`ds-v3-dec-b64-up` 529.5→510.5 µs（−3.6%）、
  `qwen3-235b-dec-b64-down` 69.4→67.7 µs（−2.5%）；`verify` 1/1。
- 冷缓存全 14 例（`bench_moe.py --mode prof --reps 5`，1 GiB flush，同进程 profiler）：
  总时延 4841.1→**4580.7 µs（1.057×）**，平均 MFU 6.73→**7.20%**（P=756.9408e12），
  14/14 较 C12 下降（e8-up 187.8→175.8 µs、e8-down 89.0→82.3 µs、ds-b64-up 531.0→510.2 µs、
  qwen-b64-down 77.6→68.1 µs、kimi-b64-down 345.5→322.0 µs）。
- 实际 HBM MBU 本地复刻（32-call NPUGraph + msprof `--sys-hardware-mem=on` + 同口径有效性过滤；
  健康物理卡 6，非验证卡 1 正式验收；逐例窗口与剔除原因见 `evidence/hbm-local-2026-12-24.json`）：
  14 例均值 **83.18%**（C12 为 61.27%，+21.9 pt），12 个 decode 用例均值 **90.59%**、逐例 82.80–95.19%；
  最差缓存用例 `qwen3-235b-dec-b64-down` **1.39%→84.94%**、`qwen3-235b-dec-b256-down` **5.40%→86.05%**。
  预填充 `ds-v3-e8-up/down` 为 44.39%/32.99%：B 仅 235/117 MB，graph replay 每次调用墙钟约
  255/125 µs（冷缓存 175.8/82.3 µs），小流量与图节点间隔/残留 L2 行限制了该口径下的 MBU。
  结果超过用户 80% 目标（14 例均值），未做背景流量扣除。
- 否定的加深旁路实验：`NOTALLOC_DROP` 可把 e8 的 HBM MBU 提到 54.18%/55.68%，但冷缓存时延
  e8-up 172.7→199.0 µs、e8-down 83.1→99.6 µs（退化 15–20%），故保留 `NOTALLOC_KEEP`。
- 未做：验证卡 1 上正式 `perf/hbm.sh` 重采（本机卡 1 为 Alarm/被占用，且 `/home/db` 预约/环境缺失）；
  MANIFEST 更新为代表用例本地复测值，旧正式表保留，待健康卡 1 复测后刷新。
