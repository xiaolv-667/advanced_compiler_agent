# 王忆康算子交接说明（2026-12-25）

## 0. 个人仓库任务对接

- 用户的个人交接/任务对接仓库：`https://github.com/xiaolangmin-cloud/tileops-950-handoff-20261124`（本地 `/home/developer/handoff-chatgpt-20261124`，main 分支）；已在本仓库 `AGENT_HANDOFF_20261225.md` 放置同一份交接说明 + 个人仓库对接约定 + 挂起任务草稿。


> 给接手的新 Agent：先看第 1、2、3 节了解范围、当前结论和工作方式；第 4 节是每个算子的完整历史、采用/否决方案与复现路径；第 5 节是环境、工具、飞书文档和本地资料索引。本次交接覆盖王忆康名下仍由我们负责的 13 个算子；FusedMoE / FusedMoEExperts 已按用户 2026-12-24 要求移出我们的范围（已有人达标），吕盼豪的 SSDChunkCouplingFwdOp 不属我们。

## 1. 当前总览与最新策略

### 1.1 最新团队方向（2026-12-25）

- 团队通知：暂时收尾 AscendNPU IR 路线，75 个算子中剩余的转向 OpenTile IR；目前已经调到 70% 及以上的算子可以继续沿 AscendNPU IR 冲达标，其余先转 OpenTile IR，切换前保留好旧代码和结果。
- 通知人还没进对方仓库，后续会在 GitHub 搭同步仓库；目前没有 OpenTile IR 仓库地址，先保留旧路线资料等同步仓库。
- 用户 2026-12-25 追加规则：**小的优化只能作为最后冲刺达标的手段，不能作为接近达标的手段；优先尝试工具链级改动或其他大优化；如果判断一个算子无法通过大优化接近达标且离 90% 还远，可以先放弃该算子。**
- 2026-12-25 按个人仓库 `BIG-OPT-EXECUTION-PLAN-20261225.md` 执行阶段 1/2 后：Hadamard 已按官方 MBU 达标（L2 口径告警），Amax 提升但未达 88%～91% 目标；MLA/GQADense 仍建议停止（详见各节）：
  - **Hadamard 98.76%**（最新候选 46ae457a）：阶段 1 完成全双工预填充（a_l1/o_ub 双缓冲 + 输出 `NORMAL_RED`）与非 2 次幂单内核双 Cube 融合；对正式基线 55.53→98.76% MBU（80.56→29.59µs），对 d250b51c 78.66→98.71%，非 2 次幂 18.68→14.38µs/91.14%。注意预填充 MBU 129/129/115% 为输出写回进 L2 的缓存口径（同 head-dim 176%），写穿口径约 80%～90%，报告已显著标注告警。
  - **Amax 76.08%**（最新候选 ee1ad2f7）：阶段 2 完成两个 4MiB 小形状单内核 56 核均衡+硬件 FFTS 全局屏障与 hidden 手动双缓冲；正式基线 66.70→76.08%（19.61→18.12µs），对照 aa50ca9f 69.95→75.85%；未达计划 88%～91%，实测同协议 4MiB 纯拷贝地板 4.0～4.1µs 已高于计划给小形状定的 3.5～3.9µs。
  - **MLA 77.60%**：公开注意力库本体 84%～86%，key 拼接预处理 1.78ms、2.68GB、约 94% HBM 带宽；即使去掉预处理也只能接近 84%～86%，90% 需要公开库超过 95%。
  - **GQADense 70.59%**：纯 MBU 账面理论上限约 92.3%，但前提是其余 26 例全部≈100%（目前这 26 例平均约 78%）且三例预填按理想算力地板；小解码用例受启动固定开销限制，实际天花板明显低于 90%。

### 1.2 13 个负责算子的当前状态

| 算子 | 指标 | 当前值 | 状态 / 最新候选 | 说明 |
|---|---:|---:|---|---|
| RMSNormFwdOp | MBU | 106.1% | 已达标（正式基线 232e4048 已有） | 并行块 64→56，平均 1767→1385µs；已到拷贝带宽地板，不再改内核 |
| MoEGroupedGemmFwdOp | MBU | 95.4% | 已达标（候选 candidate/mgm-wide-n-20261218 @ ed791ff1，工作树 TileOPs-mgm-wide-20261218；另有 TileOPs-mgm-opt-20261218 @ 16d32241） | 无需继续 |
| GemmFwdOp | MBU | 60.9% | 未达标（候选 candidate/gemm-opt-20261218 @ dafa5dab） | 28 核调度候选；H1/H2/H3 路线多已无收益；转 OpenTile IR 候选 |
| AmaxFwdOp | MBU | 76.08% | 未达标（候选 candidate/amax-2dsplit-20261225 @ ee1ad2f7） | 正式66.70→76.08%，对照aa50ca9f 69.95→75.85%；未达88-91，4MiB纯拷贝地板4.0-4.1µs；报告已在个人仓 `reports/950pr-amax-2dsplit-20261225/` |
| HadamardTransformFwdOp | MBU | 98.76% | 已达标（候选 candidate/hadamard-fullduplex-20261225 @ 46ae457a；L2口径告警） | 正式55.53→98.76%（80.56→29.59µs），对d250b51c 78.66→98.71%，非2次幂14.38µs/91.14%；写穿口径约80-90%；7/7 verified；报告 `reports/950pr-hadamard-fullduplex-20261225/` |
| DeltaNetRecurrentFwdOp | MBU | 56.7% | 未达标（候选 candidate/deltanet-fullhead-small-20261217 @ 34d5bea9） | 大 batch 91%～94%；小批量启动固定开销；转 OpenTile IR 候选 |
| GQA 反向（QSA/GQABwdOp） | MFU | 55.58% | 未达标（候选 candidate/gqa-bwd-fused-20261225 @ f9ba1a10） | 平均 387.2µs，16/16 verified；相对 3.93% 起点 14.14×；转 OpenTile IR 候选 |
| GLA 反向（GLAChunkBwdOp） | MBU | 7.4% | 未达标 | 串行链/小矩阵乘/中间流量；无新候选；转 OpenTile IR 候选 |
| GQADenseFwdOp | MBU | 70.59% | 未达标（候选 candidate/gqadense-20261221 @ 592dd194） | 全 29 例 15 样本单轮 160.54µs；28/29 verified + 手动 fp8；建议停止 |
| MLAVarlenFwdOp | MFU | 77.60% | 未达标（候选 candidate/mlavarlen-20261221 @ 426efb55） | 4/4 verified，26.62ms；建议停止；转 OpenTile IR 候选 |
| MoEPostPermuteFwdOp | MBU | 21.27% | 未达标（候选 candidate/postperm-20261222 @ 1f45d4dc） | 9/9 verified；平均 3.91µs；小形状启动地板约 23%～24%；转 OpenTile IR 候选 |
| TopKMaskFwdOp | MBU | 65.83% | 未达标（候选 candidate/topkmask-20261221 @ 3c00210e） | 9/9 verified；32.9µs；小批量固定启动卡平均；转 OpenTile IR 候选 |
| SSDRecurrentFwdOp | MBU | 101.1% | 已达标（候选 candidate/ssdrec-20261221 @ 73cd7122） | 延迟 25.95→20.70µs，780m 69.1→48.5µs；L2 阈值 32→64MiB；4/4 verified；保持现状 |

口径（用户 2026-12-16 指定单指标）：
- MBU = 声明字节数 ÷ 1.6 TB/s ÷ 设备忙碌时间（FFTS 并集）× 100%
- MFU = 浮点运算量 ÷ 设备忙碌时间 ÷ 378.4704 TFLOPS × 100%
- 声明字节/浮点量来自算子 manifest roofline，不是硬件计数器；报告里每个算子只围绕其单一目标指标；均值均为官方用例等权算术平均。
- 正式候选采用完整 3 基线轮 + 3 候选轮（每轮每例 15 样本，1 GiB 刷洗，设备忙碌时间并集）；新候选必须先过官方 Verify，再 A/B。

### 1.3 重要约束与工作纪律

- **候选分支/工作树开发，正式分支不动**：正式分支 `feat/ascend950-assigned-ops-20261120` 本地基线 `232e4048`，未 push 正式远端；不得在未授权时改动或推送正式分支。
- **共享设备 guard**：`/home/developer/npu-site-guard/npu_guard.py`；任何 NPU 运行与 profiler 必须包在 `npu_guard.py run --owner ... --wait 60 --timeout ... -- ...` 里；禁止与守护中的 NPU 任务并发跑 host 端 TileLang 编译；只停止自己启动的任务；guard 拒绝 reset/修改设备；`Bash(npu-smi set:*)` 被自动模式规则拦截。设备健康只读可用 `npu-smi info -t health -i 0` 或 guard status。
- **备份与提交**：改源码前先备份；官方 Verify 通过后尽快 commit；候选分支保留工作树原样，不要删除。
- **用户偏好**：聊天用大白话（不用缩写/术语堆砌）；用户看前后效果不看看实现 diff；正式文档用正式标题和分层结构；飞书里每个口径要写公式和来源；“结束了”暗号时写当日优化进算子文档、更新总体表、给群日报（最多 2 条，结尾“准备继续”，不写天数/百分比预测）；修改文件前先备份。
- **保密**：飞书 app secret `/home/developer/.feishu/app.json`、GitHub token 等绝不打印/写入文件；CANNB 等平台 token 不记录。

## 2. 工具链、环境与复现入口

### 2.1 软硬件环境

- 卡：Ascend 950PR_9579（28 Cube AIC / 56 Vector AIV），UB 约 253,952B，L1 512KiB，L0C 256KiB，L2 128MiB，HBM ~1.6TB/s，FP16 峰值 378.4704 TFLOPS。
- 软件：CANN 9.2.2，TileLang 0.1.15（`/home/developer/venv-tileops950`），环境脚本 `source /home/developer/env950.sh`。
- 常用缓存/临时目录（各优化工作区的 `tl_cache/`、`tmp/`）；运行 TileLang 前设置 `TILELANG_CACHE_DIR`、`TMPDIR/TMP/TEMP`，`PYTHONPATH=<候选工作树>/src:<候选工作树>`。
- 2026-12-24 曾长时间设备告警（AIV timeout/模块错误/HBMA RAS），2026-12-25 已恢复 Health OK、guard idle；无本地复位操作。

### 2.2 官方 Verify 命令（守卫内）

```bash
source /home/developer/env950.sh
export TILELANG_CACHE_DIR=<cache> TMPDIR=<tmp> TMP=<tmp> TEMP=<tmp>
export PYTHONPATH=<candidate>/src:<candidate>
rm -rf <run-dir> && mkdir -p <run-dir>
python /home/developer/npu-site-guard/npu_guard.py run --owner <tag> --wait 60 --timeout 600 -- \
  bash -c "cd <candidate> && python -m benchmarks.ascend.runner --run-dir <run-dir> --op <OpName> --verify-only"
```

注意 `<run-dir>` 必须不存在或空目录（runner 用 open(...,'x') 写 results.jsonl）；runner 会校验守卫锁（必须经 guard 启动）。

### 2.3 性能 A/B 命令

- 通用：`python /home/developer/bench_prof.py <OpName> <case正则或-> <样本数>`，默认写 `/home/developer/bench_prof.jsonl`；每轮前删除旧文件。A/B 脚本参考：`/home/developer/qsa-opt-20261224/run_ab_stage3.sh`、`run_ab_lse.sh`。
- Hadamard 专用：`/home/developer/hadamard-fp16-20261216/bench_prof_vals.py HadamardTransformFwdOp - 15`，用 `BENCH_OUT=<path>` 指定输出；参考 `hadamard-decode-fused-20261217/run_ab_basefirst.sh`。
- GQADense 专用：`/home/developer/gqadense-opt-20261221/bench_prof_gqa.py GQADenseFwdOp <正则或-> 15 <out.jsonl>`；参考 `run_r4_bench.sh`、`run_ab_r4_target.sh`。
- 指标计算：`us` 取设备忙碌时间并集均值；纯 MBU 用 `bytes/(1.6e12*us*1e-6)*100`；不要误用 bench 的 `ratio=max(MBU,MFU)`。

### 2.4 工具链/公共接口结论（已试）

- 公共 `torch_npu.npu_fused_infer_attention_score`：用于 GQADense prefill/decode 与 MLA plain 路径；v2 只在 prefill TND 约快 0.4µs，无大收益；`npu_prompt_flash_attention`、`npu_fusion_attention_v3` 在 950 报不支持；`npu_incre_flash_attention` 950 已不支持；`npu_fusion_attention`/F.scaled_dot_product_attention 明显更慢。
- TileLang `T.Pipelined` / `T.Stage` 在 Hadamard 预填混合内核上实测反而约慢 2×（48.7→94～95µs），已回退；`T.Pipelined` 在 GQADense cube split-K 内层只有约 0.3µs 收益（未保留）。
- 跨核 barrier 融合 partial+merge 曾在 GQADense 试过，qwen1k 7.6 vs 7.3µs 无收益，gemma b16 96 vs93µs 并调度变差；未采用。
- 设备端 L2 cache 提示多数无收益或更慢：QSA K/V bypass 无收益、DeltaNet 等；GQADense 唯一发现 K 加载 `NOTALLOC_CLEAN` 改默认可省 0.9～1.6µs（qwen1k/4k/8k、chunked1 探针；按最新规则暂未合入，留在报告备选）。
- 工具链级结论：未找到能把三个留存算子抬过 90% 的编译器改法；如后续 OpenTile IR 仓库到达再试那边工具链。

## 3. 代码、分支、工作树与归档地图

### 3.1 本地正式树与候选工作树

- 正式树：`/home/developer/TileOPs`，分支 `feat/ascend950-assigned-ops-20261120` @ `232e4048`；origin 是本地只读 bundle，不能 push。
- 候选分支均为本地分支（`git -C /home/developer/TileOPs` 或对应工作树可见）：

| 算子 | 分支 | 提交 | 工作树 |
|---|---|---|---|
| QSA/GQABwdOp | candidate/gqa-bwd-fused-20261225 | f9ba1a10 | /home/developer/TileOPs-gqa-bwd-fused-20261225 |
| GQADenseFwdOp | candidate/gqadense-20261221 | 592dd194 | /home/developer/TileOPs-gqadense-20261221 |
| MLAVarlenFwdOp | candidate/mlavarlen-20261221 | 426efb55 | /home/developer/TileOPs-mlavarlen-20261221 |
| TopKMaskFwdOp | candidate/topkmask-20261221 | 3c00210e | /home/developer/TileOPs-topkmask-20261221 |
| MoEPostPermuteFwdOp | candidate/postperm-20261222 | 1f45d4dc | /home/developer/TileOPs-postperm-20261222 |
| HadamardTransformFwdOp | candidate/hadamard-fullduplex-20261225 | 46ae457a | /home/developer/TileOPs-hadamard-fullduplex-20261225（原 d250b51c 工作树 TileOPs-hadamard-all-20261216 保留） |
| DeltaNetRecurrentFwdOp | candidate/deltanet-fullhead-small-20261217 | 34d5bea9 | /home/developer/TileOPs-deltanet-simd-20261216（原工作树有未提交 1 行改动，补丁已存归档 `patches/deltanet-uncommitted.patch`） |
| AmaxFwdOp | candidate/amax-2dsplit-20261225 | ee1ad2f7 | /home/developer/TileOPs-amax-2dsplit-20261225（原 aa50ca9f 工作树 TileOPs-amax-round1-20261217 保留） |
| GemmFwdOp | candidate/gemm-opt-20261218 | dafa5dab | /home/developer/TileOPs-gemm-opt-20261218 |
| MoEGroupedGemmFwdOp | candidate/moe-grouped-opt-20261218（另有 wide 候选 candidate/mgm-wide-n-20261218 @ ed791ff1） | 16d32241 / ed791ff1 | /home/developer/TileOPs-mgm-opt-20261218、TileOPs-mgm-wide-20261218 |
| SSDRecurrentFwdOp | candidate/ssdrec-20261221 | 73cd7122 | /home/developer/TileOPs-ssdrec-20261221 |
| 其他历史候选 | candidate/fusedmoe-*、candidate/hadamard-*、candidate/moe-mbu-20261221 等 | 保留 | 对应 TileOPs-* 目录均保留 |

### 3.2 归档与报告

- 切换前归档：`/home/developer/tileir-switch-backup-20261225/`：
  - `MANIFEST.md`（分类与最新结果）、`branches.txt`（分支/提交快照）、`patches/deltanet-uncommitted.patch`、`reports/`（GQADense/MLA/QSA/TopK/PostPermute/SSDRecurrent/Hadamard 报告副本）。
- 本地详细报告：
  - 2026-12-25 BIG-OPT 阶段 1/2 报告已推送个人交接仓：`reports/20261225-baseline-sync/`（6122c76）、`reports/950pr-hadamard-fullduplex-20261225/`（20dd9fd）、`reports/950pr-amax-2dsplit-20261225/`（346f1fd）。
  - QSA：`/home/developer/qsa-opt-20261224/REPORT.md`
  - GQADense：`/home/developer/gqadense-opt-20261221/REPORT.md`
  - Hadamard：`/home/developer/hadamard-decode-fused-20261217/REPORT_batched_base_20261225.md`（另有历史 analysis.txt/ab 数据）
  - MLA：`/home/developer/mlavarlen-opt-20261221/REPORT.md`
  - TopK：`/home/developer/topkmask-opt-20261221/REPORT.md`
  - PostPermute：`/home/developer/postperm-opt-20261222/REPORT.md`
  - SSDRecurrent：`/home/developer/ssdrec-opt-20261221/REPORT.md`
- 长时记忆（新 Agent 可直接读）：`/root/.claude/projects/-workspace/memory/`，索引 `MEMORY.md`；关键条目：`opentile-ir-switch-20261225.md`、`qsa-fused-bwd-offline-20261224.md`、`gqadense-dense-candidate-20261222.md`、`hadamard-fp16-hybrid-candidate-20261216.md`、`mla-varlen-plain-candidate-20261222.md`、`topk-coop-candidate-20261222.md`、`postperm-deep-candidate-20261222.md`、`device-alarm-20261224.md`、`fusedmoe-target-pr53-20261224.md`、`any-reproducible-means-20261224.md` 等。

### 3.3 飞书文档

- 总体进度文档（只记整体统计，不写单算子过程）：docx `AH5ydC6dHoTzofxBnwHcCO8tnqh`；wiki `https://rcn4f8q84tst.feishu.cn/wiki/CcsBwaCtJihLJmkpD2hc6uo5nMe`
- 算子专属文档（正文只按编号记优化+效果，含未采用，不写日期/总结；每轮用一级/二级标题分组）：
  - GQA 反向：`FQ4wdDR2To6xJcxoZymcn0olnjh`（已写第1～7条；QSA 最新为第7条）
  - GQADense：`DYwEdnOygoCrTxxSvuJco9KBnFe`（第一～第四轮，第四轮12块）
  - Hadamard：`GDjYdaQEAoKwTUxBSQbcHgVHnQb`（已写至第21条）
  - MLAVarlen：`WLybdhEdaohj0lxz4aCcQ0Y0nmf`
  - TopKMask：`NyfadpwuCoqcR8xqFBvcpxpMnnd`
  - SSDRecurrent：`IcdPdkzGCoAbNYxKGcacb1rinZd`
  - MoEPostPermute：`IPYgds6mdonVdexHfykcXTuZnhb`
  - DeltaNet：`KSbfdsoTdooMWtxQAZkcGZ8Ynih`
  - RMSNorm：`WQRldDNgYoP63LxTwgacCik9n2c`
  - 分组矩阵乘：`O5GBdyoc4oarykxLEMOcCgpUnxr`
  - Gemm：`LgK6d9yjTo8Qs5x5k8McSGRzn2c`
  - Amax：`Mia3dRBUJoQPNCxLOy8ccjIjnEg`
  - GLA 反向：`GJWWdHrrJodqTtxlLtMcoK37n2f`
  - FusedMoE/FusedMoEExperts 两个文档按用户要求已不维护。
- 飞书更新脚本都在 `/home/developer/.feishu/`，备份在 `/home/developer/.feishu/backup_*`；最近备份：`backup_20261225_qsa_lse`、`backup_20261225_gqadense_r4`、`backup_20261225_hadamard_basefirst`。脚本需系统 `python3`（带 requests；venv 里没有 requests）。飞书接口 app_id/secret 在 `/home/developer/.feishu/app.json`，不能打印。
- 2026-12-24 曾按用户“不真修改只刷新文档时间”要求用相同文本 PATCH 刷新修改时间；备份在 `backup_20261224_touch_docs/`。

## 4. 各算子详细记录（采用 + 未采用 + 复现备注）

### 4.1 QSA / GQA 反向（GQABwdOp，MFU 55.58%，f9ba1a10）

- 文件与改动：候选工作树 `TileOPs-gqa-bwd-fused-20261225`；新增 `src/tileops/kernels/ascend/attention/gqa_bwd_fused.py`；改 `gqa_bwd.py` 在因果 D=128、序列为128倍数、无 softcap/滑窗/fp8/rope/sinks 等官方对齐形状优先走融合路径；`ops/attention/gqa/bwd.py` 保持原样（始终 preprocess→backward）。
- 正确性：官方 Verify 16/16（`verify_stage3`、`verify_lse`）；bf16 容差 rtol=atol=1.6e-2；fp16 rtol=1e-3、atol=5e-3。
- 性能演进（16 例等权平均）：
  1. 基线正式实现 3.9258%，5472.9µs。
  2. `b0d97016`：单内核五 GEMM 融合（QK/dP/dV/dK/dQ）+ 精确 Delta + 跨组扁平流水 + fp16 关闭 p_split → 28.959%，735.8µs（p_split 版 27.65%）。
  3. `db80bc70`：设备端快速 Delta（O*dO 行求和向量内核）+ BSHD 跨步直读直写去掉所有布局转置 → 52.283%，410.0µs，13.35×。
  4. `6a511aae`：Delta 改为按扁平 (bhid,g,s) 顺序直写、去掉 fp32 重排；`3517a71a`：Q/dO 流水级数 4→3（2/4 均更慢）→ 55.147%，389.6µs，14.05×。
  5. `f9ba1a10`：LSE 的 ln2 缩放从独立 torch Mul 核移入主内核 P/dS 打包阶段，直接用 BSHD 视图，精确 Delta 回退路径仍乘 `_LN2` → 55.584%，387.2µs，14.14×；候选三轮 55.579/55.581/55.593。分形状：长例 bf16 68.6%～78.0%，短例 33.8%～43.2%。
- 架构细节：KV 分块混合核（T.MixedKernel，28 block 各2 AIV），每块固定一个 KV tile，`T.Pipelined(group*(NST-kv))` 扫描可见 q_tile（`skip_masked` 只扫 q_tile>=kv），`T.Stage(0/1)` + unit_flag_ctrl=3 + FixPipe 原子加 dQ（`T.set_atomic("add")`）；P/dS 用紧凑 NZ、SimdVF 做 exp/因果掩码（vcmps/vsel）/P、dS 打包；Q_STAGES=3，INTERMEDIATE_STAGES=2；p_split=False 官方 fp16 也通过；BSHD 4D strided T.copy 直接搬运 Q/K/V/dO 并写 dQ/dK/dV；快速 Delta 内核读取 strided BSHD O/dO，fp32 sum(o*do) 写扁平 Delta，tile=128(seq≥2048)/64，56 blocks，stages2。
- 已否决（避免重试）：K/V 加载 NOTALLOC_KEEP L2 bypass（无收益）；kv-major 块序（长例 592→850µs，慢很多）；Delta 2D 分头块读 tile_s/tile_h 32×4、64×2（45.4 vs45.5µs，无收益）；Delta 融合 dQ 清零（跨步 UB→GM 写使总耗时慢35～75µs）；对角块条件跳过因果掩码（宏内变量作用域编译报错）；流水级数2/4、每块多任务、delta tile/stage调参无收益。
- 剩余瓶颈：主内核算力效率长例约 85%～90%，每块流水填排约 3～4µs（短例/多头显著）；Delta 接近 HBM 地板（长45µs/短24µs 冷缓存，读67/33.5MB）；dQ zeros 约11/7µs；LSE乘法已消除。若要继续：只能从大结构（如减少 block 数/跨块持久流水）或换工具链入手；当前已停。
- 复现：`/home/developer/qsa-opt-20261224/run_ab_stage3.sh`、`run_ab_lse.sh`、`run_verify_lse.sh`；探针 `screen_hints.py`、`probe_breakdown_fast.py` 等；tl_cache 在 qsa-opt/tl_cache。

### 4.2 GQADenseFwdOp（MBU 70.59%，592dd194）

- 文件与改动：候选工作树 `TileOPs-gqadense-20261221`，只改 `src/tileops/kernels/ascend/attention/gqa_dense.py` 与 `gqa_dense_kernel.py`（由交接仓李行交付的 Stage4 内核集集成而来）。
- 正确性：官方 runner 28/29 verified；唯一失败 `prefill-scaled-float8_e4m3fn-float16` 是测试框架对 float8 输入做 isclose 的既有错误（基线就有），单独比对参考输出 max_abs_diff=2.44e-4，容差 atol=8e-2/rtol=2e-2，正确。
- 演进：
  1. 交付集成基线 68.81% 纯 MBU（初始 table曾混用 max(MFU,MBU)，后来统一纯 MBU）。
  2. 第一轮 `4e9f01e3`：qwen3-30b D≥128 decode cube 键块宽 bn 256→128 仅 groups≠4 → 全例69.27%，qwen8例 68.51→70.74。
  3. 第二轮 `fe895455`：prefill（Sq≥256,Skv≤2048）与短批 decode（B≥16,Skv≤8192,D64/128）改走 `torch_npu.npu_fused_infer_attention_score` → 全29例纯MBU 69.75%，平均161.26µs。
  4. 第三轮 `d8dad3b0`：D=256 多任务 decode（Sq=1,B*Hkv>1）改单内核 cube split-K partial+merge；groups=4 保留 bn=256（chunked-prefill 取 bn256/nk3/24 blocks） → 70.23%，160.99µs；gemma b16 94.0µs/89.33%，chunked-prefill 11.2µs/46.90%。
  5. 第四轮 `592dd194`（2026-12-25）：① B=1 prefill 公共注意力改用 TND 布局（BSHD 连续内存即 TND 视图，传 actual_seq_lengths/kv）；② `ws__decode_cube_plan` 形状微调：qwen3-30b-1k bn=64,nch16,nk7；qwen3-8b-chunked-prefill bn128,nch16,nk3。受影响5例3+3 A/B：qwen1k 7.63→7.50µs/MBU17.31→17.61；prefill-rope fp16 26.10→24.50µs/7.45→7.94；bf16 25.97→24.33µs/7.49→8.00；prefill-scaled 28.47→26.93µs/3.74→3.95；chunked-prefill 11.20→10.67µs/46.91→49.25；5例均值16.58→17.35%。全29例15样本单轮 70.23→70.59%，平均160.99→160.54µs（其余24例未改路径）。分用例当前纯MBU（C1）：prefill-scaled 3.71、prefill-rope 7.45×2、qwen1k 17.85、gemma bs1 32.6/33.2、falcon42.2、qwen4k44.9、chunked-prefill46.9、qwen8k59.6、qwen16k73.1、starcoder82/83.8、qwen32k84、chunked-b8 84.7、gemma b16 89.3×2、qwen64k93、llama/70b 94～99.6。
- 关键结构：四类实现混用——自研 Stage4 SIMD/Cube `_gqa_dense_ws_kernel`（qwen3-30b decode cube split-K、gemma bs1 D256 cube PV 3 kernels、falcon等）、自研 rope kernel `_gqa_dense_rope_qk_kernel`、FP8 dequant prepass、公共 fused infer attention（prefill 与短批 decode）。
- 已否决（详见 REPORT 负结果）：D256 fused单内核24/170µs；内嵌跨核 barrier merge（qwen1k7.6 vs7.3，gemma96 vs93）；PV_COLLAPSE慢；gemma bs1 nk28慢；merge按D切分1/2/4档 5.0/4.79/5.28µs无收益；qwen4k bn256慢、qwen1k nk7/8慢、chunked1 nk4慢、gemma nk12/20/24无收益；decode BNSD/BSH/TND公共接口仍慢于自研（qwen1k 8.7～9.6 vs7.5）；gemma bs1公共算子100µs；falcon/starcoder BNSD仅快0.5µs但要转置K/V净亏；v2等接口无大收益；Hadamard无关。
- 最后冲刺备选（未合入）：cube split-K decode 的 K 加载 `l2_cache_ctrl="NOTALLOC_CLEAN"` 改为默认 0，探针（含profiler口径）qwen1k 8.65→7.29µs、qwen4k 12.90→11.95、qwen8k 18.41→17.50、chunked1 12.04→10.43µs，正确性一致；按用户最新“小优化只作最后冲刺”要求暂未合入。
- 复现：`/home/developer/gqadense-opt-20261221/` 的 `run_verify_round4.sh`、`run_r4_bench.sh`、`run_ab_r4_target.sh`；`debug_fp8.py` 手动 fp8 检查；探针脚本 `probe_*.py`；缓存 `tl_cache/`；备份 `backup_round3/`、`backup_20261225_round4/`、`ab_r4_target/`。

### 4.3 HadamardTransformFwdOp（MBU 98.76%，46ae457a；L2 口径告警）

- 文件与工作树：`TileOPs-hadamard-all-20261216`，分支 `candidate/hadamard-decode-fused-20261217`，最新 `d250b51c`；只改 `src/tileops/kernels/ascend/transform/hadamard.py`；`hadamard_fp16.py`（fp16/bf16 n4096 融合预填）、`hadamard_prefill8192.py`（bf16 n8192）、`hadamard_schedule.py` 已在此前候选提交里。
- 正确性：官方 Verify 7/7（`verify_basefirst`）；bf16/bf16 容差来自默认表（bf16 rtol=atol=1.6e-2，fp16 1e-3）；非2次幂换序后 5 个随机种子对参考 0 超差。
- 历史演进（详细见 memory `hadamard-fp16-hybrid-candidate-20261216.md`）：
  - H2 权重缓存 a12f1d5e、H3 base 布局 232e4048 已在正式基线；
  - fp16 prefill 融合（287→83µs）、持久化/8192预填/解码 SIMD/解码融合 tile_r4（6b56949f）：3+3 A/B 7例平均 55.37→76.44%；
  - 2026-12-25 第四轮 `6884d9d7`：新增 `_base_matrix_batched` 缓存小工作集预展开基矩阵，去掉每次调用的 `BroadcastTo` 内核（3.6µs）→ 7例平均78.40%，非2次幂35.1→20.2µs/MBU37.40→64.77；
  - 2026-12-25 追加 `d250b51c`：小规模非2次幂（m≤256且展开基矩阵≤4MiB）先 `bmm(cached expanded base, x)` 再 `matmul(flat,w)` → 7例平均**79.43%**、平均耗时**38.2µs**（3+3 A/B，基线55.63%→79.43%，+23.80点，约2.11×）；非2次幂18.6µs/MBU70.55%（+33.15点）；D轮79.52/79.37/79.40；分用例：8b prefill fp16/bf16 86.05/86.00%，8b decode 18.55%/3.5µs，70b prefill 87.28%，70b decode30.76%/4.2µs，head-dim176.82%，nonpow70.55%。
- 已否决：70B decode 切融合预填 tile2（4.7 vs4.51）；转换合并/展开（无收益）；非2次幂第二段块对角Cube（24.2 vs23.5）；非2次幂自写第一段持久化 GEMM（block_m128/256 37.5/32.9µs vs torch10.7）；`T.Pipelined`/`T.Stage` 双缓冲预填（48.7→94～95µs，慢2×）；L2 hints/蝶形探针等历史关闭；本轮再加融合第二趟蝶形+cast更慢（50.1 vs48.8µs）与 c_ub:2 编译器缺陷。
- **2026-12-25 阶段 1（候选 46ae457a，已达标；L2 口径告警）**：分支 `candidate/hadamard-fullduplex-20261225`，worktree `/home/developer/TileOPs-hadamard-fullduplex-20261225`，基于 d250b51c；改 `hadamard_fp16.py`/`hadamard_prefill8192.py`（a_l1/o_ub 双缓冲、c_ub 单缓冲 + 输出 `l2_cache_ctrl="NORMAL_RED"`，默认 mode4→mode3），新增 `hadamard_nonpow2.py` 并在 `hadamard.py` 接入 28 核持久化单内核双 Cube 融合（Stage1 转置布局 `[k,(r,a)]`，Stage2 80×80 块对角，成对交错流水，L0C 直写 GM，输出 NORMAL_RED）。
  - Gate1：官方 Verify 7/7；smoke 18 passed；schedule unittest 6 OK；non-pow2 5 随机种子 5/5（max_abs 0.03125）。
  - Gate2 3+3 A/B（15样本/轮）：正式基线 232e4048 7例平均 MBU 55.533→98.756%（80.56→29.59µs，-63.27%）；对照 d250b51c 78.663→98.707%（38.71→29.60µs）；non-pow2 18.68→14.38µs、MBU70.17→91.14%。
  - 负向/阻断：融合第二趟蝶形+转换更慢（50.1 vs48.8µs）已回退；`c_ub:2` 在 TileLang 0.1.15 下 rows≥1024 出现每8行第0行错误的代码生成缺陷，故 `c_ub` 保持1。L2 口径告警：预填充 MBU 129/129/115% 为输出写回进 L2 的缓存口径，写穿口径约80-90%，不能解读为超过1.6TB/s HBM。
  - 复现：`/home/developer/hadamard-decode-fused-20261217/run_ab_fullduplex_20261225.sh`、`analyze_ab_fullduplex.py`；报告 `reports/950pr-hadamard-fullduplex-20261225/`（20dd9fd）。
- 复现：`/home/developer/hadamard-decode-fused-20261217/` 下 `run_verify_basefirst.sh`、`run_ab_basefirst.sh`、`run_ab_batched.sh`、`probe_*.py`、`ab_batched/`、`ab_basefirst/`；缓存 `tl_cache/`；备份 `backup_batched_base/`、`backup_base_first/`、`backup_pipe/`。

### 4.4 MLAVarlenFwdOp（MFU 77.60%，426efb55）

- 候选工作树 `/home/developer/TileOPs-mlavarlen-20261221`，分支 `candidate/mlavarlen-20261221`，`src/tileops/kernels/ascend/attention/mla_varlen_fwd.py`。
- 正确性 4/4 verified。
- 演进：接手基线64.32%；`7245e6c9` 公共融合推理注意力 + q/k 拆分与 key_rope 展开→69.80%；`426efb55` 发现 `npu_fused_infer_attention_score` 支持 plain Q_D=K_D=192,V_D=128（不传 rope），q 已是 [T,H,192] 连续布局，仅构造 key_full；新增 `_build_key_full_kernel`（TileLang 56 AIV 常驻、显式 MTE2/V/MTE3 双缓冲：每 token 64通道 SIMD 拼 k_nope 128 + 广播 k_pe 64 → 192，写回）；ds8 预处理1.78ms vs PyTorch2.73ms 逐位一致；门控 heads=128且maxseq≥4096 或 heads=64且maxseq≥8192；等长 BSND，变长 TND。
- 结果（bench 15样本）：ds-bf16 24.02→19.22ms MFU60.98→76.19%；ds-fp16 23.07→19.89ms 63.48→73.64%；mixed 51.03→49.45ms 76.49→78.93%；kimi 18.71→17.93ms 78.24→81.64%；4例平均MFU 69.80→77.60%，平均29.21→26.62ms。
- 上限：库注意力本体84%～86% MFU；key_full 输出1.61GB、读+写约2.68GB，1.78ms≈94% HBM（非简单可省）；90%要求ds两例≤16.27ms，公开接口下不可达。未采用：v2/BNSD/TND等更慢或持平、rope路径更慢、键准备预取无收益等。建议停止。
- 报告 `/home/developer/mlavarlen-opt-20261221/REPORT.md`；探针 `probe_fusion_v3_20261225.py` 等。

### 4.5 TopKMaskFwdOp（MBU 65.83%，3c00210e）

- 候选工作树 `/home/developer/TileOPs-topkmask-20261221`，新增 `top_k_mask_coop.py`；分支 candidate/topkmask-20261221。
- 9/9 verified；最终 9例平均 MBU 40.74→65.83%，耗时53.9→32.9µs；gptoss b64 34.6µs/92.88%达标，llama b64 25.8µs/79.56%。
- 关键：vld2 DINTLV_B8 字节平面 key 变换 + 4组 chistv2 独立累加器（NA=4最优，NA8慢）；global(batch≤32)/pair(48..199,4 slab,伙伴半份直方图交换)/row(batch≥200) 三模式；NaN 映射：正NaN自然高字节FF，仅负NaN重定向；hybrid（pair56+global8）合并单 MixedKernel，MTE3_MTE2 事件在 pair 末行写出后预取 global X 与 slab2/3 写回重叠；独立工作区H1/H2必要；`__schedmode__(1)` 无收益去掉。
- 负结果：vscatter低字节compaction慢（b256 107→124），手动串行tail慢，8累加器慢，L2输出提示更慢，qwen hybrid rem16慢。
- 剩余上限：b1两例固定启动/单次跨核往返和小例限制，平均90%不可达；转 OpenTile IR 候选。
- 报告 `/home/developer/topkmask-opt-20261221/REPORT.md`；备份 `backup/final_hybrid/`、`verify_hybrid_final2`。

### 4.6 MoEPostPermuteFwdOp（MBU 21.27%，1f45d4dc）

- 候选工作树 `/home/developer/TileOPs-postperm-20261222`，只改 `src/tileops/kernels/ascend/moe/post_permute.py`。
- 9/9 verified；平均 MBU 19.31→20.72→21.27%（最终耗时4.63→3.91µs）；prefill-t512 fp16/bf16 5.3/5.5→3.4/3.1µs（MBU4.71/4.56→7.38/8.09%）；ds ~9.4µs/85.8%；小 decode 1.9-2.0µs。
- 关键：64通道 SIMD 归约 + 深度6路由 UB 环跨 token 预取、连续 token 区间批量搬运权重/输出；块内 token≥4 走 `_build_reduce_simd_batch`，小行数保留原路径；深度8无收益，ds批量/深环变慢。
- 上限：理论均值上限约23%～24%，小例启动地板；报告 `/home/developer/postperm-opt-20261222/REPORT.md`；备份 `backup_deep/`、`backup_batch2/`。

### 4.7 SSDRecurrentFwdOp（MBU 101.1%，73cd7122）

- 候选工作树 `/home/developer/TileOPs-ssdrec-20261221`，分支 candidate/ssdrec-20261221。
- 4/4 verified；state 回写 L2 驻留阈值32→64MiB：3轮15样本 A/B MBU 90.62→101.12%，延迟25.95→20.70µs（780m 69.1→48.5µs）；已达标，保持现状。
- 报告 `/home/developer/ssdrec-opt-20261221/REPORT.md`。

### 4.8 其他未达标早期算子（均建议随 OpenTile IR 切换，不再小修）

- **GemmFwdOp（60.9%，dafa5dab）**：28核调度候选；H1 L2提示、H2、H3路线实测无收益；小形状/尾块问题；无高把握大优化。
- **AmaxFwdOp（76.08%，ee1ad2f7，2026-12-25 阶段2）**：分支 `candidate/amax-2dsplit-20261225`，worktree `/home/developer/TileOPs-amax-2dsplit-20261225`（基于 aa50ca9f，仅改 `amax.py`）。long-seq/3d 两小形状改为单内核 56 核均衡分段 + 原生窄位宽 vmax + FFTS 硬件核间屏障（`asc_sync_inter_arrive("PIPE_MTE3",14)`/`asc_sync_inter_wait("PIPE_S",14)`，同 CANN dav-3510 `SyncAll<true>` AIV-only 路径）后 block0 SimtVF 收尾；hidden 改手动 `V_MTE2/MTE2_V/MTE3_V/V_MTE3` 双缓冲（rows=10，输入 `NOTALLOC_KEEP`）。
  - Gate1：官方 Verify 5/5；`-k amax` 25 passed；特殊值 50/50 PASS（5配置×10模式，NaN/±Inf/±0 等）。
  - Gate2 3+3 A/B：正式 232e4048 平均 MBU 66.702→76.080%（19.61→18.12µs，-7.61%）；对照 aa50ca9f 69.954→75.848%（18.96→18.12µs）；long-seq 7.37→5.20µs（35.57→50.37%），3d 6.86→4.99µs（38.20→52.55%），hidden fp16 11.85→11.76µs、bf16 11.88→11.95µs（噪声内），mlp 99.38%。
  - 未达 88%～91% 原因（硬件地板证据）：同协议纯拷贝地板探针 4MiB 需 4.0～4.1µs（理论2.62+固定1.3～1.4µs），已高于计划给小形状的3.5～3.9µs；hidden 也处于 16MiB/1.6TB/s+固定≈11.7µs 地板。已否决：同地址原子计数收尾14.3µs、两kernel split5.7µs、行块无跨核同步9.4/6.0µs。
  - 复现：`/home/developer/amax-2dsplit-20261225/` 下 `run_verify.sh`、`run_ab_amax.sh`、`analyze_ab_amax.py`、`check_amax_special.py`；报告 `reports/950pr-amax-2dsplit-20261225/`（346f1fd）；`evidence/` 有 copyfloor/分块/原子等探针日志。
- **DeltaNetRecurrentFwdOp（56.7%，34d5bea9）**：全头/小头SIMD及持久化网格；大batch 91%～95%，小batch几微秒启动受限；早先单launch/三内核/映射等多数关闭；小形状专门调度空间有限。
- **GLAChunkBwdOp（7.4%）**：串行链长、小矩阵效率低、中间流量大；BMM/尾块/扫描原语路线均已试无收益；需要新算法/数据流。
- **RMSNormFwdOp（106.1%）**：并行块64→56已达标；CANNBench提交得分82.7350、20/20通过；已到带宽地板不再改。
- **MoEGroupedGemmFwdOp（95.4%）**：已达标；前沿记录见 memory `moegrouped-wide-l2-candidate-20261218.md`、`moe-grouped-*`；无需继续。

### 4.9 FusedMoE / FusedMoEExperts（已移出范围）

- 用户 2026-12-24 明确不再管（已有人达标）。此前参考源码在 `advanced_compiler_agent` PR #53（`origin/pr-53`，提交 `3ba54eba` 源码 + `0626e3e` perf）：Experts 91.17%、Fwd 90.10%（开发口径），依赖公开 TileLang 0.1.15 + `tests/moe_ring/` 临时 PYTHONPATH 覆盖 `ascend/pipeline.py` 的 86 行 MoE Ring 流水扩展（不改 site-packages），多种形状专用路径（single_token/decode列融合/热点冷专家复用/prefill order/ring）；细节见 memory `fusedmoe-target-pr53-20261224.md`。

## 5. 关键经验与避坑清单

1. **先确认官方口径与可复现**：MFU/MBU 公式、用例集合、flush/FFTS 并集、等权算术平均；不要把 bench 的 `ratio=max(MFU,MBU)` 当纯 MBU（GQADense 曾混用，已修正）。
2. **公共库/形状专用路径是允许且高效的**：用户明确“只要能达标且别人可以复刻，就不择手段”，可用公开 torch_npu 接口、形状专用快路径，但汇报要说明开发口径/正式口径与依赖；优先验证公共接口的布局/参数（如 fia v1/v2、TND/BSND/BNSD、prompt/fusion v3 在950支持情况）。
3. **小优化不用于接近达标**：当前新规——先找大优化或工具链级改动；没有大优化且差距大就放弃；小优化只留最后冲刺（例如已记录的 GQADense K 加载 L2 改默认备选）。
4. **同步/流水坑**：TileLang `T.Pipelined`/`T.Stage` 在 MixedKernel 上并不自动变快，Hadamard 预填甚至慢2×；需实测；手动 event flags 参考 MLA `_build_key_full_kernel`；`T.SimtVF`/`T.SimdVF` 减少内核启动、SIMD 64通道；UB 容量/对齐和 L0A/L0B/L0C 容量要逐项算；跨步 T.copy 直接读 BSHD 是 QSA 最大收益之一。
5. **设备与并发纪律**：guard 必须包住整个 NPU 进程；不要在 guarded NPU 任务运行时编译/导入 TileLang；进程用 TaskStop 只停自己；不要用 `npu-smi set`；设备异常先查 health/guard。
6. **飞书脚本**：用系统 `python3`（有 requests），app secret 不打印；append 文本块用 `block_type` 对应字段（heading2=block_type4，heading3=5，bullet=12；曾因 heading4/block_type4 字段不匹配报 invalid param）；每次更新前备份 before/after JSON，更新后核对文字。
7. **文件/目录备份**：工作树保留原处，不删候选分支；改动前 `backup_*`；归档 `/home/developer/tileir-switch-backup-20261225`；不要把 agent 过程规则提交到团队交接仓/只算子交付物进 GitHub repo 的规则仍适用（本 handoff 文档为交接说明，位于根目录）。

## 6. 建议接手动作

1. 等 OpenTile IR 同步仓库/地址出来后，拉取并按其流程为转路线的算子（Gemm、Amax、DeltaNet、QSA、GLA、MoEPostPermute、TopKMask，以及 MLA、GQADense 等）做切换；Hadamard 新候选 46ae457a 已按官方 MBU 达标（L2口径告警，写穿约80-90%），Amax ee1ad2f7 提升至76.08%但受4MiB纯拷贝地板4.0-4.1µs限制未达88-91；旧候选代码和结果已全部保留在本地工作树、归档、个人交接仓及飞书文档。
2. 如果用户要求继续大优化/工具链改造，先从大杠杆入手（例如新的 attention/decode 架构或 OpenTile IR 编译器能力），不要恢复 GQADense/MLA 的微调循环或 Amax 小形状微调；GQADense 最后冲刺时才考虑 K 加载 L2 改默认等已测备选。
3. 任何新候选：先备份→改候选工作树→官方 Verify（记得 run-dir 新建、guard 包装）→3+3 A/B→更新 REPORT/飞书算子文档+总体表→commit 候选分支并保留本地归档；全程不要动正式分支 `232e4048`。

—— 交接人：王忆康名下的优化 Agent（会话 ID `74dea1d2-864d-45f9-b3ce-331d0414ce92`），2026-12-25。