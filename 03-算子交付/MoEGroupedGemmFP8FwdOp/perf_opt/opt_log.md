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
