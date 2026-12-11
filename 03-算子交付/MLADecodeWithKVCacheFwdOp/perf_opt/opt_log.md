# MLADecodeWithKVCacheFwdOp 迁移与优化记录

## 本次范围

将已经选定的 Ascend 950 C101 实现接入新仓的公开 Op。Attention 在新仓分类为 other，MFU 目标为 90%。本次不改共享测速器，不重新开展候选内核搜索。

## C101 保留的优化

1. D=512、PE=64 且 KV 长度按 128 对齐时，直接读取 Q 和 Q_PE，减少查询拼接/布局转换。
2. 使用 128-key tile，并按 batch、头数和 28 Cube 的 wave 数选择 split-K；小 batch 限制 split 数，降低 partial 写回与归约开销。
3. jobs 足够覆盖 Cube 时采用单 split 并直接输出，去除 FP32 partial 与独立 merge。
4. 大 batch、N≤8192 的单 split 路径采用 persistent 调度，复用查询和片上状态。
5. 根据输出行数选择按头或 8-head tiled merge，提高 Vector 的工作量分配。
6. 保留 grouped KV、尾块、PE=0、空 KV 和 strided 输入路径。FP32 softmax 状态与累加方式不变。

历史 26 项同条件对照的加速比几何平均为 2.5974×。按新仓含 softmax 的 FLOPs 公式重算，baseline/C101 的平均 MFU 为 20.45%/48.83%；有效 IO MBU 为 23.83%/57.08%。完整原始样本见 ../perf/historical_samples.jsonl。

## 新仓验证与测量

生产计算函数未改变，接口层改为继承 MLADecodeFwdInterface，并走新仓公开 Op 的 backend dispatch。NPU 正确性使用新仓 workload 的 FP32 参考和既有容差，不放宽数值策略。

GPU–NPU 精度按用户 2026-12-10 指令不运行。性能参考使用官方 H200 nightly，保留其源 commit、环境与原始字段。

本机没有经过验证的锁频命令/配置，不能产生 ascend950-profiler-locked-v1 的正式性能验收。历史数据沿用原协议身份，不改写成新仓正式结果。

## 后续优化方向

小 batch 的 Cube 并行度、split/merge 固定开销仍占主要比例；H=64 的低算术强度限制峰值 MFU。长上下文需进一步核对 KV 重读、片上复用和 Vector/Cube 等待时间。先补齐站点锁频与正式测量条件，再依据 profiler 重新选择候选。
