# KDA 性能复现

加载站点的 Python/CANN 环境后，设置 `TILEOPS_PHYSICAL_DEVICE` 为健康的 0～3 号卡，
执行本目录的 `run.sh`。脚本使用每卡预约锁，启动前检查健康状态及利用率为零。
用户确认卡上没有其他活动任务；已有空闲上下文保留在环境记录中。
输出位于 `KDA_RESULTS_ROOT` 指定目录，默认 `/tmp/kda-fwd-results`。

```bash
export TILEOPS_PHYSICAL_DEVICE=1
bash run.sh --timer event
```

## 本次协议

用户确认卡上没有其他活动任务，并授权不锁频。本次使用
`kda-event-reserved-default-clock-v1`，与新仓锁频正式协议分别命名。
新仓公共计时器、profile 解析器保持不变；只在独立运行进程内将共享锁路径映射到实际物理卡。
频率采样器读取两个组件的额定/当前频率，不执行频率设置。
守护脚本记录 DSMI PROCESS_PID=8 和 PROCESS_CONTAINER_PID=10，分别对应
宿主机与容器 PID。现有进程记录不单独作为忙碌依据；设备健康检查和预约锁持续生效。

- 新仓完整 28 项，迁入的原始 NPU baseline 与 C13b 使用同一组输入。
- 原始 baseline 是旧仓迁入的比较实现；新仓迁移前没有注册 KDA NPU 内核。
- 两版均通过相同的 KDAFwdOp 包装层计时；比较用子类仅替换 baseline 内核。
- 3 次预热、15 次 NPU 事件采样，每次采样前进行 1 GiB cache eviction。
- 记录完整调用的 NPU stream 事件跨度，包含发射间隙；保留原始值、均值、中位数及波动范围。
- 验收包展示中位数；整体性能按总 FLOPs/总耗时计算，不平均百分比。
- 本次不运行新的正确性/精度测试，性能测量不能代替正确性结论。
- `--timer profiler` 保留公共 FFTS 计时路径，缺少设备记录时返回失败。
- 本次 profiler 未产出设备时序数据，因此显式使用 `--timer event`，不启用静默回退。
- 官方 H200 为 device-busy 口径，与本次事件跨度分别标注。

## 指标

FLOPs 来自新仓 `KDAFwdOp.eval_roofline()`。没有现成的 950PR MFU/MBU 输出，
因此复用此前公式：MFU = F/(P*t)，有效 MBU = D/(W*t)。
P = 28*8192*1.65GHz = 378.4704 TFLOP/s；W = 1.6 TB/s。
两项沿用历史硬件模型，其中带宽是乐观参考，未做持续带宽标定。
D 为设备输入和输出各一次，不含 CPU offsets 副本及中间 workspace。
有效 MBU 不代表 profiler 测得的物理 HBM 总线利用率。

## 官方 H200 参考

`h200_official.json` 保存官方 nightly 的 KDA 逐项属性、来源提交和元数据链接。
28 个正式用例中匹配到 27 项；`kda-tp1-4x1024-float16` 无本次官方结果。
raw-gate 的 A_log 在本仓由 optional 条件生成，在官方新版 workload 中显式列出，
实际形状与 FP32 dtype 一致。两边输入随机值未经逐张量核对，公开结果仅作为性能参考。

## 历史记录

`historical_records.jsonl` 是旧仓原始 baseline/C13b 共 114 条记录的快照。
它保留原始 15 次样本、源文件和 profiler 哈希，用于历史对照。
