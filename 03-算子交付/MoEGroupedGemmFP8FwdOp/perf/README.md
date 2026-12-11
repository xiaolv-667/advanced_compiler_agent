# 性能采集

- `run.sh`：新仓 14 个正式用例，旧 NPU baseline 与公开 C12 Op 使用相同输入，
  各预热 3 次、冷缓存测量 15 次，报告中位数和波动范围。
- `hbm.sh`：基线和 C12 的实际 HBM 计数采集；每组最多 5 个窗口，
  取按时间顺序遇到的前 3 个合格窗口的中位数。
- `baseline_kernel.py`：旧仓初始实现的原样快照，仅用于性能对照，不注册到公开 Op。
- `analyze_hbm.py`：使用此前已核实的 HBM 计数单位与解析方法；原始计数异常不补值。

本次按负责人要求不运行数值验证。时延与 HBM replay 分别采样，不能混合相除。

```bash
MOE_FP8_DEVICE=1 bash perf/run.sh /home/db/moe-fp8-replay/perf-01
bash perf/hbm.sh /home/db/moe-fp8-replay/hbm-01
```

上述入口从独立验收包目录执行。脚本复用现有 `/home/db/tileops-env/activate.sh`
与本站预约程序，读取本 worktree 的 `src` 和 Workload；不安装或更改共享环境。
时延脚本默认物理卡 1，可通过 `MOE_FP8_DEVICE` 选择 0～3 中的健康卡；
HBM 脚本只选择此前验证过计数格式的物理卡 1。设备不健康时预约程序拒绝执行。

使用平台默认时钟和共享环境授权。本入口不声明执行了独占锁频的正式验收协议。
全部输出必须指定到框架外的新目录。完整环境、实际设备、哈希与采样结果随报告保存。
