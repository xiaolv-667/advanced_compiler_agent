# NPU 正确性验证

从本算子交付目录执行：

    TILEOPS_PHYSICAL_DEVICE=1 bash tests/run.sh /home/db/mla_decode_recheck

默认加载 /home/db/tileops-env/activate.sh，也可设置 MLA_ENV_SCRIPT。输出目录必须在仓库之外，包含 JIT/pytest 缓存、guard 日志、manifest 结果及边界测试 JUnit。

tests/npu_guard.py 使用本机既有的 DSMI 查询与跨任务共享锁，只允许用户指定的物理 0–3 号卡，要求启动前健康且空闲。host PID 到容器 PID 的映射来自 npu-smi；标为 <INVALID> 且容器内已无进程的残留项单独记录，不视作运行任务。正确性入口使用 --record-conflicts：启动后若有锁外任务进入，记录并发并继续数值校验；设备告警仍中止。此模式不用于性能测量。

验证分两部分：全部 26 个 Manifest shape/dtype 用例，对 C101 与 baseline 分别校验；18 个边界和 8 个 strided public Op 用例。参考计算与容差来自 workloads.attention.mla，不另写参考或放宽容差。

正式性能另由 ../perf/run.sh 执行，需要站点提供经过验证的物理 0 号卡锁频配置（MLA_CLOCK_CONFIG）和峰值 HBM 字节/秒（MLA_HBM_BPS）。脚本完成三轮后在仓外输出 summary.json；冻结交付数据由复核后归档。GPU–NPU 跨设备精度按用户指令不执行，状态见 ../precision/result.json。
