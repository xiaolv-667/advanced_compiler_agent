# Conv2dFwdOp · Ascend 950PR

负责人：liqianrui。类别：cv；目标 MFU >80%。源码位于本仓 TileOPs-ascend950/src/tileops/kernels/ascend/convolution。

## 环境与调用

在仓库根目录执行：

```bash
source 03-算子交付/Conv2dFwdOp/env.sh
python -c "from tileops.convolution import Conv2dFwdOp; print(Conv2dFwdOp())"
```

默认复用 /home/db/tileops-env/activate.sh；可用 CONV2D_SITE_ENV 指定等价站点环境。
环境只在当前进程设置 PYTHONPATH，不修改共享 Python 安装。默认使用已配置的 0 号卡。
站点 guard 负责预约；本次用户明确允许共享卡，结果保留占用快照，不声明独占或锁频。

## 复现

```bash
source 03-算子交付/Conv2dFwdOp/env.sh
python /home/db/tileops-env/bin/npu_guard.py run --owner liqianrui/conv2d-check --wait 600 --timeout 1800 -- python -m pytest 03-算子交付/Conv2dFwdOp/tests -q
bash 03-算子交付/Conv2dFwdOp/precision/run.sh
bash 03-算子交付/Conv2dFwdOp/perf/run.sh /home/db/conv2d-newrepo-results/<唯一运行目录>
python 04-一键验收/check_manifest.py Conv2dFwdOp
```

perf/run.sh 在成功后写入 perf/result.json。原始逐次数据及 profiling 在指定运行目录中。
生产路径选择 027b＋030；perf 同时测量旧成果保留的原始 950 实现。
两者都通过同一个新仓公开 Op，计时包括每次调用的权重打包、展开、卷积和输出处理。

## 本次验收范围

按用户补充，GPU–NPU 同输入正确性和精度比较不执行；NPU 结果以独立 CPU FP32 卷积、转回目标 dtype 的结果验证。
精度沿用已有 Conv2d 的 atol/rtol 与平方能量误差约束，三次结果取最差。
GPU 性能引用 Tile-AI 官方 H200 nightly，匹配 shape、dtype、bias、stride、padding、dilation、groups。
公开结果不含本次随机输入，报告不声明同输入复测；27/31 用例有数据，其余明确留空。

来源和版本见 kernel/SOURCE.md；性能公式、结论及证据见 验收报告.md。

设备 profiling 当前返回 drvHdcSessionConnect ret=35，正式净设备计时待补。参考复测命令在 perf/run.sh 的运行目录参数后加 --timer event；该结果包含设备流中的主机提交间隙，不能与 H200 CUPTI device_busy 时间用于正式持平判定。未自动降级计时器。
