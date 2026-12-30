# GQADenseWithLSEFwdOp 回归测试

在配置好 CANN、TileLang 和 torch_npu 的 Ascend 950PR 环境运行。先独占预约一张健康且空闲的卡，只将该卡映射为逻辑设备 0。以下命令从仓库根目录开始。

```bash
cd TileOPs-ascend950
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -p tileops.ascend --tileops-target builtin tests/ops/test_gqa.py -k dense_with_lse --tileops-device=npu -q
python ../03-算子交付/GQADenseWithLSEFwdOp/tests/check_extra.py
```

2026-12-22 仓库测试通过 14 项，其中包括 6 个正式用例。补充检查通过 41 项，使用 TestBase 核对注意力输出和 LSE。上面的回放脚本按当时的种子和形状重建输入，覆盖小批量、单 KV 头、非因果、非等长、尾块和自定义缩放。形状、正式用例种子及 15 次计时原始记录见 [实验数据](../perf/kda_950pr_20261222.json)。独立 GPU 对照待补。
