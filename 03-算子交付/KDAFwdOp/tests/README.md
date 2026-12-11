# KDA 正确性用例

`test_kda.py` 是本次新仓 KDA 测试文件的源码快照。生产测试入口位于
`TileOPs-ascend950/tests/ops/test_kda.py`，由该项目的 pytest 配置管理设备和 fixture。

本次用户明确不要求重新运行正确性、精度和同输入 GPU–NPU 对照。
`result.json` 如实记录 `not_run`；旧仓的 82/82 通过记录不作为本次测试结果。

未来复核时，加载站点环境并预约健康卡，在 `TileOPs-ascend950` 下执行：

```bash
python -m pytest tests/ops/test_kda.py --tileops-device npu -q
```

所有输出均需验证，包括输入 dtype 的 `o` 和 FP32 `final_state`。
