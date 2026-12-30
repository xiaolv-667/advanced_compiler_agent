# NSATopKVarlenFwdOp 验证

2026-12-22 在 Ascend 950PR 上对基线 dd133fc7 替换优化内核后验证，10 个公开用例均通过。另有 12 项偏斜长度和同分边界检查通过，覆盖 FP16 和 BF16。

在配置好 Ascend 环境的 TileOPs-ascend950 目录运行以下测试，当次通过 31 项。

```bash
python -m pytest -p tileops.ascend --tileops-target builtin tests/ops/test_nsa_ascend.py --tileops-device=npu -q -x
```
