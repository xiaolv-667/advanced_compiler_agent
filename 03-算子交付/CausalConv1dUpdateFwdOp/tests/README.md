# tests

正确性用例取自 `TileOPs-ascend950/tests/ops/test_causal_conv1d.py`（21 例）。

```bash
python -m pytest tests/ops/test_causal_conv1d.py -q --tileops-device npu
```

benchmark 见 `benchmark/`。
