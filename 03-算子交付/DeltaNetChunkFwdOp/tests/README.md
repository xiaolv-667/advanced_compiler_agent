# tests

正确性用例取自 `TileOPs-ascend950/tests/ops/test_deltanet_ascend.py`（11 例）。

```bash
python -m pytest tests/ops/test_deltanet_ascend.py -q --tileops-device npu
```

benchmark 见 `benchmark/`。
