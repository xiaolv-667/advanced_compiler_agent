# tests

正确性用例取自 `TileOPs-ascend950/tests/ops/test_selective_scan.py`（23 例）。

```bash
python -m pytest tests/ops/test_selective_scan.py -q --tileops-device npu
```

benchmark 见 `benchmark/`。
