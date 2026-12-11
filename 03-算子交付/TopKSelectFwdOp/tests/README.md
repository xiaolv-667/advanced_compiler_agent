# tests

正确性用例取自 `TileOPs-ascend950/tests/ops/test_topk_select_ascend.py`（4 例）。

```bash
python -m pytest tests/ops/test_topk_select_ascend.py -q --tileops-device npu
```

benchmark 见 `benchmark/`。
