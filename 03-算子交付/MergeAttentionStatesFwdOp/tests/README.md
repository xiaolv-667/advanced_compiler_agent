# tests

正确性用例取自 `TileOPs-ascend950/tests/ops/test_merge_attention_states.py`（13 例）。

```bash
python -m pytest tests/ops/test_merge_attention_states.py -q --tileops-device npu
```

benchmark 见 `benchmark/`。
