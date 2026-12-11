# 正确性用例

- 用例：`tests/ops/test_nsa_ascend.py` → 34 passed（2026-12-10 实测）；bench 10/10 verified（11-26）。
- 复现：`pytest tests/ops/test_nsa_ascend.py --tileops-device=npu -q`
