# 正确性用例

- 用例：tests/ops/test_fused_topk_ascend.py（29 passed）；bench 17/17 verified
- 复现：`pytest tests/ops/test_fused_topk_ascend.py --tileops-device=npu -q`
