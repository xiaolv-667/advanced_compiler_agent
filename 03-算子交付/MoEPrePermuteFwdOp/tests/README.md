# 正确性用例

- 用例：tests/ops/test_moe_pre_permute_ascend.py（28 passed）；bench 7/7 verified
- 复现：`pytest tests/ops/test_moe_pre_permute_ascend.py --tileops-device=npu -q`
