# 正确性用例

- 用例：`tests/ops/test_gla.py（test_gla_fwd 15 passed）`
- 复现：`pytest tests/ops/test_gla.py --tileops-device=npu -q -k test_gla_fwd`
- 本机结果：全部通过（见 MANIFEST.correctness）。
