# 正确性用例

- 用例：`tests/ops/test_sampling.py（sampling_from_probs + speculative 10 passed）`
- 复现：`pytest tests/ops/test_sampling.py --tileops-device=npu -q -k 'sampling_from_probs or speculative'`
- 本机结果：全部通过（见 MANIFEST.correctness）。
