# 正确性用例

- 用例：bench 10/10 verified；官方 pytest 入口受 torch_npu 复数 randn/isclose 限制，验证 shim 11 passed（complex64）
- 复现：`python <workspace>/ascend950-eval/tools/…（验证 shim）；或 bench5 --ops FFTC2CFwdOp`
