# tests

已从交付仓拷贝 `test_fused_moe_shared_expert.py`；**尚未执行**。

## 在验收仓树里的运行方式

本测试用 fork 的 harness（`tileops.device` / `tileops.workloads` / 顶层 `workloads`），
交付仓 `TileOPs-ascend950` 未 vendor 这些模块。因此在验收仓树里运行会**干净跳过**（skip，不是失败）：

```bash
cd TileOPs-ascend950 && PYTHONPATH=$PWD/src python -m pytest ../03-算子交付/<Op>/tests/ -q
# -> 1 skipped
```

测试的真实执行证据在 fork 内（见 MANIFEST 的 `correctness.detail`，例：`tests/ops/test_*.py: N passed`）。
