# tests

`test_fused_moe_experts.py` 与 `TileOPs-ascend950/tests/ops/test_fused_moe_experts.py` 一致。两轮均由 `benchmarks.ascend.runner.benchmark_case` 调用 workload 的 Verify 检查全部 11 个用例。每个输出都经过检查，详情见 [R35 复测记录](../perf/r35.jsonl)。

## 复现两个算子的开发实测

在仓库根目录执行。先加载项目的 950PR 环境，确认单卡健康且空闲。设备为 Ascend950PR_9579，驱动 25.7.rc1.10，CANN 及各组件 9.2.0，Python 3.12.9，torch 2.13.0+cpu，torch-npu 2.13.0rc1，公开版 TileLang 0.1.15。使用已注册 Ascend 后端的项目环境。实测不依赖历史补丁 `6375d2b`。

```bash
set -eo pipefail
T="$PWD/03-算子交付/FusedMoEExpertsFwdOp/tests"
D="$(mktemp -d)"
echo "$D"
python "$T/prepare_r34.py" "$D/TileOPs"
python "$T/moe_ring/install.py" "$D/overlay"
export PYTHONPATH="$D/overlay:$D/TileOPs/src:$D/TileOPs:${PYTHONPATH:-}"
export TILELANG_CACHE_DIR="$D/tlcache"
export ASCEND_NPU_ARCH=dav-3510 OMP_NUM_THREADS=4
python "$T/moe_ring/check_contract.py" "$D/TileOPs"
python "$T/moe_ring/smoke.py" "$D/TileOPs"
python "$T/moe.py" --root "$D/TileOPs" --op both --all --out "$D/run"
```

`prepare_r34.py` 只写新副本，核对两个算子的共享文件及完整运行树指纹。若当前主分支已变化，使用 `--base` 指向提交 `479b66f5` 的 `TileOPs-ascend950` 目录。仅复测 Experts 用 `--op experts --all`。请在独立 shell 中执行，退出即可恢复原加载路径。

编译扩展只为带 `tl.moe_ring` 标记的混合内核保留 Cube / Vector 同步边界。安装脚本核对原始 pipeline 文件，只写临时目录。`check_contract.py` 检查缺失同步以及无标记函数，`smoke.py` 检查均匀和集中路由。若缺少扩展，部分形状会走其他路径，不能据此复现所报成绩。

检查 `$D/run/environment.json` 中的 `scoped_mix=true`、源码及脚本指纹，再查看 `results.jsonl` 和 `summary.json`。每次用新的输出目录。复测时使用同一份快照，不从多轮中逐例挑选最优值。开发测试未锁频，宿主机独占状态未确认，正式验收需按站点规范另跑。
