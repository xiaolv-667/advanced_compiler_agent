# kernel 来源

- 取自 TileOPs ascend950 内核候选 commit：`6b56949f`（正式基线 `232e4048`）。
- 2026-12-22 复跑团队优化经验后的本地优化（L2 缓存提示 `NOTALLOC_KEEP` / `WBH_FV` + `prefill8192 tile_r=2`，记录见 `../perf/opt_log.md` 第 11 节；原始文件备份在 `history_version/`）。
- 本目录收录文件（优化后 SHA256）：
  - `transform/hadamard.py` (SHA256 `cd54d21415a495448c456475ce320901976ff3be674c1a2f2b3b7947bd1ffb57`)
  - `transform/hadamard_fp16.py` (SHA256 `bfde4d99e7e52160049d71aeec478b96ac0fac4304e28d8573f1637a65eaf6a2`)
  - `transform/hadamard_prefill8192.py` (SHA256 `f07d24592ae20c42eadc3d64d60f92062f543afab7624dd2ef6bd7f3c3a31b9d`)
  - `transform/hadamard_schedule.py` (SHA256 `b38cdb800d80ee6ccb8309f0f914afc175645afbd71683d2ce313bdaf862b9da`，未改)
- 优化前（交付时）SHA256 见 `history_version/`：`hadamard.py 49364391…`、`hadamard_fp16.py ed5c0fc8…`、`hadamard_prefill8192.py a84220a7…`。
- 测试同步更新：`tests/test_hadamard_schedule.py` (SHA256 `9628ef6c697afe33f260275e4ccbb56a440691121287440057131faeae95b8be`)。

代表性能与正确性证据见 `../perf/`、`../precision/`。本轮性能为本地无锁频实测（7 例算术平均 MBU 76.940%→94.376%），正式冻结留痕见 `../perf/`。
