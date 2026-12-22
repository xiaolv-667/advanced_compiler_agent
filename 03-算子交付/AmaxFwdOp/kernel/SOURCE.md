# kernel 来源

- 取自 TileOPs ascend950 内核；kernel commit：`232e4048`。
- 2026-12-22 本地二次优化（均衡行区间调度 + 输出片上累加单次写回，记录见 `../perf/opt_log.md` 第 4 节；原始文件备份在 `history_version/amax.py`）。
- 本目录收录文件（优化后 SHA256）：
  - `reduction/amax.py` (SHA256 `d90502889a9542d91593bcf90e52287e34e9e1f4b2531d3dcb1d5a47c574caf2`)
  - 优化前：`reduction/amax.py` SHA256 `e47c4db9b0ef695c99f95e4c7d56b03c0ea490433437debb86538b96de903bff`（见 `history_version/amax.py`）

代表性能与正确性证据见 `../perf/`、`../precision/`。本轮本地实测 MBU 算术平均 66.667%→68.405%（+1.74 点），并实测确认本机地板下 90% 目标不可达（见 opt_log §4）。
