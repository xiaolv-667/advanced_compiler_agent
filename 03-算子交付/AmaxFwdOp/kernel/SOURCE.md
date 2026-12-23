# kernel 来源

- 取自 TileOPs ascend950 内核；kernel commit：`232e4048`。
- 2026-12-22 本地二次优化（均衡行区间调度 + 输出片上累加单次写回，记录见 `../perf/opt_log.md` 第 4 节；原始文件备份在 `history_version/amax.py`）。
- 本目录收录文件（优化后 SHA256）：
  - `reduction/amax.py` (SHA256 `93b55bb3c25f23b5cdd1efa87dd34a648d28b00dd6759699f2b902975953a255`)
  - 优化前：`reduction/amax.py` SHA256 `e47c4db9b0ef695c99f95e4c7d56b03c0ea490433437debb86538b96de903bff`（见 `history_version/amax.py`）

代表性能与正确性证据见 `../perf/`、`../precision/`。本轮本地实测 MBU 算术平均 66.667%→**79.498%**（+12.83 点）：主循环原生 fp16/bf16/fp32 `vmax` + 末尾一次 ordered-key 解码（NaN/±inf/±0/次正规数 405 项边界测试全通过）、hidden/mlp 均衡行调度 + 片上输出累加（hidden 自动 stages=3、主路径块数上限实测最优 52；3d-multidim edge 均衡行区间 56 块 4 槽全驻留 UB，最慢核 3 行=96 KB）、long-seq 32 块 32 KB 列分块 4 槽全驻留 UB 静态展开、两个小输出用例以 64 B 步长 padded 输出返回 strided view（非连续，见 opt_log §5–§10）。90% 目标在本机实测地板上不可达（约 80.4% 上限，见 opt_log §4/§6/§8/§9/§10 与 `优化说明_专家咨询.md`）。
