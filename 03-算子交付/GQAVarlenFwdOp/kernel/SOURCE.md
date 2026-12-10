# kernel 来源

- 取自 **TileOPs-ascend950**（yyttt6/TileOPs ascend950）的 950PR kernel 实现。
- kernel commit：`<待填>`
- 本目录收录的文件：

- `attention/gqa_varlen_v21.py`
- `attention/gqa_varlen_v16_overlap.py`
- `attention/gqa_varlen_v5.py`
- `attention/nsa_common.py`

## 默认实现（路由）

见各文件内的注册表 / env 门；本算子的代表用例与吞吐数据见 `../perf/perf.json`。
