# Kernel 来源

- 算子：`SSDStatePassingFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 交付快照 kernel commit：`4230fb7`（`scans.py` / `chunks.py`）
- **2026-12-22 ~ 12-24 优化增量（fanfangfei）**：新增下列 11 个文件；`scans.py`、`chunks.py` 未改

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/mamba/scans.py` | `src/tileops/kernels/ascend/mamba/scans.py` | `8429980055983c7a8efb0a0816b8dedf2abd659230565144e7f3925546743d4d` |
| `kernel/mamba/chunks.py` | `src/tileops/kernels/ascend/mamba/chunks.py` | `26f35d40c1da23f7d35dc653cb3be292951813417433a91e9768f016a6e11fc7` |
| `kernel/mamba/ssd_passing_route.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_route.py` | `220b80dc9331529efa114cebf79a8f3b82480ad7a302123efe2350782900527a` |
| `kernel/mamba/ssd_passing_simd.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_simd.py` | `593ea9b72115c4fe4e9c0be9c033456e26b3e6f6d3b38fef16bd7d36ec922dbf` |
| `kernel/mamba/ssd_passing_tuned.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_tuned.py` | `8ebe6e81c23539ddbd122265a88fbc07e7b5fc3d871f796e0b7c1a32e05c4d04` |
| `kernel/mamba/ssd_passing_simd_l2.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_simd_l2.py` | `cb1fd6c27f16b797e6e322c35c88a6b2626c48a922fe194e6aa4ccab9a920154` |
| `kernel/mamba/ssd_passing_l2.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_l2.py` | `7cd99d9fd003cb45b7aeee1a2cea6c140346df4d775d2fd62c5312af09bdf909` |
| `kernel/mamba/ssd_passing_simd_mh_l2.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_simd_mh_l2.py` | `5cb1ad7f91dbc233fc4a80819ea11f9319c6082fa7305d08145cf9bb6de0ee30` |
| `kernel/mamba/ssd_passing_tuned_l2.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_tuned_l2.py` | `9dbbe25fc3678c306c18d485950fda2296279be47cd70f27553dc33b6a42d364` |
| `kernel/mamba/ssd_passing_simd_l2ld.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_simd_l2ld.py` | `e5bf00eb215e3ead6e811ea7754db69a5945d59a547d422ae5a7dfc25a05d837` |
| `kernel/mamba/ssd_passing_simd_mh_l2ld.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_simd_mh_l2ld.py` | `e5d5cc0f3aa5150f71511f4945ee5efe223d5e8118a0e6b92ef5a357293d5296` |
| `kernel/mamba/ssd_passing_tuned_l2ld.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_tuned_l2ld.py` | `368dceb9e8077a920f224d60880fc9cb782cebcb64da6fd36ebd5e608fce5c06` |
| `kernel/mamba/ssd_passing_l2ld.py` | `src/tileops/kernels/ascend/mamba/ssd_passing_l2ld.py` | `7949a9b78acb945d3e7088b35c357545b279c1c6fbaad40bdffdffeea242208d` |

## 启用方式（门控，落点 `src/tileops/kernels/ascend/__init__.py` 末尾）

| env | 默认 | 作用 |
|---|---|---|
| `TILEOPS_SSD_PASSING_ROUTE` | 1 | `ssd_passing_route`：`chunks≤16` → `ssd_passing_simd`（1p3b 32 blocks×2 works），2p7b → `ssd_passing_tuned`（tile=512, depth=32, blocks=40）|
| `TILEOPS_SSD_L2` | 1 | `ssd_passing_l2` + `ssd_passing_simd_l2`：simd 分支 Y/Final 的 store `l2_cache_ctrl` 4→0；**只放行 `dtype==float32`**（flat）|
| `TILEOPS_SSD_L2_MH` | 1 | `ssd_passing_simd_mh_l2`：1p3b 的 work 由 1 head×128 列 → **2 head×256 列**（64 heads→32 works，fast_exp 内嵌）|
| `TILEOPS_SSD_L2_TUNED` | 1 | `ssd_passing_tuned_l2`：2p7b 的 tuned 路径 Y/Final store 8→0 |
| `TILEOPS_SSD_LOAD` | 1 | `ssd_passing_l2ld`：X/A/Init 的 load `l2_cache_ctrl` 0→**4**（NOTALLOC_KEEP）；refusal 只放行 `num_chunks>16` 或 fp32 |
| `TILEOPS_SSD_L2_FLATBLK` | 1 | flat 的 `blocks = max(56, works//2)`（works=512 → 256 blocks，每块 2 work）|
| `TILEOPS_SSD_LOAD_L2` / `_LOAD_STORE` | 4 / 0 | 扫参用 |
| `TILEOPS_SSD_EXP` / `TILEOPS_SSD_SLAB` / `TILEOPS_SSD_L2_PIPE` / `TILEOPS_SSD_L2_COLS` | 0 | 负结果/扫参，不进默认 |

注册方式：`from tileops.kernels.ascend.mamba import ssd_passing_route, ...`（各模块 import 时 `register_kernel_type`；route 会按 key 选择 `ascend-ssdl2` / `ascend-ssdl2ld` 等）。

## TileOPs-ascend950 落点

- 状态：**待合并到 `TileOPs-ascend950`（验收仓 vendored 快照为旧版）**
- 本次交付为 `TileOPs`（开发仓）快照 + 门控说明；验收仓 `TileOPs-ascend950` 的 `src/tileops/kernels/ascend/` 需按上表合入。
