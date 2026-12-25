# Kernel 来源

- 算子：`Mamba2FwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`7431a58`（GPU 参考实现随仓）
- 基线 kernel commit：`2362d1e`
- **2026-12-16 ~ 12-25 优化增量（fanfangfei）**：新增/更新下列文件；`ops/mamba/mamba2_fwd.py`（门控/默认链）一并给出

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/mamba/chunks.py` | `src/tileops/kernels/ascend/mamba/chunks.py` | `26f35d40c1da23f7d35dc653cb3be292951813417433a91e9768f016a6e11fc7` |
| `kernel/mamba/chunks_bal.py` | `src/tileops/kernels/ascend/mamba/chunks_bal.py` | `dd953ec5f2370ef006137f9a1a1574f4d565fcdd19e510e59b77dbd0d11ea578` |
| `kernel/mamba/chunks_coupling_blocked.py` | `src/tileops/kernels/ascend/mamba/chunks_coupling_blocked.py` | `90f4afd54001b1f9278ea3b0c61d0bbbd4a7d3f4893bc5ad69aabf13522d28d1` |
| `kernel/mamba/chunks_coupling_blocked128.py` | `src/tileops/kernels/ascend/mamba/chunks_coupling_blocked128.py` | `432830526dddda1777bba93b4a77ffd677066fb86b5b343712985376fd7c4cea` |
| `kernel/mamba/chunks_cumsum_coupling.py` | `src/tileops/kernels/ascend/mamba/chunks_cumsum_coupling.py` | `0922f56a665eeecce8b68f4b68ec031e63857e417f5c70bf0800a27032a6a219` |
| `kernel/mamba/chunks_cumsum_coupling2.py` | `src/tileops/kernels/ascend/mamba/chunks_cumsum_coupling2.py` | `fdb1b5aec1a2c08ed051fc1f15877cf4e46b7b658ab2b4560f597ce377639a34` |
| `kernel/mamba/chunks_cumsum_coupling2_l2.py` | `src/tileops/kernels/ascend/mamba/chunks_cumsum_coupling2_l2.py` | `f072e7b93b91ff549610defe9139bcd3c6860073790775eb59112c7f386812be` |
| `kernel/mamba/chunks_g2w.py` | `src/tileops/kernels/ascend/mamba/chunks_g2w.py` | `14eabc71527b0acb0a7a5e28a982fa14a25fc74c9454104b869fd40d634c76df` |
| `kernel/mamba/chunks_g2w_l14_l2.py` | `src/tileops/kernels/ascend/mamba/chunks_g2w_l14_l2.py` | `9820b0bd6852332a928cb3d72e280c56017c382b05fec20e8adeb45212583753` |
| `kernel/mamba/chunks_g2w_l3b.py` | `src/tileops/kernels/ascend/mamba/chunks_g2w_l3b.py` | `889aef15cd76fb90553f1696ac699f3925a5333c8df2350445e1a3bbe28aa4b9` |
| `kernel/mamba/chunks_g2w_l6.py` | `src/tileops/kernels/ascend/mamba/chunks_g2w_l6.py` | `2bb2b5c8ec8ad0ebf9a87855c74c41d0091c51fed8e910b10c26df6b04aac823` |
| `kernel/mamba/chunks_g2w_l7.py` | `src/tileops/kernels/ascend/mamba/chunks_g2w_l7.py` | `1e11b5d09ad4f95af444e4e121cc526580143afa4da0ec0812ff8a6dae032fa8` |
| `kernel/mamba/chunks_g2w_l8.py` | `src/tileops/kernels/ascend/mamba/chunks_g2w_l8.py` | `1d9fadf3906190267f834cc435bfdd98f62c831550a7a7146f7c47233104b016` |
| `kernel/mamba/chunks_g2w_l9_neg.py` | `src/tileops/kernels/ascend/mamba/chunks_g2w_l9_neg.py` | `02fb4e887efbb348ff8d07e6ce677ccda53e27a829d5144cc85228ae9855cc76` |
| `kernel/mamba/chunks_tri4.py` | `src/tileops/kernels/ascend/mamba/chunks_tri4.py` | `03f16ad4e0cfcfd3eb409345820c9d415cd3612e621088d59b03022ccfb9ca12` |
| `kernel/mamba/chunks_v2.py` | `src/tileops/kernels/ascend/mamba/chunks_v2.py` | `f29cbca14043c962780ecd15f771bb99c7018e1c88e6871811a9154bc3923b84` |
| `kernel/mamba/chunks_wx2.py` | `src/tileops/kernels/ascend/mamba/chunks_wx2.py` | `50a8dbdcc13155bf3fd64d029800975fa884180ef323607407baa7f649a14cc9` |
| `kernel/mamba/chunks_wxgemm.py` | `src/tileops/kernels/ascend/mamba/chunks_wxgemm.py` | `293e773dc7c8d562bda9ec29582d663a905c91c3bb6d6c4f18f89e5667b97c00` |
| `kernel/mamba/chunks_wxpass.py` | `src/tileops/kernels/ascend/mamba/chunks_wxpass.py` | `0e2e44afe284fec4884852fc4626b1a19228d5c8329aaed663d466ae2fcd02a9` |
| `kernel/mamba/chunks_wxpass_bs.py` | `src/tileops/kernels/ascend/mamba/chunks_wxpass_bs.py` | `84c3bb1b7f4c11a92e0d3798ecccef647c6618cfc857af555b5db16f084d96ac` |
| `kernel/mamba/chunks_wxpass_l1.py` | `src/tileops/kernels/ascend/mamba/chunks_wxpass_l1.py` | `8eb4c4c0deee743315a5f31fb43d657e159e57278f33c31d5bbf8f6db028f9c2` |
| `kernel/mamba/cumsum_v3.py` | `src/tileops/kernels/ascend/mamba/cumsum_v3.py` | `bf6e9bcb11677a67ba26d0ddefc1694784dc14f274c2d51cf0d6238200b6339e` |
| `kernel/ops/mamba/mamba2_fwd.py` | `src/tileops/ops/mamba/mamba2_fwd.py` | `f86608081fe096f853444ffaf96330fc497b2d34adf79a10a8e77187a651c746` |

## 默认链与门控（都在 `ops/mamba/mamba2_fwd.py` 的首次 forward 里按顺序装配）

| env | 默认 | 作用 |
|---|---|---|
| `TILEOPS_MAMBA2_L2` / `_L3` | 1 | G=2 scan（chunks_g2w）+ L3b coupling blocked-128（chunks_g2w_l3b）|
| `TILEOPS_MAMBA2_L6` / `_L8` | 1 | scan 单波（chunks_g2w_l6）、AIV staging 双缓冲（chunks_g2w_l8）|
| `TILEOPS_MAMBA2_WX2` / `_WXG` / `_WXP` / `_WXP_L1` / `_WXP_BS` | 1 | weighted_x 2-head / wx+state_gemm 融合 / state_passing 融合 / bf16 L1 / WXP B 跨 3 head 共享（fp16）|
| `TILEOPS_MAMBA2_L9` | 1 | scan x_l1/p_l1 2-version（chunks_g2w_l9_neg）|
| `TILEOPS_MAMBA2_CCFUSE` | 1 | cumsum+coupling 融合（chunks_cumsum_coupling）|
| `TILEOPS_MAMBA2_CCFUSE2` | 1 | cumsum softplus SimdVF（chunks_cumsum_coupling2）|
| `TILEOPS_MAMBA2_CCFUSE2_L2` | 1 | dt_out/dA_cumsum store 4→0（chunks_cumsum_coupling2_l2）|
| `TILEOPS_MAMBA2_L14_L2`（`M2L14_XL2`/`PVL2`=4） | 1 | scan 的 X/Pv load 0→4（chunks_g2w_l14_l2）|
| 其它（L10D/L12/L13/L15、simdscale、nd2nz、WXP_BS3 等） | 0 | 负结果/候选，见 `perf/opt_log.md` 与 note |

## TileOPs-ascend950 落点

- 状态：**待合并到 `TileOPs-ascend950`（验收仓 vendored 快照为旧版）**
- 本次交付为 `TileOPs`（开发仓）快照 + 门控说明；验收仓 `TileOPs-ascend950` 的 `src/tileops/kernels/ascend/` 需按上表合入。
