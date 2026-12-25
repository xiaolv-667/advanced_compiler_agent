# Mamba2FwdOp 优化日志

1. `bp` 的 torch Transpose → **GM→L1 transpose DMA**（少一个 kernel + 67 MB）
2. passing 块宽 4096 → **8192**；**composite 直调 scan 内核**（省 torch Cast 66.6 µs + 67 MB）
3. **scan 的 6 条 r-不变指令 hoist** ⇒ 22 → 16 条/128 元素
4. **`weighted_x` 权重按 plane 预计算** ⇒ 158.9 → 118.3 µs；**passing 换真 64-lane `SimdVF`** ⇒ 149.3 → **70.8 µs（10.2×）**
5. **scan 跳过上三角 tile**（把「跳不跳」编码成 trip count 而非控制流）⇒ 502.0 → 367.6 µs
6. **grid 波次平衡**（contract 32→28、weighted_x 64→56）+ **修 trip=0 的死 DMA**（CB 32 KB + Dt + a_col 白搬 67 MB）⇒ **−12.2%**，逐位相同
7. 合计：1.8186 → **0.6530 ms**，MBU **7.32% → 20.39%**


---

## 2026-12-16 ~ 12-25 优化续（fanfangfei，DSH 子 agent + 人工复核）

> 起点：42.78%（12-22 13:40，已有 L1/L2/L3+L5/L6/L7/L8+init 修复）。终点：**8-case median-latency MBU 53.09%**（干净窗 53.6~53.7%）。

| 步骤 | 变更 | 8-case MBU |
|---|---|---:|
| 0 | L1/L2/L3+L5/L6/L7/L8 + init 修复（12-16~12-21） | 42.78% |
| 1 | WXP_BS：WXP 的 B 跨 block 内 3 head 共享（chunk 外层，float16 only） | 46.19% |
| 2 | CCFUSE：cumsum3 + coupling(L3b) 融合成一个 MixedKernel（interleaved，AIC GEMM 与 AIV cumsum 重叠） | 48.06% |
| 3 | CCFUSE2：cumsum 的 softplus SimtVF → SimdVF（vgather2 转置 + vmins/vexp/vadds/vln/vcmps/vsel） | 48.88% |
| 4 | L9：x_l1/p_l1 2-version | 49.31% |
| 5 | **L14**：scan 的 X(dn2nz)/Pv(nd2nz) load 0→4（NOTALLOC_KEEP）—— 1.3b +8.7pp（263→224µs） | ~52.7% |
| 6 | **CCFUSE2_L2**：dt_out/dA_cumsum store 4→0 | **53.09%**（median） |

**逐段分解（12-23，1.3b / 2.7b，µs）**：CCFUSE2 ~21 / 11.7 | WXP 71.8 / 35.3 | scan ~131 / 46.2。
**负结果（每条都有实测）**：unroll-by-2 预取（L10D）、`enable_offset` step 流水、x/p 单版本、num_stages=3、去 guard、simdscale（exp(a_row) SimdVF）、L12 NZ 直写（−2.73pp）、nd2nz scatter 直写、WXP 3-head X 合并、WXP_BS X load4（+0.05pp）、scan Y store=8（−6.6pp）、CCFUSE2 C/B promote→SimdVF、scan CB/Cp chunk-stationary（隔离 −10% 但整算子 +0.09pp）、WXP+scan 融合（L1 640KB>512KB；1.3b 归属 +30%）、CCFUSE2+WXP、cumsum prefix ILP/MERGING/Last/耦合 mask（全部负）。
**关键机制**：① `T.copy` 的 UB→GM store 缺省 4、GM→UB load 缺省 0；load4 后 1.3b 的 Y(fp32 134MB) 保住 L2；② CCFUSE 融合省 2.7b ~6µs / 1.3b ~3.5µs；③ 2.7b 是 AIV-vec 墙（nd2nz scatter ~24%），1.3b 是 scan X/Pv unique HBM 带宽墙。
