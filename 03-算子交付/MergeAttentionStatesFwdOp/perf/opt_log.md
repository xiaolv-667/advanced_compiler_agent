# MergeAttentionStatesFwdOp 优化日志

1. **代码未做任何改动**（迁移后即为该形态）；实测带宽 1487 GB/s = HBM 峰值的 94.4%
2. 剩余 5.6% 是 MTE2 起停 + 边界对齐 + 最后一次写回无法完全隐藏


---

## 2026-12-22 ~ 12-24 优化续（fanfangfei，DSH 子 agent + 人工复核）

> 起点：100.89%（12-22 接手）→ 96.88 → 101.16 → 112.7 → **118.37%**。全部改动与旧默认 **bitwise 全等**。

| 步骤 | 变更 | 5-case MBU |
|---|---|---:|
| 0 | 基线（load=0 store=4） | 100.89% |
| 1 | L2 store 4→0（6 条输出）、load 0→4（4 条输入） | ~106–108% |
| 2 | v2：state==-inf 行整行清 0（keep-fold）、value body 去 keep/select、Va/Vb copy 前移、`_tile_rows(128)=98`、`_value_threads=896` | 112.7% |
| 3 | **v3**（dim%128==0）：**value body 换 T.SimdVF**（每行 BRC_B32 广播 wa/wb；128×16bit 一次 `vld` → `vcvt part=0/1` → `vmul(b,wb)`+`vmadd(dst=a,wa,product)`（与 SIMT `fma(a,wa,round(b*wb))` 对齐）→ `vcvt` 回写 + `vor` + `vsts`），行体去掉死写入 keep_a/keep_b | **118.37%** |

逐 case（12-24 23:55，A1 新默认）：ds-bf16 109.85 / ds-fp16 109.90 / llama 142.09 / qwen3-dcp **98.14**（8.27~8.34µs；旧默认 9.98µs/81.3%）/ ragged 132.69。
**关键发现**：qwen3-dcp 的瓶颈是 **SIMT value body**（load4/store0 下 dma-only 地板 7.38~7.59µs、row v2 7.19µs、full v2 9.36µs ⇒ 值体暴露 ~2.0µs）；SimdVF 值体后 8.22µs，只剩 ~0.8–1.0µs 暴露；row 行体仍暴露 ~0.4µs。
**未做/负**：blocks 32/48/64/72、tile 96/104、v2h（row-major 手工提权重 18.8µs）、旧 PIPE 变体、blocks=64；行数学搬 SimdVF（vexp/vln 与 SIMT exp/log 的 bit-exact 未验，风险高）。


---

## 2026-12-22 ~ 12-24 优化续（fanfangfei，DSH 子 agent + 人工复核）

> 起点：100.89%（12-22 接手）→ 96.88 → 101.16 → 112.7 → **118.37%**。全部改动与旧默认 **bitwise 全等**。

| 步骤 | 变更 | 5-case MBU |
|---|---|---:|
| 0 | 基线（load=0 store=4） | 100.89% |
| 1 | L2 store 4→0（6 条输出）、load 0→4（4 条输入） | ~106–108% |
| 2 | v2：state==-inf 行整行清 0（keep-fold）、value body 去 keep/select、Va/Vb copy 前移、`_tile_rows(128)=98`、`_value_threads=896` | 112.7% |
| 3 | **v3**（dim%128==0）：**value body 换 T.SimdVF**（每行 BRC_B32 广播 wa/wb；128×16bit 一次 `vld` → `vcvt part=0/1` → `vmul(b,wb)`+`vmadd(dst=a,wa,product)`（与 SIMT `fma(a,wa,round(b*wb))` 对齐）→ `vcvt` 回写 + `vor` + `vsts`），行体去掉死写入 keep_a/keep_b | **118.37%** |

逐 case（A1/A2 均值）：ds-bf16 109.85 / ds-fp16 109.90 / llama 142.09 / qwen3-dcp **98.14**（8.27~8.34µs；旧默认 9.98µs/81.3%）/ ragged 132.69。
**关键发现**：qwen3-dcp 的瓶颈是 **SIMT value body**（load4/store0 下 dma-only 地板 7.38~7.59µs、row v2 7.19µs、full v2 9.36µs ⇒ 值体暴露 ~2.0µs）；SimdVF 值体后 8.22µs，只剩 ~0.8–1.0µs 暴露；row 行体仍暴露 ~0.4µs。
**未做/负**：blocks 32/48/64/72、tile 96/104、v2h（row-major 手工提权重 18.8µs）、旧 PIPE 变体、blocks=64；行数学搬 SimdVF（vexp/vln 与 SIMT exp/log 的 bit-exact 未验，风险高）。


---

## 2026-12-22 ~ 12-24 优化续（fanfangfei，DSH 子 agent + 人工复核）

> 起点：100.89%（12-22 接手）→ 96.88 → 101.16 → 112.7 → **118.37%**。全部改动与旧默认 **bitwise 全等**。

| 步骤 | 变更 | 5-case MBU |
|---|---|---:|
| 0 | 基线（load=0 store=4） | 100.89% |
| 1 | L2 store 4→0（6 条输出）、load 0→4（4 条输入） | ~106–108% |
| 2 | v2：state==-inf 行整行清 0（keep-fold）、value body 去 keep/select、Va/Vb copy 前移、`_tile_rows(128)=98`、`_value_threads=896` | 112.7% |
| 3 | **v3**（dim%128==0）：**value body 换 T.SimdVF**（每行 BRC_B32 广播 wa/wb；128×16bit 一次 `vld` → `vcvt part=0/1` → `vmul(b,wb)`+`vmadd(dst=a,wa,product)`（与 SIMT `fma(a,wa,round(b*wb))` 对齐）→ `vcvt` 回写 + `vor` + `vsts`），行体去掉死写入 keep_a/keep_b | **118.37%** |

逐 case（A1/A2 均值）：ds-bf16 109.85 / ds-fp16 109.90 / llama 142.09 / qwen3-dcp **98.14**（8.27~8.34µs；旧默认 9.98µs/81.3%）/ ragged 132.69。
**关键发现**：qwen3-dcp 的瓶颈是 **SIMT value body**（load4/store0 下 dma-only 地板 7.38~7.59µs、row v2 7.19µs、full v2 9.36µs ⇒ 值体暴露 ~2.0µs）；SimdVF 值体后 8.22µs，只剩 ~0.8–1.0µs 暴露；row 行体仍暴露 ~0.4µs。
**未做/负**：blocks 32/48/64/72、tile 96/104、v2h（row-major 手工提权重 18.8µs）、旧 PIPE 变体、blocks=64；行数学搬 SimdVF（vexp/vln 与 SIMT exp/log 的 bit-exact 未验，风险高）。
