# MLAPagedFwdOp 优化日志

1. **把 gather 从 QK 的 macro 里拆出来重排**：`fix_score(j+1) → gather_tile(j+2) → consume_tile(j+1) → qk_tile(j+2)` ⇒ **0.5677 → 0.4713 ms（1.20x）**，两槽 L1 就够、数值逐位相同
2. 被否掉的 7 条：L0B 轮转双缓冲（3 种组合全部 ≥ 基线）、3 个 L1 KV 槽（差 8,192 B）、5 页环形（+13.7%）、`scores:2`（+6.3%）、`nofix,nop`（−7.8% 但单删任一都更慢）、M=128（L0C 256 KB 顶满）、split-KV（combine ≥ 44 µs）
3. 合计：0.5664 → **0.4726 ms**，MFU **34.84% → 41.76%**
