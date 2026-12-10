# SelectiveScanFwdOp 优化日志

1. **`vgather2` 替掉 3 个 SimtVF 转置**（SimtVF 实测 7.4 拍/条）
2. **lane 改 `(state, channel)` 对** ⇒ 原设计要 32 次 × 12.73 拍 = 407 拍的 UB 标量读，归零
3. **`vcgadd` + `vcpadd` 归约**（23.6 拍/token）
4. **B/C 复制从 2 个 `vgather2` 换成 `vld + vselr`** ⇒ **−16 拍/token（1.13x）**
5. **修掉生成码里三处死代码**（结果被覆盖的 `vcvt(vgather2(...))`、写了没人读的 `dtp`、只读不写的 `bias_c`）⇒ token 环体 **33 条/4 gather → 15 条/2 gather**，**2.5883 → 1.6133 ms（1.60x）**
6. 合计：9.4646 → **1.6277 ms**，MBU **1.13% → 6.58%**
