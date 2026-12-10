# GQAVarlenFwdOp 优化日志

1. **v5：P@V 留 L0C 跨 tile 累加**（`clear_accum=(seen_epoch==0)`）+ 冻结首块 row max ⇒ 每行条数 **23.2 → 16.2**
2. **每 AIV 32 → 64 行**（`token_mult` 8→16）⇒ 固定项 **36 → 29 拍/row-step**
3. **掩码 exp**（`vexpdif` 自带 mask）⇒ `vsel` **66 → 2**
4. **剥 tile-0 谓词**（`-inf` 初始化使首 tile 的 rescale 恰为 0）
5. **`vdiv` 的 `exact` → `ftz_true`**（共享 helper `nsa_common`）⇒ 设备周期 **−10.3%**、单笔 **−7.8%**
6. **v21：三 stage 拆分**（`num_stages=3`；softmax/dual_copy/P/PV 进 `Stage(2)`；把 `T.copy(v_l1→v_l0)` 从 Stage(1) 挪到 Stage(2)）⇒ **2.1286 → 1.4294 ms（1.49x）**，每 tile 周期 **3770 → 2341**
7. 合计：3.9200 → **1.4337 ms**，MFU **14.34% → 39.20%**
