# MLAKVCacheWriteFwdOp 优化日志

1. **`T.copy(store_l2_cache_ctrl=8)`**（`WBH_FV`：写留 L2、回写 HBM），编译器默认 `4 = NOTALLOC` 直接穿透
2. body 换 **`SimdVF`**（真 64-lane），每指令从 SimtVF 的 7.4 拍降到 0.5 拍量级
3. 合计：0.0274 → **0.0213 ms**，MBU **87.67% → 112.83%**
