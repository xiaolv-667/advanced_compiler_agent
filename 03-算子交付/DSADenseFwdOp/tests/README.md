# 正确性用例

- `tests/ops/test_dsa_decode.py` 在本机不可用：测试自身调用 CUDA（`Torch not compiled with CUDA enabled`），与 kernel 无关。
- 本包用 17 个 manifest 用例逐个与 PyTorch 参考直接比对（不经验收框架的对比产物，框架在该用例上会触发 `aclnnCat` 507015）：
  `python dsa-verify-all.py`（脚本见交付目录外 `xiangmu/dsa-verify-all.py`）。
- 结果：17/17 通过，worst max_abs 3.906e-03（bf16 容差 1.6e-2）。
