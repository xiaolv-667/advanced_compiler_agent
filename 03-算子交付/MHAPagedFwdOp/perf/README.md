# 性能

- MFU：`0.022079`（2.208%）
- MBU：`0.413157`（41.32%）
- 达标线：`0.9`
- 是否达标：`false`
- 判据：访存受限型按 MBU
- 口径：v3 净冷；逐 case 等权算术平均（验收口径）
- 数据源：`reports/MHA-深度诊断底料包-20261208/mha_opt_v9_report.md / mha_opt_v8_report.md`；`TileOPs-yyttt6/MIGRATION_v10.md`
- 逐 case：`per_case.json`
- 说明：访存受限型；v3 净冷逐 case 等权算术平均 MBU 41.32% < 90%；b16 97.34% 贴墙、b1 69.11%，5 个小用例等权拉低平均；v10 计算路径与 v8/v9 相同，新增 host fast path 不改变 kernel-only MFU/MBU
