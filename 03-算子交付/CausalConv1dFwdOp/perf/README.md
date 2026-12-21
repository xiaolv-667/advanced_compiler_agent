# 性能

- MFU：`0.060774`（6.077%）
- MBU：`0.90056`（90.06%）
- 达标线：`0.9`
- 是否达标：`true`
- 判据：访存受限型按 MBU
- 口径：v3 净冷；逐 case 等权算术平均（验收口径）
- 数据源：`reports/CausalConv1d-深度诊断底料包-20261210/FINAL_CLOSEOUT_REPORT.md（Round 15，md5 b26b7a67）`
- 逐 case：`per_case.json`
- 说明：访存受限型；v3 净冷逐 case 等权算术平均 MBU 90.056% ≥ 90%，按 MBU 判据达标；4k3 仍 <90%，由 32k2（92.9%/93.5%）拉过线
