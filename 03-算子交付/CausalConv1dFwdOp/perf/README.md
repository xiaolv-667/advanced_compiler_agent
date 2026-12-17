# 性能

- MFU：`0.057222`（5.722%）
- MBU：`0.8478600000000001`（84.79%）
- 达标线：`0.9`
- 是否达标：`false`
- 判据：访存受限型按 MBU
- 口径：v3 净冷；逐 case 等权算术平均（验收口径）
- 数据源：`reports/CausalConv1d-深度诊断底料包-20261210/PRODUCTION_REPORT.md（Round 8，md5 f66d1b18）`
- 逐 case：`per_case.json`
- 说明：访存受限型；v3 净冷逐 case 等权算术平均 MBU 84.79% < 90%；32k 两 case 90%+ 贴墙，但 4k 三 case MBU 77.82%～82.95% 拉低平均
