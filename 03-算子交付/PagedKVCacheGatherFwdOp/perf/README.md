# 性能

- MFU：`0.002583`（0.258%）
- MBU：`0.714257`（71.43%）
- 达标线：`0.9`
- 是否达标：`false`
- 判据：访存受限型按 MBU
- 口径：v3 净冷；逐 case 等权算术平均（验收口径）
- 数据源：`reports/PagedKVCacheGatherFwdOp-生产版v3重测-20261216.md`、`reports/PagedKVCacheGatherFwdOp-跨请求burst-candidate-20261221.md`
- 逐 case：`per_case.json`
- 说明：访存受限型；算术平均 MBU 71.43% < 90%；大 copy 88.8%～95.6%，小用例等权拉低平均
