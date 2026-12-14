# MLAVarlenBwdOp 验收留痕（2026-12-14）

- 交付包：`03-算子交付/MLAVarlenBwdOp/`
- 生产报告：`20261214_060916_485646_MLAVarlenBwdOp`（msprof 4/4）
- 判定路径：`failed`（MFU 52.30% < 90%）
- 正确性：12/12
- 主 case：mixed `T_op` 193370.7 µs，MFU 52.30%，MBU 3.42%
- perf9 p0c：第三块 L0A `a_p`，mixed −10.7% / 8x4k −8.8% / kimi −10.3%
- 限制：单次生产报告；GPU 参考对比未做。
