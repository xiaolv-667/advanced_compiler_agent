#!/usr/bin/env python3
"""Mamba2FwdOp 性能测量入口（kernel-only 口径）。

用法：
    python bench_Mamba2FwdOp.py <card_id>

内部调用工作区的 bench_kernel_only.py（kernel-only + read-flush + 现场标定分母）。
"""
import subprocess
import sys

CARD = sys.argv[1] if len(sys.argv) > 1 else "0"
CMD = [
    "bash", "work/perf/k1.sh", CARD, "Mamba2FwdOp", "<CASE>", "bench", "5",
]
print(" ".join(CMD))
sys.exit(subprocess.call(CMD))
