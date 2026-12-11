"""Plot the two NPU Event measurements; GPU device-busy time has a different scope."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root / "summary.csv").open() as stream:
    rows = list(csv.DictReader(stream))
fig, ax = plt.subplots(figsize=(11.5, 11))
y = list(range(len(rows)))
a = [float(row["baseline_ms"]) * 1000 for row in rows]
b = [float(row["optimized_ms"]) * 1000 for row in rows]
ax.barh([v - 0.18 for v in y], a, 0.36, color="#5b779c", label="Original 950 baseline")
ax.barh([v + 0.18 for v in y], b, 0.36, color="#298c77", label="Retained optimized (027b + 030)")
ax.set_yticks(y, [row["case"].replace("bfloat16", "bf16").replace("float16", "fp16") for row in rows], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Median NPU Event elapsed time (microseconds)")
ax.set_title("Conv2dFwdOp: shared-device reference measurements", loc="left", fontsize=13)
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", fontsize=9)
fig.text(0.02, 0.01, "15 samples per case; platform-default clocks. Event time includes launch gaps; not FFTS device-busy time.", fontsize=8)
fig.tight_layout(rect=(0, 0.025, 1, 1))
fig.savefig(root / "latency.svg")
svg = root / "latency.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
fig.savefig(root / "latency.png", dpi=140)
plt.close(fig)
