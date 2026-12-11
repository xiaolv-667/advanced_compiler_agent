"""Summarize three successful, locked-clock runs without altering frozen evidence."""

import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
bandwidth = float(sys.argv[2])
runs = []
for index in (1, 2, 3):
    run = root / f"formal-{index}"
    status = json.loads((run / "result.json").read_text())
    assert status["status"] == "passed" and not status["verify_only"]
    assert (run / "guard_exit.txt").read_text().strip() == "0"
    env = json.loads((run / "environment.json").read_text())
    mhz = env["clock_policy"]["component_mhz"]
    peak = 14 * sum(mhz) * 1e6 * 4096 * 2
    rows = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 26 and all(row["status"] == "measured" for row in rows)
    runs.append((peak, {row["case_id"]: row for row in rows}))
assert all(set(rows) == set(runs[0][1]) for _, rows in runs)
output = []
for case_id, first in runs[0][1].items():
    B, H, D = first["params"]["q"][0]
    _, N, G, _ = first["params"]["k"][0]
    PE = first["params"]["q_pe"][0][-1]
    flops = B * H * (N * (2 * (D + PE) + 2 * D + 5) + D)
    useful_bytes = 2 * (B * H * (2 * D + PE) + B * N * G * (D + PE))
    record = {"case_id": case_id, "flops": flops, "useful_io_bytes": useful_bytes}
    for tag in ("tileops", "baseline-950"):
        samples = []
        mfus = []
        mbus = []
        for peak, rows in runs:
            row = rows[case_id]
            assert row["params"] == first["params"]
            measurement = row["implementations"][tag]["measurement"]
            ms = measurement["latency_ms"]
            samples.append(ms)
            mfus.append(flops / (ms * 1e-3) / peak)
            mbus.append(useful_bytes / (ms * 1e-3) / bandwidth)
        record[tag] = {"run_means_ms": samples, "median_ms": statistics.median(samples),
                       "min_ms": min(samples), "max_ms": max(samples),
                       "mfu": statistics.median(mfus), "mbu_useful": statistics.median(mbus)}
    output.append(record)
summary = {
    "status": "measured", "protocol": "ascend950-profiler-locked-v1",
    "aggregation": "Median of three run means per case, then equal-weight mean over 26 cases.",
    "bandwidth_bytes_s": bandwidth,
    "bytes_scope": "Unique useful IO lower bound, not measured physical HBM traffic.",
    "rows": output,
}
for tag in ("tileops", "baseline-950"):
    summary[tag] = {metric: statistics.mean(row[tag][metric] for row in output)
                    for metric in ("mfu", "mbu_useful")}
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
