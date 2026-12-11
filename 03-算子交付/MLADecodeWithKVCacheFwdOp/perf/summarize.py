"""Recompute historical MLA metrics and match the published H200 snapshot."""

import csv
import json
import math
import statistics
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PEAK = 28 * 1.65e9 * 4096 * 2
BANDWIDTH = 1.6e12


def main():
    history = [json.loads(line) for line in (HERE / "historical_samples.jsonl").read_text().splitlines()]
    gpu = json.loads((HERE / "h200_official.json").read_text())
    gpu_rows = {row["test"].split("[", 1)[1].removesuffix("]"): row for row in gpu["rows"]}
    manifest = yaml.safe_load((HERE / "h200_manifest.yaml").read_text())["MLADenseDecodeFwdOp"]
    shapes = {row["label"]: row for row in manifest["workloads"]}
    output = []
    for row in history:
        s = row["shape"]
        B, H, G, N, D, PE = (s[k] for k in ("B", "H", "G", "N", "D", "PE"))
        flops = B * H * (N * (2 * (D + PE) + 2 * D + 5) + D)
        io_bytes = 2 * (B * H * (2 * D + PE) + B * N * G * (D + PE))
        assert io_bytes == row["io_bytes"]
        result = {"case_id": row["case_id"], **s, "dtype": row["dtype"],
                  "flops": flops, "useful_io_bytes": io_bytes}
        for tag in ("baseline", "optimized"):
            measurement = row["measurements"][tag]
            mean = statistics.mean(measurement["latency_samples_ms"])
            median = statistics.median(measurement["latency_samples_ms"])
            result.update({
                tag + "_mean_ms": mean,
                tag + "_median_ms": median,
                tag + "_mfu": flops / (mean * 1e-3) / PEAK,
                tag + "_mbu_useful": io_bytes / (mean * 1e-3) / BANDWIDTH,
            })
        result["speedup"] = result["baseline_mean_ms"] / result["optimized_mean_ms"]
        result["h200_ms"] = ""
        result["h200_over_npu_historical"] = ""
        if row["case_id"] in gpu_rows:
            label = row["case_id"].rsplit("-", 1)[0]
            gs = shapes[label]
            assert all(s[a] == gs[b] for a, b in (("B", "B"), ("H", "H"), ("G", "H_kv"), ("N", "N_kv"), ("D", "D"), ("PE", "PE")))
            dtype = row["dtype"].removeprefix("torch.")
            assert {"T": dtype} in gs["dtype_cases"]
            ms = float(gpu_rows[row["case_id"]]["properties"]["tileops_device_busy_ms"])
            result["h200_ms"] = ms
            result["h200_over_npu_historical"] = ms / result["optimized_median_ms"]
        output.append(result)
    with (HERE / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    summary = {
        "status": "historical_only_not_new_repository_formal_measurement",
        "formal_measurement": {"status": "blocked", "reason": "No verified site clock-control command/config was supplied or found."},
        "npu_protocol": "ascend950-isolated-ffts-v3",
        "npu_source_date": "2026-12-09",
        "npu_source_commit": "63012cef63c6d98364c3463b0f80df01def453da",
        "cases": len(output),
        "peak_flops_s": PEAK,
        "peak_bandwidth_bytes_s": BANDWIDTH,
        "peak_scope": "Historical normalization: 28 Cube x 1650 MHz x 4096 MAC/cycle x 2; assumed 1.6 TB/s HBM, absent from new hardware JSON.",
        "bytes_scope": "Unique useful input/output bytes, lower bound; excludes reloads, partial buffers, padding and packing; not measured HBM traffic.",
        "aggregation": "Per-case 15-sample arithmetic-mean latency, then arithmetic mean of 26 case MFU/MBU ratios; not median of three formal runs.",
        "h200_matches": sum(bool(r["h200_ms"]) for r in output),
        "h200_snapshot_commit": gpu["snapshot_commit"],
        "h200_source_commit": gpu["meta"]["commit"],
        "h200_comparison_scope": "Same shape/dtype only; historical NPU median versus published GPU CUPTI median. Inputs/timing protocols differ.",
        "speedup_geomean": math.exp(statistics.mean(math.log(r["speedup"]) for r in output)),
    }
    for tag in ("baseline", "optimized"):
        summary[tag] = {
            "mfu": statistics.mean(r[tag + "_mfu"] for r in output),
            "mbu_useful": statistics.mean(r[tag + "_mbu_useful"] for r in output),
        }
    ratios = [r["h200_over_npu_historical"] for r in output if r["h200_ms"]]
    summary["h200_over_npu_historical_geomean"] = math.exp(statistics.mean(math.log(x) for x in ratios))
    summary["npu_not_slower_than_h200_cases"] = sum(x >= 1 for x in ratios)
    (HERE / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
