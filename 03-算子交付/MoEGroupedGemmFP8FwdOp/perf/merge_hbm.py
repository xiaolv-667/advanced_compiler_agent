#!/usr/bin/env python3
"""Combine HBM repeats chronologically without selecting the fastest windows."""

import argparse
import json
import statistics
from pathlib import Path


def merge(directories, output):
    grouped = {}
    environments = []
    for directory in directories:
        env = json.loads((directory / "environment.json").read_text())
        environments.append(env)
        for row in json.loads((directory / "result.json").read_text()):
            key = row["case"], row["implementation"]
            entry = grouped.setdefault(
                key, {"case": key[0], "implementation": key[1], "windows": []}
            )
            for window in row["windows"]:
                entry["windows"].append({**window, "capture_directory": row["folder"]})
    for env in environments[1:]:
        for key in ("kernel_sha256", "baseline_sha256", "physical_device"):
            if env[key] != environments[0][key]:
                raise ValueError(f"Inconsistent {key} between captures")
    results = []
    for row in grouped.values():
        row["windows"].sort(key=lambda w: w["measurement"]["start_ns"])
        chosen = [w for w in row["windows"] if w["eligible"]][:3]
        for window in row["windows"]:
            window["selected"] = any(window is w for w in chosen)
        row["selected_count"] = len(chosen)
        row["mbu"] = (
            statistics.median(w["measurement"]["mbu_pct"] / 100 for w in chosen)
            if len(chosen) == 3
            else None
        )
        row["selection"] = (
            "first three qualified windows chronologically across captures"
        )
        results.append(row)
    output.mkdir(parents=True, exist_ok=False)

    def dump(name, value):
        (output / name).write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n"
        )

    dump("result.json", results)
    dump(
        "environment.json",
        {
            **environments[0],
            "capture_directories": [str(d) for d in directories],
            "environments": environments,
        },
    )
    dump(
        "receipt.json",
        {
            "status": "aggregated",
            "rows": len(results),
            "qualified": sum(r["mbu"] is not None for r in results),
            "selection": "chronological first three; no fastest-window selection",
        },
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("directories", type=Path, nargs="+")
    args = p.parse_args()
    rows = merge(args.directories, args.output)
    print("HBM rows:", len(rows), "qualified:", sum(r["mbu"] is not None for r in rows))
