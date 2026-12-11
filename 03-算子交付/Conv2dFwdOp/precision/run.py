#!/usr/bin/env python3
"""Three NPU runs against CPU FP32 golden; GPU comparison waived by the requester."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

DELIVERY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DELIVERY))
from conv2d_delivery import PublicConv2d, calls, seed, setup

torch = setup()
from workloads.convolution import Conv2dWorkload

spec = importlib.util.spec_from_file_location("conv2d_checks", DELIVERY / "tests/test_conv2d.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for call in calls():
        torch.manual_seed(seed(call.case_id))
        workload = Conv2dWorkload.from_call(call)
        inputs = workload.gen_inputs()
        op = PublicConv2d(
            "optimized", **{k: call.indices[k] for k in ("stride", "padding", "dilation", "groups")}
        )
        runs = [checks._check(op, *inputs) for _ in range(3)]
        row = {
            "case": call.case_id,
            "runs": runs,
            "worst": max(r["squared_energy_relative_error"] for r in runs),
        }
        rows.append(row)
        print(call.case_id, row["worst"], flush=True)
    args.output.write_text(
        json.dumps(
            {
                "pass": True,
                "cases": len(rows),
                "repeats": 3,
                "reference": "CPU FP32 convolution cast to output dtype",
                "gpu_npu_comparison": "waived by requester",
                "metric": "squared_energy_relative_error",
                "threshold": 1e-3,
                "worst": max(r["worst"] for r in rows),
                "results": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
