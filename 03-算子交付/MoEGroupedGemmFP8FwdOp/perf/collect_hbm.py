#!/usr/bin/env python3
"""Capture actual HBM counters for the baseline and the public C12 op on physical card 1."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "TileOPs-ascend950"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
GUARD = Path("/home/db/moe-grouped-gemm-fp8-team-20261209/scripts/npu_guard.py")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def health():
    result = subprocess.run(
        [sys.executable, str(GUARD), "status", "--json"], capture_output=True, text=True
    )
    if result.returncode not in (0, 75):
        raise RuntimeError(result.stdout + result.stderr)
    data = json.loads(result.stdout)
    if data.get("health") != {"rc": 0, "value": 0}:
        raise RuntimeError("Device is not healthy")
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--case-regex", default=".")
    args = p.parse_args()
    device = int(os.environ["TILEOPS_PHYSICAL_DEVICE"])
    if device != 1:
        raise RuntimeError("This HBM parser is validated for physical card 1")
    args.run_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    import re

    import baseline_kernel
    import torch
    import torch_npu  # noqa: F401 - registers the NPU device backend
    from analyze_hbm import analyze

    import tileops.ascend  # noqa: F401 - registers the Ascend kernels
    from benchmarks.api import cases
    from tileops.moe import MoEGroupedGemmFP8FwdOp
    from workloads.device import set_run_device

    torch.set_num_threads(2)
    torch.npu.set_device(0)
    set_run_device("npu")
    code = ROOT / "src/tileops/kernels/ascend/moe/grouped_gemm_fp8.py"
    dump(
        args.run_dir / "environment.json",
        {
            "physical_device": device,
            "kernel_sha256": hashlib.sha256(code.read_bytes()).hexdigest(),
            "baseline_sha256": hashlib.sha256(
                Path(baseline_kernel.__file__).read_bytes()
            ).hexdigest(),
            "metric": "whole-device physical HBM read plus write; no background subtraction",
            "numerical_validation": "not_run_at_user_request",
            "device_before": health(),
        },
    )
    results = []
    msprof = os.environ["ASCEND950_COMPILER_ROOT"] + "/tools/profiler/bin/msprof"
    for case in cases("MoEGroupedGemmFP8FwdOp"):
        if not re.search(args.case_regex, case.id):
            continue
        seed = int.from_bytes(
            hashlib.sha256(f"MoEGroupedGemmFP8FwdOp::{case.id}".encode()).digest()[:4],
            "little",
        )
        torch.manual_seed(seed)
        inputs = case.inputs
        groups, max_m, k = inputs[0].shape
        n = inputs[2].shape[1]
        counts = inputs[4].cpu().tolist()
        op = MoEGroupedGemmFP8FwdOp(**case.arguments)
        old = baseline_kernel._compile(groups, max_m, n, k, 28)
        out = torch.empty((groups, max_m, n), dtype=torch.bfloat16, device="npu")
        for tag in ("baseline", "C12"):
            folder = args.run_dir / f"{case.id}--{tag}"
            folder.mkdir(mode=0o700)
            dump(folder / "device-start.json", health())

            def invoke(op=op, inputs=inputs, out=out, old=old, tag=tag):
                if tag == "C12":
                    op(*inputs, out=out)
                else:
                    old(*inputs, out)

            for _ in range(5):
                invoke()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                for _ in range(32):
                    invoke()
            graph.replay()
            torch.npu.synchronize()
            phases = []

            def mark(name, start, end, **extra):
                phases.append(dict(phase=name, start_ns=start, end_ns=end, **extra))
                dump(folder / "phases.json", phases)

            def idle(name, duration):
                start = time.time_ns()
                time.sleep(duration)
                mark(name, start, time.time_ns())

            cmd = [
                msprof,
                "--output=" + str(folder / "capture"),
                "--sys-devices=1",
                "--sys-period=30",
                "--sys-hardware-mem=on",
                "--sys-hardware-mem-freq=100",
                "--sys-lp=on",
            ]
            dump(folder / "command.json", cmd)
            dump(
                folder / "case.json",
                {
                    "label": case.id,
                    "implementation": tag,
                    "seed": seed,
                    "counts": counts,
                    "params": case.params,
                    "physical_device": 1,
                    "graph_calls": 32,
                },
            )
            print("HBM", case.id, tag, flush=True)
            with (folder / "msprof.log").open("w") as log:
                process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                try:
                    idle("idle_before", 2)
                    for repeat in range(5):
                        health()
                        torch.npu.synchronize()
                        begin = torch.npu.Event(enable_timing=True)
                        end = torch.npu.Event(enable_timing=True)
                        calls = 0
                        start = time.time_ns()
                        deadline = time.monotonic() + 2
                        begin.record()
                        while time.monotonic() < deadline:
                            for _ in range(4):
                                graph.replay()
                            torch.npu.synchronize()
                            calls += 128
                        end.record()
                        torch.npu.synchronize()
                        mark(
                            f"measure_{repeat}",
                            start,
                            time.time_ns(),
                            calls=calls,
                            event_total_us=begin.elapsed_time(end) * 1000,
                        )
                        idle(f"idle_after_{repeat}", 1)
                    rc = process.wait(timeout=60)
                    if rc:
                        raise RuntimeError(f"msprof exit {rc}")
                finally:
                    if process.poll() is None:
                        process.terminate()
                        process.wait(timeout=20)
            dump(folder / "device-after.json", health())
            analysis = analyze(folder)
            windows = []
            ph = analysis["phases"]
            for i, window in enumerate(ph):
                if not window["phase"].startswith("measure_"):
                    continue
                reasons = []
                if (window["valid_time_coverage_pct"] or 0) < 95 or window[
                    "longest_clean_window_s"
                ] < 0.5:
                    reasons.append("insufficient_valid_counter_coverage")
                for neighbor in (ph[i - 1], ph[i + 1]):
                    if (
                        neighbor["valid_intervals"] < 3
                        or neighbor["total_GB_s"] is None
                        or not window["total_GB_s"]
                        or neighbor["total_GB_s"] > 0.02 * window["total_GB_s"]
                    ):
                        reasons.append("adjacent_background_not_qualified")
                windows.append(
                    {"measurement": window, "eligible": not reasons, "reasons": reasons}
                )
            selected = [w for w in windows if w["eligible"]][:3]
            values = [w["measurement"]["mbu_pct"] / 100 for w in selected]
            row = {
                "case": case.id,
                "implementation": tag,
                "selected_count": len(selected),
                "mbu": statistics.median(values) if len(selected) == 3 else None,
                "selection": "first three qualified windows chronologically",
                "windows": windows,
                "folder": str(folder),
            }
            results.append(row)
            dump(args.run_dir / "result.json", results)
            print(
                "HBM_RESULT",
                case.id,
                tag,
                row["mbu"],
                "windows",
                len(selected),
                flush=True,
            )
            graph.reset()
            del graph
        case._release()
        del inputs, out, old, op
        torch.npu.empty_cache()
    dump(
        args.run_dir / "receipt.json",
        {
            "status": "captured",
            "rows": len(results),
            "qualified": sum(r["mbu"] is not None for r in results),
            "device_after": health(),
        },
    )


if __name__ == "__main__":
    main()
