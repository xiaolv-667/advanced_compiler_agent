#!/usr/bin/env python3
"""Conv2d shared-site measurements using the new repository's device-time parser."""

import argparse
import hashlib
import importlib.metadata
import json
import statistics
import subprocess
import sys
import ctypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conv2d_delivery import ROOT, PublicConv2d, seed, setup

COMPUTE_PEAK = 28 * 1.65e9 * 4096 * 2
HBM_PEAK = 1.6384e12


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def clocks():
    from benchmarks.ascend.clocks import _Frequency

    driver = ctypes.CDLL("/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so")
    values = []
    for component in (0, 1):
        info = _Frequency()
        rc = driver.dsmi_get_aicore_info(component << 16, ctypes.byref(info))
        values.append(
            {"rc": rc, "rated_mhz": info.rated_mhz, "current_mhz": info.current_mhz}
        )
    return values


class SiteTimer:
    def __init__(self, root):
        import torch
        from tilelang.profiler.msprof import get_msprof_cache_flush_kernel

        self.root = root
        self.buffer = torch.empty((1 << 30) // 4, dtype=torch.int32, device="npu")
        self.flush = get_msprof_cache_flush_kernel((1 << 30) // 4, "int32")

    def measure(self, fn, args=(), *, reset=None, name="call"):
        import torch
        from benchmarks.ascend.timing import FLUSH_NAME, _profile as profile_window
        from benchmarks.ascend.profile_parser import _parse_ffts_profile

        samples = []
        for index in range(-3, 15):
            if reset is not None:
                reset()
            self.flush(self.buffer)
            torch.npu.synchronize()
            if index < 0:
                output = fn(*args)
                torch.npu.synchronize()
            else:
                with profile_window(self.root / name / f"repeat-{index:02d}") as prof:
                    output = fn(*args)
                    torch.npu.synchronize()
                    prof.step()
                record = _parse_ffts_profile(
                    Path(prof.prof_if.prof_path), 1, exclude_name_marker=FLUSH_NAME
                )
                if record["latency_ms"] <= 0 or record["profile_excluded_kernel_count"]:
                    raise RuntimeError(
                        "Invalid device activity or cache flush inside timing window"
                    )
                record["clocks"] = clocks()
                record["profile_path"] = str(prof.prof_if.prof_path)
                samples.append(record)
            del output
        values = [r["latency_ms"] for r in samples]
        return {
            "protocol": "conv2d-site-profiler-platform-clock-v1",
            "warmup": 3,
            "repeats": 15,
            "cache_eviction_bytes": 1 << 30,
            "timer": "repository FFTS device-interval union",
            "clock_policy": "platform-default",
            "formal_locked_protocol": False,
            "samples_ms": values,
            "median_ms": statistics.median(values),
            "latency_ms": statistics.mean(values),
            "min_ms": min(values),
            "max_ms": max(values),
            "records": samples,
        }


class EventTimer(SiteTimer):
    """Reference-only stream elapsed time, including launch gaps; never FFTS busy time."""

    def measure(self, fn, args=(), *, reset=None, name="call"):
        import torch

        values = []
        frequencies = []
        for index in range(-3, 15):
            if reset is not None:
                reset()
            self.flush(self.buffer)
            torch.npu.synchronize()
            if index < 0:
                output = fn(*args)
                torch.npu.synchronize()
            else:
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                output = fn(*args)
                end.record()
                end.synchronize()
                values.append(float(start.elapsed_time(end)))
                frequencies.append(clocks())
            del output
        return {
            "protocol": "conv2d-npu-event-reference-v1",
            "timer": "torch.npu.Event stream elapsed time, includes launch gaps",
            "reference_only": True,
            "formal_locked_protocol": False,
            "clock_policy": "platform-default",
            "shared_device": True,
            "warmup": 3,
            "repeats": 15,
            "cache_eviction_bytes": 1 << 30,
            "samples_ms": values,
            "median_ms": statistics.median(values),
            "latency_ms": statistics.mean(values),
            "min_ms": min(values),
            "max_ms": max(values),
            "clocks": frequencies,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--case-regex")
    parser.add_argument("--timer", choices=["profiler", "event"], default="profiler")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    from benchmarks.ascend.guard import require_reservation

    reservation = require_reservation()
    torch = setup()
    from benchmarks.api import cases
    import re

    code_root = ROOT / "src/tileops/kernels/ascend/convolution"
    source_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(code_root.rglob("*"))
        if p.is_file() and p.suffix in (".py", ".h")
    }
    dump(
        args.run_dir / "environment.json",
        {
            "reservation": reservation,
            "shared_device_authorized": True,
            "timer": args.timer,
            "formal_locked_protocol": False,
            "clock_policy": "platform-default",
            "python": sys.version,
            "packages": {
                n: importlib.metadata.version(n)
                for n in ["torch", "torch-npu", "tilelang"]
            },
            "source_sha256": source_hashes,
            "clocks_before": clocks(),
            "npu_smi_before": subprocess.check_output(["npu-smi", "info"], text=True),
            "compute_peak_flops": COMPUTE_PEAK,
            "hbm_peak_bytes_s": HBM_PEAK,
        },
    )
    timer_class = EventTimer if args.timer == "event" else SiteTimer
    timer = timer_class(args.run_dir / "profiles")
    rows = []
    for case in cases("Conv2dFwdOp"):
        if args.case_regex and not re.search(args.case_regex, case.id):
            continue
        torch.manual_seed(seed(case.id))
        inputs = case.inputs
        implementations = {}
        for tag in ["baseline", "optimized"]:
            op = PublicConv2d(tag, **case.arguments)
            # Builds the public Op and includes all packing/staging on every timed call.
            result = op(*inputs)
            torch.npu.synchronize()
            del result
            flops, num_bytes = map(int, op.eval_roofline())
            measurement = timer.measure(op.op, inputs, name=case.id + "/" + tag)
            seconds = measurement["median_ms"] / 1000
            implementations[tag] = {
                "measurement": measurement,
                "mfu": flops / seconds / COMPUTE_PEAK,
                "mbu": num_bytes / seconds / HBM_PEAK,
                "mbu_basis": "effective logical bytes from conv_roofline; not physical HBM traffic",
            }
            print(case.id, tag, measurement["median_ms"], flush=True)
        row = {
            "case": case.id,
            "seed": seed(case.id),
            "params": case.params,
            "flops": flops,
            "bytes": num_bytes,
            "implementations": implementations,
        }
        rows.append(row)
        with (args.run_dir / "results.jsonl").open("a") as handle:
            handle.write(json.dumps(row, default=str) + "\n")
        case._release()
    total_f = sum(r["flops"] for r in rows)
    total_b = sum(r["bytes"] for r in rows)
    summary = {}
    for tag in ["baseline", "optimized"]:
        seconds = (
            sum(r["implementations"][tag]["measurement"]["median_ms"] for r in rows)
            / 1000
        )
        summary[tag] = {
            "total_latency_ms": seconds * 1000,
            "mfu": total_f / seconds / COMPUTE_PEAK,
            "mbu": total_b / seconds / HBM_PEAK,
        }
    dump(
        args.run_dir / "result.json",
        {
            "status": "reference-measured" if args.timer == "event" else "measured",
            "timer": args.timer,
            "cases": len(rows),
            "flops": total_f,
            "bytes": total_b,
            "shared_device": True,
            "formal_locked_protocol": False,
            "compute_peak_flops": COMPUTE_PEAK,
            "hbm_peak_bytes_s": HBM_PEAK,
            "summary": summary,
            "clocks_after": clocks(),
            "npu_smi_after": subprocess.check_output(["npu-smi", "info"], text=True),
        },
    )


if __name__ == "__main__":
    main()
