#!/usr/bin/env python3
"""Measure the public NPU op and the imported old NPU baseline, without numerical checks."""

import argparse
import contextlib
import ctypes
import hashlib
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "TileOPs-ascend950"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def clocks():
    from benchmarks.ascend.clocks import _Frequency

    driver = ctypes.CDLL("/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so")
    values = []
    for component in (0, 1):
        info = _Frequency()
        rc = driver.dsmi_get_aicore_info(
            (component << 16) | int(os.environ["TILEOPS_PHYSICAL_DEVICE"]),
            ctypes.byref(info),
        )
        values.append(
            {"rc": rc, "rated_mhz": info.rated_mhz, "current_mhz": info.current_mhz}
        )
    return values


@contextlib.contextmanager
def profile_window(path):
    import torch_npu

    path.mkdir(parents=True, exist_ok=False)
    previous = os.environ.get("ASCEND_WORK_PATH")
    os.environ["ASCEND_WORK_PATH"] = str(path)
    try:
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(
                wait=0, warmup=0, active=1, repeat=1, skip_first=0
            ),
            on_trace_ready=lambda prof: None,
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                l2_cache=False,
                data_simplification=False,
            ),
        ) as prof:
            yield prof
    finally:
        if previous is None:
            os.environ.pop("ASCEND_WORK_PATH", None)
        else:
            os.environ["ASCEND_WORK_PATH"] = previous


class SiteTimer:
    def __init__(self, root):
        import torch
        from tilelang.profiler.msprof import get_msprof_cache_flush_kernel

        self.root = root
        self.buffer = torch.empty((1 << 30) // 4, dtype=torch.int32, device="npu")
        self.flush = get_msprof_cache_flush_kernel((1 << 30) // 4, "int32")

    def measure(self, fn, args=(), *, reset=None, name="call"):
        import torch

        from benchmarks.ascend.profile_parser import _parse_ffts_profile
        from benchmarks.ascend.timing import FLUSH_NAME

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
            "protocol": "moe-fp8-site-profiler-platform-clock-v1",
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--case-regex", default=".")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    from benchmarks.ascend import guard

    device = int(os.environ["TILEOPS_PHYSICAL_DEVICE"])
    if device not in range(4):
        raise RuntimeError("Only physical cards 0 through 3 are authorized")
    # The checker reads this module constant. Point it at the same per-card
    # reservation held by the site's guard, without changing the framework file.
    guard.LOCK_PATH = Path(f"/run/lock/ascend-npu/device-{device}.lock")
    reservation = guard.require_reservation()
    if reservation.get("device") != device:
        raise RuntimeError("Reservation does not match the selected physical card")
    import re

    import baseline_kernel
    import torch
    import torch_npu  # noqa: F401 - registers the NPU device backend

    import tileops.ascend  # noqa: F401 - registers the Ascend kernels
    from benchmarks.api import cases
    from tileops.moe import MoEGroupedGemmFP8FwdOp
    from workloads.device import set_run_device

    set_run_device("npu")
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    code = ROOT / "src/tileops/kernels/ascend/moe/grouped_gemm_fp8.py"
    code_hash = hashlib.sha256(code.read_bytes()).hexdigest()
    dump(
        args.run_dir / "environment.json",
        {
            "reservation": reservation,
            "python": sys.version,
            "packages": {
                n: importlib.metadata.version(n)
                for n in ["torch", "torch-npu", "tilelang"]
            },
            "kernel_sha256": code_hash,
            "baseline_sha256": hashlib.sha256(
                Path(baseline_kernel.__file__).read_bytes()
            ).hexdigest(),
            "tileops_path": str(ROOT),
            "physical_device": device,
            "clock_policy": "platform-default",
            "formal_locked_protocol": False,
            "numerical_validation": "not_run_at_user_request",
            "clocks_before": clocks(),
            "npu_smi_before": subprocess.check_output(["npu-smi", "info"], text=True),
        },
    )
    timer = SiteTimer(args.run_dir / "profiles")
    rows = []
    for case in cases("MoEGroupedGemmFP8FwdOp"):
        if not re.search(args.case_regex, case.id):
            continue
        seed = int.from_bytes(
            hashlib.sha256(f"MoEGroupedGemmFP8FwdOp::{case.id}".encode()).digest()[:4],
            "little",
        )
        torch.manual_seed(seed)
        inputs = case.inputs
        a, a_scale, b, b_scale, counts = inputs
        groups, max_m, k = a.shape
        n = b.shape[1]
        metadata = counts.cpu().tolist()
        valid_rows = sum(max(0, min(int(v), max_m)) for v in metadata)
        active_experts = sum(int(v) > 0 for v in metadata)
        op = MoEGroupedGemmFP8FwdOp(**case.arguments)
        old_kernel = baseline_kernel._compile(groups, max_m, n, k, 28)

        def baseline(a, a_scale, b, b_scale, counts, _kernel=old_kernel):
            result = torch.empty(
                (groups, max_m, n), dtype=torch.bfloat16, device=a.device
            )
            _kernel(a, a_scale, b, b_scale, counts, result)
            return result

        measurements = {}
        for tag, fn in [("baseline", baseline), ("C12", op)]:
            print("MEASURING", case.id, tag, flush=True)
            measurements[tag] = timer.measure(fn, inputs, name=f"{case.id}/{tag}")
            print(
                "MEASURED",
                case.id,
                tag,
                measurements[tag]["median_ms"] * 1000,
                "us",
                flush=True,
            )
        flops = 2 * valid_rows * n * k
        model_flops, model_bytes = map(int, op.eval_roofline())
        if model_flops != flops:
            raise RuntimeError("Manifest FLOPs disagree with clamped valid rows")
        peak = 28 * 16384 * 1.65e9
        for measurement in measurements.values():
            measurement["mfu"] = flops / (measurement["median_ms"] / 1000) / peak
        row = {
            "case": case.id,
            "seed": seed,
            "params": case.params,
            "valid_rows": valid_rows,
            "active_experts": active_experts,
            "flops": flops,
            "logical_bytes_for_roofline_only": model_bytes,
            "compute_peak_flops": peak,
            "bandwidth_reference_B_s": 1.6e12,
            "cold_weight_only_mfu_upper": min(
                1.0, flops * 1.6e12 / (active_experts * n * k * peak)
            ),
            "implementations": measurements,
        }
        rows.append(row)
        dump(args.run_dir / "result.json", rows)
        case._release()
        del inputs, a, a_scale, b, b_scale, counts, op, old_kernel
        torch.npu.empty_cache()
    if hashlib.sha256(code.read_bytes()).hexdigest() != code_hash:
        raise RuntimeError("Kernel changed during measurement")
    dump(
        args.run_dir / "receipt.json",
        {
            "status": "measured",
            "cases": len(rows),
            "kernel_sha256": code_hash,
            "numerical_validation": "not_run_at_user_request",
            "formal_locked_protocol": False,
            "npu_smi_after": subprocess.check_output(["npu-smi", "info"], text=True),
        },
    )


if __name__ == "__main__":
    main()
