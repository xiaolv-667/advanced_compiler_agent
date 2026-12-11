"""Measure both KDA implementations with the repository's profiler timer.

The user confirmed no other active workloads and requested default frequency.
Existing idle device contexts are recorded; the cooperative reservation and
zero-utilization preflight remain enabled. Correctness/precision runs are waived.
"""

import argparse
import ctypes
import hashlib
import json
import os
import statistics
import sys
import traceback
from pathlib import Path


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--case-regex", default="")
    parser.add_argument("--timer", choices=("profiler", "event"), default="profiler")
    args = parser.parse_args()
    print(f"KDA runner pid={os.getpid()} pgid={os.getpgid(0)}", flush=True)
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).resolve().parents[1]
    root = package.parents[1] / "TileOPs-ascend950"
    sys.path[:0] = [str(root / "src"), str(root), str(package / "perf")]

    import re
    import torch
    import torch_npu
    from benchmarks.ascend import guard
    from benchmarks.ascend.clocks import _Frequency
    from benchmarks.ascend.timing import ProfilerTimer
    from benchmarks.api import cases
    from tileops.kernels.linear_attention.call_spec import KDACall
    from tileops.ops import KDAFwdOp
    from workloads.device import set_run_device
    from baseline.kernel import BaselineKDAKernel

    class BaselineKDAFwdOp(KDAFwdOp):
        kernel_types = {"baseline": BaselineKDAKernel}

    device = int(os.environ["TILEOPS_PHYSICAL_DEVICE"])
    guard.LOCK_PATH = Path(f"/run/lock/ascend-npu/device-{device}.lock")
    reservation = guard.require_reservation()
    torch.npu.set_device(0)
    print("KDA NPU context initialized", flush=True)
    set_run_device(torch.device("npu:0"))

    class ClockSampler:
        def __init__(self):
            self.driver = ctypes.CDLL("/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so")
            self.driver.dsmi_get_aicore_info.argtypes = [ctypes.c_int, ctypes.POINTER(_Frequency)]
            self.driver.dsmi_get_aicore_info.restype = ctypes.c_int
            self.samples = []

        def check(self):
            values = []
            for component in (0, 1):
                info = _Frequency()
                rc = self.driver.dsmi_get_aicore_info((component << 16) | device, ctypes.byref(info))
                if rc:
                    raise RuntimeError(f"Frequency read failed: component={component}, rc={rc}")
                values.append({"rated_mhz": info.rated_mhz, "current_mhz": info.current_mhz})
            self.samples.append(values)
            return values

    class EventTimer:
        """Explicit stream-span benchmark; includes device idle gaps between launches."""

        def __init__(self, clocks):
            from tilelang.profiler.msprof import get_msprof_cache_flush_kernel
            guard.require_reservation()
            self.clocks = clocks
            self.buffer = torch.empty((1 << 30) // 4, dtype=torch.int32, device='npu')
            self.flush = get_msprof_cache_flush_kernel((1 << 30) // 4, 'int32')

        def prepare(self):
            self.flush(self.buffer)
            torch.npu.synchronize()
            self.clocks.check()

        def measure(self, fn, inputs, *, name):
            guard.require_reservation()
            for _ in range(3):
                self.prepare()
                output = fn(*inputs)
                torch.npu.synchronize()
                del output
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            end.record()
            torch.npu.synchronize()
            values = []
            for _ in range(15):
                self.prepare()
                start.record()
                output = fn(*inputs)
                end.record()
                torch.npu.synchronize()
                ms = start.elapsed_time(end)
                if not ms > 0:
                    raise RuntimeError(f'Non-positive NPU event duration for {name}: {ms}')
                values.append(ms)
                del output
                self.clocks.check()
            return {'protocol': protocol, 'timer': 'torch.npu.Event',
                    'metric': 'npu_stream_span_ms', 'warmup': 3, 'repeats': 15,
                    'flush_bytes': 1 << 30, 'latency_ms': statistics.mean(values),
                    'samples_ms': values, 'median_ms': statistics.median(values),
                    'min_ms': min(values), 'max_ms': max(values),
                    'stdev_ms': statistics.stdev(values)}

    paths = list((root / "src/tileops/kernels/ascend/linear_attention").glob("*kda*.py"))
    paths += [root / "src/tileops/kernels/ascend/linear_attention/__init__.py",
              root / "src/tileops/kernels/linear_attention/call_spec.py",
              root / "src/tileops/ops/linear_attention/kda.py",
              root / "src/tileops/manifest/spec/linear_attention.yaml",
              root / "workloads/linear_attention/kda.py",
              root / "benchmarks/ascend/timing.py", root / "benchmarks/ascend/profile_parser.py"]
    paths += list((package / "perf").glob("*.py")) + list((package / "perf/baseline").glob("*.py"))
    paths += [package / "perf/device.json"]
    def fingerprint():
        return {str(p.relative_to(package.parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(paths)}
    before = fingerprint()
    dump(run / "sources.json", before)
    protocol = f"kda-{args.timer}-reserved-default-clock-v1"
    dump(run / "environment.json", {
        "protocol": protocol, "clock_policy": "platform-default; user requested no locking",
        "occupancy_policy": "user confirmed no active workloads; zero-utilization preflight; existing idle contexts allowed",
        "correctness": "not run in this migration, per user scope",
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "python": sys.version, "physical_device": device, "reservation": reservation,
        "runner_pid": os.getpid(), "process_group": os.getpgid(0),
        "warmup": 3, "repeats": 15, "flush_bytes": 1 << 30,
        "timer": args.timer,
        "aggregation": "median of 15 NPU event stream spans" if args.timer == 'event' else "median of 15 raw device-busy interval unions",
    })
    clocks = ClockSampler()
    measured = failed = 0
    try:
        timer = EventTimer(clocks) if args.timer == 'event' else ProfilerTimer(run / "profiles", clocks)
        with (run / "results.jsonl").open("x") as out:
            for case in cases(KDAFwdOp):
                if args.case_regex and not re.search(args.case_regex, case.id):
                    continue
                seed = int.from_bytes(hashlib.sha256(f"KDAFwdOp::{case.id}".encode()).digest()[:4], "little")
                torch.manual_seed(seed)
                row = {"case_id": case.id, "params": case.params, "seed": seed}
                try:
                    inputs = case.inputs
                    q, k, v, g, beta, state, cu, cu_cpu, a_log, dt_bias = inputs
                    p = case.arguments
                    call = KDACall(
                        batch=q.shape[0], seq_len=q.shape[1], sequences=cu.numel()-1 if cu is not None else q.shape[0],
                        heads=q.shape[2], value_heads=v.shape[2], dim_k=q.shape[3], dim_v=v.shape[3],
                        dtype=q.dtype, device=q.device, scale=p['scale'] if p['scale'] is not None else q.shape[3]**-0.5,
                        has_initial_state=state is not None, varlen=cu is not None,
                        state_v_first=p['state_v_first'], l2norm=p['use_qk_l2norm_in_kernel'],
                        gate_in_kernel=p['use_gate_in_kernel'], beta_sigmoid=p['use_beta_sigmoid_in_kernel'],
                        allow_neg_eigval=p['allow_neg_eigval'], bounded_gate=p['lower_bound'] is not None,
                        lower_bound=p['lower_bound'], has_dt_bias=dt_bias is not None,
                    )
                    baseline = BaselineKDAFwdOp(**p)
                    optimized = KDAFwdOp(**p)
                    row['implementations'] = {}
                    for tag, fn in [('baseline', baseline), ('c13b', optimized)]:
                        result = timer.measure(fn, inputs, name=f"{case.id}/{tag}")
                        result['protocol'] = protocol
                        result['acceptance_latency_ms'] = statistics.median(result['samples_ms'])
                        row['implementations'][tag] = result
                    f, repository_bytes = optimized.eval_roofline()
                    io_bytes = sum(t.numel()*t.element_size() for t in inputs if t is not None and t.device.type != 'cpu')
                    io_bytes += v.numel()*v.element_size() + call.sequences*call.value_heads*call.dim_k*call.dim_v*4
                    row.update(status='measured', flops=f, logical_device_bytes=io_bytes,
                               repository_roofline_bytes=repository_bytes)
                    measured += 1
                except Exception:
                    row.update(status='failed', error=traceback.format_exc())
                    failed += 1
                out.write(json.dumps(row, default=str) + '\n')
                out.flush()
                print(case.id, row['status'], flush=True)
                case._release()
        changed = before != fingerprint()
        dump(run / 'result.json', {'status': 'measured' if measured and not failed and not changed else 'failed',
                                  'measured': measured, 'failed': failed, 'source_changed': changed,
                                  'protocol': protocol, 'formal_locked_protocol': False})
        return int(not measured or failed or changed)
    except Exception:
        dump(run / 'result.json', {'status': 'failed', 'measured': measured, 'failed': failed,
                                  'protocol': protocol, 'error': traceback.format_exc()})
        raise
    finally:
        dump(run / 'frequency-readbacks.json', clocks.samples)


if __name__ == '__main__':
    raise SystemExit(main())
