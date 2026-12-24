"""Unlocked, single-tenant HiDevLab MoE development run. Never a formal receipt.

python moe.py --root TileOPs-ascend950 --out runs/b1
python moe.py --root TileOPs-ascend950 --op experts --out runs/gpt
python moe.py --root TileOPs-ascend950 --op both --all --out runs/baseline
"""

import argparse
import gc
import hashlib
import json
import statistics
import sys
import traceback
from pathlib import Path

EXPERTS = "FusedMoEExpertsFwdOp"
FWD = "FusedMoEFwdOp"
SMOKE = {EXPERTS: "gpt-oss-20b-prefill-bfloat16", FWD: "qwen3-30b-decode-b1-bfloat16"}
EXPECTED = {EXPERTS: 11, FWD: 12}
MBU_PEAK = 1.6e12
MFU_PEAK = 378.4704e12


def manifest_cases(name):
    # Same expansion as benchmarks.api.cases, only import the MoE family.
    from benchmarks._cases.moe import ENTRIES
    from benchmarks.api import Case
    from tileops.manifest import load_adts, load_manifest, load_workloads
    from tileops.manifest.plan import entry_plan
    from tileops.manifest.workload import instantiate

    plan = entry_plan(name, load_manifest()[name], load_adts(), resolve=False)
    result = {}
    for row in load_workloads(name):
        for dtype in row["dtype_cases"]:
            call = instantiate(plan, row, dtype)
            result[call.case_id] = Case(call.case_id, call, ENTRIES[name])
    if len(result) != EXPECTED[name]:
        raise ValueError(f"{name}: manifest changed, got {len(result)} distinct cases")
    return result


class DevTimer:
    """Reuse the team's NPU profiler windows and device interval union, without clock control."""

    def __init__(self, directory):
        import torch
        from benchmarks.ascend.timing import FLUSH_BYTES, FLUSH_NAME, _profile, _parse_ffts_profile
        from tilelang.profiler.msprof import get_msprof_cache_flush_kernel

        self.directory = directory
        self.buffer = torch.empty(FLUSH_BYTES // 4, dtype=torch.int32, device="npu")
        self.flush = get_msprof_cache_flush_kernel(FLUSH_BYTES // 4, "int32")
        with _profile(directory / "flush-check") as prof:
            self.flush(self.buffer)
            torch.npu.synchronize()
            prof.step()
        _parse_ffts_profile(Path(prof.prof_if.prof_path), 1, exclude_name_marker=FLUSH_NAME,
                            require_marker_seen=True)

    def measure(self, fn, args, *, reset, name):
        import torch
        from benchmarks.ascend.profile_parser import _resolve_kernel_names
        from benchmarks.ascend.timing import FLUSH_NAME, _profile, _parse_ffts_profile

        # Observe the actual dispatcher during the first warmup only. No trace in timed calls.
        launches = []

        def observe(frame, event, arg):
            if event == "call" and frame.f_globals.get("__name__", "").startswith("tileops.kernels.ascend.moe."):
                if frame.f_code.co_name.startswith("run_"):
                    launches.append({"function": frame.f_code.co_name, "skew": frame.f_locals.get("skew")})

        records = []
        for i in range(-2, 5):
            if reset is not None:
                reset()
            self.flush(self.buffer)
            torch.npu.synchronize()
            if i < 0:
                previous = sys.getprofile()
                if i == -2:
                    sys.setprofile(observe)
                try:
                    output = fn(*args)
                finally:
                    sys.setprofile(previous)
                torch.npu.synchronize()
                del output
                continue
            with _profile(self.directory / name / f"repeat-{i:02d}") as prof:
                output = fn(*args)
                torch.npu.synchronize()
                prof.step()
            del output
            path = Path(prof.prof_if.prof_path)
            row = _parse_ffts_profile(path, 1, exclude_name_marker=FLUSH_NAME)
            if row["profile_excluded_kernel_count"] or row["latency_ms"] <= 0:
                raise RuntimeError("Invalid profile window: flush contamination or no kernel time")
            row["kernel_names"] = sorted(set(_resolve_kernel_names(path).values()))
            records.append(row)
        samples = [r["latency_ms"] for r in records]
        return dict(latency_ms=statistics.mean(samples), samples_ms=samples,
                    records=records, warmup_launches=launches)


def measure_case(name, case, timer, seed):
    import torch
    from benchmarks._cases.moe import ENTRIES
    from benchmarks.ascend.runner import benchmark_case
    import tileops.moe
    from tileops.kernels.ascend.moe import down_post_mega

    torch.manual_seed(seed)
    op = getattr(tileops.moe, name)(**case.arguments)
    impl = ENTRIES[name].binder(op, case)
    result = benchmark_case(case, {"tileops": impl}, timer, name=f"{name}/{case.id}")["tileops"]
    measurement = result["measurement"]
    call = op.last_call
    if name == FWD:
        # No lower-bound substitution for active experts when the routed call is missing.
        call, = call.stages["routed_experts"]
    stages = [k for k, v in call.stages.items() if v]
    launches = [r["function"] for r in measurement["warmup_launches"]]
    backend = "unknown"
    if "run_qwen3_order_fused" in launches:
        backend = "qwen3_order"
    elif "run_down_post_mega" in launches:
        backend = "pre_down_mega" if "run_pre_gate_up_mega" in launches else "down_mega"
    elif "post_permute" in stages:
        backend = "staged"
    elif "indexed_small_route" in stages:
        backend = "indexed"
    idx = call.indices
    shape = (idx["T"], idx["K"], idx["E"], idx["H"], idx["F"],
             str(idx["D"]).removeprefix("torch."), call.present("b_down"))
    eligible = shape in down_post_mega._CONFIGS
    flops, nbytes = op.eval_roofline()
    seconds = measurement["latency_ms"] / 1000
    return dict(status="measured", backend=backend, expert_stages=stages,
                mega_shape=eligible, mega_fallback=eligible and backend == "staged",
                **op.roofline_data_terms(), flops=flops, declared_bytes=nbytes,
                mbu_pct=100 * nbytes / MBU_PEAK / seconds, mfu_pct=100 * flops / MFU_PEAK / seconds,
                correctness=result["correctness"], **measurement)


def summarize(rows, names):
    result = {}
    for name in names:
        measured = [r for r in rows if r["op"] == name and r["status"] == "measured"]
        complete = len({r["case_id"] for r in measured}) == EXPECTED[name]
        summary = dict(measured=len(measured), expected=EXPECTED[name], complete=complete,
                       mega_fallbacks=[r["case_id"] for r in measured if r["mega_fallback"]])
        if complete:
            for key in ("mbu_pct", "mfu_pct", "latency_ms"):
                summary["mean_" + key] = statistics.mean(r[key] for r in measured)
        result[name] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--op", choices=["experts", "fwd", "both"], default="fwd")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--case", action="append", help="Exact case id, repeatable")
    select.add_argument("--all", action="store_true")
    select.add_argument("--list", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path[:0] = [str(root / "src"), str(root)]
    names = {"experts": [EXPERTS], "fwd": [FWD], "both": [EXPERTS, FWD]}[args.op]
    selected = []
    for name in names:
        cases = manifest_cases(name)
        ids = cases if args.all or args.list else (args.case or [SMOKE[name]])
        for cid in dict.fromkeys(ids):
            if cid not in cases:
                parser.error(f"Unknown {name} case {cid}, see --list")
            selected.append((name, cases[cid]))
    if args.list:
        for name, case in selected:
            print(name, case.id)
        return 0
    if not args.out:
        parser.error("--out must be a new directory")

    import torch
    import torch_npu
    import tilelang
    import tileops.ascend
    from benchmarks.ascend.runner import runtime_versions
    from benchmarks.ascend.timing import FLUSH_BYTES
    from tileops.backend import registry
    from tileops.kernels.ascend.moe import down_post_mega
    from workloads.device import set_run_device

    registry.ensure_loaded()
    if registry.LOAD_FAILURES:
        raise RuntimeError(registry.LOAD_FAILURES)
    set_run_device("npu")
    if torch.npu.device_count() != 1 or "950PR" not in torch.npu.get_device_name(0):
        raise RuntimeError("Requires one dedicated 950PR")
    args.out.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    for folder in ("src/tileops", "benchmarks", "workloads"):
        for path in sorted((root / folder).rglob("*")):
            if path.suffix in {".py", ".yaml"}:
                digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    meta = dict(protocol="development-only-unlocked", metric="mean_device_busy_union_ms",
                warmup=2, repeats=5, flush_bytes=FLUSH_BYTES, mbu_peak=MBU_PEAK, mfu_peak=MFU_PEAK,
                device=torch.npu.get_device_name(0), python=sys.version, torch=torch.__version__,
                torch_npu=torch_npu.__version__, tilelang=tilelang.__version__, tilelang_path=tilelang.__file__,
                cann=runtime_versions(torch_npu.utils.get_cann_version),
                scoped_mix=down_post_mega.compiler_ready(), source_sha256=digest.hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                selected=[(n, c.id) for n, c in selected])
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, default=str), flush=True)
    timer = DevTimer(args.out / "profiles")
    rows = []
    with (args.out / "results.jsonl").open("x") as log:
        for name, case in selected:
            seed = int.from_bytes(hashlib.sha256(f"{name}::{case.id}".encode()).digest()[:4], "little")
            row = dict(op=name, case_id=case.id, params=case.params, seed=seed)
            print("RUN", name, case.id, flush=True)
            try:
                row.update(measure_case(name, case, timer, seed))
            except Exception:
                row.update(status="failed", error=traceback.format_exc())
            log.write(json.dumps(row, default=str) + "\n")
            log.flush()
            rows.append(row)
            summary = summarize(rows, names)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
            if row["status"] == "failed":
                print(row["error"], file=sys.stderr)
                return 1
            print(row["backend"], f"{row['latency_ms']:.5f} ms MBU {row['mbu_pct']:.3f}%", flush=True)
            case._release()
            gc.collect()
            torch.npu.empty_cache()
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
