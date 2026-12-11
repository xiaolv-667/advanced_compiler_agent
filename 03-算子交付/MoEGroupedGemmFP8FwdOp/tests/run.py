#!/usr/bin/env python3
"""Validate the public NPU op against the repository's FP32 CPU reference."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

import tileops.ascend  # noqa: F401 - registers the Ascend kernels
from benchmarks.api import cases
from tileops.ops.moe import MaskedLayoutSpec, MoEGroupedGemmFP8FwdOp
from workloads.device import set_run_device
from workloads.gemm import fp8_matmul_verification
from workloads.moe import MoEGroupedGemmFP8Workload
from workloads.numerics import compare_outputs
from workloads.workload_base import manifest_call

OP = "MoEGroupedGemmFP8FwdOp"
ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "TileOPs-ascend950/src/tileops/kernels/ascend/moe/grouped_gemm_fp8.py"
SENTINEL, GUARD = -12288.0, 4096


def seed_for(label):
    seed = int.from_bytes(
        hashlib.sha256(f"{OP}::{label}".encode()).digest()[:4], "little"
    )
    torch.manual_seed(seed)
    return seed


def workload_for(max_m, counts, n=256, k=512):
    workload = MoEGroupedGemmFP8Workload(
        manifest_call(
            OP,
            layout={"masked": {"max_m": max_m}},
            E=len(counts),
            N=n,
            K=k,
            T=len(counts) * max_m // 2,
        )
    )
    *operands, metadata = workload.gen_inputs()
    return workload, (
        *operands,
        torch.tensor(counts, dtype=torch.int32, device=metadata.device),
    )


def compare_reference(workload, inputs, got):
    """Use ref_program unchanged, one expert at a time to bound CPU memory."""
    max_m = inputs[0].shape[1]
    counts = inputs[-1].cpu().clamp(0, max_m)
    expected = torch.empty(got.shape, dtype=torch.bfloat16, device="cpu")
    for group, count in enumerate(counts.tolist()):
        if count:
            single = tuple(t[group : group + 1].cpu() for t in inputs[:-1])
            expected[group : group + 1] = workload.ref_program(
                *single, counts[group : group + 1]
            )
    actual = got.cpu()
    # verification reads operand shapes and metadata, so CPU metadata yields its CPU mask.
    compare_outputs(actual, expected, workload.verification(*inputs[:-1], counts))
    mask = torch.arange(max_m)[None, :] < counts[:, None]
    lhs, rhs = actual[mask].float(), expected[mask].float()
    tolerance = fp8_matmul_verification(inputs[0].shape[-1])
    error = (lhs - rhs).abs()
    limit = tolerance.atol + tolerance.rtol * rhs.abs()
    return {
        "valid_rows": int(counts.sum()),
        "compared_elements": lhs.numel(),
        "rtol": tolerance.rtol,
        "atol": tolerance.atol,
        "max_abs_error": error.max().item() if error.numel() else 0.0,
        "max_error_over_tolerance": (error / limit).max().item()
        if error.numel()
        else 0.0,
    }


def guarded_output(op, workload, inputs):
    a, b = inputs[0], inputs[2]
    shape = (*a.shape[:-1], b.shape[1])
    flat = torch.full(
        (a.shape[0] * a.shape[1] * b.shape[1] + GUARD,),
        SENTINEL,
        dtype=torch.bfloat16,
        device=a.device,
    )
    out = flat[:-GUARD].view(shape)
    result = op(*inputs, out=out)
    assert result is out and result.dtype == torch.bfloat16 and result.shape == shape
    assert bool((flat[-GUARD:] == SENTINEL).all()), "output guard overwritten"
    return compare_reference(workload, inputs, result)


def formal_case(case):
    try:
        inputs = case.inputs
        op = MoEGroupedGemmFP8FwdOp(**case.arguments)
        result = op(*inputs)
        assert result.shape == (*inputs[0].shape[:-1], inputs[2].shape[1])
        assert result.dtype == torch.bfloat16
        return compare_reference(case.workload, inputs, result)
    finally:
        case._release()


def boundary_case(max_m, counts, n, k):
    workload, inputs = workload_for(max_m, counts, n, k)
    return guarded_output(
        MoEGroupedGemmFP8FwdOp(MaskedLayoutSpec(max_m=max_m)), workload, inputs
    )


def alias_case(name, overlap):
    workload, args = workload_for(64, [64, 64], 128, 128)
    inputs = dict(
        zip(("a", "a_scale", "b", "b_scale", "layout_metadata"), args, strict=True)
    )
    source = inputs[name]
    out_bytes = 2 * 64 * 128 * 2
    workspace = torch.zeros(
        out_bytes + source.nbytes, dtype=torch.uint8, device=source.device
    )
    start = out_bytes - (source.element_size() if overlap else 0)
    raw_input = workspace[start : start + source.nbytes]
    raw_input.copy_(source.view(torch.uint8).reshape(-1))
    # The installed NPU DLPack bridge supports uint8, but not a native FP8 code.
    inputs[name] = torch.from_dlpack(raw_input).view(source.dtype).view(source.shape)
    out = torch.from_dlpack(workspace[:out_bytes].view(torch.bfloat16).view(2, 64, 128))
    before = workspace.cpu().clone()
    op = MoEGroupedGemmFP8FwdOp(**workload.call.arguments({}))
    if overlap:
        try:
            op(**inputs, out=out)
        except ValueError as error:
            assert f"out must not overlap {name}" in str(error), str(error)
        else:
            raise AssertionError("overlapping output was accepted")
        assert torch.equal(workspace.cpu(), before), (
            "rejected call modified the workspace"
        )
        return {"expected_rejection": True, "workspace_preserved": True}
    assert op(**inputs, out=out) is out
    detail = compare_reference(workload, tuple(inputs.values()), out)
    assert torch.equal(workspace[out_bytes:].cpu(), before[out_bytes:]), (
        "input modified"
    )
    return {**detail, "input_preserved": True}


def wrong_dtype():
    workload, inputs = workload_for(64, [64, 64], 128, 128)
    op = MoEGroupedGemmFP8FwdOp(**workload.call.arguments({}))
    try:
        op(inputs[0].view(torch.float8_e5m2), *inputs[1:])
    except ValueError as error:
        assert "float8_e4m3fn" in str(error), str(error)
        return {"expected_rejection": True}
    raise AssertionError("unsupported FP8 dtype was accepted")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    device = int(os.environ["TILEOPS_PHYSICAL_DEVICE"])
    if device not in range(4):
        raise RuntimeError("only physical cards 0 through 3 are authorized")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    set_run_device("npu")
    kernel_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    report = {
        "op": OP,
        "physical_device": device,
        "kernel_sha256": kernel_hash,
        "kernel_commit": subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", str(SOURCE)], cwd=ROOT, text=True
        ).strip(),
        "reference": "repository workload.ref_program; CPU FP32 dequantization and GEMM, one expert at a time",
        "comparison": "repository workload.verification; all valid rows after metadata clamp",
        "gpu_npu_comparison": "not_run_at_user_request",
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "torch-npu", "tilelang")
        },
        "tests": [],
        "status": "running",
        "npu_smi_before": subprocess.check_output(["npu-smi", "info"], text=True),
    }

    def save():
        (args.run_dir / "result.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        )

    def check(label, kind, fn):
        seed = seed_for(label)
        start = time.monotonic()
        print("RUN", label, flush=True)
        row = {"case": label, "kind": kind, "seed": seed}
        try:
            row.update(fn())
            torch.npu.synchronize()
            row["status"] = "passed"
        except Exception as error:
            row.update(
                status="failed", error=str(error), traceback=traceback.format_exc()
            )
        row["elapsed_s"] = time.monotonic() - start
        report["tests"].append(row)
        save()
        print(row["status"].upper(), label, row.get("error", ""), flush=True)
        torch.npu.empty_cache()

    for case in cases(OP):
        check(case.id, "manifest", lambda case=case: formal_case(case))
    for max_m, counts, n, k in [
        (64, [64, 0, 1, 99], 128, 128),
        (65, [65, 0, 64, 1], 256, 256),
        (128, [128, -1000, 1, 0], 256, 512),
        (129, [0, 1, 64, 65, 129, 200], 256, 512),
        (100, [100, 0, 100], 256, 512),
        (1152, [1100], 256, 128),
        (0, [0, 0], 128, 128),
    ]:
        check(
            f"boundary-m{max_m}-n{n}-k{k}",
            "boundary",
            lambda: boundary_case(max_m, counts, n, k),
        )
    for overlap in (True, False):
        for name in ("a", "a_scale", "b", "b_scale", "layout_metadata"):
            check(
                f"{'overlap' if overlap else 'adjacent'}-{name}",
                "buffer_contract",
                lambda: alias_case(name, overlap),
            )
    check("reject-e5m2", "dtype_contract", wrong_dtype)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == kernel_hash
    report["passed"] = sum(row["status"] == "passed" for row in report["tests"])
    report["failed"] = len(report["tests"]) - report["passed"]
    report["status"] = "passed" if report["failed"] == 0 else "failed"
    report["npu_smi_after"] = subprocess.check_output(["npu-smi", "info"], text=True)
    save()
    print("SUMMARY", report["passed"], "passed", report["failed"], "failed", flush=True)
    return int(report["failed"] != 0)


if __name__ == "__main__":
    sys.exit(main())
