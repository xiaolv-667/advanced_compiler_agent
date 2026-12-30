"""Run the supplemental GQA forward cases on an exclusively reserved NPU."""

import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from workloads.device import set_run_device


def main():
    set_run_device("npu")
    from tests.workload_test_base import TestBase
    from tileops.attention import GQADenseWithLSEFwdOp
    from tileops.kernels.ascend.attention import gqa_lse
    from workloads.attention.gqa.dense import GQADenseWithLSECall
    from workloads.workload_base import manifest_call

    root = Path(__file__).resolve().parents[1]
    if Path(gqa_lse.__file__).read_bytes() != (root / "kernel/gqa_lse.py").read_bytes():
        raise RuntimeError("Loaded kernel differs from the delivery snapshot")
    checks = json.loads((root / "perf/kda_950pr_20261222.json").read_text(encoding="utf-8"))["checks"]
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    seeds = {"shp": 5370, "mhp": 5360, "adj": 4720, "edge": 750, "supp": 3710}
    total = 0
    for group, seed in seeds.items():
        for row in checks[group]:
            fields = ("B", "S_q", "S_kv", "H", "H_kv", "D", "is_causal", "sm_scale")
            args = {key: row[key] for key in fields if key in row}
            torch.manual_seed(seed + row["case"])
            call = manifest_call("GQADenseWithLSEFwdOp", {"T": row["dtype"]}, **args)
            workload = GQADenseWithLSECall(call)
            op = GQADenseWithLSEFwdOp(**workload.arguments())
            TestBase.check(workload, op, *workload.gen_inputs())
            total += 1
        torch.npu.synchronize()
    if total != 41:
        raise RuntimeError(f"Expected 41 supplemental cases, found {total}")
    print(f"Passed {total} supplemental cases")


if __name__ == "__main__":
    main()
