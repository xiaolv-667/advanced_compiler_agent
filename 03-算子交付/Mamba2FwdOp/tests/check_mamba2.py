"""Mamba2 子算子改动后的快速验证 + 计时（比 pytest 全套快）。

判据与 tests/ops/test_mamba2_ascend.py 一致：compare_outputs(got, ref, mamba2_verification)。
覆盖小 shape（fp16/bf16）与大 shape（B8 S4096 H32 N128），并给出各子算子耗时。

用法：bash work/perf/run.sh python work/perf/check_mamba2.py [--skip-big]
"""

import argparse
import statistics
import sys
import time

import torch

torch.npu  # noqa: B018
import torch_npu  # noqa: F401,E402

from tileops.ops import Mamba2FwdOp  # noqa: E402
from workloads.device import set_run_device  # noqa: E402
from workloads.mamba import mamba2_fwd_ref, mamba2_verification  # noqa: E402
from workloads.numerics import compare_outputs  # noqa: E402

# (id, dtype, batch, seqlen, n_heads, d_head, d_state, n_groups, chunk)
_CASES = [
    ("fp16", torch.float16, 1, 256, 4, 64, 32, 1, 256),
    ("bf16", torch.bfloat16, 1, 256, 4, 64, 32, 1, 256),
    ("fp16-wide", torch.float16, 2, 512, 8, 64, 64, 2, 256),
    ("bf16-n128", torch.bfloat16, 1, 512, 4, 64, 128, 1, 256),
    ("fp16-big", torch.float16, 8, 4096, 32, 64, 128, 8, 256),
]


def amort(fn, n=10, warmup=2) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e3 / n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-big", action="store_true")
    args = ap.parse_args()
    set_run_device("npu")
    fails = 0
    total = 0
    for name, dtype, batch, seqlen, n_heads, d_head, d_state, n_groups, chunk in _CASES:
        if args.skip_big and name == "fp16-big":
            continue
        total += 1
        torch.manual_seed(42)
        dev = "npu"
        x = torch.randn(batch, seqlen, n_heads, d_head, dtype=dtype, device=dev) * 0.1
        dt_raw = torch.randn(batch, seqlen, n_heads, dtype=torch.float32, device=dev) * 0.5
        A = -torch.rand(n_heads, dtype=torch.float32, device=dev)
        B = torch.randn(batch, seqlen, n_groups, d_state, dtype=dtype, device=dev) * 0.1
        C = torch.randn(batch, seqlen, n_groups, d_state, dtype=dtype, device=dev) * 0.1
        dt_bias = torch.randn(n_heads, dtype=torch.float32, device=dev) * 0.1
        op = Mamba2FwdOp(chunk_size=chunk, dt_softplus=True)
        try:
            got = op(x, dt_raw, A, B, C, dt_bias=dt_bias)
            expected = mamba2_fwd_ref(x, dt_raw, A, B, C, dt_bias, chunk, dt_softplus=True)
            compare_outputs(got, expected, mamba2_verification(dtype))
            ms = amort(lambda: op(x, dt_raw, A, B, C, dt_bias=dt_bias))
            print(f"PASS {name:12s} {ms:9.3f} ms", flush=True)
        except Exception as exc:  # noqa: BLE001
            fails += 1
            print(f"FAIL {name:12s} {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    print(f"{total - fails}/{total} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
