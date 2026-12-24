"""Numeric probe for the SSD L2 load-policy arm (gate TILEOPS_SSD_LOAD).

Builds the load-variant builders directly with load_l2=env and compares them bit-wise
with the current default chain (`select_run`) on the 6 manifest cases + 2 extra shapes.
Run: cd TileOPs-ascend950; PYTHONPATH=$PWD/src:$PWD python ../work/perf/ssd_load_probe.py
"""

import os
import sys

import torch

torch.npu  # noqa: B018
import torch_npu  # noqa: F401,E402

from tileops.kernels.ascend.mamba.ssd_passing_route import select_run
from tileops.kernels.ascend.mamba.ssd_passing_simd_mh_l2ld import (
    passing_simd_mh as mh_ld,
)
from tileops.kernels.ascend.mamba.ssd_passing_tuned_l2ld import (
    passing_tuned as tuned_ld,
)

CASES = {
    "mamba2-1p3b-float16": (1, 16, 64, 128, torch.float16, False),
    "mamba2-1p3b-bfloat16": (1, 16, 64, 128, torch.bfloat16, False),
    "mamba2-2p7b-float16": (2, 128, 80, 128, torch.float16, False),
    "mamba2-1p3b-init-float16": (1, 16, 64, 128, torch.float16, True),
    "mamba2-1p3b-init-bfloat16": (1, 16, 64, 128, torch.bfloat16, True),
    "mamba2-1p3b-flat-float32": (1, 16, 64, 8192, torch.float32, True),
    "t-d64-fp16": (1, 2, 4, 64, torch.float16, True),
    "t-b2-c4-bf16": (2, 4, 8, 128, torch.bfloat16, True),
}


def load_env(name, default):
    raw = os.environ.get(name)
    return default if raw is None or raw.strip() == "" else int(raw)


def build_b(b, ch, h, n, dtype, init_on):
    load_l2 = load_env("TILEOPS_SSD_LOAD_L2", 4)
    store_l2 = load_env("TILEOPS_SSD_LOAD_STORE", 0)
    if ch > 16:
        return tuned_ld(
            b, ch, h, n, dtype, init_on, 40, 512, 32, store_l2=store_l2, load_l2=load_l2
        )
    if n % 64:
        return None
    if dtype == "float32":
        works = b * h * (n // 1024) if n >= 1024 else 0
        return mh_ld(
            b, ch, h, n, dtype, init_on, blocks=works or None, fast_exp=False,
            store_l2=store_l2, cols=0, load_l2=load_l2,
        )
    c2 = 2 * n
    works = b * (h // 2)
    return mh_ld(
        b, ch, h, n, dtype, init_on,
        blocks=min(works, 56) if works > 56 else works,
        fast_exp=True, store_l2=store_l2, cols=c2, load_l2=load_l2,
    )


def main():
    rc = 0
    only = os.environ.get("PROBE_CASES", "")
    for name, (b, ch, h, n, dt, init_on) in CASES.items():
        if only and name not in only.split(","):
            continue
        torch.manual_seed(1234)
        x = torch.randn(b, ch, h, n, dtype=dt, device="npu") * 0.1
        a = -torch.rand(b, h, ch, dtype=torch.float32, device="npu").cumsum(-1)
        init = (
            torch.randn(b, h, n, dtype=torch.float32, device="npu") * 0.1
            if init_on else None
        )
        init_arg = (
            init.view(b, h * n).contiguous() if init is not None
            else torch.zeros(b, h * n, dtype=torch.float32, device="npu")
        )
        xf = x.view(b, ch, h * n)
        af = a.contiguous()
        dtype = str(dt).replace("torch.", "")
        k_a, kind = select_run(b, ch, h, n, dtype, init_on)
        a_prev, a_fin = k_a(xf, af, init_arg)
        k_b = build_b(b, ch, h, n, dtype, init_on)
        b_prev, b_fin = k_b(xf, af, init_arg)
        torch.npu.synchronize()
        bit = (torch.equal(a_prev, b_prev), torch.equal(a_fin, b_fin))
        d = (
            (a_prev - b_prev).abs().max().item(),
            (a_fin - b_fin).abs().max().item(),
        )
        nan = bool(torch.isnan(b_prev).any() or torch.isnan(b_fin).any())
        print(
            f"[{name}] A={kind} B-load={load_env('TILEOPS_SSD_LOAD_L2', 4)} "
            f"bit={bit} maxdiff={d[0]:.3e}/{d[1]:.3e} nan={nan}",
            flush=True,
        )
        if nan or not (bit[0] and bit[1]):
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
