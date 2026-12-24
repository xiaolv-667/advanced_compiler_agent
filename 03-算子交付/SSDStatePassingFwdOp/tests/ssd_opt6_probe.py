"""Bit-exact probe for the FLATBLK gate: SAME input tensors, default vs gate on.

Builds the registry op twice from one materialized input set (route + L2/LOAD chain
installed by kernels/ascend/__init__.py) and compares every output bitwise.
"""
import os, sys
import torch
torch.npu  # noqa
import torch_npu  # noqa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_manifest as bm
from tileops.kernels.ascend.mamba import ssd_passing_route
from tileops.manifest.registry import op_class

ssd_passing_route.install()
opname = "SSDStatePassingFwdOp"
manifest, _adts = bm._manifest()
cls = op_class(opname, manifest[opname])
CASES = ["mamba2-1p3b-float16", "mamba2-1p3b-bfloat16", "mamba2-2p7b-float16",
         "mamba2-1p3b-init-float16", "mamba2-1p3b-init-bfloat16",
         "mamba2-1p3b-flat-float32"]


def find(cid):
    for row, dc, call in bm.cases_of(opname):
        if cid in (call.case_id, row["label"]):
            return call
    raise KeyError(cid)


def raw(o):
    return [t.detach().float().cpu().reshape(-1) for t in (o if isinstance(o, tuple) else (o,)) if t is not None]


ok = True
for cid in CASES:
    call = find(cid)
    tensors = call.materialize("npu")
    kwargs = {n: tensors[n] for n in call.signature.inputs if tensors.get(n) is not None}
    args = call.arguments(tensors)
    envs = [{}] + ([{"TILEOPS_SSD_L2_FLATBLK": "1"}] if "flat" in cid else [])
    outs = []
    for env in envs:
        for k in ("TILEOPS_SSD_L2_FLATBLK", "TILEOPS_SSD_EXP"):
            os.environ.pop(k, None)
        os.environ.update(env)
        op = cls(**args)
        outs.append(raw(op(**kwargs)))
        bm.sync()
    a, b = outs[0], outs[-1]
    same = len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))
    nan = any(torch.isnan(x).any().item() for x in a + b)
    md = max((x - y).abs().max().item() for x, y in zip(a, b))
    print(f"{cid:32s} env_cmp={envs[-1]} n_out={len(a)} bit_exact={same} maxdiff={md:.3g} nan={nan}", flush=True)
    ok = ok and same and not nan
print("PROBE_OK" if ok else "PROBE_FAIL", flush=True)
sys.exit(0 if ok else 1)
