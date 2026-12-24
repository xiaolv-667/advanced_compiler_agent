"""Build an isolated copy of the two MoE operators, without changing the checkout."""
import argparse
import hashlib
from pathlib import Path
import shutil

tests = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path, help="new directory for the TileOPs copy")
parser.add_argument("--base", type=Path, default=tests.parents[2] / "TileOPs-ascend950")
args = parser.parse_args()

# Only the reference tree and the two snapshots participate in this run.
shutil.copytree(args.base, args.out, ignore=shutil.ignore_patterns("__pycache__", ".git", ".venv"))
src = args.out / "src/tileops"
experts = tests.parent / "kernel"
fwd = tests.parents[1] / "FusedMoEFwdOp/kernel"
for path in fwd.rglob("*.py"):
    rel = path.relative_to(fwd)
    if rel.as_posix() != "ops/moe/fused_moe.py" and (experts / rel).read_bytes() != path.read_bytes():
        raise SystemExit(f"MoE snapshots differ at {rel}")
    if rel.parts[0] == "ops":
        target = src / rel
    elif rel.as_posix() == "moe/call_spec.py":
        target = src / "kernels" / rel
    else:
        target = src / "kernels/ascend" / rel
    shutil.copyfile(path, target)

# Match the case-sensitive path order and bytes used by moe.py on Linux.
digest = hashlib.sha256()
for folder in ("src/tileops", "benchmarks", "workloads"):
    for path in sorted((args.out / folder).rglob("*"), key=lambda p: p.parts):
        if path.suffix in {".py", ".yaml"}:
            digest.update(path.relative_to(args.out).as_posix().encode() + b"\0" + path.read_bytes())
if digest.hexdigest() != "beac8201437cd8a523463cf1f9113414e5ebb9f719400aca8e008287a409ea8c":
    raise SystemExit("Source mismatch. Use --base with TileOPs-ascend950 from 479b66f5 and LF endings.")
print(digest.hexdigest())
