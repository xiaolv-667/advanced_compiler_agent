"""Run the shared manifest verifier and public-op boundary tests under one reservation."""

import json
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.ascend import guard, runner

output = Path(sys.argv[1]).resolve()
guard.LOCK_PATH = Path(f"/run/lock/ascend-npu/device-{os.environ['TILEOPS_PHYSICAL_DEVICE']}.lock")
manifest_run = output / "manifest"
manifest_run.mkdir()
status = runner.main([
    "--run-dir", str(manifest_run), "--op", "MLADecodeWithKVCacheFwdOp",
    "--verify-only", "--implementation-factory", "compare:implementations",
])
if status:
    sys.exit(status)
status = subprocess.call([
    sys.executable, "-m", "pytest", "tests/ops/test_mla_decode_ascend.py",
    "--tileops-device=npu", "--tileops-target=detect", "-q",
    "--junitxml=" + str(output / "boundaries.xml"),
])
summary = json.loads((manifest_run / "result.json").read_text())
summary["boundary_pytest_exit"] = status
summary["status"] = "passed" if status == 0 else "failed"
(output / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
sys.exit(status)
