"""Baseline adapter for the shared Ascend benchmark runner."""

import importlib.util
from pathlib import Path

from benchmarks.api import Implementation

_PATH = Path(__file__).resolve().parents[1] / "kernel" / "baseline_950.py"
_SPEC = importlib.util.spec_from_file_location("mla_baseline_950", _PATH)
_BASELINE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASELINE)


def implementations(op_name, case):
    """Supply the migrated 950 baseline on exactly the runner's inputs."""
    if op_name != "MLADecodeWithKVCacheFwdOp":
        return {}
    q = case.inputs[0]
    kernel = _BASELINE._MLADenseDecode(q.dtype, q.device.index)
    return {"baseline-950": Implementation(kernel.forward)}
