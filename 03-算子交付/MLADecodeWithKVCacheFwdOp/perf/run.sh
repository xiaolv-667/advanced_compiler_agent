#!/usr/bin/env bash
set -euo pipefail
MLA_PACKAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLA_REPO="$(cd "$MLA_PACKAGE/../.." && pwd)"
MLA_OUTPUT="${1:-${MLA_RUN_ROOT:-/home/db/mla_decode_newrepo_runs}/performance-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
MLA_OUTPUT="$(realpath -m "$MLA_OUTPUT")"
case "$MLA_OUTPUT/" in "$MLA_REPO/"*) echo "Output must be outside the repository" >&2; exit 2;; esac
: "${MLA_CLOCK_CONFIG:?Set the verified site clock policy JSON for physical card 0}"
: "${MLA_HBM_BPS:?Set the verified 950PR peak HBM bandwidth in bytes/s}"
export TILEOPS_PHYSICAL_DEVICE=0
export MLA_PACKAGE MLA_REPO MLA_OUTPUT
source "$MLA_PACKAGE/tests/activate.sh"
cd "$MLA_REPO/TileOPs-ascend950"
for round in 1 2 3; do
    run="$MLA_OUTPUT/formal-$round"
    mkdir "$run"
    python "$MLA_PACKAGE/tests/npu_guard.py" run --owner liqianrui/mla-formal       --wait 600 --timeout 7200 -- python -m benchmarks.ascend.runner       --run-dir "$run" --op MLADecodeWithKVCacheFwdOp       --clock-config "$MLA_CLOCK_CONFIG" --implementation-factory compare:implementations       > "$run/run.log" 2>&1
    printf '0\n' > "$run/guard_exit.txt"
done
python "$MLA_PACKAGE/perf/formal_summary.py" "$MLA_OUTPUT" "$MLA_HBM_BPS"
