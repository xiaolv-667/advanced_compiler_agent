#!/usr/bin/env bash
set -euo pipefail
MLA_PACKAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLA_REPO="$(cd "$MLA_PACKAGE/../.." && pwd)"
MLA_OUTPUT="${1:-${MLA_RUN_ROOT:-/home/db/mla_decode_newrepo_runs}/correctness-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
MLA_OUTPUT="$(realpath -m "$MLA_OUTPUT")"
case "$MLA_OUTPUT/" in "$MLA_REPO/"*) echo "Output must be outside the repository" >&2; exit 2;; esac
mkdir -p "$MLA_OUTPUT"
export MLA_PACKAGE MLA_REPO MLA_OUTPUT
export TILEOPS_PHYSICAL_DEVICE="${TILEOPS_PHYSICAL_DEVICE:-1}"
source "$MLA_PACKAGE/tests/activate.sh"
cd "$MLA_REPO/TileOPs-ascend950"
set +e
python "$MLA_PACKAGE/tests/npu_guard.py" run --owner liqianrui/mla-correctness --record-conflicts   --wait 600 --timeout 3600 -- python "$MLA_PACKAGE/tests/validate.py" "$MLA_OUTPUT"   > "$MLA_OUTPUT/run.log" 2>&1
status=$?
set -e
printf '%s\n' "$status" > "$MLA_OUTPUT/guard_exit.txt"
exit "$status"
