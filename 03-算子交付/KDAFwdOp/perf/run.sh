#!/usr/bin/env bash
set -euo pipefail
package=$(cd "$(dirname "$0")/.." && pwd)
: "${TILEOPS_PHYSICAL_DEVICE:?Choose a healthy physical device in 0-3}"
export ASCEND_RT_VISIBLE_DEVICES="$TILEOPS_PHYSICAL_DEVICE"
export ASCEND_VISIBLE_DEVICES="$TILEOPS_PHYSICAL_DEVICE"
run_root=${KDA_RESULTS_ROOT:-/tmp/kda-fwd-results}
run_dir="$run_root/$(date -u +%Y%m%dT%H%M%S)-device$TILEOPS_PHYSICAL_DEVICE"
mkdir -p "$run_root"
python "$package/perf/npu_guard.py" run \
  --owner liqianrui/kda-newrepo --wait 43200 --timeout 14400 -- \
  python "$package/perf/measure.py" --run-dir "$run_dir" "$@"
python "$package/perf/summarize.py" "$run_dir"
