#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
device=${MOE_FP8_DEVICE:-1}
source /home/db/tileops-env/activate.sh
export TILEOPS_PHYSICAL_DEVICE="$device" ASCEND_RT_VISIBLE_DEVICES="$device" ASCEND_VISIBLE_DEVICES="$device"
repo=$(cd "$own_dir/../../../TileOPs-ascend950" && pwd)
run_dir=${1:?usage: run.sh /absolute/output/directory [case-regex]}
export TILEOPS_REPO="$repo" PYTHONPATH="$repo/src:$repo"
export TILELANG_CACHE_DIR="${MOE_FP8_CACHE:-${run_dir}-cache/tilelang}"
export XDG_CACHE_HOME="${run_dir}-cache"
export ASCEND_WORK_PATH="${run_dir}-cache/ascend"
export TMPDIR="${run_dir}-cache/tmp"
mkdir -p "$TMPDIR"
python /home/db/moe-grouped-gemm-fp8-team-20261209/scripts/npu_guard.py run --owner liqianrui/moe-fp8-delivery --wait 1800 --timeout 7200 -- python "$own_dir/run.py" --run-dir "$run_dir" --case-regex "${2:-.}"
