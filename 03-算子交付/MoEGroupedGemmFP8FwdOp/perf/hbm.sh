#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
source /home/db/tileops-env/activate.sh
repo=$(cd "$own_dir/../../../TileOPs-ascend950" && pwd)
run_dir=${1:?usage: hbm.sh /absolute/output/directory [case-regex]}
export TILEOPS_REPO="$repo" PYTHONPATH="$repo/src:$repo"
export TILEOPS_PHYSICAL_DEVICE=1 ASCEND_RT_VISIBLE_DEVICES=1 ASCEND_VISIBLE_DEVICES=1
export TILELANG_CACHE_DIR="${run_dir}-cache/tilelang"
export XDG_CACHE_HOME="${run_dir}-cache"
export ASCEND_WORK_PATH="${run_dir}-cache/ascend"
export TMPDIR="${run_dir}-cache/tmp"
mkdir -p "$TMPDIR"
python /home/db/moe-grouped-gemm-fp8-team-20261209/scripts/npu_guard.py run --owner liqianrui/moe-fp8-hbm-delivery --wait 1800 --timeout 7200 -- python "$own_dir/collect_hbm.py" --run-dir "$run_dir" --case-regex "${2:-.}"
