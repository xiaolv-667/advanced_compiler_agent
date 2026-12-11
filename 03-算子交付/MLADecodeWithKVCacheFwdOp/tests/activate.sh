# Source from run.sh; keep generated files outside the checkout.
MLA_REQUESTED_DEVICE="${TILEOPS_PHYSICAL_DEVICE:-1}"
source "${MLA_ENV_SCRIPT:-/home/db/tileops-env/activate.sh}"
export TILEOPS_PHYSICAL_DEVICE="$MLA_REQUESTED_DEVICE"
export PYTHONPATH="$MLA_REPO/TileOPs-ascend950/src:$MLA_REPO/TileOPs-ascend950:$MLA_PACKAGE/perf"
export TILELANG_CACHE_DIR="$MLA_OUTPUT/cache/tilelang"
export XDG_CACHE_HOME="$MLA_OUTPUT/cache"
export ASCEND_WORK_PATH="$MLA_OUTPUT/cache/ascend"
export TMPDIR="$MLA_OUTPUT/tmp"
export PYTHONDONTWRITEBYTECODE=1
export PYTEST_ADDOPTS="-o cache_dir=$MLA_OUTPUT/cache/pytest"
mkdir -p "$TMPDIR"
