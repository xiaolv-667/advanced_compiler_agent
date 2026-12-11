#!/usr/bin/env bash
source "${CONV2D_SITE_ENV:-/home/db/tileops-env/activate.sh}"
conv2d_delivery_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
conv2d_repo_root=$(cd "$conv2d_delivery_dir/../.." && pwd)
export PYTHONPATH="$conv2d_repo_root/TileOPs-ascend950/src:$conv2d_repo_root/TileOPs-ascend950:$conv2d_delivery_dir"
export TILELANG_CACHE_DIR="/home/db/tileops-env/cache/conv2d-newrepo"
export TILEOPS_PHYSICAL_DEVICE="${CONV2D_DEVICE:-0}"
export ASCEND_RT_VISIBLE_DEVICES="$TILEOPS_PHYSICAL_DEVICE"
export ASCEND_VISIBLE_DEVICES="$TILEOPS_PHYSICAL_DEVICE"
