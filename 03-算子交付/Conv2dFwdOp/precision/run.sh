#!/usr/bin/env bash
set -euo pipefail
own_dir=$(cd "$(dirname "$0")" && pwd)
source "$own_dir/../env.sh"
python /home/db/tileops-env/bin/npu_guard.py run --owner liqianrui/conv2d-precision --wait 600 --timeout 1800 -- python "$own_dir/run.py" --output "${1:-$own_dir/result.json}"
