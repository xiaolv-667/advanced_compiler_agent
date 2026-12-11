#!/usr/bin/env bash
set -euo pipefail
cat "$(dirname "${BASH_SOURCE[0]}")/result.json"
exit 2  # Not performed; the aggregate runner must not report PASS.
