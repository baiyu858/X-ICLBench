#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT=/data0/ouziyi/miniconda3/envs/RoboDojo
USD_LIBS="$ENV_ROOT/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$TASK_ROOT/src:$TASK_ROOT/runtime:$TASK_ROOT/runtime/RoboDojo:$USD_LIBS${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$ENV_ROOT/lib:$USD_LIBS/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$TASK_ROOT/cache/tmp"
exec "$ENV_ROOT/bin/python" -B "$@"
