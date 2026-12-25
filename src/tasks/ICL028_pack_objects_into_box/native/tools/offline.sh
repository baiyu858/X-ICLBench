#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT=/data0/ouziyi/miniconda3/envs/RoboDojo
USD_LIBS="$ENV_ROOT/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$TASK_ROOT/src:$TASK_ROOT/runtime:$TASK_ROOT/runtime/RoboDojo:$USD_LIBS${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$ENV_ROOT/lib:$USD_LIBS/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$TASK_ROOT/cache/tmp"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2
for cache_key in XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME XDG_STATE_HOME MPLCONFIGDIR TORCH_HOME CUDA_CACHE_PATH NUMBA_CACHE_DIR; do
    cache_dir="$TASK_ROOT/cache/offline/${cache_key,,}"
    mkdir -p "$cache_dir"
    export "$cache_key=$cache_dir"
done
exec bwrap --die-with-parent --ro-bind / / --bind "$TASK_ROOT" "$TASK_ROOT" --bind "$TMPDIR" /tmp --dev-bind /dev /dev --proc /proc --chdir "$TASK_ROOT" "$ENV_ROOT/bin/python" -B "$@"
