#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$task_root"
task_python=${ROBODOJO_PYTHON}
shared_root=${XICLBENCH_SHARED_ROOT}
repo_root=${ROBODOJO_SOURCE_ROOT}
cache_root="$task_root/cache"
if [[ -n "${ICL007_CACHE_SLOT:-}" ]]; then
    [[ "$ICL007_CACHE_SLOT" =~ ^[a-zA-Z0-9_-]+$ ]]
    cache_root="$cache_root/$ICL007_CACHE_SLOT"
fi
if [[ "${1:-}" != --print-layout ]]; then
    nvidia-smi -L
    mkdir -p "$cache_root"/{tmp,xdg,config,data,state,warp,triton,cuda,torch,omni-cache,omni-data,isaac,carb}
fi
export TMPDIR="$cache_root/tmp"
export XDG_CACHE_HOME="$cache_root/xdg"
export XDG_CONFIG_HOME="$cache_root/config"
export XDG_DATA_HOME="$cache_root/data"
export XDG_STATE_HOME="$cache_root/state"
export WARP_CACHE_PATH="$cache_root/warp"
export TRITON_CACHE_DIR="$cache_root/triton"
export CUDA_CACHE_PATH="$cache_root/cuda"
export TORCH_EXTENSIONS_DIR="$cache_root/torch"
export OMNI_KIT_CACHE_PATH="$cache_root/omni-cache"
export OMNI_KIT_DATA_PATH="$cache_root/omni-data"
export ISAACSIM_CACHE_DIR="$cache_root/isaac"
export CARB_APP_CACHE_PATH="$cache_root/carb"
export ROBODOJO_KIT_PORTABLE_ROOT="$cache_root/kit"
export SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0
export PYTHONPATH="$shared_root:$repo_root"
exec "$task_python" -B tools/scene_smoke.py "$@"
