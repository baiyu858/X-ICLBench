#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$task_root"
if [[ "${ICL007_BATCH_TAG:-}" == nas_original_v1 && -z "${ICL007_KEEP_KIT:-}" && -f reports/restart_1216/drain ]]; then
    echo "Waiting for scheduler handoff before initializing this new scene"
    while [[ -f reports/restart_1216/drain ]]; do sleep 3; done
fi
for arg in "$@"; do if [[ "$arg" == --hard ]]; then unset ICL007_KEEP_KIT; fi; done
if [[ "${ICL007_BATCH_TAG:-}" == fast30* ]]; then
    while [[ -f reports/fast30/dispatch_hold || -f "reports/fast30/dispatch_hold_${ICL007_BATCH_TAG}" ]]; do
        echo "Waiting for ICL007 scheduler handoff before initializing this scene"
        sleep 10
    done
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
task_python="${ROBODOJO_PYTHON:-$(command -v python3)}"
repo_root="$(cd -- "$task_root/../../../.." && pwd -P)"
robodojo_root="${ROBODOJO_ROOT:-$repo_root/third_party/RoboDojo}"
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
export PYTHONPATH="$task_root/tools:$task_root/src:$repo_root/src:$robodojo_root"
exec "$task_python" -B tools/scene_smoke.py "$@"
