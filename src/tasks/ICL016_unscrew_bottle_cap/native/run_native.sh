#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ ${1:-} == *replay_capture.py || ${1:-} == *physics_sources.py ]]; then
    python3 -B "$root/replay_capacity.py" "$@"
fi
slot="${ICL016_CACHE_SLOT:-pilot}"
[[ "$slot" =~ ^[a-zA-Z0-9_-]+$ ]]
cache="$root/cache/$slot"
mkdir -p "$cache"/{tmp,xdg,config,data,state,warp,triton,cuda,torch,kit}
export TMPDIR="$cache/tmp"
export XDG_CACHE_HOME="$cache/xdg"
export XDG_CONFIG_HOME="$cache/config"
export XDG_DATA_HOME="$cache/data"
export XDG_STATE_HOME="$cache/state"
export WARP_CACHE_PATH="$cache/warp"
export TRITON_CACHE_DIR="$cache/triton"
export CUDA_CACHE_PATH="$cache/cuda"
export TORCH_EXTENSIONS_DIR="$cache/torch"
export ROBODOJO_KIT_PORTABLE_ROOT="$cache/kit"
export SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
repo=/data0/ouziyi/workspace/RoboDojo
shared=/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo
export PYTHONPATH="$root:$shared:$repo"
export PYTHONDONTWRITEBYTECODE=1
exec bwrap --die-with-parent --ro-bind / / --bind "$root" "$root" --bind "$cache/tmp" /tmp \
    --bind "$cache/tmp" /var/tmp --dev-bind /dev /dev --tmpfs /dev/shm --proc /proc --chdir "$root" \
    -- /data0/ouziyi/miniconda3/envs/RoboDojo/bin/python -B "$@"
