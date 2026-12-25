#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$PWD
gpu=$1
shift
if [[ "$1" == tools/collect.py ]]; then
    for argument in "$@"; do
        if [[ "$argument" == --hard ]]; then
            shift
            set -- tools/collect_hard_episode.py "$@"
            break
        fi
    done
fi
slot=${ICL041_WORKER_SLOT:-0}
[[ "$gpu" =~ ^[0-9]+$ && "$slot" =~ ^[0-9]+$ ]]
worker="$root/cache/gpu$gpu"
if [[ "$slot" != 0 ]]; then
    if [[ -f "$worker-warm$slot/READY" ]]; then
        worker="$worker-warm$slot"
    else
        worker="$worker-slot$slot"
    fi
fi
mkdir -p "$worker"/{tmp,cache,config,state,data,kit,torch,cuda,optix}
export ROBODOJO_ASSET_ROOT="$root/runtime/Assets"
export TMPDIR="$worker/tmp" XDG_CACHE_HOME="$worker/cache" XDG_CONFIG_HOME="$worker/config"
export XDG_STATE_HOME="$worker/state" XDG_DATA_HOME="$worker/data"
export ROBODOJO_KIT_PORTABLE_ROOT="$worker/kit" TORCH_EXTENSIONS_DIR="$worker/torch"
export CUDA_CACHE_PATH="$worker/cuda" OPTIX_CACHE_PATH="$worker/optix"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0
export OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y ACCEPT_EULA=Y
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2
export ROBODOJO_SIM_THREADS=4
shared=/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo
export PYTHONPATH="$root/tools:$root/runtime/RoboDojo:$shared"
exec setsid --wait flock --no-fork --nonblock "$worker/worker.lock" bwrap --die-with-parent --ro-bind / / --bind "$root" "$root" --bind "$worker/tmp" /tmp \
  --dev-bind /dev /dev --tmpfs /dev/shm --proc /proc --chdir "$root" \
  /data0/ouziyi/miniconda3/envs/RoboDojo/bin/python -B -u "$@" --gpu "$gpu"
