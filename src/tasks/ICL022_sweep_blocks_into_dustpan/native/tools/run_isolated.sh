#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
gpu="$1"
shift
[[ "$gpu" =~ ^[0-7]$ ]]
slot="${ICL022_WORKER_SLOT:-0}"
[[ "$slot" =~ ^[0-9]+$ ]]
slot_wait="${ICL022_SLOT_WAIT_SECONDS:-0}"
[[ "$slot_wait" =~ ^[0-9]+$ ]]
cache="$task_root/cache/gpu${gpu}_slot${slot}"
mkdir -p "$cache/tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0
export OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y
export ROBODOJO_ASSET_ROOT=/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets
export ROBODOJO_KIT_PORTABLE_ROOT="$cache/kit"
export ROBODOJO_SIM_THREADS=2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2
export TMPDIR="$cache/tmp"
for key in XDG_CACHE_HOME XDG_CONFIG_HOME XDG_STATE_HOME XDG_DATA_HOME CUDA_CACHE_PATH \
    TRITON_CACHE_DIR TORCH_EXTENSIONS_DIR TORCH_HOME NUMBA_CACHE_DIR MPLCONFIGDIR OPTIX_CACHE_PATH; do
    value="$cache/${key,,}"
    mkdir -p "$value"
    export "$key=$value"
done
code=/data0/ouziyi/workspace/RoboDojo
shared=/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo
export PYTHONPATH="$shared:$code:$task_root/tools"
asset_mounts=()
overlay="$task_root/cache/official_overlay"
runtime="$task_root/cache/official_runtime"
if [[ -f "$runtime/complete_nas_mirror.sha256" &&
      ( "${ICL022_LOCAL_RUNTIME:-}" == 1 || -f "$runtime/probe_passed.json" ) ]]; then
    asset_mounts+=(--tmpfs /nas --ro-bind "$runtime" /nas/ouziyi/RoboDojo
                   --ro-bind "$overlay" "$overlay")
else
    if [[ -f "$overlay/verified.sha256" ]]; then
        asset_mounts+=(--ro-bind "$overlay/Robots/x5" "$ROBODOJO_ASSET_ROOT/Robots/x5")
        asset_mounts+=(--ro-bind "$overlay/Material/material_0122" "$ROBODOJO_ASSET_ROOT/Material/material_0122")
    fi
    if [[ -f "$overlay/verified_scene.sha256" ]]; then
        for asset in Room/Simple_Room_nolight Background/brown_photostudio_02_4k.hdr \
            Material/material_0564 Object/RoboDojo/Geometry/camera_stand/00000; do
            asset_mounts+=(--ro-bind "$overlay/$asset" "$ROBODOJO_ASSET_ROOT/$asset")
        done
    fi
fi
ipc_mounts=()
for arg in "$@"; do
    if [[ "$arg" == --hard || "$arg" == --compact-motion ]]; then
        ipc_mounts+=(--tmpfs /dev/shm)
        break
    fi
done
exec flock --timeout "$slot_wait" "$cache/worker.lock" bwrap --die-with-parent --ro-bind / / --bind "$task_root" "$task_root" \
    --bind "$TMPDIR" /tmp --dev-bind /dev /dev "${ipc_mounts[@]}" --proc /proc --chdir "$task_root" "${asset_mounts[@]}" \
    /data0/ouziyi/miniconda3/envs/RoboDojo/bin/python -B -u "$@"
