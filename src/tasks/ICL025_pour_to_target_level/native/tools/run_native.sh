#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd -P)"
cd "$task_root"
slot="${ICL025_CACHE_SLOT:-gpu${1:?GPU required}}"
[[ "$slot" =~ ^[a-zA-Z0-9_-]+$ ]]
replay=false
collection=clean_collection
for mode in "$@"; do
    if [[ "$mode" == --replay ]]; then replay=true; fi
    if [[ "$mode" == --hard ]]; then collection=hard_collection; fi
done
if [[ "$slot" == batch_* ]]; then
    second_slot_vram=20500
    if [[ "$collection" == hard_collection ]]; then second_slot_vram=22500; fi
    while :; do
        if [[ -f "$task_root/$collection/DRAIN" ]]; then
            printf '[ICL025] Batch slot waiting for running simulations to finish before coordinator restart\n'
            while [[ -f "$task_root/$collection/DRAIN" ]]; do
                sleep 10 || true
            done
        fi
        if [[ "$slot" != *_1 || "$replay" == true ]]; then
            break
        fi
        available="$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null ||
                      /usr/bin/python3 -B tools/gpu_memory.py "$1" 2>/dev/null || true)"
        ram_available=0
        while read -r key value _; do
            if [[ "$key" == MemAvailable: ]]; then
                ram_available="$value"
                break
            fi
        done </proc/meminfo
        if [[ "$available" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] &&
            (( available >= second_slot_vram && ram_available >= 54 * 1024 * 1024 )); then
            break
        fi
        printf '[ICL025] GPU %s second slot waiting for %s MiB VRAM and 54 GiB host memory\n' "$1" "$second_slot_vram"
        sleep 20 || true
    done
fi
cache="$task_root/cache/$slot"
for subdirectory in tmp xdg config data state warp triton cuda torch omni-cache omni-data isaac carb; do
    [[ -d "$cache/$subdirectory" ]] || mkdir -p "$cache/$subdirectory"
done
export TMPDIR="$cache/tmp" XDG_CACHE_HOME="$cache/xdg" XDG_CONFIG_HOME="$cache/config"
export XDG_DATA_HOME="$cache/data" XDG_STATE_HOME="$cache/state"
export WARP_CACHE_PATH="$cache/warp" TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
export TORCH_EXTENSIONS_DIR="$cache/torch" OMNI_KIT_CACHE_PATH="$cache/omni-cache"
export OMNI_KIT_DATA_PATH="$cache/omni-data" ISAACSIM_CACHE_DIR="$cache/isaac"
export CARB_APP_CACHE_PATH="$cache/carb" ROBODOJO_KIT_PORTABLE_ROOT="$cache/kit"
export SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 PYTHONUNBUFFERED=1 PYTHONPYCACHEPREFIX="$cache/pycache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo:/data0/ouziyi/workspace/RoboDojo:/data0/huangyulin/workspace/ICL007_dump_bin_bigbin/tools"
# Reuse byte-identical official assets under the original resolver paths.
official=/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets
asset_cache="$task_root/cache/official_native_assets"
asset_mounts=()
for relative in Material/material_0122 Room/Simple_Room_nolight Robots/x5 Background Material/material_0564; do
    if [[ -f "$asset_cache/$relative.ready" ]]; then
        asset_mounts+=(--ro-bind "$asset_cache/$relative" "$official/$relative")
    fi
done
for module in env utils; do
    if [[ -f "$asset_cache/native_${module}_sources.ready" ]]; then
        asset_mounts+=(--ro-bind "$asset_cache/native_${module}_sources" "/nas/ouziyi/RoboDojo/$module")
    fi
done
entry=(tools/collect_episode.py "$@")
if [[ "$2" == --bundle ]]; then
    entry=(tools/collect_bundle.py "$1" "$3")
fi
bwrap --die-with-parent --ro-bind / / --bind "$task_root" "$task_root" "${asset_mounts[@]}" \
  --bind "$cache/tmp" /tmp --bind "$cache/tmp" /var/tmp --dev-bind /dev /dev --proc /proc \
  --chdir "$task_root" -- /data0/ouziyi/miniconda3/envs/RoboDojo/bin/python -B "${entry[@]}"
if [[ "$2" == --bundle ]]; then
    test -s "${3%.json}.status.json"
    exit
fi
if [[ -s "$3/failure.txt" ]]; then
    tail -n 1 "$3/failure.txt" >&2
    exit 1
fi
expected=episode.json
for mode in "$@"; do
    case "$mode" in
        --smoke) expected=scene_smoke.json ;;
        --replay) expected=physics_replay.json ;;
        --visibility-probe) expected=visibility_comparison.json ;;
    esac
done
test -s "$3/$expected"
