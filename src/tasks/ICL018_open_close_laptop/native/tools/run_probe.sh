#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="$PWD"
repo=/data0/ouziyi/workspace/RoboDojo
shared=/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo
python=/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python
slot="${ICL018_RUNTIME_SLOT:-runtime}"
[[ "$slot" =~ ^runtime(_gpu[0-7](_extra|_capture|_hard)?)?$ ]]
run="$root/$slot"
snapshot="$root/runtime/robodojo_snapshot"
snapshot_mount=()
if [[ "${ICL018_USE_LOCAL_ROBODOJO:-1}" != 0 && -s "$snapshot/ready.sha256" ]] &&
   [[ "$slot" == *_hard || -n "${ICL018_HARD_RUNTIME_SUFFIX:-}" ]]; then
  repo="$snapshot"
  snapshot_mount=(--ro-bind "$snapshot" "$snapshot")
  official_assets="$root/runtime/robodojo_assets"
  if [[ -z "${ROBODOJO_ASSET_ROOT:-}" && -s "$official_assets/ready.sha256" &&
        "${ICL018_USE_LOCAL_ROBODOJO_ASSETS:-1}" != 0 ]]; then
    export ROBODOJO_ASSET_ROOT="$official_assets"
    snapshot_mount+=(--ro-bind "$official_assets" "$official_assets")
  fi
fi
export ICL018_ROBODOJO_REPO="$repo"
mkdir -p "$run"/{cache,config,data,kit,tmp,optix,cuda,torch,triton}
source_snapshot=$(mktemp -d "$run/source.XXXXXXXX")
cp -- "$root"/tools/*.py "$source_snapshot/"
export PYTHONPATH="$shared:$repo" PYTHONDONTWRITEBYTECODE=1 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0
export XDG_CACHE_HOME="$run/cache" XDG_CONFIG_HOME="$run/config" XDG_DATA_HOME="$run/data"
export ROBODOJO_KIT_PORTABLE_ROOT="$run/kit" TMPDIR=/tmp OMNI_KIT_ACCEPT_EULA=YES
export OPTIX_CACHE_PATH="$run/optix" CUDA_CACHE_PATH="$run/cuda"
export TORCH_EXTENSIONS_DIR="$run/torch" TRITON_CACHE_DIR="$run/triton"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg
exec bwrap --die-with-parent --ro-bind / / --bind "$root" "$root" --ro-bind "$source_snapshot" "$root/tools" "${snapshot_mount[@]}" --bind "$run/tmp" /tmp \
  --dev-bind /dev /dev --proc /proc --chdir "$root" "$python" -B -u tools/scene_probe.py "$@"
