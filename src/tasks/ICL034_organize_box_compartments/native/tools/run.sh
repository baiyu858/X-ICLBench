#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="$PWD"
gpu="$1"
slot="$2"
shift 2
[[ "$gpu" =~ ^[0-7]$ && "$slot" =~ ^[0-9]+$ ]]
run="$root/cache/gpu${gpu}_slot${slot}"
mkdir -p "$run"/{cache,config,data,kit,tmp,optix,cuda,torch,triton}
snapshot="$(mktemp -d "$run/source.XXXXXXXX")"
mkdir "$snapshot/src" "$snapshot/tools"
cp -- "$root"/src/*.py "$snapshot/src/"
cp -- "$root"/tools/*.{py,sh} "$snapshot/tools/"
export ROBODOJO_ASSET_ROOT="$root/runtime/official_assets"
export ROBODOJO_KIT_PORTABLE_ROOT="$run/kit" OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="$root/src:$root/runtime/RoboDojo:/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0
export XDG_CACHE_HOME="$run/cache" XDG_CONFIG_HOME="$run/config" XDG_DATA_HOME="$run/data"
export OPTIX_CACHE_PATH="$run/optix" CUDA_CACHE_PATH="$run/cuda"
export TORCH_EXTENSIONS_DIR="$run/torch" TRITON_CACHE_DIR="$run/triton"
export TMPDIR=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg
exec flock --nonblock "$run/active.lock" bwrap --die-with-parent --ro-bind / / --bind "$root" "$root" --bind "$run/tmp" /tmp \
  --ro-bind "$snapshot/src" "$root/src" --ro-bind "$snapshot/tools" "$root/tools" \
  --dev-bind /dev /dev --proc /proc --chdir "$root" \
  /data0/ouziyi/miniconda3/envs/RoboDojo/bin/python -B -u "$@"
