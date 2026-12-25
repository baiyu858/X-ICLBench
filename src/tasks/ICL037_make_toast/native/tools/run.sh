#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="$PWD"
slot="${ICL037_SLOT:-gpu7_slot0}"
[[ "$slot" =~ ^gpu[0-9]+_slot[0-9]+$ ]]
cache="$root/runtime/workers/$slot"
mkdir -p -- "$cache"/{cache,config,data,kit,tmp,optix,cuda,torch,triton}
exec 9>"$cache/run.lock"
flock 9
snapshot=$(mktemp -d "$cache/source.XXXXXXXX")
cp -- "$root"/tools/*.py "$root/tools/ffmpeg.sh" "$snapshot/"
export ROBODOJO_ASSET_ROOT="$root/runtime/Assets" ROBODOJO_KIT_PORTABLE_ROOT="$cache/kit"
export PYTHONPATH="$root/runtime/RoboDojo:/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo"
export PYTHONDONTWRITEBYTECODE=1 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0
export XDG_CACHE_HOME="$cache/cache" XDG_CONFIG_HOME="$cache/config" XDG_DATA_HOME="$cache/data"
export TMPDIR=/tmp OMNI_KIT_ACCEPT_EULA=YES OPTIX_CACHE_PATH="$cache/optix"
export CUDA_CACHE_PATH="$cache/cuda" TORCH_EXTENSIONS_DIR="$cache/torch" TRITON_CACHE_DIR="$cache/triton"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 IMAGEIO_FFMPEG_EXE="$root/tools/ffmpeg.sh"
exec bwrap --die-with-parent --ro-bind / / --bind "$root" "$root" --ro-bind "$snapshot" "$root/tools" --bind "$cache/tmp" /tmp \
  --dev-bind /dev /dev --tmpfs /dev/shm --proc /proc --chdir "$root" \
  /data0/ouziyi/miniconda3/envs/RoboDojo/bin/python -B -u tools/episode.py "$@"
