#!/usr/bin/env bash
set -euo pipefail
stage_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd -- "$stage_root"
repo_root="$(cd "$stage_root/../../.." && pwd -P)"
export ROBODOJO_ROOT="${ROBODOJO_ROOT:-$repo_root/third_party/RoboDojo}"
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$stage_root/runs" "$stage_root/configs"
export PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
export XDG_CACHE_HOME="$stage_root/cache/xdg"
export TMPDIR="$stage_root/cache/tmp"
export MPLCONFIGDIR="$stage_root/cache/matplotlib"
export TORCH_EXTENSIONS_DIR="$stage_root/cache/torch_extensions"
export CUDA_CACHE_PATH="$stage_root/cache/cuda"
export TRITON_CACHE_DIR="$stage_root/cache/triton"
export OMP_NUM_THREADS=4
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" "$MPLCONFIGDIR" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
script="$1";shift
timeout --signal=TERM --kill-after=30s 3600s "${WUJI_SIM_PYTHON:-python}" -B -u "$stage_root/$script" "$@"
for argument in "$@"; do
    if [[ "$argument" == --help || "$argument" == -h ]]; then
        exit 0
    fi
done
"${WUJI_SIM_PYTHON:-python}" -B - "$@" <<'PY'
import json,sys
from pathlib import Path
args=sys.argv[1:];out=Path(args[args.index('--output')+1])
r=json.loads((out/'result.json').read_text())
if not r.get('success'):raise SystemExit('FAIL: stage3 result.json reports failure; see saved evidence')
print('VERIFIED_STAGE3_SUCCESS',out)
PY
