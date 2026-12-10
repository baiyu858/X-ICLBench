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
export OMP_NUM_THREADS=4
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" "$MPLCONFIGDIR" "$TORCH_EXTENSIONS_DIR"
timeout --signal=TERM --kill-after=20s 1800s "${WUJI_SIM_PYTHON:-python}" -B -u "$stage_root/run_stage2.py" "$@"
for argument in "$@"; do
    if [[ "$argument" == --help || "$argument" == -h ]]; then
        exit 0
    fi
done
"${WUJI_SIM_PYTHON:-python}" -B - "$@" <<'PY'
import sys,json
from pathlib import Path
args=sys.argv[1:]
output=Path(args[args.index('--output')+1])
result=json.loads((output/'result.json').read_text())
if not result.get('success'):
    raise SystemExit('FAIL: stage2 result.json reports failure; inspect saved evidence')
print('VERIFIED_STAGE2_SUCCESS',output)
PY
