#!/usr/bin/env bash
set -uo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
gpu="$1"
slot="$2"
shift 2
for index in "$@"; do
    if [[ -f "datasets/clean_final/session_$index/acceptance.json" ]]; then continue; fi
    plan="$(python -B - "$index" <<'PY'
import json
import sys
from pathlib import Path
for p in sorted(Path('reports/collection_final/session_'+sys.argv[1]).glob('plan_*/result.json')):
    if json.loads(p.read_text()).get('passed'):
        print(p.parent)
        break
PY
)"
    if [[ -z "$plan" ]]; then continue; fi
    tag="bounded_${index}_$(date +%s%N)"
    ICL024_WORKER_SLOT="$slot" bash tools/probe.sh "$gpu" "$((10#$index))" "$tag" --replay "$plan" >"reports/$tag.log" 2>&1
    rc="$?"
    printf '%s simulator exit %s\n' "$tag" "$rc"
    if [[ -s "reports/$tag/result.json" ]]; then
        bash tools/run_isolated.sh "$gpu" tools/register_clean.py "$plan" "reports/$tag"
    fi
done
