#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="${XICLBENCH_SHARED_ROOT}:$PWD/tools"
export TMPDIR="$PWD/cache/supervisor_tmp"
while [[ ! -s reports/clean_final_audit.json ]]; do
    state=$(python -B -c 'import json; print(json.load(open("reports/collection_status.json"))["phase"])')
    if [[ "$state" == attempts_exhausted || "$state" == stopped ]]; then
        exit 1
    fi
    sleep 20
done
exec ${ROBODOJO_PYTHON} -B -u tools/audit_replays.py "$@"
